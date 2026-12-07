//! Zero-copy weights (Spec §3.1, FR-91): a memory-mapped file wrapped as Metal buffers costs no second copy,
//! a GPU kernel reads it correctly, and a copying buffer of the same size would have cost its full size. The
//! limits found here (the largest buffer, the span size) are recorded in the plan, §5.

use std::io::Write;

mod hardware;
use hardware::hardware;

use emberly_oxygen::gpu::Gpu;
use emberly_oxygen::meter::memory_footprint;

const SUM: &str = r#"
#include <metal_stdlib>
using namespace metal;
// each thread adds its own contiguous run of 32-bit words, wrapping, and writes the partial sum
kernel void sum_u32(device const uint* data [[buffer(0)]], device uint* partial [[buffer(1)]],
                    constant uint& words_per_thread [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    uint s = 0;
    uint base = t * words_per_thread;
    for (uint i = 0; i < words_per_thread; i++) { s += data[base + i]; }
    partial[t] = s;
}
"#;

const MIB: usize = 1 << 20;

fn word(i: u64) -> u32 {
    (i.wrapping_mul(2_654_435_761) >> 3) as u32
}

fn scratch_file(bytes: usize) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("oxygen-zero-copy-{}.bin", std::process::id()));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    let mut chunk = vec![0u8; MIB];
    for c in 0..(bytes / MIB) {
        for (j, w) in chunk.chunks_exact_mut(4).enumerate() {
            w.copy_from_slice(&word((c * MIB / 4 + j) as u64).to_le_bytes());
        }
        f.write_all(&chunk).unwrap();
    }
    f.flush().unwrap();
    path
}

#[test]
fn spec3_1_a_mapped_file_is_read_by_the_gpu_without_a_second_copy() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    let bytes = 1024 * MIB;
    let path = scratch_file(bytes);
    let file = std::fs::File::open(&path).unwrap();
    // SAFETY: the file is private to this test and not modified while mapped.
    let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let page = 16384;
    assert_eq!(map.as_ptr() as usize % page, 0, "a mapping starts on a page");
    assert!(gpu.max_buffer_length() as usize >= bytes, "max buffer {} B", gpu.max_buffer_length());
    println!("max buffer length {} MiB", gpu.max_buffer_length() >> 20);

    let before = memory_footprint().unwrap();
    // SAFETY: page-aligned start, length a multiple of the page size, and the mapping outlives the buffer.
    let wrapped = unsafe { gpu.buffer_no_copy(map.as_ptr(), bytes) }.unwrap();
    let kernel = gpu.kernel(&gpu.library(SUM).unwrap(), "sum_u32").unwrap();
    let threads = 4096usize;
    let words_per_thread = (bytes / 4 / threads) as u32;
    let partial = gpu.buffer(threads * 4).unwrap();
    let wpt = gpu.buffer_from(&[words_per_thread]).unwrap();
    gpu.run(&kernel, &[&wrapped, &partial, &wpt], threads, 64).unwrap();
    let got = partial.read::<u32>(threads).iter().fold(0u32, |a, &x| a.wrapping_add(x));
    let want = (0..(bytes / 4) as u64).fold(0u32, |a, i| a.wrapping_add(word(i)));
    assert_eq!(got, want, "the GPU read the file's bytes");

    let wrapped_cost = memory_footprint().unwrap().saturating_sub(before);
    println!("wrapping and reading {} MiB cost {} MiB of footprint", bytes >> 20, wrapped_cost >> 20);
    assert!(wrapped_cost < bytes as u64 / 4, "no second copy: {} MiB", wrapped_cost >> 20);

    // the control: a buffer that copies the same amount costs about its size
    let before = memory_footprint().unwrap();
    let data = vec![7u32; 512 * MIB / 4];
    let copy = gpu.buffer_from(&data).unwrap();
    drop(data);
    let copy_cost = memory_footprint().unwrap().saturating_sub(before);
    println!("a copying buffer of 512 MiB cost {} MiB", copy_cost >> 20);
    assert!(copy_cost > 400 * MIB as u64, "the control shows what a copy costs: {} MiB", copy_cost >> 20);
    drop(copy);
    drop(wrapped);
    drop(map);
    let _ = std::fs::remove_file(path);
}

#[test]
fn spec3_1_a_misaligned_or_empty_span_is_refused_not_wrapped() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    let data = vec![0u8; 3 * 16384];
    let offset = 16384 - (data.as_ptr() as usize % 16384) + 8; // 8 bytes past a page boundary
    // SAFETY: the memory is a live Vec; the call is expected to refuse, and never reads it.
    let r = unsafe { gpu.buffer_no_copy(data.as_ptr().add(offset), 16384) };
    let e = r.err().expect("a span that does not start on a page is refused (Metal itself accepts it)");
    assert!(e.to_string().contains("page-aligned"), "{e}");
    // SAFETY: as above; a length that is not a whole number of pages is refused before Metal is called.
    assert!(unsafe { gpu.buffer_no_copy(data.as_ptr().add(offset - 8), 100) }.is_err());
    // SAFETY: a null pointer is refused before Metal is called.
    assert!(unsafe { gpu.buffer_no_copy(std::ptr::null(), 16384) }.is_err());
}
