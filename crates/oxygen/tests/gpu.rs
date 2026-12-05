//! The Metal bring-up (Spec §2, §3.1, §5.1, §15): a kernel compiled from our own source runs, errors name
//! what failed, the GPU's energy shows in the meter, and `unsafe` stays where Spec §15 puts it.

use std::time::Duration;

use emberly_oxygen::gpu::{check_platform, Gpu, GpuError};
use emberly_oxygen::meter::Meter;

mod hardware;
use hardware::hardware;

const ADD: &str = r#"
#include <metal_stdlib>
using namespace metal;
// 16-bit in and out, 32-bit arithmetic (Spec §3.2)
kernel void add_f16(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
                    device half* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = half(float(a[i]) + float(b[i]));
}
"#;

pub fn f32_to_f16(x: f32) -> u16 {
    // round to nearest even, for the finite values the tests use
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - exp);
        let round = (m >> 12) & 1 != 0 && ((m & 0xfff) != 0 || (m >> 13) & 1 != 0);
        return sign | ((m >> 13) as u16 + round as u16);
    }
    let half = sign | ((exp as u16) << 10) | (man >> 13) as u16;
    let round = (man >> 12) & 1 != 0 && ((man & 0xfff) != 0 || (man >> 13) & 1 != 0);
    half + round as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            let shift = man.leading_zeros() - 21;
            sign | (((127 - 15 + 1 - shift as i32) as u32) << 23) | (((man << shift) & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | (((exp - 15 + 127) as u32) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

#[test]
fn a1_the_platform_check_passes_on_apple_silicon() {
    let _hw = hardware();
    // the other branch is a compile-time `cfg`, which cannot be exercised on this machine
    check_platform().expect("this machine is Apple Silicon");
    let gpu = Gpu::new().expect("a Metal device");
    assert!(gpu.has_unified_memory(), "{}", gpu.name());
}

#[test]
fn spec5_a_kernel_from_our_own_source_runs_with_16_bit_storage_and_32_bit_arithmetic() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    let lib = gpu.library(ADD).unwrap();
    let k = gpu.kernel(&lib, "add_f16").unwrap();
    let n = 1000;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 100.0).collect();
    let b: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.25).collect();
    let ha: Vec<u16> = a.iter().map(|&x| f32_to_f16(x)).collect();
    let hb: Vec<u16> = b.iter().map(|&x| f32_to_f16(x)).collect();
    let out = gpu.buffer(n * 2).unwrap();
    gpu.run(&k, &[&gpu.buffer_from(&ha).unwrap(), &gpu.buffer_from(&hb).unwrap(), &out], n, 64).unwrap();
    let got = out.read::<u16>(n);
    for i in 0..n {
        let want = f32_to_f16(f16_to_f32(ha[i]) + f16_to_f32(hb[i]));
        assert_eq!(got[i], want, "element {i}");
    }
}

#[test]
fn spec14_errors_name_what_failed() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    let Err(e) = gpu.library("kernel void broken( {") else { panic!("compiled") };
    assert!(matches!(e, GpuError::Compile(_)) && e.to_string().contains("did not compile"), "{e}");
    let lib = gpu.library(ADD).unwrap();
    let Err(e) = gpu.kernel(&lib, "no_such_kernel") else { panic!("found") };
    assert!(e.to_string().contains("no_such_kernel"), "{e}");
}

const BURN: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void burn(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float x = float(i) * 1e-6f + 0.5f;
    for (uint k = 0; k < 20000; k++) { x = fma(x, 0.9999f, sin(x) * 1e-3f); }
    out[i] = x;
}
"#;

#[test]
fn fr99_the_gpus_energy_shows_in_the_meter() {
    let _hw = hardware();
    let gpu = Gpu::new().unwrap();
    let k = gpu.kernel(&gpu.library(BURN).unwrap(), "burn").unwrap();
    let out = gpu.buffer(4 * 1_048_576).unwrap();
    let mut meter = Meter::system();
    // The GPU channel sometimes misses an interval (reads exactly 0, which the meter reports as unavailable, plan §5):
    // measure again, up to five times, and never accept a missing reading as a result.
    let mut reading = |work: &dyn Fn()| -> f64 {
        for _ in 0..5 {
            meter.start();
            work();
            if let Some(w) = meter.stop().ok().and_then(|e| e.gpu_watts()) {
                return w;
            }
        }
        panic!("the GPU energy channel gave no reading in five intervals");
    };
    // the lowest of two idle readings: another process may touch the GPU during one of them
    let idle_wait = || std::thread::sleep(Duration::from_millis(1000));
    let idle = reading(&idle_wait).min(reading(&idle_wait));
    let busy = reading(&|| {
        let t = std::time::Instant::now();
        while t.elapsed() < Duration::from_millis(1500) {
            gpu.run(&k, &[&out], 1_048_576, 256).unwrap();
        }
    });
    println!("GPU power idle {idle:.2} W, busy {busy:.2} W");
    assert!(busy > idle * 3.0 + 1.0, "idle {idle} W, busy {busy} W");
}

/// Spec §15: `unsafe` is confined to `gpu/`, `meter/` and the memory mapping. The 0.x code (`legacy/`, deleted
/// in Phase 10) and its safetensors reader map files too and are the extra category until then.
fn unsafe_outside_allowed(files: &[(String, String)]) -> Vec<String> {
    files
        .iter()
        .filter(|(path, text)| {
            let allowed = path.starts_with("gpu/")
                || path.starts_with("meter/")
                || path.starts_with("legacy/")
                || path == "safetensors.rs"
                || path.starts_with("weights/")
                || path.starts_with("gguf/mmap");
            !allowed
                && text.lines().any(|l| {
                    let l = l.trim_start();
                    !l.starts_with("//")
                        && (l.contains("unsafe {") || l.contains("unsafe fn") || l.contains("unsafe impl"))
                })
        })
        .map(|(p, _)| p.clone())
        .collect()
}

fn source_files() -> Vec<(String, String)> {
    fn walk(dir: &std::path::Path, base: &std::path::Path, out: &mut Vec<(String, String)>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, base, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push((
                    p.strip_prefix(base).unwrap().to_string_lossy().into_owned(),
                    std::fs::read_to_string(&p).unwrap(),
                ));
            }
        }
    }
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = vec![];
    walk(&base, &base, &mut out);
    out
}

#[test]
fn spec15_the_scan_finds_unsafe_where_it_does_not_belong() {
    let files = vec![
        ("model/mod.rs".to_string(), "fn f() { unsafe { x() } }".to_string()),
        ("model/ok.rs".to_string(), "// unsafe { in a comment }\nfn g() {}".to_string()),
        ("gpu/mod.rs".to_string(), "unsafe fn h() {}".to_string()),
    ];
    assert_eq!(unsafe_outside_allowed(&files), ["model/mod.rs"]);
}

#[test]
fn spec15_unsafe_is_confined_to_gpu_meter_and_the_memory_mapping() {
    let files = source_files();
    assert!(files.iter().any(|(p, _)| p == "gpu/mod.rs"), "the scan reads the tree");
    assert_eq!(unsafe_outside_allowed(&files), Vec::<String>::new());
}

#[test]
fn hardware_tests_run_one_at_a_time_across_threads() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    let inside = Arc::new(AtomicUsize::new(0));
    let worst = Arc::new(AtomicUsize::new(0));
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let (inside, worst) = (inside.clone(), worst.clone());
            std::thread::spawn(move || {
                let _hw = hardware();
                let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                worst.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(30));
                inside.fetch_sub(1, Ordering::SeqCst);
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(worst.load(Ordering::SeqCst), 1, "two holders at once");
}

#[test]
fn hardware_lock_is_not_poisoned_by_a_test_that_panicked_while_holding_it() {
    let r = std::thread::spawn(|| {
        let _hw = hardware();
        panic!("a failing hardware test");
    })
    .join();
    assert!(r.is_err());
    let _hw = hardware(); // would panic or hang if the lock stayed poisoned
}
