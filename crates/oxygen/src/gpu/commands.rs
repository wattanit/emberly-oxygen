//! Several kernels in one command buffer (Spec §14: an error names the kernels that were running).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLSize,
};

use super::{Buffer, Gpu, GpuError, Kernel};

/// One argument of a kernel, in the order of its `[[buffer(n)]]` slots.
pub enum Arg<'a> {
    /// A whole buffer.
    Buf(&'a Buffer),
    /// A buffer from a byte offset.
    At(&'a Buffer, usize),
    /// A 32-bit unsigned constant.
    U32(u32),
    /// A 32-bit float constant.
    F32(f32),
}

/// How many threadgroups and how many threads in each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub groups: usize,
    pub threads: usize,
}

impl Grid {
    /// One thread per element, 64 to a group. The kernel guards `i < n` itself.
    pub fn elements(n: usize) -> Grid {
        Grid { groups: n.div_ceil(64), threads: 64 }
    }
    /// Matrix-vector kernels: one 32-lane SIMD group per row, four rows to a threadgroup.
    pub fn simd_rows(rows: usize) -> Grid {
        Grid { groups: rows.div_ceil(4), threads: 128 }
    }
    /// One 32-lane SIMD group per item (a norm row, an attention head).
    pub fn per_simd(items: usize) -> Grid {
        Grid { groups: items, threads: 32 }
    }
    /// One threadgroup of `threads` (the router).
    pub fn one_group(threads: usize) -> Grid {
        Grid { groups: 1, threads }
    }
}

/// A command buffer being filled. Kernels run in the order they were added, each seeing the previous one's
/// writes (one serial encoder).
pub struct Commands {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    names: Vec<String>,
}

impl Gpu {
    pub fn commands(&self) -> Result<Commands, GpuError> {
        let fail = |m: &str| GpuError::Failed { kernel: "(command buffer)".into(), message: m.into() };
        let command_buffer = self.queue.commandBuffer().ok_or_else(|| fail("no command buffer"))?;
        let encoder = command_buffer.computeCommandEncoder().ok_or_else(|| fail("no encoder"))?;
        Ok(Commands { command_buffer, encoder, names: Vec::new() })
    }
}

impl Commands {
    /// Add one launch of `kernel`.
    pub fn dispatch(&mut self, kernel: &Kernel, args: &[Arg], grid: Grid) {
        let e = &self.encoder;
        e.setComputePipelineState(&kernel.pipeline);
        for (i, a) in args.iter().enumerate() {
            // SAFETY: each buffer outlives the command buffer's completion (the caller keeps it until `finish`
            // returns), and `i` is the kernel's own argument slot. Constants are copied by `setBytes`.
            unsafe {
                match a {
                    Arg::Buf(b) => e.setBuffer_offset_atIndex(Some(&b.buffer), 0, i),
                    Arg::At(b, off) => e.setBuffer_offset_atIndex(Some(&b.buffer), *off, i),
                    Arg::U32(v) => e.setBytes_length_atIndex(std::ptr::NonNull::from(v).cast(), 4, i),
                    Arg::F32(v) => e.setBytes_length_atIndex(std::ptr::NonNull::from(v).cast(), 4, i),
                }
            }
        }
        let threads = grid.threads.min(kernel.pipeline.maxTotalThreadsPerThreadgroup()).max(1);
        e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid.groups, height: 1, depth: 1 },
            MTLSize { width: threads, height: 1, depth: 1 },
        );
        self.names.push(kernel.name.clone());
    }

    /// The kernels added so far, in order.
    pub fn kernel_names(&self) -> &[String] {
        &self.names
    }

    /// Run everything and wait. An error names the kernels in the command buffer.
    pub fn finish(self) -> Result<(), GpuError> {
        self.encoder.endEncoding();
        self.command_buffer.commit();
        self.command_buffer.waitUntilCompleted();
        if self.command_buffer.status() == MTLCommandBufferStatus::Error {
            let message = self.command_buffer.error().map_or("unknown error".to_owned(), |e| e.localizedDescription().to_string());
            return Err(GpuError::Failed { kernel: self.names.join(", "), message });
        }
        Ok(())
    }
}
