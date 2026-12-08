//! Several kernels in one command buffer (Spec §14: an error names the kernels that were running).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLSize,
};

use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::{Buffer, Gpu, GpuError, Kernel};

/// One dispatch timed on the GPU in profile mode.
#[derive(Debug, Clone)]
pub struct KernelTime {
    pub name: String,
    /// GPU seconds from the command buffer's own start and end times.
    pub seconds: f64,
    /// Bytes the kernel read, counted from its arguments (0 when the kernel's reads are not counted).
    pub bytes: u64,
}

/// Where one command buffer's wall time went (always recorded; cheap).
#[derive(Debug, Clone, Copy, Default)]
pub struct CommandTiming {
    pub dispatches: usize,
    /// CPU seconds from creating the command buffer to committing it (encoding).
    pub encode_seconds: f64,
    /// GPU seconds from the command buffer's start to its end.
    pub gpu_seconds: f64,
    /// Seconds from creating the command buffer to its completion.
    pub wall_seconds: f64,
}

#[derive(Default)]
pub(super) struct ProfileState {
    on: bool,
    entries: Vec<KernelTime>,
    last: Option<CommandTiming>,
}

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
    /// The Q6_K matrix-vector product: two rows to a SIMD group, four SIMD groups to a threadgroup.
    pub fn q6k_rows(rows: usize) -> Grid {
        Grid { groups: rows.div_ceil(8), threads: 128 }
    }
    /// One threadgroup of 256 threads per row (RMSNorm).
    pub fn per_row(rows: usize) -> Grid {
        Grid { groups: rows, threads: 256 }
    }
    /// The matrix-matrix product on `simdgroup_matrix`: a threadgroup of 128 threads per tile of 64 rows by 32 tokens
    /// (token tiles vary fastest, so the groups running together read the same weights).
    pub fn matmul(rows: usize, tokens: usize) -> Grid {
        Grid { groups: rows.div_ceil(64) * tokens.div_ceil(32), threads: 128 }
    }
    /// Prompt attention: a threadgroup of 4 SIMD groups per head and tile of 32 queries (queries vary fastest).
    pub fn attention_prompt(queries: usize, heads: usize) -> Grid {
        Grid { groups: queries.div_ceil(32) * heads, threads: 128 }
    }
    /// The experts' gate and up products: per expert, 32 rows of each and 32 tokens (the kernel leaves a tile past the
    /// expert's token count at once).
    pub fn experts_gate_up(experts: usize, moe: usize, tokens: usize) -> Grid {
        Grid { groups: experts * moe.div_ceil(32) * tokens.div_ceil(32), threads: 128 }
    }
    /// The experts' down products: per expert, 64 rows and 32 tokens.
    pub fn experts_down(experts: usize, hidden: usize, tokens: usize) -> Grid {
        Grid { groups: experts * hidden.div_ceil(64) * tokens.div_ceil(32), threads: 128 }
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
    started: Instant,
    state: Arc<Mutex<ProfileState>>,
    /// In profile mode: the queue each dispatch gets its own command buffer from, and the first failure.
    profile: Option<(Retained<ProtocolObject<dyn MTLCommandQueue>>, Option<GpuError>)>,
}

impl Gpu {
    pub fn commands(&self) -> Result<Commands, GpuError> {
        let fail = |m: &str| GpuError::Failed { kernel: "(command buffer)".into(), message: m.into() };
        let command_buffer = self.queue.commandBuffer().ok_or_else(|| fail("no command buffer"))?;
        let encoder = command_buffer.computeCommandEncoder().ok_or_else(|| fail("no encoder"))?;
        let profile = self.profile.lock().unwrap().on.then(|| (self.queue.clone(), None));
        Ok(Commands { command_buffer, encoder, names: Vec::new(), started: Instant::now(), state: self.profile.clone(), profile })
    }

    /// Switch profile mode on or off. While on, every dispatch of a [`Commands`] runs in a command buffer of its
    /// own and is timed on the GPU; the results wait in [`Gpu::take_profile`]. The arithmetic is the same.
    pub fn set_profile(&self, on: bool) {
        self.profile.lock().unwrap().on = on;
    }

    /// The dispatches timed since the last call, in order.
    pub fn take_profile(&self) -> Vec<KernelTime> {
        std::mem::take(&mut self.profile.lock().unwrap().entries)
    }

    /// The timing of the last command buffer that finished.
    pub fn last_timing(&self) -> Option<CommandTiming> {
        self.profile.lock().unwrap().last
    }
}

impl Commands {
    /// Add one launch of `kernel`.
    pub fn dispatch(&mut self, kernel: &Kernel, args: &[Arg], grid: Grid) {
        if let Some((queue, failure)) = &mut self.profile {
            // profile mode: a command buffer of its own, run and timed now
            let fail = |m: &str| GpuError::Failed { kernel: kernel.name.clone(), message: m.into() };
            let outcome = (|| {
                let cb = queue.commandBuffer().ok_or_else(|| fail("no command buffer"))?;
                let enc = cb.computeCommandEncoder().ok_or_else(|| fail("no encoder"))?;
                encode(&enc, kernel, args, grid);
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                if cb.status() == MTLCommandBufferStatus::Error {
                    return Err(fail(&cb.error().map_or("unknown error".to_owned(), |e| e.localizedDescription().to_string())));
                }
                Ok(cb.GPUEndTime() - cb.GPUStartTime())
            })();
            match outcome {
                Ok(seconds) => self.state.lock().unwrap().entries.push(KernelTime { name: kernel.name.clone(), seconds, bytes: super::kernels::bytes_read(&kernel.name, args) }),
                Err(e) => {
                    failure.get_or_insert(e);
                }
            }
        } else {
            encode(&self.encoder, kernel, args, grid);
        }
        self.names.push(kernel.name.clone());
    }

    /// The kernels added so far, in order.
    pub fn kernel_names(&self) -> &[String] {
        &self.names
    }

    /// Run everything and wait. An error names the kernels in the command buffer.
    pub fn finish(self) -> Result<(), GpuError> {
        if let Some((_, Some(error))) = self.profile {
            self.encoder.endEncoding();
            return Err(error);
        }
        self.encoder.endEncoding();
        let encode_seconds = self.started.elapsed().as_secs_f64();
        self.command_buffer.commit();
        self.command_buffer.waitUntilCompleted();
        if self.command_buffer.status() == MTLCommandBufferStatus::Error {
            let message = self.command_buffer.error().map_or("unknown error".to_owned(), |e| e.localizedDescription().to_string());
            return Err(GpuError::Failed { kernel: self.names.join(", "), message });
        }
        let gpu_seconds = self.command_buffer.GPUEndTime() - self.command_buffer.GPUStartTime();
        let timing = CommandTiming { dispatches: self.names.len(), encode_seconds, gpu_seconds, wall_seconds: self.started.elapsed().as_secs_f64() };
        self.state.lock().unwrap().last = Some(timing);
        Ok(())
    }
}

/// Set `kernel`'s pipeline and arguments on `e` and dispatch it.
fn encode(e: &Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, kernel: &Kernel, args: &[Arg], grid: Grid) {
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
}
