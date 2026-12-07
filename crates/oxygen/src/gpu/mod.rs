//! The Metal device, buffers and command encoding (Spec §2, §5.1). All `unsafe` that calls Metal lives here.
//!
//! Kernels are this project's own Metal Shading Language source, compiled at run time from source embedded
//! in the binary (HC-1). Nothing here knows the model.

mod arena;
mod commands;
mod half;
pub mod kernels;

pub use arena::{Arena, Region, ALIGN};
pub use commands::{Arg, CommandTiming, Commands, Grid, KernelTime};
pub use half::{f16_to_f32, f32_to_f16};

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};

/// Why the GPU could not be used. Every message names what failed (Spec §14).
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("emberly-oxygen runs on Macs with Apple Silicon only, and this is {0}")]
    UnsupportedPlatform(String),
    #[error("no Metal device is available")]
    NoDevice,
    #[error("the Metal shader source did not compile: {0}")]
    Compile(String),
    #[error("kernel `{0}` is not in the library")]
    NoKernel(String),
    #[error("kernel `{kernel}` failed: {message}")]
    Failed { kernel: String, message: String },
    #[error("a Metal buffer of {0} bytes could not be created")]
    Buffer(usize),
    #[error("a span of {len} bytes at address offset {offset} is not page-aligned (page size {page})")]
    Unaligned { len: usize, offset: usize, page: usize },
}

/// A-1: Apple Silicon only. Checked before any Metal call; any other platform stops with this error.
pub fn check_platform() -> Result<(), GpuError> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Ok(())
    } else {
        Err(GpuError::UnsupportedPlatform(format!("{} on {}", std::env::consts::OS, std::env::consts::ARCH)))
    }
}

unsafe extern "C" {
    fn getpagesize() -> i32;
}

/// The system's page size (16 KiB on Apple Silicon).
pub fn page_size() -> usize {
    // SAFETY: `getpagesize` takes no arguments and has no preconditions.
    unsafe { getpagesize() as usize }
}

/// The device and its one command queue (Spec §2: one engine thread owns them).
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// The profile switch and what the command buffers have recorded (plan task 20.1).
    profile: std::sync::Arc<std::sync::Mutex<commands::ProfileState>>,
}

/// A compiled library of kernels.
pub struct Library {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

/// One kernel, ready to encode.
pub struct Kernel {
    name: String,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// A buffer in unified memory.
pub struct Buffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Gpu {
    pub fn new() -> Result<Self, GpuError> {
        check_platform()?;
        let device = MTLCreateSystemDefaultDevice().ok_or(GpuError::NoDevice)?;
        let queue = device.newCommandQueue().ok_or(GpuError::NoDevice)?;
        Ok(Self { device, queue, profile: Default::default() })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn has_unified_memory(&self) -> bool {
        self.device.hasUnifiedMemory()
    }

    /// The largest single buffer the device allows, in bytes: a weights file bigger than this is wrapped in
    /// several spans (Spec §3.1).
    pub fn max_buffer_length(&self) -> u64 {
        self.device.maxBufferLength() as u64
    }

    /// Compile MSL source at run time.
    pub fn library(&self, source: &str) -> Result<Library, GpuError> {
        let source = NSString::from_str(source);
        let library = self
            .device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| GpuError::Compile(e.localizedDescription().to_string()))?;
        Ok(Library { library })
    }

    pub fn kernel(&self, library: &Library, name: &str) -> Result<Kernel, GpuError> {
        let function = library
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| GpuError::NoKernel(name.to_owned()))?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| GpuError::Failed { kernel: name.to_owned(), message: e.localizedDescription().to_string() })?;
        Ok(Kernel { name: name.to_owned(), pipeline })
    }

    /// A zeroed shared buffer.
    pub fn buffer(&self, bytes: usize) -> Result<Buffer, GpuError> {
        let buffer = self
            .device
            .newBufferWithLength_options(bytes.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or(GpuError::Buffer(bytes))?;
        Ok(Buffer { buffer })
    }

    /// A shared buffer holding a copy of `data`.
    pub fn buffer_from<T: Copy>(&self, data: &[T]) -> Result<Buffer, GpuError> {
        let bytes = std::mem::size_of_val(data);
        let buffer = self.buffer(bytes)?;
        // SAFETY: the buffer holds at least `bytes` bytes, `data` is that long, and the two do not overlap.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, buffer.contents().as_ptr() as *mut u8, bytes) };
        Ok(buffer)
    }

    /// Wrap memory the process already owns as a buffer, without copying it (Spec §3.1).
    ///
    /// # Safety
    /// `ptr` must be page-aligned, `len` a multiple of the page size, and the memory must stay mapped and
    /// unchanged under the GPU's reads for as long as the buffer (or any command buffer using it) lives.
    pub unsafe fn buffer_no_copy(&self, ptr: *const u8, len: usize) -> Result<Buffer, GpuError> {
        let page = page_size();
        if ptr as usize % page != 0 || len % page != 0 || len == 0 {
            // Metal accepts some misaligned spans and then misbehaves, so the wrapper refuses them itself
            return Err(GpuError::Unaligned { len, offset: ptr as usize % page, page });
        }
        let nn = NonNull::new(ptr as *mut c_void).ok_or(GpuError::Buffer(len))?;
        // SAFETY: the caller's guarantees above; no deallocator, the owner of the memory frees it.
        let buffer = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                nn,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or(GpuError::Buffer(len))?;
        Ok(Buffer { buffer })
    }

    /// Encode one kernel over `threads` threads (threadgroups of `group`) into one command buffer, commit it
    /// and block until it completes. Waiting blocks, nothing polls (Spec §2). A command buffer that ends in
    /// error returns an error naming the kernel.
    pub fn run(&self, kernel: &Kernel, buffers: &[&Buffer], threads: usize, group: usize) -> Result<(), GpuError> {
        let bound: Vec<(&Buffer, usize)> = buffers.iter().map(|&b| (b, 0)).collect();
        self.run_bound(kernel, &bound, threads, group)
    }

    /// Like [`Gpu::run`], with a byte offset for each buffer (a tensor inside the wrapped weights file).
    pub fn run_bound(&self, kernel: &Kernel, buffers: &[(&Buffer, usize)], threads: usize, group: usize) -> Result<(), GpuError> {
        let fail = |message: String| GpuError::Failed { kernel: kernel.name.clone(), message };
        let command_buffer = self.queue.commandBuffer().ok_or_else(|| fail("no command buffer".into()))?;
        let encoder = command_buffer.computeCommandEncoder().ok_or_else(|| fail("no encoder".into()))?;
        encoder.setComputePipelineState(&kernel.pipeline);
        for (i, (b, offset)) in buffers.iter().enumerate() {
            // SAFETY: the buffer is live for the encoding and the index is the kernel's own argument slot.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&b.buffer), *offset, i) };
        }
        let group = group.min(kernel.pipeline.maxTotalThreadsPerThreadgroup()).max(1);
        encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: threads, height: 1, depth: 1 },
            MTLSize { width: group, height: 1, depth: 1 },
        );
        encoder.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        if command_buffer.status() == MTLCommandBufferStatus::Error {
            let message = command_buffer.error().map_or("unknown error".to_owned(), |e| e.localizedDescription().to_string());
            return Err(fail(message));
        }
        Ok(())
    }
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.buffer.length()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn contents(&self) -> NonNull<c_void> {
        self.buffer.contents()
    }

    /// Copy `data` into the buffer at a byte offset. Only valid when no command buffer is using the buffer.
    pub fn write_at<T: Copy>(&self, byte_offset: usize, data: &[T]) {
        let bytes = std::mem::size_of_val(data);
        assert!(byte_offset + bytes <= self.len(), "write past the end of the buffer");
        // SAFETY: the range is inside the buffer (asserted), shared storage is CPU-visible, `data` does not
        // overlap it, and no command buffer is in flight (the engine thread writes between launches).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, (self.contents().as_ptr() as *mut u8).add(byte_offset), bytes) };
    }

    /// Read `count` `T`s from a byte offset.
    pub fn read_at<T: Copy>(&self, byte_offset: usize, count: usize) -> Vec<T> {
        assert!(byte_offset + count * std::mem::size_of::<T>() <= self.len(), "read past the end of the buffer");
        let mut out = Vec::with_capacity(count);
        // SAFETY: as `read`, from `byte_offset`; `T` is plain data and the shared storage is suitably aligned for
        // the 2- and 4-byte types the arena stores at 256-byte offsets.
        unsafe {
            std::ptr::copy_nonoverlapping((self.contents().as_ptr() as *const u8).add(byte_offset), out.as_mut_ptr() as *mut u8, count * std::mem::size_of::<T>());
            out.set_len(count);
        }
        out
    }

    /// Read the buffer's bytes as `T`s. Only valid when no command buffer is writing it (the engine thread
    /// reads results after `run` has returned).
    pub fn read<T: Copy>(&self, count: usize) -> Vec<T> {
        assert!(count * std::mem::size_of::<T>() <= self.len(), "read past the end of the buffer");
        let mut out = Vec::with_capacity(count);
        // SAFETY: the range is inside the buffer (asserted), shared storage is CPU-visible, and no command
        // buffer is in flight (`run` blocks until completion).
        unsafe {
            std::ptr::copy_nonoverlapping(self.contents().as_ptr() as *const T, out.as_mut_ptr(), count);
            out.set_len(count);
        }
        out
    }
}
