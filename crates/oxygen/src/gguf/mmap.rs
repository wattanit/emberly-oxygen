//! Memory-mapping of the weights file (Spec §3.1, §15: one of the places `unsafe` is allowed).

use std::path::Path;

use crate::gpu::{page_size, Buffer, Gpu, GpuError};

/// A read-only mapping of a file.
pub struct MappedFile {
    map: memmap2::Mmap,
}

impl MappedFile {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the mapping is read-only and private; the engine never writes the file, and the model
        // files are not modified while the engine runs (a file changed under a mapping would change what the
        // GPU reads, which the release note names as not supported).
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { map })
    }

    /// Wrap the whole mapping as one Metal buffer without copying it. The length is the file's, rounded up to
    /// whole pages; the buffer must be dropped before the mapping (the owner keeps it beside the mapping).
    pub fn wrap_for_gpu(&self, gpu: &Gpu) -> Result<Buffer, GpuError> {
        let len = self.map.len().div_ceil(page_size()) * page_size();
        if len as u64 > gpu.max_buffer_length() {
            return Err(GpuError::Buffer(len));
        }
        // SAFETY: a mapping starts on a page; `len` is the length rounded up to whole pages, which the mapping
        // covers (the last page is zero-filled past the end of the file); the mapping is read-only and the
        // file is not modified while the engine runs; the caller keeps the mapping alive as long as the buffer.
        unsafe { gpu.buffer_no_copy(self.map.as_ptr(), len) }
    }

    /// Wrap `len` bytes of the mapping from `start` (both whole pages) as one Metal buffer without copying them; the
    /// same rules as `wrap_for_gpu`.
    pub fn wrap_range_for_gpu(&self, gpu: &Gpu, start: usize, len: usize) -> Result<Buffer, GpuError> {
        if len as u64 > gpu.max_buffer_length() {
            return Err(GpuError::Buffer(len));
        }
        // SAFETY: as `wrap_for_gpu`: `start` and `len` are whole pages inside the mapping (which is rounded up to
        // whole pages by the zero-filled last page), and the caller keeps the mapping alive as long as the buffer.
        unsafe { gpu.buffer_no_copy(self.map.as_ptr().add(start), len) }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.map
    }
}
