//! The activation arena (Spec §3.2): one buffer, handed out in aligned regions, reused for every token. A
//! kernel's inputs and outputs are regions of it, so a decode step allocates nothing.

use super::half::{f16_to_f32, f32_to_f16};
use super::{Buffer, Gpu, GpuError};

/// Regions start on this many bytes (Metal's offset rule for buffer arguments is 4 to 256 depending on use;
/// 256 is always safe).
pub const ALIGN: usize = 256;

/// A span of the arena: byte offset and element count (the element type is the caller's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub offset: usize,
    pub count: usize,
}

pub struct Arena {
    buffer: Buffer,
    used: usize,
}

impl Arena {
    pub fn new(gpu: &Gpu, bytes: usize) -> Result<Self, GpuError> {
        Ok(Self { buffer: gpu.buffer(bytes)?, used: 0 })
    }

    fn take(&mut self, bytes: usize, count: usize) -> Result<Region, GpuError> {
        let offset = self.used.next_multiple_of(ALIGN);
        if offset + bytes > self.buffer.len() {
            return Err(GpuError::Failed {
                kernel: "(activation arena)".into(),
                message: format!("{bytes} more bytes do not fit: {} of {} used", self.used, self.buffer.len()),
            });
        }
        self.used = offset + bytes;
        Ok(Region { offset, count })
    }

    /// Room for `count` 16-bit floats.
    pub fn f16(&mut self, count: usize) -> Result<Region, GpuError> {
        self.take(count * 2, count)
    }

    /// Room for `count` 32-bit floats.
    pub fn f32(&mut self, count: usize) -> Result<Region, GpuError> {
        self.take(count * 4, count)
    }

    /// Room for `count` 32-bit unsigned integers.
    pub fn u32(&mut self, count: usize) -> Result<Region, GpuError> {
        self.take(count * 4, count)
    }

    /// Give every region back. Regions handed out before are no longer valid.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Write 32-bit values into a region as 16-bit floats.
    pub fn write_f16(&self, r: Region, values: &[f32]) {
        assert_eq!(values.len(), r.count, "the region holds {} values", r.count);
        let bits: Vec<u16> = values.iter().map(|&x| f32_to_f16(x)).collect();
        self.buffer.write_at(r.offset, &bits);
    }

    pub fn read_f16(&self, r: Region) -> Vec<f32> {
        self.buffer.read_at::<u16>(r.offset, r.count).into_iter().map(f16_to_f32).collect()
    }

    pub fn write_f32(&self, r: Region, values: &[f32]) {
        assert_eq!(values.len(), r.count);
        self.buffer.write_at(r.offset, values);
    }

    pub fn read_f32(&self, r: Region) -> Vec<f32> {
        self.buffer.read_at(r.offset, r.count)
    }

    pub fn write_u32(&self, r: Region, values: &[u32]) {
        assert_eq!(values.len(), r.count);
        self.buffer.write_at(r.offset, values);
    }

    pub fn read_u32(&self, r: Region) -> Vec<u32> {
        self.buffer.read_at(r.offset, r.count)
    }
}
