//! The System Management Controller's power keys through IOKit (Spec §10; HC-1: system reporting).
//!
//! Readable by the ordinary user. The declarations are this project's own.

use std::ffi::c_void;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Version {
    major: u8,
    minor: u8,
    build: u8,
    reserved: u8,
    release: u16,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct PLimit {
    version: u16,
    length: u16,
    cpu: u32,
    gpu: u32,
    mem: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct KeyInfo {
    size: u32,
    kind: u32,
    attributes: u8,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct KeyData {
    key: u32,
    vers: Version,
    plimit: PLimit,
    info: KeyInfo,
    result: u8,
    status: u8,
    command: u8,
    data32: u32,
    bytes: [u8; 32],
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const std::ffi::c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IOServiceOpen(service: u32, owning_task: u32, kind: u32, connect: *mut u32) -> i32;
    fn IOServiceClose(connect: u32) -> i32;
    fn IOObjectRelease(object: u32) -> i32;
    fn IOConnectCallStructMethod(
        connect: u32,
        selector: u32,
        input: *const KeyData,
        input_size: usize,
        output: *mut KeyData,
        output_size: *mut usize,
    ) -> i32;
    static mach_task_self_: u32;
}

pub struct Smc {
    connection: u32,
}

fn code(s: &str) -> u32 {
    s.bytes().fold(0, |a, b| (a << 8) | b as u32)
}

impl Smc {
    pub fn open() -> Option<Self> {
        // SAFETY: the C string is NUL-terminated; IOServiceMatching returns a dictionary that
        // IOServiceGetMatchingService consumes; the out-pointer is valid; the service is released after use.
        unsafe {
            let m = IOServiceMatching(c"AppleSMC".as_ptr());
            let service = IOServiceGetMatchingService(0, m);
            if service == 0 {
                return None;
            }
            let mut connection = 0;
            let rc = IOServiceOpen(service, mach_task_self_, 0, &mut connection);
            IOObjectRelease(service);
            (rc == 0).then_some(Self { connection })
        }
    }

    fn call(&self, input: &KeyData) -> Option<KeyData> {
        let mut out = KeyData::default();
        let mut size = std::mem::size_of::<KeyData>();
        // SAFETY: both structs are `repr(C)` of the SMC's 80-byte layout (checked by a test) and live for the
        // call; selector 2 is the SMC's struct method.
        let rc = unsafe { IOConnectCallStructMethod(self.connection, 2, input, size, &mut out, &mut size) };
        (rc == 0 && out.result == 0).then_some(out)
    }

    /// The key's type code and raw bytes.
    pub fn read_raw(&self, key: &str) -> Option<(String, Vec<u8>)> {
        let mut input = KeyData { key: code(key), command: 9, ..Default::default() };
        let info = self.call(&input)?.info;
        input.info.size = info.size;
        input.command = 5;
        let out = self.call(&input)?;
        let kind = String::from_utf8_lossy(&info.kind.to_be_bytes()).into_owned();
        Some((kind, out.bytes[..(info.size as usize).min(32)].to_vec()))
    }

    /// A key of type `flt ` (32-bit float, native order) in its unit (watts for the power keys).
    pub fn read_f32(&self, key: &str) -> Option<f32> {
        let (kind, bytes) = self.read_raw(key)?;
        (kind == "flt " && bytes.len() == 4).then(|| f32::from_ne_bytes(bytes.try_into().unwrap()))
    }

    /// Whole-machine power in watts (`PSTR`), refreshed about once a second with a lag of a second or two.
    pub fn system_power_watts(&self) -> Option<f32> {
        self.read_f32("PSTR").filter(|w| w.is_finite() && *w >= 0.0)
    }

    /// The name of the key at `index` (for the spike that lists the power keys).
    pub fn key_at(&self, index: u32) -> Option<String> {
        let input = KeyData { data32: index, command: 8, ..Default::default() };
        let out = self.call(&input)?;
        Some(String::from_utf8_lossy(&out.key.to_be_bytes()).into_owned())
    }
}

impl Drop for Smc {
    fn drop(&mut self) {
        // SAFETY: the connection was opened by `open` and is closed once.
        unsafe { IOServiceClose(self.connection) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_struct_is_the_smcs_80_bytes() {
        assert_eq!(std::mem::size_of::<KeyData>(), 80);
    }
}
