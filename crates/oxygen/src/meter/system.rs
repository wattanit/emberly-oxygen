//! Thermal state and memory footprint from the operating system (Spec §10).

use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};

/// The operating system's thermal state, in its own order (FR-94, Spec §9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

impl std::fmt::Display for ThermalState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Nominal => "nominal",
            Self::Fair => "fair",
            Self::Serious => "serious",
            Self::Critical => "critical",
        })
    }
}

/// `ProcessInfo.thermalState` now.
pub fn thermal_state() -> ThermalState {
    let state = NSProcessInfo::processInfo().thermalState();
    if state == NSProcessInfoThermalState::Fair {
        ThermalState::Fair
    } else if state == NSProcessInfoThermalState::Serious {
        ThermalState::Serious
    } else if state == NSProcessInfoThermalState::Critical {
        ThermalState::Critical
    } else {
        ThermalState::Nominal
    }
}

#[repr(C)]
#[derive(Default)]
struct RusageInfoV0 {
    uuid: [u8; 16],
    user_time: u64,
    system_time: u64,
    pkg_idle_wkups: u64,
    interrupt_wkups: u64,
    pageins: u64,
    wired_size: u64,
    resident_size: u64,
    phys_footprint: u64,
    proc_start_abstime: u64,
    proc_exit_abstime: u64,
}

unsafe extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV0) -> i32;
}

/// The process's physical memory footprint in bytes, as the system accounts it (the figure Activity
/// Monitor shows, which includes Metal buffers); `None` if the system refuses.
pub fn memory_footprint() -> Option<u64> {
    let mut info = RusageInfoV0::default();
    // SAFETY: `info` is a correctly laid out `rusage_info_v0` (RUSAGE_INFO_V0 = 0) and the call writes at most
    // that many bytes; the pid is our own.
    let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 0, &mut info) };
    (rc == 0).then_some(info.phys_footprint)
}
