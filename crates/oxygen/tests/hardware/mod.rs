//! One test at a time on the real hardware (plan §5, the gate fix after Phase 3).
//!
//! Tests that read real power, use the GPU, measure the process footprint or depend on a short wall-clock
//! interval disturb one another when they run as parallel threads (one test's GPU work is the other's idle
//! reading) and when two `cargo test` runs overlap. `hardware()` takes an in-process mutex and an advisory
//! file lock, so such tests run one after the other across threads and across processes. A test that panics
//! while holding it does not block the next one. Include with `mod hardware;`.
#![allow(dead_code)]

use std::fs::{File, OpenOptions};
use std::sync::{Mutex, MutexGuard};

static IN_PROCESS: Mutex<()> = Mutex::new(());

/// Held for the length of a hardware test; released on drop.
pub struct Hardware {
    _thread: MutexGuard<'static, ()>,
    _process: File,
}

pub fn hardware() -> Hardware {
    let thread = IN_PROCESS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(std::env::temp_dir().join("oxygen-hardware-tests.lock"))
        .expect("the lock file in the temp directory");
    file.lock().expect("the advisory lock");
    Hardware { _thread: thread, _process: file }
}

/// What to do when no Metal device can be opened: skip with a message that says so, or fail when the run
/// requires Metal (`OXYGEN_REQUIRE_METAL=1`, which `scripts/fast-tier.sh` sets). A test never passes silently
/// without having run.
pub fn skip_or_fail(error: &dyn std::fmt::Display, require: bool) -> Option<emberly_oxygen::gpu::Gpu> {
    if require {
        panic!("a Metal device is required (OXYGEN_REQUIRE_METAL is set) and none could be opened: {error}");
    }
    eprintln!("SKIPPED: no Metal device ({error}); this test did not run");
    None
}

/// The GPU for a test, or `None` after printing why the test is skipped.
pub fn gpu() -> Option<emberly_oxygen::gpu::Gpu> {
    match emberly_oxygen::gpu::Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => skip_or_fail(&e, std::env::var_os("OXYGEN_REQUIRE_METAL").is_some_and(|v| v != "0")),
    }
}
