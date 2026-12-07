//! Power, energy, thermal state and memory readings (FR-99, Spec §10).
//!
//! The meter reports what the operating system reports and promises no better accuracy (FR-99). It never
//! knows the model: it is used by the statistics and, from Phase 12, by the benchmark harness.
//!
//! Two no-rights sources, measured on the development machine (plan §5, Phase 1): IOReport's Energy Model
//! (only its GPU channel is live there; the CPU, DRAM and ANE counters do not move for an ordinary user, so a
//! zero over an interval is taken as "unavailable", never as a reading) and the SMC's system-power key
//! `PSTR` (watts for the whole machine, refreshed about once a second with a lag of a second or two).

mod ioreport;
pub mod powercheck;
mod smc;
mod system;

use std::time::{Duration, Instant};

pub use ioreport::IoReportSource;
pub use smc::Smc;
pub use system::{memory_footprint, thermal_state, ThermalState};

/// Why a reading is not available. The engine continues without it (Spec §10).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unavailable(String);

impl Unavailable {
    pub(crate) fn new(reason: impl Into<String>) -> Self {
        Self(reason.into())
    }

    /// For tests of the code that handles an unavailable source.
    #[doc(hidden)]
    pub fn new_for_tests(reason: &str) -> Self {
        Self::new(reason)
    }
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "power readings are unavailable: {}", self.0)
    }
}

impl std::error::Error for Unavailable {}

/// Energy a channel counted over one interval.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelEnergy {
    pub group: String,
    pub subgroup: String,
    pub unit: String,
    pub name: String,
    pub joules: f64,
}

/// A source of cumulative energy counters, sampled at the start and end of an interval.
pub trait EnergySource {
    fn start(&mut self) -> Result<(), Unavailable>;
    /// The energy each channel counted since `start`.
    fn stop(&mut self) -> Result<Vec<ChannelEnergy>, Unavailable>;
}

/// Which part of the chip a channel belongs to (Spec §10: CPU, GPU, ANE, and DRAM where reported).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Component {
    Cpu,
    Gpu,
    Ane,
    Dram,
}

/// Classify an Energy Model channel by name. A channel that is none of the four is ignored, so that
/// overlapping channels (such as a GPU's SRAM, counted inside the GPU's own) are not added twice.
pub fn classify(name: &str) -> Option<Component> {
    let n = name.to_ascii_uppercase();
    // "GPU SRAM" is none of these and so is ignored: it is counted inside the GPU's own figure
    if n == "GPU ENERGY" || n == "GPU" {
        Some(Component::Gpu)
    } else if n.starts_with("ANE") {
        Some(Component::Ane)
    } else if n.starts_with("DRAM") {
        Some(Component::Dram)
    } else if n == "CPU ENERGY" {
        Some(Component::Cpu)
    } else {
        None
    }
}

/// Energy per component over one interval and the interval's length.
#[derive(Debug, Clone, PartialEq)]
pub struct Energy {
    pub cpu: Option<f64>,
    pub gpu: Option<f64>,
    pub ane: Option<f64>,
    pub dram: Option<f64>,
    pub seconds: f64,
    /// Mean of the SMC system-power readings taken during the interval (whole machine, not the package).
    pub system_watts: Option<f64>,
}

impl Energy {
    /// "Package energy": the sum of the components that were reported (Spec §10, §20). `None` unless the
    /// CPU and the GPU were both read: a sum without the CPU would pass for the package and be wrong.
    pub fn package_joules(&self) -> Option<f64> {
        let (cpu, gpu) = (self.cpu?, self.gpu?);
        Some(cpu + gpu + self.ane.unwrap_or(0.0) + self.dram.unwrap_or(0.0))
    }

    /// Average package power over the interval; `None` when the package energy or the interval is missing.
    pub fn package_watts(&self) -> Option<f64> {
        (self.seconds > 0.0).then(|| self.package_joules().map(|j| j / self.seconds))?
    }

    /// Average GPU power over the interval from IOReport's GPU channel.
    pub fn gpu_watts(&self) -> Option<f64> {
        (self.seconds > 0.0).then(|| self.gpu.map(|j| j / self.seconds))?
    }
}

/// An interval shorter than this cannot show a counter as frozen.
const FROZEN_AFTER_SECONDS: f64 = 0.25;

/// Measures one interval at a time.
pub struct Meter {
    source: Option<Box<dyn EnergySource + Send>>,
    smc: Option<Smc>,
    power_samples: Vec<f32>,
    started: Option<Instant>,
    unavailable: Option<Unavailable>,
}

impl Meter {
    /// A meter on IOReport; if IOReport is not available the meter still works and reports `Unavailable`.
    pub fn system() -> Self {
        match IoReportSource::new() {
            Ok(s) => Self::with_source(Box::new(s)),
            Err(e) => Self { source: None, smc: Smc::open(), power_samples: vec![], started: None, unavailable: Some(e) },
        }
        .with_smc()
    }

    fn with_smc(mut self) -> Self {
        if self.smc.is_none() {
            self.smc = Smc::open();
        }
        self
    }

    pub fn with_source(source: Box<dyn EnergySource + Send>) -> Self {
        Self { source: Some(source), smc: None, power_samples: vec![], started: None, unavailable: None }
    }

    /// Read the system-power key now and keep the reading for the interval. Called at `start` and `stop`, and
    /// by a caller that wants more points inside a long interval.
    pub fn sample_system_power(&mut self) {
        if let Some(w) = self.smc.as_ref().and_then(Smc::system_power_watts) {
            self.power_samples.push(w);
        }
    }

    pub fn start(&mut self) {
        self.started = Some(Instant::now());
        self.power_samples.clear();
        self.sample_system_power();
        if let Some(source) = self.source.as_mut() {
            if let Err(e) = source.start() {
                self.unavailable = Some(e);
            }
        }
    }

    /// End the interval started by `start`.
    pub fn stop(&mut self) -> Result<Energy, Unavailable> {
        self.sample_system_power();
        let seconds = self.started.take().map_or(0.0, |t| t.elapsed().as_secs_f64());
        if let Some(e) = self.unavailable.take() {
            return Err(e);
        }
        let source = self.source.as_mut().ok_or_else(|| Unavailable::new("no energy source"))?;
        let channels = source.stop()?;
        let mut energy = Self::fold(&channels, seconds);
        energy.system_watts = (!self.power_samples.is_empty())
            .then(|| self.power_samples.iter().map(|&w| w as f64).sum::<f64>() / self.power_samples.len() as f64);
        Ok(energy)
    }

    /// Fold channels into components. Two channels can describe the GPU (`GPU` and `GPU Energy`): the larger
    /// one is kept, because adding them would count the GPU twice. A CPU or DRAM figure of exactly zero over an
    /// interval long enough to show movement is a counter that does not move, not a reading, and is dropped.
    pub fn fold(channels: &[ChannelEnergy], seconds: f64) -> Energy {
        let mut e = Energy { cpu: None, gpu: None, ane: None, dram: None, seconds, system_watts: None };
        for c in channels {
            let Some(component) = classify(&c.name) else { continue };
            let slot = match component {
                Component::Cpu => &mut e.cpu,
                Component::Gpu => &mut e.gpu,
                Component::Ane => &mut e.ane,
                Component::Dram => &mut e.dram,
            };
            *slot = Some(match component {
                Component::Gpu => slot.unwrap_or(0.0).max(c.joules),
                _ => slot.unwrap_or(0.0) + c.joules,
            });
        }
        if seconds >= FROZEN_AFTER_SECONDS {
            if e.cpu == Some(0.0) {
                e.cpu = None;
            }
            if e.dram == Some(0.0) {
                e.dram = None;
            }
            // The GPU channel is live, but about one interval in ten it reads exactly 0 (plan §5, Phase 4 gate fix):
            // a missed reading, since an idle GPU draws about 1 W here. Callers see "unavailable" and may measure again.
            if e.gpu == Some(0.0) {
                e.gpu = None;
            }
        }
        e
    }
}

/// The length of an interval as a duration, for callers that only have one.
pub fn seconds(d: Duration) -> f64 {
    d.as_secs_f64()
}
