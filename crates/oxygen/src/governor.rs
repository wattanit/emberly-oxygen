//! The governor (Spec §9; FR-94 to FR-97, FR-99): a thermal limit, a power limit and a speed cap, kept by the one
//! control macOS leaves a program, a delay between tokens, which lets the chip idle down between steps. With no limit
//! binding the delay is zero. The state machine here is pure: the caller gives it samples (the thermal state and the
//! power, every 250 ms) and the clock, and asks for the delay before the next token, so its behaviour is tested with a
//! fake clock. A delay never changes which token is chosen (S-6, S-21).

use std::collections::VecDeque;
use std::time::Duration;

use crate::meter::ThermalState;

/// The presets' names, the first being the default (FR-94, FR-95).
pub const PRESET_NAMES: [&str; 4] = ["balanced", "cool", "battery", "max"];

/// What `balanced` draws on a short chat: the mean of three 1,800-token replies, whose GPU power read 20.8, 21.2 and
/// 22.7 W (plan §5, Phase 24). The meter gives no package figure on this machine without root, so the governor's
/// power is the package power where the meter has it and the GPU's otherwise; `cool` holds half of this, `battery` a third
/// (10.75 W and 7.2 W: the owner's decision of 2026-12-07). Their thermal limit stays at *fair*, also the owner's choice.
pub const BALANCED_WATTS: f64 = 21.5;

/// The values a governor keeps. `None` is no limit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// Slow down at this thermal state or above.
    pub thermal: ThermalState,
    /// Average power, in watts, over the last few seconds.
    pub power_watts: Option<f64>,
    /// Tokens per second, averaged over a reply.
    pub speed_cap: Option<f64>,
}

/// The comfort settings of an engine: the preset they began from and the values in force.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comfort {
    pub preset: &'static str,
    pub limits: Limits,
}

impl Default for Comfort {
    fn default() -> Self {
        Comfort::preset("balanced").expect("balanced is a preset")
    }
}

impl Comfort {
    /// A preset by name; an unknown name is an error that lists the names.
    pub fn preset(name: &str) -> Result<Comfort, String> {
        let (name, limits) = match name {
            "balanced" => ("balanced", Limits { thermal: ThermalState::Serious, power_watts: None, speed_cap: None }),
            "cool" => ("cool", Limits { thermal: ThermalState::Fair, power_watts: Some(BALANCED_WATTS / 2.0), speed_cap: None }),
            "battery" => ("battery", Limits { thermal: ThermalState::Fair, power_watts: Some(BALANCED_WATTS / 3.0), speed_cap: None }),
            "max" => ("max", Limits { thermal: ThermalState::Critical, power_watts: None, speed_cap: None }),
            other => return Err(format!("unknown preset `{other}`: the presets are {}", PRESET_NAMES.join(", "))),
        };
        Ok(Comfort { preset: name, limits })
    }

    /// A thermal state by name, as the command line and the file give it.
    pub fn thermal_from_name(name: &str) -> Result<ThermalState, String> {
        match name {
            "nominal" => Ok(ThermalState::Nominal),
            "fair" => Ok(ThermalState::Fair),
            "serious" => Ok(ThermalState::Serious),
            "critical" => Ok(ThermalState::Critical),
            other => Err(format!("unknown thermal limit `{other}`: it is one of nominal, fair, serious, critical")),
        }
    }
}

/// The limit that held a reply back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    Thermal,
    Power,
    SpeedCap,
}

impl std::fmt::Display for Limit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Limit::Thermal => "thermal limit",
            Limit::Power => "power limit",
            Limit::SpeedCap => "speed cap",
        })
    }
}

/// The tuning of the controller: initial values, tuned with use (Spec §9).
#[derive(Debug, Clone, Copy)]
pub struct Params {
    /// Samples are taken this far apart.
    pub interval: Duration,
    /// The thermal delay grows and shrinks by this much per sample.
    pub thermal_step: Duration,
    /// Samples below the thermal limit in a row before the delay begins to shrink (the hysteresis).
    pub calm_samples: usize,
    /// Power samples averaged: the last few seconds.
    pub power_window: usize,
    /// The power delay moves by this many milliseconds per 100% of overshoot, at most `power_step_max`.
    pub power_gain_ms: f64,
    pub power_step_max: Duration,
    /// No delay is longer than this.
    pub delay_max: Duration,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            interval: Duration::from_millis(250),
            thermal_step: Duration::from_millis(20),
            calm_samples: 8,
            power_window: 16,
            power_gain_ms: 200.0,
            power_step_max: Duration::from_millis(100),
            delay_max: Duration::from_secs(2),
        }
    }
}

/// One reading of the machine.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    /// Time since the governor began.
    pub at: Duration,
    pub thermal: ThermalState,
    /// The meter's power over the last interval, when it has one.
    pub watts: Option<f64>,
}

/// What a reply's limits cost (FR-97, FR-99).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Binding {
    /// The limit that held the most delay, or `None` when no delay was added.
    pub limit: Option<Limit>,
    /// All the delay added.
    pub delay: Duration,
    /// The speed with no delay minus the speed achieved, in tokens per second (0 when nothing was held back).
    pub speed_lost: f64,
}

/// What a request's governor did, for the stats and the server's `x_oxygen` (FR-97, FR-99).
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub preset: String,
    pub limits: Limits,
    pub binding: Binding,
}

#[derive(Debug, Clone)]
pub struct Governor {
    limits: Limits,
    params: Params,
    last_sample: Option<Duration>,
    thermal_delay: Duration,
    calm: usize,
    power_delay: Duration,
    power: VecDeque<f64>,
    held: [Duration; 3],
}

impl Governor {
    pub fn new(limits: Limits, params: Params) -> Self {
        Governor { limits, params, last_sample: None, thermal_delay: Duration::ZERO, calm: 0, power_delay: Duration::ZERO, power: VecDeque::new(), held: [Duration::ZERO; 3] }
    }

    /// Whether a sample is due at `now`.
    pub fn due(&self, now: Duration) -> bool {
        self.last_sample.is_none_or(|t| now.saturating_sub(t) >= self.params.interval)
    }

    /// Takes a sample: lengthens the thermal delay step by step at or above the limit, shortens it (after the
    /// hysteresis) below it, and moves the power delay to keep the averaged power at or below its limit.
    pub fn sample(&mut self, s: Sample) {
        self.last_sample = Some(s.at);
        let p = &self.params;
        if s.thermal >= self.limits.thermal {
            self.calm = 0;
            self.thermal_delay = (self.thermal_delay + p.thermal_step).min(p.delay_max);
        } else {
            self.calm += 1;
            if self.calm >= p.calm_samples {
                self.thermal_delay = self.thermal_delay.saturating_sub(p.thermal_step);
            }
        }
        if let (Some(limit), Some(w)) = (self.limits.power_watts, s.watts) {
            self.power.push_back(w);
            while self.power.len() > p.power_window {
                self.power.pop_front();
            }
            let average = self.power.iter().sum::<f64>() / self.power.len() as f64;
            let max_ms = p.power_step_max.as_secs_f64() * 1000.0;
            if average > limit {
                let step = (p.power_gain_ms * (average / limit - 1.0)).clamp(1.0, max_ms);
                self.power_delay = (self.power_delay + Duration::from_secs_f64(step / 1000.0)).min(p.delay_max);
            } else if average < 0.95 * limit {
                // under the limit by more than the dead band: give the delay back in proportion, a step shorter than going up
                let step = (p.power_gain_ms * (1.0 - average / limit) / 2.0).clamp(1.0, max_ms / 2.0);
                self.power_delay = self.power_delay.saturating_sub(Duration::from_secs_f64(step / 1000.0));
            }
        }
    }

    /// The delay to wait before the next token, after `tokens` tokens in `elapsed` since the reply's first (waits
    /// included). It is the longest of the three limits' delays, and is charged to that limit.
    pub fn next_delay(&mut self, tokens: usize, elapsed: Duration) -> Duration {
        let cap = match self.limits.speed_cap {
            Some(cap) if cap > 0.0 => Duration::from_secs_f64((tokens as f64 / cap - elapsed.as_secs_f64()).max(0.0)),
            _ => Duration::ZERO,
        };
        let choices = [(Limit::Thermal, self.thermal_delay), (Limit::Power, self.power_delay), (Limit::SpeedCap, cap)];
        let (limit, delay) = choices.iter().copied().fold((Limit::Thermal, Duration::ZERO), |best, c| if c.1 > best.1 { c } else { best });
        let delay = delay.min(self.params.delay_max);
        if !delay.is_zero() {
            self.held[limit as usize] += delay;
        }
        delay
    }

    /// The reply's cost: `tokens` generated in `elapsed` (waits included, from the first token).
    pub fn binding(&self, tokens: usize, elapsed: Duration) -> Binding {
        let delay: Duration = self.held.iter().sum();
        if delay.is_zero() {
            return Binding { limit: None, delay, speed_lost: 0.0 };
        }
        let limit = [Limit::Thermal, Limit::Power, Limit::SpeedCap].into_iter().max_by_key(|l| self.held[*l as usize]);
        let rate = |t: Duration| if t.as_secs_f64() > 0.0 { tokens.saturating_sub(1) as f64 / t.as_secs_f64() } else { 0.0 };
        let free = rate(elapsed.saturating_sub(delay));
        Binding { limit, delay, speed_lost: (free - rate(elapsed)).max(0.0) }
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }
}

/// Waits `delay` in short slices so that a cancel is seen within one slice (FR-98: a timed wait, no spinning).
pub fn wait(delay: Duration, cancelled: &dyn Fn() -> bool) {
    let slice = Duration::from_millis(20);
    let end = std::time::Instant::now() + delay;
    loop {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() || cancelled() {
            return;
        }
        std::thread::sleep(left.min(slice));
    }
}
