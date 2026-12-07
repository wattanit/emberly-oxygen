//! Run statistics (FR-99, FR-21, Spec §9, §10): what a reply cost, as the commands print it on request.
//!
//! Power and energy come from the meter. Package power needs the CPU and the GPU readings, which the operating system
//! gives an ordinary user only for the GPU (plan §5, Phase 1), so it is reported as unavailable, with the GPU's
//! energy and the whole machine's power beside it. The governor's preset and binding limit close the report.

use std::time::Duration;

use crate::meter::{Energy, ThermalState};

#[derive(Debug, Clone)]
pub struct RunStats {
    pub prompt_tokens: usize,
    /// Of the prompt, positions taken from the cache of the turn before (FR-93, FR-99).
    pub reused_tokens: usize,
    /// The time to load the model again when the request found it unloaded after an idle period (FR-98, FR-99).
    pub load_time: Option<Duration>,
    pub generated_tokens: usize,
    /// From receiving the request to choosing the first token: the prompt pass and the first choice.
    pub time_to_first_token: Duration,
    /// From the first token to the last.
    pub decode_time: Duration,
    /// The meter's reading over the generation, or why there is none.
    pub energy: Result<Energy, String>,
    pub thermal_start: ThermalState,
    pub thermal_end: ThermalState,
    pub memory_bytes: Option<u64>,
    /// Time the engine spent, since the request before, reading the previous reply into the cache while idle
    /// (plan task 23.2), and the positions that took. Not counted in the time to first token: work moved out of the
    /// request, not speed (FR-99).
    pub idle_prefill: Duration,
    pub idle_prefill_tokens: usize,
    /// The preset and what its limits cost (FR-97, FR-99).
    pub governor: Option<crate::governor::Report>,
}

impl RunStats {
    /// Tokens after the first, per second after it; `None` with fewer than two tokens.
    pub fn tokens_per_second(&self) -> Option<f64> {
        let after_first = self.generated_tokens.checked_sub(1).filter(|&n| n > 0)?;
        (self.decode_time.as_secs_f64() > 0.0).then(|| after_first as f64 / self.decode_time.as_secs_f64())
    }

    /// The report, one line per topic, for standard error. A figure the system does not give is "unavailable".
    pub fn report(&self) -> String {
        let mut out = format!("stats: {} prompt tokens, {} generated tokens\n", self.prompt_tokens, self.generated_tokens);
        if self.reused_tokens > 0 {
            out += &format!("stats: {} of the prompt tokens reused from the cache\n", self.reused_tokens);
        }
        if self.idle_prefill_tokens > 0 {
            out += &format!("stats: {} positions of the last reply were read into the cache while idle, in {:.3} s outside this request\n", self.idle_prefill_tokens, self.idle_prefill.as_secs_f64());
        }
        if let Some(t) = self.load_time {
            out += &format!("stats: the model had been unloaded while idle and was loaded again in {:.3} s\n", t.as_secs_f64());
        }
        out += &format!("stats: time to first token {:.3} s, ", self.time_to_first_token.as_secs_f64());
        out += &match self.tokens_per_second() {
            Some(v) => format!("generation {v:.1} tokens/s\n"),
            None => "generation speed unavailable (fewer than two tokens)\n".to_owned(),
        };
        match &self.energy {
            Ok(e) => {
                let per_token = |joules: Option<f64>| match joules {
                    Some(j) if self.generated_tokens > 0 => format!("{:.3} J per generated token", j / self.generated_tokens as f64),
                    _ => "unavailable".to_owned(),
                };
                let watts = |w: Option<f64>| w.map_or("unavailable".to_owned(), |w| format!("{w:.2} W"));
                out += &format!(
                    "stats: package power {}, energy {}; GPU power {}, GPU energy {}; system power {}\n",
                    watts(e.package_watts()),
                    per_token(e.package_joules()),
                    watts(e.gpu_watts()),
                    per_token(e.gpu),
                    watts(e.system_watts),
                );
            }
            Err(why) => out += &format!("stats: package power unavailable, energy per token unavailable ({why})\n"),
        }
        out += &format!(
            "stats: thermal state {} at start, {} at end; memory {}\n",
            self.thermal_start,
            self.thermal_end,
            self.memory_bytes.map_or("unavailable".to_owned(), |b| format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)),
        );
        out += &match &self.governor {
            Some(g) => match g.binding.limit {
                Some(l) => format!("stats: preset {}; binding limit: {} held the reply back by {:.2} s in all, which cost {:.1} tokens/s\n", g.preset, l, g.binding.delay.as_secs_f64(), g.binding.speed_lost),
                None => format!("stats: preset {}; binding limit: none\n", g.preset),
            },
            None => "stats: binding limit: none\n".to_owned(),
        };
        out
    }
}
