//! The measuring loop and the rows it makes (FR-8, FR-99, S-7): per engine and workload, one idle reading, a warm-up,
//! then the recorded runs, each request wrapped in the meter. One row per workload turn, each metric as its median,
//! minimum and maximum over the recorded runs.

use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::drivers::{Driver, Reply};
use super::row::{row, spread, Conditions, EngineFacts, Spread};
use super::workload::Workload;
use crate::meter::{thermal_state, Energy, Meter};

#[derive(Debug, Clone, Copy)]
pub struct Plan {
    /// Whole passes through the workload that are run and thrown away.
    pub warmup: usize,
    /// Whole passes that are recorded; the median is over these.
    pub runs: usize,
    /// How long the machine is watched, quiet, before the recorded runs.
    pub idle: Duration,
}

/// What the meter says of the machine doing nothing, just before the runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Idle {
    pub gpu_watts: Option<f64>,
    pub system_watts: Option<f64>,
}

/// One request: the client's figures, the meter's, and the system's.
#[derive(Debug, Clone)]
pub struct Measurement {
    pub reply: Reply,
    pub energy: Result<Energy, String>,
    pub thermal_end: String,
    pub memory_bytes: Option<u64>,
}

pub fn measure_idle(meter: &mut Meter, length: Duration) -> Idle {
    meter.start();
    std::thread::sleep(length);
    match meter.stop() {
        Ok(e) => Idle { gpu_watts: e.gpu_watts(), system_watts: e.system_watts },
        Err(_) => Idle { gpu_watts: None, system_watts: None },
    }
}

/// Every turn of the workload once, in order, each wrapped in the meter.
fn pass(driver: &mut dyn Driver, meter: &mut Meter, workload: &Workload) -> Result<Vec<Measurement>, String> {
    let mut out = vec![];
    for index in 0..workload.turns.len() {
        meter.sample_system_power();
        meter.start();
        let reply = driver.chat(&workload.messages(index), workload.max_new_tokens);
        let energy = meter.stop().map_err(|e| e.to_string());
        let reply = reply.map_err(|e| format!("{} turn {}: {e}", workload.id, index + 1))?;
        out.push(Measurement { reply, energy, thermal_end: thermal_state().to_string(), memory_bytes: driver.memory_bytes() });
    }
    Ok(out)
}

/// Runs the plan for one engine on one workload; the rows of its turns.
pub fn run_workload(driver: &mut dyn Driver, meter: &mut Meter, workload: &Workload, plan: Plan, conditions: &Conditions) -> Result<Vec<Value>, String> {
    for _ in 0..plan.warmup {
        pass(driver, meter, workload)?;
    }
    let idle = measure_idle(meter, plan.idle);
    let mut passes = vec![];
    for _ in 0..plan.runs {
        passes.push(pass(driver, meter, workload)?);
    }
    let facts = driver.facts();
    Ok((0..workload.turns.len())
        .map(|turn| {
            let runs: Vec<&Measurement> = passes.iter().map(|p| &p[turn]).collect();
            turn_row(conditions, &facts, workload, turn, idle, &runs)
        })
        .collect())
}

fn spread_of(values: impl Iterator<Item = Option<f64>>) -> Option<Spread> {
    let values: Option<Vec<f64>> = values.collect();
    spread(&values?)
}

/// The row of one turn from its recorded runs. A metric the system did not give in every run is left out of the
/// results and named under `unavailable`, never filled with a zero (FR-99).
pub fn turn_row(conditions: &Conditions, facts: &EngineFacts, workload: &Workload, turn: usize, idle: Idle, runs: &[&Measurement]) -> Value {
    let energy = |f: fn(&Energy) -> Option<f64>| spread_of(runs.iter().map(|m| m.energy.as_ref().ok().and_then(f)));
    let candidates: Vec<(&str, Option<Spread>)> = vec![
        ("time_to_first_token_s", spread_of(runs.iter().map(|m| Some(m.reply.first_token.as_secs_f64())))),
        ("tokens_per_second", spread_of(runs.iter().map(|m| m.reply.tokens_per_second()))),
        ("completion_tokens", spread_of(runs.iter().map(|m| Some(m.reply.tokens as f64)))),
        ("gpu_joules", energy(|e| e.gpu)),
        ("gpu_watts", energy(Energy::gpu_watts)),
        ("package_watts", energy(Energy::package_watts)),
        ("system_watts", energy(|e| e.system_watts)),
        ("memory_bytes", spread_of(runs.iter().map(|m| m.memory_bytes.map(|b| b as f64)))),
    ];
    let unavailable: Vec<&str> = candidates.iter().filter(|(_, s)| s.is_none()).map(|(name, _)| *name).collect();
    let results: Vec<(&str, Spread)> = candidates.iter().filter_map(|(name, s)| s.map(|s| (*name, s))).collect();
    let first = runs.first().map(|m| &m.reply);
    let same_text = runs.windows(2).all(|w| w[0].reply.text == w[1].reply.text);
    // the hottest state seen at the end of any run
    let thermal_end = ["nominal", "fair", "serious", "critical"].into_iter().rev().find(|s| runs.iter().any(|m| m.thermal_end == *s)).unwrap_or("unknown");
    let fields = json!({
        "workload": workload.id,
        "turn": turn + 1,
        "turns": workload.turns.len(),
        "target_prompt_tokens": workload.turns[turn].target_tokens,
        "prompt_tokens": first.and_then(|r| r.prompt_tokens),
        "max_new_tokens": workload.max_new_tokens,
        "idle_gpu_watts": idle.gpu_watts,
        "idle_system_watts": idle.system_watts,
        "thermal_end": thermal_end,
        "memory": "physical footprint of the engine's process, after each request",
        "reasoning_seen": runs.iter().any(|m| m.reply.reasoning_seen),
        "text_identical_across_runs": same_text,
        "reply_head": first.map(|r| r.text.chars().take(80).collect::<String>()),
        "unavailable": unavailable,
    });
    row(conditions, facts, fields, &results)
}

/// The rows as the lines of the record. A dry run prints them and appends nothing; otherwise they are appended to
/// `path` in one write, and what was done is returned.
pub fn write_rows(rows: &[Value], path: &Path, dry_run: bool) -> Result<String, String> {
    let lines: String = rows.iter().map(|r| format!("{r}\n")).collect();
    if dry_run {
        return Ok(format!("dry run, not appended to {}:\n{lines}", path.display()));
    }
    use std::io::Write;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(lines.as_bytes()))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("appended {} rows to {}\n", rows.len(), path.display()))
}

/// The sustained chat (FR-8, FR-94, Spec §12): the workload's conversation, turn after turn and again from its first
/// turn, until `duration` has passed, each request wrapped in the meter. One row for the engine: every request as a
/// sample in order, and the speed of the first and last `window` against the whole run, which is the heat building up.
/// It stops early, saying why, when the thermal state reaches *critical* (the machine's own limit), and the row says so.
pub fn run_sustained(driver: &mut dyn Driver, meter: &mut Meter, workload: &Workload, duration: Duration, window: Duration, conditions: &Conditions) -> Result<Value, String> {
    // one unrecorded request, so that the first sample is not the cold start of the engine
    driver.chat(&workload.messages(0), workload.max_new_tokens)?;
    let thermal_at_start = thermal_state().to_string();
    let begin = Instant::now();
    let mut samples: Vec<(f64, usize, Measurement)> = vec![];
    let mut stopped = "the time was up".to_owned();
    'chat: loop {
        for turn in 0..workload.turns.len() {
            if begin.elapsed() >= duration {
                break 'chat;
            }
            let at = begin.elapsed().as_secs_f64();
            meter.sample_system_power();
            meter.start();
            let reply = driver.chat(&workload.messages(turn), workload.max_new_tokens);
            let energy = meter.stop().map_err(|e| e.to_string());
            let reply = reply.map_err(|e| format!("{} at {:.0} s, turn {}: {e}", workload.id, at, turn + 1))?;
            let m = Measurement { reply, energy, thermal_end: thermal_state().to_string(), memory_bytes: driver.memory_bytes() };
            let critical = m.thermal_end == "critical";
            samples.push((at, turn + 1, m));
            if critical {
                stopped = format!("the thermal state reached critical after {:.0} s", begin.elapsed().as_secs_f64());
                break 'chat;
            }
        }
    }
    Ok(sustained_row(conditions, &driver.facts(), workload, duration, window, &thermal_at_start, &stopped, begin.elapsed(), &samples))
}

/// The row of one engine's sustained chat from its samples (`at` seconds from the start, turn, measurement).
#[allow(clippy::too_many_arguments)]
pub fn sustained_row(conditions: &Conditions, facts: &EngineFacts, workload: &Workload, planned: Duration, window: Duration, thermal_at_start: &str, stopped: &str, ran: Duration, samples: &[(f64, usize, Measurement)]) -> Value {
    let speed = |m: &Measurement| m.reply.tokens_per_second();
    let all: Vec<f64> = samples.iter().filter_map(|(_, _, m)| speed(m)).collect();
    let first_end = window.as_secs_f64();
    let last_start = ran.as_secs_f64() - window.as_secs_f64();
    let in_window = |keep: &dyn Fn(f64) -> bool| -> Vec<f64> { samples.iter().filter(|(at, _, _)| keep(*at)).filter_map(|(_, _, m)| speed(m)).collect() };
    let first = in_window(&|at| at < first_end);
    let last = in_window(&|at| at >= last_start);
    let gpu: Vec<f64> = samples.iter().filter_map(|(_, _, m)| m.energy.as_ref().ok().and_then(Energy::gpu_watts)).collect();
    let package: Vec<f64> = samples.iter().filter_map(|(_, _, m)| m.energy.as_ref().ok().and_then(Energy::package_watts)).collect();
    let mut results: Vec<(&str, Spread)> = vec![];
    for (name, values) in [("tokens_per_second", &all), ("first_window_tokens_per_second", &first), ("last_window_tokens_per_second", &last), ("gpu_watts", &gpu), ("package_watts", &package)] {
        if let Some(s) = spread(values) {
            results.push((name, s));
        }
    }
    let memory: Vec<f64> = samples.iter().filter_map(|(_, _, m)| m.memory_bytes.map(|b| b as f64)).collect();
    if let Some(s) = spread(&memory) {
        results.push(("memory_bytes", s));
    }
    let order = ["nominal", "fair", "serious", "critical"];
    let hottest = order.into_iter().rev().find(|s| samples.iter().any(|(_, _, m)| m.thermal_end == *s)).unwrap_or("unknown");
    let mut at_state = serde_json::Map::new();
    for state in order {
        let n = samples.iter().filter(|(_, _, m)| m.thermal_end == state).count();
        at_state.insert(state.to_owned(), json!(n));
    }
    let series: Vec<Value> = samples
        .iter()
        .map(|(at, turn, m)| {
            json!({
                "at_s": (at * 10.0).round() / 10.0,
                "turn": turn,
                "tokens_per_second": speed(m),
                "time_to_first_token_s": m.reply.first_token.as_secs_f64(),
                "completion_tokens": m.reply.tokens,
                "gpu_watts": m.energy.as_ref().ok().and_then(Energy::gpu_watts),
                "thermal_end": m.thermal_end,
            })
        })
        .collect();
    let fields = json!({
        "workload": workload.id,
        "planned_seconds": planned.as_secs(),
        "ran_seconds": ran.as_secs_f64().round(),
        "window_seconds": window.as_secs(),
        "requests": samples.len(),
        "turns": workload.turns.len(),
        "max_new_tokens": workload.max_new_tokens,
        "stopped_because": stopped,
        "thermal_at_start": thermal_at_start,
        "thermal_hottest": hottest,
        "requests_ending_at_state": at_state,
        "memory": "physical footprint of the engine's process, after each request",
        "samples": series,
    });
    row(conditions, facts, fields, &results)
}
