//! The reader of the power cross-check (plan task 13.4; FR-99, Spec §10): the output of `powermetrics` (which needs
//! administrator rights, so the owner runs `scripts/powermetrics-check.sh` with sudo) beside the figures the engine's
//! own meter read without rights, for the same runs. It reports the two side by side; Requirements set no bar for
//! their agreement, so this judges nothing.

use std::fmt::Write;

/// One `powermetrics` sample (one interval), milliwatts.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// When the interval ended, seconds since the epoch.
    pub end_epoch: i64,
    pub cpu_mw: Option<f64>,
    pub gpu_mw: Option<f64>,
    pub ane_mw: Option<f64>,
    pub combined_mw: Option<f64>,
}

/// One run of the engine: its window and what its meter read (watts).
#[derive(Debug, Clone, PartialEq)]
pub struct EngineRun {
    pub start: i64,
    pub end: i64,
    pub package_watts: Option<f64>,
    pub gpu_watts: Option<f64>,
    pub system_watts: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub run: usize,
    pub seconds: i64,
    /// `powermetrics` samples that ended inside the run's window.
    pub samples: usize,
    pub powermetrics_cpu_watts: Option<f64>,
    pub powermetrics_gpu_watts: Option<f64>,
    pub powermetrics_package_watts: Option<f64>,
    pub engine_package_watts: Option<f64>,
    pub engine_gpu_watts: Option<f64>,
    pub engine_system_watts: Option<f64>,
}

/// Seconds since the epoch of "Sun Dec  7 10:00:01 2026 +0700".
fn epoch(text: &str) -> Option<i64> {
    let t: Vec<&str> = text.split_whitespace().collect();
    if t.len() < 6 {
        return None;
    }
    let month = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"].iter().position(|m| *m == t[1])? as i64 + 1;
    let day: i64 = t[2].parse().ok()?;
    let year: i64 = t[4].parse().ok()?;
    let mut hms = t[3].split(':').map(|x| x.parse::<i64>().ok());
    let (h, m, s) = (hms.next()??, hms.next()??, hms.next()??);
    let zone = t[5];
    let sign = if zone.starts_with('-') { -1 } else { 1 };
    let digits = zone.trim_start_matches(['+', '-']);
    let offset = sign * (digits.get(0..2)?.parse::<i64>().ok()? * 3600 + digits.get(2..4)?.parse::<i64>().ok()? * 60);
    // days from the civil date (proleptic Gregorian)
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(days * 86400 + h * 3600 + m * 60 + s - offset)
}

fn milliwatts(line: &str, key: &str) -> Option<f64> {
    line.strip_prefix(key)?.split_whitespace().next()?.parse().ok()
}

pub fn parse_powermetrics(text: &str) -> Result<Vec<Sample>, String> {
    let mut samples: Vec<Sample> = Vec::new();
    let mut seen_gpu = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("*** Sampled system activity (") {
            let when = rest.split(')').next().unwrap_or("");
            let end_epoch = epoch(when).ok_or_else(|| format!("not a powermetrics time: {when:?}"))?;
            samples.push(Sample { end_epoch, cpu_mw: None, gpu_mw: None, ane_mw: None, combined_mw: None });
            seen_gpu = false;
            continue;
        }
        let Some(s) = samples.last_mut() else { continue };
        if let Some(v) = milliwatts(line, "CPU Power:") {
            s.cpu_mw = Some(v);
        } else if let Some(v) = milliwatts(line, "ANE Power:") {
            s.ane_mw = Some(v);
        } else if let Some(v) = line.strip_prefix("Combined Power (CPU + GPU + ANE):").and_then(|r| r.split_whitespace().next()).and_then(|x| x.parse().ok()) {
            s.combined_mw = Some(v);
        } else if let Some(v) = milliwatts(line, "GPU Power:") {
            // printed twice a sample; the processor section's comes first
            if !seen_gpu {
                s.gpu_mw = Some(v);
                seen_gpu = true;
            }
        }
    }
    if samples.is_empty() {
        return Err("no powermetrics samples in the input (is this the output of `powermetrics --samplers cpu_power,gpu_power`?)".into());
    }
    Ok(samples)
}

/// The watts after `key` in `line` ("GPU power 10.50 W"), or `None` for "unavailable" or a missing key.
fn watts(line: &str, key: &str) -> Option<f64> {
    let rest = line.split(key).nth(1)?;
    let mut words = rest.split_whitespace();
    let value: f64 = words.next()?.trim_end_matches(',').parse().ok()?;
    (words.next()?.trim_end_matches([',', ';']) == "W").then_some(value)
}

pub fn parse_engine_stats(text: &str) -> Result<Vec<EngineRun>, String> {
    let mut runs: Vec<EngineRun> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("window:") {
            let mut n = rest.split_whitespace().map(|x| x.parse::<i64>());
            let (Some(Ok(start)), Some(Ok(end))) = (n.next(), n.next()) else { return Err(format!("not a window line: {line:?}")) };
            runs.push(EngineRun { start, end, package_watts: None, gpu_watts: None, system_watts: None });
        } else if line.starts_with("stats: package power") {
            let Some(r) = runs.last_mut() else { return Err("a power line comes before any window line".into()) };
            r.package_watts = watts(line, "package power ");
            r.gpu_watts = watts(line, "GPU power ");
            r.system_watts = watts(line, "system power ");
        }
    }
    if runs.is_empty() {
        return Err("no window line in the engine's file: the runs cannot be placed in time".into());
    }
    Ok(runs)
}

fn mean(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let v: Vec<f64> = values.flatten().collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// Each run against the `powermetrics` samples whose interval ended inside its window.
pub fn compare(samples: &[Sample], runs: &[EngineRun]) -> Vec<Comparison> {
    runs.iter()
        .enumerate()
        .map(|(i, r)| {
            let inside: Vec<&Sample> = samples.iter().filter(|s| s.end_epoch > r.start && s.end_epoch <= r.end + 1).collect();
            let w = |f: fn(&Sample) -> Option<f64>| mean(inside.iter().map(|s| f(s))).map(|mw| mw / 1000.0);
            Comparison {
                run: i + 1,
                seconds: r.end - r.start,
                samples: inside.len(),
                powermetrics_cpu_watts: w(|s| s.cpu_mw),
                powermetrics_gpu_watts: w(|s| s.gpu_mw),
                powermetrics_package_watts: w(|s| s.combined_mw),
                engine_package_watts: r.package_watts,
                engine_gpu_watts: r.gpu_watts,
                engine_system_watts: r.system_watts,
            }
        })
        .collect()
}

pub fn render(comparisons: &[Comparison]) -> String {
    let mut o = String::new();
    let show = |w: Option<f64>| w.map_or("unavailable".to_owned(), |w| format!("{w:.2} W"));
    let ratio = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) if b > 0.0 => format!("{:.2}", a / b),
        _ => "n/a".to_owned(),
    };
    let _ = writeln!(o, "Power cross-check: the engine's meter (IOReport, SMC; no rights) against powermetrics (administrator rights), per run");
    for c in comparisons {
        let _ = writeln!(o, "run {} ({} s):", c.run, c.seconds);
        if c.samples == 0 {
            let _ = writeln!(o, "  no powermetrics samples ended inside this run's window; nothing to compare");
            continue;
        }
        let _ = writeln!(o, "  powermetrics ({} samples): CPU {}, GPU {}, package (CPU + GPU + ANE) {}", c.samples, show(c.powermetrics_cpu_watts), show(c.powermetrics_gpu_watts), show(c.powermetrics_package_watts));
        let _ = writeln!(o, "  engine meter:             GPU {}, package {}, system {}", show(c.engine_gpu_watts), show(c.engine_package_watts), show(c.engine_system_watts));
        let _ = writeln!(o, "  GPU, engine over powermetrics: {}; package, engine over powermetrics: {}; system over powermetrics' package: {}", ratio(c.engine_gpu_watts, c.powermetrics_gpu_watts), ratio(c.engine_package_watts, c.powermetrics_package_watts), ratio(c.engine_system_watts, c.powermetrics_package_watts));
    }
    let _ = writeln!(o, "The system figure is the whole machine (SMC), so it is expected to be above powermetrics' package figure. Requirements set no bar for the agreement (a ratio of 1.00 is exact): these are reported, not judged.");
    o
}
