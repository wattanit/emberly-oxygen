//! Where a token's time goes (plan task 20.2; FR-99, Spec §14): the dispatches timed in profile mode
//! ([`crate::gpu::Gpu::set_profile`]) are summed per kernel name, with the bytes each read and the bandwidth it
//! reached. A development measurement: it prints a table and records nothing.

pub use crate::gpu::KernelTime;

/// One kernel's row: its calls, GPU seconds and bytes read, over all the entries of that name.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelSummary {
    pub name: String,
    pub calls: usize,
    pub seconds: f64,
    pub bytes: u64,
}

impl KernelSummary {
    /// Gigabytes per second reached, or `None` when the kernel's bytes are not counted.
    pub fn gb_per_s(&self) -> Option<f64> {
        (self.bytes > 0 && self.seconds > 0.0).then(|| self.bytes as f64 / self.seconds / 1e9)
    }
}

/// The entries grouped by kernel name, the longest first.
pub fn summarize(entries: &[KernelTime]) -> Vec<KernelSummary> {
    let mut rows: Vec<KernelSummary> = Vec::new();
    for e in entries {
        match rows.iter_mut().find(|r| r.name == e.name) {
            Some(r) => {
                r.calls += 1;
                r.seconds += e.seconds;
                r.bytes += e.bytes;
            }
            None => rows.push(KernelSummary { name: e.name.clone(), calls: 1, seconds: e.seconds, bytes: e.bytes }),
        }
    }
    rows.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
    rows
}

use std::path::PathBuf;
use std::time::Instant;

use crate::gpu::kernels::Kernels;
use crate::gpu::{Arg, Gpu, Grid};
use crate::model::{Decoder, DecoderOptions, Logits, Weights};

/// What `emberly-oxygen profile` measures.
pub struct Options {
    pub model_dir: PathBuf,
    /// Positions to profile decode at: the prompt of this many tokens, then decode steps after it.
    pub positions: Vec<usize>,
    /// Plain decode steps timed at each position, then profiled steps.
    pub steps: usize,
    pub profiled_steps: usize,
}

const MARGIN: usize = 1024;

/// A fixed pseudo-random token sequence (timing does not depend on what the tokens say, only a little on which
/// experts they pick, and random tokens pick them all).
fn tokens(n: usize, vocab: u64) -> Vec<u32> {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (1000 + x % (vocab - 1000)) as u32
        })
        .collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The read bandwidth of this GPU in GB/s: a kernel that only reads, over the first 2 GiB of the weights file, best
/// of five after a warm-up. The ceiling the kernels' own figures are held against.
pub fn read_bandwidth(gpu: &Gpu, kernels: &Kernels, weights: &Weights) -> Result<f64, String> {
    let threads = 1usize << 20;
    let iterations = 128u32; // 128 words of 16 bytes per thread: 2 GiB in all
    let bytes = threads as u64 * iterations as u64 * 16;
    if (weights.buffer().len() as u64) < bytes {
        return Err("the weights file is smaller than the bandwidth probe's 2 GiB".into());
    }
    let out = gpu.buffer(threads * 4).map_err(|e| e.to_string())?;
    let mut best = f64::MAX;
    for round in 0..6 {
        let mut cmds = gpu.commands().map_err(|e| e.to_string())?;
        cmds.dispatch(kernels.get("read_probe"), &[Arg::Buf(weights.buffer()), Arg::Buf(&out), Arg::U32(iterations)], Grid { groups: threads / 256, threads: 256 });
        cmds.finish().map_err(|e| e.to_string())?;
        let t = gpu.last_timing().ok_or("no timing")?.gpu_seconds;
        if round > 0 {
            best = best.min(t);
        }
    }
    Ok(bytes as f64 / best / 1e9)
}

/// Run the profile and hand each line to `say`.
pub fn run(options: &Options, say: &mut dyn FnMut(String)) -> Result<(), String> {
    let gpu = Gpu::new().map_err(|e| e.to_string())?;
    let kernels = Kernels::new(&gpu).map_err(|e| e.to_string())?;
    let weights = Weights::load(&options.model_dir, &gpu).map_err(|e| e.to_string())?;
    let vocab = weights.config.vocab;
    say(format!("GPU: {}", gpu.name()));
    let ceiling = read_bandwidth(&gpu, &kernels, &weights)?;
    say(format!("measured read bandwidth (a kernel that only reads): {ceiling:.0} GB/s"));
    let longest = options.positions.iter().copied().max().unwrap_or(32) + options.steps + options.profiled_steps + 8;
    let mut decoder = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: longest, margin: MARGIN, budget: None }).map_err(|e| e.to_string())?;
    let chunk = MARGIN + 1;
    for &p in &options.positions {
        say(String::new());
        decoder.reset();
        let prompt = tokens(p, vocab);
        let started = Instant::now();
        decoder.prefill(&prompt, chunk, Logits::Last).map_err(|e| e.to_string())?;
        let secs = started.elapsed().as_secs_f64();
        say(format!("== position {p} ==\nprompt pass: {p} tokens in {secs:.3} s ({:.1} tokens/s)", p as f64 / secs));
        // plain decode steps
        let (mut wall, mut cb_wall, mut busy, mut encode) = (vec![], vec![], vec![], vec![]);
        let next = tokens(options.steps + options.profiled_steps, vocab);
        for &t in &next[..options.steps] {
            let started = Instant::now();
            decoder.step(t).map_err(|e| e.to_string())?;
            wall.push(started.elapsed().as_secs_f64());
            let timing = gpu.last_timing().ok_or("no timing")?;
            cb_wall.push(timing.wall_seconds);
            busy.push(timing.gpu_seconds);
            encode.push(timing.encode_seconds);
        }
        let (w, c, b, e) = (median(&mut wall), median(&mut cb_wall), median(&mut busy), median(&mut encode));
        say(format!(
            "decode: {:.2} ms/token ({:.1} tokens/s); GPU busy {:.2} ms, encoding on the CPU {:.2} ms, outside the GPU {:.2} ms (of which the logits' read-back and the host {:.2} ms)",
            w * 1e3, 1.0 / w, b * 1e3, e * 1e3, (w - b) * 1e3, (w - c) * 1e3
        ));
        // profiled decode steps
        gpu.set_profile(true);
        for &t in &next[options.steps..] {
            decoder.step(t).map_err(|e| e.to_string())?;
        }
        gpu.set_profile(false);
        let entries = gpu.take_profile();
        let n = options.profiled_steps as f64;
        let rows = summarize(&entries);
        let total: f64 = rows.iter().map(|r| r.seconds).sum::<f64>() / n;
        say(format!("per token, by kernel (the sum of the kernels' own GPU times is {:.2} ms in {} dispatches; the rest of the GPU busy time is the gaps between dependent dispatches):", total * 1e3, entries.len() / options.profiled_steps));
        say(format!("{:<24} {:>6} {:>9} {:>6} {:>9} {:>8} {:>8}", "kernel", "calls", "ms/token", "share", "MB/token", "GB/s", "of max"));
        for r in &rows {
            let (mb, gb, of) = match r.gb_per_s() {
                Some(g) => (format!("{:.1}", r.bytes as f64 / n / 1e6), format!("{g:.0}"), format!("{:.0}%", 100.0 * g / ceiling)),
                None => ("-".into(), "-".into(), "-".into()),
            };
            say(format!("{:<24} {:>6} {:>9.3} {:>5.0}% {:>9} {:>8} {:>8}", r.name, r.calls / options.profiled_steps, r.seconds / n * 1e3, 100.0 * r.seconds / n / total, mb, gb, of));
        }
        let counted: u64 = rows.iter().map(|r| r.bytes).sum();
        say(format!("weights and cache read per token (counted kernels): {:.0} MB; at the plain speed that is {:.0} GB/s, {:.0}% of the measured maximum", counted as f64 / n / 1e6, counted as f64 / n / w / 1e9, 100.0 * counted as f64 / n / w / 1e9 / ceiling));
        // the prompt pass, per kernel, for the middle length only
        if p >= 128 && p <= 1024 {
            decoder.reset();
            gpu.set_profile(true);
            decoder.prefill(&prompt, chunk, Logits::Last).map_err(|e| e.to_string())?;
            gpu.set_profile(false);
            let entries = gpu.take_profile();
            let rows = summarize(&entries);
            let total: f64 = rows.iter().map(|r| r.seconds).sum();
            say(format!("the prompt pass of {p} tokens, by kernel (sum of GPU times {:.3} s in {} dispatches):", total, entries.len()));
            for r in rows.iter().take(8) {
                say(format!("{:<24} {:>7} calls {:>9.3} ms {:>5.0}%", r.name, r.calls, r.seconds * 1e3, 100.0 * r.seconds / total));
            }
        }
    }
    Ok(())
}
