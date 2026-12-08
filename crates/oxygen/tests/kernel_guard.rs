//! The kernel guard (plan task 20.4; S-17, S-18, Spec §17): on the real model, the logits of the four shortest
//! prompts (the whole english and thai categories: `english-short`, `english-medium`, `thai-short`, `thai-medium`)
//! against the stored same-weights reference, pooled by category and within the alpha.4 marks (a category's marks
//! are for its pooled figures: `thai-short` alone has a median error above the Thai mark and the pool does not),
//! and the first 32 greedy tokens of each equal to the stored continuation (a difference is tolerated only
//! where the reference's own top two logits were closer than the category's largest-error mark, S-18's rule). It
//! reads the stored references and runs no reference and no quality run: seconds. It lets a kernel change be found
//! at the gate, not at the pre-release run. Needs `models/gemma-4-26b-a4b-it` and the references in
//! `$OXYGEN_REFERENCES` (default `~/emberly-oxygen-references`); without them it says SKIPPED, unless
//! `OXYGEN_REQUIRE_REFERENCES` is set (the fast tier sets it).

use std::path::PathBuf;

use emberly_oxygen::gpu::kernels::Kernels;
use emberly_oxygen::model::{Decoder, DecoderOptions, Logits, Weights};
use emberly_oxygen::quality::{position_measures, summarize, Marks, ReferenceSet};

mod hardware;
use hardware::{gpu, hardware};

const PROMPTS: [&str; 4] = ["english-short", "english-medium", "thai-short", "thai-medium"];
const GREEDY: usize = 32;
const MARGIN: usize = 1024;

fn model() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/gemma-4-26b-a4b-it")
}

fn references() -> Option<PathBuf> {
    let dir = std::env::var_os("OXYGEN_REFERENCES").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("emberly-oxygen-references")))?;
    dir.join("same-weights").is_dir().then_some(dir.join("same-weights"))
}

/// Run the guard; `fault` is put in every layer first (a negative control). `Err` says which mark was missed.
fn guard(fault: Option<emberly_oxygen::model::Fault>) -> Result<Option<String>, String> {
    let Some(gpu) = gpu() else { return Ok(None) };
    let Some(dir) = references() else {
        let message = "the stored same-weights references are missing (set OXYGEN_REFERENCES)";
        if std::env::var_os("OXYGEN_REQUIRE_REFERENCES").is_some_and(|v| v != "0") {
            return Err(message.into());
        }
        eprintln!("SKIPPED: {message}; the kernel guard did not run");
        return Ok(None);
    };
    let set = ReferenceSet::open(&dir).map_err(|e| e.to_string())?;
    let kernels = Kernels::new(&gpu).map_err(|e| e.to_string())?;
    let weights = Weights::load(&model(), &gpu).map_err(|e| format!("{e}; the model is models/gemma-4-26b-a4b-it"))?;
    let marks = Marks::alpha4();
    let mut report = String::new();
    // per category: the pooled positions' rows from the reference and from the engine
    let mut pooled: Vec<(String, Vec<usize>, Vec<Vec<f32>>, Vec<Vec<f32>>)> = Vec::new();
    for id in PROMPTS {
        let k = set.entries().iter().position(|e| e.id == id).ok_or(format!("the reference has no prompt {id}"))?;
        let e = &set.entries()[k];
        let mark = marks.category(&e.category).ok_or(format!("no marks for category {}", e.category))?;
        let need = e.prompt.len() + e.continuation.len();
        let new_decoder = || -> Result<Decoder, String> {
            let mut d = Decoder::new(&gpu, &kernels, &weights, DecoderOptions { context: need, margin: MARGIN, budget: None }).map_err(|e| e.to_string())?;
            if let Some(f) = fault {
                d.inject(f).map_err(|e| e.to_string())?;
            }
            Ok(d)
        };
        // the logits at the stored positions, from one prompt pass over the prompt and the continuation but its last token
        let mut sequence = e.prompt.clone();
        sequence.extend(&e.continuation[..e.continuation.len() - 1]);
        let positions = set.positions(k);
        let want = set.rows(k).map_err(|e| e.to_string())?;
        let all = new_decoder()?.prefill(&sequence, MARGIN + 1, Logits::All).map_err(|e| e.to_string())?;
        let got: Vec<Vec<f32>> = positions.iter().map(|&p| all[p].clone()).collect();
        let own = summarize(&position_measures(&positions, &want, &got));
        report += &format!("  {id}: {} positions, top token {:.4}, largest error {:.3}, median {:.3}\n", own.positions, own.top_token_share, own.largest_logit_error, own.median_logit_error);
        let slot = match pooled.iter().position(|p| p.0 == e.category) {
            Some(i) => i,
            None => {
                pooled.push((e.category.clone(), vec![], vec![], vec![]));
                pooled.len() - 1
            }
        };
        let row = e.prompt.len() - 1;
        // the first GREEDY tokens of the engine's own continuation against the stored one
        let mut d = new_decoder()?;
        let mut logits = d.prefill(&e.prompt, MARGIN + 1, Logits::Last).map_err(|e| e.to_string())?.pop().ok_or("no logits")?;
        for i in 0..GREEDY {
            let token = emberly_oxygen::greedy(&logits);
            if token != e.continuation[i] {
                let stored = &want[row + i];
                let gap = position_measures(&[0], std::slice::from_ref(stored), std::slice::from_ref(stored))[0].reference_gap;
                if gap >= mark.largest_error {
                    return Err(format!("{id}: greedy token {i} is {token}, the stored one is {}, and the reference's top two logits were {gap:.3} apart (not a near-tie)\n{report}", e.continuation[i]));
                }
                report += &format!("{id}: greedy token {i} differs at a near-tie (the reference's top two logits {gap:.3} apart)\n");
                break;
            }
            logits = d.step(token).map_err(|e| e.to_string())?;
        }
        let (_, ps, ws, gs) = &mut pooled[slot];
        ps.extend(positions);
        ws.extend(want);
        gs.extend(got);
    }
    for (category, positions, want, got) in &pooled {
        let mark = marks.category(category).ok_or(format!("no marks for category {category}"))?;
        let m = summarize(&position_measures(positions, want, got));
        report += &format!("{category}: {} positions, top token {:.4}, largest error {:.3}, median {:.3}, mean KL {:.2e}, largest KL {:.2e}\n", m.positions, m.top_token_share, m.largest_logit_error, m.median_logit_error, m.mean_kl, m.largest_kl);
        let miss = |what: &str, got: f64, bound: String| Err(format!("{category}: {what} is {got:.4}, the mark is {bound}\n{report}"));
        if m.top_token_share < mark.top_token_floor {
            return miss("the top-token share", m.top_token_share, format!("at least {}", mark.top_token_floor));
        }
        for (what, value, bound) in [
            ("the largest logit error", m.largest_logit_error, mark.largest_error),
            ("the median logit error", m.median_logit_error, mark.median_error),
            ("the mean KL", m.mean_kl, mark.mean_kl),
            ("the largest KL", m.largest_kl, mark.largest_kl),
        ] {
            if !(value <= bound) {
                return miss(what, value, format!("within {bound}"));
            }
        }
    }
    Ok(Some(report))
}

#[test]
fn s17_s18_the_real_model_holds_the_marks_on_the_english_and_thai_categories() {
    let _hw = hardware();
    match guard(None) {
        Ok(Some(report)) => println!("{report}"),
        Ok(None) => {}
        Err(e) => panic!("the kernel guard failed: {e}"),
    }
}

#[test]
fn s17_the_guard_fails_on_a_deliberately_wrong_kernel() {
    let _hw = hardware();
    // RoPE with a wrong base in every layer: the guard must see it (the negative control)
    match guard(Some(emberly_oxygen::model::Fault::RopeBase(500.0))) {
        Ok(Some(report)) => panic!("the guard missed a RoPE base of 500 in every layer:\n{report}"),
        Ok(None) => {}
        Err(e) => println!("the guard saw the fault, as it should: {}", e.lines().next().unwrap_or_default()),
    }
}
