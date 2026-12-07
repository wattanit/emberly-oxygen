//! The quality harness (Phase 11; FR-101, FR-3, FR-4, FR-6, FR-7, FR-13, S-5, S-11, S-17 to S-19, Spec §11): one
//! offline function, [`evaluate`], judges the engine against the stored references and returns a [`Report`] that
//! prints every measure per category. It gives **no verdict of its own**: the figures are held against the owner's
//! alpha.1 marks (Requirements §11, `marks.rs`) only when the caller asks for it ([`Report::apply_marks`]).
//!
//! **A flipped expert at a router near-tie is a known source of single-position divergence** (plan §5, Phase 6): in a
//! mixture of experts a position whose router has two experts almost level can choose the other one under 16-bit
//! noise, and that position's logits move by a few units while its neighbours stay near the reference. A bug in a
//! kernel, the ring or the cache touches many positions. The report therefore lists the positions that stand far above
//! their prompt's typical error, with the reference's own gap between its top two logits, instead of folding them into
//! an average or leaving them out.

pub mod conversations;
pub mod tasks;
pub mod marks;
mod measures;
mod reference;
mod report;
mod run;

use std::path::Path;

pub use marks::{Check, CategoryFigures, CategoryMarks, ConversationFigure, GreedyFigure, Marks, Observed, Scorecard, Status};
pub use measures::{first_layer_beyond, first_position_beyond, greedy_agreement, outlier_positions, perplexity, position_measures, standout_layer, summarize, tensor_error, Difference, Greedy, Measures, PositionMeasure, TensorError, LAYER_FACTOR, OUTLIER_FACTOR};
pub use reference::{Entry, FileRecord, Manifest, QualityError, ReferenceSet, Verification};
pub use report::{CategoryRow, DivergenceRow, GreedyRow, OutlierRow, Report, S19Figures, S19Row, TokenCheck};
pub use run::{run_engine, DivergenceBounds, EngineRun, Hooks, Options};

use crate::chat::Stops;
use crate::SpmTokenizer;

/// What the harness reads: the engine's files, the stored references, and the optional extras.
pub struct Inputs<'a> {
    /// The model directory the engine loads (GGUF, configuration and tokenizer files).
    pub model_dir: &'a Path,
    /// The same-weights reference (FR-101, 1): S-17, S-18, FR-6.
    pub same: &'a ReferenceSet,
    /// The unquantized reference (FR-101, 2): S-19. `None` reports that section as not run.
    pub unquantized: Option<&'a ReferenceSet>,
    /// The manifest recorded when the references were finished (task 11.1); `None` skips the comparison with it.
    pub manifest: Option<&'a Manifest>,
    /// The stored conversations (S-11) and, for the token IDs, the directory of the tokenizer they were made with.
    pub conversations: Option<(&'a Path, Option<&'a Path>)>,
}

/// FR-13: whether a stored prompt's token IDs are what the library's tokenizer makes of its text, `<bos>` first.
pub fn check_prompt_tokens(reference: &ReferenceSet, tokenizer: &SpmTokenizer, bos: u32) -> Vec<TokenCheck> {
    reference
        .entries()
        .iter()
        .map(|e| {
            let Some(text) = &e.text else { return TokenCheck::NoText };
            match tokenizer.encode(text) {
                Err(err) => TokenCheck::Unencodable(err.to_string()),
                Ok(mut ids) => {
                    ids.insert(0, bos);
                    match ids.iter().zip(&e.prompt).position(|(a, b)| a != b).or((ids.len() != e.prompt.len()).then(|| ids.len().min(e.prompt.len()))) {
                        None => TokenCheck::Equal,
                        Some(first_difference) => TokenCheck::Different { first_difference, ours: ids.len(), stored: e.prompt.len() },
                    }
                }
            }
        })
        .collect()
}

/// Runs everything (tasks 11.1 to 11.4) and returns the report.
pub fn evaluate(inputs: &Inputs, options: &Options, hooks: &Hooks) -> Result<Report, QualityError> {
    let same = inputs.same;
    let mut report = Report::new(inputs.model_dir.display().to_string(), same.dir().display().to_string(), inputs.unquantized.map(|u| u.dir().display().to_string()));

    // FR-4: the stored files first, so that a changed reference is read before any figure that depends on it
    let verification = same.verify(inputs.manifest)?;
    report.bounds = options.bounds;
    report.files = verification.files;
    report.manifest_checked = inputs.manifest.is_some();
    report.problems = verification.problems;
    if let Some(u) = inputs.unquantized {
        let v = u.verify(None)?;
        report.problems.extend(v.problems.into_iter().map(|p| format!("unquantized reference: {p}")));
    }

    // FR-13: the prompts against the library's tokenizer, where the set keeps their text
    report.prompt_tokens = match SpmTokenizer::load(inputs.model_dir).and_then(|t| Stops::load(inputs.model_dir, &t).map(|s| (t, s.bos))) {
        Ok((t, bos)) => check_prompt_tokens(same, &t, bos).into_iter().zip(same.entries()).map(|(c, e)| (e.id.clone(), c)).collect(),
        Err(why) => same.entries().iter().map(|e| (e.id.clone(), TokenCheck::Unencodable(format!("the tokenizer did not load: {why}")))).collect(),
    };

    // S-17, S-18, FR-6: the engine on every stored prompt
    let run = run_engine(inputs.model_dir, same, options, hooks)?;
    let entries = same.entries();
    let mut per_prompt: Vec<Vec<PositionMeasure>> = Vec::new();
    let mut reference_rows = Vec::new();
    for (k, _) in entries.iter().enumerate() {
        let rows = same.rows(k)?;
        let positions = same.positions(k);
        if run.logits[k].len() != rows.len() {
            return Err(QualityError::Engine(format!("prompt {}: the engine produced {} rows for {} stored", entries[k].id, run.logits[k].len(), rows.len())));
        }
        per_prompt.push(position_measures(&positions, &rows, &run.logits[k]));
        reference_rows.push((positions, rows));
    }
    let mut categories: Vec<&str> = Vec::new();
    for e in entries {
        if !categories.contains(&e.category.as_str()) {
            categories.push(&e.category);
        }
    }
    for c in &categories {
        let pooled: Vec<PositionMeasure> = entries.iter().zip(&per_prompt).filter(|(e, _)| e.category == *c).flat_map(|(_, m)| m.iter().cloned()).collect();
        report.categories.push(CategoryRow { category: (*c).to_owned(), prompts: entries.iter().filter(|e| e.category == *c).count(), measures: summarize(&pooled) });
    }
    for (k, e) in entries.iter().enumerate() {
        let m = &per_prompt[k];
        let flagged = outlier_positions(m, OUTLIER_FACTOR);
        let mut errors: Vec<f64> = m.iter().map(|x| x.largest_error).collect();
        errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let typical = if errors.is_empty() { 0.0 } else { errors[errors.len() / 2] };
        for &p in &flagged {
            let i = m.iter().position(|x| x.position == p).unwrap_or(0);
            let calm = |j: Option<usize>| j.and_then(|j| m.get(j)).is_none_or(|n| n.largest_error <= OUTLIER_FACTOR * typical);
            report.outliers.push(OutlierRow {
                prompt: e.id.clone(),
                category: e.category.clone(),
                position: p,
                largest_error: m[i].largest_error,
                kl: m[i].kl,
                reference_gap: m[i].reference_gap,
                typical_error: typical,
                isolated: calm(i.checked_sub(1)) && calm(Some(i + 1)),
            });
        }
        // S-18: where the engine's greedy tokens first leave the stored continuation
        let (positions, rows) = &reference_rows[k];
        let gaps: Vec<f64> = (0..e.continuation.len())
            .map(|t| {
                let at = e.prompt.len() - 1 + t;
                positions.iter().position(|&p| p == at).map_or(f64::NAN, |i| position_measures(&[at], &[rows[i].clone()], &[rows[i].clone()])[0].reference_gap)
            })
            .collect();
        let category_largest = report.categories.iter().find(|c| c.category == e.category).map_or(0.0, |c| c.measures.largest_logit_error);
        report.greedy.push(GreedyRow { prompt: e.id.clone(), category: e.category.clone(), greedy: greedy_agreement(&e.continuation, &run.continuations[k], &gaps), category_largest_error: category_largest });
        // FR-6: the first position that differs, and the layers
        let layers = run.layers[k].clone();
        let first_layer = layers.as_ref().and_then(|l| standout_layer(l, LAYER_FACTOR));
        let worst = m.iter().fold(None::<&PositionMeasure>, |a, x| if a.is_none_or(|a| x.largest_error > a.largest_error) { Some(x) } else { a });
        report.divergence.push(DivergenceRow {
            prompt: e.id.clone(),
            category: e.category.clone(),
            first_top_mismatch: m.iter().find(|x| !x.top_matches).map(|x| x.position),
            largest_error_position: worst.map_or(0, |x| x.position),
            position_measures: m.clone(),
            layers,
            first_layer,
            first_position_beyond: options.bounds.and_then(|b| first_position_beyond(m, b.position)),
            first_layer_beyond: options.bounds.and_then(|b| run.layers[k].as_ref().and_then(|l| first_layer_beyond(l, b.layer))),
        });
    }

    // S-19: the cost of 4-bit, beside the same-weights reference's own figures
    if let Some(u) = inputs.unquantized {
        report.cost_of_4_bit = Some(cost_of_4_bit(same, u, &categories, &run, &reference_rows, &mut report.problems)?);
    }

    // S-11
    if let Some((file, tokenizer_dir)) = inputs.conversations {
        let tokenizer = tokenizer_dir.map(SpmTokenizer::load).transpose().map_err(|e| QualityError::Engine(e.to_string()))?;
        report.conversations = Some(conversations::check(file, tokenizer.as_ref())?);
    }
    Ok(report)
}

fn cost_of_4_bit(same: &ReferenceSet, unq: &ReferenceSet, categories: &[&str], run: &EngineRun, same_rows: &[(Vec<usize>, Vec<Vec<f32>>)], problems: &mut Vec<String>) -> Result<Vec<S19Row>, QualityError> {
    let entries = same.entries();
    if unq.entries().len() != entries.len() || unq.entries().iter().zip(entries).any(|(a, b)| a.prompt != b.prompt || a.continuation != b.continuation) {
        problems.push("the unquantized reference stores other prompts or continuations than the same-weights reference: S-19 compares the two on the same text, so it was not computed".into());
        return Ok(Vec::new());
    }
    let mut rows = Vec::new();
    for c in categories {
        // pooled perplexity: the mean of each prompt's log-perplexity weighted by its positions
        let (mut engine_log, mut same_log, mut n) = (0.0, 0.0, 0usize);
        let (mut engine_m, mut same_m) = (Vec::new(), Vec::new());
        for (k, e) in entries.iter().enumerate().filter(|(_, e)| e.category == *c) {
            let u_rows = unq.rows(k)?;
            let (positions, s_rows) = &same_rows[k];
            if unq.positions(k) != *positions {
                problems.push(format!("prompt {}: the unquantized reference stores other positions", e.id));
                continue;
            }
            let mut text = e.prompt.clone();
            text.extend(&e.continuation);
            let targets: Vec<u32> = positions.iter().map(|&p| text[p + 1]).collect();
            engine_log += perplexity(&run.logits[k], &targets).ln() * targets.len() as f64;
            same_log += perplexity(s_rows, &targets).ln() * targets.len() as f64;
            n += targets.len();
            engine_m.extend(position_measures(positions, &u_rows, &run.logits[k]));
            same_m.extend(position_measures(positions, &u_rows, s_rows));
        }
        let pooled = |log: f64| if n == 0 { f64::NAN } else { (log / n as f64).exp() };
        rows.push(S19Row {
            category: (*c).to_owned(),
            engine: S19Figures { perplexity: pooled(engine_log), measures: summarize(&engine_m) },
            same_weights: S19Figures { perplexity: pooled(same_log), measures: summarize(&same_m) },
        });
    }
    Ok(rows)
}
