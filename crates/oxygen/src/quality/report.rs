//! The report (task 11.4): every measure, per category, and the statement that no threshold is set. It never says
//! that anything passed or failed.

use std::fmt::Write;

use super::conversations::ConversationResult;
use super::measures::{Greedy, Measures, PositionMeasure, TensorError, LAYER_FACTOR, OUTLIER_FACTOR};
use super::marks::{Marks, Observed, Scorecard};
use super::reference::FileRecord;
use super::run::DivergenceBounds;

/// FR-13 for one prompt.
#[derive(Debug, Clone)]
pub enum TokenCheck {
    Equal,
    Different { first_difference: usize, ours: usize, stored: usize },
    /// The set keeps no text for this prompt: its IDs are taken as given.
    NoText,
    Unencodable(String),
}

#[derive(Debug, Clone)]
pub struct CategoryRow {
    pub category: String,
    pub prompts: usize,
    pub measures: Measures,
}

#[derive(Debug, Clone)]
pub struct OutlierRow {
    pub prompt: String,
    pub category: String,
    pub position: usize,
    pub largest_error: f64,
    pub kl: f64,
    /// The reference's gap between its top two logits at this position.
    pub reference_gap: f64,
    /// The prompt's median per-position error.
    pub typical_error: f64,
    /// Both neighbouring positions are near the prompt's typical error: one position, as a flipped expert gives.
    pub isolated: bool,
}

#[derive(Debug, Clone)]
pub struct GreedyRow {
    pub prompt: String,
    pub category: String,
    pub greedy: Greedy,
    /// The largest logit error of this prompt's category (S-17): S-18's margin is twice it.
    pub category_largest_error: f64,
}

#[derive(Debug, Clone)]
pub struct DivergenceRow {
    pub prompt: String,
    pub category: String,
    /// The first position whose top token differs from the reference's.
    pub first_top_mismatch: Option<usize>,
    pub largest_error_position: usize,
    pub position_measures: Vec<PositionMeasure>,
    /// Each layer's error from the reference's own input, where the set stores the layers of this prompt.
    pub layers: Option<Vec<TensorError>>,
    /// The first layer far above the typical layer's error ([`LAYER_FACTOR`] times), if any.
    pub first_layer: Option<usize>,
    /// With bounds given: the first stored position whose largest error is more than the position bound.
    pub first_position_beyond: Option<usize>,
    /// With bounds given: the first layer whose relative error is more than the layer bound.
    pub first_layer_beyond: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct S19Figures {
    pub perplexity: f64,
    /// Top-token share and KL against the unquantized reference.
    pub measures: Measures,
}

#[derive(Debug, Clone)]
pub struct S19Row {
    pub category: String,
    pub engine: S19Figures,
    pub same_weights: S19Figures,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub engine: String,
    pub same_weights: String,
    pub unquantized: Option<String>,
    pub files: Vec<FileRecord>,
    /// Whether the files were compared with a recorded manifest.
    pub manifest_checked: bool,
    /// What is wrong with the stored files (FR-4); empty when nothing is.
    pub problems: Vec<String>,
    pub prompt_tokens: Vec<(String, TokenCheck)>,
    pub categories: Vec<CategoryRow>,
    pub outliers: Vec<OutlierRow>,
    pub greedy: Vec<GreedyRow>,
    pub cost_of_4_bit: Option<Vec<S19Row>>,
    pub conversations: Option<ConversationResult>,
    pub divergence: Vec<DivergenceRow>,
    /// The bounds the caller gave the divergence tool, if any.
    pub bounds: Option<DivergenceBounds>,
    /// The figures held against the alpha.1 marks, when the caller asked for it.
    pub scorecard: Option<Scorecard>,
}

impl Report {
    pub(crate) fn new(engine: String, same_weights: String, unquantized: Option<String>) -> Report {
        Report { engine, same_weights, unquantized, files: Vec::new(), manifest_checked: false, problems: Vec::new(), prompt_tokens: Vec::new(), categories: Vec::new(), outliers: Vec::new(), greedy: Vec::new(), cost_of_4_bit: None, conversations: None, divergence: Vec::new(), bounds: None, scorecard: None }
    }

    /// Holds the figures against `marks` (S-17, S-18, S-11); the report then ends with the scorecard.
    pub fn apply_marks(&mut self, marks: &Marks) {
        self.scorecard = Some(Observed::from_report(self).score(marks));
    }

    /// The report as text, for standard output.
    pub fn render(&self) -> String {
        let mut o = String::new();
        let w = &mut o;
        let _ = writeln!(w, "Quality report");
        let _ = writeln!(w, "  engine files:           {}", self.engine);
        let _ = writeln!(w, "  same-weights reference: {}", self.same_weights);
        let _ = writeln!(w, "  unquantized reference:  {}", self.unquantized.as_deref().unwrap_or("none given"));
        if let Some(card) = &self.scorecard {
            let _ = writeln!(w, "\nThe {} marks of Requirements §11 are applied at the end of this report (the owner's decisions of 2026-12-07). S-19 has no mark: it is reported, not judged.", card.marks_label());
        } else {
            let _ = writeln!(w, "\nNo threshold is set (Requirements §11). Every figure below is a measurement. This report does not say whether a release meets a standard; the owner sets the thresholds from the first measurement on the real model.");
        }

        let _ = writeln!(w, "\nThe stored references (FR-4)");
        for f in &self.files {
            let _ = writeln!(w, "  {:<24} {:>14} bytes  fnv1a-64 {}", f.name, f.bytes, f.fnv64);
        }
        if self.problems.is_empty() {
            let _ = writeln!(w, "  no problem found: every tensor is finite and every prompt's logits are present; {}", if self.manifest_checked { "the files match the recorded manifest" } else { "no recorded manifest was given, so a change since the references were finished is not detected" });
        } else {
            let _ = writeln!(w, "  PROBLEMS WITH THE REFERENCES ({}); the figures below depend on them:", self.problems.len());
            for p in &self.problems {
                let _ = writeln!(w, "  - {p}");
            }
        }

        let _ = writeln!(w, "\nPrompt tokens against the library's tokenizer (FR-13)");
        let equal = self.prompt_tokens.iter().filter(|(_, c)| matches!(c, TokenCheck::Equal)).count();
        let untext = self.prompt_tokens.iter().filter(|(_, c)| matches!(c, TokenCheck::NoText)).count();
        let _ = writeln!(w, "  {} prompts: {equal} equal, {untext} without stored text (token IDs taken as given, not checked)", self.prompt_tokens.len());
        for (id, c) in &self.prompt_tokens {
            match c {
                TokenCheck::Different { first_difference, ours, stored } => {
                    let _ = writeln!(w, "  {id}: differs at token {first_difference} (the tokenizer gives {ours} tokens, the reference stored {stored})");
                }
                TokenCheck::Unencodable(why) => {
                    let _ = writeln!(w, "  {id}: not checked ({why})");
                }
                _ => {}
            }
        }

        let _ = writeln!(w, "\nS-17 agreement with the same weights, per category (never averaged)");
        let _ = writeln!(w, "  {:<16} {:>7} {:>9} {:>10} {:>12} {:>12} {:>10} {:>10}", "category", "prompts", "positions", "top-token", "largest err", "median err", "mean KL", "largest KL");
        for c in &self.categories {
            let m = &c.measures;
            let _ = writeln!(w, "  {:<16} {:>7} {:>9} {:>9.4} {:>12.4} {:>12.4} {:>10.2e} {:>10.2e}", c.category, c.prompts, m.positions, m.top_token_share, m.largest_logit_error, m.median_logit_error, m.mean_kl, m.largest_kl);
        }
        let _ = writeln!(w, "  Positions that stand far above their prompt's typical error (more than {OUTLIER_FACTOR} times its median; a way to find them, not a bound).");
        let _ = writeln!(w, "  A flipped expert at a router near-tie is a known source of such a single position: the router's two nearest experts are level within 16-bit noise, and one position moves while its neighbours do not. A fault in a kernel or the cache moves many positions. These are reported, not removed from the figures above.");
        if self.outliers.is_empty() {
            let _ = writeln!(w, "  none");
        }
        for r in &self.outliers {
            let _ = writeln!(w, "  {} ({}) position {}: error {:.3} against a typical {:.3}, KL {:.3e}, reference top-two gap {:.3}; {}", r.prompt, r.category, r.position, r.largest_error, r.typical_error, r.kl, r.reference_gap, if r.isolated { "its neighbours are typical (a single position)" } else { "a neighbouring position is also high" });
        }

        let _ = writeln!(w, "\nS-18 greedy continuation against the stored one (the margin is twice the category's largest error)");
        for g in &self.greedy {
            let margin = 2.0 * g.category_largest_error;
            match &g.greedy.first_difference {
                None => {
                    let _ = writeln!(w, "  {} ({}): {} of {} tokens equal", g.prompt, g.category, g.greedy.agreed, g.greedy.generated);
                }
                Some(d) => {
                    let side = if d.reference_gap.is_nan() { "its gap is not stored".to_owned() } else if d.reference_gap < margin { format!("the reference's top two logits were {:.3} apart, closer than the margin {:.3}", d.reference_gap, margin) } else { format!("the reference's top two logits were {:.3} apart, farther than the margin {:.3}", d.reference_gap, margin) };
                    let _ = writeln!(w, "  {} ({}): {} of {} tokens equal; first difference at continuation token {} (stored {}, engine {}); {side}", g.prompt, g.category, g.greedy.agreed, g.greedy.generated, d.index, d.reference_token, if d.engine_token == u32::MAX { "none".to_owned() } else { d.engine_token.to_string() });
                }
            }
        }

        let _ = writeln!(w, "\nS-19 the cost of the 4-bit file, against the original unquantized model (reported, not judged): the total cost of the file, quantization-aware training included, not rounding alone");
        match &self.cost_of_4_bit {
            None => {
                let _ = writeln!(w, "  not run: no unquantized reference was given");
            }
            Some(rows) if rows.is_empty() => {
                let _ = writeln!(w, "  not computed: see the problems above");
            }
            Some(rows) => {
                let _ = writeln!(w, "  {:<16} {:>24} {:>24}   (perplexity, top-token share, mean KL)", "category", "engine", "same-weights reference");
                for r in rows {
                    let f = |s: &S19Figures| format!("{:.3} {:.4} {:.2e}", s.perplexity, s.measures.top_token_share, s.measures.mean_kl);
                    let _ = writeln!(w, "  {:<16} {:>24} {:>24}", r.category, f(&r.engine), f(&r.same_weights));
                }
            }
        }

        let _ = writeln!(w, "\nS-11 the stored conversations through the template");
        match &self.conversations {
            None => {
                let _ = writeln!(w, "  not run: no conversations file was given");
            }
            Some(c) => {
                let _ = writeln!(w, "  {} records: {} differ in text{}", c.records, c.text_differences.len(), if c.ids_checked { format!(", {} differ in token IDs", c.id_differences.len()) } else { "; token IDs not checked (no tokenizer given)".into() });
                for d in c.text_differences.iter().chain(&c.id_differences) {
                    let _ = writeln!(w, "  - {d}");
                }
            }
        }

        let _ = writeln!(w, "\nFR-6 where the engine first leaves the reference");
        for d in &self.divergence {
            let top = d.first_top_mismatch.map_or("none: every stored top token matches".to_owned(), |p| format!("position {p}"));
            let layer = match (&d.layers, d.first_layer) {
                (None, _) => "layers: no intermediates stored for this prompt".to_owned(),
                (Some(_), Some(l)) => format!("first layer far above the typical (over {LAYER_FACTOR} times): layer {l}"),
                (Some(_), None) => "no layer stands out".to_owned(),
            };
            let _ = writeln!(w, "  {} ({}): first top-token difference: {top}; largest error at position {}; {layer}", d.prompt, d.category, d.largest_error_position);
            if let Some(l) = &d.layers {
                let cells: Vec<String> = l.iter().enumerate().map(|(i, e)| format!("L{i} {:.1e}", e.relative_to_max)).collect();
                let _ = writeln!(w, "      layer error relative to the layer's largest value, from the reference's own input: {}", cells.join(", "));
            }
        }
        if let Some(b) = self.bounds {
            let _ = writeln!(w, "\nFR-6 the first divergence beyond the bounds you gave (a position error over {}, a layer error relative to its largest value over {}; the harness sets no bounds)", b.position, b.layer);
            for d in &self.divergence {
                let position = d.first_position_beyond.map_or("none".to_owned(), |p| format!("position {p}"));
                let layer = match (&d.layers, d.first_layer_beyond) {
                    (None, _) => "no layer outputs stored".to_owned(),
                    (Some(_), Some(l)) => format!("layer {l}"),
                    (Some(_), None) => "none".to_owned(),
                };
                let _ = writeln!(w, "  {} ({}): first position {position}; first layer {layer}", d.prompt, d.category);
            }
        }
        if let Some(card) = &self.scorecard {
            let _ = write!(w, "\n{}", card.render());
        }
        o
    }
}
