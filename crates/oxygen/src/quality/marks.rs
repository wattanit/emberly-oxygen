//! The alpha.1 marks (Requirements §11; the owner's decision of 2026-12-07, plan §5 Phase 13): what the harness holds
//! the figures against. S-17 has five marks per prompt category, S-18 one rule, S-11 none to miss, S-6 and FR-28 are
//! exact, and S-19 has no mark (reported only). The marks are the owner's: changing one is a change to the
//! Requirements, not to this file alone.
//!
//! A [`Scorecard`] is made from what a run measured ([`Observed::from_report`]) or from a stored report's text
//! ([`Observed::from_text`], which re-scores the sweep of 2026-12-06 without running it again).

use std::fmt::Write;

use super::report::Report;

/// S-17's marks for one prompt category.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CategoryMarks {
    pub category: &'static str,
    /// The share of positions whose top token matches is at least this.
    pub top_token_floor: f64,
    /// The largest and the median logit error are within these.
    pub largest_error: f64,
    pub median_error: f64,
    /// The mean and the largest KL divergence are within these.
    pub mean_kl: f64,
    pub largest_kl: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Marks {
    name: &'static str,
    categories: &'static [CategoryMarks],
}

const fn row(category: &'static str, top_token_floor: f64, largest_error: f64, median_error: f64, mean_kl: f64, largest_kl: f64) -> CategoryMarks {
    CategoryMarks { category, top_token_floor, largest_error, median_error, mean_kl, largest_kl }
}

/// About twice the worst value measured on the real model, the 0.x rule (plan §5, Phase 13), with the share's shortfall
/// doubled; Thai's floor is the owner's 0.995, because the rule would give 1.0000 and leave no room for one position.
static ALPHA1: [CategoryMarks; 6] = [
    row("english", 0.9540, 15.46, 0.946, 2.36e-2, 1.53),
    row("thai", 0.995, 18.08, 0.595, 9.86e-3, 0.30),
    row("code", 0.9708, 14.34, 1.546, 1.44e-2, 0.72),
    row("long", 0.9404, 25.12, 1.054, 3.00e-2, 3.44),
    row("utf8-split", 0.7746, 55.56, 2.398, 1.79e-1, 23.6),
    row("xlong", 0.8740, 23.04, 1.887, 4.70e-2, 3.36),
];

/// The alpha.4 marks (plan §7, Phase 26): the owner accepted a speed-for-exactness trade, so the English top-token share
/// is at least 0.93 and Thai's at least 0.95. Every other figure is alpha.1's, except Thai's median logit error: the
/// first measurement on the reordered prompt kernels (Phase 27) gave 0.738 against alpha.1's 0.595 (the pool of two
/// prompts, one of which alone has a median of 1.7 to 1.9 on either kernel, sits on a knife edge) and a mean KL of
/// 1.03e-2 against 9.86e-3, so by the old rule, about twice the worst measured, they are 1.50 and 2.10e-2 (plan §5,
/// Phase 27). The code category's top-token share, mean KL and largest KL were set after the Phase 30 run, by the same
/// rule, on its first measurement (0.9693, 3.08e-2, 5.47; alpha.1: 0.9708, 1.44e-2, 0.72): 0.94, 6.2e-2 and 11 (the lead's
/// decision, plan §5 and §7 item 1a).
static ALPHA4: [CategoryMarks; 6] = [
    row("english", 0.93, 15.46, 0.946, 2.36e-2, 1.53),
    row("thai", 0.95, 18.08, 1.50, 2.10e-2, 0.30),
    row("code", 0.94, 14.34, 1.546, 6.2e-2, 11.0),
    row("long", 0.9404, 25.12, 1.054, 3.00e-2, 3.44),
    row("utf8-split", 0.7746, 55.56, 2.398, 1.79e-1, 23.6),
    row("xlong", 0.8740, 23.04, 1.887, 4.70e-2, 3.36),
];

impl Marks {
    pub fn alpha4() -> Marks {
        Marks { name: "alpha4", categories: &ALPHA4 }
    }

    /// The marks called `name` (`alpha1`, `alpha4`).
    pub fn named(name: &str) -> Option<Marks> {
        match name {
            "alpha1" => Some(Marks::alpha1()),
            "alpha4" => Some(Marks::alpha4()),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn alpha1() -> Marks {
        Marks { name: "alpha1", categories: &ALPHA1 }
    }

    pub fn categories(&self) -> &'static [CategoryMarks] {
        self.categories
    }

    pub fn category(&self, name: &str) -> Option<&'static CategoryMarks> {
        self.categories.iter().find(|c| c.category == name)
    }
}

/// S-17's figures for one category.
#[derive(Debug, Clone, PartialEq)]
pub struct CategoryFigures {
    pub category: String,
    pub top_token_share: f64,
    pub largest_error: f64,
    pub median_error: f64,
    pub mean_kl: f64,
    pub largest_kl: f64,
}

/// S-18 for one prompt: whether the engine's greedy tokens left the stored ones, and where the reference stood.
#[derive(Debug, Clone, PartialEq)]
pub struct GreedyFigure {
    pub prompt: String,
    pub category: String,
    pub differs: bool,
    /// The reference's gap between its top two logits at the first difference (`NaN` when not stored or no difference).
    pub gap: f64,
    /// The margin: twice the category's largest error.
    pub margin: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConversationFigure {
    pub records: usize,
    pub text_differences: usize,
    pub id_differences: usize,
    pub ids_checked: bool,
}

/// What was measured: the input of the scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct Observed {
    pub categories: Vec<CategoryFigures>,
    pub greedy: Vec<GreedyFigure>,
    pub conversations: Option<ConversationFigure>,
    /// S-6: per prompt run twice, whether the logits were bit-identical.
    pub s6: Vec<(String, bool)>,
    /// Prompts S-6 was not run on (recorded, not hidden).
    pub s6_not_run: Vec<String>,
    /// FR-28: whether the same seed gave identical output twice; `None` when not run.
    pub fr28: Option<bool>,
    /// S-20: tasks answered correctly and tasks run, when the report has the task check.
    pub tasks: Option<(usize, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    NotRun,
}

#[derive(Debug, Clone)]
pub struct Check {
    pub id: &'static str,
    pub subject: String,
    pub detail: String,
    pub status: Status,
}

#[derive(Debug, Clone)]
pub struct Scorecard {
    checks: Vec<Check>,
    marks: &'static str,
}

impl Observed {
    pub fn from_report(r: &Report) -> Observed {
        Observed {
            categories: r
                .categories
                .iter()
                .map(|c| CategoryFigures { category: c.category.clone(), top_token_share: c.measures.top_token_share, largest_error: c.measures.largest_logit_error, median_error: c.measures.median_logit_error, mean_kl: c.measures.mean_kl, largest_kl: c.measures.largest_kl })
                .collect(),
            greedy: r
                .greedy
                .iter()
                .map(|g| GreedyFigure { prompt: g.prompt.clone(), category: g.category.clone(), differs: g.greedy.first_difference.is_some(), gap: g.greedy.first_difference.as_ref().map_or(f64::NAN, |d| d.reference_gap), margin: 2.0 * g.category_largest_error })
                .collect(),
            conversations: r.conversations.as_ref().map(|c| ConversationFigure { records: c.records, text_differences: c.text_differences.len(), id_differences: c.id_differences.len(), ids_checked: c.ids_checked }),
            s6: Vec::new(),
            s6_not_run: Vec::new(),
            fr28: None,
            tasks: None,
        }
    }

    /// Reads the figures back out of a rendered report (and, for S-6 and FR-28, the notes `scripts/sweep.sh` left).
    pub fn from_text(report: &str, notes: Option<&str>) -> Result<Observed, String> {
        let section = |start: &str| -> Option<Vec<&str>> {
            let mut lines = report.lines().skip_while(|l| !l.starts_with(start));
            lines.next()?;
            Some(lines.take_while(|l| !l.is_empty() && (l.starts_with("  ") || l.starts_with('\t'))).collect())
        };
        let s17 = section("S-17 ").ok_or("this is not a quality report: no S-17 section")?;
        let mut categories = Vec::new();
        for l in s17 {
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() != 8 {
                continue;
            }
            let n: Result<Vec<f64>, _> = t[1..].iter().map(|x| x.parse::<f64>()).collect();
            if let Ok(n) = n {
                categories.push(CategoryFigures { category: t[0].to_owned(), top_token_share: n[2], largest_error: n[3], median_error: n[4], mean_kl: n[5], largest_kl: n[6] });
            }
        }
        if categories.is_empty() {
            return Err("the S-17 section has no category rows".into());
        }
        let number_after = |l: &str, key: &str| -> f64 { l.split(key).nth(1).and_then(|r| r.split_whitespace().next()).and_then(|x| x.trim_end_matches([';', ',']).parse().ok()).unwrap_or(f64::NAN) };
        let mut greedy = Vec::new();
        for l in section("S-18 ").unwrap_or_default() {
            let l = l.trim();
            let (Some(open), Some(close)) = (l.find(" ("), l.find("):")) else { continue };
            let differs = l.contains("first difference");
            greedy.push(GreedyFigure {
                prompt: l[..open].to_owned(),
                category: l[open + 2..close].to_owned(),
                differs,
                gap: if differs { number_after(l, "logits were ") } else { f64::NAN },
                margin: if differs { number_after(l, "margin ") } else { f64::NAN },
            });
        }
        let conversations = section("S-11 ").and_then(|s| {
            let l = s.iter().find(|l| l.contains(" records:"))?.trim();
            let records = l.split_whitespace().next()?.parse().ok()?;
            let ids_checked = !l.contains("not checked");
            let text_differences = l.split(" records: ").nth(1)?.split_whitespace().next()?.parse().ok()?;
            let id_differences = if ids_checked { l.split(" differ in text, ").nth(1).and_then(|r| r.split_whitespace().next()).and_then(|x| x.parse().ok()).unwrap_or(0) } else { 0 };
            Some(ConversationFigure { records, text_differences, id_differences, ids_checked })
        });
        let (mut s6, mut s6_not_run, mut fr28) = (Vec::new(), Vec::new(), None);
        for l in notes.unwrap_or("").lines() {
            if let Some(rest) = l.strip_prefix("S-6 ") {
                let Some((id, what)) = rest.split_once(": ") else { continue };
                if what.starts_with("bit-identical yes") {
                    s6.push((id.to_owned(), true));
                } else if what.starts_with("bit-identical NO") {
                    s6.push((id.to_owned(), false));
                } else if what.starts_with("left out") {
                    s6_not_run.push(id.to_owned());
                }
            } else if let Some(rest) = l.strip_prefix("md5 of stdout:") {
                let m: Vec<&str> = rest.split_whitespace().collect();
                if m.len() >= 2 {
                    fr28 = Some(m[0] == m[1]);
                }
            }
        }
        // "  answered correctly: 40 of 40 (100.0%); cut at the token limit: 0"
        let tasks = report.lines().find_map(|l| {
            let rest = l.trim().strip_prefix("answered correctly: ")?;
            let mut w = rest.split_whitespace();
            let (correct, _of, total) = (w.next()?.parse().ok()?, w.next()?, w.next()?.parse().ok()?);
            Some((correct, total))
        });
        Ok(Observed { categories, greedy, conversations, s6, s6_not_run, fr28, tasks })
    }

    /// Holds the figures against the marks.
    pub fn score(&self, marks: &Marks) -> Scorecard {
        let mut checks = Vec::new();
        for m in marks.categories() {
            let Some(f) = self.categories.iter().find(|f| f.category == m.category) else {
                checks.push(Check { id: "S-5", subject: m.category.to_owned(), detail: "the category is missing from the results: a release passes only if every category does".into(), status: Status::Fail });
                continue;
            };
            let share_pass = f.top_token_share >= m.top_token_floor;
            checks.push(Check { id: "S-17", subject: format!("{} top-token share", m.category), detail: format!("{:.4} (at least {:.4})", f.top_token_share, m.top_token_floor), status: if share_pass { Status::Pass } else { Status::Fail } });
            let mut at_most = |label: &str, value: f64, mark: f64, sci: bool| {
                let pass = value <= mark;
                let fmt = |x: f64| if sci { format!("{x:.2e}") } else { format!("{x:.4}") };
                checks.push(Check { id: "S-17", subject: format!("{} {label}", m.category), detail: format!("{} (within {})", fmt(value), fmt(mark)), status: if pass { Status::Pass } else { Status::Fail } });
            };
            at_most("largest error", f.largest_error, m.largest_error, false);
            at_most("median error", f.median_error, m.median_error, false);
            at_most("mean KL", f.mean_kl, m.mean_kl, true);
            at_most("largest KL", f.largest_kl, m.largest_kl, true);
        }
        for f in &self.categories {
            if marks.category(&f.category).is_none() {
                checks.push(Check { id: "S-17", subject: f.category.clone(), detail: "there is no mark for this category: it cannot pass".into(), status: Status::Fail });
            }
        }
        for g in &self.greedy {
            let (pass, detail) = if !g.differs {
                (true, "no difference from the stored continuation".to_owned())
            } else if g.gap.is_finite() && g.margin.is_finite() && g.gap < g.margin {
                (true, format!("first difference where the reference's top two logits were {:.3} apart, closer than the margin {:.3}", g.gap, g.margin))
            } else {
                (false, format!("first difference where the reference's top two logits were {} apart, not closer than the margin {}", g.gap, g.margin))
            };
            checks.push(Check { id: "S-18", subject: format!("{} ({})", g.prompt, g.category), detail, status: if pass { Status::Pass } else { Status::Fail } });
        }
        match &self.conversations {
            Some(c) if c.ids_checked => {
                let pass = c.text_differences == 0 && c.id_differences == 0;
                checks.push(Check { id: "S-11", subject: "stored conversations".into(), detail: format!("{} records, {} differ in text, {} in token IDs (none allowed)", c.records, c.text_differences, c.id_differences), status: if pass { Status::Pass } else { Status::Fail } });
            }
            Some(c) => checks.push(Check { id: "S-11", subject: "stored conversations".into(), detail: format!("{} records, {} differ in text; token IDs were not checked", c.records, c.text_differences), status: if c.text_differences > 0 { Status::Fail } else { Status::NotRun } }),
            None => checks.push(Check { id: "S-11", subject: "stored conversations".into(), detail: "not run".into(), status: Status::NotRun }),
        }
        if self.s6.is_empty() && self.s6_not_run.is_empty() {
            checks.push(Check { id: "S-6", subject: "two runs".into(), detail: "not run in this report (tests/sweep_real.rs runs it)".into(), status: Status::NotRun });
        }
        for (id, same) in &self.s6 {
            checks.push(Check { id: "S-6", subject: id.clone(), detail: if *same { "bit-identical on a second run".into() } else { "NOT bit-identical on a second run".into() }, status: if *same { Status::Pass } else { Status::Fail } });
        }
        for id in &self.s6_not_run {
            checks.push(Check { id: "S-6", subject: id.clone(), detail: format!("not run in this release ({})", env!("CARGO_PKG_VERSION")), status: Status::NotRun });
        }
        checks.push(match self.fr28 {
            Some(same) => Check { id: "FR-28", subject: "seeded chat twice".into(), detail: if same { "byte-identical".into() } else { "NOT byte-identical".into() }, status: if same { Status::Pass } else { Status::Fail } },
            None => Check { id: "FR-28", subject: "seeded chat twice".into(), detail: "not run in this report".into(), status: Status::NotRun },
        });
        if let Some((correct, total)) = self.tasks {
            let pass = super::tasks::meets_s20(correct, total);
            checks.push(Check { id: "S-20", subject: "task agreement".into(), detail: format!("{correct} of {total} (at least {}%)", super::tasks::S20_MARK_PERCENT), status: if pass { Status::Pass } else { Status::Fail } });
        }
        Scorecard { checks, marks: marks.name() }
    }
}

impl Scorecard {
    /// "alpha.1" or "alpha.4": the marks this card was scored against.
    pub fn marks_label(&self) -> &'static str {
        if self.marks == "alpha4" { "alpha.4" } else { "alpha.1" }
    }

    pub fn checks(&self) -> &[Check] {
        &self.checks
    }

    /// No check failed. Checks that were not run are listed and do not count as failures.
    pub fn passed(&self) -> bool {
        !self.checks.iter().any(|c| c.status == Status::Fail)
    }

    pub fn render(&self) -> String {
        let mut o = String::new();
        if self.marks == "alpha4" {
            let _ = writeln!(o, "Marks: the alpha.4 marks of Requirements §11 (the owner's decision of 2026-12-07: the alpha.1 table with the English top-token share at least 0.93 and Thai at least 0.95; the code floors set after the first measurement on the alpha.4 kernels, plan §7 item 1a)");
        } else {
            let _ = writeln!(o, "Marks: the alpha.1 marks of Requirements §11 (the owner's decision of 2026-12-07; about twice the worst value measured on 2026-12-06)");
        }
        for c in &self.checks {
            let s = match c.status {
                Status::Pass => "PASS   ",
                Status::Fail => "FAIL   ",
                Status::NotRun => "NOT RUN",
            };
            let _ = writeln!(o, "  {s} {:<5} {}: {}", c.id, c.subject, c.detail);
        }
        let _ = writeln!(o, "  S-19 the cost of the 4-bit file: reported only, no mark (Requirements §11)");
        let (pass, fail, not_run) = (self.count(Status::Pass), self.count(Status::Fail), self.count(Status::NotRun));
        let _ = writeln!(o, "  RESULT: {} ({pass} passed, {fail} failed, {not_run} not run)", if fail == 0 { "PASS" } else { "FAIL" });
        if not_run > 0 && fail == 0 {
            let names: Vec<String> = self.checks.iter().filter(|c| c.status == Status::NotRun).map(|c| format!("{} {}", c.id, c.subject)).collect();
            let _ = writeln!(o, "  Not run, and so not shown to pass: {}", names.join("; "));
        }
        o
    }

    fn count(&self, s: Status) -> usize {
        self.checks.iter().filter(|c| c.status == s).count()
    }
}
