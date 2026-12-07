//! S-20, FR-102: the task check. A fixed set of chat tasks with known answers, run by the engine with the chat
//! template and greedy decoding, scored by an exact match after normalising; no reference run (owner, 2026-12-07).
//! The share answered correctly is held against S-20's mark: at least 95% (owner, 2026-12-07; Requirements §11).

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;

use super::reference::QualityError;

#[derive(Debug, Clone, PartialEq)]
pub struct Task {
    pub id: String,
    pub kind: String,
    pub system: Option<String>,
    pub user: String,
    /// The accepted answers; the reply is correct when it equals one of them after normalising.
    pub accept: Vec<String>,
    /// The answer is a comma-separated list whose order does not matter.
    pub unordered: bool,
    /// Keep the case when comparing (a task about capital letters).
    pub case_sensitive: bool,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct TaskSet {
    pub tasks: Vec<Task>,
}

/// The most new tokens a task may ask for (plan task 18.1).
pub const MAX_NEW_TOKENS: usize = 48;
const KINDS: [&str; 6] = ["arithmetic", "fact", "thai", "code", "format", "list"];

impl TaskSet {
    pub fn load(path: &Path) -> Result<TaskSet, QualityError> {
        let text = std::fs::read_to_string(path).map_err(|e| QualityError::File { path: path.into(), reason: e.to_string() })?;
        let meta: Value = serde_json::from_str(&text).map_err(|e| QualityError::Malformed { path: path.into(), reason: e.to_string() })?;
        let bad = |reason: String| QualityError::Malformed { path: path.into(), reason };
        let list = meta["tasks"].as_array().ok_or_else(|| bad("no list of tasks".into()))?;
        let mut tasks = Vec::new();
        for (i, v) in list.iter().enumerate() {
            let text = |key: &str| v[key].as_str().map(str::to_owned);
            let id = text("id").ok_or_else(|| bad(format!("task {i} has no id")))?;
            let kind = text("kind").ok_or_else(|| bad(format!("task {id} has no kind")))?;
            if !KINDS.contains(&kind.as_str()) {
                return Err(bad(format!("task {id}: unknown kind `{kind}`")));
            }
            let user = text("user").filter(|u| !u.trim().is_empty()).ok_or_else(|| bad(format!("task {id} has no question")))?;
            let accept: Vec<String> = v["accept"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect()).unwrap_or_default();
            if accept.is_empty() || accept.iter().any(|a| a.trim().is_empty()) {
                return Err(bad(format!("task {id} has no answer to check against")));
            }
            let max_new_tokens = v["max_new_tokens"].as_u64().unwrap_or(MAX_NEW_TOKENS as u64) as usize;
            if max_new_tokens == 0 || max_new_tokens > MAX_NEW_TOKENS {
                return Err(bad(format!("task {id}: max_new_tokens {max_new_tokens} is not from 1 to {MAX_NEW_TOKENS}")));
            }
            if tasks.iter().any(|t: &Task| t.id == id) {
                return Err(bad(format!("two tasks are called {id}")));
            }
            tasks.push(Task { id, kind, system: text("system"), user, accept, unordered: v["unordered"].as_bool().unwrap_or(false), case_sensitive: v["case_sensitive"].as_bool().unwrap_or(false), max_new_tokens });
        }
        if tasks.is_empty() {
            return Err(bad("no tasks".into()));
        }
        Ok(TaskSet { tasks })
    }
}

/// What a reply is compared as: the case folded unless `case_sensitive`, runs of white space made one space, the
/// space around commas dropped, and quotes, asterisks, full stops and the like trimmed from both ends.
pub fn normalize(text: &str, case_sensitive: bool) -> String {
    let folded = if case_sensitive { text.to_owned() } else { text.to_lowercase() };
    let mut s = folded.split_whitespace().collect::<Vec<_>>().join(" ");
    s = s.replace(" ,", ",").replace(", ", ",");
    let trim = |c: char| matches!(c, '.' | '!' | '?' | '"' | '\'' | '`' | '*' | '。' | ' ' | '“' | '”' | '‘' | '’');
    s.trim_matches(trim).to_owned()
}

fn items(text: &str, case_sensitive: bool) -> BTreeSet<String> {
    text.split([',', '\n']).map(|p| normalize(p, case_sensitive)).filter(|p| !p.is_empty()).collect()
}

pub fn matches(task: &Task, reply: &str) -> bool {
    if task.unordered {
        let got = items(reply, task.case_sensitive);
        task.accept.iter().any(|a| items(a, task.case_sensitive) == got)
    } else {
        let got = normalize(reply, task.case_sensitive);
        task.accept.iter().any(|a| normalize(a, task.case_sensitive) == got)
    }
}

/// What the engine said to one task.
#[derive(Debug, Clone)]
pub struct Answer {
    pub text: String,
    /// The reply ended at the token limit, not at its end.
    pub cut: bool,
}

#[derive(Debug, Clone)]
pub struct Outcome {
    pub id: String,
    pub kind: String,
    pub reply: String,
    pub correct: bool,
    pub cut: bool,
    /// The engine could not answer (a refused request); counts as wrong.
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TaskReport {
    pub outcomes: Vec<Outcome>,
}

/// Runs every task through `answer`, in the file's order.
pub fn run(set: &TaskSet, answer: &mut dyn FnMut(&Task) -> Result<Answer, String>) -> TaskReport {
    let outcomes = set
        .tasks
        .iter()
        .map(|t| match answer(t) {
            Ok(a) => Outcome { id: t.id.clone(), kind: t.kind.clone(), correct: matches(t, &a.text), cut: a.cut, reply: a.text, error: None },
            Err(e) => Outcome { id: t.id.clone(), kind: t.kind.clone(), reply: String::new(), correct: false, cut: false, error: Some(e) },
        })
        .collect();
    TaskReport { outcomes }
}

/// S-20's mark: the share of the tasks answered correctly, at least, in per cent (owner, 2026-12-07).
pub const S20_MARK_PERCENT: usize = 95;

/// Whether `correct` of `total` tasks meets S-20's mark; no task run is no pass.
pub fn meets_s20(correct: usize, total: usize) -> bool {
    total > 0 && correct * 100 >= S20_MARK_PERCENT * total
}

impl TaskReport {
    /// Whether the share answered correctly meets S-20's mark.
    pub fn passed(&self) -> bool {
        meets_s20(self.correct(), self.outcomes.len())
    }

    pub fn correct(&self) -> usize {
        self.outcomes.iter().filter(|o| o.correct).count()
    }

    pub fn share(&self) -> f64 {
        self.correct() as f64 / self.outcomes.len().max(1) as f64
    }

    /// (kind, correct, total), in the order the kinds first appear.
    pub fn by_kind(&self) -> Vec<(String, usize, usize)> {
        let mut rows: Vec<(String, usize, usize)> = Vec::new();
        for o in &self.outcomes {
            match rows.iter_mut().find(|r| r.0 == o.kind) {
                Some(r) => {
                    r.1 += o.correct as usize;
                    r.2 += 1;
                }
                None => rows.push((o.kind.clone(), o.correct as usize, 1)),
            }
        }
        rows
    }

    pub fn render(&self) -> String {
        let mut out = String::from("\nS-20 the task check (FR-102; greedy replies scored against known answers, no reference run)\n");
        for o in &self.outcomes {
            let verdict = match (&o.error, o.correct, o.cut) {
                (Some(_), _, _) => "ERROR",
                (_, true, _) => "correct",
                (_, false, true) => "WRONG (cut at the token limit)",
                _ => "WRONG",
            };
            let shown = match &o.error {
                Some(e) => e.clone(),
                None => o.reply.split_whitespace().collect::<Vec<_>>().join(" "),
            };
            let shown: String = if shown.chars().count() > 70 { shown.chars().take(70).collect::<String>() + "…" } else { shown };
            out.push_str(&format!("  {:<14} {:<8} {}\n", o.id, verdict, shown));
        }
        for (kind, ok, total) in self.by_kind() {
            out.push_str(&format!("  {kind}: {ok} of {total}\n"));
        }
        let cut = self.outcomes.iter().filter(|o| o.cut).count();
        out.push_str(&format!("  answered correctly: {} of {} ({:.1}%); cut at the token limit: {cut}\n", self.correct(), self.outcomes.len(), 100.0 * self.share()));
        out.push_str(&format!("  {}    S-20  task agreement: {} of {} (mark: at least {S20_MARK_PERCENT}%)\n", if self.passed() { "PASS" } else { "FAIL" }, self.correct(), self.outcomes.len()));
        out
    }
}
