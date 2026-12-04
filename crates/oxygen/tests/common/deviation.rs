//! The int8 deviation measures (FR-58, S-12) as pure functions. Per prompt: the largest
//! logit error against the 64-bit reference over all positions and over the positions
//! after the first, the error at each position, the top-1 matches (near-ties as S-3
//! excepted) and the first position at which the greedy continuation departs (S-4's
//! rule: the first near-tie stops the comparison). Per category the prompts are pooled.
//! Nothing here judges until the owner sets thresholds (S-12, Requirements §13).

/// What one prompt measured.
#[derive(Debug, Clone, PartialEq)]
pub struct Deviation {
    /// The largest absolute logit difference at each position, in order.
    pub position_errors: Vec<f64>,
    /// Positions whose top token is compared (reference gap at least the near-tie gap).
    pub top1_compared: usize,
    pub top1_matched: usize,
    /// The reference's top-two gap at each compared position whose top token did not match.
    pub missed_gaps: Vec<f64>,
    /// The continuation index of the first departure from the reference, if the
    /// comparison reached one before a near-tie or the end.
    pub departure: Option<usize>,
    /// The reference continuation's length.
    pub continuation: usize,
}

/// One category's prompts pooled.
#[derive(Debug, Clone, PartialEq)]
pub struct CategoryDeviation {
    pub category: String,
    pub prompts: usize,
    pub max_error: f64,
    /// The largest error at any position but the first of each prompt.
    pub max_error_after_first: f64,
    /// The median of the per-position errors of all the category's positions.
    pub median_error: f64,
    pub top1_compared: usize,
    pub top1_matched: usize,
    /// The reference gap at every missed position of the category.
    pub missed_gaps: Vec<f64>,
    /// The first departure of each prompt's continuation, in prompt order.
    pub departures: Vec<Option<usize>>,
}

/// S-3's near-tie gap: reference logits closer than this form a tie where either token passes.
const NEAR_TIE_GAP: f64 = super::compare::NEAR_TIE_GAP;

fn argmax(row: impl Iterator<Item = f64>) -> usize {
    let mut best = (f64::MIN, 0);
    for (i, v) in row.enumerate() {
        if v > best.0 {
            best = (v, i);
        }
    }
    best.1
}

/// The measures of one prompt. `reference` is `[positions, vocab]`; `gaps` the reference's
/// top-two gap per position; the ids are the engine's and the reference's greedy continuations,
/// `continuation_gaps` the reference's gap before each of its continuation tokens.
pub fn deviation(
    engine: &[f32],
    reference: &[f64],
    vocab: usize,
    gaps: &[f64],
    engine_ids: &[u32],
    reference_ids: &[u32],
    continuation_gaps: &[f64],
) -> Result<Deviation, String> {
    if vocab == 0 || engine.len() != reference.len() || reference.len() % vocab != 0 {
        return Err(format!("{} engine logits against {} reference logits of vocabulary {vocab}", engine.len(), reference.len()));
    }
    let positions = reference.len() / vocab;
    if gaps.len() != positions {
        return Err(format!("{} gaps for {positions} positions", gaps.len()));
    }
    if let Some(i) = engine.iter().position(|v| !v.is_finite()) {
        return Err(format!("engine logits contain NaN or infinity at position {}", i / vocab));
    }
    if continuation_gaps.len() < reference_ids.len() {
        return Err(format!("{} gaps for {} reference tokens", continuation_gaps.len(), reference_ids.len()));
    }
    let mut position_errors = Vec::with_capacity(positions);
    let (mut compared, mut matched) = (0, 0);
    let mut missed_gaps = Vec::new();
    for (p, (e, r)) in engine.chunks(vocab).zip(reference.chunks(vocab)).enumerate() {
        position_errors.push(e.iter().zip(r).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0f64, f64::max));
        if gaps[p] >= NEAR_TIE_GAP {
            compared += 1;
            if argmax(e.iter().map(|&v| f64::from(v))) == argmax(r.iter().copied()) {
                matched += 1;
            } else {
                missed_gaps.push(gaps[p]);
            }
        }
    }
    let mut departure = None;
    for (i, want) in reference_ids.iter().enumerate() {
        if continuation_gaps[i] < NEAR_TIE_GAP {
            break;
        }
        if engine_ids.get(i) != Some(want) {
            departure = Some(i);
            break;
        }
    }
    let reached_end = departure.is_none() && continuation_gaps.iter().take(reference_ids.len()).all(|&g| g >= NEAR_TIE_GAP);
    if reached_end && engine_ids.len() > reference_ids.len() {
        departure = Some(reference_ids.len());
    }
    Ok(Deviation {
        position_errors,
        top1_compared: compared,
        top1_matched: matched,
        missed_gaps,
        departure,
        continuation: reference_ids.len(),
    })
}

/// Pools one category's prompts.
pub fn pool(category: &str, prompts: &[Deviation]) -> CategoryDeviation {
    let mut all: Vec<f64> = prompts.iter().flat_map(|d| d.position_errors.iter().copied()).collect();
    let max_error = all.iter().copied().fold(0f64, f64::max);
    let max_error_after_first =
        prompts.iter().flat_map(|d| d.position_errors.iter().skip(1).copied()).fold(0f64, f64::max);
    all.sort_by(|a, b| a.partial_cmp(b).expect("errors are finite"));
    CategoryDeviation {
        category: category.to_owned(),
        prompts: prompts.len(),
        max_error,
        max_error_after_first,
        median_error: all.get(all.len() / 2).copied().unwrap_or(0.0),
        top1_compared: prompts.iter().map(|d| d.top1_compared).sum(),
        top1_matched: prompts.iter().map(|d| d.top1_matched).sum(),
        missed_gaps: prompts.iter().flat_map(|d| d.missed_gaps.iter().copied()).collect(),
        departures: prompts.iter().map(|d| d.departure).collect(),
    }
}

impl CategoryDeviation {
    /// The share of compared positions whose top token matches (1 when none was compared).
    pub fn top1_share(&self) -> f64 {
        if self.top1_compared == 0 {
            1.0
        } else {
            self.top1_matched as f64 / self.top1_compared as f64
        }
    }

    /// The earliest continuation index at which any prompt departs.
    pub fn first_departure(&self) -> Option<usize> {
        self.departures.iter().flatten().copied().min()
    }
}

/// The owner's thresholds (S-12); a field left `None` judges nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Thresholds {
    pub max_error: Option<f64>,
    pub max_error_after_first: Option<f64>,
    pub median_error: Option<f64>,
    /// The least share of compared positions whose top token must match.
    pub min_top1_share: Option<f64>,
    /// The earliest continuation index at which any prompt may depart.
    pub min_first_departure: Option<usize>,
}

/// Why a category fails its thresholds; empty when it passes (or nothing is set).
pub fn judge(c: &CategoryDeviation, t: &Thresholds) -> Vec<String> {
    let mut why = Vec::new();
    let mut over = |name: &str, value: f64, limit: Option<f64>| {
        if let Some(limit) = limit {
            if value > limit {
                why.push(format!("{}: {name} {value:.3} is over {limit}", c.category));
            }
        }
    };
    over("largest logit error", c.max_error, t.max_error);
    over("largest logit error after the first position", c.max_error_after_first, t.max_error_after_first);
    over("median logit error", c.median_error, t.median_error);
    if let Some(least) = t.min_top1_share {
        if c.top1_share() < least {
            why.push(format!("{}: top-1 match {:.1}% is under {:.1}%", c.category, 100.0 * c.top1_share(), 100.0 * least));
        }
    }
    if let (Some(least), Some(first)) = (t.min_first_departure, c.first_departure()) {
        if first < least {
            why.push(format!("{}: a greedy continuation departs at index {first}, before {least}", c.category));
        }
    }
    why
}

fn row(c: &CategoryDeviation) -> String {
    let first = c.first_departure().map_or("none".to_owned(), |i| i.to_string());
    let departed = c.departures.iter().flatten().count();
    format!(
        "{:>9.3} {:>10.3} {:>8.3} {:>7.1}% {:>5}/{:<2} {:>6}",
        c.max_error,
        c.max_error_after_first,
        c.median_error,
        100.0 * c.top1_share(),
        departed,
        c.prompts,
        first
    )
}

/// The table the harness prints: the int8 mode's measures with the f32 mode's beside them.
pub fn render(int8: &[CategoryDeviation], f32: &[CategoryDeviation]) -> String {
    let mut out = String::new();
    let head = format!("{:>9} {:>10} {:>8} {:>8} {:>8} {:>6}", "max err", "after 1st", "median", "top-1", "departed", "first");
    out.push_str(&format!("{:11} {:>7} | int8: {head} | f32: {head}\n", "category", "prompts"));
    for c in int8 {
        let beside = f32.iter().find(|o| o.category == c.category).map_or(String::from("-"), row);
        out.push_str(&format!("{:11} {:>7} | {} | {}\n", c.category, c.prompts, row(c), beside));
    }
    out
}

/// The size behind a top-1 share: positions compared and missed, and how close the misses were
/// (the reference's top-two gap at each; a gap under 0.1 logit is a near-tie in spirit).
pub fn render_misses(c: &CategoryDeviation) -> String {
    let mut gaps = c.missed_gaps.clone();
    gaps.sort_by(|a, b| a.partial_cmp(b).expect("gaps are finite"));
    let listed: Vec<String> = gaps.iter().map(|g| format!("{g:.3}")).collect();
    format!(
        "{}: {} of {} compared positions missed; reference gaps at the misses (sorted): [{}]; {} under 0.1, {} under 0.5",
        c.category,
        c.top1_compared - c.top1_matched,
        c.top1_compared,
        listed.join(", "),
        gaps.iter().filter(|&&g| g < 0.1).count(),
        gaps.iter().filter(|&&g| g < 0.5).count()
    )
}
