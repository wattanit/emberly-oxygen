//! What differs between the models the benchmark runs (FR-68, Spec §12): the matrix shapes of the
//! kernel groups, the vocabulary of the sampling group, the cache size at the full context and which
//! workload text a model uses. Pure, so it is unit-tested from `tests/bench_support.rs`.

/// The model dimensions the benchmark needs, from the model's own configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dims {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub context: usize,
}

/// Every matrix shape in the forward pass, as `[rows, columns]` with the projections that use it.
/// For SmolLM2-135M these are exactly the shapes of the series since 0.1.0.
pub fn kernel_sizes(d: &Dims) -> Vec<(usize, usize, &'static str)> {
    vec![
        (d.heads * d.head_dim, d.hidden, "query and attention output"),
        (d.kv_heads * d.head_dim, d.hidden, "key and value"),
        (d.inter, d.hidden, "MLP gate and up"),
        (d.hidden, d.inter, "MLP down"),
        (d.vocab, d.hidden, "tied output projection"),
    ]
}

/// The shapes of the batched products (the key and value projections are too small to tile well and
/// are not timed on their own).
pub fn batched_shapes(d: &Dims) -> Vec<(usize, usize, &'static str)> {
    vec![
        (d.inter, d.hidden, "MLP gate and up"),
        (d.hidden, d.inter, "MLP down"),
        (d.heads * d.head_dim, d.hidden, "query and attention output"),
    ]
}

/// The key-value cache for `positions` positions: keys and values of every layer, in f32.
pub fn kv_cache_bytes(d: &Dims, positions: usize) -> u64 {
    (2 * d.layers * d.kv_heads * d.head_dim * positions * 4) as u64
}

/// One entry of `prompts.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub id: String,
    /// The model the text is for; `None` is the text every model without its own uses.
    pub model: Option<String>,
    pub prompt_tokens: usize,
}

/// The entries a model runs: for each workload id its own text when the list has one tagged for it,
/// otherwise the shared (untagged) one; another model's text is never used. In the list's order of ids.
pub fn select<'a>(entries: &'a [Entry], model: &str) -> Vec<&'a Entry> {
    let mut ids: Vec<&str> = Vec::new();
    for e in entries {
        if !ids.contains(&e.id.as_str()) {
            ids.push(&e.id);
        }
    }
    ids.into_iter()
        .filter_map(|id| {
            let of_id = || entries.iter().filter(move |e| e.id == id);
            of_id().find(|e| e.model.as_deref() == Some(model)).or_else(|| of_id().find(|e| e.model.is_none()))
        })
        .collect()
}

/// The groups of rows a run records (FR-68, Spec §12). `shipping` is the shipping configuration's
/// run: the two workloads and the cache size only, for either weight format. The full run adds the
/// kernel, sampling, prefill and thread groups (the kernel and sampling groups only in `f32`, as they
/// do not read the weights).
pub fn groups(shipping: bool, f32: bool) -> Vec<&'static str> {
    if shipping {
        return vec!["workloads", "memory"];
    }
    let mut groups = vec!["workloads"];
    if f32 {
        groups.extend(["kernels", "batched", "sampling"]);
    }
    groups.extend(["memory", "prefill", "threads"]);
    groups
}
