//! Negative controls (Spec §17): deliberate faults that make the engine wrong
//! in a known way, so a test can check that the harness notices.
//!
//! Without the `negative-controls` feature `Fault` has no values at all, so a
//! normal build contains no faulty arithmetic and nothing can switch one on;
//! the hooks below then compile to nothing. With the feature, a `Model` can be
//! given one fault (`Model::inject_fault`), and with none injected the engine
//! computes exactly what it does without the feature.

/// A way of making the forward pass wrong.
#[cfg(feature = "negative-controls")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// RoPE pairs dimension `2i` with `2i + 1` instead of `i` with `i + d/2`.
    InterleavedRope,
    /// The first logit at one position is 2e-3 too high: just over S-1's 1e-3.
    PerturbedLogit { position: usize },
    /// The logits come from the residual stream without the final RMSNorm.
    NoFinalNorm,
    /// Every row of the batched prompt pass attends to the whole prompt, as a
    /// missing causal mask would (FR-40, Spec §7): the future leaks into every
    /// position's logits.
    UnmaskedAttention,
    /// The last worker's range of every threaded product is never computed and
    /// its outputs stay zero, as a lost range in the division of work would
    /// leave them (FR-43, Spec §17). Acts only where there are workers: with
    /// one thread there is no division to get wrong.
    SkippedRows,
    /// The last, partial tile of every blocked product is never written: the
    /// outputs of the inputs that do not fill a whole panel stay zero, as a loop
    /// that forgot its edge would leave them (FR-46, Spec §17). Acts through the
    /// pool, like `SkippedRows`, and only in the blocked products `prefill` uses.
    UnfinishedTile,
    /// Sampling applies top-p before temperature, so it cuts the distribution
    /// of the unscaled logits (Spec §8, §17). Temperature and top-k commute, so
    /// moving top-p is the order change that gives a different distribution.
    SwappedSamplingOrder,
    /// The repetition penalty is inverted: positive logits of repeated tokens
    /// are multiplied and negative ones divided (FR-27).
    PenaltyWrongSign,
    /// Every scale of one quantized matrix, the middle layer's `down_proj`, is doubled, as a
    /// wrong rescaling in the quantizer would leave it (FR-58, Spec §17). Applied to the weights
    /// when injected, and only in the int8 mode. One block's scale doubled changes nothing
    /// beyond the quantization's own noise (plan 0.5.0 §7), so the fault is the whole matrix.
    WrongScale,
    /// The bias of every query, key and value projection is never added, as a loader that forgot the
    /// bias tensors, or a forward pass that skipped the addition, would leave it (FR-61, Spec §17).
    /// Acts only where there is a bias: a model without one is unchanged.
    DroppedBias,
    /// RoPE of the verify pass is applied at the position after each row's own, as a verify pass that
    /// counted its start from the wrong place would (FR-72, Spec §17). Acts only in `verify`: the
    /// prompt pass, the one-token step and generation without speculation are unchanged.
    VerifyPositionOffset,
    /// The target's cache is not truncated after a round: the positions of rejected proposals stay
    /// and are read by the next round, as a speculation that forgot its rollback would (FR-74,
    /// Spec §17). Acts only in speculation.
    NoRollback,
    /// Every proposal is accepted in the sampled step, whatever `q / p` says (FR-75, Spec §17): the
    /// output follows the drafter's distribution where it differs from the target's. Acts only in
    /// sampled speculation.
    AcceptAll,
    /// A rejection draws the round's token from `q` and not from the residual `max(0, q - p)`
    /// (FR-75, Spec §17): the output is biased towards what the drafter proposes too often. Acts
    /// only in sampled speculation.
    ResidualFromTarget,
}

/// Uninhabited: there is no way to build one.
#[cfg(not(feature = "negative-controls"))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum Fault {}

#[cfg(feature = "negative-controls")]
impl Fault {
    pub(crate) fn interleaves_rope(self) -> bool {
        self == Fault::InterleavedRope
    }

    pub(crate) fn skips_final_norm(self) -> bool {
        self == Fault::NoFinalNorm
    }

    pub(crate) fn unmasks_attention(self) -> bool {
        self == Fault::UnmaskedAttention
    }

    pub(crate) fn swaps_sampling_order(self) -> bool {
        self == Fault::SwappedSamplingOrder
    }

    pub(crate) fn flips_penalty_sign(self) -> bool {
        self == Fault::PenaltyWrongSign
    }

    pub(crate) fn drops_bias(self) -> bool {
        self == Fault::DroppedBias
    }

    pub(crate) fn offsets_verify_position(self) -> bool {
        self == Fault::VerifyPositionOffset
    }

    pub(crate) fn skips_rollback(self) -> bool {
        self == Fault::NoRollback
    }

    pub(crate) fn accepts_all(self) -> bool {
        self == Fault::AcceptAll
    }

    pub(crate) fn residual_from_target(self) -> bool {
        self == Fault::ResidualFromTarget
    }
}

#[cfg(not(feature = "negative-controls"))]
impl Fault {
    pub(crate) fn interleaves_rope(self) -> bool {
        match self {}
    }

    pub(crate) fn skips_final_norm(self) -> bool {
        match self {}
    }

    pub(crate) fn unmasks_attention(self) -> bool {
        match self {}
    }

    pub(crate) fn swaps_sampling_order(self) -> bool {
        match self {}
    }

    pub(crate) fn flips_penalty_sign(self) -> bool {
        match self {}
    }

    pub(crate) fn drops_bias(self) -> bool {
        match self {}
    }

    pub(crate) fn offsets_verify_position(self) -> bool {
        match self {}
    }

    pub(crate) fn skips_rollback(self) -> bool {
        match self {}
    }

    pub(crate) fn accepts_all(self) -> bool {
        match self {}
    }

    pub(crate) fn residual_from_target(self) -> bool {
        match self {}
    }
}

/// Adds 2e-3, just over S-1's 1e-3, to the first logit at the faulty position.
#[cfg(feature = "negative-controls")]
pub(crate) fn perturb_logits(fault: Option<Fault>, position: usize, logits: &mut [f32]) {
    if fault == Some(Fault::PerturbedLogit { position }) {
        logits[0] += 2e-3;
    }
}

#[cfg(not(feature = "negative-controls"))]
pub(crate) fn perturb_logits(_fault: Option<Fault>, _position: usize, _logits: &mut [f32]) {}

/// RoPE with the wrong pairing: dimension `2i` rotates with `2i + 1`, at the
/// same angles as the correct pairing gives pair `i`.
#[cfg(feature = "negative-controls")]
pub(crate) fn rope_interleaved(_fault: Fault, x: &mut [f32], position: usize, heads: usize, head_dim: usize, theta: f32) {
    assert_eq!(x.len(), heads * head_dim);
    let angles = crate::legacy::ops::rope_angles(position, head_dim, theta);
    for head in x.chunks_exact_mut(head_dim) {
        for (i, &(cos, sin)) in angles.iter().enumerate() {
            let (a, b) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = a * cos - b * sin;
            head[2 * i + 1] = b * cos + a * sin;
        }
    }
}

#[cfg(not(feature = "negative-controls"))]
pub(crate) fn rope_interleaved(fault: Fault, _x: &mut [f32], _position: usize, _heads: usize, _head_dim: usize, _theta: f32) {
    match fault {}
}
