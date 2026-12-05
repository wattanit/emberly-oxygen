//! The key-value cache layout (Spec §3.2, FR-91, FR-92): the sliding ring, the global cache and their size.
//!
//! A sliding layer keeps `window + margin` positions in a ring: position `p` lives in slot `p % capacity`, so a
//! query at `p` finds the last `window` positions, and the margin keeps `margin` older ones that a turn changing
//! its last tokens can still reuse (Spec §7). A global layer keeps every position of the context in use. K and V
//! are both stored on every layer, global ones included (Spec §3.2). Sizes are worked out before anything is
//! allocated, and a context over the budget is refused with both figures (FR-91).

use std::ops::Range;

use crate::model::{LayerKind, TextConfig};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum KvError {
    #[error("a context of {context} positions needs {needed} bytes of key-value cache, over the budget of {budget} bytes")]
    OverBudget { context: usize, needed: u64, budget: u64 },
}

/// The ring of a sliding layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ring {
    window: usize,
    margin: usize,
}

impl Ring {
    pub fn new(window: usize, margin: usize) -> Self {
        assert!(window > 0, "a window of zero positions");
        Self { window, margin }
    }

    /// Positions the ring holds: the window plus the margin.
    pub fn capacity(&self) -> usize {
        self.window + self.margin
    }

    /// The slot of a position.
    pub fn slot(&self, position: usize) -> usize {
        position % self.capacity()
    }

    /// The positions a query at `position` attends to: the last `window`, itself included.
    pub fn visible(&self, position: usize) -> Range<usize> {
        (position + 1).saturating_sub(self.window)..position + 1
    }

    /// Whether `position` is still in the ring once `newest` has been written.
    pub fn holds(&self, position: usize, newest: usize) -> bool {
        position <= newest && newest - position < self.capacity()
    }
}

/// What the cache of a model costs, by layer.
#[derive(Debug, Clone)]
pub struct KvPlan {
    ring: Ring,
    context: usize,
    layers: Vec<u64>,
}

impl KvPlan {
    pub fn new(config: &TextConfig, context: usize, margin: usize) -> Self {
        let ring = Ring::new(config.sliding_window as usize, margin);
        let layers = config
            .layer_kinds
            .iter()
            .map(|&kind| {
                let positions = match kind {
                    LayerKind::Sliding => ring.capacity(),
                    LayerKind::Global => context,
                };
                // keys and values, 16 bits each
                positions as u64 * config.kv_heads(kind) * config.head_dim(kind) * 2 * 2
            })
            .collect();
        Self { ring, context, layers }
    }

    pub fn ring(&self) -> Ring {
        self.ring
    }

    pub fn context(&self) -> usize {
        self.context
    }

    /// Bytes of one layer's keys and values.
    pub fn layer_bytes(&self, layer: usize) -> u64 {
        self.layers[layer]
    }

    pub fn bytes(&self) -> u64 {
        self.layers.iter().sum()
    }

    /// Refuse a plan over `budget` bytes, naming the context and both figures.
    pub fn check(&self, budget: u64) -> Result<(), KvError> {
        let needed = self.bytes();
        if needed > budget {
            return Err(KvError::OverBudget { context: self.context, needed, budget });
        }
        Ok(())
    }
}
