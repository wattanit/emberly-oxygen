//! The key-value cache (Spec §3): per layer, one growing `Vec<f32>` for keys
//! and one for values, each laid out `[position][kv_heads × head_dim]`.
//! Appending a position is one extend, and reading position `t` is one
//! contiguous slice, so attention walks the cache without any gathering.

use std::sync::Arc;

use crate::Error;

/// Each layer's keys and values are shared (`Arc`), so the worker threads can
/// hold a handle on them for one attention call without `unsafe` and without a
/// copy (FR-43, Spec §4). A call hands out clones and every one is dropped
/// before the call returns, so the next append finds the only handle and
/// extends the vector in place; if one were kept, `Arc::make_mut` would copy
/// rather than corrupt anything.
pub(crate) struct KvCache {
    keys: Vec<Arc<Vec<f32>>>,
    values: Vec<Arc<Vec<f32>>>,
    /// `kv_heads × head_dim`: the values stored per position.
    width: usize,
    /// The model's context length: no layer holds more positions than this.
    max_positions: usize,
}

impl KvCache {
    /// An empty cache. Nothing is reserved up front: at the full context a
    /// 30-layer SmolLM2 cache is hundreds of megabytes, and most runs are short.
    pub fn new(layers: usize, kv_heads: usize, head_dim: usize, max_positions: usize) -> KvCache {
        KvCache {
            keys: vec![Arc::new(Vec::new()); layers],
            values: vec![Arc::new(Vec::new()); layers],
            width: kv_heads * head_dim,
            max_positions,
        }
    }

    /// Positions stored so far. Every layer holds the same number between steps.
    pub fn len(&self) -> usize {
        self.keys.first().map_or(0, |keys| keys.len() / self.width.max(1))
    }

    /// Whether one more position fits. The forward pass asks before it touches
    /// any layer, so a step that does not fit leaves the cache as it was.
    pub fn ensure_room(&self) -> Result<(), Error> {
        if self.len() >= self.max_positions {
            return Err(self.full());
        }
        Ok(())
    }

    /// Appends one position's key and value to a layer.
    /// Panics if either has the wrong width or the layer does not exist: the
    /// engine builds both from the configuration, so that is an internal bug.
    pub fn append(&mut self, layer: usize, key: &[f32], value: &[f32]) -> Result<(), Error> {
        assert_eq!(key.len(), self.width, "a key holds kv_heads × head_dim values");
        assert_eq!(value.len(), self.width, "a value holds kv_heads × head_dim values");
        if self.keys[layer].len() / self.width.max(1) >= self.max_positions {
            return Err(self.full());
        }
        Arc::make_mut(&mut self.keys[layer]).extend_from_slice(key);
        Arc::make_mut(&mut self.values[layer]).extend_from_slice(value);
        Ok(())
    }

    /// The key of one position: `kv_heads × head_dim` values, head after head.
    #[cfg(test)]
    pub fn key(&self, layer: usize, position: usize) -> &[f32] {
        Self::at(&self.keys[layer], self.width, position)
    }

    /// Drops every layer's positions from `len` on (FR-74, Spec §3).
    // Used by speculation from Phase 46; the tests use it now.
    #[allow(dead_code)]
    pub fn truncate(&mut self, len: usize) {
        assert!(len <= self.len(), "truncate cannot grow the cache: {len} positions asked, {} held", self.len());
        let values = len * self.width;
        for layer in 0..self.keys.len() {
            Arc::make_mut(&mut self.keys[layer]).truncate(values);
            Arc::make_mut(&mut self.values[layer]).truncate(values);
        }
    }

    /// All of a layer's keys, `[position][kv_heads × head_dim]` flat.
    pub fn keys(&self, layer: usize) -> &[f32] {
        &self.keys[layer]
    }

    /// All of a layer's values, laid out like the keys.
    pub fn values(&self, layer: usize) -> &[f32] {
        &self.values[layer]
    }

    /// Shared handles on a layer's keys and values for the worker threads.
    /// The caller drops them before it appends again (see the type's note).
    pub fn shared(&self, layer: usize) -> (Arc<Vec<f32>>, Arc<Vec<f32>>) {
        (self.keys[layer].clone(), self.values[layer].clone())
    }

    /// How many handles hold a layer's keys, the cache's own included.
    #[cfg(test)]
    pub fn handles(&self, layer: usize) -> usize {
        Arc::strong_count(&self.keys[layer])
    }

    /// The value of one position, laid out like a key.
    #[cfg(test)]
    pub fn value(&self, layer: usize, position: usize) -> &[f32] {
        Self::at(&self.values[layer], self.width, position)
    }

    #[cfg(test)]
    fn at(data: &[f32], width: usize, position: usize) -> &[f32] {
        assert!(
            (position + 1) * width <= data.len(),
            "position {position} is not in the cache ({} positions)",
            data.len() / width.max(1)
        );
        &data[position * width..(position + 1) * width]
    }

    fn full(&self) -> Error {
        Error::Rejected(format!(
            "the context is full: the model holds at most {} positions (FR-18)",
            self.max_positions
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key whose values say where they belong: layer, position, then index.
    fn entry(layer: usize, position: usize, width: usize, offset: f32) -> Vec<f32> {
        (0..width).map(|i| offset + (layer * 1000 + position * 10 + i) as f32).collect()
    }

    // Spec §3: positions come back in the order they went in, in the [position][kv_heads × head_dim] layout.
    #[test]
    fn positions_read_back_in_order() {
        let (kv_heads, head_dim) = (3, 4);
        let width = kv_heads * head_dim;
        let mut cache = KvCache::new(2, kv_heads, head_dim, 16);
        assert_eq!(cache.len(), 0);
        for position in 0..5 {
            cache.append(0, &entry(0, position, width, 0.0), &entry(0, position, width, 0.5)).unwrap();
            cache.append(1, &entry(1, position, width, 0.0), &entry(1, position, width, 0.5)).unwrap();
            assert_eq!(cache.len(), position + 1);
        }
        for position in 0..5 {
            assert_eq!(cache.key(0, position), entry(0, position, width, 0.0));
            assert_eq!(cache.value(1, position), entry(1, position, width, 0.5));
        }
    }

    // Spec §3: within a position the heads sit one after another, each `head_dim` long.
    #[test]
    fn heads_are_contiguous_within_a_position() {
        let mut cache = KvCache::new(1, 3, 2, 8);
        cache.append(0, &[0., 1., 10., 11., 20., 21.], &[0.; 6]).unwrap();
        cache.append(0, &[100., 101., 110., 111., 120., 121.], &[0.; 6]).unwrap();
        let key = cache.key(0, 1);
        assert_eq!(&key[2..4], &[110., 111.], "head 1 of position 1");
    }

    // Spec §3: layers are separate, and keys and values do not mix.
    #[test]
    fn layers_keys_and_values_are_separate() {
        let mut cache = KvCache::new(3, 1, 2, 8);
        cache.append(1, &[1., 2.], &[3., 4.]).unwrap();
        cache.append(2, &[5., 6.], &[7., 8.]).unwrap();
        assert_eq!((cache.key(1, 0), cache.value(1, 0)), (&[1., 2.][..], &[3., 4.][..]));
        assert_eq!((cache.key(2, 0), cache.value(2, 0)), (&[5., 6.][..], &[7., 8.][..]));
    }

    // Spec §14, FR-18: the context limit is a rejected request, and a refusal changes nothing.
    #[test]
    fn the_context_limit_is_rejected_not_a_panic() {
        let mut cache = KvCache::new(2, 1, 2, 3);
        for position in 0..3 {
            let x = [position as f32; 2];
            cache.append(0, &x, &x).unwrap();
            cache.append(1, &x, &x).unwrap();
            assert!(position == 2 || cache.ensure_room().is_ok());
        }
        let err = cache.ensure_room().unwrap_err();
        assert!(matches!(err, Error::Rejected(_)) && err.to_string().contains('3'), "{err}");
        assert!(matches!(cache.append(0, &[9., 9.], &[9., 9.]), Err(Error::Rejected(_))));
        assert_eq!(cache.len(), 3);
        for position in 0..3 {
            assert_eq!(cache.key(0, position), [position as f32; 2], "stored data is untouched");
        }
    }

    // FR-18: a cache with room says so.
    #[test]
    fn an_empty_cache_has_room_even_with_no_layers() {
        assert!(KvCache::new(2, 1, 2, 1).ensure_room().is_ok());
        let none = KvCache::new(0, 1, 2, 1);
        assert_eq!(none.len(), 0);
    }

    // Spec §14: the wrong width, a missing layer or an unstored position is an internal bug.
    #[test]
    #[should_panic(expected = "a key holds")]
    fn a_key_of_the_wrong_width_panics() {
        KvCache::new(1, 2, 2, 4).append(0, &[0.; 3], &[0.; 4]).unwrap();
    }

    // Spec §3, §14: a misuse of the cache is an internal bug and panics.
    #[test]
    #[should_panic(expected = "a value holds")]
    fn a_value_of_the_wrong_width_panics() {
        KvCache::new(1, 2, 2, 4).append(0, &[0.; 4], &[0.; 5]).unwrap();
    }

    // Spec §3, §14: a misuse of the cache is an internal bug and panics.
    #[test]
    #[should_panic(expected = "not in the cache")]
    fn reading_an_unstored_position_panics() {
        let mut cache = KvCache::new(1, 1, 2, 4);
        cache.append(0, &[1., 2.], &[3., 4.]).unwrap();
        cache.key(0, 1);
    }

    // FR-74, Spec §3: truncating to the current length changes nothing.
    #[test]
    fn truncate_to_the_current_length_changes_nothing() {
        let mut cache = KvCache::new(2, 2, 2, 16);
        for position in 0..4 {
            for layer in 0..2 {
                cache.append(layer, &entry(layer, position, 4, 0.0), &entry(layer, position, 4, 0.5)).unwrap();
            }
        }
        let (keys, values) = (cache.keys(1).to_vec(), cache.values(1).to_vec());
        cache.truncate(4);
        assert_eq!((cache.len(), cache.keys(1), cache.values(1)), (4, &keys[..], &values[..]));
    }

    // FR-74, Spec §3: after truncating, the cache holds exactly the first positions of every layer,
    // and appending then gives the cache built straight, bit for bit.
    #[test]
    fn truncating_then_appending_equals_building_straight() {
        let build = |positions: &[usize]| {
            let mut cache = KvCache::new(2, 2, 2, 16);
            for &position in positions {
                for layer in 0..2 {
                    cache.append(layer, &entry(layer, position, 4, 0.0), &entry(layer, position, 4, 0.5)).unwrap();
                }
            }
            cache
        };
        let mut cut = build(&[0, 1, 2, 3, 4]);
        cut.truncate(2);
        assert_eq!(cut.len(), 2);
        for layer in 0..2 {
            assert_eq!(cut.keys(layer).len(), 2 * 4);
            assert_eq!(cut.values(layer).len(), 2 * 4);
            assert_eq!(cut.key(layer, 1), entry(layer, 1, 4, 0.0));
        }
        for position in [7usize, 8] {
            for layer in 0..2 {
                cut.append(layer, &entry(layer, position, 4, 0.0), &entry(layer, position, 4, 0.5)).unwrap();
            }
        }
        let straight = build(&[0, 1, 7, 8]);
        for layer in 0..2 {
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(cut.keys(layer)), bits(straight.keys(layer)));
            assert_eq!(bits(cut.values(layer)), bits(straight.values(layer)));
        }
    }

    // FR-74, Spec §3: a rollback to zero empties the cache, and the allocation is kept.
    #[test]
    fn truncating_to_zero_empties_the_cache_and_keeps_the_allocation() {
        let mut cache = KvCache::new(1, 2, 2, 16);
        for position in 0..6 {
            cache.append(0, &entry(0, position, 4, 0.0), &entry(0, position, 4, 0.5)).unwrap();
        }
        let capacity = cache.keys[0].capacity();
        cache.truncate(0);
        assert_eq!(cache.len(), 0);
        assert!(cache.keys[0].capacity() >= capacity, "a rollback costs no allocation");
    }

    // FR-74, Spec §3, §14: a length above the current one is an internal bug, not a request to grow.
    #[test]
    #[should_panic(expected = "truncate")]
    fn truncating_past_the_length_panics() {
        let mut cache = KvCache::new(1, 2, 2, 16);
        cache.append(0, &entry(0, 0, 4, 0.0), &entry(0, 0, 4, 0.5)).unwrap();
        cache.truncate(2);
    }

    // FR-74, Spec §3: a worker's handle on a layer, still held, does not stop a rollback and is not
    // changed by it.
    #[test]
    fn truncating_while_a_handle_is_held_leaves_the_handle_as_it_was() {
        let mut cache = KvCache::new(1, 2, 2, 16);
        for position in 0..4 {
            cache.append(0, &entry(0, position, 4, 0.0), &entry(0, position, 4, 0.5)).unwrap();
        }
        let (keys, _values) = cache.shared(0);
        cache.truncate(1);
        assert_eq!(cache.len(), 1);
        assert_eq!(keys.len(), 4 * 4, "the handle still sees what it saw");
    }
}
