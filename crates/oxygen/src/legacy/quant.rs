//! Int8 weights (FR-55, Spec §3, §4): a matrix stored as signed 8-bit integers
//! in blocks of [`QUANT_BLOCK`] input values, each block with one f32 scale.

use std::sync::Arc;

use crate::{Error, Tensor};

/// The number of consecutive input values that share one scale (Spec §3; the
/// default of plan 0.5.0, measured against a whole row and 16 and 64 in §7).
pub const QUANT_BLOCK: usize = 32;

/// A `[out, in]` matrix quantized to int8 (Spec §3). `values` keeps the published
/// row-major order; `scales` holds `out × in/32` entries, row by row. The data is
/// shared, as a [`Tensor`]'s is, so a worker thread holds a handle without a copy.
#[derive(Debug, Clone, PartialEq)]
pub struct QTensor {
    shape: Vec<usize>,
    values: Arc<Vec<i8>>,
    scales: Arc<Vec<f32>>,
}

fn bad(reason: String) -> Error {
    Error::TensorMismatch { name: String::new(), reason }
}

impl QTensor {
    /// Quantizes a 2-D tensor whose input length is a multiple of [`QUANT_BLOCK`] (Spec §4):
    /// per block, `scale = amax / 127` and `q = clamp(round(w / scale), -127, 127)`, ties away
    /// from zero; a block of zeros has scale 0. Rejects any other shape and non-finite values.
    pub fn quantize(weight: &Tensor) -> Result<QTensor, Error> {
        let &[rows, cols] = weight.shape() else {
            return Err(bad(format!("a quantized matrix must be 2-D, shape is {:?}", weight.shape())));
        };
        if cols % QUANT_BLOCK != 0 {
            return Err(bad(format!("input length {cols} is not a multiple of {QUANT_BLOCK}, the quantization block")));
        }
        if weight.data().iter().any(|w| !w.is_finite()) {
            return Err(bad("holds a value that is not finite".into()));
        }
        let mut values = Vec::with_capacity(rows * cols);
        let mut scales = Vec::with_capacity(rows * cols / QUANT_BLOCK);
        for block in weight.data().chunks_exact(QUANT_BLOCK) {
            let amax = block.iter().fold(0f32, |m, w| m.max(w.abs()));
            let scale = amax / 127.0;
            scales.push(scale);
            for &w in block {
                values.push(if scale == 0.0 { 0 } else { (w / scale).round().clamp(-127.0, 127.0) as i8 });
            }
        }
        Ok(QTensor { shape: vec![rows, cols], values: Arc::new(values), scales: Arc::new(scales) })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// All values, row-major.
    pub fn values(&self) -> &[i8] {
        &self.values
    }

    /// All scales, row by row, `in/32` to a row.
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// The `in` values of row `i`. Panics if `i` is out of range (internal invariant).
    pub fn row_values(&self, i: usize) -> &[i8] {
        let cols = self.shape[1];
        &self.values[i * cols..(i + 1) * cols]
    }

    /// The `in/32` scales of row `i`.
    pub fn row_scales(&self, i: usize) -> &[f32] {
        let blocks = self.shape[1] / QUANT_BLOCK;
        &self.scales[i * blocks..(i + 1) * blocks]
    }

    /// Writes row `i` as f32, `q × scale` (Spec §4: the embedding lookup).
    /// Panics if `out` is not `in` long.
    pub fn dequantize_row(&self, i: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.shape[1], "out holds one row");
        for ((o, q), s) in out
            .chunks_exact_mut(QUANT_BLOCK)
            .zip(self.row_values(i).chunks_exact(QUANT_BLOCK))
            .zip(self.row_scales(i))
        {
            for (o, &q) in o.iter_mut().zip(q) {
                *o = q as f32 * s;
            }
        }
    }

    /// Doubles every scale of the matrix: the quantized weights a wrong rescaling would leave
    /// (`Fault::WrongScale`, Spec §17).
    #[cfg(feature = "negative-controls")]
    pub(crate) fn double_scales(&mut self) {
        Arc::make_mut(&mut self.scales).iter_mut().for_each(|s| *s *= 2.0);
    }

    /// The bytes the matrix holds: one per value and four per scale (FR-59).
    pub fn bytes(&self) -> usize {
        self.values.len() + 4 * self.scales.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(rows: usize, cols: usize, data: Vec<f32>) -> Tensor {
        Tensor::new(vec![rows, cols], data).unwrap()
    }

    fn random(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0
            })
            .collect()
    }

    // FR-55, Spec §4: a block of zeros has scale 0 and values 0, and dequantizes to zeros.
    #[test]
    fn a_block_of_zeros_has_scale_zero() {
        let q = QTensor::quantize(&tensor(1, 32, vec![0.0; 32])).unwrap();
        assert_eq!(q.scales(), &[0.0]);
        assert!(q.values().iter().all(|&v| v == 0));
        let mut row = vec![1.0; 32];
        q.dequantize_row(0, &mut row);
        assert!(row.iter().all(|&v| v == 0.0));
    }

    // FR-55, Spec §4: the largest-magnitude value of a block maps to +-127 and sets the scale.
    #[test]
    fn the_largest_value_maps_to_127() {
        let mut data = vec![0.0; 32];
        data[3] = -2.0;
        data[20] = 1.0;
        let q = QTensor::quantize(&tensor(1, 32, data)).unwrap();
        assert_eq!(q.scales(), &[2.0f32 / 127.0]);
        assert_eq!(q.values()[3], -127);
        assert_eq!(q.values()[20], 64); // 1.0 / (2/127) = 63.5, a tie in exact arithmetic
    }

    // FR-55, Spec §4: with the scale exactly 1, ties round away from zero, both signs.
    #[test]
    fn ties_round_away_from_zero() {
        let mut data = vec![0.0; 32];
        data[0] = 127.0;
        data[1] = 0.5;
        data[2] = -0.5;
        data[3] = 2.5;
        data[4] = -2.5;
        data[5] = 0.49;
        let q = QTensor::quantize(&tensor(1, 32, data)).unwrap();
        assert_eq!(q.scales(), &[1.0]);
        assert_eq!(&q.values()[..6], &[127, 1, -1, 3, -3, 0]);
    }

    // FR-55, Spec §4: one outlier sets the block's scale, so its small neighbours lose
    // their precision (and only its block's neighbours do).
    #[test]
    fn an_outlier_costs_only_its_own_block() {
        let mut data = vec![0.4; 64];
        data[0] = 127.0;
        let q = QTensor::quantize(&tensor(1, 64, data)).unwrap();
        assert_eq!(q.scales()[0], 1.0);
        assert_eq!(q.values()[1], 0, "0.4 against a scale of 1 rounds to 0");
        assert_eq!(q.scales()[1], 0.4f32 / 127.0);
        assert_eq!(q.values()[33], 127, "the next block has no outlier");
    }

    // FR-55, Spec §4: every represented value is within half a scale of the original, over
    // several rows and blocks, and a block's largest value is represented to that bound too.
    #[test]
    fn represented_values_are_within_half_a_scale() {
        let (rows, cols) = (5, 96);
        let data = random(7, rows * cols);
        let q = QTensor::quantize(&tensor(rows, cols, data.clone())).unwrap();
        let mut row = vec![0.0; cols];
        for r in 0..rows {
            q.dequantize_row(r, &mut row);
            for (b, (got, want)) in row.chunks(32).zip(data[r * cols..(r + 1) * cols].chunks(32)).enumerate() {
                let scale = q.row_scales(r)[b];
                for (g, w) in got.iter().zip(want) {
                    assert!((g - w).abs() <= scale / 2.0 * (1.0 + 1e-6), "row {r} block {b}: {g} against {w}, scale {scale}");
                }
            }
        }
    }

    // Spec §3: scales are laid out row by row, `in/32` to a row, and values keep the row-major order.
    #[test]
    fn layout_is_row_major_with_one_scale_per_block() {
        let (rows, cols) = (3, 64);
        let data = random(11, rows * cols);
        let q = QTensor::quantize(&tensor(rows, cols, data)).unwrap();
        assert_eq!(q.shape(), &[3, 64]);
        assert_eq!(q.values().len(), 192);
        assert_eq!(q.scales().len(), 6);
        assert_eq!(q.row_values(2), &q.values()[128..192]);
        assert_eq!(q.row_scales(2), &q.scales()[4..6]);
        assert_eq!(q.bytes(), 192 + 24);
    }

    // FR-55, Spec §5: quantizing is deterministic.
    #[test]
    fn quantizing_twice_gives_identical_bytes() {
        let data = random(3, 4 * 128);
        let a = QTensor::quantize(&tensor(4, 128, data.clone())).unwrap();
        let b = QTensor::quantize(&tensor(4, 128, data)).unwrap();
        assert_eq!(a, b);
    }

    // FR-12, Spec §5: a matrix whose input length is not a multiple of 32, a vector and a
    // non-finite weight are rejected with an error and never a panic.
    #[test]
    fn unsuitable_tensors_are_rejected() {
        for cols in [1usize, 31, 33, 4, 576 + 1] {
            let err = QTensor::quantize(&tensor(2, cols, vec![1.0; 2 * cols])).unwrap_err().to_string();
            assert!(err.contains("multiple of 32"), "{err}");
        }
        let vector = Tensor::new(vec![32], vec![1.0; 32]).unwrap();
        assert!(QTensor::quantize(&vector).unwrap_err().to_string().contains("2-D"));
        for bad in [f32::NAN, f32::INFINITY] {
            let mut data = vec![1.0; 32];
            data[5] = bad;
            assert!(QTensor::quantize(&tensor(1, 32, data)).unwrap_err().to_string().contains("not finite"));
        }
    }

    // Spec §4: the embedding lookup is `q x scale`, row by row.
    #[test]
    fn dequantize_row_is_value_times_scale() {
        let q = QTensor::quantize(&tensor(2, 32, random(5, 64))).unwrap();
        let mut row = vec![0.0; 32];
        q.dequantize_row(1, &mut row);
        for (i, v) in row.iter().enumerate() {
            assert_eq!(*v, q.row_values(1)[i] as f32 * q.row_scales(1)[0]);
        }
    }
}
