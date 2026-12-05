//! The int8 products (FR-55, FR-57, Spec §4): a quantized weight times an f32 input.
//! Every output element is one fixed order of additions, [`q_dot`], whatever the tile, the
//! thread count or the number of inputs, so the result is bit-identical at every thread count.

use std::sync::Arc;

use crate::legacy::ops::threads_pay;
use crate::legacy::pool::{Job, Pool};
use crate::legacy::quant::{QTensor, QUANT_BLOCK};

/// Lanes the row's accumulators keep (Spec §4).
const LANES: usize = 16;

/// The quantized dot product of one weight row with `input` (Spec §4): 16 lane accumulators kept
/// across the blocks; per block lane `j` is `q[j] × x[j]` plus `q[j + 16] × x[j + 16]`, the
/// accumulator adds `scale × lane`, each a separate rounded operation (no fused multiply-add);
/// the element is the accumulators added in order from lane 0. `values` and `input` are whole
/// blocks, one scale to each.
pub(crate) fn q_dot(values: &[i8], scales: &[f32], input: &[f32]) -> f32 {
    debug_assert!(values.len() == input.len() && values.len() == scales.len() * QUANT_BLOCK);
    let mut t = [0f32; LANES];
    for ((q, x), &scale) in values.chunks_exact(QUANT_BLOCK).zip(input.chunks_exact(QUANT_BLOCK)).zip(scales) {
        let q: &[i8; QUANT_BLOCK] = q.try_into().expect("a whole block");
        let x: &[f32; QUANT_BLOCK] = x.try_into().expect("a whole block");
        let mut lane = [0f32; LANES];
        for j in 0..LANES {
            lane[j] = (q[j] as f32) * x[j];
        }
        for j in 0..LANES {
            lane[j] += (q[LANES + j] as f32) * x[LANES + j];
        }
        for j in 0..LANES {
            t[j] += scale * lane[j];
        }
    }
    let mut total = t[0];
    for &lane in &t[1..] {
        total += lane;
    }
    total
}

/// Inputs a weight row is multiplied by together in the batched product (plan 0.5.0 task 34.5).
/// Initial; the sweep of the plan's §7 picked it.
pub(crate) const GROUP: usize = 4;

/// One weight row against `count` inputs: `out[t]` is exactly `q_dot(values, scales, input t)`,
/// bit for bit. A group of [`GROUP`] inputs shares each block's conversion from int8 to f32 (the
/// cost that makes the int8 product slower than the f32 one), but every input keeps its own 16
/// accumulators and the same operations in the same order as [`q_dot`], so the order of Spec §4
/// does not depend on the group (FR-57).
fn q_row_into(values: &[i8], scales: &[f32], input: &[f32], cols: usize, count: usize, out: &mut [f32]) {
    let mut t = 0;
    while t + GROUP <= count {
        let mut acc = [[0f32; LANES]; GROUP];
        for (b, (q, &scale)) in values.chunks_exact(QUANT_BLOCK).zip(scales).enumerate() {
            let mut qf = [0f32; QUANT_BLOCK];
            for k in 0..QUANT_BLOCK {
                qf[k] = q[k] as f32;
            }
            for (g, acc) in acc.iter_mut().enumerate() {
                let at = (t + g) * cols + b * QUANT_BLOCK;
                let x: &[f32; QUANT_BLOCK] = input[at..at + QUANT_BLOCK].try_into().expect("a whole block");
                let mut lane = [0f32; LANES];
                for j in 0..LANES {
                    lane[j] = qf[j] * x[j];
                }
                for j in 0..LANES {
                    lane[j] += qf[LANES + j] * x[LANES + j];
                }
                for j in 0..LANES {
                    acc[j] += scale * lane[j];
                }
            }
        }
        for (g, acc) in acc.iter().enumerate() {
            let mut total = acc[0];
            for &lane in &acc[1..] {
                total += lane;
            }
            out[t + g] = total;
        }
        t += GROUP;
    }
    for t in t..count {
        out[t] = q_dot(values, scales, &input[t * cols..(t + 1) * cols]);
    }
}

fn shape_of(weight: &QTensor, what: &str) -> (usize, usize) {
    let &[rows, cols] = weight.shape() else {
        panic!("{what} needs a 2-D weight, got shape {:?}", weight.shape());
    };
    (rows, cols)
}

/// `output[i]` = the quantized dot product of weight row `i` with `input`.
/// Panics if the lengths disagree (an internal bug, Spec §14).
pub(crate) fn q_matvec(weight: &QTensor, input: &[f32], output: &mut [f32]) {
    let (rows, cols) = shape_of(weight, "matvec");
    assert_eq!(input.len(), cols, "input length must equal the weight's columns");
    assert_eq!(output.len(), rows, "output length must equal the weight's rows");
    for (i, out) in output.iter_mut().enumerate() {
        *out = q_dot(weight.row_values(i), weight.row_scales(i), input);
    }
}

/// `count` inputs against every weight row, weight-row-outermost so a row is read once and, in groups of inputs, converted once; the result
/// is laid out `[count][rows]`. Each element is the same [`q_dot`] as [`q_matvec`]'s.
pub(crate) fn q_matmul(weight: &QTensor, input: &[f32], count: usize, output: &mut [f32]) {
    let (rows, cols) = shape_of(weight, "matmul");
    assert_eq!(input.len(), count * cols, "input length must be count times the weight's columns");
    assert_eq!(output.len(), count * rows, "output length must be count times the weight's rows");
    let mut by_input = vec![0f32; count];
    for i in 0..rows {
        q_row_into(weight.row_values(i), weight.row_scales(i), input, cols, count, &mut by_input);
        for t in 0..count {
            output[t * rows + i] = by_input[t];
        }
    }
}

/// [`q_matvec`] with the weight's rows divided among the pool's threads (FR-43, FR-57): each
/// worker owns whole output elements, so no sum is split.
pub(crate) fn q_matvec_pooled(pool: &Pool, weight: &QTensor, input: &[f32], output: &mut [f32]) {
    q_matvec_pooled_min(pool, weight, input, output, crate::legacy::ops::MIN_THREADED_MADDS);
}

pub(crate) fn q_matvec_pooled_min(pool: &Pool, weight: &QTensor, input: &[f32], output: &mut [f32], min_madds: usize) {
    let (rows, cols) = shape_of(weight, "matvec");
    assert_eq!(input.len(), cols, "input length must equal the weight's columns");
    assert_eq!(output.len(), rows, "output length must equal the weight's rows");
    if !threads_pay(rows, cols, 1, pool.threads(), min_madds) {
        return q_matvec(weight, input, output);
    }
    let (weight, input) = (weight.clone(), Arc::new(input.to_vec()));
    let job: Job = Arc::new(move |range| range.map(|i| q_dot(weight.row_values(i), weight.row_scales(i), &input)).collect());
    output.copy_from_slice(&pool.run(rows, &job));
}

/// [`q_matmul`] with the weight's rows divided among the pool's threads.
pub(crate) fn q_matmul_pooled(pool: &Pool, weight: &QTensor, input: &[f32], count: usize, output: &mut [f32]) {
    q_matmul_pooled_min(pool, weight, input, count, output, crate::legacy::ops::MIN_THREADED_MADDS);
}

pub(crate) fn q_matmul_pooled_min(
    pool: &Pool,
    weight: &QTensor,
    input: &[f32],
    count: usize,
    output: &mut [f32],
    min_madds: usize,
) {
    let (rows, cols) = shape_of(weight, "matmul");
    assert_eq!(input.len(), count * cols, "input length must be count times the weight's columns");
    assert_eq!(output.len(), count * rows, "output length must be count times the weight's rows");
    if !threads_pay(rows, cols, count, pool.threads(), min_madds) {
        return q_matmul(weight, input, count, output);
    }
    let (weight, input) = (weight.clone(), Arc::new(input.to_vec()));
    let job: Job = Arc::new(move |range| {
        let mut part = Vec::with_capacity(range.len() * count);
        let mut by_input = vec![0f32; count];
        for i in range {
            q_row_into(weight.row_values(i), weight.row_scales(i), &input, cols, count, &mut by_input);
            part.extend_from_slice(&by_input);
        }
        part
    });
    let by_row = pool.run(rows, &job);
    for i in 0..rows {
        for t in 0..count {
            output[t * rows + i] = by_row[i * count + t];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::ops::MIN_THREADED_MADDS;
    use crate::Tensor;

    fn random(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn qweight(rows: usize, cols: usize, seed: u64) -> QTensor {
        QTensor::quantize(&Tensor::new(vec![rows, cols], random(seed, rows * cols)).unwrap()).unwrap()
    }

    /// The definition of Spec §4, written out plainly: 16 lane accumulators kept across the blocks;
    /// per block, lane `j` is `q[j] × x[j]` and then adds `q[j + 16] × x[j + 16]`, and the
    /// accumulator adds `scale × lane`; every operation is a separate rounded f32 operation; the
    /// element is the 16 accumulators added sequentially from lane 0.
    fn scalar_dot(q: &[i8], scales: &[f32], x: &[f32]) -> f32 {
        let mut t = [0f32; 16];
        for b in 0..q.len() / 32 {
            for j in 0..16 {
                let first = (q[b * 32 + j] as f32) * x[b * 32 + j];
                let second = (q[b * 32 + 16 + j] as f32) * x[b * 32 + 16 + j];
                let lane = first + second;
                t[j] = t[j] + scales[b] * lane;
            }
        }
        let mut total = t[0];
        for j in 1..16 {
            total = total + t[j];
        }
        total
    }

    /// `[count][rows]`, like the products'.
    fn scalar_product(w: &QTensor, x: &[f32], count: usize) -> Vec<f32> {
        let (rows, cols) = (w.shape()[0], w.shape()[1]);
        let mut out = vec![0f32; count * rows];
        for t in 0..count {
            for i in 0..rows {
                out[t * rows + i] = scalar_dot(w.row_values(i), w.row_scales(i), &x[t * cols..(t + 1) * cols]);
            }
        }
        out
    }

    // Hand-computed: one block, every value 1, every input 1, scale 0.5. Each lane is 1 + 1 = 2,
    // each accumulator 0.5 × 2 = 1, and the 16 accumulators sum to 16.
    #[test]
    fn the_dot_of_a_hand_computed_block() {
        assert_eq!(q_dot(&[1i8; 32], &[0.5], &[1.0; 32]), 16.0);
        // Two blocks with different scales: 16 × (2 × 0.5 + 2 × 0.25) = 24.
        assert_eq!(q_dot(&[1i8; 64], &[0.5, 0.25], &[1.0; 64]), 24.0);
        // A zero scale contributes nothing whatever the input holds.
        assert_eq!(q_dot(&[127i8; 32], &[0.0], &[3.0; 32]), 0.0);
        // Negative values and inputs.
        assert_eq!(q_dot(&[-2i8; 32], &[1.0], &[1.5; 32]), -96.0);
    }

    // The definition itself is the dot product of the dequantized row with the input, up to rounding.
    #[test]
    fn the_definition_is_the_dot_of_the_dequantized_row() {
        let w = qweight(7, 576, 1);
        let x = random(2, 576);
        for i in 0..7 {
            let mut row = vec![0f32; 576];
            w.dequantize_row(i, &mut row);
            let exact: f64 = row.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
            let got = scalar_dot(w.row_values(i), w.row_scales(i), &x) as f64;
            assert!((got - exact).abs() < 1e-3, "row {i}: {got} against {exact}");
        }
    }

    // Lengths of one, two and three blocks, around a block's edge on both sides of the sums: the
    // quantizer only builds whole blocks (FR-55), so 31 and 33 cannot exist; they are rejected there.
    #[test]
    fn dot_equals_the_scalar_definition_at_block_lengths() {
        for cols in [32, 64, 96, 192, 576, 1536] {
            let w = qweight(3, cols, cols as u64);
            let x = random(9, cols);
            for i in 0..3 {
                assert_eq!(
                    q_dot(w.row_values(i), w.row_scales(i), &x).to_bits(),
                    scalar_dot(w.row_values(i), w.row_scales(i), &x).to_bits(),
                    "cols {cols} row {i}"
                );
            }
        }
    }

    // Row counts and columns that divide no thread count, and the model's own shapes.
    const SHAPES: [(usize, usize); 10] =
        [(192, 576), (576, 576), (1536, 576), (576, 1536), (1, 32), (5, 64), (3, 96), (100, 32), (49, 160), (67, 576)];

    #[test]
    fn matvec_and_matmul_equal_the_scalar_definition() {
        for (i, &(rows, cols)) in SHAPES.iter().enumerate() {
            let w = qweight(rows, cols, 10 + i as u64);
            let x = random(20 + i as u64, cols);
            let mut got = vec![f32::NAN; rows];
            q_matvec(&w, &x, &mut got);
            assert_eq!(got, scalar_product(&w, &x, 1), "matvec {rows}x{cols}");
            for count in [1, 2, 7, 16, 17] {
                let x = random(30 + i as u64, count * cols);
                let mut got = vec![f32::NAN; count * rows];
                q_matmul(&w, &x, count, &mut got);
                assert_eq!(got, scalar_product(&w, &x, count), "matmul {rows}x{cols} count {count}");
            }
        }
    }

    // FR-57: at every thread count, on both sides of the hand-over threshold, the pooled products
    // equal the scalar definition exactly.
    #[test]
    fn pooled_products_equal_the_scalar_definition_at_every_count() {
        for threads in [1, 2, 3, 4, 7, 16] {
            let pool = Pool::new(threads).unwrap();
            for (i, &(rows, cols)) in SHAPES.iter().enumerate() {
                let w = qweight(rows, cols, 40 + i as u64);
                let x = random(50 + i as u64, cols);
                for min in [0, MIN_THREADED_MADDS, usize::MAX] {
                    let mut got = vec![f32::NAN; rows];
                    q_matvec_pooled_min(&pool, &w, &x, &mut got, min);
                    assert_eq!(got, scalar_product(&w, &x, 1), "threads {threads} matvec {rows}x{cols} min {min}");
                }
                for count in [1, 3, 8] {
                    let x = random(60 + i as u64, count * cols);
                    for min in [0, usize::MAX] {
                        let mut got = vec![f32::NAN; count * rows];
                        q_matmul_pooled_min(&pool, &w, &x, count, &mut got, min);
                        assert_eq!(
                            got,
                            scalar_product(&w, &x, count),
                            "threads {threads} matmul {rows}x{cols} count {count} min {min}"
                        );
                    }
                }
            }
        }
    }

    // The batched product is the one-token product on each row of inputs, bit for bit: the order
    // of §4 does not depend on how many inputs are processed together.
    #[test]
    fn matmul_rows_equal_matvec_exactly() {
        let w = qweight(100, 192, 7);
        let x = random(8, 5 * 192);
        let mut all = vec![0f32; 5 * 100];
        q_matmul(&w, &x, 5, &mut all);
        for t in 0..5 {
            let mut one = vec![0f32; 100];
            q_matvec(&w, &x[t * 192..(t + 1) * 192], &mut one);
            assert_eq!(&all[t * 100..(t + 1) * 100], &one[..], "input {t}");
        }
    }
}
