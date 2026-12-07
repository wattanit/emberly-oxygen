//! Shared by the kernel tests: a seeded generator, Q4_0 encoding and exact decoding, and 64-bit CPU references
//! for the operations the kernels compute. Include with `mod support;`.
#![allow(dead_code)]

use emberly_oxygen::gpu::{f16_to_f32, f32_to_f16};

/// xorshift64*, seeded: the same numbers on every run.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in [-a, a).
    pub fn sym(&mut self, a: f64) -> f64 {
        (self.unit() * 2.0 - 1.0) * a
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Values rounded to 16 bits and back, as the GPU sees an input stored in an activation buffer.
pub fn to_f16_grid(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| f16_to_f32(f32_to_f16(x as f32))).collect()
}

/// How the scales and nibbles of generated Q4_0 blocks are chosen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Blocks {
    /// Random scales of ordinary size and random nibbles.
    Random,
    /// Every block: scale 0 (all weights zero whatever the nibbles).
    ZeroScale,
    /// Nibbles only 0 and 15 (the extreme weights -8 and +7), scales ordinary.
    Extremes,
    /// Scales that are 16-bit subnormals (below 6.1e-5).
    SubnormalScale,
}

/// A Q4_0 matrix [rows, cols] as the file stores it, and its weights decoded exactly in 64 bits.
pub fn q4_matrix(rows: usize, cols: usize, kind: Blocks, rng: &mut Rng) -> (Vec<u8>, Vec<f64>) {
    assert_eq!(cols % 32, 0);
    let mut bytes = Vec::with_capacity(rows * cols / 32 * 18);
    let mut weights = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols / 32 {
        let scale_bits = match kind {
            Blocks::ZeroScale => 0u16,
            Blocks::SubnormalScale => 1 + rng.below(0x3ff) as u16,
            _ => f32_to_f16(rng.sym(0.2) as f32),
        };
        let d = f16_to_f32(scale_bits) as f64;
        let nibbles: Vec<u8> = (0..32).map(|_| if kind == Blocks::Extremes { [0u8, 15][rng.below(2)] } else { rng.below(16) as u8 }).collect();
        bytes.extend_from_slice(&scale_bits.to_le_bytes());
        for j in 0..16 {
            bytes.push(nibbles[j] | (nibbles[j + 16] << 4));
        }
        weights.extend(nibbles.iter().map(|&q| (q as f64 - 8.0) * d));
    }
    (bytes, weights)
}

/// y = W x in 64 bits.
pub fn matvec(w: &[f64], rows: usize, cols: usize, x: &[f32]) -> Vec<f64> {
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c] as f64).sum()).collect()
}

pub fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + (0.797_884_560_802_865_4 * (x + 0.044715 * x * x * x)).tanh())
}

/// Largest of |got - want| over the larger of 1 and |want|... per element, relative to 16-bit rounding: a result
/// stored as binary16 is within 2^-11 of the exact one (relative), plus a little for the 32-bit sums.
pub fn assert_f16_close(got: &[f32], want: &[f64], rel: f64, abs: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = rel * w.abs() + abs;
        assert!((*g as f64 - w).abs() <= tol, "{what}[{i}]: got {g}, want {w} (tolerance {tol})");
    }
}

/// A Q6_K matrix [rows, cols] as the file stores it (cols a multiple of 256), and its weights decoded exactly in 64
/// bits. A block is 210 bytes: 128 of low nibbles, 64 of high bit pairs, 16 signed sub-block scales (one per 16
/// weights) and a 16-bit super-scale; a weight is `d * scale * (q - 32)` for a 6-bit `q`. Half `h` of a block holds
/// four quarters of 32 weights: quarter `t` is nibble `t / 2` of `ql[h*64 + (t%2)*32 + l]` and bits `2t..2t+2` of
/// `qh[h*32 + l]`, with the scale `sc[h*8 + l/16 + 2t]`. `scale_fault` shifts the scale index the *reference* uses
/// (a negative control: the exact comparison must see a wrong sub-block scale).
pub fn q6k_matrix_with(rows: usize, cols: usize, kind: Blocks, rng: &mut Rng, scale_fault: usize) -> (Vec<u8>, Vec<f64>) {
    assert_eq!(cols % 256, 0);
    let mut bytes = Vec::with_capacity(rows * cols / 256 * 210);
    let mut weights = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols / 256 {
        let d_bits = match kind {
            Blocks::ZeroScale => 0u16,
            Blocks::SubnormalScale => 1 + rng.below(0x3ff) as u16,
            _ => f32_to_f16(rng.sym(0.05) as f32),
        };
        let d = f16_to_f32(d_bits) as f64;
        let q: Vec<u8> = (0..256).map(|_| if kind == Blocks::Extremes { [0u8, 63][rng.below(2)] } else { rng.below(64) as u8 }).collect();
        let sc: Vec<i8> = (0..16).map(|_| if kind == Blocks::Extremes { [-128i8, 127][rng.below(2)] } else { rng.below(256) as u8 as i8 }).collect();
        let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
        for h in 0..2 {
            for t in 0..4 {
                for l in 0..32 {
                    let v = q[h * 128 + t * 32 + l];
                    ql[h * 64 + (t % 2) * 32 + l] |= (v & 15) << (4 * (t / 2));
                    qh[h * 32 + l] |= (v >> 4) << (2 * t);
                }
            }
        }
        bytes.extend_from_slice(&ql);
        bytes.extend_from_slice(&qh);
        bytes.extend(sc.iter().map(|&s| s as u8));
        bytes.extend_from_slice(&d_bits.to_le_bytes());
        for h in 0..2 {
            for t in 0..4 {
                for l in 0..32 {
                    let s = sc[(h * 8 + l / 16 + 2 * t + scale_fault) % 16] as f64;
                    weights.push(d * s * (q[h * 128 + t * 32 + l] as f64 - 32.0));
                }
            }
        }
    }
    (bytes, weights)
}

pub fn q6k_matrix(rows: usize, cols: usize, kind: Blocks, rng: &mut Rng) -> (Vec<u8>, Vec<f64>) {
    q6k_matrix_with(rows, cols, kind, rng, 0)
}
