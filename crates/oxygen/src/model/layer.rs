//! One decoder layer of Gemma 4 on the GPU, one token at a time (plan task 4.7; Spec §5, §5.1).
//!
//! `Layer::encode` adds the layer's kernels to a command buffer: input norm, attention (queries, keys and values
//! with their norms and RoPE, the key/value cache, decode attention), post-attention norm and residual, then
//! the dense GeGLU path and the routed experts side by side, their norms, the sum, the post-FFN norm, the
//! residual and the layer's scalar. Activations are 16-bit regions of an arena; weights are read in place from
//! the wrapped file. Gemma-specific code lives here and in the kernels (plan, working rules).

use crate::gpu::kernels::{attention_splits, Kernels, ATTENTION_MAX_SPLITS};
use crate::gpu::{Arena, Arg, Buffer, Commands, Gpu, GpuError, Grid, Region};

use super::config::{LayerKind, TextConfig};
use super::weights::Weights;

/// A fault injected on purpose, to show that the layer tests would see it (negative controls, S-17).
#[cfg(feature = "negative-controls")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fault {
    /// RoPE computed with this base instead of the layer's own.
    RopeBase(f64),
    /// The router's last chosen expert is left out.
    SkipExpert,
    /// The key and value of a token are stored one slot too far.
    CachePosition,
    /// The ring's capacity is read one too large by attention: right until the first wrap.
    RingWrap,
}

#[derive(Debug, thiserror::Error)]
pub enum LayerError {
    #[error("layer {layer}: tensor `{name}` is not in the weights")]
    MissingTensor { layer: usize, name: String },
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// The sizes one layer needs, from the configuration and the layer's kind.
#[derive(Debug, Clone, Copy)]
pub struct Dims {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub dense: usize,
    pub moe: usize,
    pub experts: usize,
    pub top_k: usize,
    /// Keys a query may see on a sliding layer; 0 on a global layer.
    pub window: usize,
    pub eps: f32,
}

impl Dims {
    pub fn new(c: &TextConfig, kind: LayerKind) -> Self {
        Self {
            hidden: c.hidden as usize,
            heads: c.heads as usize,
            kv_heads: c.kv_heads(kind) as usize,
            head_dim: c.head_dim(kind) as usize,
            dense: c.dense_intermediate as usize,
            moe: c.expert_intermediate as usize,
            experts: c.experts as usize,
            top_k: c.experts_used as usize,
            window: if kind == LayerKind::Sliding { c.sliding_window as usize } else { 0 },
            eps: c.rms_eps as f32,
        }
    }
}

/// The activation regions of one layer step, shared by every layer (they run one after another).
pub struct Scratch {
    n1: Region,
    q_raw: Region,
    q: Region,
    k_raw: Region,
    v_raw: Region,
    attn: Region,
    o: Region,
    po: Region,
    h1: Region,
    n2: Region,
    gate: Region,
    up: Region,
    act: Region,
    down: Region,
    d1: Region,
    n3: Region,
    top_index: Region,
    top_weight: Region,
    router_x: Region,
    router_logits: Region,
    attn_partial: Region,
    expert_act: Region,
    experts_out: Region,
    e2: Region,
    sum: Region,
    s2: Region,
}

impl Scratch {
    /// Room for the largest layer of the configuration.
    pub fn new(arena: &mut Arena, c: &TextConfig) -> Result<Self, GpuError> {
        let h = c.hidden as usize;
        let max_hd = c.sliding_head_dim.max(c.global_head_dim) as usize;
        let max_kv = c.sliding_kv_heads.max(c.global_kv_heads) as usize;
        let (heads, dense, k) = (c.heads as usize, c.dense_intermediate as usize, c.experts_used as usize);
        let moe = c.expert_intermediate as usize;
        Ok(Self {
            n1: arena.f16(h)?,
            q_raw: arena.f16(heads * max_hd)?,
            q: arena.f16(heads * max_hd)?,
            k_raw: arena.f16(max_kv * max_hd)?,
            v_raw: arena.f16(max_kv * max_hd)?,
            attn: arena.f16(heads * max_hd)?,
            o: arena.f16(h)?,
            po: arena.f16(h)?,
            h1: arena.f16(h)?,
            n2: arena.f16(h)?,
            gate: arena.f16(dense)?,
            up: arena.f16(dense)?,
            act: arena.f16(dense)?,
            down: arena.f16(h)?,
            d1: arena.f16(h)?,
            n3: arena.f16(h)?,
            top_index: arena.u32(k)?,
            top_weight: arena.f32(k)?,
            router_x: arena.f32(h)?,
            router_logits: arena.f32(c.experts as usize)?,
            attn_partial: arena.f32(heads * ATTENTION_MAX_SPLITS * (max_hd + 2))?,
            expert_act: arena.f16(k * moe)?,
            experts_out: arena.f16(h)?,
            e2: arena.f16(h)?,
            sum: arena.f16(h)?,
            s2: arena.f16(h)?,
        })
    }
}

/// The activation regions of a prompt pass over up to `n` positions: the regions of [`Scratch`], one row per position.
pub struct SpanScratch {
    n: usize,
    n1: Region,
    q_raw: Region,
    q: Region,
    k_raw: Region,
    v_raw: Region,
    attn: Region,
    o: Region,
    po: Region,
    h1: Region,
    n2: Region,
    gate: Region,
    up: Region,
    act: Region,
    down: Region,
    d1: Region,
    n3: Region,
    top_index: Region,
    top_weight: Region,
    router_x: Region,
    router_logits: Region,
    expert_act: Region,
    expert_count: Region,
    expert_list: Region,
    expert_dout: Region,
    experts_out: Region,
    e2: Region,
    sum: Region,
    s2: Region,
}

impl SpanScratch {
    /// Bytes of arena that `new` needs for `n` positions (with room for the alignment of each region).
    pub fn bytes(c: &TextConfig, n: usize) -> usize {
        let h = c.hidden as usize;
        let max_hd = c.sliding_head_dim.max(c.global_head_dim) as usize;
        let max_kv = c.sliding_kv_heads.max(c.global_kv_heads) as usize;
        let (heads, dense, k, moe) = (c.heads as usize, c.dense_intermediate as usize, c.experts_used as usize, c.expert_intermediate as usize);
        let f16s = n * (12 * h + 3 * heads * max_hd + 2 * max_kv * max_hd + 3 * dense + k * moe);
        f16s * 2 + n * k * 8 + n * c.experts as usize * 8 + n * h * 4 + n * k * h * 4 + 256 * 64 + c.experts as usize * 4
    }

    pub fn new(arena: &mut Arena, c: &TextConfig, n: usize) -> Result<Self, GpuError> {
        let h = c.hidden as usize;
        let max_hd = c.sliding_head_dim.max(c.global_head_dim) as usize;
        let max_kv = c.sliding_kv_heads.max(c.global_kv_heads) as usize;
        let (heads, dense, k) = (c.heads as usize, c.dense_intermediate as usize, c.experts_used as usize);
        let moe = c.expert_intermediate as usize;
        Ok(Self {
            n,
            n1: arena.f16(n * h)?,
            q_raw: arena.f16(n * heads * max_hd)?,
            q: arena.f16(n * heads * max_hd)?,
            k_raw: arena.f16(n * max_kv * max_hd)?,
            v_raw: arena.f16(n * max_kv * max_hd)?,
            attn: arena.f16(n * heads * max_hd)?,
            o: arena.f16(n * h)?,
            po: arena.f16(n * h)?,
            h1: arena.f16(n * h)?,
            n2: arena.f16(n * h)?,
            gate: arena.f16(n * dense)?,
            up: arena.f16(n * dense)?,
            act: arena.f16(n * dense)?,
            down: arena.f16(n * h)?,
            d1: arena.f16(n * h)?,
            n3: arena.f16(n * h)?,
            top_index: arena.u32(n * k)?,
            top_weight: arena.f32(n * k)?,
            router_x: arena.f32(n * h)?,
            router_logits: arena.f32(n * c.experts as usize)?,
            expert_act: arena.f16(n * k * moe)?,
            expert_count: arena.u32(c.experts as usize)?,
            expert_list: arena.u32(n * c.experts as usize)?,
            expert_dout: arena.f32(n * k * h)?,
            experts_out: arena.f16(n * h)?,
            e2: arena.f16(n * h)?,
            sum: arena.f16(n * h)?,
            s2: arena.f16(n * h)?,
        })
    }
}

/// Byte offsets of one layer's tensors in the wrapped file.
struct Offsets {
    attn_norm: usize,
    post_attention_norm: usize,
    ffn_norm: usize,
    post_ffw_norm: usize,
    post_ffw_norm_1: usize,
    post_ffw_norm_2: usize,
    pre_ffw_norm_2: usize,
    layer_output_scale: usize,
    q_norm: usize,
    k_norm: usize,
    attn_q: usize,
    attn_k: usize,
    attn_v: Option<usize>,
    attn_output: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
    gate_inp: usize,
    gate_inp_scale: usize,
    gate_up_exps: usize,
    down_exps: usize,
    down_exps_scale: usize,
}

pub struct Layer<'a> {
    pub index: usize,
    pub kind: LayerKind,
    pub dims: Dims,
    weights: &'a Weights,
    kernels: &'a Kernels,
    off: Offsets,
    inv_freq: Buffer,
    k_cache: Buffer,
    v_cache: Buffer,
    capacity: usize,
    #[cfg(feature = "negative-controls")]
    pub fault: Option<Fault>,
}

/// RoPE inverse frequencies of a layer: `theta^(-2i/head_dim)` for each pair, divided by the file's
/// `rope_freqs.weight` on global layers (1.0 for a rotated pair, 1e30 for one left alone).
pub fn inv_freq(theta: f64, head_dim: usize, factors: Option<&[f32]>) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| {
            let base = theta.powf(-(2.0 * i as f64) / head_dim as f64) as f32;
            match factors {
                Some(f) => base / f[i],
                None => base,
            }
        })
        .collect()
}

impl<'a> Layer<'a> {
    pub fn new(gpu: &Gpu, kernels: &'a Kernels, weights: &'a Weights, index: usize, capacity: usize) -> Result<Self, LayerError> {
        let c = &weights.config;
        let kind = c.layer_kinds[index];
        let dims = Dims::new(c, kind);
        let find = |suffix: &str| -> Result<usize, LayerError> {
            let name = format!("blk.{index}.{suffix}");
            weights.tensor(&name).map(|t| t.offset).ok_or(LayerError::MissingTensor { layer: index, name })
        };
        let off = Offsets {
            attn_norm: find("attn_norm.weight")?,
            post_attention_norm: find("post_attention_norm.weight")?,
            ffn_norm: find("ffn_norm.weight")?,
            post_ffw_norm: find("post_ffw_norm.weight")?,
            post_ffw_norm_1: find("post_ffw_norm_1.weight")?,
            post_ffw_norm_2: find("post_ffw_norm_2.weight")?,
            pre_ffw_norm_2: find("pre_ffw_norm_2.weight")?,
            layer_output_scale: find("layer_output_scale.weight")?,
            q_norm: find("attn_q_norm.weight")?,
            k_norm: find("attn_k_norm.weight")?,
            attn_q: find("attn_q.weight")?,
            attn_k: find("attn_k.weight")?,
            attn_v: if kind == LayerKind::Sliding { Some(find("attn_v.weight")?) } else { None },
            attn_output: find("attn_output.weight")?,
            ffn_gate: find("ffn_gate.weight")?,
            ffn_up: find("ffn_up.weight")?,
            ffn_down: find("ffn_down.weight")?,
            gate_inp: find("ffn_gate_inp.weight")?,
            gate_inp_scale: find("ffn_gate_inp.scale")?,
            gate_up_exps: find("ffn_gate_up_exps.weight")?,
            down_exps: find("ffn_down_exps.weight")?,
            down_exps_scale: find("ffn_down_exps.scale")?,
        };
        let (theta, factors) = match kind {
            LayerKind::Sliding => (c.sliding_rope_theta, None),
            LayerKind::Global => {
                let t = weights.tensor("rope_freqs.weight").ok_or(LayerError::MissingTensor { layer: index, name: "rope_freqs.weight".into() })?;
                (c.global_rope_theta, Some(weights.buffer().read_at::<f32>(t.offset, dims.head_dim / 2)))
            }
        };
        let freq = inv_freq(theta, dims.head_dim, factors.as_deref());
        let cache_bytes = capacity * dims.kv_heads * dims.head_dim * 2;
        Ok(Self {
            index,
            kind,
            dims,
            weights,
            kernels,
            off,
            inv_freq: gpu.buffer_from(&freq)?,
            k_cache: gpu.buffer(cache_bytes)?,
            v_cache: gpu.buffer(cache_bytes)?,
            capacity,
            #[cfg(feature = "negative-controls")]
            fault: None,
        })
    }

    /// The keys and values of positions `from..to` as 16-bit floats, one row of `kv_heads * head_dim` for each
    /// (development: the drafter's inputs, plan task 29.4). Positions a sliding ring has already overwritten are not
    /// there: the range must lie in the last `capacity` positions.
    pub fn read_cache(&self, from: usize, to: usize) -> (Vec<u16>, Vec<u16>) {
        assert!(self.kind == LayerKind::Global || to <= self.capacity || from + self.capacity >= to, "the ring has overwritten part of the range");
        let row = self.dims.kv_heads * self.dims.head_dim;
        let (mut k, mut v) = (Vec::with_capacity((to - from) * row), Vec::with_capacity((to - from) * row));
        for p in from..to {
            let at = (p % self.capacity) * row * 2;
            k.extend(self.k_cache.read_at::<u16>(at, row));
            v.extend(self.v_cache.read_at::<u16>(at, row));
        }
        (k, v)
    }

    /// Bytes of this layer's key and value cache.
    pub fn cache_bytes(&self) -> usize {
        self.k_cache.len() + self.v_cache.len()
    }

    /// The layer's RoPE frequencies are rebuilt with another base: a deliberate fault.
    #[cfg(feature = "negative-controls")]
    pub fn inject(&mut self, gpu: &Gpu, fault: Fault) -> Result<(), GpuError> {
        if let Fault::RopeBase(theta) = fault {
            let factors = (self.kind == LayerKind::Global).then(|| {
                let t = self.weights.tensor("rope_freqs.weight").unwrap();
                self.weights.buffer().read_at::<f32>(t.offset, self.dims.head_dim / 2)
            });
            self.inv_freq = gpu.buffer_from(&inv_freq(theta, self.dims.head_dim, factors.as_deref()))?;
        }
        self.fault = Some(fault);
        Ok(())
    }

    /// Add this layer's kernels for the token at `position`, reading `input` and writing `output` (regions of
    /// `arena`). The key and value of the token are stored in the layer's cache in slot `position % capacity`.
    pub fn encode(&self, cmds: &mut Commands, arena: &Arena, s: &Scratch, input: Region, output: Region, position: usize) {
        // a global layer keeps every position; a sliding layer's ring reuses slots, so any position is allowed
        assert!(self.kind == LayerKind::Sliding || position < self.capacity, "position {position} is past the cache of {}", self.capacity);
        let (k, d) = (self.kernels, self.dims);
        let (w, a) = (self.weights.buffer(), arena.buffer());
        let at = |r: Region| Arg::At(a, r.offset);
        let wt = |offset: usize| Arg::At(w, offset);
        let (h, qd, kvd) = (d.hidden as u32, (d.heads * d.head_dim) as u32, (d.kv_heads * d.head_dim) as u32);
        let hd = d.head_dim as u32;
        assert!(d.hidden <= 3072 && d.head_dim <= 512, "the decode kernels hold a hidden vector of at most 3,072 values and a head of at most 512");
        #[cfg(feature = "negative-controls")]
        let (write_position, read_capacity) = match self.fault {
            Some(Fault::CachePosition) => (position + 1, self.capacity),
            Some(Fault::RingWrap) => (position, self.capacity + 1),
            _ => (position, self.capacity),
        };
        #[cfg(not(feature = "negative-controls"))]
        let (write_position, read_capacity) = (position, self.capacity);
        let cache_at = (write_position % self.capacity) * d.kv_heads * d.head_dim * 2;
        let mv = |cmds: &mut Commands, weight: usize, x: Arg, y: Arg, rows: u32, cols: u32| {
            cmds.dispatch(k.get("decode_mv_q4_f16"), &[wt(weight), x, y, Arg::U32(rows), Arg::U32(cols)], Grid { groups: (rows as usize).div_ceil(16), threads: 128 });
        };

        // attention: the norm of the input and the three products, then the heads' norms and RoPE and the cache write
        let has_v = self.off.attn_v.is_some();
        cmds.dispatch(
            k.get("decode_qkv_f16"),
            &[at(input), wt(self.off.attn_norm), wt(self.off.attn_q), wt(self.off.attn_k), wt(self.off.attn_v.unwrap_or(self.off.attn_k)), at(s.q_raw), at(s.k_raw), at(s.v_raw), Arg::U32(qd), Arg::U32(kvd), Arg::U32(h), Arg::F32(d.eps)],
            Grid { groups: (qd as usize).div_ceil(16) + (kvd as usize).div_ceil(16) * (1 + has_v as usize), threads: 128 },
        );
        // global layers use the key projection as the value (attention_k_eq_v)
        let v_src = if has_v { s.v_raw } else { s.k_raw };
        cmds.dispatch(
            k.get("decode_qk_rope_f16"),
            &[at(s.q_raw), at(s.k_raw), at(v_src), wt(self.off.q_norm), wt(self.off.k_norm), Arg::Buf(&self.inv_freq), at(s.q), Arg::At(&self.k_cache, cache_at), Arg::At(&self.v_cache, cache_at), Arg::U32(d.heads as u32), Arg::U32(d.kv_heads as u32), Arg::U32(hd), Arg::U32(position as u32), Arg::F32(d.eps)],
            Grid { groups: d.heads + 2 * d.kv_heads, threads: 128 },
        );
        let seen = if d.window > 0 { (position + 1).min(d.window) } else { position + 1 };
        let splits = attention_splits(seen);
        cmds.dispatch(
            k.get(match d.head_dim {
                64 => "attention_decode_simd_64_f16",
                128 => "attention_decode_simd_128_f16",
                256 => "attention_decode_simd_256_f16",
                512 => "attention_decode_simd_512_f16",
                other => panic!("decode attention has kernels for head sizes 64, 128, 256 and 512, not {other}"),
            }),
            &[at(s.q), Arg::Buf(&self.k_cache), Arg::Buf(&self.v_cache), at(s.attn_partial), Arg::U32(d.heads as u32), Arg::U32(d.kv_heads as u32), Arg::U32(hd), Arg::U32(position as u32), Arg::U32(d.window as u32), Arg::U32(read_capacity as u32), Arg::U32(splits as u32)],
            Grid { groups: (d.heads * splits).div_ceil(4), threads: 128 },
        );
        cmds.dispatch(k.get("attention_decode_merge_f16"), &[at(s.attn_partial), at(s.attn), Arg::U32(hd), Arg::U32(splits as u32)], Grid { groups: d.heads, threads: 128 });
        mv(cmds, self.off.attn_output, at(s.attn), at(s.o), h, qd);
        // the post-attention norm, the residual, and the three norms of the residual that follow
        cmds.dispatch(
            k.get("decode_post_attention_f16"),
            &[at(s.o), at(input), wt(self.off.post_attention_norm), wt(self.off.ffn_norm), wt(self.off.pre_ffw_norm_2), wt(self.off.gate_inp_scale), at(s.h1), at(s.n2), at(s.n3), at(s.router_x), Arg::U32(h), Arg::F32(d.eps)],
            Grid { groups: 1, threads: 1024 },
        );

        // the dense path (gate, up and GeGLU) beside the router's logits, then the dense down product
        cmds.dispatch(
            k.get("decode_dense_gate_up_router_f16"),
            &[wt(self.off.ffn_gate), wt(self.off.ffn_up), at(s.n2), at(s.act), at(s.router_x), wt(self.off.gate_inp), at(s.router_logits), Arg::U32(d.dense as u32), Arg::U32(h), Arg::U32(d.experts as u32)],
            Grid { groups: d.dense.div_ceil(16) + d.experts.div_ceil(4), threads: 128 },
        );
        // the dense down product, and beside it the router's choice of experts
        cmds.dispatch(
            k.get("decode_dense_down_select_f16"),
            &[wt(self.off.ffn_down), at(s.act), at(s.down), Arg::U32(h), Arg::U32(d.dense as u32), at(s.router_logits), wt(self.off.down_exps_scale), at(s.top_index), at(s.top_weight), Arg::U32(d.experts as u32), Arg::U32(d.top_k as u32)],
            Grid { groups: (h as usize).div_ceil(16) + 1, threads: 128 },
        );

        // the routed experts: the gate/up products, the down products weighted and summed
        #[cfg(feature = "negative-controls")]
        let top_k = if self.fault == Some(Fault::SkipExpert) { d.top_k - 1 } else { d.top_k };
        #[cfg(not(feature = "negative-controls"))]
        let top_k = d.top_k;
        cmds.dispatch(
            k.get("experts_gate_up_f16"),
            &[wt(self.off.gate_up_exps), at(s.top_index), at(s.n3), at(s.expert_act), Arg::U32(h), Arg::U32(d.moe as u32), Arg::U32(top_k as u32)],
            Grid::simd_rows(top_k * d.moe),
        );
        cmds.dispatch(
            k.get("experts_down_f16"),
            &[wt(self.off.down_exps), at(s.top_index), at(s.top_weight), at(s.expert_act), at(s.experts_out), Arg::U32(h), Arg::U32(d.moe as u32), Arg::U32(top_k as u32)],
            Grid::simd_rows(d.hidden),
        );

        // the norms of the two paths, their sum, its norm, the residual and the layer's scalar
        cmds.dispatch(
            k.get("decode_layer_end_f16"),
            &[at(s.down), at(s.experts_out), at(s.h1), wt(self.off.post_ffw_norm_1), wt(self.off.post_ffw_norm_2), wt(self.off.post_ffw_norm), wt(self.off.layer_output_scale), at(output), Arg::U32(h), Arg::F32(d.eps)],
            Grid { groups: 1, threads: 1024 },
        );
    }

    /// Add this layer's kernels for the `n` tokens at positions `start ... start + n - 1`, reading `input` and writing
    /// `output` (`n` rows of the hidden size in `arena`). The straightforward correct version (Spec §5.1, speed is
    /// alpha.3): the projections and attention are batched over the chunk; the keys, values and the experts run
    /// one token at a time with the decode kernels. The chunk's keys and values are all written before attention,
    /// so on a sliding layer a chunk may hold at most `capacity - window + 1` positions (the decoder enforces it).
    pub fn encode_span(&self, cmds: &mut Commands, arena: &Arena, s: &SpanScratch, input: Region, output: Region, start: usize, n: usize) {
        assert!(n >= 1 && n <= s.n, "a span of {n} positions does not fit the scratch of {}", s.n);
        assert!(self.kind == LayerKind::Sliding || start + n <= self.capacity, "positions {start}..{} are past the cache of {}", start + n, self.capacity);
        assert!(self.kind == LayerKind::Global || n <= self.capacity - self.dims.window + 1, "a chunk of {n} does not fit the ring");
        let (k, d) = (self.kernels, self.dims);
        let (w, a) = (self.weights.buffer(), arena.buffer());
        let at = |r: Region| Arg::At(a, r.offset);
        let row = |r: Region, i: usize, width: usize| Arg::At(a, r.offset + i * width * 2);
        let wt = |offset: usize| Arg::At(w, offset);
        let (h, qd, kvd) = (d.hidden as u32, (d.heads * d.head_dim) as u32, (d.kv_heads * d.head_dim) as u32);
        let hd = d.head_dim as u32;
        let norm = |cmds: &mut Commands, x: Arg, weight: Option<usize>, out: Arg, len: u32, rows: usize| {
            let wa = match weight {
                Some(o) => wt(o),
                None => wt(0),
            };
            cmds.dispatch(k.get("rmsnorm_f16"), &[x, wa, out, Arg::U32(len), Arg::F32(d.eps), Arg::U32(weight.is_some() as u32)], Grid::per_row(rows));
        };
        let matmul = |cmds: &mut Commands, weight: usize, x: Arg, y: Arg, rows: u32, cols: u32| {
            cmds.dispatch(
                k.get("mm_q4_0_f16"),
                &[wt(weight), x, y, Arg::U32(rows), Arg::U32(cols), Arg::U32(n as u32)],
                Grid::matmul(rows as usize, n),
            );
        };
        let elements = |cmds: &mut Commands, name: &str, args: &[Arg], count: usize| cmds.dispatch(k.get(name), args, Grid::elements(count));
        #[cfg(feature = "negative-controls")]
        let (slot_shift, read_capacity) = match self.fault {
            Some(Fault::CachePosition) => (1, self.capacity),
            Some(Fault::RingWrap) => (0, self.capacity + 1),
            _ => (0, self.capacity),
        };
        #[cfg(not(feature = "negative-controls"))]
        let (slot_shift, read_capacity) = (0usize, self.capacity);

        // attention
        norm(cmds, at(input), Some(self.off.attn_norm), at(s.n1), h, n);
        matmul(cmds, self.off.attn_q, at(s.n1), at(s.q_raw), qd, h);
        norm(cmds, at(s.q_raw), Some(self.off.q_norm), at(s.q), hd, n * d.heads);
        cmds.dispatch(
            k.get("rope_span_f16"),
            &[at(s.q), Arg::Buf(&self.inv_freq), Arg::U32(start as u32), Arg::U32(hd), Arg::U32(d.heads as u32)],
            Grid::elements(n * d.heads * d.head_dim / 2),
        );
        matmul(cmds, self.off.attn_k, at(s.n1), at(s.k_raw), kvd, h);
        let v_src = match self.off.attn_v {
            Some(o) => {
                matmul(cmds, o, at(s.n1), at(s.v_raw), kvd, h);
                s.v_raw
            }
            None => s.k_raw,
        };
        // the keys and values into the ring, a stretch of slots at a time (two when the chunk crosses the wrap)
        let mut i0 = 0;
        while i0 < n {
            let slot0 = (start + i0 + slot_shift) % self.capacity;
            let len = (n - i0).min(self.capacity - slot0);
            let cache_at = slot0 * d.kv_heads * d.head_dim * 2;
            norm(cmds, row(s.k_raw, i0, d.kv_heads * d.head_dim), Some(self.off.k_norm), Arg::At(&self.k_cache, cache_at), hd, len * d.kv_heads);
            cmds.dispatch(
                k.get("rope_span_f16"),
                &[Arg::At(&self.k_cache, cache_at), Arg::Buf(&self.inv_freq), Arg::U32((start + i0) as u32), Arg::U32(hd), Arg::U32(d.kv_heads as u32)],
                Grid::elements(len * d.kv_heads * d.head_dim / 2),
            );
            norm(cmds, row(v_src, i0, d.kv_heads * d.head_dim), None, Arg::At(&self.v_cache, cache_at), hd, len * d.kv_heads);
            i0 += len;
        }
        let attention = match d.head_dim {
            64 => "attention_prompt_mma_64_f16",
            128 => "attention_prompt_mma_128_f16",
            256 => "attention_prompt_mma_256_f16",
            512 => "attention_prompt_mma_512_f16",
            other => panic!("prompt attention has kernels for head sizes 64, 128, 256 and 512, not {other}"),
        };
        cmds.dispatch(
            k.get(attention),
            &[at(s.q), Arg::Buf(&self.k_cache), Arg::Buf(&self.v_cache), at(s.attn), Arg::U32(d.heads as u32), Arg::U32(d.kv_heads as u32), Arg::U32(hd), Arg::U32(start as u32), Arg::U32(d.window as u32), Arg::U32(read_capacity as u32), Arg::U32(n as u32)],
            Grid::attention_prompt(n, d.heads),
        );
        matmul(cmds, self.off.attn_output, at(s.attn), at(s.o), h, qd);
        norm(cmds, at(s.o), Some(self.off.post_attention_norm), at(s.po), h, n);
        elements(cmds, "add_f16", &[at(input), at(s.po), at(s.h1), Arg::U32(h * n as u32)], d.hidden * n);

        // the dense path
        norm(cmds, at(s.h1), Some(self.off.ffn_norm), at(s.n2), h, n);
        matmul(cmds, self.off.ffn_gate, at(s.n2), at(s.gate), d.dense as u32, h);
        matmul(cmds, self.off.ffn_up, at(s.n2), at(s.up), d.dense as u32, h);
        elements(cmds, "geglu_f16", &[at(s.gate), at(s.up), at(s.act), Arg::U32((d.dense * n) as u32)], d.dense * n);
        matmul(cmds, self.off.ffn_down, at(s.act), at(s.down), h, d.dense as u32);
        norm(cmds, at(s.down), Some(self.off.post_ffw_norm_1), at(s.d1), h, n);

        // the routed experts, one token at a time with the decode kernels
        norm(cmds, at(s.h1), Some(self.off.pre_ffw_norm_2), at(s.n3), h, n);
        #[cfg(feature = "negative-controls")]
        let top_k = if self.fault == Some(Fault::SkipExpert) { d.top_k - 1 } else { d.top_k };
        #[cfg(not(feature = "negative-controls"))]
        let top_k = d.top_k;
        // the router for the whole chunk: three dispatches, not three per token
        cmds.dispatch(k.get("router_input_f16"), &[at(s.h1), wt(self.off.gate_inp_scale), at(s.router_x), Arg::U32(h), Arg::F32(d.eps)], Grid { groups: n, threads: 128 });
        cmds.dispatch(
            k.get("router_logits_f16"),
            &[at(s.router_x), wt(self.off.gate_inp), at(s.router_logits), Arg::U32(h), Arg::U32(d.experts as u32)],
            Grid { groups: n * d.experts.div_ceil(8), threads: 8 },
        );
        cmds.dispatch(
            k.get("router_select_f16"),
            &[at(s.router_logits), wt(self.off.down_exps_scale), at(s.top_index), at(s.top_weight), Arg::U32(d.experts as u32), Arg::U32(d.top_k as u32), Arg::U32(n as u32)],
            Grid::per_simd(n),
        );
        // the experts by expert: a list of each one's (token, slot) pairs, each expert's rows read once per 8 of its
        // tokens, and the weighted sum in slot order
        let (uh, um, uk, un, ue) = (|| Arg::U32(h), || Arg::U32(d.moe as u32), || Arg::U32(d.top_k as u32), || Arg::U32(n as u32), || Arg::U32(d.experts as u32));
        cmds.dispatch(k.get("expert_lists_f16"), &[at(s.top_index), at(s.expert_count), at(s.expert_list), un(), uk(), Arg::U32(top_k as u32), ue()], Grid::elements(d.experts));
        cmds.dispatch(
            k.get("experts_gate_up_mma_f16"),
            &[wt(self.off.gate_up_exps), at(s.expert_count), at(s.expert_list), at(s.n3), at(s.expert_act), uh(), um(), uk(), un()],
            Grid::experts_gate_up(d.experts, d.moe, n),
        );
        cmds.dispatch(
            k.get("experts_down_mma_f16"),
            &[wt(self.off.down_exps), at(s.expert_count), at(s.expert_list), at(s.expert_act), at(s.expert_dout), uh(), um(), un()],
            Grid::experts_down(d.experts, d.hidden, n),
        );
        cmds.dispatch(k.get("experts_combine_f16"), &[at(s.top_weight), at(s.expert_dout), at(s.experts_out), uh(), uk(), Arg::U32(top_k as u32), un()], Grid::elements(d.hidden * n));
        norm(cmds, at(s.experts_out), Some(self.off.post_ffw_norm_2), at(s.e2), h, n);

        // the sum, its norm, the residual and the layer's scalar
        elements(cmds, "add_f16", &[at(s.d1), at(s.e2), at(s.sum), Arg::U32(h * n as u32)], d.hidden * n);
        norm(cmds, at(s.sum), Some(self.off.post_ffw_norm), at(s.s2), h, n);
        elements(cmds, "add_scale_f16", &[at(s.h1), at(s.s2), at(output), Arg::U32(h * n as u32), wt(self.off.layer_output_scale)], d.hidden * n);
    }
}
