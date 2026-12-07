// The engine's own kernels (Spec §5, §5.1). Activations are stored as 16-bit floats between kernels and every
// sum is accumulated in 32 bits (Spec §3.2). Each reduction has a fixed order (lane-strided partial sums, then
// `simd_sum`), no float atomics, so a run is repeatable bit for bit (S-6). Straightforward kernels: speed is
// tuned in alpha.3.
//
// Q4_0 (ggml): a block holds 32 weights in 18 bytes, a 16-bit scale `d` then 16 bytes of nibbles. Byte j holds
// weight j in its low nibble and weight j+16 in its high nibble; a weight is (nibble - 8) * d.
#include <metal_stdlib>
using namespace metal;

constant uint Q4_BLOCK = 32;
constant uint Q4_BYTES = 18;
constant uint SIMDS_PER_GROUP = 4;   // matrix-vector kernels: 4 SIMD groups of 32 lanes, one row each

// One lane's share of a dot product between a Q4_0 row and a half vector: blocks lane, lane+32, ...
inline float q4_0_dot(device const uchar* row, device const half* x, uint blocks, uint lane) {
    float sum = 0.0f;
    for (uint b = lane; b < blocks; b += 32) {
        device const uchar* blk = row + b * Q4_BYTES;
        float d = float(*(device const half*)blk);
        device const uchar* qs = blk + 2;
        device const half* xb = x + b * Q4_BLOCK;
        float acc = 0.0f;
        for (uint j = 0; j < 16; j++) {
            uchar q = qs[j];
            acc += float(int(q & 15) - 8) * float(xb[j]) + float(int(q >> 4) - 8) * float(xb[j + 16]);
        }
        sum += d * acc;
    }
    return sum;
}

// 0.5 x (1 + tanh u) written as x / (1 + exp(-2u)): the same function, without the cancellation in 1 + tanh u
// that loses everything for large negative x.
inline float gelu_tanh(float x) {
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return x / (1.0f + precise::exp(-2.0f * u));
}

// Q6_K (ggml): a block holds 256 weights in 210 bytes: ql[128] low nibbles, qh[64] high bit pairs, sc[16] signed
// sub-block scales (one per 16 weights) and a 16-bit super-scale d at byte 208. Half h (weights 128h..128h+127)
// holds four quarters t of 32 weights; weight l of quarter t is nibble t/2 of ql[64h + 32(t%2) + l] with bits
// 2t..2t+1 of qh[32h + l] above it, minus 32, times d * sc[8h + l/16 + 2t]. Only the tied embedding uses Q6_K.
constant uint Q6_BLOCK = 256;
constant uint Q6_BYTES = 210;

// The weight at index i of a block, without the super-scale: sc * (q - 32).
inline float q6_k_unit(device const uchar* blk, uint i) {
    uint h = i >> 7, t = (i >> 5) & 3, l = i & 31;
    uchar lo = blk[h * 64 + (t & 1) * 32 + l];
    int q = int(t < 2 ? (lo & 15) : (lo >> 4)) | (int((blk[128 + h * 32 + l] >> (2 * t)) & 3) << 4);
    return float(int(as_type<char>(blk[192 + h * 8 + (l >> 4) + 2 * t]))) * float(q - 32);
}

// ---- small kernels ----------------------------------------------------------------------------------------

// Embedding lookup from a Q4_0 table [vocab, hidden], times a scale (sqrt(hidden)): one thread per element.
kernel void embed_q4_0(device const uchar* table [[buffer(0)]], constant uint& token [[buffer(1)]],
                       device half* out [[buffer(2)]], constant uint& hidden [[buffer(3)]],
                       constant float& scale [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= hidden) { return; }
    uint blocks = hidden / Q4_BLOCK;
    device const uchar* blk = table + (ulong(token) * blocks + i / Q4_BLOCK) * Q4_BYTES;
    float d = float(*(device const half*)blk);
    uint j = i % Q4_BLOCK;
    uchar q = blk[2 + (j % 16)];
    int v = (j < 16 ? int(q & 15) : int(q >> 4)) - 8;
    out[i] = half(float(v) * d * scale);
}

// The same lookup from a Q6_K table [vocab, hidden] (hidden a multiple of 256).
kernel void embed_q6_k(device const uchar* table [[buffer(0)]], constant uint& token [[buffer(1)]],
                       device half* out [[buffer(2)]], constant uint& hidden [[buffer(3)]],
                       constant float& scale [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= hidden) { return; }
    uint blocks = hidden / Q6_BLOCK;
    device const uchar* blk = table + (ulong(token) * blocks + i / Q6_BLOCK) * Q6_BYTES;
    float d = float(*(device const half*)(blk + 208));
    out[i] = half(q6_k_unit(blk, i % Q6_BLOCK) * d * scale);
}

// RMSNorm over rows of n values (n at most 4096), one threadgroup of 256 threads per row: x * (mean(x^2) + eps)^-0.5,
// times the weight if any. The row is staged in threadgroup memory by all 256 threads (one coalesced pass), then the
// first SIMD group forms the sum of squares exactly as the 32-thread kernel of alpha.1 and alpha.2 did, lane l adding
// elements l, l + 32, ... in order and `simd_sum` over the lanes, so the result is bit for bit the same (the stored
// quality figures depend on it) and the other threads apply the scale. No atomics: a run is repeatable (S-6).
constant uint NORM_THREADS = 256;
constant uint NORM_MAX_N = 4096;
kernel void rmsnorm_f16(device const half* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device half* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                        constant float& eps [[buffer(4)]], constant uint& has_weight [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[NORM_MAX_N];
    threadgroup float scale_shared;
    device const half* xr = x + ulong(row) * n;
    for (uint i = tid; i < n; i += NORM_THREADS) { xs[i] = float(xr[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = 0.0f;
        for (uint i = lane; i < n; i += 32) { float v = xs[i]; s += v * v; }
        s = simd_sum(s);
        if (lane == 0) { scale_shared = 1.0f / precise::sqrt(s / float(n) + eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = scale_shared;
    device half* o = out + ulong(row) * n;
    for (uint i = tid; i < n; i += NORM_THREADS) {
        float v = xs[i] * scale;
        o[i] = half(has_weight != 0 ? v * w[i] : v);
    }
}

// RoPE in place on [heads, head_dim] at one position, "rotate half" pairing (i, i + head_dim/2), with the
// per-pair inverse frequencies (zero or tiny where a pair is not rotated).
kernel void rope_f16(device half* x [[buffer(0)]], device const float* inv_freq [[buffer(1)]],
                     constant uint& position [[buffer(2)]], constant uint& head_dim [[buffer(3)]],
                     uint t [[thread_position_in_grid]], uint count [[threads_per_grid]]) {
    uint half_dim = head_dim / 2;
    uint head = t / half_dim, i = t % half_dim;
    uint a = head * head_dim + i, b = a + half_dim;
    float angle = float(position) * inv_freq[i];
    float c = precise::cos(angle), s = precise::sin(angle);
    float x0 = float(x[a]), x1 = float(x[b]);
    x[a] = half(x0 * c - x1 * s);
    x[b] = half(x1 * c + x0 * s);
}

// RoPE in place on [n, heads, head_dim] for positions start ... start + n - 1: rope_f16 for a span.
kernel void rope_span_f16(device half* x [[buffer(0)]], device const float* inv_freq [[buffer(1)]],
                          constant uint& start [[buffer(2)]], constant uint& head_dim [[buffer(3)]],
                          constant uint& heads [[buffer(4)]], uint t [[thread_position_in_grid]],
                          uint count [[threads_per_grid]]) {
    uint half_dim = head_dim / 2;
    uint per_token = heads * half_dim;
    uint token = t / per_token, within = t % per_token;
    uint head = within / half_dim, i = within % half_dim;
    ulong a = ulong(token) * heads * head_dim + head * head_dim + i, b = a + half_dim;
    float angle = float(start + token) * inv_freq[i];
    float c = precise::cos(angle), s = precise::sin(angle);
    float x0 = float(x[a]), x1 = float(x[b]);
    x[a] = half(x0 * c - x1 * s);
    x[b] = half(x1 * c + x0 * s);
}

kernel void add_f16(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
                    device half* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { out[i] = half(float(a[i]) + float(b[i])); }
}

// (a + b) times a scalar read from a 32-bit buffer: the residual add and the layer's scalar.
kernel void add_scale_f16(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
                          device half* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                          device const float* scalar [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { out[i] = half((float(a[i]) + float(b[i])) * scalar[0]); }
}

kernel void geglu_f16(device const half* gate [[buffer(0)]], device const half* up [[buffer(1)]],
                      device half* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { out[i] = half(gelu_tanh(float(gate[i])) * float(up[i])); }
}

// tanh soft-cap on 32-bit logits, in place.
kernel void softcap_f32(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], constant float& cap [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < n) { x[i] = precise::tanh(x[i] / cap) * cap; }
}

// ---- matrix-vector products ------------------------------------------------------------------------------

// y = W x, W a Q4_0 matrix [rows, cols] (cols a multiple of 32), one SIMD group per row.
kernel void matvec_q4_0_f16(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                            device half* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * SIMDS_PER_GROUP + sg;
    if (row >= rows) { return; }
    uint blocks = cols / Q4_BLOCK;
    float s = simd_sum(q4_0_dot(w + ulong(row) * blocks * Q4_BYTES, x, blocks, lane));
    if (lane == 0) { y[row] = half(s); }
}

// y = W x with 32-bit output (the logits), W a Q4_0 matrix [rows, cols].
kernel void matvec_q4_0_f32(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                            device float* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * SIMDS_PER_GROUP + sg;
    if (row >= rows) { return; }
    uint blocks = cols / Q4_BLOCK;
    float s = simd_sum(q4_0_dot(w + ulong(row) * blocks * Q4_BYTES, x, blocks, lane));
    if (lane == 0) { y[row] = s; }
}

// y = W x with 32-bit output (the tied logits), W a Q6_K matrix [rows, cols] (cols a multiple of 256), one SIMD
// group per row. Lane l takes weight l of each of the block's eight quarters, so every lane works whatever the
// number of blocks; a lane's sum runs block by block, quarter by quarter, then `simd_sum`.
kernel void matvec_q6_k_f32(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                            device float* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * SIMDS_PER_GROUP + sg;
    if (row >= rows) { return; }
    uint blocks = cols / Q6_BLOCK;
    device const uchar* base = w + ulong(row) * blocks * Q6_BYTES;
    float sum = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        device const uchar* blk = base + b * Q6_BYTES;
        float d = float(*(device const half*)(blk + 208));
        float acc = 0.0f;
        for (uint k = 0; k < 8; k++) {
            uint i = (k >> 2) * 128 + (k & 3) * 32 + lane;
            acc += q6_k_unit(blk, i) * float(x[b * Q6_BLOCK + i]);
        }
        sum += d * acc;
    }
    sum = simd_sum(sum);
    if (lane == 0) { y[row] = sum; }
}

// Y[n, rows] = X[n, cols] W^T, W a Q4_0 matrix [rows, cols]. A threadgroup of 64 threads computes a 32 x 32 tile
// (32 rows by 32 tokens), 4 by 4 outputs per thread, staging each 32-wide block of both operands in threadgroup
// memory. A token's sum runs block by block, `d * (sum of 32 products)` added in order, like the matvec.
constant uint MM_TILE = 32;      // rows and tokens of an output tile
constant uint MM_PAD = 33;       // threadgroup row stride (a prime to the 32 banks)
kernel void matmul_q4_0_f16(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                            device half* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]], constant uint& n [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    // A 32 by 32 tile of outputs per threadgroup of 64 threads, each thread owning 4 rows by 4 tokens. Every output
    // is still one sequential chain over the blocks with the block's 16 paired products added in the same order as
    // before (acc = fma(w[j + 16], x[j + 16], fma(w[j], x[j], acc)) for j in turn, then sum = fma(scale, acc, sum): the
    // chain Metal compiles `acc += a * x + b * y` to, written out so that no compiler choice can change it), so the bits are those of the
    // 8 by 8 kernel of alpha.1 and the tile only changes how often a weight is dequantized and a value is loaded.
    threadgroup float wt[MM_TILE * MM_PAD];
    threadgroup float xt[MM_TILE * MM_PAD];
    threadgroup float dt[MM_TILE];
    uint row_tiles = (rows + MM_TILE - 1) / MM_TILE;
    uint row0 = (group % row_tiles) * MM_TILE, tok0 = (group / row_tiles) * MM_TILE;
    uint blocks = cols / Q4_BLOCK;
    uint lr = tid / 2, half_ = tid % 2;       // loading: row (and token) lr, its half of the block
    uint rg = (tid % 8) * 4, tg = (tid / 8) * 4;   // computing: rows rg..rg+4, tokens tg..tg+4
    float sum[4][4];
    for (uint i = 0; i < 4; i++) { for (uint k = 0; k < 4; k++) { sum[i][k] = 0.0f; } }
    for (uint b = 0; b < blocks; b++) {
        uint row = row0 + lr, tok = tok0 + lr;
        if (row < rows) {
            device const uchar* blk = w + (ulong(row) * blocks + b) * Q4_BYTES;
            for (uint j = 0; j < 8; j++) {
                uchar q = blk[2 + half_ * 8 + j];
                wt[lr * MM_PAD + half_ * 8 + j] = float(int(q & 15) - 8);
                wt[lr * MM_PAD + 16 + half_ * 8 + j] = float(int(q >> 4) - 8);
            }
            if (half_ == 0) { dt[lr] = float(*(device const half*)blk); }
        } else {
            for (uint j = 0; j < 8; j++) { wt[lr * MM_PAD + half_ * 8 + j] = 0.0f; wt[lr * MM_PAD + 16 + half_ * 8 + j] = 0.0f; }
            if (half_ == 0) { dt[lr] = 0.0f; }
        }
        for (uint j = 0; j < 16; j++) {
            xt[lr * MM_PAD + half_ * 16 + j] = tok < n ? float(x[ulong(tok) * cols + b * Q4_BLOCK + half_ * 16 + j]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc[4][4];
        for (uint i = 0; i < 4; i++) { for (uint k = 0; k < 4; k++) { acc[i][k] = 0.0f; } }
        for (uint j = 0; j < 16; j++) {
            float w0[4], w1[4], x0[4], x1[4];
            for (uint i = 0; i < 4; i++) { w0[i] = wt[(rg + i) * MM_PAD + j]; w1[i] = wt[(rg + i) * MM_PAD + j + 16]; }
            for (uint k = 0; k < 4; k++) { x0[k] = xt[(tg + k) * MM_PAD + j]; x1[k] = xt[(tg + k) * MM_PAD + j + 16]; }
            for (uint i = 0; i < 4; i++) { for (uint k = 0; k < 4; k++) { acc[i][k] = fma(w1[i], x1[k], fma(w0[i], x0[k], acc[i][k])); } }
        }
        for (uint i = 0; i < 4; i++) { float d = dt[rg + i]; for (uint k = 0; k < 4; k++) { sum[i][k] = fma(d, acc[i][k], sum[i][k]); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; i++) {
        for (uint k = 0; k < 4; k++) {
            if (row0 + rg + i < rows && tok0 + tg + k < n) { y[ulong(tok0 + tg + k) * rows + row0 + rg + i] = half(sum[i][k]); }
        }
    }
}

// ---- router and experts ----------------------------------------------------------------------------------

// The router, in three kernels that keep the arithmetic of the one-threadgroup kernel of alpha.1 and alpha.2 bit for
// bit (the stored quality figures depend on it) and change only how many cores read the 1.4 MB of weights.
//
// 1. router_input_f16: one threadgroup of 128 threads per token: RMSNorm without scale (thread t adds elements t,
//    t + 128, ..., `simd_sum`, then the four SIMD groups' sums in order), times `scale` and hidden^-1/2, written as
//    32-bit values xs[token, hidden].
// 2. router_logits_f16: one thread per (token, expert), 8 experts to a threadgroup: the dot product of the expert's
//    row of 32-bit weights with xs, added in index order, one thread per dot product, so the 128 rows are read by 16 groups of cores instead of one.
// 3. router_select_f16: one thread per token: softmax, top-k (the lowest index wins a tie), renormalised, times the
//    per-expert scale.
constant uint ROUTER_MAX_HIDDEN = 4096;
constant uint ROUTER_MAX_EXPERTS = 256;
constant uint ROUTER_EXPERTS_PER_GROUP = 8;
kernel void router_input_f16(device const half* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                             device float* xs [[buffer(2)]], constant uint& hidden [[buffer(3)]],
                             constant float& eps [[buffer(4)]], uint token [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4];
    threadgroup float rs_shared;
    device const half* xt = x + ulong(token) * hidden;
    float s = 0.0f;
    for (uint i = tid; i < hidden; i += 128) { float v = float(xt[i]); s += v * v; }
    s = simd_sum(s);
    if (lane == 0) { partial[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { rs_shared = 1.0f / precise::sqrt((partial[0] + partial[1] + partial[2] + partial[3]) / float(hidden) + eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = rs_shared;
    float root = 1.0f / precise::sqrt(float(hidden));
    for (uint i = tid; i < hidden; i += 128) { xs[ulong(token) * hidden + i] = float(xt[i]) * rs * scale[i] * root; }
}

kernel void router_logits_f16(device const float* xs [[buffer(0)]], device const float* proj [[buffer(1)]],
                              device float* logits [[buffer(2)]], constant uint& hidden [[buffer(3)]],
                              constant uint& experts [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
    uint blocks = (experts + ROUTER_EXPERTS_PER_GROUP - 1) / ROUTER_EXPERTS_PER_GROUP;
    uint token = group / blocks, e = (group % blocks) * ROUTER_EXPERTS_PER_GROUP + tid;
    if (e >= experts) { return; }
    device const float* row = proj + ulong(e) * hidden;
    device const float* xt = xs + ulong(token) * hidden;
    float acc = 0.0f;
    uint i = 0;
    for (; i + 8 <= hidden; i += 8) {
        float r0 = row[i], r1 = row[i + 1], r2 = row[i + 2], r3 = row[i + 3], r4 = row[i + 4], r5 = row[i + 5], r6 = row[i + 6], r7 = row[i + 7];
        float x0 = xt[i], x1 = xt[i + 1], x2 = xt[i + 2], x3 = xt[i + 3], x4 = xt[i + 4], x5 = xt[i + 5], x6 = xt[i + 6], x7 = xt[i + 7];
        acc += r0 * x0; acc += r1 * x1; acc += r2 * x2; acc += r3 * x3;
        acc += r4 * x4; acc += r5 * x5; acc += r6 * x6; acc += r7 * x7;
    }
    for (; i < hidden; i++) { acc += row[i] * xt[i]; }
    logits[ulong(token) * experts + e] = acc;
}

kernel void router_select_f16(device const float* logits [[buffer(0)]], device const float* per_expert [[buffer(1)]],
                              device uint* top_index [[buffer(2)]], device float* top_weight [[buffer(3)]],
                              constant uint& experts [[buffer(4)]], constant uint& k [[buffer(5)]],
                              constant uint& tokens [[buffer(6)]], uint token [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (token >= tokens) { return; }
    threadgroup float p[ROUTER_MAX_EXPERTS];
    threadgroup float chosen[16];
    threadgroup uint idx[16];
    device const float* lg = logits + ulong(token) * experts;
    float m = -INFINITY;
    for (uint e = lane; e < experts; e += 32) { m = max(m, lg[e]); }
    m = simd_max(m);                                   // the largest is the same whatever the order
    for (uint e = lane; e < experts; e += 32) { p[e] = precise::exp(lg[e] - m); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;                                  // the sum in index order, as the serial kernel of alpha.2 did
    if (lane == 0) { for (uint e = 0; e < experts; e++) { sum += p[e]; } }
    sum = simd_broadcast_first(sum);
    for (uint e = lane; e < experts; e += 32) { p[e] = p[e] / sum; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint r = 0; r < k; r++) {
        float bp = -1.0f; uint best = 0xffffffffu;
        for (uint e = lane; e < experts; e += 32) { if (p[e] > bp) { bp = p[e]; best = e; } }
        float top = simd_max(bp);
        best = simd_min(bp == top ? best : 0xffffffffu);   // the lowest index wins a tie
        total += top;
        if (lane == 0) { idx[r] = best; chosen[r] = top; }
        if (lane == 0) { p[best] = -2.0f; }                // used
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < k) { top_index[token * k + lane] = idx[lane]; top_weight[token * k + lane] = chosen[lane] / total * per_expert[idx[lane]]; }
}

// The chosen experts' gate and up products and the GeGLU: act[slot, r] = gelu(gate_r) * up_r, one SIMD group per
// (slot, row). Gate and up are one fused matrix [2 * moe, hidden] per expert, gate rows first.
kernel void experts_gate_up_f16(device const uchar* w [[buffer(0)]], device const uint* top_index [[buffer(1)]],
                                device const half* x [[buffer(2)]], device half* act [[buffer(3)]],
                                constant uint& hidden [[buffer(4)]], constant uint& moe [[buffer(5)]],
                                constant uint& k [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = group * SIMDS_PER_GROUP + sg;
    if (g >= k * moe) { return; }
    uint slot = g / moe, r = g % moe;
    uint blocks = hidden / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    device const uchar* base = w + ulong(top_index[slot]) * 2 * moe * row_bytes;
    float gate = simd_sum(q4_0_dot(base + ulong(r) * row_bytes, x, blocks, lane));
    float up = simd_sum(q4_0_dot(base + ulong(moe + r) * row_bytes, x, blocks, lane));
    if (lane == 0) { act[slot * moe + r] = half(gelu_tanh(gate) * up); }
}

// The chosen experts' down products, weighted and summed in slot order: out[i] = sum_s weight_s * (down_e(s) act_s)[i].
kernel void experts_down_f16(device const uchar* w [[buffer(0)]], device const uint* top_index [[buffer(1)]],
                             device const float* top_weight [[buffer(2)]], device const half* act [[buffer(3)]],
                             device half* out [[buffer(4)]], constant uint& hidden [[buffer(5)]],
                             constant uint& moe [[buffer(6)]], constant uint& k [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint i = group * SIMDS_PER_GROUP + sg;
    if (i >= hidden) { return; }
    uint blocks = moe / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    float total = 0.0f;
    for (uint s = 0; s < k; s++) {
        device const uchar* base = w + ulong(top_index[s]) * hidden * row_bytes;
        float d = simd_sum(q4_0_dot(base + ulong(i) * row_bytes, act + s * moe, blocks, lane));
        total += top_weight[s] * d;
    }
    if (lane == 0) { out[i] = half(total); }
}

// ---- the routed experts of a whole chunk, by expert ---------------------------------------------------------
//
// The prompt pass used to run the decode kernels once per token, reading the chosen experts' weights again for every
// token (a 512-token chunk read about 270 GB of weights per layer set). These kernels list, for each expert, the
// (token, slot) pairs that chose it, and read each expert's rows once per batch of 8 of its tokens. Every product
// is summed exactly as the decode kernels sum it (lane l takes blocks l, l + 32, ..., block by block, then
// `simd_sum`; the slots are weighted and added in slot order by the last kernel), so a token's bits are those of
// the decode path and of alpha.1 and alpha.2.
constant uint EXPERT_BATCH = 4;   // gate and up: tokens whose products share one read of a row
constant uint DOWN_BATCH = 2;     // down: the same, fewer because every lane holds a block of 22 per row

// One thread per expert scans the router's choices in order: count[e] pairs, list[e * n + c] = token * k + slot.
// Slots at `used` or above are left out (a negative control drops the last slot).
kernel void expert_lists_f16(device const uint* top_index [[buffer(0)]], device uint* count [[buffer(1)]],
                             device uint* list [[buffer(2)]], constant uint& n [[buffer(3)]],
                             constant uint& k [[buffer(4)]], constant uint& used [[buffer(5)]],
                             constant uint& experts [[buffer(6)]], uint e [[thread_position_in_grid]]) {
    if (e >= experts) { return; }
    uint c = 0;
    for (uint idx = 0; idx < n * k; idx++) {
        if (top_index[idx] == e && (idx % k) < used) { list[ulong(e) * n + c] = idx; c++; }
    }
    count[e] = c;
}

inline void q4_block_weights(device const uchar* blk, thread float* lo, thread float* hi) {
    device const uchar* qs = blk + 2;
    for (uint j = 0; j < 16; j++) { uchar q = qs[j]; lo[j] = float(int(q & 15) - 8); hi[j] = float(int(q >> 4) - 8); }
}

kernel void experts_gate_up_grouped_f16(device const uchar* w [[buffer(0)]], device const uint* count [[buffer(1)]],
                                        device const uint* list [[buffer(2)]], device const half* x [[buffer(3)]],
                                        device half* act [[buffer(4)]], constant uint& hidden [[buffer(5)]],
                                        constant uint& moe [[buffer(6)]], constant uint& k [[buffer(7)]],
                                        constant uint& n [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row_groups = (moe + SIMDS_PER_GROUP - 1) / SIMDS_PER_GROUP;
    uint e = group / row_groups, r = (group % row_groups) * SIMDS_PER_GROUP + sg;
    uint cnt = count[e];
    if (r >= moe || cnt == 0) { return; }
    uint blocks = hidden / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    device const uchar* base = w + ulong(e) * 2 * moe * row_bytes;
    device const uchar* grow = base + ulong(r) * row_bytes;
    device const uchar* urow = base + ulong(moe + r) * row_bytes;
    for (uint t0 = 0; t0 < cnt; t0 += EXPERT_BATCH) {
        uint idx[EXPERT_BATCH];
        device const half* xr[EXPERT_BATCH];
        float gs[EXPERT_BATCH], us[EXPERT_BATCH];
        for (uint t = 0; t < EXPERT_BATCH; t++) {
            idx[t] = list[ulong(e) * n + min(t0 + t, cnt - 1)];   // a short batch repeats its last token; only the first `cnt - t0` are stored
            xr[t] = x + ulong(idx[t] / k) * hidden;
            gs[t] = 0.0f; us[t] = 0.0f;
        }
        for (uint b = lane; b < blocks; b += 32) {
            float gl[16], gh[16], ul[16], uh[16];
            q4_block_weights(grow + b * Q4_BYTES, gl, gh);
            q4_block_weights(urow + b * Q4_BYTES, ul, uh);
            float dg = float(*(device const half*)(grow + b * Q4_BYTES)), du = float(*(device const half*)(urow + b * Q4_BYTES));
            for (uint t = 0; t < EXPERT_BATCH; t++) {
                device const half* xb = xr[t] + b * Q4_BLOCK;
                float ag = 0.0f, au = 0.0f;
                device const half4* xv = (device const half4*)xb;   // 8-byte aligned: a block is 64 bytes of a row of halves
                for (uint j4 = 0; j4 < 4; j4++) {
                    float4 xa = float4(xv[j4]), xc = float4(xv[4 + j4]);
                    for (uint m = 0; m < 4; m++) {
                        uint j = j4 * 4 + m;
                        ag = fma(gh[j], xc[m], fma(gl[j], xa[m], ag));
                        au = fma(uh[j], xc[m], fma(ul[j], xa[m], au));
                    }
                }
                gs[t] = fma(dg, ag, gs[t]);
                us[t] = fma(du, au, us[t]);
            }
        }
        for (uint t = 0; t < EXPERT_BATCH; t++) {
            float gate = simd_sum(gs[t]), up = simd_sum(us[t]);
            if (lane == 0 && t0 + t < cnt) { act[ulong(idx[t]) * moe + r] = half(gelu_tanh(gate) * up); }
        }
    }
}

// The down products by expert: dout[token * k + slot, i] = (down_e act)[i] in 32 bits.
kernel void experts_down_grouped_f16(device const uchar* w [[buffer(0)]], device const uint* count [[buffer(1)]],
                                     device const uint* list [[buffer(2)]], device const half* act [[buffer(3)]],
                                     device float* dout [[buffer(4)]], constant uint& hidden [[buffer(5)]],
                                     constant uint& moe [[buffer(6)]], constant uint& n [[buffer(7)]],
                                     uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint row_groups = (hidden + SIMDS_PER_GROUP - 1) / SIMDS_PER_GROUP;
    uint e = group / row_groups, i = (group % row_groups) * SIMDS_PER_GROUP + sg;
    uint cnt = count[e];
    if (i >= hidden || cnt == 0) { return; }
    uint blocks = moe / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    device const uchar* row = w + (ulong(e) * hidden + i) * row_bytes;
    for (uint t0 = 0; t0 < cnt; t0 += DOWN_BATCH) {
        uint idx[DOWN_BATCH];
        float ds[DOWN_BATCH];
        for (uint t = 0; t < DOWN_BATCH; t++) { idx[t] = list[ulong(e) * n + min(t0 + t, cnt - 1)]; ds[t] = 0.0f; }
        for (uint b = lane; b < blocks; b += 32) {
            float lo[16], hi[16];
            q4_block_weights(row + b * Q4_BYTES, lo, hi);
            float d = float(*(device const half*)(row + b * Q4_BYTES));
            for (uint t = 0; t < DOWN_BATCH; t++) {
                device const half* xb = act + ulong(idx[t]) * moe + b * Q4_BLOCK;
                float acc = 0.0f;
                for (uint j = 0; j < 16; j++) { acc = fma(hi[j], float(xb[j + 16]), fma(lo[j], float(xb[j]), acc)); }
                ds[t] = fma(d, acc, ds[t]);
            }
        }
        for (uint t = 0; t < DOWN_BATCH; t++) {
            float v = simd_sum(ds[t]);
            if (lane == 0 && t0 + t < cnt) { dout[ulong(idx[t]) * hidden + i] = v; }
        }
    }
}

// out[token, i] = sum over slots (in order) of weight * dout, as the decode kernel's loop does.
kernel void experts_combine_f16(device const float* top_weight [[buffer(0)]], device const float* dout [[buffer(1)]],
                                device half* out [[buffer(2)]], constant uint& hidden [[buffer(3)]],
                                constant uint& k [[buffer(4)]], constant uint& used [[buffer(5)]],
                                constant uint& n [[buffer(6)]], uint g [[thread_position_in_grid]]) {
    if (g >= n * hidden) { return; }
    uint token = g / hidden, i = g % hidden;
    float total = 0.0f;
    for (uint s = 0; s < used; s++) { total += top_weight[token * k + s] * dout[(ulong(token) * k + s) * hidden + i]; }
    out[g] = half(total);
}

// ---- attention --------------------------------------------------------------------------------------------

constant uint ATTN_MAX_PER_LANE = 16;   // head_dim up to 512

// Decode attention for one query token: one SIMD group per query head, online softmax over the cached
// positions, scale 1.0, causal by construction (the cache holds positions 0...position). `window` > 0 limits
// the keys to the last `window` positions including this one. K and V are [slot, kv_head, head_dim], position p living in slot p % capacity (a ring on sliding layers).
// One query of attention for one head: online softmax over the keys it may see (shared by decode and prompt).
inline void attend_head(device const half* q, device const half* kc, device const half* vc, device half* out,
                        uint head, uint heads, uint kv_heads, uint head_dim, uint position, uint window,
                        uint capacity, uint lane) {
    uint per_lane = head_dim / 32;
    uint kvh = head / (heads / kv_heads);
    float qv[ATTN_MAX_PER_LANE], acc[ATTN_MAX_PER_LANE];
    for (uint m = 0; m < per_lane; m++) { qv[m] = float(q[head * head_dim + lane + 32 * m]); acc[m] = 0.0f; }
    uint start = (window > 0 && position + 1 > window) ? position + 1 - window : 0;
    float run_max = -INFINITY, run_sum = 0.0f;
    for (uint p = start; p <= position; p++) {
        ulong at = (ulong(p % capacity) * kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (uint m = 0; m < per_lane; m++) { dot += qv[m] * float(kc[at + lane + 32 * m]); }
        float score = simd_sum(dot);
        float new_max = max(run_max, score);
        float alpha = precise::exp(run_max - new_max);   // exp(-inf) = 0 on the first position
        float prob = precise::exp(score - new_max);
        run_sum = run_sum * alpha + prob;
        for (uint m = 0; m < per_lane; m++) { acc[m] = acc[m] * alpha + prob * float(vc[at + lane + 32 * m]); }
        run_max = new_max;
    }
    for (uint m = 0; m < per_lane; m++) { out[head * head_dim + lane + 32 * m] = half(acc[m] / run_sum); }
}

// Decode attention for one query token, in two kernels (flash-decoding). The positions the query may see are cut into
// `splits` stretches; the partial kernel handles one (head, stretch) per threadgroup of 128 threads, 128 positions at
// a time: thread t takes position base + t, scores it against the query (kept in threadgroup memory) reading its own
// key row with 8-byte loads, the block's probabilities go to threadgroup memory, and thread t takes dimensions
// t, t + 128, ... of the weighted sum of the values. The running maximum, sum and accumulators are kept online across
// the blocks. It writes (accumulators[head_dim], max, sum) for its stretch. The merge kernel combines a head's
// stretches in order. Every order is fixed, so a run is repeatable (S-6). head_dim is a multiple of 4 and at most 512.
constant uint ATTN_THREADS = 128;
constant uint ATTN_MAX_DIMS = 512;
kernel void attention_decode_partial_f16(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                                         device const half* vc [[buffer(2)]], device float* partial [[buffer(3)]],
                                         constant uint& heads [[buffer(4)]], constant uint& kv_heads [[buffer(5)]],
                                         constant uint& head_dim [[buffer(6)]], constant uint& position [[buffer(7)]],
                                         constant uint& window [[buffer(8)]], constant uint& capacity [[buffer(9)]],
                                         constant uint& splits [[buffer(10)]], uint group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[ATTN_MAX_DIMS];
    threadgroup float ps[ATTN_THREADS];
    threadgroup float red_max[4];
    threadgroup float red_sum[4];
    uint head = group / splits, split = group % splits;
    uint kvh = head / (heads / kv_heads);
    uint first = (window > 0 && position + 1 > window) ? position + 1 - window : 0;
    uint seen = position + 1 - first;
    uint per_split = (seen + splits - 1) / splits;
    uint lo = min(first + split * per_split, position + 1);
    uint hi = min(lo + per_split, position + 1);
    for (uint i = tid; i < head_dim; i += ATTN_THREADS) { qs[i] = float(q[head * head_dim + i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint per_thread = (head_dim + ATTN_THREADS - 1) / ATTN_THREADS;   // dimensions per thread: 2 for 256, 4 for 512
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float run_max = -INFINITY, run_sum = 0.0f;
    for (uint base = lo; base < hi; base += ATTN_THREADS) {
        uint p = base + tid;
        float score = -INFINITY;
        if (p < hi) {
            device const half4* kr = (device const half4*)(kc + (ulong(p % capacity) * kv_heads + kvh) * head_dim);
            float dot = 0.0f;
            for (uint i = 0; i < head_dim / 4; i++) {
                float4 kv4 = float4(kr[i]);
                dot += qs[4 * i] * kv4.x + qs[4 * i + 1] * kv4.y + qs[4 * i + 2] * kv4.z + qs[4 * i + 3] * kv4.w;
            }
            score = dot;
        }
        float block_max = simd_max(score);
        if (lane == 0) { red_max[sg] = block_max; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        block_max = max(max(red_max[0], red_max[1]), max(red_max[2], red_max[3]));
        float new_max = max(run_max, block_max);
        float alpha = precise::exp(run_max - new_max);   // exp(-inf) = 0 on the first block
        float prob = (p < hi) ? precise::exp(score - new_max) : 0.0f;
        ps[tid] = prob;
        float block_sum = simd_sum(prob);
        if (lane == 0) { red_sum[sg] = block_sum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_sum = run_sum * alpha + (red_sum[0] + red_sum[1] + red_sum[2] + red_sum[3]);
        uint count = min(ATTN_THREADS, hi - base);
        for (uint j = 0; j < per_thread; j++) {
            uint d = tid + ATTN_THREADS * j;
            if (d < head_dim) {
                float a = acc[j] * alpha;
                for (uint t = 0; t < count; t++) {
                    a += ps[t] * float(vc[(ulong((base + t) % capacity) * kv_heads + kvh) * head_dim + d]);
                }
                acc[j] = a;
            }
        }
        run_max = new_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = partial + ulong(group) * (head_dim + 2);
    for (uint j = 0; j < per_thread; j++) {
        uint d = tid + ATTN_THREADS * j;
        if (d < head_dim) { out[d] = acc[j]; }
    }
    if (tid == 0) { out[head_dim] = run_max; out[head_dim + 1] = run_sum; }
}

// Combine a head's stretches in order: out = sum_s exp(m_s - M) acc_s / sum_s exp(m_s - M) l_s.
kernel void attention_decode_merge_f16(device const float* partial [[buffer(0)]], device half* out [[buffer(1)]],
                                       constant uint& head_dim [[buffer(2)]], constant uint& splits [[buffer(3)]],
                                       uint head [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    device const float* base = partial + ulong(head) * splits * (head_dim + 2);
    float top = -INFINITY;
    for (uint s = 0; s < splits; s++) { top = max(top, base[s * (head_dim + 2) + head_dim]); }
    float total = 0.0f;
    for (uint s = 0; s < splits; s++) {
        device const float* part = base + s * (head_dim + 2);
        total += precise::exp(part[head_dim] - top) * part[head_dim + 1];
    }
    for (uint d = tid; d < head_dim; d += ATTN_THREADS) {
        float a = 0.0f;
        for (uint s = 0; s < splits; s++) {
            device const float* part = base + s * (head_dim + 2);
            a += precise::exp(part[head_dim] - top) * part[d];
        }
        out[head * head_dim + d] = half(a / total);
    }
}

// Attention for a chunk of queries at positions start ... start + n - 1 (q and out are [n, heads, head_dim]),
// one SIMD group per (query, head): the same arithmetic as the decode kernel, so a query's result does not
// depend on how the prompt was chunked. The cache already holds the chunk's own keys and values.
kernel void attention_prompt_f16(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                                 device const half* vc [[buffer(2)]], device half* out [[buffer(3)]],
                                 constant uint& heads [[buffer(4)]], constant uint& kv_heads [[buffer(5)]],
                                 constant uint& head_dim [[buffer(6)]], constant uint& start [[buffer(7)]],
                                 constant uint& window [[buffer(8)]], constant uint& capacity [[buffer(9)]],
                                 uint item [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint query = item / heads, head = item % heads;
    ulong row = ulong(query) * heads * head_dim;
    attend_head(q + row, kc, vc, out + row, head, heads, kv_heads, head_dim, start + query, window, capacity, lane);
}

// ---- measurement ------------------------------------------------------------------------------------------

// Read bandwidth probe (the `profile` command): thread t reads 16-byte words t, t + count, t + 2 count, ... so that
// neighbouring threads read neighbouring words, and writes one word so that the reads cannot be dropped.
kernel void read_probe(device const uint4* src [[buffer(0)]], device uint* out [[buffer(1)]],
                       constant uint& iterations [[buffer(2)]], uint t [[thread_position_in_grid]],
                       uint count [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint i = 0; i < iterations; i++) { acc ^= src[ulong(i) * count + t]; }
    out[t] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
