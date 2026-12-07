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

// RMSNorm over rows of n values, one SIMD group per row: x * (mean(x^2) + eps)^-0.5, times the weight if any.
kernel void rmsnorm_f16(device const half* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device half* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                        constant float& eps [[buffer(4)]], constant uint& has_weight [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const half* xr = x + ulong(row) * n;
    float s = 0.0f;
    for (uint i = lane; i < n; i += 32) { float v = float(xr[i]); s += v * v; }
    s = simd_sum(s);
    float scale = 1.0f / precise::sqrt(s / float(n) + eps);
    device half* o = out + ulong(row) * n;
    for (uint i = lane; i < n; i += 32) {
        float v = float(xr[i]) * scale;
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

// Y[n, rows] = X[n, cols] W^T, W a Q4_0 matrix [rows, cols]. A threadgroup of 64 threads computes an 8 x 8 tile
// (8 rows by 8 tokens), one output per thread, staging each 32-wide block of both operands in threadgroup
// memory. A token's sum runs block by block, `d * (sum of 32 products)` added in order, like the matvec.
constant uint MM_TILE = 8;
kernel void matmul_q4_0_f16(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                            device half* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]], constant uint& n [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float wt[MM_TILE][Q4_BLOCK];
    threadgroup float xt[MM_TILE][Q4_BLOCK];
    uint row_tiles = (rows + MM_TILE - 1) / MM_TILE;
    uint row0 = (group % row_tiles) * MM_TILE, tok0 = (group / row_tiles) * MM_TILE;
    uint blocks = cols / Q4_BLOCK;
    uint r = tid % MM_TILE, t = tid / MM_TILE;   // this thread's output: row row0 + r, token tok0 + t
    float sum = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        for (uint e = tid; e < MM_TILE * Q4_BLOCK; e += 64) {
            uint i = e / Q4_BLOCK, j = e % Q4_BLOCK;
            uint row = row0 + i, tok = tok0 + i;
            float wv = 0.0f, xv = 0.0f;
            if (row < rows) {
                device const uchar* blk = w + (ulong(row) * blocks + b) * Q4_BYTES;
                uchar q = blk[2 + (j % 16)];
                wv = float((j < 16 ? int(q & 15) : int(q >> 4)) - 8);   // the scale is applied once per block below
            }
            if (tok < n) { xv = float(x[ulong(tok) * cols + b * Q4_BLOCK + j]); }
            wt[i][j] = wv;
            xt[i][j] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row0 + r < rows && tok0 + t < n) {
            float d = float(*(device const half*)(w + (ulong(row0 + r) * blocks + b) * Q4_BYTES));
            float acc = 0.0f;
            for (uint j = 0; j < 16; j++) { acc += wt[r][j] * xt[t][j] + wt[r][j + 16] * xt[t][j + 16]; }
            sum += d * acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 + r < rows && tok0 + t < n) { y[ulong(tok0 + t) * rows + row0 + r] = half(sum); }
}

// ---- router and experts ----------------------------------------------------------------------------------

constant uint ROUTER_MAX_HIDDEN = 4096;
constant uint ROUTER_MAX_EXPERTS = 256;

// One threadgroup (128 threads). RMSNorm without scale, times `scale` and hidden^-1/2, projection to the experts
// (32-bit weights), softmax, top-k (the lowest index wins a tie), renormalised, times the per-expert scale.
kernel void router_f16(device const half* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                       device const float* proj [[buffer(2)]], device const float* per_expert [[buffer(3)]],
                       device uint* top_index [[buffer(4)]], device float* top_weight [[buffer(5)]],
                       constant uint& hidden [[buffer(6)]], constant uint& experts [[buffer(7)]],
                       constant uint& k [[buffer(8)]], constant float& eps [[buffer(9)]],
                       uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[ROUTER_MAX_HIDDEN];
    threadgroup float logits[ROUTER_MAX_EXPERTS];
    threadgroup float partial[4];
    threadgroup float rs_shared;
    float s = 0.0f;
    for (uint i = tid; i < hidden; i += 128) { float v = float(x[i]); s += v * v; }
    s = simd_sum(s);
    if (lane == 0) { partial[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { rs_shared = 1.0f / precise::sqrt((partial[0] + partial[1] + partial[2] + partial[3]) / float(hidden) + eps); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rs = rs_shared;
    float root = 1.0f / precise::sqrt(float(hidden));
    for (uint i = tid; i < hidden; i += 128) { xs[i] = float(x[i]) * rs * scale[i] * root; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < experts; e += 128) {
        float acc = 0.0f;
        device const float* row = proj + ulong(e) * hidden;
        for (uint i = 0; i < hidden; i++) { acc += row[i] * xs[i]; }
        logits[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = logits[0];
        for (uint e = 1; e < experts; e++) { m = max(m, logits[e]); }
        float sum = 0.0f;
        for (uint e = 0; e < experts; e++) { float p = precise::exp(logits[e] - m); logits[e] = p; sum += p; }
        for (uint e = 0; e < experts; e++) { logits[e] = logits[e] / sum; }
        float chosen[16];
        uint idx[16];
        float total = 0.0f;
        for (uint r = 0; r < k; r++) {
            uint best = 0; float bp = -1.0f;
            for (uint e = 0; e < experts; e++) { if (logits[e] > bp) { bp = logits[e]; best = e; } }
            idx[r] = best; chosen[r] = bp; total += bp; logits[best] = -2.0f;   // used
        }
        for (uint r = 0; r < k; r++) { top_index[r] = idx[r]; top_weight[r] = chosen[r] / total * per_expert[idx[r]]; }
    }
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

kernel void attention_decode_f16(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                                 device const half* vc [[buffer(2)]], device half* out [[buffer(3)]],
                                 constant uint& heads [[buffer(4)]], constant uint& kv_heads [[buffer(5)]],
                                 constant uint& head_dim [[buffer(6)]], constant uint& position [[buffer(7)]],
                                 constant uint& window [[buffer(8)]], constant uint& capacity [[buffer(9)]],
                                 uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    attend_head(q, kc, vc, out, head, heads, kv_heads, head_dim, position, window, capacity, lane);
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
