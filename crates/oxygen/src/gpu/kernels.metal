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

// y = W x with 32-bit output (the tied logits), W a Q6_K matrix [rows, cols] (cols a multiple of 256), two rows to a
// SIMD group and four SIMD groups to a threadgroup. A block is handled by all 32 lanes: lane = 8 g + j, g = 2 h + s
// picks the half h of the block and the pair of quarters (s, s + 2) of it, and j the four consecutive weights
// 4 j ... 4 j + 3 of each quarter. Quarters s and s + 2 share their low-nibble bytes ql[64 h + 32 s + l] (low
// nibble for s, high nibble for s + 2) and their high-bit byte qh[32 h + l] (bit pairs 2 s and 2 s + 4), so a lane
// reads 4 + 4 bytes and two scales per row and block, and the 16-bit activations once for both rows.
kernel void matvec_q6_k_f32(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                            device float* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = (group * SIMDS_PER_GROUP + sg) * 2;
    if (row0 >= rows) { return; }
    uint blocks = cols / Q6_BLOCK;
    ulong row_bytes = ulong(blocks) * Q6_BYTES;
    uint g = lane >> 3, j = lane & 7;
    uint h = g >> 1, s = g & 1;
    uint l0 = j * 4;
    device const uchar* base0 = w + ulong(row0) * row_bytes;
    device const uchar* base1 = w + ulong(min(row0 + 1, rows - 1)) * row_bytes;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        device const half* xb = x + b * Q6_BLOCK + h * 128 + l0;
        float xa[4], xc[4];                                   // quarters s and s + 2
        for (uint i = 0; i < 4; i++) { xa[i] = float(xb[s * 32 + i]); xc[i] = float(xb[(s + 2) * 32 + i]); }
        for (uint r = 0; r < 2; r++) {
            device const uchar* blk = (r == 0 ? base0 : base1) + b * Q6_BYTES;
            device const ushort* qlp = (device const ushort*)(blk + 64 * h + 32 * s + l0);
            device const ushort* qhp = (device const ushort*)(blk + 128 + 32 * h + l0);
            ushort l01 = qlp[0], l23 = qlp[1], h01 = qhp[0], h23 = qhp[1];
            uint lo4 = uint(l01) | (uint(l23) << 16), hi4 = uint(h01) | (uint(h23) << 16);   // four bytes each
            float da = 0.0f, dc = 0.0f;
            for (uint i = 0; i < 4; i++) {
                uint lb = (lo4 >> (8 * i)) & 0xff, hb = (hi4 >> (8 * i)) & 0xff;
                int qa = int(lb & 15) | (int((hb >> (2 * s)) & 3) << 4);
                int qc = int(lb >> 4) | (int((hb >> (2 * (s + 2))) & 3) << 4);
                da += float(qa - 32) * xa[i];
                dc += float(qc - 32) * xc[i];
            }
            float sca = float(as_type<char>(blk[192 + 8 * h + (l0 >> 4) + 2 * s]));
            float scc = float(as_type<char>(blk[192 + 8 * h + (l0 >> 4) + 2 * (s + 2)]));
            float d = float(*(device const half*)(blk + 208));
            float v = d * (sca * da + scc * dc);
            if (r == 0) { sum0 += v; } else { sum1 += v; }
        }
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0) { y[row0] = sum0; if (row0 + 1 < rows) { y[row0 + 1] = sum1; } }
}

// ---- matrix-matrix products on the GPU's 8 by 8 matrix units (simdgroup_matrix) --------------------------------------
//
// The prompt pass's products (Spec §5.1; alpha.4 Phase 27). A threadgroup of 4 SIMD groups computes a tile of 64
// weight rows by 32 tokens, stepping through the columns one Q4_0 block (32 columns) at a time: the block's weights
// are dequantized to 16-bit floats (scale included) in threadgroup memory, the block's activations are copied beside
// them, and each SIMD group multiplies its 32 rows by 16 tokens in 8 by 8 pieces with 32-bit accumulation. The order
// of additions is the hardware's and the tile loop's, the same on every run (no atomics, S-6); it is not the order of
// the decode kernels, and the weights are held at 16-bit precision in the tile, so a result differs from the exact
// product by about 2^-11 of the size of its terms (S-17 judges the effect on the model).
constant uint MM_LD = 40;   // threadgroup row stride in halves: 32 columns and 8 of padding

// Thread `tid` stages half a block (16 weights) of row `tid / 2` of the tile: `blk` is the row's first block, null-safe
// by `valid` (a row past the matrix is zeros).
inline void mm_stage_weights(threadgroup half* sw, uint tid, device const uchar* row, bool valid, uint b) {
    uint r = tid >> 1, h = tid & 1;
    threadgroup half* dst = sw + r * MM_LD + h * 8;
    if (valid) {
        device const uchar* blk = row + b * Q4_BYTES;
        float d = float(*(device const half*)blk);
        device const uchar* qs = blk + 2 + h * 8;
        for (uint j = 0; j < 8; j++) {
            uchar q = qs[j];
            dst[j] = half(float(int(q & 15) - 8) * d);
            dst[16 + j] = half(float(int(q >> 4) - 8) * d);
        }
    } else {
        for (uint j = 0; j < 8; j++) { dst[j] = half(0.0f); dst[16 + j] = half(0.0f); }
    }
}

// Thread `tid` stages 8 activations of token `tid / 4` of the tile (a row of 16-bit values, `row` its first column).
inline void mm_stage_activations(threadgroup half* sx, uint tid, device const half* row, bool valid, uint b) {
    uint t = tid >> 2, part = tid & 3;
    threadgroup half4* dst = (threadgroup half4*)(sx + t * MM_LD + part * 8);
    if (valid) {
        device const half4* src = (device const half4*)(row + b * Q4_BLOCK + part * 8);
        dst[0] = src[0]; dst[1] = src[1];
    } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
    }
}

// One block's products: SIMD group `sg` owns rows (sg & 1) * 32 ... + 31 and tokens (sg >> 1) * 16 ... + 15 of the tile.
inline void mm_multiply(threadgroup const half* sw, threadgroup const half* sx, uint sg, thread simdgroup_float8x8 (&acc)[4][2]) {
    uint rbase = (sg & 1) * 32, tbase = (sg >> 1) * 16;
    for (uint kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a[2], bw[4];
        for (uint j = 0; j < 2; j++) { simdgroup_load(a[j], sx + (tbase + 8 * j) * MM_LD + kk, MM_LD); }
        for (uint i = 0; i < 4; i++) { simdgroup_load(bw[i], sw + (rbase + 8 * i) * MM_LD + kk, MM_LD, ulong2(0, 0), true); }
        for (uint i = 0; i < 4; i++) { for (uint j = 0; j < 2; j++) { simdgroup_multiply_accumulate(acc[i][j], a[j], bw[i], acc[i][j]); } }
    }
}

// The accumulators into threadgroup memory as ot[token][row] (32 by 64, 32-bit), for the kernel to carry out.
inline void mm_store(threadgroup float* ot, uint sg, thread simdgroup_float8x8 (&acc)[4][2]) {
    uint rbase = (sg & 1) * 32, tbase = (sg >> 1) * 16;
    for (uint i = 0; i < 4; i++) { for (uint j = 0; j < 2; j++) { simdgroup_store(acc[i][j], ot + (tbase + 8 * j) * 64 + rbase + 8 * i, 64); } }
}

inline void mm_zero(thread simdgroup_float8x8 (&acc)[4][2]) {
    for (uint i = 0; i < 4; i++) { for (uint j = 0; j < 2; j++) { acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); } }
}

// Y[n, rows] = X[n, cols] W^T, W a Q4_0 matrix [rows, cols] (cols a multiple of 32), X and Y 16-bit. The tiles are
// numbered with the token tiles varying fastest, so the threadgroups that run together share their weight rows.
kernel void mm_q4_0_f16(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                        device half* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                        constant uint& cols [[buffer(4)]], constant uint& n [[buffer(5)]],
                        uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sw[64 * MM_LD];
    threadgroup half sx[32 * MM_LD];
    threadgroup float ot[32 * 64];
    uint tok_tiles = (n + 31) / 32;
    uint row0 = (group / tok_tiles) * 64, tok0 = (group % tok_tiles) * 32;
    uint blocks = cols / Q4_BLOCK;
    uint wrow = row0 + (tid >> 1), xtok = tok0 + (tid >> 2);
    bool wvalid = wrow < rows, xvalid = xtok < n;
    device const uchar* wp = w + ulong(wrow) * blocks * Q4_BYTES;
    device const half* xp = x + ulong(xtok) * cols;
    simdgroup_float8x8 acc[4][2];
    mm_zero(acc);
    for (uint b = 0; b < blocks; b++) {
        mm_stage_weights(sw, tid, wp, wvalid, b);
        mm_stage_activations(sx, tid, xp, xvalid, b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_multiply(sw, sx, sg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mm_store(ot, sg, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 32 * 64; e += 128) {
        uint t = e >> 6, r = e & 63;
        if (tok0 + t < n && row0 + r < rows) { y[ulong(tok0 + t) * rows + row0 + r] = half(ot[e]); }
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

// The gate and up products by expert, on the matrix units. A threadgroup is one (expert, 32 rows of the gate and the
// same 32 of the up, tile of 32 of the expert's tokens): the tile's 64 weight rows are those 32 gate rows then those 32
// up rows, so it is the dense product with the gathered tokens, and the activation gelu(gate) * up is made from the
// two halves. A tile past the expert's token count ends at once. act[pair, row] with pair = token * k + slot.
kernel void experts_gate_up_mma_f16(device const uchar* w [[buffer(0)]], device const uint* count [[buffer(1)]],
                                    device const uint* list [[buffer(2)]], device const half* x [[buffer(3)]],
                                    device half* act [[buffer(4)]], constant uint& hidden [[buffer(5)]],
                                    constant uint& moe [[buffer(6)]], constant uint& k [[buffer(7)]],
                                    constant uint& n [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sw[64 * MM_LD];
    threadgroup half sx[32 * MM_LD];
    threadgroup float ot[32 * 64];
    uint tok_tiles = (n + 31) / 32, row_tiles = (moe + 31) / 32;
    uint tt = group % tok_tiles, rest = group / tok_tiles;
    uint r0 = (rest % row_tiles) * 32, e = rest / row_tiles;
    uint cnt = count[e];
    if (tt * 32 >= cnt) { return; }
    uint blocks = hidden / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    device const uchar* base = w + ulong(e) * 2 * moe * row_bytes;
    uint lr = tid >> 1;   // the tile row this thread stages: 0...31 gate, 32...63 up
    uint wrow = r0 + (lr & 31);
    bool wvalid = wrow < moe;
    device const uchar* wp = base + ulong((lr >> 5) * moe + wrow) * row_bytes;
    uint slot = tt * 32 + (tid >> 2);
    bool xvalid = slot < cnt;
    device const half* xp = x + ulong(xvalid ? list[ulong(e) * n + slot] / k : 0) * hidden;
    simdgroup_float8x8 acc[4][2];
    mm_zero(acc);
    for (uint b = 0; b < blocks; b++) {
        mm_stage_weights(sw, tid, wp, wvalid, b);
        mm_stage_activations(sx, tid, xp, xvalid, b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_multiply(sw, sx, sg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mm_store(ot, sg, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) {
        uint t = i >> 5, r = i & 31;
        uint s = tt * 32 + t;
        if (s < cnt && r0 + r < moe) {
            uint idx = list[ulong(e) * n + s];
            act[ulong(idx) * moe + r0 + r] = half(gelu_tanh(ot[t * 64 + r]) * ot[t * 64 + 32 + r]);
        }
    }
}

// The down products by expert, on the matrix units: (expert, 64 rows, tile of 32 of the expert's tokens).
// dout[pair, i] = (down_e act[pair])[i] in 32 bits.
kernel void experts_down_mma_f16(device const uchar* w [[buffer(0)]], device const uint* count [[buffer(1)]],
                                 device const uint* list [[buffer(2)]], device const half* act [[buffer(3)]],
                                 device float* dout [[buffer(4)]], constant uint& hidden [[buffer(5)]],
                                 constant uint& moe [[buffer(6)]], constant uint& n [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sw[64 * MM_LD];
    threadgroup half sx[32 * MM_LD];
    threadgroup float ot[32 * 64];
    uint tok_tiles = (n + 31) / 32, row_tiles = (hidden + 63) / 64;
    uint tt = group % tok_tiles, rest = group / tok_tiles;
    uint r0 = (rest % row_tiles) * 64, e = rest / row_tiles;
    uint cnt = count[e];
    if (tt * 32 >= cnt) { return; }
    uint blocks = moe / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    uint wrow = r0 + (tid >> 1);
    bool wvalid = wrow < hidden;
    device const uchar* wp = w + (ulong(e) * hidden + wrow) * row_bytes;
    uint slot = tt * 32 + (tid >> 2);
    bool xvalid = slot < cnt;
    device const half* xp = act + ulong(xvalid ? list[ulong(e) * n + slot] : 0) * moe;
    simdgroup_float8x8 acc[4][2];
    mm_zero(acc);
    for (uint b = 0; b < blocks; b++) {
        mm_stage_weights(sw, tid, wp, wvalid, b);
        mm_stage_activations(sx, tid, xp, xvalid, b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_multiply(sw, sx, sg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mm_store(ot, sg, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 64; i += 128) {
        uint t = i >> 6, r = i & 63;
        uint s = tt * 32 + t;
        if (s < cnt && r0 + r < hidden) { dout[ulong(list[ulong(e) * n + s]) * hidden + r0 + r] = ot[i]; }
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

// Decode attention for one query token, in two kernels (flash-decoding). The positions the query may see are cut into
// `splits` stretches; the partial kernel handles one (head, stretch) per threadgroup of 128 threads, 128 positions at
// a time: thread t takes position base + t, scores it against the query (kept in threadgroup memory) reading its own
// key row with 8-byte loads, the block's probabilities go to threadgroup memory, and thread t takes dimensions
// t, t + 128, ... of the weighted sum of the values. The running maximum, sum and accumulators are kept online across
// the blocks. It writes (accumulators[head_dim], max, sum) for its stretch. The merge kernel combines a head's
// stretches in order. Every order is fixed, so a run is repeatable (S-6). head_dim is a multiple of 4 and at most 512.
constant uint ATTN_THREADS = 128;
constant uint ATTENTION_MERGE_MAX_SPLITS = 64;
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

// Decode attention with one SIMD group per (head, stretch of the keys): lane l takes dimensions l, l + 32, ... of the
// query, the keys and the values, a key's score is a `simd_sum`, and the online softmax runs key by key over the
// stretch. Four SIMD groups to a threadgroup. A short stretch (16 keys or so) keeps every group's chain short, so a
// context of a thousand positions fills the GPU; the merge kernel combines the stretches in order. Partial results
// are (accumulators[head_dim], maximum, sum) as for attention_decode_partial_f16. head_dim is a multiple of 32, at
// most 512.
template <uint PER_LANE>
inline void attention_decode_simd(device const half* q, device const half* kc, device const half* vc, device float* partial,
                                  uint heads, uint kv_heads, uint position, uint window, uint capacity, uint splits,
                                  uint group, uint sg, uint lane) {
    constexpr uint head_dim = PER_LANE * 32;
    uint item = group * 4 + sg;
    if (item >= heads * splits) { return; }
    uint head = item / splits, split = item % splits;
    uint kvh = head / (heads / kv_heads);
    uint first = (window > 0 && position + 1 > window) ? position + 1 - window : 0;
    uint seen = position + 1 - first;
    uint per_split = (seen + splits - 1) / splits;
    uint lo = min(first + split * per_split, position + 1);
    uint hi = min(lo + per_split, position + 1);
    constexpr uint per_lane = PER_LANE;            // lane l owns dimensions l * per_lane ... + per_lane - 1
    uint dim0 = lane * per_lane;
    float qv[PER_LANE], acc[PER_LANE];
    for (uint m = 0; m < per_lane; m++) { qv[m] = float(q[head * head_dim + dim0 + m]); acc[m] = 0.0f; }
    float run_max = -INFINITY, run_sum = 0.0f;
    for (uint base = lo; base < hi; base += 4) {
        // the keys and values of up to four positions, all their loads in flight together (a position past the stretch
        // repeats the last one and counts for nothing)
        half kr[4][PER_LANE], vr[4][PER_LANE];
        for (uint j = 0; j < 4; j++) {
            uint p = min(base + j, hi - 1);
            ulong at = (ulong(p % capacity) * kv_heads + kvh) * head_dim + dim0;
            for (uint m = 0; m < per_lane; m++) { kr[j][m] = kc[at + m]; vr[j][m] = vc[at + m]; }
        }
        float score[4];
        for (uint j = 0; j < 4; j++) {
            float dot = 0.0f;
            for (uint m = 0; m < per_lane; m++) { dot += qv[m] * float(kr[j][m]); }
            score[j] = dot;
        }
        float block_max = -INFINITY;
        for (uint j = 0; j < 4; j++) {
            score[j] = simd_sum(score[j]);
            if (base + j >= hi) { score[j] = -INFINITY; }
            block_max = max(block_max, score[j]);
        }
        float new_max = max(run_max, block_max);
        float alpha = precise::exp(run_max - new_max);
        float prob[4];
        float psum = 0.0f;
        for (uint j = 0; j < 4; j++) { prob[j] = (score[j] == -INFINITY) ? 0.0f : precise::exp(score[j] - new_max); psum += prob[j]; }
        run_sum = run_sum * alpha + psum;
        for (uint m = 0; m < per_lane; m++) { acc[m] *= alpha; }
        for (uint j = 0; j < 4; j++) {
            for (uint m = 0; m < per_lane; m++) { acc[m] += prob[j] * float(vr[j][m]); }
        }
        run_max = new_max;
    }
    device float* out = partial + ulong(item) * (head_dim + 2);
    for (uint m = 0; m < per_lane; m++) { out[dim0 + m] = acc[m]; }
    if (lane == 0) { out[head_dim] = run_max; out[head_dim + 1] = run_sum; }
}

#define ATTENTION_DECODE_KERNEL(D) \
kernel void attention_decode_simd_##D##_f16(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]], \
                                            device const half* vc [[buffer(2)]], device float* partial [[buffer(3)]], \
                                            constant uint& heads [[buffer(4)]], constant uint& kv_heads [[buffer(5)]], \
                                            constant uint& head_dim [[buffer(6)]], constant uint& position [[buffer(7)]], \
                                            constant uint& window [[buffer(8)]], constant uint& capacity [[buffer(9)]], \
                                            constant uint& splits [[buffer(10)]], uint group [[threadgroup_position_in_grid]], \
                                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    attention_decode_simd<D / 32>(q, kc, vc, partial, heads, kv_heads, position, window, capacity, splits, group, sg, lane); \
}
ATTENTION_DECODE_KERNEL(64)
ATTENTION_DECODE_KERNEL(128)
ATTENTION_DECODE_KERNEL(256)
ATTENTION_DECODE_KERNEL(512)

// Combine a head's stretches in order: out = sum_s exp(m_s - M) acc_s / sum_s exp(m_s - M) l_s.
kernel void attention_decode_merge_f16(device const float* partial [[buffer(0)]], device half* out [[buffer(1)]],
                                       constant uint& head_dim [[buffer(2)]], constant uint& splits [[buffer(3)]],
                                       uint head [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float weight[ATTENTION_MERGE_MAX_SPLITS];
    threadgroup float total_shared;
    device const float* base = partial + ulong(head) * splits * (head_dim + 2);
    // the stretches' maxima and sums are read by the first `splits` threads (one each), the maximum and the total
    // are then taken by one thread in index order
    threadgroup float maxima[ATTENTION_MERGE_MAX_SPLITS];
    threadgroup float sums[ATTENTION_MERGE_MAX_SPLITS];
    if (tid < splits) { maxima[tid] = base[tid * (head_dim + 2) + head_dim]; sums[tid] = base[tid * (head_dim + 2) + head_dim + 1]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float top = -INFINITY;
        for (uint s = 0; s < splits; s++) { top = max(top, maxima[s]); }
        float total = 0.0f;
        for (uint s = 0; s < splits; s++) { weight[s] = precise::exp(maxima[s] - top); total += weight[s] * sums[s]; }
        total_shared = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = total_shared;
    for (uint d = tid; d < head_dim; d += ATTN_THREADS) {
        float a = 0.0f;
        uint s = 0;
        for (; s + 4 <= splits; s += 4) {          // four loads in flight at a time
            float v0 = base[s * (head_dim + 2) + d], v1 = base[(s + 1) * (head_dim + 2) + d];
            float v2 = base[(s + 2) * (head_dim + 2) + d], v3 = base[(s + 3) * (head_dim + 2) + d];
            a += weight[s] * v0 + weight[s + 1] * v1 + weight[s + 2] * v2 + weight[s + 3] * v3;
        }
        for (; s < splits; s++) { a += weight[s] * base[s * (head_dim + 2) + d]; }
        out[head * head_dim + d] = half(a / total);
    }
}

// Attention for a chunk of queries at positions start ... start + n - 1 (q and out are [n, heads, head_dim]), flash
// style, on the matrix units. A threadgroup of 4 SIMD groups takes one head and 32 queries, 8 to a SIMD group. The
// keys and values are staged 16 positions at a time in threadgroup memory (from the ring: position p lives in slot
// p % capacity), shared by the four. S = Q K^T is 8 by 16 per SIMD group, accumulated in 32 bits over the head
// dimension; the online softmax (scale 1.0, causal, and a sliding layer's window) keeps a running maximum and sum per
// query, and O = diag(alpha) O + P V is accumulated in 32-bit fragments, the rescale by alpha done as a product with
// a diagonal matrix. P is rounded to 16 bits for the product with V (its sum is not). The order of the key tiles
// begins at the first position the threadgroup's queries can see, so a chunking of the prompt changes the order of
// additions slightly; a run repeats bit for bit (S-6). The cache already holds the chunk's own keys and values.
template <uint D>
inline void attention_prompt_mma(device const half* q, device const half* kc, device const half* vc, device half* out,
                                 uint heads, uint kv_heads, uint start, uint window, uint capacity, uint n,
                                 uint group, uint tid, uint sg, uint lane, threadgroup half* kv, threadgroup float* ss,
                                 threadgroup half* pp, threadgroup float* dg, threadgroup float* sc) {
    constexpr uint LD = D + 8;
    uint tiles = (n + 31) / 32;
    uint qt = group % tiles, head = group / tiles;
    uint kvh = head / (heads / kv_heads);
    uint qbase = qt * 32;
    ulong hstride = ulong(heads) * D;
    uint kmax = start + min(n - 1, qbase + 31);
    uint kmin = (window > 0 && start + qbase + 1 > window) ? start + qbase + 1 - window : 0;
    uint qs0 = qbase + sg * 8;
    uint r = lane >> 2, c4 = lane & 3;
    uint qi = qs0 + r;
    bool qvalid = qi < n;
    uint pos = start + qi;
    uint lo = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    float run_max = -INFINITY, run_sum = 0.0f;
    threadgroup float* dgs = dg + sg * 64;
    threadgroup float* sss = ss + sg * 128;
    threadgroup half* pps = pp + sg * 128;
    threadgroup float* scs = sc + sg * 64;
    for (uint i = lane; i < 64; i += 32) { dgs[i] = 0.0f; }
    simdgroup_float8x8 o[D / 8];
    for (uint j = 0; j < D / 8; j++) { o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
    device const half* qp = q + ulong(qs0) * hstride + ulong(head) * D;
    for (uint p0 = kmin & ~15u; p0 <= kmax; p0 += 16) {
        // the keys of positions p0 ... p0 + 15 (zeros outside what the threadgroup may see)
        for (uint e = tid; e < 16 * (D / 4); e += 128) {
            uint key = e / (D / 4), d4 = e % (D / 4);
            uint p = p0 + key;
            half4 v = half4(0.0h);
            if (p >= kmin && p <= kmax) { v = *(device const half4*)(kc + (ulong(p % capacity) * kv_heads + kvh) * D + d4 * 4); }
            *(threadgroup half4*)(kv + key * LD + d4 * 4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0;
        for (uint d = 0; d < D; d += 8) {
            simdgroup_half8x8 a, b0, b1;
            simdgroup_load(a, qp + d, hstride);
            simdgroup_load(b0, kv + d, LD, ulong2(0, 0), true);
            simdgroup_load(b1, kv + 8 * LD + d, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, a, b0, s0);
            simdgroup_multiply_accumulate(s1, a, b1, s1);
        }
        simdgroup_store(s0, sss, 16);
        simdgroup_store(s1, sss + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // the softmax: this lane takes keys c4 * 4 ... + 3 of query row r
        float sv[4];
        float m_tile = -INFINITY;
        for (uint i = 0; i < 4; i++) {
            uint p = p0 + c4 * 4 + i;
            bool visible = qvalid && p <= pos && p >= lo;
            sv[i] = visible ? sss[r * 16 + c4 * 4 + i] : -INFINITY;
            m_tile = max(m_tile, sv[i]);
        }
        m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1));
        m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2));
        float new_max = max(run_max, m_tile);
        float alpha = (new_max == -INFINITY) ? 1.0f : precise::exp(run_max - new_max);
        float psum = 0.0f;
        for (uint i = 0; i < 4; i++) {
            float pr = (sv[i] == -INFINITY) ? 0.0f : precise::exp(sv[i] - new_max);
            psum += pr;
            pps[r * 16 + c4 * 4 + i] = half(pr);
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 2);
        run_sum = run_sum * alpha + psum;
        run_max = new_max;
        if (c4 == 0) { dgs[r * 9] = alpha; }
        // everyone is done with the keys: stage the values in their place
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < 16 * (D / 4); e += 128) {
            uint key = e / (D / 4), d4 = e % (D / 4);
            uint p = p0 + key;
            half4 v = half4(0.0h);
            if (p >= kmin && p <= kmax) { v = *(device const half4*)(vc + (ulong(p % capacity) * kv_heads + kvh) * D + d4 * 4); }
            *(threadgroup half4*)(kv + key * LD + d4 * 4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 diag;
        simdgroup_half8x8 pa0, pa1;
        simdgroup_load(diag, dgs, 8);
        simdgroup_load(pa0, pps, 16);
        simdgroup_load(pa1, pps + 8, 16);
        for (uint j = 0; j < D / 8; j++) {
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, kv + 8 * j, LD);
            simdgroup_load(v1, kv + 8 * LD + 8 * j, LD);
            simdgroup_float8x8 t = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(t, diag, o[j], t);
            simdgroup_multiply_accumulate(t, pa0, v0, t);
            simdgroup_multiply_accumulate(o[j], pa1, v1, t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // O / sum: a query that saw no key (a row past the chunk) is zero
    if (c4 == 0) { dgs[r * 9] = run_sum > 0.0f ? 1.0f / run_sum : 0.0f; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 norm;
    simdgroup_load(norm, dgs, 8);
    for (uint j = 0; j < D / 8; j++) {
        simdgroup_float8x8 res = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(res, norm, o[j], res);
        simdgroup_store(res, scs, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane * 2; e < lane * 2 + 2; e++) {
            uint rr = e >> 3, cc = e & 7;
            if (qs0 + rr < n) { out[ulong(qs0 + rr) * hstride + ulong(head) * D + 8 * j + cc] = half(scs[e]); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ATTENTION_PROMPT_KERNEL(D) \
kernel void attention_prompt_mma_##D##_f16(device const half* q [[buffer(0)]], device const half* kc [[buffer(1)]], \
                                           device const half* vc [[buffer(2)]], device half* out [[buffer(3)]], \
                                           constant uint& heads [[buffer(4)]], constant uint& kv_heads [[buffer(5)]], \
                                           constant uint& head_dim [[buffer(6)]], constant uint& start [[buffer(7)]], \
                                           constant uint& window [[buffer(8)]], constant uint& capacity [[buffer(9)]], \
                                           constant uint& n [[buffer(10)]], uint group [[threadgroup_position_in_grid]], \
                                           uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
                                           uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half kv[16 * (ATTN_MAX_DIMS + 8)]; \
    threadgroup float ss[4 * 128]; \
    threadgroup half pp[4 * 128]; \
    threadgroup float dg[4 * 64]; \
    threadgroup float sc[4 * 64]; \
    attention_prompt_mma<D>(q, kc, vc, out, heads, kv_heads, start, window, capacity, n, group, tid, sg, lane, kv, ss, pp, dg, sc); \
}
ATTENTION_PROMPT_KERNEL(64)
ATTENTION_PROMPT_KERNEL(128)
ATTENTION_PROMPT_KERNEL(256)
ATTENTION_PROMPT_KERNEL(512)

// ---- decode kernels (alpha.4 Phase 28) -------------------------------------------------------------------------------
//
// A decode step is one token through ~12 launches a layer instead of ~30: the kernels below fuse the norms, the
// residual adds, the RoPE and the cache writes with the products around them (Spec §5.1). The values that used to be
// stored as 16-bit floats between two launches are still rounded to 16 bits where they were, so the numbers stay
// those of an unfused step to within the order of additions; the order itself is free (S-6 asks only that a run
// repeats). A threadgroup is 4 SIMD groups (128 threads), or 256 threads for the one-group kernels.
constant uint DEC_MAX_COLS = 4096;
constant uint DEC_ONE_THREADS = 1024;   // the kernels that run as one threadgroup use the most threads there are
constant uint DEC_MAX_HIDDEN = 3072;   // the layer-end kernel holds two vectors of the hidden size
constant uint DEC_ROWS = 16;          // rows of a matrix-vector product per threadgroup: 4 SIMD groups of 4 rows

// A sum over a threadgroup, in a fixed order; every thread of the group must call it.
inline float tg_sum(float v, threadgroup float* part, uint sg, uint lane, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) { part[sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < nsg; i++) { t += part[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// Four rows of a Q4_0 matrix times a vector held in threadgroup memory (cols a multiple of 32), for one SIMD group.
// Lane l reads half a block (8 bytes, 16 weights) of block l / 2, l / 2 + 16, ...: the 16 activations it needs stay
// in registers for the four rows. Rows past `rows` repeat the last one and the caller does not store them.
inline void mv_q4_rows4(device const uchar* w, uint row0, uint rows, uint cols, threadgroup const float* xs, uint lane, thread float* out) {
    uint blocks = cols / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    uint il = lane & 1, ix = lane >> 1;
    device const uchar* base[4];
    for (uint r = 0; r < 4; r++) { base[r] = w + ulong(min(row0 + r, rows - 1)) * row_bytes; out[r] = 0.0f; }
    for (uint b = ix; b < blocks; b += 16) {
        float xl[8], xh[8];
        threadgroup const float* xb = xs + b * Q4_BLOCK + il * 8;
        for (uint j = 0; j < 8; j++) { xl[j] = xb[j]; xh[j] = xb[16 + j]; }
        for (uint r = 0; r < 4; r++) {
            device const uchar* blk = base[r] + b * Q4_BYTES;
            float d = float(*(device const half*)blk);
            device const ushort* qs = (device const ushort*)(blk + 2 + il * 8);
            float acc = 0.0f;
            for (uint k = 0; k < 4; k++) {
                ushort q = qs[k];
                acc += xl[2 * k] * float(int(q & 15) - 8) + xl[2 * k + 1] * float(int((q >> 8) & 15) - 8)
                     + xh[2 * k] * float(int((q >> 4) & 15) - 8) + xh[2 * k + 1] * float(int((q >> 12) & 15) - 8);
            }
            out[r] += d * acc;
        }
    }
    for (uint r = 0; r < 4; r++) { out[r] = simd_sum(out[r]); }
}

// The same with the vector read straight from device memory as 16-bit values (for a vector too long to stage).
inline void mv_q4_rows4_device(device const uchar* w, uint row0, uint rows, uint cols, device const half* x, uint lane, thread float* out) {
    uint blocks = cols / Q4_BLOCK;
    ulong row_bytes = ulong(blocks) * Q4_BYTES;
    uint il = lane & 1, ix = lane >> 1;
    device const uchar* base[4];
    for (uint r = 0; r < 4; r++) { base[r] = w + ulong(min(row0 + r, rows - 1)) * row_bytes; out[r] = 0.0f; }
    for (uint b = ix; b < blocks; b += 16) {
        float xl[8], xh[8];
        device const half* xb = x + b * Q4_BLOCK + il * 8;
        for (uint j = 0; j < 8; j++) { xl[j] = float(xb[j]); xh[j] = float(xb[16 + j]); }
        for (uint r = 0; r < 4; r++) {
            device const uchar* blk = base[r] + b * Q4_BYTES;
            float d = float(*(device const half*)blk);
            device const ushort* qs = (device const ushort*)(blk + 2 + il * 8);
            float acc = 0.0f;
            for (uint k = 0; k < 4; k++) {
                ushort q = qs[k];
                acc += xl[2 * k] * float(int(q & 15) - 8) + xl[2 * k + 1] * float(int((q >> 8) & 15) - 8)
                     + xh[2 * k] * float(int((q >> 4) & 15) - 8) + xh[2 * k + 1] * float(int((q >> 12) & 15) - 8);
            }
            out[r] += d * acc;
        }
    }
    for (uint r = 0; r < 4; r++) { out[r] = simd_sum(out[r]); }
}

// y = W x (16-bit in, 16-bit out), W a Q4_0 matrix [rows, cols]: four SIMD groups of four rows each to a threadgroup;
// the vector (up to 8,192 long for a global layer's attention output) is read from device memory.
kernel void decode_mv_q4_f16(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                             device half* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                             constant uint& cols [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = group * DEC_ROWS + sg * 4;
    if (row0 >= rows) { return; }
    float o[4];
    mv_q4_rows4_device(w, row0, rows, cols, x, lane, o);
    if (lane < 4 && row0 + lane < rows) { y[row0 + lane] = half(o[lane]); }
}

// The attention input of a layer: RMSNorm of the residual (times its weight, rounded to 16 bits as the separate norm
// stored it) and the query, key and value products in one launch. Groups 0... are the query rows, then the key rows,
// then (a sliding layer) the value rows; a global layer has no value matrix and its keys serve as values.
kernel void decode_qkv_f16(device const half* x [[buffer(0)]], device const float* nw [[buffer(1)]],
                           device const uchar* wq [[buffer(2)]], device const uchar* wk [[buffer(3)]],
                           device const uchar* wv [[buffer(4)]], device half* yq [[buffer(5)]],
                           device half* yk [[buffer(6)]], device half* yv [[buffer(7)]],
                           constant uint& rows_q [[buffer(8)]], constant uint& rows_kv [[buffer(9)]],
                           constant uint& cols [[buffer(10)]], constant float& eps [[buffer(11)]],
                           uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[DEC_MAX_COLS];
    threadgroup float part[4];
    // the norm's scale is a factor of every product, so it is applied to the results: the staged vector is x * weight
    float ss = 0.0f;
    for (uint i = tid; i < cols; i += 128) { float v = float(x[i]); xs[i] = v * nw[i]; ss += v * v; }
    ss = tg_sum(ss, part, sg, lane, 4);
    float rs = 1.0f / precise::sqrt(ss / float(cols) + eps);
    uint gq = (rows_q + DEC_ROWS - 1) / DEC_ROWS, gk = (rows_kv + DEC_ROWS - 1) / DEC_ROWS;
    device const uchar* w; device half* y; uint rows, g;
    if (group < gq) { w = wq; y = yq; rows = rows_q; g = group; }
    else if (group < gq + gk) { w = wk; y = yk; rows = rows_kv; g = group - gq; }
    else { w = wv; y = yv; rows = rows_kv; g = group - gq - gk; }
    uint row0 = g * DEC_ROWS + sg * 4;
    if (row0 >= rows) { return; }
    float o[4];
    mv_q4_rows4(w, row0, rows, cols, xs, lane, o);
    if (lane < 4 && row0 + lane < rows) { y[row0 + lane] = half(o[lane] * rs); }
}

// The per-head norms and RoPE of the query, key and value of one token, in one launch of one threadgroup per head:
// groups 0 ... heads - 1 are the query heads (norm with weight, RoPE, written to q), then the key heads (norm with
// weight, RoPE, written to the cache slot), then the value heads (norm without weight, written to the cache slot).
constant uint DEC_MAX_HEAD = 512;
kernel void decode_qk_rope_f16(device const half* q_raw [[buffer(0)]], device const half* k_raw [[buffer(1)]],
                               device const half* v_src [[buffer(2)]], device const float* q_w [[buffer(3)]],
                               device const float* k_w [[buffer(4)]], device const float* inv_freq [[buffer(5)]],
                               device half* q_out [[buffer(6)]], device half* k_slot [[buffer(7)]],
                               device half* v_slot [[buffer(8)]], constant uint& heads [[buffer(9)]],
                               constant uint& kv_heads [[buffer(10)]], constant uint& hd [[buffer(11)]],
                               constant uint& position [[buffer(12)]], constant float& eps [[buffer(13)]],
                               uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[DEC_MAX_HEAD];
    threadgroup float part[4];
    device const half* src; device const float* nw; device half* dst; bool rotate;
    if (group < heads) { src = q_raw + group * hd; nw = q_w; dst = q_out + group * hd; rotate = true; }
    else if (group < heads + kv_heads) { uint h = group - heads; src = k_raw + h * hd; nw = k_w; dst = k_slot + h * hd; rotate = true; }
    else { uint h = group - heads - kv_heads; src = v_src + h * hd; nw = nullptr; dst = v_slot + h * hd; rotate = false; }
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 128) { float v = float(src[i]); xs[i] = v; ss += v * v; }
    ss = tg_sum(ss, part, sg, lane, 4);
    float rs = 1.0f / precise::sqrt(ss / float(hd) + eps);
    for (uint i = tid; i < hd; i += 128) {
        float v = xs[i] * rs;
        xs[i] = float(half(nw != nullptr ? v * nw[i] : v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!rotate) {
        for (uint i = tid; i < hd; i += 128) { dst[i] = half(xs[i]); }
        return;
    }
    uint half_dim = hd / 2;
    for (uint i = tid; i < half_dim; i += 128) {
        float angle = float(position) * inv_freq[i];
        float c = precise::cos(angle), s = precise::sin(angle);
        float x0 = xs[i], x1 = xs[i + half_dim];
        dst[i] = half(x0 * c - x1 * s);
        dst[i + half_dim] = half(x1 * c + x0 * s);
    }
}

// After the attention's output product, in one threadgroup of 1,024 threads: the post-attention norm, the residual, and
// the three norms of the residual that the dense path, the experts and the router each start with.
//   h1 = x + norm(o) * w_pa;  n2 = norm(h1) * w_ffn;  n3 = norm(h1) * w_pre2;  router_x = norm(h1) * scale / sqrt(n)
kernel void decode_post_attention_f16(device const half* o [[buffer(0)]], device const half* x [[buffer(1)]],
                                      device const float* w_pa [[buffer(2)]], device const float* w_ffn [[buffer(3)]],
                                      device const float* w_pre2 [[buffer(4)]], device const float* router_scale [[buffer(5)]],
                                      device half* h1_out [[buffer(6)]], device half* n2_out [[buffer(7)]],
                                      device half* n3_out [[buffer(8)]], device float* router_x [[buffer(9)]],
                                      constant uint& n [[buffer(10)]], constant float& eps [[buffer(11)]],
                                      uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float hs[DEC_MAX_COLS];
    threadgroup float part[DEC_ONE_THREADS / 32];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += DEC_ONE_THREADS) { float v = float(o[i]); hs[i] = v; ss += v * v; }
    ss = tg_sum(ss, part, sg, lane, DEC_ONE_THREADS / 32);
    float rs = 1.0f / precise::sqrt(ss / float(n) + eps);
    ss = 0.0f;
    for (uint i = tid; i < n; i += DEC_ONE_THREADS) {
        float po = float(half(hs[i] * rs * w_pa[i]));
        float h = float(half(float(x[i]) + po));
        hs[i] = h;
        h1_out[i] = half(h);
        ss += h * h;
    }
    ss = tg_sum(ss, part, sg, lane, DEC_ONE_THREADS / 32);
    rs = 1.0f / precise::sqrt(ss / float(n) + eps);
    float root = 1.0f / precise::sqrt(float(n));
    for (uint i = tid; i < n; i += DEC_ONE_THREADS) {
        float v = hs[i] * rs;
        n2_out[i] = half(v * w_ffn[i]);
        n3_out[i] = half(v * w_pre2[i]);
        router_x[i] = v * router_scale[i] * root;
    }
}

// The end of a layer, in one threadgroup of 1,024 threads:
//   out = (h1 + norm(norm(down) * w1 + norm(experts) * w2) * w3) * layer_scale
kernel void decode_layer_end_f16(device const half* down [[buffer(0)]], device const half* experts [[buffer(1)]],
                                 device const half* h1 [[buffer(2)]], device const float* w1 [[buffer(3)]],
                                 device const float* w2 [[buffer(4)]], device const float* w3 [[buffer(5)]],
                                 device const float* layer_scale [[buffer(6)]], device half* out [[buffer(7)]],
                                 constant uint& n [[buffer(8)]], constant float& eps [[buffer(9)]],
                                 uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a[DEC_MAX_HIDDEN];
    threadgroup float b[DEC_MAX_HIDDEN];
    threadgroup float part[DEC_ONE_THREADS / 32];
    float sa = 0.0f, sb = 0.0f;
    for (uint i = tid; i < n; i += DEC_ONE_THREADS) { float u = float(down[i]), v = float(experts[i]); a[i] = u; b[i] = v; sa += u * u; sb += v * v; }
    sa = tg_sum(sa, part, sg, lane, DEC_ONE_THREADS / 32);
    sb = tg_sum(sb, part, sg, lane, DEC_ONE_THREADS / 32);
    float ra = 1.0f / precise::sqrt(sa / float(n) + eps), rb = 1.0f / precise::sqrt(sb / float(n) + eps);
    float ss = 0.0f;
    for (uint i = tid; i < n; i += DEC_ONE_THREADS) {
        float d1 = float(half(a[i] * ra * w1[i])), e2 = float(half(b[i] * rb * w2[i]));
        float sum = float(half(d1 + e2));
        a[i] = sum;
        ss += sum * sum;
    }
    ss = tg_sum(ss, part, sg, lane, DEC_ONE_THREADS / 32);
    float rs = 1.0f / precise::sqrt(ss / float(n) + eps);
    float scale = layer_scale[0];
    for (uint i = tid; i < n; i += DEC_ONE_THREADS) {
        float s2 = float(half(a[i] * rs * w3[i]));
        out[i] = half((float(h1[i]) + s2) * scale);
    }
}

// The dense feed-forward's gate and up products with the GeGLU, and the router's logits, in one launch. Groups
// 0 ... dense_groups - 1: four SIMD groups of four rows of both matrices, act[r] = gelu(gate_r) * up_r, from the
// 16-bit input x. The other groups: one expert row of the router's 32-bit matrix per SIMD group (four to a threadgroup),
// the dot product with the 32-bit router input.
kernel void decode_dense_gate_up_router_f16(device const uchar* w_gate [[buffer(0)]], device const uchar* w_up [[buffer(1)]],
                                            device const half* x [[buffer(2)]], device half* act [[buffer(3)]],
                                            device const float* router_x [[buffer(4)]], device const float* router_w [[buffer(5)]],
                                            device float* logits [[buffer(6)]], constant uint& rows [[buffer(7)]],
                                            constant uint& cols [[buffer(8)]], constant uint& experts [[buffer(9)]],
                                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint dense_groups = (rows + DEC_ROWS - 1) / DEC_ROWS;
    if (group >= dense_groups) {
        uint e = (group - dense_groups) * 4 + sg;
        if (e >= experts) { return; }
        device const float4* row = (device const float4*)(router_w + ulong(e) * cols);
        device const float4* xv = (device const float4*)router_x;
        float acc = 0.0f;
        for (uint i = lane; i < cols / 4; i += 32) { acc += dot(row[i], xv[i]); }
        acc = simd_sum(acc);
        if (lane == 0) { logits[e] = acc; }
        return;
    }
    threadgroup float xs[DEC_MAX_COLS];
    for (uint i = tid; i < cols; i += 128) { xs[i] = float(x[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = group * DEC_ROWS + sg * 4;
    if (row0 >= rows) { return; }
    float g[4], u[4];
    mv_q4_rows4(w_gate, row0, rows, cols, xs, lane, g);
    mv_q4_rows4(w_up, row0, rows, cols, xs, lane, u);
    if (lane < 4 && row0 + lane < rows) { act[row0 + lane] = half(gelu_tanh(float(half(g[lane]))) * float(half(u[lane]))); }
}

// The dense feed-forward's down product and the router's choice, in one launch. Groups 0 ... n - 1 are four SIMD groups
// of four rows each of y = W x (x read from device memory); the last group chooses the experts from the 128 logits
// (SIMD group 0: softmax, the `k_sel` largest probabilities with the lowest index winning a tie, renormalised and times
// the per-expert scale; the arithmetic of router_select_f16) and stores the choice for the experts' kernels.
kernel void decode_dense_down_select_f16(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                                         device half* y [[buffer(2)]], constant uint& rows [[buffer(3)]],
                                         constant uint& cols [[buffer(4)]], device const float* logits [[buffer(5)]],
                                         device const float* per_expert [[buffer(6)]], device uint* top_index [[buffer(7)]],
                                         device float* top_weight [[buffer(8)]], constant uint& experts [[buffer(9)]],
                                         constant uint& k_sel [[buffer(10)]], uint group [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint groups = (rows + DEC_ROWS - 1) / DEC_ROWS;
    if (group < groups) {
        uint row0 = group * DEC_ROWS + sg * 4;
        if (row0 >= rows) { return; }
        float o[4];
        mv_q4_rows4_device(w, row0, rows, cols, x, lane, o);
        if (lane < 4 && row0 + lane < rows) { y[row0 + lane] = half(o[lane]); }
        return;
    }
    if (sg != 0) { return; }
    threadgroup float p[ROUTER_MAX_EXPERTS];
    threadgroup float chosen[16];
    threadgroup uint idx[16];
    float m = -INFINITY;
    for (uint e = lane; e < experts; e += 32) { m = max(m, logits[e]); }
    m = simd_max(m);
    for (uint e = lane; e < experts; e += 32) { p[e] = precise::exp(logits[e] - m); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    if (lane == 0) { for (uint e = 0; e < experts; e++) { sum += p[e]; } }
    sum = simd_broadcast_first(sum);
    for (uint e = lane; e < experts; e += 32) { p[e] = p[e] / sum; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint r = 0; r < k_sel; r++) {
        float bp = -1.0f; uint best = 0xffffffffu;
        for (uint e = lane; e < experts; e += 32) { if (p[e] > bp) { bp = p[e]; best = e; } }
        float top = simd_max(bp);
        best = simd_min(bp == top ? best : 0xffffffffu);
        total += top;
        if (lane == 0) { idx[r] = best; chosen[r] = top; p[best] = -2.0f; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < k_sel) { top_index[lane] = idx[lane]; top_weight[lane] = chosen[lane] / total * per_expert[idx[lane]]; }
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
