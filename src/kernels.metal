#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// ============================================================================
// Portable BF16/F16/F32 helpers (works identically on Apple M1/M2/M3/M4/M5)
// ============================================================================

inline float bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline ushort f32_to_bf16(float f) {
    uint bits = as_type<uint>(f);
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return ushort(bits >> 16);
}

// dt: 0 = F32, 1 = F16, 2 = BF16
inline float load_dt(const device uchar* base, size_t idx, uint dt) {
    if (dt == 0u) {
        return reinterpret_cast<const device float*>(base)[idx];
    } else if (dt == 1u) {
        return float(reinterpret_cast<const device half*>(base)[idx]);
    } else {
        return bf16_to_f32(reinterpret_cast<const device ushort*>(base)[idx]);
    }
}

inline float act_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float act_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float act_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline uint float_to_sortable_uint(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ============================================================================
// 1. Embedding lookup (quantized MLX affine & dense), with optional HC tiling
// ============================================================================

struct EmbedParams {
    uint T;
    uint D;
    uint hc_count;      // 1 for MTP embed lookup, hc_count for backbone input
    uint bits;          // 0 = dense
    uint group_size;
    uint weight_dt;     // for dense: 0=F32,1=F16,2=BF16
    uint scale_dt;      // for quant scales/biases
    uint packed_cols;   // uint32 count per row when quantized
};

kernel void embed_lookup(
    const device int* token_ids      [[buffer(0)]],
    const device uchar* weight       [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* out                [[buffer(4)]],
    constant EmbedParams& p          [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;

    uint tok = uint(token_ids[t]);
    float val = 0.0f;
    if (p.bits == 0u) {
        val = load_dt(weight, size_t(tok) * p.D + d, p.weight_dt);
    } else {
        uint num_groups = p.D / p.group_size;
        uint g = d / p.group_size;
        float sc = load_dt(scales, size_t(tok) * num_groups + g, p.scale_dt);
        float bi = load_dt(biases, size_t(tok) * num_groups + g, p.scale_dt);
        const device uchar* row = weight + size_t(tok) * size_t(p.packed_cols) * 4;
        uint bit_pos = d * p.bits;
        uint byte_idx = bit_pos >> 3;
        uint bit_off = bit_pos & 7u;
        uint row_bytes = p.packed_cols * 4u;
        uint w0 = uint(row[byte_idx]);
        uint w1 = (byte_idx + 1u < row_bytes) ? uint(row[byte_idx + 1u]) : 0u;
        uint word = w0 | (w1 << 8);
        uint q = (word >> bit_off) & ((1u << p.bits) - 1u);
        val = float(q) * sc + bi;
    }

    size_t out_row = size_t(t) * size_t(p.hc_count) * size_t(p.D);
    for (uint c = 0; c < p.hc_count; ++c) {
        out[out_row + size_t(c) * p.D + d] = val;
    }
}

// ============================================================================
// 2. High-Performance Linear / Quantized MatMul (MLX Affine 2/3/4/5/6/8-bit)
//    Weights are reused across up to 8 rows (T <= 8) in registers -> huge MTP win!
// ============================================================================

struct LinearParams {
    uint T;
    uint K;
    uint N;
    uint bits;
    uint group_size;
    uint weight_dt;
    uint scale_dt;
    uint packed_cols;
    uint row_offset;    // optional row offset in W (e.g. stacked block_inject_weight)
    uint gs_shift;      // log2(group_size): 5 for 32, 6 for 64, 7 for 128
};

// Fast helper: accumulate 8 4-bit nibbles in `packed` against two float4s `x0, x1`,
// returning float2(dot(x, q), sum(x)) so scale & bias apply ONCE per 32 weights!
inline float2 accum_8x4bit(uint packed, float4 x0, float4 x1) {
    float4 q0 = float4(
        float(packed & 0xFu),
        float((packed >> 4) & 0xFu),
        float((packed >> 8) & 0xFu),
        float((packed >> 12) & 0xFu));
    float4 q1 = float4(
        float((packed >> 16) & 0xFu),
        float((packed >> 20) & 0xFu),
        float((packed >> 24) & 0xFu),
        float((packed >> 28) & 0xFu));
    float dq = dot(x0, q0) + dot(x1, q1);
    float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    return float2(dq, sx);
}

inline float2 accum_4x8bit(uint packed, float4 xv) {
    float4 q = float4(
        float(packed & 0xFFu),
        float((packed >> 8) & 0xFFu),
        float((packed >> 16) & 0xFFu),
        float((packed >> 24) & 0xFFu));
    return float2(dot(xv, q), xv.x + xv.y + xv.z + xv.w);
}

// Fast 16-bit ALU helpers: unpack 16 4-bit nibbles (2 uint32s) -> half4[4].
inline void unpack_16x4bit(uint p0, uint p1, thread half4& q0, thread half4& q1,
                           thread half4& q2, thread half4& q3) {
    ushort a0 = ushort(p0), b0 = ushort(p0 >> 16);
    ushort a1 = ushort(p1), b1 = ushort(p1 >> 16);
    q0 = half4(a0 & 0xFu, (a0 >> 4) & 0xFu, (a0 >> 8) & 0xFu, (a0 >> 12) & 0xFu);
    q1 = half4(b0 & 0xFu, (b0 >> 4) & 0xFu, (b0 >> 8) & 0xFu, (b0 >> 12) & 0xFu);
    q2 = half4(a1 & 0xFu, (a1 >> 4) & 0xFu, (a1 >> 8) & 0xFu, (a1 >> 12) & 0xFu);
    q3 = half4(b1 & 0xFu, (b1 >> 4) & 0xFu, (b1 >> 8) & 0xFu, (b1 >> 12) & 0xFu);
}

inline void unpack_8x8bit(uint p0, uint p1, thread half4& q0, thread half4& q1) {
    ushort a0 = ushort(p0), b0 = ushort(p0 >> 16);
    ushort a1 = ushort(p1), b1 = ushort(p1 >> 16);
    q0 = half4(a0 & 0xFFu, a0 >> 8, b0 & 0xFFu, b0 >> 8);
    q1 = half4(a1 & 0xFFu, a1 >> 8, b1 & 0xFFu, b1 >> 8);
}

inline void unpack_16x2bit(uint p, thread half4& q0, thread half4& q1,
                           thread half4& q2, thread half4& q3) {
    ushort a = ushort(p), b = ushort(p >> 16);
    q0 = half4(a & 3u, (a >> 2) & 3u, (a >> 4) & 3u, (a >> 6) & 3u);
    q1 = half4((a >> 8) & 3u, (a >> 10) & 3u, (a >> 12) & 3u, a >> 14);
    q2 = half4(b & 3u, (b >> 2) & 3u, (b >> 4) & 3u, (b >> 6) & 3u);
    q3 = half4((b >> 8) & 3u, (b >> 10) & 3u, (b >> 12) & 3u, b >> 14);
}

inline void unpack_16x3bit(const device ushort* wp, thread half4& q0, thread half4& q1,
                           thread half4& q2, thread half4& q3) {
    uint lo = uint(wp[0]) | (uint(wp[1]) << 16);
    ushort hi = wp[2];
    q0 = half4(lo & 7u, (lo >> 3) & 7u, (lo >> 6) & 7u, (lo >> 9) & 7u);
    q1 = half4((lo >> 12) & 7u, (lo >> 15) & 7u, (lo >> 18) & 7u, (lo >> 21) & 7u);
    q2 = half4((lo >> 24) & 7u, (lo >> 27) & 7u, ((lo >> 30) | (uint(hi & 1u) << 2)) & 7u, (hi >> 1) & 7u);
    q3 = half4((hi >> 4) & 7u, (hi >> 7) & 7u, (hi >> 10) & 7u, (hi >> 13) & 7u);
}

template <uint BITS>
inline void load_unpack_16_lowbit(const device uint* W, size_t row, uint packed_cols, uint c,
                                  thread half4& q0, thread half4& q1, thread half4& q2, thread half4& q3) {
    if (BITS == 2u) {
        unpack_16x2bit(W[row * packed_cols + c], q0, q1, q2, q3);
    } else {
        const device ushort* row_u16 = reinterpret_cast<const device ushort*>(W + row * packed_cols);
        unpack_16x3bit(row_u16 + c * 3u, q0, q1, q2, q3);
    }
}

inline float2 dot_16x4(half4 q0, half4 q1, half4 q2, half4 q3, const device float4* x4) {
    float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) +
               (dot(x2, float4(q2)) + dot(x3, float4(q3)));
    float4 xs = (x0 + x1) + (x2 + x3);
    return float2(dq, (xs.x + xs.y) + (xs.z + xs.w));
}

inline float2 dot_8x8(half4 q0, half4 q1, const device float4* x4) {
    float4 x0 = x4[0], x1 = x4[1];
    float dq = dot(x0, float4(q0)) + dot(x1, float4(q1));
    float4 xs = x0 + x1;
    return float2(dq, (xs.x + xs.y) + (xs.z + xs.w));
}

inline float2 accum_32x4bit_fast(const device uint* wp, const device float4* x4) {
    half4 q0, q1, q2, q3;
    unpack_16x4bit(wp[0], wp[1], q0, q1, q2, q3);
    float2 a = dot_16x4(q0, q1, q2, q3, x4);
    unpack_16x4bit(wp[2], wp[3], q0, q1, q2, q3);
    float2 b = dot_16x4(q0, q1, q2, q3, x4 + 4);
    return a + b;
}

inline float2 accum_16x8bit_fast(const device uint* wp, const device float4* x4) {
    half4 q0, q1;
    unpack_8x8bit(wp[0], wp[1], q0, q1);
    float2 a = dot_8x8(q0, q1, x4);
    unpack_8x8bit(wp[2], wp[3], q0, q1);
    float2 b = dot_8x8(q0, q1, x4 + 2);
    return a + b;
}

// Ultra-fast zero-barrier 4-bit GEMV for T=1:
// 32w/lane (packed_uint4 128b load, 1 scale+bias per 32w), 4 rows/SIMD x 4 SIMDs/TG = 16 rows/TG,
// SINGLE X load shared across all 4 rows in registers!
// Grid: (ceil(N/16), 1, 1), Threadgroup: (32, 4, 1) -> 128 threads.
kernel void qmm_4bit_t1(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid_x * 4u + simd_gid) * 4u;
    if (n0 >= p.N) return;
    uint nr = min(4u, p.N - n0);

    uint packed_k = p.K >> 3;
    uint chunks32 = p.K >> 5;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = size_t(n0 + p.row_offset);
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = (nr > 1u) ? (w0 + packed_k) : w0;
    const device uint* w2 = (nr > 2u) ? (w0 + 2u * packed_k) : w0;
    const device uint* w3 = (nr > 3u) ? (w0 + 3u * packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);

    if (p.scale_dt == 2u) {
        const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
        const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);
        for (uint c = lane; c < chunks32; c += 32u) {
            uint g = (c << 5) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 3);
            uint woff = c << 2;
            uint4 p0 = *reinterpret_cast<const device packed_uint4*>(w0 + woff);
            uint4 p1 = (nr > 1u) ? uint4(*reinterpret_cast<const device packed_uint4*>(w1 + woff)) : uint4(0u);
            uint4 p2 = (nr > 2u) ? uint4(*reinterpret_cast<const device packed_uint4*>(w2 + woff)) : uint4(0u);
            uint4 p3 = (nr > 3u) ? uint4(*reinterpret_cast<const device packed_uint4*>(w3 + woff)) : uint4(0u);
            half4 q0, q1, q2, q3;

            // First 16 weights: load x0..x3 ONCE, reuse across all 4 rows!
            float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            unpack_16x4bit(p0.x, p0.y, q0, q1, q2, q3);
            float dq0 = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            float dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
            if (nr > 1u) {
                unpack_16x4bit(p1.x, p1.y, q0, q1, q2, q3);
                dq1 = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            }
            if (nr > 2u) {
                unpack_16x4bit(p2.x, p2.y, q0, q1, q2, q3);
                dq2 = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            }
            if (nr > 3u) {
                unpack_16x4bit(p3.x, p3.y, q0, q1, q2, q3);
                dq3 = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            }

            // Second 16 weights: load x4..x7 ONCE, reuse across all 4 rows!
            x0 = x_c[4]; x1 = x_c[5]; x2 = x_c[6]; x3 = x_c[7];
            xs = (x0 + x1) + (x2 + x3);
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            unpack_16x4bit(p0.z, p0.w, q0, q1, q2, q3);
            dq0 += (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            acc0 += bf16_to_f32(sc_p[sb0 + g]) * dq0 + bf16_to_f32(bi_p[sb0 + g]) * sx;
            if (nr > 1u) {
                unpack_16x4bit(p1.z, p1.w, q0, q1, q2, q3);
                dq1 += (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + num_groups + g;
                acc1 += bf16_to_f32(sc_p[idx]) * dq1 + bf16_to_f32(bi_p[idx]) * sx;
            }
            if (nr > 2u) {
                unpack_16x4bit(p2.z, p2.w, q0, q1, q2, q3);
                dq2 += (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + 2u * num_groups + g;
                acc2 += bf16_to_f32(sc_p[idx]) * dq2 + bf16_to_f32(bi_p[idx]) * sx;
            }
            if (nr > 3u) {
                unpack_16x4bit(p3.z, p3.w, q0, q1, q2, q3);
                dq3 += (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + 3u * num_groups + g;
                acc3 += bf16_to_f32(sc_p[idx]) * dq3 + bf16_to_f32(bi_p[idx]) * sx;
            }
        }
    } else {
        for (uint c = lane; c < chunks32; c += 32u) {
            uint g = (c << 5) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 3);
            float2 a0 = accum_32x4bit_fast(w0 + (c << 2), x_c);
            acc0 += load_dt(scales, sb0 + g, p.scale_dt) * a0.x + load_dt(biases, sb0 + g, p.scale_dt) * a0.y;
            if (nr > 1u) {
                float2 a1 = accum_32x4bit_fast(w1 + (c << 2), x_c);
                size_t idx = sb0 + num_groups + g;
                acc1 += load_dt(scales, idx, p.scale_dt) * a1.x + load_dt(biases, idx, p.scale_dt) * a1.y;
            }
            if (nr > 2u) {
                float2 a2 = accum_32x4bit_fast(w2 + (c << 2), x_c);
                size_t idx = sb0 + 2u * num_groups + g;
                acc2 += load_dt(scales, idx, p.scale_dt) * a2.x + load_dt(biases, idx, p.scale_dt) * a2.y;
            }
            if (nr > 3u) {
                float2 a3 = accum_32x4bit_fast(w3 + (c << 2), x_c);
                size_t idx = sb0 + 3u * num_groups + g;
                acc3 += load_dt(scales, idx, p.scale_dt) * a3.x + load_dt(biases, idx, p.scale_dt) * a3.y;
            }
        }
    }

    float s0 = simd_sum(acc0); if (lane == 0u) Y[n0] = s0;
    if (nr > 1u) { float s1 = simd_sum(acc1); if (lane == 0u) Y[n0 + 1u] = s1; }
    if (nr > 2u) { float s2 = simd_sum(acc2); if (lane == 0u) Y[n0 + 2u] = s2; }
    if (nr > 3u) { float s3 = simd_sum(acc3); if (lane == 0u) Y[n0 + 3u] = s3; }
}

inline void dequant_8x4bit(uint p, float sc, float bi, thread float4& wl, thread float4& wh) {
    ushort lo = ushort(p);
    ushort hi = ushort(p >> 16);
    wl = fma(float4(half4(lo & 0xFu, (lo >> 4) & 0xFu, (lo >> 8) & 0xFu, (lo >> 12) & 0xFu)), sc, bi);
    wh = fma(float4(half4(hi & 0xFu, (hi >> 4) & 0xFu, (hi >> 8) & 0xFu, (hi >> 12) & 0xFu)), sc, bi);
}

inline float4 dequant_4x8bit(uint p, float sc, float bi) {
    ushort lo = ushort(p);
    ushort hi = ushort(p >> 16);
    return fma(float4(half4(lo & 0xFFu, lo >> 8, hi & 0xFFu, hi >> 8)), sc, bi);
}

// Zero-overhead 1-to-1 bijection eliminating threadgroup bank conflicts on float4 loads/stores
// for both BK=512 (128 float4s) and BK=256 (64 float4s).
inline uint swizzle_f4(uint i) {
    return i ^ ((i >> 3) & 7u);
}

// SRAM-staged 4-bit batched GEMM for MTP verify (T=2..8): BK=512 (32 lanes x 16w/lane packed_uint2!).
// Uses bank-conflict-free swizzled float4 SRAM across 8 SIMDs (16 rows/TG), exact FP32!
// Grid: (ceil(N/16), ceil(T/4), 1), Threadgroup: (32, 8, 1) -> 256 threads = 16 rows/TG.
kernel void qmm_4bit_small_t(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float4 Xs[4 * 128];
    uint tid = simd_gid * 32u + lane;
    uint n0 = (tgid.x * 8u + simd_gid) * 2u;
    uint t0 = tgid.y * 4u;
    if (t0 >= p.T) return;
    uint tb = min(4u, p.T - t0);
    bool valid0 = (n0 < p.N);
    bool valid1 = (n0 + 1u < p.N);

    uint packed_k = p.K >> 3;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid0 ? size_t(n0 + p.row_offset) : 0u;
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = valid1 ? (w0 + packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint ld_row = tid >> 6;          // 0..3
    uint ld_f4 = (tid & 63u) * 2u;   // 0..126
    uint ld_k = ld_f4 * 4u;          // 0..504
    uint sw_ld0 = ld_row * 128u + swizzle_f4(ld_f4);
    uint sw_ld1 = ld_row * 128u + swizzle_f4(ld_f4 + 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            const device float4* src = reinterpret_cast<const device float4*>(X + size_t(t0 + ld_row) * p.K + k0 + ld_k);
            Xs[sw_ld0] = src[0];
            Xs[sw_ld1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 16u;
        if (valid0 && k_abs < p.K) {
            uint u_idx = k_abs >> 3;
            uint g = k_abs >> p.gs_shift;
            float sc0 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi0 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);
            uint2 p0 = *reinterpret_cast<const device packed_uint2*>(w0 + u_idx);
            float sc1 = 0.0f, bi1 = 0.0f;
            uint2 p1 = uint2(0u);
            if (valid1) {
                size_t idx = sb0 + num_groups + g;
                sc1 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
                bi1 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
                p1 = *reinterpret_cast<const device packed_uint2*>(w1 + u_idx);
            }

            uint f4_base = lane * 4u;
            for (uint s = 0u; s < 2u; ++s) {
                float4 wl0, wh0, wl1 = float4(0.0f), wh1 = float4(0.0f);
                dequant_8x4bit(s == 0u ? p0.x : p0.y, sc0, bi0, wl0, wh0);
                if (valid1) dequant_8x4bit(s == 0u ? p1.x : p1.y, sc1, bi1, wl1, wh1);
                uint i0 = swizzle_f4(f4_base + s * 2u);
                uint i1 = swizzle_f4(f4_base + s * 2u + 1u);
                { float4 xl = Xs[0u * 128u + i0], xh = Xs[0u * 128u + i1]; a0 += dot(xl, wl0) + dot(xh, wh0); b0 += dot(xl, wl1) + dot(xh, wh1); }
                if (tb > 1u) { float4 xl = Xs[1u * 128u + i0], xh = Xs[1u * 128u + i1]; a1 += dot(xl, wl0) + dot(xh, wh0); b1 += dot(xl, wl1) + dot(xh, wh1); }
                if (tb > 2u) { float4 xl = Xs[2u * 128u + i0], xh = Xs[2u * 128u + i1]; a2 += dot(xl, wl0) + dot(xh, wh0); b2 += dot(xl, wl1) + dot(xh, wh1); }
                if (tb > 3u) { float4 xl = Xs[3u * 128u + i0], xh = Xs[3u * 128u + i1]; a3 += dot(xl, wl0) + dot(xh, wh0); b3 += dot(xl, wl1) + dot(xh, wh1); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid0) {
        float s0 = simd_sum(a0); if (lane == 0u) Y[size_t(t0 + 0u) * p.N + n0] = s0;
        if (tb > 1u) { float s1 = simd_sum(a1); if (lane == 0u) Y[size_t(t0 + 1u) * p.N + n0] = s1; }
        if (tb > 2u) { float s2 = simd_sum(a2); if (lane == 0u) Y[size_t(t0 + 2u) * p.N + n0] = s2; }
        if (tb > 3u) { float s3 = simd_sum(a3); if (lane == 0u) Y[size_t(t0 + 3u) * p.N + n0] = s3; }
    }
    if (valid1) {
        float r0s = simd_sum(b0); if (lane == 0u) Y[size_t(t0 + 0u) * p.N + n0 + 1u] = r0s;
        if (tb > 1u) { float r1s = simd_sum(b1); if (lane == 0u) Y[size_t(t0 + 1u) * p.N + n0 + 1u] = r1s; }
        if (tb > 2u) { float r2s = simd_sum(b2); if (lane == 0u) Y[size_t(t0 + 2u) * p.N + n0 + 1u] = r2s; }
        if (tb > 3u) { float r3s = simd_sum(b3); if (lane == 0u) Y[size_t(t0 + 3u) * p.N + n0 + 1u] = r3s; }
    }
}

// Ultra-fast zero-barrier 8-bit GEMV for T=1:
// 16w/lane (packed_uint4 128b load), 2 rows/SIMD x 4 SIMDs/TG = 8 rows/TG, SINGLE X load shared across rows!
// Grid: (ceil(N/8), 1, 1), Threadgroup: (32, 4, 1) -> 128 threads.
kernel void qmm_8bit_t1(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid_x * 4u + simd_gid) * 2u;
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1u < p.N);

    uint packed_k = p.K >> 2;
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = size_t(n0 + p.row_offset);
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = has1 ? (w0 + packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);

    if (p.scale_dt == 2u) {
        const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
        const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            uint woff = c << 2;
            uint4 p0 = *reinterpret_cast<const device packed_uint4*>(w0 + woff);
            uint4 p1 = has1 ? uint4(*reinterpret_cast<const device packed_uint4*>(w1 + woff)) : uint4(0u);
            half4 q0, q1;

            float4 x0 = x_c[0], x1 = x_c[1];
            float4 xs = x0 + x1;
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            unpack_8x8bit(p0.x, p0.y, q0, q1);
            float dq0 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            float dq1 = 0.0f;
            if (has1) {
                unpack_8x8bit(p1.x, p1.y, q0, q1);
                dq1 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            }

            x0 = x_c[2]; x1 = x_c[3];
            xs = x0 + x1;
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            unpack_8x8bit(p0.z, p0.w, q0, q1);
            dq0 += dot(x0, float4(q0)) + dot(x1, float4(q1));
            acc0 += bf16_to_f32(sc_p[sb0 + g]) * dq0 + bf16_to_f32(bi_p[sb0 + g]) * sx;
            if (has1) {
                unpack_8x8bit(p1.z, p1.w, q0, q1);
                dq1 += dot(x0, float4(q0)) + dot(x1, float4(q1));
                acc1 += bf16_to_f32(sc_p[sb0 + num_groups + g]) * dq1 +
                        bf16_to_f32(bi_p[sb0 + num_groups + g]) * sx;
            }
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float2 a0 = accum_16x8bit_fast(w0 + (c << 2), x_c);
            acc0 += load_dt(scales, sb0 + g, p.scale_dt) * a0.x +
                    load_dt(biases, sb0 + g, p.scale_dt) * a0.y;
            if (has1) {
                float2 a1 = accum_16x8bit_fast(w1 + (c << 2), x_c);
                acc1 += load_dt(scales, sb0 + num_groups + g, p.scale_dt) * a1.x +
                        load_dt(biases, sb0 + num_groups + g, p.scale_dt) * a1.y;
            }
        }
    }

    float s0 = simd_sum(acc0); if (lane == 0u) Y[n0] = s0;
    if (has1) { float s1 = simd_sum(acc1); if (lane == 0u) Y[n0 + 1u] = s1; }
}

// Upfront-pipelined 4-row 8-bit T=1 GEMV for large N (N >= 512, N % 4 == 0):
// Issues all 4 rows' packed_uint4 (16w/lane) loads UPFRONT in parallel for full memory-level parallelism,
// sharing a SINGLE X load across all 4 rows (4:1 X reuse)!
// Grid: (ceil(N/16), 1, 1), Threadgroup: (32, 4, 1) -> 128 threads = 16 rows/TG.
kernel void qmm_8bit_t1_fast4(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid_x * 4u + simd_gid) * 4u;
    if (n0 >= p.N) return;

    uint packed_k = p.K >> 2;
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = size_t(n0 + p.row_offset);
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = w0 + packed_k;
    const device uint* w2 = w0 + 2u * packed_k;
    const device uint* w3 = w0 + 3u * packed_k;
    size_t sb0 = r0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);

    if (p.scale_dt == 2u) {
        const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
        const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            uint woff = c << 2;
            uint4 p0 = *reinterpret_cast<const device packed_uint4*>(w0 + woff);
            uint4 p1 = *reinterpret_cast<const device packed_uint4*>(w1 + woff);
            uint4 p2 = *reinterpret_cast<const device packed_uint4*>(w2 + woff);
            uint4 p3 = *reinterpret_cast<const device packed_uint4*>(w3 + woff);
            half4 q0, q1;

            float4 x0 = x_c[0], x1 = x_c[1];
            float4 xs = x0 + x1;
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            unpack_8x8bit(p0.x, p0.y, q0, q1); float dq0 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(p1.x, p1.y, q0, q1); float dq1 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(p2.x, p2.y, q0, q1); float dq2 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(p3.x, p3.y, q0, q1); float dq3 = dot(x0, float4(q0)) + dot(x1, float4(q1));

            x0 = x_c[2]; x1 = x_c[3];
            xs = x0 + x1;
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            unpack_8x8bit(p0.z, p0.w, q0, q1); dq0 += dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(p1.z, p1.w, q0, q1); dq1 += dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(p2.z, p2.w, q0, q1); dq2 += dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(p3.z, p3.w, q0, q1); dq3 += dot(x0, float4(q0)) + dot(x1, float4(q1));

            acc0 += bf16_to_f32(sc_p[sb0 + g]) * dq0 + bf16_to_f32(bi_p[sb0 + g]) * sx;
            size_t i1 = sb0 + num_groups + g;
            acc1 += bf16_to_f32(sc_p[i1]) * dq1 + bf16_to_f32(bi_p[i1]) * sx;
            size_t i2 = sb0 + 2u * num_groups + g;
            acc2 += bf16_to_f32(sc_p[i2]) * dq2 + bf16_to_f32(bi_p[i2]) * sx;
            size_t i3 = sb0 + 3u * num_groups + g;
            acc3 += bf16_to_f32(sc_p[i3]) * dq3 + bf16_to_f32(bi_p[i3]) * sx;
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float2 a0 = accum_16x8bit_fast(w0 + (c << 2), x_c);
            float2 a1 = accum_16x8bit_fast(w1 + (c << 2), x_c);
            float2 a2 = accum_16x8bit_fast(w2 + (c << 2), x_c);
            float2 a3 = accum_16x8bit_fast(w3 + (c << 2), x_c);
            acc0 += load_dt(scales, sb0 + g, p.scale_dt) * a0.x + load_dt(biases, sb0 + g, p.scale_dt) * a0.y;
            acc1 += load_dt(scales, sb0 + num_groups + g, p.scale_dt) * a1.x + load_dt(biases, sb0 + num_groups + g, p.scale_dt) * a1.y;
            acc2 += load_dt(scales, sb0 + 2u * num_groups + g, p.scale_dt) * a2.x + load_dt(biases, sb0 + 2u * num_groups + g, p.scale_dt) * a2.y;
            acc3 += load_dt(scales, sb0 + 3u * num_groups + g, p.scale_dt) * a3.x + load_dt(biases, sb0 + 3u * num_groups + g, p.scale_dt) * a3.y;
        }
    }

    float s0 = simd_sum(acc0); if (lane == 0u) Y[n0] = s0;
    float s1 = simd_sum(acc1); if (lane == 0u) Y[n0 + 1u] = s1;
    float s2 = simd_sum(acc2); if (lane == 0u) Y[n0 + 2u] = s2;
    float s3 = simd_sum(acc3); if (lane == 0u) Y[n0 + 3u] = s3;
}

// Fused shared-expert gate_proj + up_proj + SwiGLU for T=1 (4-bit, 16w/lane, single X load, hoisted BF16).
kernel void qmm_gate_up_swiglu_4bit_t1(
    const device float* X            [[buffer(0)]],
    const device uint* Wg            [[buffer(1)]],
    const device uchar* Sg           [[buffer(2)]],
    const device uchar* Bg           [[buffer(3)]],
    const device uint* Wu            [[buffer(4)]],
    const device uchar* Su           [[buffer(5)]],
    const device uchar* Bu           [[buffer(6)]],
    device float* Y                  [[buffer(7)]],
    constant LinearParams& p         [[buffer(8)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid_x * 4u + simd_gid) * 2u;
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1u < p.N);

    uint packed_k = p.K >> 3;
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = size_t(n0);
    const device uint* wg0 = Wg + r0 * packed_k;
    const device uint* wu0 = Wu + r0 * packed_k;
    size_t sb0 = r0 * num_groups;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);

    if (p.scale_dt == 2u) {
        const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
        const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
        const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
        const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint grp = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint woff = c << 1;
            uint2 pg0 = *reinterpret_cast<const device packed_uint2*>(wg0 + woff);
            uint2 pu0 = *reinterpret_cast<const device packed_uint2*>(wu0 + woff);
            uint2 pg1 = has1 ? uint2(*reinterpret_cast<const device packed_uint2*>(wg0 + packed_k + woff)) : uint2(0u);
            uint2 pu1 = has1 ? uint2(*reinterpret_cast<const device packed_uint2*>(wu0 + packed_k + woff)) : uint2(0u);
            half4 q0, q1, q2, q3;

            unpack_16x4bit(pg0.x, pg0.y, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            g0 += bf16_to_f32(sgp[sb0 + grp]) * dq + bf16_to_f32(bgp[sb0 + grp]) * sx;
            unpack_16x4bit(pu0.x, pu0.y, q0, q1, q2, q3);
            dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            u0 += bf16_to_f32(sup[sb0 + grp]) * dq + bf16_to_f32(bup[sb0 + grp]) * sx;
            if (has1) {
                size_t idx = sb0 + num_groups + grp;
                unpack_16x4bit(pg1.x, pg1.y, q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                g1 += bf16_to_f32(sgp[idx]) * dq + bf16_to_f32(bgp[idx]) * sx;
                unpack_16x4bit(pu1.x, pu1.y, q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                u1 += bf16_to_f32(sup[idx]) * dq + bf16_to_f32(bup[idx]) * sx;
            }
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint grp = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint woff = c << 1;
            half4 q0, q1, q2, q3;

            unpack_16x4bit(wg0[woff], wg0[woff + 1u], q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            g0 += load_dt(Sg, sb0 + grp, p.scale_dt) * dq + load_dt(Bg, sb0 + grp, p.scale_dt) * sx;
            unpack_16x4bit(wu0[woff], wu0[woff + 1u], q0, q1, q2, q3);
            dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            u0 += load_dt(Su, sb0 + grp, p.scale_dt) * dq + load_dt(Bu, sb0 + grp, p.scale_dt) * sx;
            if (has1) {
                size_t idx = sb0 + num_groups + grp;
                unpack_16x4bit(wg0[packed_k + woff], wg0[packed_k + woff + 1u], q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                g1 += load_dt(Sg, idx, p.scale_dt) * dq + load_dt(Bg, idx, p.scale_dt) * sx;
                unpack_16x4bit(wu0[packed_k + woff], wu0[packed_k + woff + 1u], q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                u1 += load_dt(Su, idx, p.scale_dt) * dq + load_dt(Bu, idx, p.scale_dt) * sx;
            }
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0u) Y[n0] = act_silu(g0) * u0;
    if (has1) {
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) Y[n0 + 1u] = act_silu(g1) * u1;
    }
}

// Fused shared-expert gate_proj + up_proj + SwiGLU for T=1 (8-bit, 16w/lane, single X load, hoisted BF16).
kernel void qmm_gate_up_swiglu_8bit_t1(
    const device float* X            [[buffer(0)]],
    const device uint* Wg            [[buffer(1)]],
    const device uchar* Sg           [[buffer(2)]],
    const device uchar* Bg           [[buffer(3)]],
    const device uint* Wu            [[buffer(4)]],
    const device uchar* Su           [[buffer(5)]],
    const device uchar* Bu           [[buffer(6)]],
    device float* Y                  [[buffer(7)]],
    constant LinearParams& p         [[buffer(8)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid_x * 4u + simd_gid) * 2u;
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1u < p.N);

    uint packed_k = p.K >> 2;
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = size_t(n0);
    const device uint* wg0 = Wg + r0 * packed_k;
    const device uint* wu0 = Wu + r0 * packed_k;
    size_t sb0 = r0 * num_groups;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);

    if (p.scale_dt == 2u) {
        const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
        const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
        const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
        const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint grp = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            uint woff = c << 2;
            uint4 pg0 = *reinterpret_cast<const device packed_uint4*>(wg0 + woff);
            uint4 pu0 = *reinterpret_cast<const device packed_uint4*>(wu0 + woff);
            uint4 pg1 = has1 ? uint4(*reinterpret_cast<const device packed_uint4*>(wg0 + packed_k + woff)) : uint4(0u);
            uint4 pu1 = has1 ? uint4(*reinterpret_cast<const device packed_uint4*>(wu0 + packed_k + woff)) : uint4(0u);
            half4 q0, q1;

            float4 x0 = x_c[0], x1 = x_c[1];
            float4 xs = x0 + x1;
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            unpack_8x8bit(pg0.x, pg0.y, q0, q1);
            float dqg0 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(pu0.x, pu0.y, q0, q1);
            float dqu0 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            float dqg1 = 0.0f, dqu1 = 0.0f;
            if (has1) {
                unpack_8x8bit(pg1.x, pg1.y, q0, q1);
                dqg1 = dot(x0, float4(q0)) + dot(x1, float4(q1));
                unpack_8x8bit(pu1.x, pu1.y, q0, q1);
                dqu1 = dot(x0, float4(q0)) + dot(x1, float4(q1));
            }

            x0 = x_c[2]; x1 = x_c[3];
            xs = x0 + x1;
            sx += (xs.x + xs.y) + (xs.z + xs.w);
            unpack_8x8bit(pg0.z, pg0.w, q0, q1);
            dqg0 += dot(x0, float4(q0)) + dot(x1, float4(q1));
            unpack_8x8bit(pu0.z, pu0.w, q0, q1);
            dqu0 += dot(x0, float4(q0)) + dot(x1, float4(q1));
            g0 += bf16_to_f32(sgp[sb0 + grp]) * dqg0 + bf16_to_f32(bgp[sb0 + grp]) * sx;
            u0 += bf16_to_f32(sup[sb0 + grp]) * dqu0 + bf16_to_f32(bup[sb0 + grp]) * sx;
            if (has1) {
                size_t idx = sb0 + num_groups + grp;
                unpack_8x8bit(pg1.z, pg1.w, q0, q1);
                dqg1 += dot(x0, float4(q0)) + dot(x1, float4(q1));
                unpack_8x8bit(pu1.z, pu1.w, q0, q1);
                dqu1 += dot(x0, float4(q0)) + dot(x1, float4(q1));
                g1 += bf16_to_f32(sgp[idx]) * dqg1 + bf16_to_f32(bgp[idx]) * sx;
                u1 += bf16_to_f32(sup[idx]) * dqu1 + bf16_to_f32(bup[idx]) * sx;
            }
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint grp = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            uint woff = c << 2;
            float2 ag0 = accum_16x8bit_fast(wg0 + woff, x_c);
            float2 au0 = accum_16x8bit_fast(wu0 + woff, x_c);
            g0 += load_dt(Sg, sb0 + grp, p.scale_dt) * ag0.x + load_dt(Bg, sb0 + grp, p.scale_dt) * ag0.y;
            u0 += load_dt(Su, sb0 + grp, p.scale_dt) * au0.x + load_dt(Bu, sb0 + grp, p.scale_dt) * au0.y;
            if (has1) {
                size_t idx = sb0 + num_groups + grp;
                float2 ag1 = accum_16x8bit_fast(wg0 + packed_k + woff, x_c);
                float2 au1 = accum_16x8bit_fast(wu0 + packed_k + woff, x_c);
                g1 += load_dt(Sg, idx, p.scale_dt) * ag1.x + load_dt(Bg, idx, p.scale_dt) * ag1.y;
                u1 += load_dt(Su, idx, p.scale_dt) * au1.x + load_dt(Bu, idx, p.scale_dt) * au1.y;
            }
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0u) Y[n0] = act_silu(g0) * u0;
    if (has1) {
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) Y[n0 + 1u] = act_silu(g1) * u1;
    }
}

// SRAM-staged fused gate_proj + up_proj + SwiGLU for Shared Expert at T=2..8 (e.g. MTP Verify T=4).
// Eliminates shared_gate/shared_up DRAM writes + swiglu_mul dispatch and lets shared_down run concurrently with router_topk!
// Grid: (ceil(N/8), ceil(T/4), 1), Threadgroup: (32, 8, 1) -> 256 threads = 8 rows/TG.
template <uint BITS>
inline void qmm_gate_up_swiglu_small_t_impl(
    const device float* X,
    const device uint* Wg, const device uchar* Sg, const device uchar* Bg,
    const device uint* Wu, const device uchar* Su, const device uchar* Bu,
    device float* Y, constant LinearParams& p,
    uint2 tgid, uint simd_gid, uint lane, threadgroup float4* Xs)
{
    uint tid = simd_gid * 32u + lane;
    uint n = tgid.x * 8u + simd_gid;
    uint t0 = tgid.y * 4u;
    if (t0 >= p.T) return;
    uint tb = min(4u, p.T - t0);
    bool valid = (n < p.N);

    uint packed_k = (BITS == 4u) ? (p.K >> 3) : (p.K >> 2);
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid ? size_t(n) : 0u;
    const device uint* wg = Wg + r0 * packed_k;
    const device uint* wu = Wu + r0 * packed_k;
    size_t sb0 = r0 * num_groups;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
    const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
    const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
    const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);

    uint ld_row = tid >> 6;
    uint ld_f4 = (tid & 63u) * 2u;
    uint ld_k = ld_f4 * 4u;
    uint sw_ld0 = ld_row * 128u + swizzle_f4(ld_f4);
    uint sw_ld1 = ld_row * 128u + swizzle_f4(ld_f4 + 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            const device float4* src = reinterpret_cast<const device float4*>(X + size_t(t0 + ld_row) * p.K + k0 + ld_k);
            Xs[sw_ld0] = src[0];
            Xs[sw_ld1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 16u;
        if (valid && k_abs < p.K) {
            uint grp = k_abs >> p.gs_shift;
            float scg = (p.scale_dt == 2u) ? bf16_to_f32(sgp[sb0 + grp]) : load_dt(Sg, sb0 + grp, p.scale_dt);
            float big = (p.scale_dt == 2u) ? bf16_to_f32(bgp[sb0 + grp]) : load_dt(Bg, sb0 + grp, p.scale_dt);
            float scu = (p.scale_dt == 2u) ? bf16_to_f32(sup[sb0 + grp]) : load_dt(Su, sb0 + grp, p.scale_dt);
            float biu = (p.scale_dt == 2u) ? bf16_to_f32(bup[sb0 + grp]) : load_dt(Bu, sb0 + grp, p.scale_dt);
            uint f4_base = lane * 4u;
            if (BITS == 4u) {
                uint u_idx = k_abs >> 3;
                uint2 pg = *reinterpret_cast<const device packed_uint2*>(wg + u_idx);
                uint2 pu = *reinterpret_cast<const device packed_uint2*>(wu + u_idx);
                for (uint s = 0u; s < 2u; ++s) {
                    float4 gl, gh, ul, uh;
                    dequant_8x4bit(s == 0u ? pg.x : pg.y, scg, big, gl, gh);
                    dequant_8x4bit(s == 0u ? pu.x : pu.y, scu, biu, ul, uh);
                    uint i0 = swizzle_f4(f4_base + s * 2u), i1 = swizzle_f4(f4_base + s * 2u + 1u);
                    { float4 xl = Xs[0u * 128u + i0], xh = Xs[0u * 128u + i1]; g0 += dot(xl, gl) + dot(xh, gh); u0 += dot(xl, ul) + dot(xh, uh); }
                    if (tb > 1u) { float4 xl = Xs[1u * 128u + i0], xh = Xs[1u * 128u + i1]; g1 += dot(xl, gl) + dot(xh, gh); u1 += dot(xl, ul) + dot(xh, uh); }
                    if (tb > 2u) { float4 xl = Xs[2u * 128u + i0], xh = Xs[2u * 128u + i1]; g2 += dot(xl, gl) + dot(xh, gh); u2 += dot(xl, ul) + dot(xh, uh); }
                    if (tb > 3u) { float4 xl = Xs[3u * 128u + i0], xh = Xs[3u * 128u + i1]; g3 += dot(xl, gl) + dot(xh, gh); u3 += dot(xl, ul) + dot(xh, uh); }
                }
            } else {
                uint u_idx = k_abs >> 2;
                uint4 pg = *reinterpret_cast<const device packed_uint4*>(wg + u_idx);
                uint4 pu = *reinterpret_cast<const device packed_uint4*>(wu + u_idx);
                uint pg_arr[4] = {pg.x, pg.y, pg.z, pg.w};
                uint pu_arr[4] = {pu.x, pu.y, pu.z, pu.w};
                for (uint s = 0u; s < 4u; ++s) {
                    float4 gv = dequant_4x8bit(pg_arr[s], scg, big);
                    float4 uv = dequant_4x8bit(pu_arr[s], scu, biu);
                    uint ii = swizzle_f4(f4_base + s);
                    { float4 xv = Xs[0u * 128u + ii]; g0 += dot(xv, gv); u0 += dot(xv, uv); }
                    if (tb > 1u) { float4 xv = Xs[1u * 128u + ii]; g1 += dot(xv, gv); u1 += dot(xv, uv); }
                    if (tb > 2u) { float4 xv = Xs[2u * 128u + ii]; g2 += dot(xv, gv); u2 += dot(xv, uv); }
                    if (tb > 3u) { float4 xv = Xs[3u * 128u + ii]; g3 += dot(xv, gv); u3 += dot(xv, uv); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        float sg0 = simd_sum(g0), su0 = simd_sum(u0);
        if (lane == 0u) Y[size_t(t0 + 0u) * p.N + n] = act_silu(sg0) * su0;
        if (tb > 1u) { float sg1 = simd_sum(g1), su1 = simd_sum(u1); if (lane == 0u) Y[size_t(t0 + 1u) * p.N + n] = act_silu(sg1) * su1; }
        if (tb > 2u) { float sg2 = simd_sum(g2), su2 = simd_sum(u2); if (lane == 0u) Y[size_t(t0 + 2u) * p.N + n] = act_silu(sg2) * su2; }
        if (tb > 3u) { float sg3 = simd_sum(g3), su3 = simd_sum(u3); if (lane == 0u) Y[size_t(t0 + 3u) * p.N + n] = act_silu(sg3) * su3; }
    }
}

kernel void qmm_gate_up_swiglu_4bit_small_t(
    const device float* X [[buffer(0)]],
    const device uint* Wg [[buffer(1)]], const device uchar* Sg [[buffer(2)]], const device uchar* Bg [[buffer(3)]],
    const device uint* Wu [[buffer(4)]], const device uchar* Su [[buffer(5)]], const device uchar* Bu [[buffer(6)]],
    device float* Y [[buffer(7)]], constant LinearParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    qmm_gate_up_swiglu_small_t_impl<4u>(X, Wg, Sg, Bg, Wu, Su, Bu, Y, p, tgid, simd_gid, lane, Xs);
}

kernel void qmm_gate_up_swiglu_8bit_small_t(
    const device float* X [[buffer(0)]],
    const device uint* Wg [[buffer(1)]], const device uchar* Sg [[buffer(2)]], const device uchar* Bg [[buffer(3)]],
    const device uint* Wu [[buffer(4)]], const device uchar* Su [[buffer(5)]], const device uchar* Bu [[buffer(6)]],
    device float* Y [[buffer(7)]], constant LinearParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    qmm_gate_up_swiglu_small_t_impl<8u>(X, Wg, Sg, Bg, Wu, Su, Bu, Y, p, tgid, simd_gid, lane, Xs);
}

// SRAM-staged 8-bit batched GEMM for MTP verify (T=2..8): BK=512 (32 lanes x 16w/lane packed_uint4!).
// Uses bank-conflict-free swizzled float4 SRAM across 8 SIMDs (16 rows/TG), exact FP32!
// Grid: (ceil(N/16), ceil(T/4), 1), Threadgroup: (32, 8, 1) -> 256 threads = 16 rows/TG.
kernel void qmm_8bit_small_t(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float4 Xs[4 * 128];
    uint tid = simd_gid * 32u + lane;
    uint n0 = (tgid.x * 8u + simd_gid) * 2u;
    uint t0 = tgid.y * 4u;
    if (t0 >= p.T) return;
    uint tb = min(4u, p.T - t0);
    bool valid0 = (n0 < p.N);
    bool valid1 = (n0 + 1u < p.N);

    uint packed_k = p.K >> 2;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid0 ? size_t(n0 + p.row_offset) : 0u;
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = valid1 ? (w0 + packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint ld_row = tid >> 6;          // 0..3
    uint ld_f4 = (tid & 63u) * 2u;   // 0..126
    uint ld_k = ld_f4 * 4u;          // 0..504
    uint sw_ld0 = ld_row * 128u + swizzle_f4(ld_f4);
    uint sw_ld1 = ld_row * 128u + swizzle_f4(ld_f4 + 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            const device float4* src = reinterpret_cast<const device float4*>(X + size_t(t0 + ld_row) * p.K + k0 + ld_k);
            Xs[sw_ld0] = src[0];
            Xs[sw_ld1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 16u;
        if (valid0 && k_abs < p.K) {
            uint u_idx = k_abs >> 2;
            uint g = k_abs >> p.gs_shift;
            float sc0 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi0 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);
            uint4 p0 = *reinterpret_cast<const device packed_uint4*>(w0 + u_idx);
            float sc1 = 0.0f, bi1 = 0.0f;
            uint4 p1 = uint4(0u);
            if (valid1) {
                size_t idx = sb0 + num_groups + g;
                sc1 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
                bi1 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
                p1 = *reinterpret_cast<const device packed_uint4*>(w1 + u_idx);
            }

            uint f4_base = lane * 4u;
            for (uint s = 0u; s < 4u; ++s) {
                uint u0 = (s == 0u) ? p0.x : ((s == 1u) ? p0.y : ((s == 2u) ? p0.z : p0.w));
                uint u1 = (s == 0u) ? p1.x : ((s == 1u) ? p1.y : ((s == 2u) ? p1.z : p1.w));
                float4 wf0 = dequant_4x8bit(u0, sc0, bi0);
                float4 wf1 = valid1 ? dequant_4x8bit(u1, sc1, bi1) : float4(0.0f);
                uint i0 = swizzle_f4(f4_base + s);
                { float4 xv = Xs[0u * 128u + i0]; a0 += dot(xv, wf0); b0 += dot(xv, wf1); }
                if (tb > 1u) { float4 xv = Xs[1u * 128u + i0]; a1 += dot(xv, wf0); b1 += dot(xv, wf1); }
                if (tb > 2u) { float4 xv = Xs[2u * 128u + i0]; a2 += dot(xv, wf0); b2 += dot(xv, wf1); }
                if (tb > 3u) { float4 xv = Xs[3u * 128u + i0]; a3 += dot(xv, wf0); b3 += dot(xv, wf1); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid0) {
        float s0 = simd_sum(a0); if (lane == 0u) Y[size_t(t0 + 0u) * p.N + n0] = s0;
        if (tb > 1u) { float s1 = simd_sum(a1); if (lane == 0u) Y[size_t(t0 + 1u) * p.N + n0] = s1; }
        if (tb > 2u) { float s2 = simd_sum(a2); if (lane == 0u) Y[size_t(t0 + 2u) * p.N + n0] = s2; }
        if (tb > 3u) { float s3 = simd_sum(a3); if (lane == 0u) Y[size_t(t0 + 3u) * p.N + n0] = s3; }
    }
    if (valid1) {
        float r0s = simd_sum(b0); if (lane == 0u) Y[size_t(t0 + 0u) * p.N + n0 + 1u] = r0s;
        if (tb > 1u) { float r1s = simd_sum(b1); if (lane == 0u) Y[size_t(t0 + 1u) * p.N + n0 + 1u] = r1s; }
        if (tb > 2u) { float r2s = simd_sum(b2); if (lane == 0u) Y[size_t(t0 + 2u) * p.N + n0 + 1u] = r2s; }
        if (tb > 3u) { float r3s = simd_sum(b3); if (lane == 0u) Y[size_t(t0 + 3u) * p.N + n0 + 1u] = r3s; }
    }
}

// Shared SRAM alias for BM=32, BN=64, BK=64 MMA with +8 half bank-conflict-free row padding:
// As[32*72] (4.5 KB) + Bs[64*72] (9.0 KB) = 13.5 KB <= 16 KB -> 2 full 256-thread TGs/core,
// ZERO SRAM bank conflicts on simdgroup_load, and 2x fewer threadgroup barriers than BK=32!
union Mma32x64Smem {
    struct {
        half As[32 * 72];
        half Bs[64 * 72];
    } ab;
    float Cs[32 * 64];
};

// Apple Silicon Hardware MMA 4-bit Quantized GEMM for Prefill (T >= 9):
// BM=32, BN=64, BK=64 (falls back to BK=32 step when K % 64 != 0).
// Grid: (ceil(N/64), ceil(T/32), 1), TG: (256, 1, 1).
kernel void qmm_4bit_mma32(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup Mma32x64Smem smem;
    threadgroup half* As = smem.ab.As;
    threadgroup half* Bs = smem.ab.Bs;
    threadgroup float* Cs = smem.Cs;

    uint n0 = tgid.x * 64u;
    uint t0 = tgid.y * 32u;
    if (n0 >= p.N || t0 >= p.T) return;

    uint packed_k = p.K >> 3;
    uint num_groups = p.K >> p.gs_shift;
    uint row_w = tid >> 2;   // 0..63
    uint u_w = tid & 3u;     // 0..3
    uint n_abs = n0 + row_w;
    bool valid_w = (n_abs < p.N);
    size_t w_row_base = size_t(n_abs + p.row_offset) * packed_k;
    size_t sb_row_base = size_t(n_abs + p.row_offset) * num_groups;

    uint sg_m = (simd_gid >> 2) * 16u;
    uint sg_n = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint am = tid >> 3;         // 0..31
    if ((p.K & 63u) == 0u) {
        uint ak = (tid & 7u) * 8u;  // 0..56
        for (uint k0 = 0; k0 < p.K; k0 += 64u) {
            threadgroup half* a_dst = As + am * 72u + ak;
            if (t0 + am < p.T) {
                const device float4* xp = reinterpret_cast<const device float4*>(X + size_t(t0 + am) * p.K + k0 + ak);
                float4 v0 = xp[0], v1 = xp[1];
                a_dst[0] = half(v0.x); a_dst[1] = half(v0.y); a_dst[2] = half(v0.z); a_dst[3] = half(v0.w);
                a_dst[4] = half(v1.x); a_dst[5] = half(v1.y); a_dst[6] = half(v1.z); a_dst[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8u; ++i) a_dst[i] = half(0.0h);
            }

            threadgroup half* b_dst = Bs + row_w * 72u + u_w * 16u;
            if (valid_w) {
                uint2 wp = *reinterpret_cast<const device packed_uint2*>(W + w_row_base + (k0 >> 3) + u_w * 2u);
                uint g = (k0 + u_w * 16u) >> p.gs_shift;
                float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g])
                                              : load_dt(scales, sb_row_base + g, p.scale_dt);
                float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g])
                                              : load_dt(biases, sb_row_base + g, p.scale_dt);
                half hsc = half(sc), hbi = half(bi);
                ushort l0 = ushort(wp.x), h0 = ushort(wp.x >> 16);
                ushort l1 = ushort(wp.y), h1 = ushort(wp.y >> 16);
                b_dst[0]  = half(l0 & 0xFu) * hsc + hbi; b_dst[1]  = half((l0 >> 4) & 0xFu) * hsc + hbi;
                b_dst[2]  = half((l0 >> 8) & 0xFu) * hsc + hbi; b_dst[3]  = half((l0 >> 12) & 0xFu) * hsc + hbi;
                b_dst[4]  = half(h0 & 0xFu) * hsc + hbi; b_dst[5]  = half((h0 >> 4) & 0xFu) * hsc + hbi;
                b_dst[6]  = half((h0 >> 8) & 0xFu) * hsc + hbi; b_dst[7]  = half((h0 >> 12) & 0xFu) * hsc + hbi;
                b_dst[8]  = half(l1 & 0xFu) * hsc + hbi; b_dst[9]  = half((l1 >> 4) & 0xFu) * hsc + hbi;
                b_dst[10] = half((l1 >> 8) & 0xFu) * hsc + hbi; b_dst[11] = half((l1 >> 12) & 0xFu) * hsc + hbi;
                b_dst[12] = half(h1 & 0xFu) * hsc + hbi; b_dst[13] = half((h1 >> 4) & 0xFu) * hsc + hbi;
                b_dst[14] = half((h1 >> 8) & 0xFu) * hsc + hbi; b_dst[15] = half((h1 >> 12) & 0xFu) * hsc + hbi;
            } else {
                for (uint i = 0; i < 16u; ++i) b_dst[i] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As, 72, ulong2(ks, sg_m), false);
                simdgroup_load(a1, As, 72, ulong2(ks, sg_m + 8u), false);
                simdgroup_load(b0, Bs, 72, ulong2(ks, sg_n), true);
                simdgroup_load(b1, Bs, 72, ulong2(ks, sg_n + 8u), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint ak = (tid & 7u) * 4u;
        for (uint k0 = 0; k0 < p.K; k0 += 32u) {
            threadgroup half* a_dst = As + am * 40u + ak;
            if (t0 + am < p.T) {
                float4 v0 = *reinterpret_cast<const device float4*>(X + size_t(t0 + am) * p.K + k0 + ak);
                a_dst[0] = half(v0.x); a_dst[1] = half(v0.y); a_dst[2] = half(v0.z); a_dst[3] = half(v0.w);
            } else {
                a_dst[0] = half(0.0h); a_dst[1] = half(0.0h); a_dst[2] = half(0.0h); a_dst[3] = half(0.0h);
            }
            threadgroup half* b_dst = Bs + row_w * 40u + u_w * 8u;
            if (valid_w) {
                uint packed = W[w_row_base + (k0 >> 3) + u_w];
                uint g = k0 >> p.gs_shift;
                float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g]) : load_dt(scales, sb_row_base + g, p.scale_dt);
                float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g]) : load_dt(biases, sb_row_base + g, p.scale_dt);
                half hsc = half(sc), hbi = half(bi);
                ushort lo = ushort(packed), hi = ushort(packed >> 16);
                b_dst[0] = half(lo & 0xFu) * hsc + hbi; b_dst[1] = half((lo >> 4) & 0xFu) * hsc + hbi;
                b_dst[2] = half((lo >> 8) & 0xFu) * hsc + hbi; b_dst[3] = half((lo >> 12) & 0xFu) * hsc + hbi;
                b_dst[4] = half(hi & 0xFu) * hsc + hbi; b_dst[5] = half((hi >> 4) & 0xFu) * hsc + hbi;
                b_dst[6] = half((hi >> 8) & 0xFu) * hsc + hbi; b_dst[7] = half((hi >> 12) & 0xFu) * hsc + hbi;
            } else {
                for (uint i = 0; i < 8u; ++i) b_dst[i] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As, 40, ulong2(ks, sg_m), false);
                simdgroup_load(a1, As, 40, ulong2(ks, sg_m + 8u), false);
                simdgroup_load(b0, Bs, 40, ulong2(ks, sg_n), true);
                simdgroup_load(b1, Bs, 40, ulong2(ks, sg_n + 8u), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, Cs, 64, ulong2(sg_n, sg_m), false);
    simdgroup_store(c01, Cs, 64, ulong2(sg_n + 8u, sg_m), false);
    simdgroup_store(c10, Cs, 64, ulong2(sg_n, sg_m + 8u), false);
    simdgroup_store(c11, Cs, 64, ulong2(sg_n + 8u, sg_m + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 64u; i += 256u) {
        uint cm = i >> 6;
        uint cn = i & 63u;
        if (t0 + cm < p.T && n0 + cn < p.N) {
            Y[size_t(t0 + cm) * p.N + (n0 + cn)] = Cs[i];
        }
    }
}

// Apple Silicon Hardware MMA 8-bit Quantized GEMM for Prefill (T >= 9, BM=32, BN=64, BK=64 with +8 skew).
// Grid: (ceil(N/64), ceil(T/32), 1), Threadgroup: (256, 1, 1).
kernel void qmm_8bit_mma32(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup Mma32x64Smem smem;
    threadgroup half* As = smem.ab.As;
    threadgroup half* Bs = smem.ab.Bs;
    threadgroup float* Cs = smem.Cs;

    uint n0 = tgid.x * 64u;
    uint t0 = tgid.y * 32u;
    if (n0 >= p.N || t0 >= p.T) return;

    uint packed_k = p.K >> 2;
    uint num_groups = p.K >> p.gs_shift;
    uint row_w = tid >> 2;   // 0..63
    uint u_w = tid & 3u;     // 0..3
    uint n_abs = n0 + row_w;
    bool valid_w = (n_abs < p.N);
    size_t w_row_base = size_t(n_abs + p.row_offset) * packed_k;
    size_t sb_row_base = size_t(n_abs + p.row_offset) * num_groups;

    uint sg_m = (simd_gid >> 2) * 16u;
    uint sg_n = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint am = tid >> 3;         // 0..31
    if ((p.K & 63u) == 0u) {
        uint ak = (tid & 7u) * 8u;  // 0..56
        for (uint k0 = 0; k0 < p.K; k0 += 64u) {
            threadgroup half* a_dst = As + am * 72u + ak;
            if (t0 + am < p.T) {
                const device float4* xp = reinterpret_cast<const device float4*>(X + size_t(t0 + am) * p.K + k0 + ak);
                float4 v0 = xp[0], v1 = xp[1];
                a_dst[0] = half(v0.x); a_dst[1] = half(v0.y); a_dst[2] = half(v0.z); a_dst[3] = half(v0.w);
                a_dst[4] = half(v1.x); a_dst[5] = half(v1.y); a_dst[6] = half(v1.z); a_dst[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8u; ++i) a_dst[i] = half(0.0h);
            }

            threadgroup half* b_dst = Bs + row_w * 72u + u_w * 16u;
            if (valid_w) {
                uint4 wp = *reinterpret_cast<const device packed_uint4*>(W + w_row_base + (k0 >> 2) + u_w * 4u);
                uint g = (k0 + u_w * 16u) >> p.gs_shift;
                float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g])
                                              : load_dt(scales, sb_row_base + g, p.scale_dt);
                float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g])
                                              : load_dt(biases, sb_row_base + g, p.scale_dt);
                half hsc = half(sc), hbi = half(bi);
                b_dst[0]  = half(wp.x & 0xFFu) * hsc + hbi; b_dst[1]  = half((wp.x >> 8) & 0xFFu) * hsc + hbi;
                b_dst[2]  = half((wp.x >> 16) & 0xFFu) * hsc + hbi; b_dst[3]  = half((wp.x >> 24) & 0xFFu) * hsc + hbi;
                b_dst[4]  = half(wp.y & 0xFFu) * hsc + hbi; b_dst[5]  = half((wp.y >> 8) & 0xFFu) * hsc + hbi;
                b_dst[6]  = half((wp.y >> 16) & 0xFFu) * hsc + hbi; b_dst[7]  = half((wp.y >> 24) & 0xFFu) * hsc + hbi;
                b_dst[8]  = half(wp.z & 0xFFu) * hsc + hbi; b_dst[9]  = half((wp.z >> 8) & 0xFFu) * hsc + hbi;
                b_dst[10] = half((wp.z >> 16) & 0xFFu) * hsc + hbi; b_dst[11] = half((wp.z >> 24) & 0xFFu) * hsc + hbi;
                b_dst[12] = half(wp.w & 0xFFu) * hsc + hbi; b_dst[13] = half((wp.w >> 8) & 0xFFu) * hsc + hbi;
                b_dst[14] = half((wp.w >> 16) & 0xFFu) * hsc + hbi; b_dst[15] = half((wp.w >> 24) & 0xFFu) * hsc + hbi;
            } else {
                for (uint i = 0; i < 16u; ++i) b_dst[i] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As, 72, ulong2(ks, sg_m), false);
                simdgroup_load(a1, As, 72, ulong2(ks, sg_m + 8u), false);
                simdgroup_load(b0, Bs, 72, ulong2(ks, sg_n), true);
                simdgroup_load(b1, Bs, 72, ulong2(ks, sg_n + 8u), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint ak = (tid & 7u) * 4u;
        for (uint k0 = 0; k0 < p.K; k0 += 32u) {
            threadgroup half* a_dst = As + am * 40u + ak;
            if (t0 + am < p.T) {
                float4 v0 = *reinterpret_cast<const device float4*>(X + size_t(t0 + am) * p.K + k0 + ak);
                a_dst[0] = half(v0.x); a_dst[1] = half(v0.y); a_dst[2] = half(v0.z); a_dst[3] = half(v0.w);
            } else {
                a_dst[0] = half(0.0h); a_dst[1] = half(0.0h); a_dst[2] = half(0.0h); a_dst[3] = half(0.0h);
            }
            threadgroup half* b_dst = Bs + row_w * 40u + u_w * 8u;
            if (valid_w) {
                uint2 wp = *reinterpret_cast<const device packed_uint2*>(W + w_row_base + (k0 >> 2) + u_w * 2u);
                uint w0 = wp.x, w1 = wp.y;
                uint g = k0 >> p.gs_shift;
                float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g]) : load_dt(scales, sb_row_base + g, p.scale_dt);
                float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g]) : load_dt(biases, sb_row_base + g, p.scale_dt);
                half hsc = half(sc), hbi = half(bi);
                b_dst[0] = half(w0 & 0xFFu) * hsc + hbi; b_dst[1] = half((w0 >> 8) & 0xFFu) * hsc + hbi;
                b_dst[2] = half((w0 >> 16) & 0xFFu) * hsc + hbi; b_dst[3] = half((w0 >> 24) & 0xFFu) * hsc + hbi;
                b_dst[4] = half(w1 & 0xFFu) * hsc + hbi; b_dst[5] = half((w1 >> 8) & 0xFFu) * hsc + hbi;
                b_dst[6] = half((w1 >> 16) & 0xFFu) * hsc + hbi; b_dst[7] = half((w1 >> 24) & 0xFFu) * hsc + hbi;
            } else {
                for (uint i = 0; i < 8u; ++i) b_dst[i] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As, 40, ulong2(ks, sg_m), false);
                simdgroup_load(a1, As, 40, ulong2(ks, sg_m + 8u), false);
                simdgroup_load(b0, Bs, 40, ulong2(ks, sg_n), true);
                simdgroup_load(b1, Bs, 40, ulong2(ks, sg_n + 8u), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, Cs, 64, ulong2(sg_n, sg_m), false);
    simdgroup_store(c01, Cs, 64, ulong2(sg_n + 8u, sg_m), false);
    simdgroup_store(c10, Cs, 64, ulong2(sg_n, sg_m + 8u), false);
    simdgroup_store(c11, Cs, 64, ulong2(sg_n + 8u, sg_m + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 64u; i += 256u) {
        uint cm = i >> 6;
        uint cn = i & 63u;
        if (t0 + cm < p.T && n0 + cn < p.N) {
            Y[size_t(t0 + cm) * p.N + (n0 + cn)] = Cs[i];
        }
    }
}

// Fast SIMD 2-bit & 3-bit GEMV (T=1, 16w/lane, 4 rows/SIMD x 4 SIMDs/TG = 16 rows/TG, shared X load)
// and SRAM-staged batched GEMM (T>=2, BK=512 swizzled float4 SRAM, 16 rows/TG, exact FP32).
template <uint BITS>
inline void qmm_lowbit_t1_impl(
    const device float* X, const device uint* W, const device uchar* scales, const device uchar* biases,
    device float* Y, constant LinearParams& p, uint tgid_x, uint simd_gid, uint lane)
{
    uint n0 = (tgid_x * 4u + simd_gid) * 4u;
    if (n0 >= p.N) return;
    uint nr = min(4u, p.N - n0);

    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = size_t(n0 + p.row_offset);
    size_t sb0 = r0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    for (uint c = lane; c < chunks16; c += 32u) {
        uint g = (c << 4) >> p.gs_shift;
        const device float4* x_c = X4 + (c << 2);
        float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        half4 q0, q1, q2, q3;

        {
            load_unpack_16_lowbit<BITS>(W, r0, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);
            acc0 += sc * dq + bi * sx;
        }
        if (nr > 1u) {
            load_unpack_16_lowbit<BITS>(W, r0 + 1u, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            size_t idx = sb0 + num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc1 += sc * dq + bi * sx;
        }
        if (nr > 2u) {
            load_unpack_16_lowbit<BITS>(W, r0 + 2u, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            size_t idx = sb0 + 2u * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc2 += sc * dq + bi * sx;
        }
        if (nr > 3u) {
            load_unpack_16_lowbit<BITS>(W, r0 + 3u, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            size_t idx = sb0 + 3u * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc3 += sc * dq + bi * sx;
        }
    }
    float s0 = simd_sum(acc0); if (lane == 0u) Y[n0] = s0;
    if (nr > 1u) { float s1 = simd_sum(acc1); if (lane == 0u) Y[n0 + 1u] = s1; }
    if (nr > 2u) { float s2 = simd_sum(acc2); if (lane == 0u) Y[n0 + 2u] = s2; }
    if (nr > 3u) { float s3 = simd_sum(acc3); if (lane == 0u) Y[n0 + 3u] = s3; }
}

kernel void qmm_2bit_t1(const device float* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                        const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
                        device float* Y [[buffer(4)]], constant LinearParams& p [[buffer(5)]],
                        uint tgid_x [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    qmm_lowbit_t1_impl<2u>(X, W, scales, biases, Y, p, tgid_x, simd_gid, lane);
}

kernel void qmm_3bit_t1(const device float* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                        const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
                        device float* Y [[buffer(4)]], constant LinearParams& p [[buffer(5)]],
                        uint tgid_x [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    qmm_lowbit_t1_impl<3u>(X, W, scales, biases, Y, p, tgid_x, simd_gid, lane);
}

template <uint BITS>
inline void qmm_lowbit_small_t_impl(
    const device float* X, const device uint* W, const device uchar* scales, const device uchar* biases,
    device float* Y, constant LinearParams& p, uint2 tgid, uint simd_gid, uint lane, threadgroup float4* Xs)
{
    uint tid = simd_gid * 32u + lane;
    uint n0 = (tgid.x * 8u + simd_gid) * 2u;
    uint t0 = tgid.y * 4u;
    if (t0 >= p.T) return;
    uint tb = min(4u, p.T - t0);
    bool valid0 = (n0 < p.N);
    bool valid1 = (n0 + 1u < p.N);

    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid0 ? size_t(n0 + p.row_offset) : 0u;
    size_t sb0 = r0 * num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint ld_row = tid >> 6;
    uint ld_f4 = (tid & 63u) * 2u;
    uint ld_k = ld_f4 * 4u;
    uint sw_ld0 = ld_row * 128u + swizzle_f4(ld_f4);
    uint sw_ld1 = ld_row * 128u + swizzle_f4(ld_f4 + 1u);
    uint i0 = swizzle_f4(lane * 4u), i1 = swizzle_f4(lane * 4u + 1u);
    uint i2 = swizzle_f4(lane * 4u + 2u), i3 = swizzle_f4(lane * 4u + 3u);

    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            const device float4* src = reinterpret_cast<const device float4*>(X + size_t(t0 + ld_row) * p.K + k0 + ld_k);
            Xs[sw_ld0] = src[0];
            Xs[sw_ld1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 16u;
        if (valid0 && k_abs < p.K) {
            uint c = k_abs >> 4;
            uint g = k_abs >> p.gs_shift;
            half4 q0_0, q1_0, q2_0, q3_0;
            load_unpack_16_lowbit<BITS>(W, r0, p.packed_cols, c, q0_0, q1_0, q2_0, q3_0);
            float4 w0_0 = float4(q0_0), w1_0 = float4(q1_0), w2_0 = float4(q2_0), w3_0 = float4(q3_0);
            float sc0 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi0 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);

            float4 w0_1 = float4(0.0f), w1_1 = float4(0.0f), w2_1 = float4(0.0f), w3_1 = float4(0.0f);
            float sc1 = 0.0f, bi1 = 0.0f;
            if (valid1) {
                half4 q0_1, q1_1, q2_1, q3_1;
                load_unpack_16_lowbit<BITS>(W, r0 + 1u, p.packed_cols, c, q0_1, q1_1, q2_1, q3_1);
                w0_1 = float4(q0_1); w1_1 = float4(q1_1); w2_1 = float4(q2_1); w3_1 = float4(q3_1);
                size_t idx = sb0 + num_groups + g;
                sc1 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
                bi1 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            }

            auto accum_row = [&](uint tr, thread float& acc_a, thread float& acc_b) {
                float4 x0 = Xs[tr * 128u + i0], x1 = Xs[tr * 128u + i1];
                float4 x2 = Xs[tr * 128u + i2], x3 = Xs[tr * 128u + i3];
                float4 xs = (x0 + x1) + (x2 + x3);
                float sx = (xs.x + xs.y) + (xs.z + xs.w);
                acc_a += sc0 * ((dot(x0, w0_0) + dot(x1, w1_0)) + (dot(x2, w2_0) + dot(x3, w3_0))) + bi0 * sx;
                if (valid1) {
                    acc_b += sc1 * ((dot(x0, w0_1) + dot(x1, w1_1)) + (dot(x2, w2_1) + dot(x3, w3_1))) + bi1 * sx;
                }
            };
            accum_row(0u, a0, b0);
            if (tb > 1u) accum_row(1u, a1, b1);
            if (tb > 2u) accum_row(2u, a2, b2);
            if (tb > 3u) accum_row(3u, a3, b3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid0) {
        float s0 = simd_sum(a0); if (lane == 0u) Y[size_t(t0 + 0u) * p.N + n0] = s0;
        if (tb > 1u) { float s1 = simd_sum(a1); if (lane == 0u) Y[size_t(t0 + 1u) * p.N + n0] = s1; }
        if (tb > 2u) { float s2 = simd_sum(a2); if (lane == 0u) Y[size_t(t0 + 2u) * p.N + n0] = s2; }
        if (tb > 3u) { float s3 = simd_sum(a3); if (lane == 0u) Y[size_t(t0 + 3u) * p.N + n0] = s3; }
    }
    if (valid1) {
        float s0 = simd_sum(b0); if (lane == 0u) Y[size_t(t0 + 0u) * p.N + n0 + 1u] = s0;
        if (tb > 1u) { float s1 = simd_sum(b1); if (lane == 0u) Y[size_t(t0 + 1u) * p.N + n0 + 1u] = s1; }
        if (tb > 2u) { float s2 = simd_sum(b2); if (lane == 0u) Y[size_t(t0 + 2u) * p.N + n0 + 1u] = s2; }
        if (tb > 3u) { float s3 = simd_sum(b3); if (lane == 0u) Y[size_t(t0 + 3u) * p.N + n0 + 1u] = s3; }
    }
}

kernel void qmm_2bit_small_t(const device float* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                             const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
                             device float* Y [[buffer(4)]], constant LinearParams& p [[buffer(5)]],
                             uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    qmm_lowbit_small_t_impl<2u>(X, W, scales, biases, Y, p, tgid, simd_gid, lane, Xs);
}

kernel void qmm_3bit_small_t(const device float* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                             const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
                             device float* Y [[buffer(4)]], constant LinearParams& p [[buffer(5)]],
                             uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    qmm_lowbit_small_t_impl<3u>(X, W, scales, biases, Y, p, tgid, simd_gid, lane, Xs);
}

// Apple Silicon Hardware simdgroup_half8x8 MMA 2-bit & 3-bit GEMM for Prefill (T >= 9, BM=32, BN=64, BK=64 +8 skew).
// Grid: (ceil(N/64), ceil(T/32), 1), Threadgroup: (256, 1, 1).
template <uint BITS>
inline void qmm_lowbit_mma32_impl(
    const device float* X, const device uint* W, const device uchar* scales, const device uchar* biases,
    device float* Y, constant LinearParams& p, uint2 tgid, uint tid, uint simd_gid,
    threadgroup Mma32x64Smem& smem)
{
    threadgroup half* As = smem.ab.As;
    threadgroup half* Bs = smem.ab.Bs;
    threadgroup float* Cs = smem.Cs;

    uint n0 = tgid.x * 64u;
    uint t0 = tgid.y * 32u;
    if (n0 >= p.N || t0 >= p.T) return;

    uint num_groups = p.K >> p.gs_shift;
    uint row_w = tid >> 2;   // 0..63
    uint u_w = tid & 3u;     // 0..3
    uint n_abs = n0 + row_w;
    bool valid_w = (n_abs < p.N);
    size_t r_w = size_t(n_abs + p.row_offset);
    size_t sb_row_base = r_w * num_groups;

    uint sg_m = (simd_gid >> 2) * 16u;
    uint sg_n = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);
    uint am = tid >> 3;

    if ((p.K & 63u) == 0u) {
        uint ak = (tid & 7u) * 8u;
        for (uint k0 = 0; k0 < p.K; k0 += 64u) {
            threadgroup half* a_dst = As + am * 72u + ak;
            if (t0 + am < p.T) {
                const device float4* xp = reinterpret_cast<const device float4*>(X + size_t(t0 + am) * p.K + k0 + ak);
                float4 v0 = xp[0], v1 = xp[1];
                a_dst[0] = half(v0.x); a_dst[1] = half(v0.y); a_dst[2] = half(v0.z); a_dst[3] = half(v0.w);
                a_dst[4] = half(v1.x); a_dst[5] = half(v1.y); a_dst[6] = half(v1.z); a_dst[7] = half(v1.w);
            } else {
                for (uint i = 0; i < 8u; ++i) a_dst[i] = half(0.0h);
            }
            threadgroup half* b_dst = Bs + row_w * 72u + u_w * 16u;
            if (valid_w) {
                half4 q0, q1, q2, q3;
                load_unpack_16_lowbit<BITS>(W, r_w, p.packed_cols, (k0 >> 4) + u_w, q0, q1, q2, q3);
                uint g = (k0 + u_w * 16u) >> p.gs_shift;
                float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g]) : load_dt(scales, sb_row_base + g, p.scale_dt);
                float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g]) : load_dt(biases, sb_row_base + g, p.scale_dt);
                half hsc = half(sc), hbi = half(bi);
                q0 = q0 * hsc + hbi; q1 = q1 * hsc + hbi; q2 = q2 * hsc + hbi; q3 = q3 * hsc + hbi;
                b_dst[0] = q0.x; b_dst[1] = q0.y; b_dst[2] = q0.z; b_dst[3] = q0.w;
                b_dst[4] = q1.x; b_dst[5] = q1.y; b_dst[6] = q1.z; b_dst[7] = q1.w;
                b_dst[8] = q2.x; b_dst[9] = q2.y; b_dst[10] = q2.z; b_dst[11] = q2.w;
                b_dst[12] = q3.x; b_dst[13] = q3.y; b_dst[14] = q3.z; b_dst[15] = q3.w;
            } else {
                for (uint i = 0; i < 16u; ++i) b_dst[i] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As, 72, ulong2(ks, sg_m), false);
                simdgroup_load(a1, As, 72, ulong2(ks, sg_m + 8u), false);
                simdgroup_load(b0, Bs, 72, ulong2(ks, sg_n), true);
                simdgroup_load(b1, Bs, 72, ulong2(ks, sg_n + 8u), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint ak = (tid & 7u) * 4u;
        for (uint k0 = 0; k0 < p.K; k0 += 32u) {
            threadgroup half* a_dst = As + am * 40u + ak;
            if (t0 + am < p.T) {
                float4 v0 = *reinterpret_cast<const device float4*>(X + size_t(t0 + am) * p.K + k0 + ak);
                a_dst[0] = half(v0.x); a_dst[1] = half(v0.y); a_dst[2] = half(v0.z); a_dst[3] = half(v0.w);
            } else {
                for (uint i = 0; i < 4u; ++i) a_dst[i] = half(0.0h);
            }
            if (u_w < 2u) {
                threadgroup half* b_dst = Bs + row_w * 40u + u_w * 16u;
                if (valid_w) {
                    half4 q0, q1, q2, q3;
                    load_unpack_16_lowbit<BITS>(W, r_w, p.packed_cols, (k0 >> 4) + u_w, q0, q1, q2, q3);
                    uint g = (k0 + u_w * 16u) >> p.gs_shift;
                    float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g]) : load_dt(scales, sb_row_base + g, p.scale_dt);
                    float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g]) : load_dt(biases, sb_row_base + g, p.scale_dt);
                    half hsc = half(sc), hbi = half(bi);
                    q0 = q0 * hsc + hbi; q1 = q1 * hsc + hbi; q2 = q2 * hsc + hbi; q3 = q3 * hsc + hbi;
                    b_dst[0] = q0.x; b_dst[1] = q0.y; b_dst[2] = q0.z; b_dst[3] = q0.w;
                    b_dst[4] = q1.x; b_dst[5] = q1.y; b_dst[6] = q1.z; b_dst[7] = q1.w;
                    b_dst[8] = q2.x; b_dst[9] = q2.y; b_dst[10] = q2.z; b_dst[11] = q2.w;
                    b_dst[12] = q3.x; b_dst[13] = q3.y; b_dst[14] = q3.z; b_dst[15] = q3.w;
                } else {
                    for (uint i = 0; i < 16u; ++i) b_dst[i] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As, 40, ulong2(ks, sg_m), false);
                simdgroup_load(a1, As, 40, ulong2(ks, sg_m + 8u), false);
                simdgroup_load(b0, Bs, 40, ulong2(ks, sg_n), true);
                simdgroup_load(b1, Bs, 40, ulong2(ks, sg_n + 8u), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, Cs, 64, ulong2(sg_n, sg_m), false);
    simdgroup_store(c01, Cs, 64, ulong2(sg_n + 8u, sg_m), false);
    simdgroup_store(c10, Cs, 64, ulong2(sg_n, sg_m + 8u), false);
    simdgroup_store(c11, Cs, 64, ulong2(sg_n + 8u, sg_m + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 64u; i += 256u) {
        uint cm = i >> 6, cn = i & 63u;
        if (t0 + cm < p.T && n0 + cn < p.N) Y[size_t(t0 + cm) * p.N + (n0 + cn)] = Cs[i];
    }
}

kernel void qmm_2bit_mma32(const device float* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                           const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
                           device float* Y [[buffer(4)]], constant LinearParams& p [[buffer(5)]],
                           uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup Mma32x64Smem smem;
    qmm_lowbit_mma32_impl<2u>(X, W, scales, biases, Y, p, tgid, tid, simd_gid, smem);
}

kernel void qmm_3bit_mma32(const device float* X [[buffer(0)]], const device uint* W [[buffer(1)]],
                           const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
                           device float* Y [[buffer(4)]], constant LinearParams& p [[buffer(5)]],
                           uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup Mma32x64Smem smem;
    qmm_lowbit_mma32_impl<3u>(X, W, scales, biases, Y, p, tgid, tid, simd_gid, smem);
}

// Generic MLX affine quantized GEMV/GEMM supporting ALL bit widths (2, 3, 4, 5, 6, 8)
// and group sizes (32, 64, 128).
kernel void qmm_generic_small_t(
    const device float* X            [[buffer(0)]],
    const device uchar* W            [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant LinearParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + simd_gid;
    if (n >= p.N) return;
    uint t0 = tgid.y * 4u;
    if (t0 >= p.T) return;
    uint tb = min(4u, p.T - t0);

    uint w_row = n + p.row_offset;
    uint row_bytes = p.packed_cols * 4u;
    uint num_groups = p.K / p.group_size;
    const device uchar* w_ptr = W + size_t(w_row) * row_bytes;
    size_t sb_base = size_t(w_row) * num_groups;
    uint mask = (1u << p.bits) - 1u;

    float acc[4] = {0, 0, 0, 0};

    for (uint k = lane; k < p.K; k += 32u) {
        uint g = k >> p.gs_shift;
        float sc = load_dt(scales, sb_base + g, p.scale_dt);
        float bi = load_dt(biases, sb_base + g, p.scale_dt);
        uint bit_pos = k * p.bits;
        uint byte_idx = bit_pos >> 3;
        uint bit_off = bit_pos & 7u;
        uint w0 = uint(w_ptr[byte_idx]);
        uint w1 = (byte_idx + 1u < row_bytes) ? uint(w_ptr[byte_idx + 1u]) : 0u;
        uint q = ((w0 | (w1 << 8)) >> bit_off) & mask;
        float wf = float(q) * sc + bi;

        for (uint ti = 0; ti < tb; ++ti) {
            acc[ti] += X[size_t(t0 + ti) * p.K + k] * wf;
        }
    }

    for (uint ti = 0; ti < tb; ++ti) {
        float s = simd_sum(acc[ti]);
        if (lane == 0u) {
            Y[size_t(t0 + ti) * p.N + n] = s;
        }
    }
}

// Vectorized dense F32/F16/BF16 linear projection (4x wider packed_ushort4/half4/float4 loads for BF16 router gates!).
kernel void dense_mm_small_t(
    const device float* X            [[buffer(0)]],
    const device uchar* W            [[buffer(1)]],
    device float* Y                  [[buffer(2)]],
    constant LinearParams& p         [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + simd_gid;
    if (n >= p.N) return;
    uint t0 = tgid.y * 4u;
    if (t0 >= p.T) return;
    uint tb = min(4u, p.T - t0);

    size_t w_base = size_t(n + p.row_offset) * p.K;
    float acc[4] = {0, 0, 0, 0};

    if ((p.K & 3u) == 0u) {
        uint k4_cnt = p.K >> 2;
        if (p.weight_dt == 2u) {
            const device packed_ushort4* wp = reinterpret_cast<const device packed_ushort4*>(
                reinterpret_cast<const device ushort*>(W) + w_base);
            for (uint c = lane; c < k4_cnt; c += 32u) {
                ushort4 u = wp[c];
                float4 wf = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
                for (uint ti = 0; ti < tb; ++ti) {
                    float4 xv = *reinterpret_cast<const device float4*>(X + size_t(t0 + ti) * p.K + (c << 2));
                    acc[ti] += dot(xv, wf);
                }
            }
        } else if (p.weight_dt == 1u) {
            const device packed_half4* wp = reinterpret_cast<const device packed_half4*>(
                reinterpret_cast<const device half*>(W) + w_base);
            for (uint c = lane; c < k4_cnt; c += 32u) {
                float4 wf = float4(half4(wp[c]));
                for (uint ti = 0; ti < tb; ++ti) {
                    float4 xv = *reinterpret_cast<const device float4*>(X + size_t(t0 + ti) * p.K + (c << 2));
                    acc[ti] += dot(xv, wf);
                }
            }
        } else {
            const device float4* wp = reinterpret_cast<const device float4*>(
                reinterpret_cast<const device float*>(W) + w_base);
            for (uint c = lane; c < k4_cnt; c += 32u) {
                float4 wf = wp[c];
                for (uint ti = 0; ti < tb; ++ti) {
                    float4 xv = *reinterpret_cast<const device float4*>(X + size_t(t0 + ti) * p.K + (c << 2));
                    acc[ti] += dot(xv, wf);
                }
            }
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            float wf = load_dt(W, w_base + k, p.weight_dt);
            for (uint ti = 0; ti < tb; ++ti) {
                acc[ti] += X[size_t(t0 + ti) * p.K + k] * wf;
            }
        }
    }

    for (uint ti = 0; ti < tb; ++ti) {
        float s = simd_sum(acc[ti]);
        if (lane == 0u) {
            Y[size_t(t0 + ti) * p.N + n] = s;
        }
    }
}

// ============================================================================
// 3. Fused MoE Router + Active-Expert Gather Quantized/Dense Projections
// ============================================================================

struct MoeRouterParams {
    uint T;
    uint E;
    uint top_k;
    uint norm_topk_prob;
};

// Exact FP32 softmax + top-K expert selection. One threadgroup (256 threads) per token t.
kernel void moe_router_topk(
    const device float* logits       [[buffer(0)]],
    device int* expert_ids           [[buffer(1)]],
    device float* expert_weights     [[buffer(2)]],
    constant MoeRouterParams& p      [[buffer(3)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float probs[512]; // E <= 256 (with headroom to 512)
    threadgroup float red[8];

    const device float* row = logits + size_t(t) * p.E;
    float local_max = -3.4028234663852886e38f;
    for (uint e = tid; e < p.E; e += 256u) {
        local_max = max(local_max, row[e]);
    }
    local_max = simd_max(local_max);
    if ((tid & 31u) == 0u) red[tid >> 5] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = -3.4028234663852886e38f;
    for (uint i = 0; i < 8u; ++i) max_val = max(max_val, red[i]);

    float local_sum = 0.0f;
    for (uint e = tid; e < p.E; e += 256u) {
        float v = exp(row[e] - max_val);
        probs[e] = v;
        local_sum += v;
    }
    local_sum = simd_sum(local_sum);
    if ((tid & 31u) == 0u) red[tid >> 5] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sum = 0.0f;
    for (uint i = 0; i < 8u; ++i) total_sum += red[i];
    float inv_sum = 1.0f / max(total_sum, 1e-20f);
    for (uint e = tid; e < p.E; e += 256u) {
        probs[e] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic top-k selection on lane 0 (k <= 8, E <= 256 -> < 1 microsecond).
    if (tid == 0u) {
        float sum_k = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            float best_v = -1.0f;
            int best_e = 0;
            for (uint e = 0; e < p.E; ++e) {
                float v = probs[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = int(e);
                }
            }
            expert_ids[size_t(t) * p.top_k + k] = best_e;
            expert_weights[size_t(t) * p.top_k + k] = best_v;
            probs[best_e] = -2.0f;
            sum_k += best_v;
        }
        if (p.norm_topk_prob != 0u && sum_k > 0.0f) {
            float inv_k = 1.0f / sum_k;
            for (uint k = 0; k < p.top_k; ++k) {
                expert_weights[size_t(t) * p.top_k + k] *= inv_k;
            }
        }
    }
}

struct MoeLinearParams {
    uint T;
    uint top_k;
    uint K;
    uint N;
    uint bits;
    uint group_size;
    uint weight_dt;
    uint scale_dt;
    uint packed_cols;
    uint x_per_expert; // 0: X is [T, K] (gate/up), 1: X is [T, top_k, K] (down)
    uint gs_shift;
    uint use_tk_map;   // 0: tk = tgid.y (T=1), 1: tk = tk_map[tgid.y] (indirect tb==1 fast path!)
};

// Ultra-fast zero-barrier 4-bit active-expert gather (16w/lane -> 100% active at K=512!, 4 rows/SIMD).
// Supports both direct T=1 and indirect single-slot (tb==1) tiles from moe_group_experts!
// Grid: (ceil(N/8), num_slots, 1), Threadgroup: (32, 2, 1) -> 64 threads = 8 rows/TG.
kernel void moe_gather_4bit(
    const device float* X            [[buffer(0)]],
    const device int* expert_ids     [[buffer(1)]],
    const device uint* W             [[buffer(2)]],
    const device uchar* scales       [[buffer(3)]],
    const device uchar* biases       [[buffer(4)]],
    device float* Y                  [[buffer(5)]],
    const device uint* tk_map        [[buffer(6)]],
    constant MoeLinearParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid.x * 2u + simd_gid) * 4u;
    if (n0 >= p.N) return;
    uint tk = p.use_tk_map ? tk_map[tgid.y] : tgid.y;
    if (tk >= p.T * p.top_k) return;
    uint nr = min(4u, p.N - n0);

    uint t = tk / p.top_k;
    uint e = uint(expert_ids[tk]);
    uint packed_k = p.K >> 3;
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;

    const device float4* X4 = reinterpret_cast<const device float4*>(X + size_t(p.x_per_expert ? tk : t) * p.K);
    size_t r0 = size_t(e) * p.N + n0;
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = (nr > 1u) ? (w0 + packed_k) : w0;
    const device uint* w2 = (nr > 2u) ? (w0 + 2u * packed_k) : w0;
    const device uint* w3 = (nr > 3u) ? (w0 + 3u * packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (p.scale_dt == 2u) {
        const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
        const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint woff = c << 1;
            uint2 p0 = *reinterpret_cast<const device packed_uint2*>(w0 + woff);
            uint2 p1 = (nr > 1u) ? uint2(*reinterpret_cast<const device packed_uint2*>(w1 + woff)) : uint2(0u);
            uint2 p2 = (nr > 2u) ? uint2(*reinterpret_cast<const device packed_uint2*>(w2 + woff)) : uint2(0u);
            uint2 p3 = (nr > 3u) ? uint2(*reinterpret_cast<const device packed_uint2*>(w3 + woff)) : uint2(0u);
            half4 q0, q1, q2, q3;

            unpack_16x4bit(p0.x, p0.y, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            acc0 += bf16_to_f32(sc_p[sb0 + g]) * dq + bf16_to_f32(bi_p[sb0 + g]) * sx;
            if (nr > 1u) {
                unpack_16x4bit(p1.x, p1.y, q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + num_groups + g;
                acc1 += bf16_to_f32(sc_p[idx]) * dq + bf16_to_f32(bi_p[idx]) * sx;
            }
            if (nr > 2u) {
                unpack_16x4bit(p2.x, p2.y, q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + 2u * num_groups + g;
                acc2 += bf16_to_f32(sc_p[idx]) * dq + bf16_to_f32(bi_p[idx]) * sx;
            }
            if (nr > 3u) {
                unpack_16x4bit(p3.x, p3.y, q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + 3u * num_groups + g;
                acc3 += bf16_to_f32(sc_p[idx]) * dq + bf16_to_f32(bi_p[idx]) * sx;
            }
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint woff = c << 1;
            half4 q0, q1, q2, q3;

            unpack_16x4bit(w0[woff], w0[woff + 1u], q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            acc0 += load_dt(scales, sb0 + g, p.scale_dt) * dq + load_dt(biases, sb0 + g, p.scale_dt) * sx;
            if (nr > 1u) {
                unpack_16x4bit(w1[woff], w1[woff + 1u], q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + num_groups + g;
                acc1 += load_dt(scales, idx, p.scale_dt) * dq + load_dt(biases, idx, p.scale_dt) * sx;
            }
            if (nr > 2u) {
                unpack_16x4bit(w2[woff], w2[woff + 1u], q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + 2u * num_groups + g;
                acc2 += load_dt(scales, idx, p.scale_dt) * dq + load_dt(biases, idx, p.scale_dt) * sx;
            }
            if (nr > 3u) {
                unpack_16x4bit(w3[woff], w3[woff + 1u], q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                size_t idx = sb0 + 3u * num_groups + g;
                acc3 += load_dt(scales, idx, p.scale_dt) * dq + load_dt(biases, idx, p.scale_dt) * sx;
            }
        }
    }
    float s0 = simd_sum(acc0); if (lane == 0u) Y[size_t(tk) * p.N + n0] = s0;
    if (nr > 1u) { float s1 = simd_sum(acc1); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 1u] = s1; }
    if (nr > 2u) { float s2 = simd_sum(acc2); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 2u] = s2; }
    if (nr > 3u) { float s3 = simd_sum(acc3); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 3u] = s3; }
}

// Fused 4-bit MoE gate_proj + up_proj + SwiGLU (16w/lane packed_uint2, single shared X load,
// 2 rows/SIMD x 2 SIMDs/TG = 4 rows/TG). Supports both direct T=1 and indirect single-slot (tb==1) tiles!
// Grid: (ceil(N/4), num_slots, 1), Threadgroup: (32, 2, 1) -> 64 threads.
kernel void moe_gate_up_swiglu_4bit(
    const device float* X            [[buffer(0)]],
    const device int* expert_ids     [[buffer(1)]],
    const device uint* Wg            [[buffer(2)]],
    const device uchar* Sg           [[buffer(3)]],
    const device uchar* Bg           [[buffer(4)]],
    const device uint* Wu            [[buffer(5)]],
    const device uchar* Su           [[buffer(6)]],
    const device uchar* Bu           [[buffer(7)]],
    device float* Y                  [[buffer(8)]],
    const device uint* tk_map        [[buffer(9)]],
    constant MoeLinearParams& p      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid.x * 2u + simd_gid) * 2u;
    if (n0 >= p.N) return;
    uint tk = p.use_tk_map ? tk_map[tgid.y] : tgid.y;
    if (tk >= p.T * p.top_k) return;
    bool has1 = (n0 + 1u < p.N);

    uint t = tk / p.top_k;
    uint e = uint(expert_ids[tk]);
    uint packed_k = p.K >> 3;
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;

    const device float4* X4 = reinterpret_cast<const device float4*>(X + size_t(t) * p.K);
    size_t r0 = size_t(e) * p.N + n0;
    const device uint* wg0 = Wg + r0 * packed_k;
    const device uint* wu0 = Wu + r0 * packed_k;
    size_t sb0 = r0 * num_groups;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    if (p.scale_dt == 2u) {
        const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
        const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
        const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
        const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint grp = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint woff = c << 1;
            uint2 pg0 = *reinterpret_cast<const device packed_uint2*>(wg0 + woff);
            uint2 pu0 = *reinterpret_cast<const device packed_uint2*>(wu0 + woff);
            uint2 pg1 = has1 ? uint2(*reinterpret_cast<const device packed_uint2*>(wg0 + packed_k + woff)) : uint2(0u);
            uint2 pu1 = has1 ? uint2(*reinterpret_cast<const device packed_uint2*>(wu0 + packed_k + woff)) : uint2(0u);
            half4 q0, q1, q2, q3;

            unpack_16x4bit(pg0.x, pg0.y, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            g0 += bf16_to_f32(sgp[sb0 + grp]) * dq + bf16_to_f32(bgp[sb0 + grp]) * sx;
            unpack_16x4bit(pu0.x, pu0.y, q0, q1, q2, q3);
            dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            u0 += bf16_to_f32(sup[sb0 + grp]) * dq + bf16_to_f32(bup[sb0 + grp]) * sx;
            if (has1) {
                size_t idx = sb0 + num_groups + grp;
                unpack_16x4bit(pg1.x, pg1.y, q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                g1 += bf16_to_f32(sgp[idx]) * dq + bf16_to_f32(bgp[idx]) * sx;
                unpack_16x4bit(pu1.x, pu1.y, q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                u1 += bf16_to_f32(sup[idx]) * dq + bf16_to_f32(bup[idx]) * sx;
            }
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint grp = (c << 4) >> p.gs_shift;
            const device float4* x_c = X4 + (c << 2);
            float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
            float4 xs = (x0 + x1) + (x2 + x3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint woff = c << 1;
            half4 q0, q1, q2, q3;

            unpack_16x4bit(wg0[woff], wg0[woff + 1u], q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            g0 += load_dt(Sg, sb0 + grp, p.scale_dt) * dq + load_dt(Bg, sb0 + grp, p.scale_dt) * sx;
            unpack_16x4bit(wu0[woff], wu0[woff + 1u], q0, q1, q2, q3);
            dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            u0 += load_dt(Su, sb0 + grp, p.scale_dt) * dq + load_dt(Bu, sb0 + grp, p.scale_dt) * sx;
            if (has1) {
                size_t idx = sb0 + num_groups + grp;
                unpack_16x4bit(wg0[packed_k + woff], wg0[packed_k + woff + 1u], q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                g1 += load_dt(Sg, idx, p.scale_dt) * dq + load_dt(Bg, idx, p.scale_dt) * sx;
                unpack_16x4bit(wu0[packed_k + woff], wu0[packed_k + woff + 1u], q0, q1, q2, q3);
                dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
                u1 += load_dt(Su, idx, p.scale_dt) * dq + load_dt(Bu, idx, p.scale_dt) * sx;
            }
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0u) Y[size_t(tk) * p.N + n0] = act_silu(g0) * u0;
    if (has1) {
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) Y[size_t(tk) * p.N + n0 + 1u] = act_silu(g1) * u1;
    }
}

// Ultra-fast zero-barrier 8-bit active-expert gather (8w/lane, 4 rows/SIMD x 2 SIMDs/TG = 8 rows/TG).
kernel void moe_gather_8bit(
    const device float* X            [[buffer(0)]],
    const device int* expert_ids     [[buffer(1)]],
    const device uint* W             [[buffer(2)]],
    const device uchar* scales       [[buffer(3)]],
    const device uchar* biases       [[buffer(4)]],
    device float* Y                  [[buffer(5)]],
    const device uint* tk_map        [[buffer(6)]],
    constant MoeLinearParams& p      [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid.x * 2u + simd_gid) * 4u;
    if (n0 >= p.N) return;
    uint tk = p.use_tk_map ? tk_map[tgid.y] : tgid.y;
    if (tk >= p.T * p.top_k) return;
    uint nr = min(4u, p.N - n0);

    uint t = tk / p.top_k;
    uint e = uint(expert_ids[tk]);
    uint packed_k = p.K >> 2;
    uint chunks8 = p.K >> 3;
    uint num_groups = p.K >> p.gs_shift;

    const device float4* X4 = reinterpret_cast<const device float4*>(X + size_t(p.x_per_expert ? tk : t) * p.K);
    size_t r0 = size_t(e) * p.N + n0;
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = (nr > 1u) ? (w0 + packed_k) : w0;
    const device uint* w2 = (nr > 2u) ? (w0 + 2u * packed_k) : w0;
    const device uint* w3 = (nr > 3u) ? (w0 + 3u * packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    for (uint c = lane; c < chunks8; c += 32u) {
        uint g = (c << 3) >> p.gs_shift;
        const device float4* x_c = X4 + (c << 1);
        float4 x0 = x_c[0], x1 = x_c[1];
        float4 xs = x0 + x1;
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint woff = c << 1;
        half4 q0, q1;

        {
            unpack_8x8bit(w0[woff], w0[woff + 1u], q0, q1);
            float dq = dot(x0, float4(q0)) + dot(x1, float4(q1));
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);
            acc0 += sc * dq + bi * sx;
        }
        if (nr > 1u) {
            unpack_8x8bit(w1[woff], w1[woff + 1u], q0, q1);
            float dq = dot(x0, float4(q0)) + dot(x1, float4(q1));
            size_t idx = sb0 + num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc1 += sc * dq + bi * sx;
        }
        if (nr > 2u) {
            unpack_8x8bit(w2[woff], w2[woff + 1u], q0, q1);
            float dq = dot(x0, float4(q0)) + dot(x1, float4(q1));
            size_t idx = sb0 + 2u * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc2 += sc * dq + bi * sx;
        }
        if (nr > 3u) {
            unpack_8x8bit(w3[woff], w3[woff + 1u], q0, q1);
            float dq = dot(x0, float4(q0)) + dot(x1, float4(q1));
            size_t idx = sb0 + 3u * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc3 += sc * dq + bi * sx;
        }
    }
    float s0 = simd_sum(acc0); if (lane == 0u) Y[size_t(tk) * p.N + n0] = s0;
    if (nr > 1u) { float s1 = simd_sum(acc1); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 1u] = s1; }
    if (nr > 2u) { float s2 = simd_sum(acc2); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 2u] = s2; }
    if (nr > 3u) { float s3 = simd_sum(acc3); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 3u] = s3; }
}

struct MoeGroupParams {
    uint T;
    uint E;
    uint top_k;
    uint tile_max;          // <= 4 for FP32 grouped tiles
    uint mma_min;           // >= 5 for Prefill MMA tiles (0 disables MMA bucket -> exact FP32!)
    uint mma_tile_max;      // <= 16 for BM=16 MMA tiles
    uint s_grid_x_gu4;      // div_up(I_moe, 4) for zero-SRAM tb==1 fast path
    uint s_grid_x_gu_sep;   // div_up(I_moe, 8)
    uint s_grid_x_down;     // div_up(D, 8)
    uint m_grid_x_gu4;      // div_up(I_moe, 8) for SRAM-staged tb in 2..4 path
    uint m_grid_x_gu_sep;   // div_up(I_moe, 16)
    uint m_grid_x_down;     // div_up(D, 16)
    uint a_grid_x_gu4;      // div_up(I_moe, 32) for BM=16, BN=32 fused gate+up MMA path
    uint a_grid_x_gu_sep;   // div_up(I_moe, 64) for BM=16, BN=64 MMA path
    uint a_grid_x_down;     // div_up(D, 64)
};

// Groups active (token, slot) pairs by expert_id and partitions them into up to 3 disjoint buckets:
//   - mma_tiles[0..num_mma-1]:      hot prefill experts (tb in mma_min..16) -> hardware MMA!
//   - multi_tiles[0..num_multi-1]:  medium experts (tb in 2..4) -> SRAM weight-reuse FP32 kernel!
//   - single_tk[0..num_single-1]:   singletons (tb == 1) -> zero-SRAM peak-bandwidth kernel!
// Emits 9 indirect dispatch args (3 single + 3 multi + 3 mma = 36 uints) with zero CPU sync.
kernel void moe_group_experts(
    const device int* expert_ids     [[buffer(0)]],
    device uint* sorted_tk           [[buffer(1)]],
    device uint* single_tk           [[buffer(2)]],
    device uint* tile_expert         [[buffer(3)]],
    device uint* tile_offset         [[buffer(4)]],
    device uint* tile_count          [[buffer(5)]],
    device uint* mma_tile_expert     [[buffer(6)]],
    device uint* mma_tile_offset     [[buffer(7)]],
    device uint* mma_tile_count      [[buffer(8)]],
    device uint* indirect_args       [[buffer(9)]], // 9 x 16B padded (36 uints)
    constant MoeGroupParams& p       [[buffer(10)]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint e_start[512];
    threadgroup uint e_count[512];

    uint M = p.T * p.top_k;
    for (uint e = tid; e < p.E; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tk = tid; tk < M; tk += 256u) {
        uint e = uint(expert_ids[tk]);
        if (e < p.E) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur_off = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            e_start[e] = cur_off;
            e_count[e] = c;
            atomic_store_explicit(&cursors[e], cur_off, memory_order_relaxed);
            cur_off += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tk = tid; tk < M; tk += 256u) {
        uint e = uint(expert_ids[tk]);
        if (e < p.E) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_tk[dst] = tk;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint num_single = 0u;
        uint num_multi = 0u;
        uint num_mma = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            uint c = e_count[e];
            if (c == 0u) continue;
            uint sub_off = e_start[e];
            uint rem = c;
            if (p.mma_min > 0u) {
                while (rem >= p.mma_min) {
                    uint take = min(rem, p.mma_tile_max);
                    mma_tile_expert[num_mma] = e;
                    mma_tile_offset[num_mma] = sub_off;
                    mma_tile_count[num_mma] = take;
                    ++num_mma;
                    sub_off += take;
                    rem -= take;
                }
            }
            while (rem >= 2u) {
                uint take = min(rem, p.tile_max);
                tile_expert[num_multi] = e;
                tile_offset[num_multi] = sub_off;
                tile_count[num_multi] = take;
                ++num_multi;
                sub_off += take;
                rem -= take;
            }
            if (rem == 1u) {
                single_tk[num_single++] = sorted_tk[sub_off];
            }
        }
        // Single-slot (tb == 1) indirect args at byte offsets 0, 16, 32:
        indirect_args[0]  = p.s_grid_x_gu4;    indirect_args[1]  = num_single; indirect_args[2]  = 1u; indirect_args[3]  = 0u;
        indirect_args[4]  = p.s_grid_x_gu_sep; indirect_args[5]  = num_single; indirect_args[6]  = 1u; indirect_args[7]  = 0u;
        indirect_args[8]  = p.s_grid_x_down;   indirect_args[9]  = num_single; indirect_args[10] = 1u; indirect_args[11] = 0u;
        // Multi-slot (tb in 2..4) indirect args at byte offsets 48, 64, 80:
        indirect_args[12] = p.m_grid_x_gu4;    indirect_args[13] = num_multi;  indirect_args[14] = 1u; indirect_args[15] = 0u;
        indirect_args[16] = p.m_grid_x_gu_sep; indirect_args[17] = num_multi;  indirect_args[18] = 1u; indirect_args[19] = 0u;
        indirect_args[20] = p.m_grid_x_down;   indirect_args[21] = num_multi;  indirect_args[22] = 1u; indirect_args[23] = 0u;
        // MMA-slot (tb in mma_min..16) indirect args at byte offsets 96, 112, 128:
        indirect_args[24] = p.a_grid_x_gu4;    indirect_args[25] = num_mma;    indirect_args[26] = 1u; indirect_args[27] = 0u;
        indirect_args[28] = p.a_grid_x_gu_sep; indirect_args[29] = num_mma;    indirect_args[30] = 1u; indirect_args[31] = 0u;
        indirect_args[32] = p.a_grid_x_down;   indirect_args[33] = num_mma;    indirect_args[34] = 1u; indirect_args[35] = 0u;
    }
}

// Aliased SRAM for Prefill MoE MMA with +8 half bank-conflict-free row skew (6.25 KB total -> high TG residency!):
union MoeGuMmaSmem {
    struct {
        half As[16 * 40];
        half Bg[32 * 40];
        half Bu[32 * 40];
    } ab;
    struct {
        float Cg[16 * 32];
        float Cu[16 * 32];
    } c;
};

// Hardware simdgroup_half8x8 MMA fused 4-bit MoE gate+up+SwiGLU for hot prefill tiles (tb in 5..16).
// BM=16, BN=32, BK=32, 4 SIMDs (128 threads), 5 KB SRAM.
// Grid (indirect): (ceil(N/32), num_mma, 1), Threadgroup: (128, 1, 1).
kernel void moe_gate_up_swiglu_4bit_mma(
    const device float* X            [[buffer(0)]],
    const device uint* sorted_tk     [[buffer(1)]],
    const device uint* tile_expert   [[buffer(2)]],
    const device uint* tile_offset   [[buffer(3)]],
    const device uint* tile_count    [[buffer(4)]],
    const device uint* Wg            [[buffer(5)]],
    const device uchar* Sg           [[buffer(6)]],
    const device uchar* Bg           [[buffer(7)]],
    const device uint* Wu            [[buffer(8)]],
    const device uchar* Su           [[buffer(9)]],
    const device uchar* Bu           [[buffer(10)]],
    device float* Y                  [[buffer(11)]],
    constant MoeLinearParams& p      [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup MoeGuMmaSmem smem;
    threadgroup uint tks[16];
    threadgroup uint xrows[16];

    uint tile_id = tgid.y;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = tk / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;

    uint packed_k = p.K >> 3;
    uint num_groups = p.K >> p.gs_shift;
    uint row_w = tid >> 2;  // 0..31
    uint u_w = tid & 3u;    // 0..3
    uint n_abs = n0 + row_w;
    bool valid_w = (n_abs < p.N);
    size_t r_w = valid_w ? (size_t(e) * p.N + n_abs) : 0u;
    size_t w_row_base = r_w * packed_k;
    size_t sb_row_base = r_w * num_groups;

    uint sg_n = simd_gid * 8u; // 4 SIMDs cover 32 cols; each handles 16x8 = two 8x8 tiles for gate & up
    simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
    const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
    const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
    const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);

    uint am = tid >> 3;        // 0..15
    uint ak = (tid & 7u) * 4u; // 0..28

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup half* a_dst = smem.ab.As + am * 40u + ak;
        if (am < tb) {
            float4 v = *reinterpret_cast<const device float4*>(X + size_t(xrows[am]) * p.K + k0 + ak);
            a_dst[0] = half(v.x); a_dst[1] = half(v.y); a_dst[2] = half(v.z); a_dst[3] = half(v.w);
        } else {
            a_dst[0] = half(0.0h); a_dst[1] = half(0.0h); a_dst[2] = half(0.0h); a_dst[3] = half(0.0h);
        }

        threadgroup half* bg_dst = smem.ab.Bg + row_w * 40u + u_w * 8u;
        threadgroup half* bu_dst = smem.ab.Bu + row_w * 40u + u_w * 8u;
        if (valid_w) {
            uint g = k0 >> p.gs_shift;
            uint pg = Wg[w_row_base + (k0 >> 3) + u_w];
            uint pu = Wu[w_row_base + (k0 >> 3) + u_w];
            float scg = (p.scale_dt == 2u) ? bf16_to_f32(sgp[sb_row_base + g]) : load_dt(Sg, sb_row_base + g, p.scale_dt);
            float big = (p.scale_dt == 2u) ? bf16_to_f32(bgp[sb_row_base + g]) : load_dt(Bg, sb_row_base + g, p.scale_dt);
            float scu = (p.scale_dt == 2u) ? bf16_to_f32(sup[sb_row_base + g]) : load_dt(Su, sb_row_base + g, p.scale_dt);
            float biu = (p.scale_dt == 2u) ? bf16_to_f32(bup[sb_row_base + g]) : load_dt(Bu, sb_row_base + g, p.scale_dt);
            half hscg = half(scg), hbig = half(big), hscu = half(scu), hbiu = half(biu);
            ushort lg = ushort(pg), hg = ushort(pg >> 16);
            bg_dst[0] = half(lg & 0xFu) * hscg + hbig;
            bg_dst[1] = half((lg >> 4) & 0xFu) * hscg + hbig;
            bg_dst[2] = half((lg >> 8) & 0xFu) * hscg + hbig;
            bg_dst[3] = half((lg >> 12) & 0xFu) * hscg + hbig;
            bg_dst[4] = half(hg & 0xFu) * hscg + hbig;
            bg_dst[5] = half((hg >> 4) & 0xFu) * hscg + hbig;
            bg_dst[6] = half((hg >> 8) & 0xFu) * hscg + hbig;
            bg_dst[7] = half((hg >> 12) & 0xFu) * hscg + hbig;
            ushort lu = ushort(pu), hu = ushort(pu >> 16);
            bu_dst[0] = half(lu & 0xFu) * hscu + hbiu;
            bu_dst[1] = half((lu >> 4) & 0xFu) * hscu + hbiu;
            bu_dst[2] = half((lu >> 8) & 0xFu) * hscu + hbiu;
            bu_dst[3] = half((lu >> 12) & 0xFu) * hscu + hbiu;
            bu_dst[4] = half(hu & 0xFu) * hscu + hbiu;
            bu_dst[5] = half((hu >> 4) & 0xFu) * hscu + hbiu;
            bu_dst[6] = half((hu >> 8) & 0xFu) * hscu + hbiu;
            bu_dst[7] = half((hu >> 12) & 0xFu) * hscu + hbiu;
        } else {
            for (uint i = 0; i < 8u; ++i) { bg_dst[i] = half(0.0h); bu_dst[i] = half(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, bg, bu;
            simdgroup_load(a0, smem.ab.As, 40, ulong2(ks, 0u), false);
            simdgroup_load(a1, smem.ab.As, 40, ulong2(ks, 8u), false);
            simdgroup_load(bg, smem.ab.Bg, 40, ulong2(ks, sg_n), true);
            simdgroup_load(bu, smem.ab.Bu, 40, ulong2(ks, sg_n), true);
            simdgroup_multiply_accumulate(g0, a0, bg, g0);
            simdgroup_multiply_accumulate(g1, a1, bg, g1);
            simdgroup_multiply_accumulate(u0, a0, bu, u0);
            simdgroup_multiply_accumulate(u1, a1, bu, u1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(g0, smem.c.Cg, 32, ulong2(sg_n, 0u), false);
    simdgroup_store(g1, smem.c.Cg, 32, ulong2(sg_n, 8u), false);
    simdgroup_store(u0, smem.c.Cu, 32, ulong2(sg_n, 0u), false);
    simdgroup_store(u1, smem.c.Cu, 32, ulong2(sg_n, 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 16u * 32u; i += 128u) {
        uint cm = i >> 5;
        uint cn = i & 31u;
        if (cm < tb && n0 + cn < p.N) {
            Y[size_t(tks[cm]) * p.N + (n0 + cn)] = act_silu(smem.c.Cg[i]) * smem.c.Cu[i];
        }
    }
}

union MoeGatherMmaSmem {
    struct {
        half As[16 * 40];
        half Bs[64 * 40];
    } ab;
    float Cs[16 * 64];
};

// Hardware simdgroup_half8x8 MMA 4-bit MoE projection (down_proj / unfused gate/up) for hot prefill tiles (tb in 5..16).
// BM=16, BN=64, BK=32, 8 SIMDs (256 threads), 5 KB SRAM.
// Grid (indirect): (ceil(N/64), num_mma, 1), Threadgroup: (256, 1, 1).
kernel void moe_gather_4bit_mma(
    const device float* X            [[buffer(0)]],
    const device uint* sorted_tk     [[buffer(1)]],
    const device uint* tile_expert   [[buffer(2)]],
    const device uint* tile_offset   [[buffer(3)]],
    const device uint* tile_count    [[buffer(4)]],
    const device uint* W             [[buffer(5)]],
    const device uchar* scales       [[buffer(6)]],
    const device uchar* biases       [[buffer(7)]],
    device float* Y                  [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup MoeGatherMmaSmem smem;
    threadgroup uint tks[16];
    threadgroup uint xrows[16];

    uint tile_id = tgid.y;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = p.x_per_expert ? tk : (tk / p.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    uint packed_k = p.K >> 3;
    uint num_groups = p.K >> p.gs_shift;
    uint row_w = tid >> 2;  // 0..63
    uint u_w = tid & 3u;    // 0..3
    uint n_abs = n0 + row_w;
    bool valid_w = (n_abs < p.N);
    size_t r_w = valid_w ? (size_t(e) * p.N + n_abs) : 0u;
    size_t w_row_base = r_w * packed_k;
    size_t sb_row_base = r_w * num_groups;

    uint sg_m = (simd_gid >> 2) * 8u;  // 0 or 8
    uint sg_n = (simd_gid & 3u) * 16u; // 0, 16, 32, 48
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint am = tid >> 3;        // 0..31 (only 0..15 load As)
    uint ak = (tid & 7u) * 4u; // 0..28

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (am < 16u) {
            threadgroup half* a_dst = smem.ab.As + am * 40u + ak;
            if (am < tb) {
                float4 v = *reinterpret_cast<const device float4*>(X + size_t(xrows[am]) * p.K + k0 + ak);
                a_dst[0] = half(v.x); a_dst[1] = half(v.y); a_dst[2] = half(v.z); a_dst[3] = half(v.w);
            } else {
                a_dst[0] = half(0.0h); a_dst[1] = half(0.0h); a_dst[2] = half(0.0h); a_dst[3] = half(0.0h);
            }
        }

        threadgroup half* b_dst = smem.ab.Bs + row_w * 40u + u_w * 8u;
        if (valid_w) {
            uint packed = W[w_row_base + (k0 >> 3) + u_w];
            uint g = k0 >> p.gs_shift;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g]) : load_dt(scales, sb_row_base + g, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g]) : load_dt(biases, sb_row_base + g, p.scale_dt);
            half hsc = half(sc), hbi = half(bi);
            ushort lo = ushort(packed), hi = ushort(packed >> 16);
            b_dst[0] = half(lo & 0xFu) * hsc + hbi;
            b_dst[1] = half((lo >> 4) & 0xFu) * hsc + hbi;
            b_dst[2] = half((lo >> 8) & 0xFu) * hsc + hbi;
            b_dst[3] = half((lo >> 12) & 0xFu) * hsc + hbi;
            b_dst[4] = half(hi & 0xFu) * hsc + hbi;
            b_dst[5] = half((hi >> 4) & 0xFu) * hsc + hbi;
            b_dst[6] = half((hi >> 8) & 0xFu) * hsc + hbi;
            b_dst[7] = half((hi >> 12) & 0xFu) * hsc + hbi;
        } else {
            for (uint i = 0; i < 8u; ++i) b_dst[i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, smem.ab.As, 40, ulong2(ks, sg_m), false);
            simdgroup_load(b0, smem.ab.Bs, 40, ulong2(ks, sg_n), true);
            simdgroup_load(b1, smem.ab.Bs, 40, ulong2(ks, sg_n + 8u), true);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c0, smem.Cs, 64, ulong2(sg_n, sg_m), false);
    simdgroup_store(c1, smem.Cs, 64, ulong2(sg_n + 8u, sg_m), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 16u * 64u; i += 256u) {
        uint cm = i >> 6;
        uint cn = i & 63u;
        if (cm < tb && n0 + cn < p.N) {
            Y[size_t(tks[cm]) * p.N + (n0 + cn)] = smem.Cs[i];
        }
    }
}

// SRAM-staged grouped fused 4-bit MoE gate+up+SwiGLU for multi-token tiles (tb in 2..4, BK=256 4 KB SRAM, exact FP32).
// Grid (indirect): (ceil(N/8), num_multi, 1), Threadgroup: (32, 8, 1) -> 256 threads = 8 rows/TG (1 row/SIMD).
kernel void moe_gate_up_swiglu_4bit_grouped(
    const device float* X            [[buffer(0)]],
    const device uint* sorted_tk     [[buffer(1)]],
    const device uint* tile_expert   [[buffer(2)]],
    const device uint* tile_offset   [[buffer(3)]],
    const device uint* tile_count    [[buffer(4)]],
    const device uint* Wg            [[buffer(5)]],
    const device uchar* Sg           [[buffer(6)]],
    const device uchar* Bg           [[buffer(7)]],
    const device uint* Wu            [[buffer(8)]],
    const device uchar* Su           [[buffer(9)]],
    const device uchar* Bu           [[buffer(10)]],
    device float* Y                  [[buffer(11)]],
    constant MoeLinearParams& p      [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid.y;

    threadgroup float4 Xs[4 * 64];
    threadgroup uint tks[4];
    threadgroup uint xrows[4];

    uint tid = simd_gid * 32u + lane;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = tk / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = tgid.x * 8u + simd_gid;
    bool valid = (n < p.N);
    uint packed_k = p.K >> 3;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid ? (size_t(e) * p.N + n) : 0u;
    const device uint* wg = Wg + r0 * packed_k;
    const device uint* wu = Wu + r0 * packed_k;
    size_t sb = r0 * num_groups;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
    const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
    const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
    const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);

    uint ld_row = tid >> 6;
    uint ld_f4 = tid & 63u;
    uint ld_k = ld_f4 * 4u;
    uint sw_ld = ld_row * 64u + swizzle_f4(ld_f4);
    uint i0 = swizzle_f4(lane * 2u);
    uint i1 = swizzle_f4(lane * 2u + 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 256u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            Xs[sw_ld] = *reinterpret_cast<const device float4*>(X + size_t(xrows[ld_row]) * p.K + k0 + ld_k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 8u;
        if (valid && k_abs < p.K) {
            uint u_idx = k_abs >> 3;
            uint grp = k_abs >> p.gs_shift;
            float scg = (p.scale_dt == 2u) ? bf16_to_f32(sgp[sb + grp]) : load_dt(Sg, sb + grp, p.scale_dt);
            float big = (p.scale_dt == 2u) ? bf16_to_f32(bgp[sb + grp]) : load_dt(Bg, sb + grp, p.scale_dt);
            float scu = (p.scale_dt == 2u) ? bf16_to_f32(sup[sb + grp]) : load_dt(Su, sb + grp, p.scale_dt);
            float biu = (p.scale_dt == 2u) ? bf16_to_f32(bup[sb + grp]) : load_dt(Bu, sb + grp, p.scale_dt);
            float4 wlg, whg, wlu, whu;
            dequant_8x4bit(wg[u_idx], scg, big, wlg, whg);
            dequant_8x4bit(wu[u_idx], scu, biu, wlu, whu);

            { float4 xl = Xs[0u * 64u + i0], xh = Xs[0u * 64u + i1]; g0 += dot(xl, wlg) + dot(xh, whg); u0 += dot(xl, wlu) + dot(xh, whu); }
            if (tb > 1u) { float4 xl = Xs[1u * 64u + i0], xh = Xs[1u * 64u + i1]; g1 += dot(xl, wlg) + dot(xh, whg); u1 += dot(xl, wlu) + dot(xh, whu); }
            if (tb > 2u) { float4 xl = Xs[2u * 64u + i0], xh = Xs[2u * 64u + i1]; g2 += dot(xl, wlg) + dot(xh, whg); u2 += dot(xl, wlu) + dot(xh, whu); }
            if (tb > 3u) { float4 xl = Xs[3u * 64u + i0], xh = Xs[3u * 64u + i1]; g3 += dot(xl, wlg) + dot(xh, whg); u3 += dot(xl, wlu) + dot(xh, whu); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        { float sg = simd_sum(g0), su = simd_sum(u0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n] = act_silu(sg) * su; }
        if (tb > 1u) { float sg = simd_sum(g1), su = simd_sum(u1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n] = act_silu(sg) * su; }
        if (tb > 2u) { float sg = simd_sum(g2), su = simd_sum(u2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n] = act_silu(sg) * su; }
        if (tb > 3u) { float sg = simd_sum(g3), su = simd_sum(u3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n] = act_silu(sg) * su; }
    }
}

// SRAM-staged grouped 4-bit active-expert gather for multi-token tiles (tb in 2..4, BK=256 4 KB SRAM, exact FP32).
// Grid (indirect): (ceil(N/16), num_multi, 1), Threadgroup: (32, 8, 1) -> 256 threads = 16 rows/TG (2 rows/SIMD).
kernel void moe_gather_4bit_grouped(
    const device float* X            [[buffer(0)]],
    const device uint* sorted_tk     [[buffer(1)]],
    const device uint* tile_expert   [[buffer(2)]],
    const device uint* tile_offset   [[buffer(3)]],
    const device uint* tile_count    [[buffer(4)]],
    const device uint* W             [[buffer(5)]],
    const device uchar* scales       [[buffer(6)]],
    const device uchar* biases       [[buffer(7)]],
    device float* Y                  [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid.y;

    threadgroup float4 Xs[4 * 64];
    threadgroup uint tks[4];
    threadgroup uint xrows[4];

    uint tid = simd_gid * 32u + lane;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = p.x_per_expert ? tk : (tk / p.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n0 = (tgid.x * 8u + simd_gid) * 2u;
    bool valid0 = (n0 < p.N);
    bool valid1 = (n0 + 1u < p.N);
    uint packed_k = p.K >> 3;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid0 ? (size_t(e) * p.N + n0) : 0u;
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = valid1 ? (w0 + packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint ld_row = tid >> 6;
    uint ld_f4 = tid & 63u;
    uint ld_k = ld_f4 * 4u;
    uint sw_ld = ld_row * 64u + swizzle_f4(ld_f4);
    uint i0 = swizzle_f4(lane * 2u);
    uint i1 = swizzle_f4(lane * 2u + 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 256u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            Xs[sw_ld] = *reinterpret_cast<const device float4*>(X + size_t(xrows[ld_row]) * p.K + k0 + ld_k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 8u;
        if (valid0 && k_abs < p.K) {
            uint u_idx = k_abs >> 3;
            uint g = k_abs >> p.gs_shift;
            float sc0 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi0 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);
            float4 wl0, wh0;
            dequant_8x4bit(w0[u_idx], sc0, bi0, wl0, wh0);

            float4 wl1 = float4(0.0f), wh1 = float4(0.0f);
            if (valid1) {
                size_t idx = sb0 + num_groups + g;
                float sc1 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
                float bi1 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
                dequant_8x4bit(w1[u_idx], sc1, bi1, wl1, wh1);
            }

            { float4 xl = Xs[0u * 64u + i0], xh = Xs[0u * 64u + i1]; a0 += dot(xl, wl0) + dot(xh, wh0); b0 += dot(xl, wl1) + dot(xh, wh1); }
            if (tb > 1u) { float4 xl = Xs[1u * 64u + i0], xh = Xs[1u * 64u + i1]; a1 += dot(xl, wl0) + dot(xh, wh0); b1 += dot(xl, wl1) + dot(xh, wh1); }
            if (tb > 2u) { float4 xl = Xs[2u * 64u + i0], xh = Xs[2u * 64u + i1]; a2 += dot(xl, wl0) + dot(xh, wh0); b2 += dot(xl, wl1) + dot(xh, wh1); }
            if (tb > 3u) { float4 xl = Xs[3u * 64u + i0], xh = Xs[3u * 64u + i1]; a3 += dot(xl, wl0) + dot(xh, wh0); b3 += dot(xl, wl1) + dot(xh, wh1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid0) {
        { float s = simd_sum(a0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n0] = s; }
        if (tb > 1u) { float s = simd_sum(a1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n0] = s; }
        if (tb > 2u) { float s = simd_sum(a2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n0] = s; }
        if (tb > 3u) { float s = simd_sum(a3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n0] = s; }
    }
    if (valid1) {
        { float s = simd_sum(b0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n0 + 1u] = s; }
        if (tb > 1u) { float s = simd_sum(b1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n0 + 1u] = s; }
        if (tb > 2u) { float s = simd_sum(b2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n0 + 1u] = s; }
        if (tb > 3u) { float s = simd_sum(b3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n0 + 1u] = s; }
    }
}

// SRAM-staged grouped 8-bit active-expert gather for multi-token tiles (tb in 2..4, BK=128 2 KB SRAM, exact FP32).
// Grid (indirect): (ceil(N/16), num_multi, 1), Threadgroup: (32, 8, 1) -> 256 threads = 16 rows/TG (2 rows/SIMD).
kernel void moe_gather_8bit_grouped(
    const device float* X            [[buffer(0)]],
    const device uint* sorted_tk     [[buffer(1)]],
    const device uint* tile_expert   [[buffer(2)]],
    const device uint* tile_offset   [[buffer(3)]],
    const device uint* tile_count    [[buffer(4)]],
    const device uint* W             [[buffer(5)]],
    const device uchar* scales       [[buffer(6)]],
    const device uchar* biases       [[buffer(7)]],
    device float* Y                  [[buffer(8)]],
    constant MoeLinearParams& p      [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid.y;

    threadgroup float Xs[4 * 128];
    threadgroup uint tks[4];
    threadgroup uint xrows[4];

    uint tid = simd_gid * 32u + lane;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = p.x_per_expert ? tk : (tk / p.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n0 = (tgid.x * 8u + simd_gid) * 2u;
    bool valid0 = (n0 < p.N);
    bool valid1 = (n0 + 1u < p.N);
    uint packed_k = p.K >> 2;
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid0 ? (size_t(e) * p.N + n0) : 0u;
    const device uint* w0 = W + r0 * packed_k;
    const device uint* w1 = valid1 ? (w0 + packed_k) : w0;
    size_t sb0 = r0 * num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint ld_row = tid >> 6;
    uint ld_k = (tid & 63u) * 2u;

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            const device float2* src = reinterpret_cast<const device float2*>(
                X + size_t(xrows[ld_row]) * p.K + k0 + ld_k);
            *reinterpret_cast<threadgroup float2*>(Xs + ld_row * 128u + ld_k) = *src;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 4u;
        if (valid0 && k_abs < p.K) {
            uint u_idx = k_abs >> 2;
            uint g = k_abs >> p.gs_shift;
            float sc0 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi0 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);
            float4 wf0 = dequant_4x8bit(w0[u_idx], sc0, bi0);

            float4 wf1 = float4(0.0f);
            if (valid1) {
                size_t idx = sb0 + num_groups + g;
                float sc1 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
                float bi1 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
                wf1 = dequant_4x8bit(w1[u_idx], sc1, bi1);
            }

            uint xoff = lane * 4u;
            { float4 xv = *reinterpret_cast<const threadgroup float4*>(Xs + 0u * 128u + xoff); a0 += dot(xv, wf0); b0 += dot(xv, wf1); }
            if (tb > 1u) { float4 xv = *reinterpret_cast<const threadgroup float4*>(Xs + 1u * 128u + xoff); a1 += dot(xv, wf0); b1 += dot(xv, wf1); }
            if (tb > 2u) { float4 xv = *reinterpret_cast<const threadgroup float4*>(Xs + 2u * 128u + xoff); a2 += dot(xv, wf0); b2 += dot(xv, wf1); }
            if (tb > 3u) { float4 xv = *reinterpret_cast<const threadgroup float4*>(Xs + 3u * 128u + xoff); a3 += dot(xv, wf0); b3 += dot(xv, wf1); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid0) {
        { float s = simd_sum(a0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n0] = s; }
        if (tb > 1u) { float s = simd_sum(a1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n0] = s; }
        if (tb > 2u) { float s = simd_sum(a2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n0] = s; }
        if (tb > 3u) { float s = simd_sum(a3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n0] = s; }
    }
    if (valid1) {
        { float s = simd_sum(b0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n0 + 1u] = s; }
        if (tb > 1u) { float s = simd_sum(b1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n0 + 1u] = s; }
        if (tb > 2u) { float s = simd_sum(b2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n0 + 1u] = s; }
        if (tb > 3u) { float s = simd_sum(b3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n0 + 1u] = s; }
    }
}

// Fast SIMD + SRAM-Grouped 2-bit & 3-bit MoE Active-Expert Gather & Fused Gate+Up+SwiGLU Kernels
// (accelerates oQ2.5e-mtp, oQ3e-mtp, and 3bit-text on 16GB Macs!).
template <uint BITS>
inline void moe_gather_lowbit_impl(
    const device float* X, const device int* expert_ids, const device uint* W,
    const device uchar* scales, const device uchar* biases, device float* Y,
    const device uint* tk_map, constant MoeLinearParams& p, uint2 tgid, uint simd_gid, uint lane)
{
    uint n0 = (tgid.x * 2u + simd_gid) * 4u;
    if (n0 >= p.N) return;
    uint tk = p.use_tk_map ? tk_map[tgid.y] : tgid.y;
    if (tk >= p.T * p.top_k) return;
    uint nr = min(4u, p.N - n0);

    uint t = tk / p.top_k;
    uint e = uint(expert_ids[tk]);
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;

    const device float4* X4 = reinterpret_cast<const device float4*>(X + size_t(p.x_per_expert ? tk : t) * p.K);
    size_t r0 = size_t(e) * p.N + n0;
    size_t sb0 = r0 * num_groups;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    for (uint c = lane; c < chunks16; c += 32u) {
        uint g = (c << 4) >> p.gs_shift;
        const device float4* x_c = X4 + (c << 2);
        float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        half4 q0, q1, q2, q3;

        {
            load_unpack_16_lowbit<BITS>(W, r0, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);
            acc0 += sc * dq + bi * sx;
        }
        if (nr > 1u) {
            load_unpack_16_lowbit<BITS>(W, r0 + 1u, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            size_t idx = sb0 + num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc1 += sc * dq + bi * sx;
        }
        if (nr > 2u) {
            load_unpack_16_lowbit<BITS>(W, r0 + 2u, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            size_t idx = sb0 + 2u * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc2 += sc * dq + bi * sx;
        }
        if (nr > 3u) {
            load_unpack_16_lowbit<BITS>(W, r0 + 3u, p.packed_cols, c, q0, q1, q2, q3);
            float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            size_t idx = sb0 + 3u * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            acc3 += sc * dq + bi * sx;
        }
    }
    float s0 = simd_sum(acc0); if (lane == 0u) Y[size_t(tk) * p.N + n0] = s0;
    if (nr > 1u) { float s1 = simd_sum(acc1); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 1u] = s1; }
    if (nr > 2u) { float s2 = simd_sum(acc2); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 2u] = s2; }
    if (nr > 3u) { float s3 = simd_sum(acc3); if (lane == 0u) Y[size_t(tk) * p.N + n0 + 3u] = s3; }
}

kernel void moe_gather_2bit(const device float* X [[buffer(0)]], const device int* expert_ids [[buffer(1)]],
                            const device uint* W [[buffer(2)]], const device uchar* scales [[buffer(3)]],
                            const device uchar* biases [[buffer(4)]], device float* Y [[buffer(5)]],
                            const device uint* tk_map [[buffer(6)]], constant MoeLinearParams& p [[buffer(7)]],
                            uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    moe_gather_lowbit_impl<2u>(X, expert_ids, W, scales, biases, Y, tk_map, p, tgid, simd_gid, lane);
}

kernel void moe_gather_3bit(const device float* X [[buffer(0)]], const device int* expert_ids [[buffer(1)]],
                            const device uint* W [[buffer(2)]], const device uchar* scales [[buffer(3)]],
                            const device uchar* biases [[buffer(4)]], device float* Y [[buffer(5)]],
                            const device uint* tk_map [[buffer(6)]], constant MoeLinearParams& p [[buffer(7)]],
                            uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    moe_gather_lowbit_impl<3u>(X, expert_ids, W, scales, biases, Y, tk_map, p, tgid, simd_gid, lane);
}

template <uint BITS>
inline void moe_gate_up_swiglu_lowbit_impl(
    const device float* X, const device int* expert_ids,
    const device uint* Wg, const device uchar* Sg, const device uchar* Bg,
    const device uint* Wu, const device uchar* Su, const device uchar* Bu,
    device float* Y, const device uint* tk_map, constant MoeLinearParams& p,
    uint2 tgid, uint simd_gid, uint lane)
{
    uint n0 = (tgid.x * 2u + simd_gid) * 2u;
    if (n0 >= p.N) return;
    uint tk = p.use_tk_map ? tk_map[tgid.y] : tgid.y;
    if (tk >= p.T * p.top_k) return;
    bool has1 = (n0 + 1u < p.N);

    uint t = tk / p.top_k;
    uint e = uint(expert_ids[tk]);
    uint chunks16 = p.K >> 4;
    uint num_groups = p.K >> p.gs_shift;

    const device float4* X4 = reinterpret_cast<const device float4*>(X + size_t(t) * p.K);
    size_t r0 = size_t(e) * p.N + n0;
    size_t sb0 = r0 * num_groups;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
    const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
    const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
    const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);

    for (uint c = lane; c < chunks16; c += 32u) {
        uint grp = (c << 4) >> p.gs_shift;
        const device float4* x_c = X4 + (c << 2);
        float4 x0 = x_c[0], x1 = x_c[1], x2 = x_c[2], x3 = x_c[3];
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        half4 q0, q1, q2, q3;

        load_unpack_16_lowbit<BITS>(Wg, r0, p.packed_cols, c, q0, q1, q2, q3);
        float dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
        float scg = (p.scale_dt == 2u) ? bf16_to_f32(sgp[sb0 + grp]) : load_dt(Sg, sb0 + grp, p.scale_dt);
        float big = (p.scale_dt == 2u) ? bf16_to_f32(bgp[sb0 + grp]) : load_dt(Bg, sb0 + grp, p.scale_dt);
        g0 += scg * dq + big * sx;

        load_unpack_16_lowbit<BITS>(Wu, r0, p.packed_cols, c, q0, q1, q2, q3);
        dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
        float scu = (p.scale_dt == 2u) ? bf16_to_f32(sup[sb0 + grp]) : load_dt(Su, sb0 + grp, p.scale_dt);
        float biu = (p.scale_dt == 2u) ? bf16_to_f32(bup[sb0 + grp]) : load_dt(Bu, sb0 + grp, p.scale_dt);
        u0 += scu * dq + biu * sx;

        if (has1) {
            size_t idx = sb0 + num_groups + grp;
            load_unpack_16_lowbit<BITS>(Wg, r0 + 1u, p.packed_cols, c, q0, q1, q2, q3);
            dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            scg = (p.scale_dt == 2u) ? bf16_to_f32(sgp[idx]) : load_dt(Sg, idx, p.scale_dt);
            big = (p.scale_dt == 2u) ? bf16_to_f32(bgp[idx]) : load_dt(Bg, idx, p.scale_dt);
            g1 += scg * dq + big * sx;

            load_unpack_16_lowbit<BITS>(Wu, r0 + 1u, p.packed_cols, c, q0, q1, q2, q3);
            dq = (dot(x0, float4(q0)) + dot(x1, float4(q1))) + (dot(x2, float4(q2)) + dot(x3, float4(q3)));
            scu = (p.scale_dt == 2u) ? bf16_to_f32(sup[idx]) : load_dt(Su, idx, p.scale_dt);
            biu = (p.scale_dt == 2u) ? bf16_to_f32(bup[idx]) : load_dt(Bu, idx, p.scale_dt);
            u1 += scu * dq + biu * sx;
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0u) Y[size_t(tk) * p.N + n0] = act_silu(g0) * u0;
    if (has1) {
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) Y[size_t(tk) * p.N + n0 + 1u] = act_silu(g1) * u1;
    }
}

kernel void moe_gate_up_swiglu_2bit(
    const device float* X [[buffer(0)]], const device int* expert_ids [[buffer(1)]],
    const device uint* Wg [[buffer(2)]], const device uchar* Sg [[buffer(3)]], const device uchar* Bg [[buffer(4)]],
    const device uint* Wu [[buffer(5)]], const device uchar* Su [[buffer(6)]], const device uchar* Bu [[buffer(7)]],
    device float* Y [[buffer(8)]], const device uint* tk_map [[buffer(9)]], constant MoeLinearParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_gate_up_swiglu_lowbit_impl<2u>(X, expert_ids, Wg, Sg, Bg, Wu, Su, Bu, Y, tk_map, p, tgid, simd_gid, lane);
}

kernel void moe_gate_up_swiglu_3bit(
    const device float* X [[buffer(0)]], const device int* expert_ids [[buffer(1)]],
    const device uint* Wg [[buffer(2)]], const device uchar* Sg [[buffer(3)]], const device uchar* Bg [[buffer(4)]],
    const device uint* Wu [[buffer(5)]], const device uchar* Su [[buffer(6)]], const device uchar* Bu [[buffer(7)]],
    device float* Y [[buffer(8)]], const device uint* tk_map [[buffer(9)]], constant MoeLinearParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_gate_up_swiglu_lowbit_impl<3u>(X, expert_ids, Wg, Sg, Bg, Wu, Su, Bu, Y, tk_map, p, tgid, simd_gid, lane);
}

template <uint BITS>
inline void moe_gate_up_swiglu_lowbit_grouped_impl(
    const device float* X, const device uint* sorted_tk, const device uint* tile_expert,
    const device uint* tile_offset, const device uint* tile_count,
    const device uint* Wg, const device uchar* Sg, const device uchar* Bg,
    const device uint* Wu, const device uchar* Su, const device uchar* Bu,
    device float* Y, constant MoeLinearParams& p, uint2 tgid, uint simd_gid, uint lane,
    threadgroup float4* Xs, threadgroup uint* tks, threadgroup uint* xrows)
{
    uint tid = simd_gid * 32u + lane;
    uint tile_id = tgid.y;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = tk / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = tgid.x * 8u + simd_gid;
    bool valid = (n < p.N);
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid ? (size_t(e) * p.N + n) : 0u;
    size_t sb = r0 * num_groups;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
    const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
    const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
    const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);

    uint ld_row = tid >> 6;
    uint ld_f4 = (tid & 63u) * 2u;
    uint ld_k = ld_f4 * 4u;
    uint sw_ld0 = ld_row * 128u + swizzle_f4(ld_f4);
    uint sw_ld1 = ld_row * 128u + swizzle_f4(ld_f4 + 1u);
    uint i0 = swizzle_f4(lane * 4u), i1 = swizzle_f4(lane * 4u + 1u);
    uint i2 = swizzle_f4(lane * 4u + 2u), i3 = swizzle_f4(lane * 4u + 3u);

    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            const device float4* src = reinterpret_cast<const device float4*>(X + size_t(xrows[ld_row]) * p.K + k0 + ld_k);
            Xs[sw_ld0] = src[0];
            Xs[sw_ld1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 16u;
        if (valid && k_abs < p.K) {
            uint c = k_abs >> 4;
            uint grp = k_abs >> p.gs_shift;
            half4 qg0, qg1, qg2, qg3, qu0, qu1, qu2, qu3;
            load_unpack_16_lowbit<BITS>(Wg, r0, p.packed_cols, c, qg0, qg1, qg2, qg3);
            load_unpack_16_lowbit<BITS>(Wu, r0, p.packed_cols, c, qu0, qu1, qu2, qu3);
            float4 wg0 = float4(qg0), wg1 = float4(qg1), wg2 = float4(qg2), wg3 = float4(qg3);
            float4 wu0 = float4(qu0), wu1 = float4(qu1), wu2 = float4(qu2), wu3 = float4(qu3);
            float scg = (p.scale_dt == 2u) ? bf16_to_f32(sgp[sb + grp]) : load_dt(Sg, sb + grp, p.scale_dt);
            float big = (p.scale_dt == 2u) ? bf16_to_f32(bgp[sb + grp]) : load_dt(Bg, sb + grp, p.scale_dt);
            float scu = (p.scale_dt == 2u) ? bf16_to_f32(sup[sb + grp]) : load_dt(Su, sb + grp, p.scale_dt);
            float biu = (p.scale_dt == 2u) ? bf16_to_f32(bup[sb + grp]) : load_dt(Bu, sb + grp, p.scale_dt);

            auto accum_row = [&](uint tr, thread float& ag, thread float& au) {
                float4 x0 = Xs[tr * 128u + i0], x1 = Xs[tr * 128u + i1];
                float4 x2 = Xs[tr * 128u + i2], x3 = Xs[tr * 128u + i3];
                float4 xs = (x0 + x1) + (x2 + x3);
                float sx = (xs.x + xs.y) + (xs.z + xs.w);
                ag += scg * ((dot(x0, wg0) + dot(x1, wg1)) + (dot(x2, wg2) + dot(x3, wg3))) + big * sx;
                au += scu * ((dot(x0, wu0) + dot(x1, wu1)) + (dot(x2, wu2) + dot(x3, wu3))) + biu * sx;
            };
            accum_row(0u, g0, u0);
            if (tb > 1u) accum_row(1u, g1, u1);
            if (tb > 2u) accum_row(2u, g2, u2);
            if (tb > 3u) accum_row(3u, g3, u3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        { float sg = simd_sum(g0), su = simd_sum(u0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n] = act_silu(sg) * su; }
        if (tb > 1u) { float sg = simd_sum(g1), su = simd_sum(u1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n] = act_silu(sg) * su; }
        if (tb > 2u) { float sg = simd_sum(g2), su = simd_sum(u2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n] = act_silu(sg) * su; }
        if (tb > 3u) { float sg = simd_sum(g3), su = simd_sum(u3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n] = act_silu(sg) * su; }
    }
}

kernel void moe_gate_up_swiglu_2bit_grouped(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    const device uint* Wg [[buffer(5)]], const device uchar* Sg [[buffer(6)]], const device uchar* Bg [[buffer(7)]],
    const device uint* Wu [[buffer(8)]], const device uchar* Su [[buffer(9)]], const device uchar* Bu [[buffer(10)]],
    device float* Y [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    threadgroup uint tks[4], xrows[4];
    moe_gate_up_swiglu_lowbit_grouped_impl<2u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                               Wg, Sg, Bg, Wu, Su, Bu, Y, p, tgid, simd_gid, lane, Xs, tks, xrows);
}

kernel void moe_gate_up_swiglu_3bit_grouped(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    const device uint* Wg [[buffer(5)]], const device uchar* Sg [[buffer(6)]], const device uchar* Bg [[buffer(7)]],
    const device uint* Wu [[buffer(8)]], const device uchar* Su [[buffer(9)]], const device uchar* Bu [[buffer(10)]],
    device float* Y [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    threadgroup uint tks[4], xrows[4];
    moe_gate_up_swiglu_lowbit_grouped_impl<3u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                               Wg, Sg, Bg, Wu, Su, Bu, Y, p, tgid, simd_gid, lane, Xs, tks, xrows);
}

template <uint BITS>
inline void moe_gather_lowbit_grouped_impl(
    const device float* X, const device uint* sorted_tk, const device uint* tile_expert,
    const device uint* tile_offset, const device uint* tile_count,
    const device uint* W, const device uchar* scales, const device uchar* biases,
    device float* Y, constant MoeLinearParams& p, uint2 tgid, uint simd_gid, uint lane,
    threadgroup float4* Xs, threadgroup uint* tks, threadgroup uint* xrows)
{
    uint tid = simd_gid * 32u + lane;
    uint tile_id = tgid.y;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = p.x_per_expert ? tk : (tk / p.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n0 = (tgid.x * 8u + simd_gid) * 2u;
    bool valid0 = (n0 < p.N);
    bool valid1 = (n0 + 1u < p.N);
    uint num_groups = p.K >> p.gs_shift;
    size_t r0 = valid0 ? (size_t(e) * p.N + n0) : 0u;
    size_t sb0 = r0 * num_groups;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint ld_row = tid >> 6;
    uint ld_f4 = (tid & 63u) * 2u;
    uint ld_k = ld_f4 * 4u;
    uint sw_ld0 = ld_row * 128u + swizzle_f4(ld_f4);
    uint sw_ld1 = ld_row * 128u + swizzle_f4(ld_f4 + 1u);
    uint i0 = swizzle_f4(lane * 4u), i1 = swizzle_f4(lane * 4u + 1u);
    uint i2 = swizzle_f4(lane * 4u + 2u), i3 = swizzle_f4(lane * 4u + 3u);

    for (uint k0 = 0u; k0 < p.K; k0 += 512u) {
        if (ld_row < tb && k0 + ld_k < p.K) {
            const device float4* src = reinterpret_cast<const device float4*>(X + size_t(xrows[ld_row]) * p.K + k0 + ld_k);
            Xs[sw_ld0] = src[0];
            Xs[sw_ld1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_abs = k0 + lane * 16u;
        if (valid0 && k_abs < p.K) {
            uint c = k_abs >> 4;
            uint g = k_abs >> p.gs_shift;
            half4 q0_0, q1_0, q2_0, q3_0;
            load_unpack_16_lowbit<BITS>(W, r0, p.packed_cols, c, q0_0, q1_0, q2_0, q3_0);
            float4 w0_0 = float4(q0_0), w1_0 = float4(q1_0), w2_0 = float4(q2_0), w3_0 = float4(q3_0);
            float sc0 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb0 + g]) : load_dt(scales, sb0 + g, p.scale_dt);
            float bi0 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb0 + g]) : load_dt(biases, sb0 + g, p.scale_dt);

            float4 w0_1 = float4(0.0f), w1_1 = float4(0.0f), w2_1 = float4(0.0f), w3_1 = float4(0.0f);
            float sc1 = 0.0f, bi1 = 0.0f;
            if (valid1) {
                half4 q0_1, q1_1, q2_1, q3_1;
                load_unpack_16_lowbit<BITS>(W, r0 + 1u, p.packed_cols, c, q0_1, q1_1, q2_1, q3_1);
                w0_1 = float4(q0_1); w1_1 = float4(q1_1); w2_1 = float4(q2_1); w3_1 = float4(q3_1);
                size_t idx = sb0 + num_groups + g;
                sc1 = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[idx]) : load_dt(scales, idx, p.scale_dt);
                bi1 = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[idx]) : load_dt(biases, idx, p.scale_dt);
            }

            auto accum_row = [&](uint tr, thread float& acc_a, thread float& acc_b) {
                float4 x0 = Xs[tr * 128u + i0], x1 = Xs[tr * 128u + i1];
                float4 x2 = Xs[tr * 128u + i2], x3 = Xs[tr * 128u + i3];
                float4 xs = (x0 + x1) + (x2 + x3);
                float sx = (xs.x + xs.y) + (xs.z + xs.w);
                acc_a += sc0 * ((dot(x0, w0_0) + dot(x1, w1_0)) + (dot(x2, w2_0) + dot(x3, w3_0))) + bi0 * sx;
                if (valid1) {
                    acc_b += sc1 * ((dot(x0, w0_1) + dot(x1, w1_1)) + (dot(x2, w2_1) + dot(x3, w3_1))) + bi1 * sx;
                }
            };
            accum_row(0u, a0, b0);
            if (tb > 1u) accum_row(1u, a1, b1);
            if (tb > 2u) accum_row(2u, a2, b2);
            if (tb > 3u) accum_row(3u, a3, b3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid0) {
        { float s = simd_sum(a0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n0] = s; }
        if (tb > 1u) { float s = simd_sum(a1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n0] = s; }
        if (tb > 2u) { float s = simd_sum(a2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n0] = s; }
        if (tb > 3u) { float s = simd_sum(a3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n0] = s; }
    }
    if (valid1) {
        { float s = simd_sum(b0); if (lane == 0u) Y[size_t(tks[0]) * p.N + n0 + 1u] = s; }
        if (tb > 1u) { float s = simd_sum(b1); if (lane == 0u) Y[size_t(tks[1]) * p.N + n0 + 1u] = s; }
        if (tb > 2u) { float s = simd_sum(b2); if (lane == 0u) Y[size_t(tks[2]) * p.N + n0 + 1u] = s; }
        if (tb > 3u) { float s = simd_sum(b3); if (lane == 0u) Y[size_t(tks[3]) * p.N + n0 + 1u] = s; }
    }
}

kernel void moe_gather_2bit_grouped(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]], const device uint* W [[buffer(5)]],
    const device uchar* scales [[buffer(6)]], const device uchar* biases [[buffer(7)]],
    device float* Y [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    threadgroup uint tks[4], xrows[4];
    moe_gather_lowbit_grouped_impl<2u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                       W, scales, biases, Y, p, tgid, simd_gid, lane, Xs, tks, xrows);
}

kernel void moe_gather_3bit_grouped(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]], const device uint* W [[buffer(5)]],
    const device uchar* scales [[buffer(6)]], const device uchar* biases [[buffer(7)]],
    device float* Y [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 Xs[4 * 128];
    threadgroup uint tks[4], xrows[4];
    moe_gather_lowbit_grouped_impl<3u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                       W, scales, biases, Y, p, tgid, simd_gid, lane, Xs, tks, xrows);
}

// Hardware simdgroup_half8x8 MMA 2-bit & 3-bit MoE fused gate+up+SwiGLU (BM=16, BN=32, BK=32, +8 skew, 128 threads)
// and MoE gather/down_proj (BM=16, BN=64, BK=32, +8 skew, 256 threads) for hot prefill tiles (tb >= 5).
template <uint BITS>
inline void moe_gate_up_swiglu_lowbit_mma_impl(
    const device float* X, const device uint* sorted_tk,
    const device uint* tile_expert, const device uint* tile_offset, const device uint* tile_count,
    const device uint* Wg, const device uchar* Sg, const device uchar* Bg,
    const device uint* Wu, const device uchar* Su, const device uchar* Bu,
    device float* Y, constant MoeLinearParams& p, uint2 tgid, uint tid, uint simd_gid,
    threadgroup MoeGuMmaSmem& smem, threadgroup uint* tks, threadgroup uint* xrows)
{
    uint tile_id = tgid.y;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = tk / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n0 = tgid.x * 32u;
    if (n0 >= p.N) return;

    uint num_groups = p.K >> p.gs_shift;
    uint row_w = tid & 31u; // 0..31
    uint u_w = tid >> 5;    // 0..3 (only 0..1 active: 2 x 16 = 32 weights/row)
    uint n_abs = n0 + row_w;
    bool valid_w = (n_abs < p.N);
    size_t r_w = valid_w ? (size_t(e) * p.N + n_abs) : 0u;
    size_t sb_row_base = r_w * num_groups;

    uint sg_n = simd_gid * 8u;
    simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* sgp = reinterpret_cast<const device ushort*>(Sg);
    const device ushort* bgp = reinterpret_cast<const device ushort*>(Bg);
    const device ushort* sup = reinterpret_cast<const device ushort*>(Su);
    const device ushort* bup = reinterpret_cast<const device ushort*>(Bu);

    uint am = tid >> 3;        // 0..15
    uint ak = (tid & 7u) * 4u; // 0..28

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        threadgroup half* a_dst = smem.ab.As + am * 40u + ak;
        if (am < tb) {
            float4 v = *reinterpret_cast<const device float4*>(X + size_t(xrows[am]) * p.K + k0 + ak);
            a_dst[0] = half(v.x); a_dst[1] = half(v.y); a_dst[2] = half(v.z); a_dst[3] = half(v.w);
        } else {
            a_dst[0] = half(0.0h); a_dst[1] = half(0.0h); a_dst[2] = half(0.0h); a_dst[3] = half(0.0h);
        }

        if (u_w < 2u) {
            threadgroup half* bg_dst = smem.ab.Bg + row_w * 40u + u_w * 16u;
            threadgroup half* bu_dst = smem.ab.Bu + row_w * 40u + u_w * 16u;
            if (valid_w) {
                uint g = (k0 + u_w * 16u) >> p.gs_shift;
                half4 q0, q1, q2, q3;
                load_unpack_16_lowbit<BITS>(Wg, r_w, p.packed_cols, (k0 >> 4) + u_w, q0, q1, q2, q3);
                float scg = (p.scale_dt == 2u) ? bf16_to_f32(sgp[sb_row_base + g]) : load_dt(Sg, sb_row_base + g, p.scale_dt);
                float big = (p.scale_dt == 2u) ? bf16_to_f32(bgp[sb_row_base + g]) : load_dt(Bg, sb_row_base + g, p.scale_dt);
                half hscg = half(scg), hbig = half(big);
                q0 = q0 * hscg + hbig; q1 = q1 * hscg + hbig; q2 = q2 * hscg + hbig; q3 = q3 * hscg + hbig;
                bg_dst[0] = q0.x; bg_dst[1] = q0.y; bg_dst[2] = q0.z; bg_dst[3] = q0.w;
                bg_dst[4] = q1.x; bg_dst[5] = q1.y; bg_dst[6] = q1.z; bg_dst[7] = q1.w;
                bg_dst[8] = q2.x; bg_dst[9] = q2.y; bg_dst[10] = q2.z; bg_dst[11] = q2.w;
                bg_dst[12] = q3.x; bg_dst[13] = q3.y; bg_dst[14] = q3.z; bg_dst[15] = q3.w;

                load_unpack_16_lowbit<BITS>(Wu, r_w, p.packed_cols, (k0 >> 4) + u_w, q0, q1, q2, q3);
                float scu = (p.scale_dt == 2u) ? bf16_to_f32(sup[sb_row_base + g]) : load_dt(Su, sb_row_base + g, p.scale_dt);
                float biu = (p.scale_dt == 2u) ? bf16_to_f32(bup[sb_row_base + g]) : load_dt(Bu, sb_row_base + g, p.scale_dt);
                half hscu = half(scu), hbiu = half(biu);
                q0 = q0 * hscu + hbiu; q1 = q1 * hscu + hbiu; q2 = q2 * hscu + hbiu; q3 = q3 * hscu + hbiu;
                bu_dst[0] = q0.x; bu_dst[1] = q0.y; bu_dst[2] = q0.z; bu_dst[3] = q0.w;
                bu_dst[4] = q1.x; bu_dst[5] = q1.y; bu_dst[6] = q1.z; bu_dst[7] = q1.w;
                bu_dst[8] = q2.x; bu_dst[9] = q2.y; bu_dst[10] = q2.z; bu_dst[11] = q2.w;
                bu_dst[12] = q3.x; bu_dst[13] = q3.y; bu_dst[14] = q3.z; bu_dst[15] = q3.w;
            } else {
                for (uint i = 0; i < 16u; ++i) { bg_dst[i] = half(0.0h); bu_dst[i] = half(0.0h); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, bg, bu;
            simdgroup_load(a0, smem.ab.As, 40, ulong2(ks, 0u), false);
            simdgroup_load(a1, smem.ab.As, 40, ulong2(ks, 8u), false);
            simdgroup_load(bg, smem.ab.Bg, 40, ulong2(ks, sg_n), true);
            simdgroup_load(bu, smem.ab.Bu, 40, ulong2(ks, sg_n), true);
            simdgroup_multiply_accumulate(g0, a0, bg, g0);
            simdgroup_multiply_accumulate(g1, a1, bg, g1);
            simdgroup_multiply_accumulate(u0, a0, bu, u0);
            simdgroup_multiply_accumulate(u1, a1, bu, u1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(g0, smem.c.Cg, 32, ulong2(sg_n, 0u), false);
    simdgroup_store(g1, smem.c.Cg, 32, ulong2(sg_n, 8u), false);
    simdgroup_store(u0, smem.c.Cu, 32, ulong2(sg_n, 0u), false);
    simdgroup_store(u1, smem.c.Cu, 32, ulong2(sg_n, 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 16u * 32u; i += 128u) {
        uint cm = i >> 5, cn = i & 31u;
        if (cm < tb && n0 + cn < p.N) Y[size_t(tks[cm]) * p.N + (n0 + cn)] = act_silu(smem.c.Cg[i]) * smem.c.Cu[i];
    }
}

kernel void moe_gate_up_swiglu_2bit_mma(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    const device uint* Wg [[buffer(5)]], const device uchar* Sg [[buffer(6)]], const device uchar* Bg [[buffer(7)]],
    const device uint* Wu [[buffer(8)]], const device uchar* Su [[buffer(9)]], const device uchar* Bu [[buffer(10)]],
    device float* Y [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup MoeGuMmaSmem smem;
    threadgroup uint tks[16], xrows[16];
    moe_gate_up_swiglu_lowbit_mma_impl<2u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                           Wg, Sg, Bg, Wu, Su, Bu, Y, p, tgid, tid, simd_gid, smem, tks, xrows);
}

kernel void moe_gate_up_swiglu_3bit_mma(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    const device uint* Wg [[buffer(5)]], const device uchar* Sg [[buffer(6)]], const device uchar* Bg [[buffer(7)]],
    const device uint* Wu [[buffer(8)]], const device uchar* Su [[buffer(9)]], const device uchar* Bu [[buffer(10)]],
    device float* Y [[buffer(11)]], constant MoeLinearParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup MoeGuMmaSmem smem;
    threadgroup uint tks[16], xrows[16];
    moe_gate_up_swiglu_lowbit_mma_impl<3u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                           Wg, Sg, Bg, Wu, Su, Bu, Y, p, tgid, tid, simd_gid, smem, tks, xrows);
}

template <uint BITS>
inline void moe_gather_lowbit_mma_impl(
    const device float* X, const device uint* sorted_tk,
    const device uint* tile_expert, const device uint* tile_offset, const device uint* tile_count,
    const device uint* W, const device uchar* scales, const device uchar* biases,
    device float* Y, constant MoeLinearParams& p, uint2 tgid, uint tid, uint simd_gid,
    threadgroup MoeGatherMmaSmem& smem, threadgroup uint* tks, threadgroup uint* xrows)
{
    uint tile_id = tgid.y;
    uint e = tile_expert[tile_id];
    uint t_off = tile_offset[tile_id];
    uint tb = tile_count[tile_id];
    if (tid < tb) {
        uint tk = sorted_tk[t_off + tid];
        tks[tid] = tk;
        xrows[tid] = p.x_per_expert ? tk : (tk / p.top_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    uint num_groups = p.K >> p.gs_shift;
    uint row_w = tid & 63u; // 0..63
    uint u_w = tid >> 6;    // 0..3 (0..1 active: 2 x 16 = 32 weights/row)
    uint n_abs = n0 + row_w;
    bool valid_w = (n_abs < p.N);
    size_t r_w = valid_w ? (size_t(e) * p.N + n_abs) : 0u;
    size_t sb_row_base = r_w * num_groups;

    uint sg_m = (simd_gid >> 2) * 8u;
    uint sg_n = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    uint am = tid >> 3;        // 0..31 (0..15 load As)
    uint ak = (tid & 7u) * 4u; // 0..28

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (am < 16u) {
            threadgroup half* a_dst = smem.ab.As + am * 40u + ak;
            if (am < tb) {
                float4 v = *reinterpret_cast<const device float4*>(X + size_t(xrows[am]) * p.K + k0 + ak);
                a_dst[0] = half(v.x); a_dst[1] = half(v.y); a_dst[2] = half(v.z); a_dst[3] = half(v.w);
            } else {
                a_dst[0] = half(0.0h); a_dst[1] = half(0.0h); a_dst[2] = half(0.0h); a_dst[3] = half(0.0h);
            }
        }

        if (u_w < 2u) {
            threadgroup half* b_dst = smem.ab.Bs + row_w * 40u + u_w * 16u;
            if (valid_w) {
                half4 q0, q1, q2, q3;
                load_unpack_16_lowbit<BITS>(W, r_w, p.packed_cols, (k0 >> 4) + u_w, q0, q1, q2, q3);
                uint g = (k0 + u_w * 16u) >> p.gs_shift;
                float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sb_row_base + g]) : load_dt(scales, sb_row_base + g, p.scale_dt);
                float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sb_row_base + g]) : load_dt(biases, sb_row_base + g, p.scale_dt);
                half hsc = half(sc), hbi = half(bi);
                q0 = q0 * hsc + hbi; q1 = q1 * hsc + hbi; q2 = q2 * hsc + hbi; q3 = q3 * hsc + hbi;
                b_dst[0] = q0.x; b_dst[1] = q0.y; b_dst[2] = q0.z; b_dst[3] = q0.w;
                b_dst[4] = q1.x; b_dst[5] = q1.y; b_dst[6] = q1.z; b_dst[7] = q1.w;
                b_dst[8] = q2.x; b_dst[9] = q2.y; b_dst[10] = q2.z; b_dst[11] = q2.w;
                b_dst[12] = q3.x; b_dst[13] = q3.y; b_dst[14] = q3.z; b_dst[15] = q3.w;
            } else {
                for (uint i = 0; i < 16u; ++i) b_dst[i] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, smem.ab.As, 40, ulong2(ks, sg_m), false);
            simdgroup_load(b0, smem.ab.Bs, 40, ulong2(ks, sg_n), true);
            simdgroup_load(b1, smem.ab.Bs, 40, ulong2(ks, sg_n + 8u), true);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c0, smem.Cs, 64, ulong2(sg_n, sg_m), false);
    simdgroup_store(c1, smem.Cs, 64, ulong2(sg_n + 8u, sg_m), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 16u * 64u; i += 256u) {
        uint cm = i >> 6, cn = i & 63u;
        if (cm < tb && n0 + cn < p.N) Y[size_t(tks[cm]) * p.N + (n0 + cn)] = smem.Cs[i];
    }
}

kernel void moe_gather_2bit_mma(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]], const device uint* W [[buffer(5)]],
    const device uchar* scales [[buffer(6)]], const device uchar* biases [[buffer(7)]],
    device float* Y [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup MoeGatherMmaSmem smem;
    threadgroup uint tks[16], xrows[16];
    moe_gather_lowbit_mma_impl<2u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                   W, scales, biases, Y, p, tgid, tid, simd_gid, smem, tks, xrows);
}

kernel void moe_gather_3bit_mma(
    const device float* X [[buffer(0)]], const device uint* sorted_tk [[buffer(1)]],
    const device uint* tile_expert [[buffer(2)]], const device uint* tile_offset [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]], const device uint* W [[buffer(5)]],
    const device uchar* scales [[buffer(6)]], const device uchar* biases [[buffer(7)]],
    device float* Y [[buffer(8)]], constant MoeLinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup MoeGatherMmaSmem smem;
    threadgroup uint tks[16], xrows[16];
    moe_gather_lowbit_mma_impl<3u>(X, sorted_tk, tile_expert, tile_offset, tile_count,
                                   W, scales, biases, Y, p, tgid, tid, simd_gid, smem, tks, xrows);
}

// Generic active-expert gather projection (all bit widths 2..8 & unquantized dense bits==0).
kernel void moe_gather_generic(
    const device float* X            [[buffer(0)]],
    const device int* expert_ids     [[buffer(1)]],
    const device uchar* W            [[buffer(2)]],
    const device uchar* scales       [[buffer(3)]],
    const device uchar* biases       [[buffer(4)]],
    device float* Y                  [[buffer(5)]],
    constant MoeLinearParams& p      [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + simd_gid;
    uint tk = tgid.y;
    if (n >= p.N || tk >= p.T * p.top_k) return;

    uint t = tk / p.top_k;
    uint e = uint(expert_ids[tk]);
    const device float* x_row = X + size_t(p.x_per_expert ? tk : t) * p.K;

    float acc = 0.0f;
    if (p.bits == 0u) {
        size_t w_base = (size_t(e) * p.N + n) * p.K;
        for (uint k = lane; k < p.K; k += 32u) {
            acc += x_row[k] * load_dt(W, w_base + k, p.weight_dt);
        }
    } else {
        uint row_bytes = p.packed_cols * 4u;
        uint num_groups = p.K / p.group_size;
        const device uchar* w_ptr = W + (size_t(e) * p.N + n) * row_bytes;
        size_t sb_base = (size_t(e) * p.N + n) * num_groups;
        uint mask = (1u << p.bits) - 1u;
        for (uint k = lane; k < p.K; k += 32u) {
            uint g = k / p.group_size;
            float sc = load_dt(scales, sb_base + g, p.scale_dt);
            float bi = load_dt(biases, sb_base + g, p.scale_dt);
            uint bit_pos = k * p.bits;
            uint byte_idx = bit_pos >> 3;
            uint bit_off = bit_pos & 7u;
            uint w0 = uint(w_ptr[byte_idx]);
            uint w1 = (byte_idx + 1u < row_bytes) ? uint(w_ptr[byte_idx + 1u]) : 0u;
            uint q = ((w0 | (w1 << 8)) >> bit_off) & mask;
            acc += x_row[k] * (float(q) * sc + bi);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        Y[size_t(tk) * p.N + n] = acc;
    }
}

kernel void swiglu_mul(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& count     [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= count) return;
    out[gid] = act_silu(gate[gid]) * up[gid];
}

struct MoeReduceParams {
    uint T;
    uint top_k;
    uint D;
};

// Vectorized float4 reduction: top_k routed expert outputs * weights + sigmoid(shared_gate) * shared_out -> out [T, D].
kernel void moe_weighted_sum_add_shared_vec4(
    const device float4* routed        [[buffer(0)]], // [T, top_k, D/4]
    const device float* weights        [[buffer(1)]], // [T, top_k]
    const device float4* shared_out    [[buffer(2)]], // [T, D/4]
    const device float* shared_gate    [[buffer(3)]], // [T]
    device float4* out                 [[buffer(4)]], // [T, D/4]
    constant MoeReduceParams& p        [[buffer(5)]],
    uint2 gid                          [[thread_position_in_grid]])
{
    uint d4 = gid.x;
    uint t = gid.y;
    uint D4 = p.D >> 2;
    if (d4 >= D4 || t >= p.T) return;

    float4 sum = float4(0.0f);
    size_t w_base = size_t(t) * p.top_k;
    for (uint k = 0; k < p.top_k; ++k) {
        float w = weights[w_base + k];
        sum += w * routed[(w_base + k) * D4 + d4];
    }
    float sg = act_sigmoid(shared_gate[t]);
    out[size_t(t) * D4 + d4] = sum + sg * shared_out[size_t(t) * D4 + d4];
}
// Reduces top_k routed expert outputs * weights + sigmoid(shared_gate) * shared_out -> out [T, D].
kernel void moe_weighted_sum_add_shared(
    const device float* routed         [[buffer(0)]], // [T, top_k, D]
    const device float* weights        [[buffer(1)]], // [T, top_k]
    const device float* shared_out     [[buffer(2)]], // [T, D]
    const device float* shared_gate    [[buffer(3)]], // [T]
    device float* out                  [[buffer(4)]], // [T, D]
    constant MoeReduceParams& p        [[buffer(5)]],
    uint2 gid                          [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;

    float sum = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        float w = weights[size_t(t) * p.top_k + k];
        sum += w * routed[(size_t(t) * p.top_k + k) * p.D + d];
    }
    float sg = act_sigmoid(shared_gate[t]);
    out[size_t(t) * p.D + d] = sum + sg * shared_out[size_t(t) * p.D + d];
}

// ============================================================================
// 4. RMSNorm (grouped & ungrouped) + Hyper-Connection (Gated Residual)
// ============================================================================

struct RmsNormParams {
    uint rows;        // T * num_groups (or T * num_heads)
    uint dim;         // group_size (or head_dim)
    uint weight_mod;  // total weight length (dim for shared head norm, num_groups*dim for grouped HC norm)
    float eps;
};

// One threadgroup (up to 256 threads) per row.
kernel void rmsnorm_f32(
    const device float* x            [[buffer(0)]],
    const device float* gamma        [[buffer(1)]], // pre-adjusted (1 + w) or w in FP32
    device float* y                  [[buffer(2)]],
    constant RmsNormParams& p        [[buffer(3)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float red[8];
    const device float* x_row = x + size_t(row) * p.dim;
    device float* y_row = y + size_t(row) * p.dim;

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x_row[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += red[i];
    float inv_rms = rsqrt(total / float(p.dim) + p.eps);

    uint w_off = (row * p.dim) % p.weight_mod;
    for (uint i = tid; i < p.dim; i += 256u) {
        y_row[i] = x_row[i] * inv_rms * gamma[w_off + i];
    }
}

struct HcParams {
    uint T;
    uint hc_count;
    uint D;
    uint hc_lowrank;
};

struct HcScaleParams {
    uint count;
    float inv_hc;
};

kernel void hc_silu_div(
    device float* x                  [[buffer(0)]],
    constant HcScaleParams& p        [[buffer(1)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    x[gid] = act_silu(x[gid] * p.inv_hc);
}

kernel void hc_mix_streams(
    const device float* up_logits    [[buffer(0)]], // [T, hc_count, D]
    const device float* normed       [[buffer(1)]], // [T, hc_count, D]
    device float* mixed_out          [[buffer(2)]], // [T, D]
    constant HcParams& p             [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;

    float acc = 0.0f;
    size_t base = size_t(t) * p.hc_count * p.D + d;
    for (uint c = 0; c < p.hc_count; ++c) {
        size_t idx = base + size_t(c) * p.D;
        acc += act_sigmoid(up_logits[idx]) * normed[idx];
    }
    mixed_out[size_t(t) * p.D + d] = acc / float(p.hc_count);
}

// Fused inject gate (2 * sigmoid(inj / hc_count)) + residual scatter write (saves 80 dispatches/step).
kernel void hc_write_residual(
    device float* H                  [[buffer(0)]], // [T, hc_count, D]
    const device float* branch       [[buffer(1)]], // [T, D]
    const device float* inj          [[buffer(2)]], // [T, hc_count] (raw pre-gate logits)
    constant HcParams& p             [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;

    float bv = branch[size_t(t) * p.D + d];
    float inv_hc = 1.0f / float(p.hc_count);
    size_t h_base = size_t(t) * p.hc_count * p.D + d;
    size_t i_base = size_t(t) * p.hc_count;
    for (uint c = 0; c < p.hc_count; ++c) {
        float gate = 2.0f * act_sigmoid(inj[i_base + c] * inv_hc);
        H[h_base + size_t(c) * p.D] += bv * gate;
    }
}

struct HcWriteNormParams {
    uint rows;      // T * hc_count
    uint hc_count;
    uint D;
    float eps;
};

// Fused Hyper-Connection residual scatter write + next sublayer RMSNorm!
// Eliminates 79 full GPU barriers + 79 dispatches + 79 DRAM round-trips of H [T, 4, 2048] per token!
// Grid: (T * hc_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void hc_write_and_rmsnorm_f32(
    device float* H                  [[buffer(0)]], // [T, hc_count, D] (updated in-place!)
    const device float* branch       [[buffer(1)]], // [T, D]
    const device float* inj          [[buffer(2)]], // [T, hc_count]
    const device float* gamma        [[buffer(3)]], // [hc_count, D]
    device float* normed_out         [[buffer(4)]], // [T, hc_count, D]
    constant HcWriteNormParams& p    [[buffer(5)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float red[8];
    uint t = row / p.hc_count;
    uint c = row - t * p.hc_count;
    float gate = 2.0f * act_sigmoid(inj[row] / float(p.hc_count));

    device float* h_row = H + size_t(row) * p.D;
    const device float* b_row = branch + size_t(t) * p.D;
    const device float* g_row = gamma + size_t(c) * p.D;
    device float* y_row = normed_out + size_t(row) * p.D;

    // Fast register-resident path for Qwen4-35B-A3B exact D == 2048 (256 threads x 2 float4 = 2048):
    // H is written once and NEVER re-read from DRAM/L1 after the reduction!
    if (p.D == 2048u) {
        device float4* H4 = reinterpret_cast<device float4*>(h_row);
        const device float4* B4 = reinterpret_cast<const device float4*>(b_row);
        const device float4* G4 = reinterpret_cast<const device float4*>(g_row);
        device float4* Y4 = reinterpret_cast<device float4*>(y_row);

        float4 nh0 = H4[tid] + B4[tid] * gate;
        float4 nh1 = H4[tid + 256u] + B4[tid + 256u] * gate;
        H4[tid] = nh0;
        H4[tid + 256u] = nh1;

        float ss = dot(nh0, nh0) + dot(nh1, nh1);
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) red[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint i = 0; i < 8u; ++i) total += red[i];
        float inv_rms = rsqrt(total * (1.0f / 2048.0f) + p.eps);

        Y4[tid] = (nh0 * inv_rms) * G4[tid];
        Y4[tid + 256u] = (nh1 * inv_rms) * G4[tid + 256u];
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float nh = h_row[i] + b_row[i] * gate;
        h_row[i] = nh;
        ss += nh * nh;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += red[i];
    float inv_rms = rsqrt(total / float(p.D) + p.eps);

    for (uint i = tid; i < p.D; i += 256u) {
        y_row[i] = h_row[i] * inv_rms * g_row[i];
    }
}

struct HcDownFusedParams {
    uint K;
    uint N;
    uint hc_count;
    uint scale_dt;
    uint gs_shift;
    float inv_hc;
};

// Fused 8-bit HC down-projection + SiLU(y / hc_count) AND optional hc.inject [hc_count, K] in ONE dispatch!
// Eliminates 80 separate qmm_8bit_t1 dispatches per token.
// Grid: (ceil((N + hc_count)/4), 1, 1), Threadgroup: (32, 4, 1).
kernel void hc_down_inj_8bit_t1(
    const device float* X            [[buffer(0)]],
    const device uint* W_down        [[buffer(1)]],
    const device uchar* S_down       [[buffer(2)]],
    const device uchar* B_down       [[buffer(3)]],
    device float* Y_down             [[buffer(4)]],
    const device uint* W_inj         [[buffer(5)]],
    const device uchar* S_inj        [[buffer(6)]],
    const device uchar* B_inj        [[buffer(7)]],
    device float* Y_inj              [[buffer(8)]],
    constant HcDownFusedParams& p    [[buffer(9)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n = tgid_x * 4u + simd_gid;
    if (n >= p.N + p.hc_count) return;
    bool is_inj = (n >= p.N);
    uint row = is_inj ? (n - p.N) : n;

    uint packed_k = p.K >> 2;
    uint num_groups = p.K >> p.gs_shift;
    uint chunks16 = p.K >> 4;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);
    const device uint* w0 = (is_inj ? W_inj : W_down) + size_t(row) * packed_k;
    const device uchar* sc_raw = is_inj ? S_inj : S_down;
    const device uchar* bi_raw = is_inj ? B_inj : B_down;
    size_t sb0 = size_t(row) * num_groups;

    float acc = 0.0f;
    if (p.scale_dt == 2u) {
        const device ushort* sc_p = reinterpret_cast<const device ushort*>(sc_raw);
        const device ushort* bi_p = reinterpret_cast<const device ushort*>(bi_raw);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            float2 a = accum_16x8bit_fast(w0 + (c << 2), X4 + (c << 2));
            acc += bf16_to_f32(sc_p[sb0 + g]) * a.x + bf16_to_f32(bi_p[sb0 + g]) * a.y;
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            float2 a = accum_16x8bit_fast(w0 + (c << 2), X4 + (c << 2));
            acc += load_dt(sc_raw, sb0 + g, p.scale_dt) * a.x + load_dt(bi_raw, sb0 + g, p.scale_dt) * a.y;
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) {
        if (is_inj) Y_inj[row] = s;
        else Y_down[row] = act_silu(s * p.inv_hc);
    }
}

// Fused 8-bit HC down-projection + SiLU(y / hc_count) for T=1 (when has_inject == false).
// Grid: (ceil(N/4), 1, 1), Threadgroup: (32, 4, 1).
kernel void hc_down_silu_8bit_t1(
    const device float* X            [[buffer(0)]],
    const device uint* W             [[buffer(1)]],
    const device uchar* scales       [[buffer(2)]],
    const device uchar* biases       [[buffer(3)]],
    device float* Y                  [[buffer(4)]],
    constant HcDownFusedParams& p    [[buffer(5)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n = tgid_x * 4u + simd_gid;
    if (n >= p.N) return;

    uint packed_k = p.K >> 2;
    uint num_groups = p.K >> p.gs_shift;
    uint chunks16 = p.K >> 4;
    const device float4* X4 = reinterpret_cast<const device float4*>(X);
    const device uint* w0 = W + size_t(n) * packed_k;
    size_t sb0 = size_t(n) * num_groups;

    float acc = 0.0f;
    if (p.scale_dt == 2u) {
        const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
        const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            float2 a = accum_16x8bit_fast(w0 + (c << 2), X4 + (c << 2));
            acc += bf16_to_f32(sc_p[sb0 + g]) * a.x + bf16_to_f32(bi_p[sb0 + g]) * a.y;
        }
    } else {
        for (uint c = lane; c < chunks16; c += 32u) {
            uint g = (c << 4) >> p.gs_shift;
            float2 a = accum_16x8bit_fast(w0 + (c << 2), X4 + (c << 2));
            acc += load_dt(scales, sb0 + g, p.scale_dt) * a.x + load_dt(biases, sb0 + g, p.scale_dt) * a.y;
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) Y[n] = act_silu(s * p.inv_hc);
}

struct HcUpMixParams {
    uint T;
    uint hc_count;
    uint D;
    uint K;          // hc_lowrank (<= 256, multiple of 32)
    uint scale_dt;
    uint gs_shift;
    float inv_hc;
};

// Fused 8-bit HC up-projection + sigmoid stream mixing for T=1 (K <= 256, 8w/lane -> 100% SIMD lane occupancy!).
// Eliminates sc_.hc_up DRAM round-trip and 81 hc_mix_streams dispatches per token.
// Grid: (ceil(D/4), 1, 1), Threadgroup: (32, 4, 1).
kernel void hc_up_mix_8bit_t1(
    const device float* X            [[buffer(0)]], // [K]
    const device float* normed       [[buffer(1)]], // [hc_count, D]
    const device uint* W             [[buffer(2)]], // [hc_count * D, K/4]
    const device uchar* scales       [[buffer(3)]],
    const device uchar* biases       [[buffer(4)]],
    device float* mixed_out          [[buffer(5)]], // [D]
    constant HcUpMixParams& p        [[buffer(6)]],
    uint tgid_x                      [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint d = tgid_x * 4u + simd_gid;
    if (d >= p.D) return;

    uint k = lane * 8u;
    bool active = (k < p.K);
    float4 x0 = float4(0.0f), x1 = float4(0.0f);
    float sx = 0.0f;
    if (active) {
        const device float4* x_ptr = reinterpret_cast<const device float4*>(X + k);
        x0 = x_ptr[0];
        x1 = x_ptr[1];
        float4 xs = x0 + x1;
        sx = (xs.x + xs.y) + (xs.z + xs.w);
    }

    uint packed_k = p.K >> 2;
    uint num_groups = p.K >> p.gs_shift;
    uint u_off = k >> 2;
    uint g = k >> p.gs_shift;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    float mixed = 0.0f;
    for (uint c = 0u; c < p.hc_count; ++c) {
        size_t row = size_t(c) * p.D + d;
        float acc = 0.0f;
        if (active) {
            uint2 wp = *reinterpret_cast<const device packed_uint2*>(W + row * packed_k + u_off);
            ushort l0 = ushort(wp.x), h0 = ushort(wp.x >> 16);
            ushort l1 = ushort(wp.y), h1 = ushort(wp.y >> 16);
            float dq = dot(x0, float4(half4(l0 & 0xFFu, l0 >> 8, h0 & 0xFFu, h0 >> 8))) +
                       dot(x1, float4(half4(l1 & 0xFFu, l1 >> 8, h1 & 0xFFu, h1 >> 8)));
            size_t sidx = row * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sidx]) : load_dt(scales, sidx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sidx]) : load_dt(biases, sidx, p.scale_dt);
            acc = sc * dq + bi * sx;
        }
        float logit = simd_sum(acc);
        if (lane == 0u) {
            mixed += act_sigmoid(logit) * normed[row];
        }
    }
    if (lane == 0u) {
        mixed_out[d] = mixed * p.inv_hc;
    }
}

// Fused 8-bit HC up-projection + sigmoid stream mixing for T=2..8 (K <= 256, 4 KB swizzled SRAM, 1 barrier total!).
// Grid: (ceil(D/8), ceil(T/4), 1), Threadgroup: (32, 8, 1) -> 256 threads.
kernel void hc_up_mix_8bit_small_t(
    const device float* X            [[buffer(0)]], // [T, K]
    const device float* normed       [[buffer(1)]], // [T, hc_count, D]
    const device uint* W             [[buffer(2)]], // [hc_count * D, K/4]
    const device uchar* scales       [[buffer(3)]],
    const device uchar* biases       [[buffer(4)]],
    device float* mixed_out          [[buffer(5)]], // [T, D]
    constant HcUpMixParams& p        [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float4 Xs[4 * 64];
    uint tid = simd_gid * 32u + lane;
    uint d = tgid.x * 8u + simd_gid;
    uint t0 = tgid.y * 4u;
    if (t0 >= p.T) return;
    uint tb = min(4u, p.T - t0);

    uint ld_row = tid >> 6;
    uint ld_f4 = tid & 63u;
    uint ld_k = ld_f4 * 4u;
    if (ld_row < tb && ld_k < p.K) {
        Xs[ld_row * 64u + swizzle_f4(ld_f4)] = *reinterpret_cast<const device float4*>(
            X + size_t(t0 + ld_row) * p.K + ld_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= p.D) return;
    uint k = lane * 8u;
    bool active = (k < p.K);
    uint i0 = swizzle_f4(lane * 2u);
    uint i1 = swizzle_f4(lane * 2u + 1u);

    uint packed_k = p.K >> 2;
    uint num_groups = p.K >> p.gs_shift;
    uint u_off = k >> 2;
    uint g = k >> p.gs_shift;
    const device ushort* sc_p = reinterpret_cast<const device ushort*>(scales);
    const device ushort* bi_p = reinterpret_cast<const device ushort*>(biases);

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (uint c = 0u; c < p.hc_count; ++c) {
        size_t row = size_t(c) * p.D + d;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (active) {
            uint2 wp = *reinterpret_cast<const device packed_uint2*>(W + row * packed_k + u_off);
            size_t sidx = row * num_groups + g;
            float sc = (p.scale_dt == 2u) ? bf16_to_f32(sc_p[sidx]) : load_dt(scales, sidx, p.scale_dt);
            float bi = (p.scale_dt == 2u) ? bf16_to_f32(bi_p[sidx]) : load_dt(biases, sidx, p.scale_dt);
            float4 w0 = dequant_4x8bit(wp.x, sc, bi);
            float4 w1 = dequant_4x8bit(wp.y, sc, bi);
            { a0 = dot(Xs[0u * 64u + i0], w0) + dot(Xs[0u * 64u + i1], w1); }
            if (tb > 1u) { a1 = dot(Xs[1u * 64u + i0], w0) + dot(Xs[1u * 64u + i1], w1); }
            if (tb > 2u) { a2 = dot(Xs[2u * 64u + i0], w0) + dot(Xs[2u * 64u + i1], w1); }
            if (tb > 3u) { a3 = dot(Xs[3u * 64u + i0], w0) + dot(Xs[3u * 64u + i1], w1); }
        }
        { float lg = simd_sum(a0); if (lane == 0u) m0 += act_sigmoid(lg) * normed[(size_t(t0 + 0u) * p.hc_count + c) * p.D + d]; }
        if (tb > 1u) { float lg = simd_sum(a1); if (lane == 0u) m1 += act_sigmoid(lg) * normed[(size_t(t0 + 1u) * p.hc_count + c) * p.D + d]; }
        if (tb > 2u) { float lg = simd_sum(a2); if (lane == 0u) m2 += act_sigmoid(lg) * normed[(size_t(t0 + 2u) * p.hc_count + c) * p.D + d]; }
        if (tb > 3u) { float lg = simd_sum(a3); if (lane == 0u) m3 += act_sigmoid(lg) * normed[(size_t(t0 + 3u) * p.hc_count + c) * p.D + d]; }
    }
    if (lane == 0u) {
        mixed_out[size_t(t0 + 0u) * p.D + d] = m0 * p.inv_hc;
        if (tb > 1u) mixed_out[size_t(t0 + 1u) * p.D + d] = m1 * p.inv_hc;
        if (tb > 2u) mixed_out[size_t(t0 + 2u) * p.D + d] = m2 * p.inv_hc;
        if (tb > 3u) mixed_out[size_t(t0 + 3u) * p.D + d] = m3 * p.inv_hc;
    }
}

// ============================================================================
// 5. PLE Gating + Shared Dilated Depthwise Conv1D (handles PLE & GDN!)
// ============================================================================

struct PleGateParams {
    uint T;
    uint hc_count;
    uint D;
};

// One threadgroup (256 threads) per (t, c) stream pair.
kernel void ple_gate_values(
    const device float* K            [[buffer(0)]], // [T, hc_count, D]
    const device float* Q            [[buffer(1)]], // [T, hc_count, D]
    const device float* V            [[buffer(2)]], // [T, D]
    device float* gated_v            [[buffer(3)]], // [T, hc_count, D]
    constant PleGateParams& p        [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint c = tgid.x;
    uint t = tgid.y;
    if (c >= p.hc_count || t >= p.T) return;

    threadgroup float red[8];
    size_t stream_off = (size_t(t) * p.hc_count + c) * p.D;
    const device float* k_ptr = K + stream_off;
    const device float* q_ptr = Q + stream_off;

    float acc = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        acc += k_ptr[d] * q_ptr[d];
    }
    acc = simd_sum(acc);
    if ((tid & 31u) == 0u) red[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot_val = 0.0f;
    for (uint i = 0; i < 8u; ++i) dot_val += red[i];

    float g = dot_val * rsqrt(float(p.D));
    float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    float gate = act_sigmoid(sgn * sqrt(max(fabs(g), 1e-6f)));

    const device float* v_ptr = V + size_t(t) * p.D;
    device float* out_ptr = gated_v + stream_off;
    for (uint d = tid; d < p.D; d += 256u) {
        out_ptr[d] = gate * v_ptr[d];
    }
}

struct Conv1dParams {
    uint T;
    uint C;
    uint K;         // kernel taps (e.g. 4)
    uint dilation;  // 1 for GDN, ngram_size (3) for PLE
    uint state_len; // (K - 1) * dilation
    uint apply_silu;
};

// Depthwise causal Conv1D with state update.
// Reads from [conv_state (state_len, C), x (T, C)], writes y (T, C) and new_state (state_len, C).
kernel void depthwise_conv1d_stateful(
    const device float* conv_state   [[buffer(0)]], // [state_len, C]
    const device float* x            [[buffer(1)]], // [T, C]
    const device float* w            [[buffer(2)]], // [C, K]
    device float* y                  [[buffer(3)]], // [T, C]
    device float* next_state         [[buffer(4)]], // [state_len, C]
    constant Conv1dParams& p         [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.C || t >= p.T) return;

    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        uint pos = t + k * p.dilation; // in virtual [state_len + T] buffer
        float xv = (pos < p.state_len)
                       ? conv_state[size_t(pos) * p.C + c]
                       : x[size_t(pos - p.state_len) * p.C + c];
        acc += xv * w[size_t(c) * p.K + k];
    }
    y[size_t(t) * p.C + c] = p.apply_silu ? act_silu(acc) : acc;

    // Last thread row (t == 0) also materializes next_state (the last state_len rows of [state, x]).
    if (t == 0u) {
        uint total = p.state_len + p.T;
        for (uint s = 0; s < p.state_len; ++s) {
            uint src = total - p.state_len + s;
            float v = (src < p.state_len)
                          ? conv_state[size_t(src) * p.C + c]
                          : x[size_t(src - p.state_len) * p.C + c];
            next_state[size_t(s) * p.C + c] = v;
        }
    }
}

kernel void copy_f32(
    const device float* src          [[buffer(0)]],
    device float* dst                [[buffer(1)]],
    constant uint& count             [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid < count) dst[gid] = src[gid];
}

kernel void add_two_inplace(
    device float* H                  [[buffer(0)]],
    const device float* a            [[buffer(1)]],
    const device float* b            [[buffer(2)]],
    constant uint& count             [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= count) return;
    H[gid] += a[gid] + b[gid];
}

// ============================================================================
// 6. Gated DeltaNet (GDN): Split + L2 Norm + Gates + Recurrence + NormGated
// ============================================================================

struct GdnPrepParams {
    uint T;
    uint Hk;
    uint Hv;
    uint Dk;
    uint Dv;
};

// Splits conv_out [T, 2*Hk*Dk + Hv*Dv] into L2-normalized q (scaled by Dk^-0.5), L2-normalized k, v.
// Grid: (Hk + Hk + Hv, T, 1), Threadgroup: (32, 1, 1) -> 1 SIMD group per head.
kernel void gdn_split_l2norm(
    const device float* conv_out     [[buffer(0)]],
    device float* q_out              [[buffer(1)]], // [T, Hk, Dk]
    device float* k_out              [[buffer(2)]], // [T, Hk, Dk]
    device float* v_out              [[buffer(3)]], // [T, Hv, Dv]
    constant GdnPrepParams& p        [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h_global = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;

    uint key_dim = p.Hk * p.Dk;
    uint val_dim = p.Hv * p.Dv;
    uint conv_dim = 2u * key_dim + val_dim;
    const device float* row = conv_out + size_t(t) * conv_dim;

    if (h_global < p.Hk) {
        // Query head
        uint h = h_global;
        const device float* src = row + h * p.Dk;
        device float* dst = q_out + (size_t(t) * p.Hk + h) * p.Dk;
        float ss = 0.0f;
        for (uint d = lane; d < p.Dk; d += 32u) {
            float x = src[d];
            ss += x * x;
        }
        ss = simd_sum(ss);
        float scale = rsqrt(ss + 1e-6f) * rsqrt(float(p.Dk));
        for (uint d = lane; d < p.Dk; d += 32u) {
            dst[d] = src[d] * scale;
        }
    } else if (h_global < 2u * p.Hk) {
        // Key head
        uint h = h_global - p.Hk;
        const device float* src = row + key_dim + h * p.Dk;
        device float* dst = k_out + (size_t(t) * p.Hk + h) * p.Dk;
        float ss = 0.0f;
        for (uint d = lane; d < p.Dk; d += 32u) {
            float x = src[d];
            ss += x * x;
        }
        ss = simd_sum(ss);
        float scale = rsqrt(ss + 1e-6f);
        for (uint d = lane; d < p.Dk; d += 32u) {
            dst[d] = src[d] * scale;
        }
    } else {
        // Value head
        uint h = h_global - 2u * p.Hk;
        if (h >= p.Hv) return;
        const device float* src = row + 2u * key_dim + h * p.Dv;
        device float* dst = v_out + (size_t(t) * p.Hv + h) * p.Dv;
        for (uint d = lane; d < p.Dv; d += 32u) {
            dst[d] = src[d];
        }
    }
}

struct GdnFusedConvSplitParams {
    uint T;
    uint Hk;
    uint Hv;
    uint Dk;
    uint Dv;
    uint K_conv;    // conv kernel dim (4 for Qwen4)
    uint state_len; // K_conv - 1 (3 for Qwen4)
};

// Fused Depthwise Causal Conv1D + SiLU + Split + L2Norm for Gated DeltaNet!
// Eliminates gdn_conv_out DRAM round-trip, 30 barriers/step, and 30 dispatches/step across all T!
// Grid: (2 * Hk + Hv, T, 1), Threadgroup: (32, 1, 1).
kernel void gdn_conv1d_silu_split_l2norm(
    const device float* conv_state   [[buffer(0)]], // [state_len, conv_dim]
    const device float* x            [[buffer(1)]], // [T, conv_dim]
    const device float* w            [[buffer(2)]], // [conv_dim, K_conv]
    device float* next_state         [[buffer(3)]], // [state_len, conv_dim]
    device float* q_out              [[buffer(4)]], // [T, Hk, Dk]
    device float* k_out              [[buffer(5)]], // [T, Hk, Dk]
    device float* v_out              [[buffer(6)]], // [T, Hv, Dv]
    constant GdnFusedConvSplitParams& p [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h_global = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;

    uint key_dim = p.Hk * p.Dk;
    uint val_dim = p.Hv * p.Dv;
    uint conv_dim = 2u * key_dim + val_dim;

    uint c_base = 0u;
    uint head_dim = 0u;
    uint mode = 0u; // 0: Q (L2 * Dk^-0.5), 1: K (L2), 2: V (identity)
    device float* dst = nullptr;

    if (h_global < p.Hk) {
        c_base = h_global * p.Dk;
        head_dim = p.Dk;
        mode = 0u;
        dst = q_out + (size_t(t) * p.Hk + h_global) * p.Dk;
    } else if (h_global < 2u * p.Hk) {
        uint h = h_global - p.Hk;
        c_base = key_dim + h * p.Dk;
        head_dim = p.Dk;
        mode = 1u;
        dst = k_out + (size_t(t) * p.Hk + h) * p.Dk;
    } else {
        uint h = h_global - 2u * p.Hk;
        if (h >= p.Hv) return;
        c_base = 2u * key_dim + h * p.Dv;
        head_dim = p.Dv;
        mode = 2u;
        dst = v_out + (size_t(t) * p.Hv + h) * p.Dv;
    }

    float vals[8];
    uint n_el = 0u;
    float ss = 0.0f;
    uint total_rows = p.state_len + p.T;

    for (uint d = lane; d < head_dim; d += 32u) {
        uint c = c_base + d;
        float acc = 0.0f;
        const device float* wc = w + size_t(c) * p.K_conv;
        for (uint k = 0u; k < p.K_conv; ++k) {
            uint pos = t + k;
            float xv = (pos < p.state_len)
                           ? conv_state[size_t(pos) * conv_dim + c]
                           : x[size_t(pos - p.state_len) * conv_dim + c];
            acc += xv * wc[k];
        }
        float yv = act_silu(acc);
        if (t == 0u) {
            for (uint s = 0u; s < p.state_len; ++s) {
                uint src = total_rows - p.state_len + s;
                next_state[size_t(s) * conv_dim + c] =
                    (src < p.state_len) ? conv_state[size_t(src) * conv_dim + c]
                                        : x[size_t(src - p.state_len) * conv_dim + c];
            }
        }
        if (mode == 2u) {
            dst[d] = yv;
        } else {
            vals[n_el++] = yv;
            ss += yv * yv;
        }
    }

    if (mode != 2u) {
        ss = simd_sum(ss);
        float scale = rsqrt(ss + 1e-6f) * ((mode == 0u) ? rsqrt(float(head_dim)) : 1.0f);
        uint idx = 0u;
        for (uint d = lane; d < head_dim; d += 32u) {
            dst[d] = vals[idx++] * scale;
        }
    }
}

struct GdnGatesZbaParams {
    uint Hv;
    uint T;
    uint val_dim;
    uint zba_stride; // val_dim + 2 * Hv
};

kernel void gdn_compute_gates_zba(
    const device float* zba          [[buffer(0)]], // [T, val_dim + 2*Hv] (z | b | a)
    const device float* A_log        [[buffer(1)]], // [Hv]
    const device float* dt_bias      [[buffer(2)]], // [Hv]
    device float* g_out              [[buffer(3)]], // [T, Hv]
    device float* beta_out           [[buffer(4)]], // [T, Hv]
    constant GdnGatesZbaParams& p    [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint hv = gid.x;
    uint t = gid.y;
    if (hv >= p.Hv || t >= p.T) return;
    size_t row = size_t(t) * p.zba_stride;
    float bv = zba[row + p.val_dim + hv];
    float av = zba[row + p.val_dim + p.Hv + hv];
    size_t idx = size_t(t) * p.Hv + hv;
    float sp = act_softplus(av + dt_bias[hv]);
    g_out[idx] = exp(-exp(A_log[hv]) * sp);
    beta_out[idx] = act_sigmoid(bv);
}

kernel void gdn_compute_gates(
    const device float* a            [[buffer(0)]], // [T, Hv]
    const device float* b            [[buffer(1)]], // [T, Hv]
    const device float* A_log        [[buffer(2)]], // [Hv]
    const device float* dt_bias      [[buffer(3)]], // [Hv]
    device float* g_out              [[buffer(4)]], // [T, Hv]
    device float* beta_out           [[buffer(5)]], // [T, Hv]
    constant uint2& dims             [[buffer(6)]], // (Hv, T)
    uint2 gid                        [[thread_position_in_grid]])
{
    uint hv = gid.x;
    uint t = gid.y;
    if (hv >= dims.x || t >= dims.y) return;
    size_t idx = size_t(t) * dims.x + hv;
    float sp = act_softplus(a[idx] + dt_bias[hv]);
    g_out[idx] = exp(-exp(A_log[hv]) * sp);
    beta_out[idx] = act_sigmoid(b[idx]);
}

struct GdnRecurParams {
    uint T;
    uint Hk;
    uint Hv;
    uint Dk;
    uint Dv;
    uint mode;       // 0: normal, 1: capture pre_state once before loop, 2: replay from pre_state (skip y_out)
    uint state_bf16; // 0: FP32 state_io/pre_state, 1: BF16 storage (accumulates in exact FP32!)
};

// Register-resident FP32 Gated DeltaNet recurrence (supports FP32 or BF16 state storage).
// Works for both small fixture Dk=8 and full Qwen4-35B-A3B Dk=128 (4 regs/lane).
// Grid: (32, Dv, Hv), Threadgroup: (32, 4, 1) (or (32, min(4, Dv), 1)).
kernel void gdn_recurrence(
    const device float* q            [[buffer(0)]], // [T, Hk, Dk]
    const device float* k            [[buffer(1)]], // [T, Hk, Dk]
    const device float* v            [[buffer(2)]], // [T, Hv, Dv]
    const device float* g            [[buffer(3)]], // [T, Hv]
    const device float* beta         [[buffer(4)]], // [T, Hv]
    device uchar* state_io_raw       [[buffer(5)]], // [Hv, Dv, Dk] (FP32 or BF16, updated in-place)
    device float* y_out              [[buffer(6)]], // [T, Hv, Dv] (unused in mode==2)
    device uchar* pre_state_raw      [[buffer(7)]], // [Hv, Dv, Dk] (written in mode==1, read in mode==2)
    constant GdnRecurParams& p       [[buffer(8)]],
    uint3 gid                        [[thread_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint dv = gid.y;
    uint hv = gid.z;
    if (dv >= p.Dv || hv >= p.Hv) return;
    uint hk = hv / (p.Hv / p.Hk);

    auto load_s = [&](const device uchar* buf, size_t idx) -> float {
        return p.state_bf16
                   ? bf16_to_f32(reinterpret_cast<const device ushort*>(buf)[idx])
                   : reinterpret_cast<const device float*>(buf)[idx];
    };
    auto store_s = [&](device uchar* buf, size_t idx, float val) {
        if (p.state_bf16) {
            reinterpret_cast<device ushort*>(buf)[idx] = f32_to_bf16(val);
        } else {
            reinterpret_cast<device float*>(buf)[idx] = val;
        }
    };

    // Fast 128-bit coalesced vector specialization for Qwen4-35B-A3B exact Dk=128 (1 float4 / ushort4 per lane -> 512B/256B contiguous warp burst!).
    size_t s_base = (size_t(hv) * p.Dv + dv) * p.Dk;
    const device uchar* src_raw = (p.mode == 2u) ? pre_state_raw : state_io_raw;
    if (p.Dk == 128u) {
        uint d_off = lane * 4u;
        float4 s;
        if (p.state_bf16) {
            ushort4 sb = *reinterpret_cast<const device packed_ushort4*>(
                reinterpret_cast<const device ushort*>(src_raw) + s_base + d_off);
            s = float4(bf16_to_f32(sb.x), bf16_to_f32(sb.y), bf16_to_f32(sb.z), bf16_to_f32(sb.w));
            if (p.mode == 1u) {
                *reinterpret_cast<device packed_ushort4*>(
                    reinterpret_cast<device ushort*>(pre_state_raw) + s_base + d_off) = sb;
            }
        } else {
            s = *reinterpret_cast<const device float4*>(
                reinterpret_cast<const device float*>(src_raw) + s_base + d_off);
            if (p.mode == 1u) {
                *reinterpret_cast<device float4*>(
                    reinterpret_cast<device float*>(pre_state_raw) + s_base + d_off) = s;
            }
        }
        for (uint t = 0; t < p.T; ++t) {
            float gt = g[size_t(t) * p.Hv + hv];
            float bt = beta[size_t(t) * p.Hv + hv];
            float4 k4 = *reinterpret_cast<const device float4*>(k + (size_t(t) * p.Hk + hk) * 128u + d_off);
            s *= gt;
            float kv_mem = simd_sum(dot(s, k4));
            float vt = v[(size_t(t) * p.Hv + hv) * p.Dv + dv];
            float delta = (vt - kv_mem) * bt;
            s = fma(k4, delta, s);
            if (p.mode != 2u) {
                float4 q4 = *reinterpret_cast<const device float4*>(q + (size_t(t) * p.Hk + hk) * 128u + d_off);
                float out_val = simd_sum(dot(s, q4));
                if (lane == 0u) y_out[(size_t(t) * p.Hv + hv) * p.Dv + dv] = out_val;
            }
        }
        if (p.state_bf16) {
            ushort4 out_sb = ushort4(f32_to_bf16(s.x), f32_to_bf16(s.y), f32_to_bf16(s.z), f32_to_bf16(s.w));
            *reinterpret_cast<device packed_ushort4*>(
                reinterpret_cast<device ushort*>(state_io_raw) + s_base + d_off) = out_sb;
        } else {
            *reinterpret_cast<device float4*>(
                reinterpret_cast<device float*>(state_io_raw) + s_base + d_off) = s;
        }
        return;
    }

    // Generic fallback for other Dk (e.g. Dk=8 contract fixture).
    float st[8];
    uint n_el = 0;
    for (uint d = lane; d < p.Dk; d += 32u) {
        float val = load_s(src_raw, s_base + d);
        st[n_el++] = val;
        if (p.mode == 1u) store_s(pre_state_raw, s_base + d, val);
    }
    for (uint t = 0; t < p.T; ++t) {
        float gt = g[size_t(t) * p.Hv + hv];
        float bt = beta[size_t(t) * p.Hv + hv];
        const device float* k_ptr = k + (size_t(t) * p.Hk + hk) * p.Dk;

        float kv_mem = 0.0f;
        uint idx = 0;
        for (uint d = lane; d < p.Dk; d += 32u) {
            st[idx] *= gt;
            kv_mem += st[idx] * k_ptr[d];
            ++idx;
        }
        kv_mem = simd_sum(kv_mem);

        float vt = v[(size_t(t) * p.Hv + hv) * p.Dv + dv];
        float delta = (vt - kv_mem) * bt;

        if (p.mode != 2u) {
            const device float* q_ptr = q + (size_t(t) * p.Hk + hk) * p.Dk;
            float out_val = 0.0f;
            idx = 0;
            for (uint d = lane; d < p.Dk; d += 32u) {
                st[idx] += k_ptr[d] * delta;
                out_val += st[idx] * q_ptr[d];
                ++idx;
            }
            out_val = simd_sum(out_val);
            if (lane == 0u) {
                y_out[(size_t(t) * p.Hv + hv) * p.Dv + dv] = out_val;
            }
        } else {
            idx = 0;
            for (uint d = lane; d < p.Dk; d += 32u) {
                st[idx] += k_ptr[d] * delta;
                ++idx;
            }
        }
    }

    uint idx = 0;
    for (uint d = lane; d < p.Dk; d += 32u) {
        store_s(state_io_raw, s_base + d, st[idx++]);
    }
}

struct GdnChunkParams {
    uint T;
    uint num_chunks; // div_up(T, 16)
    uint Hk;
    uint Hv;
    uint Dv;         // multiple of 16 (128 for Qwen4-35B-A3B); Dk == 128 fixed
    uint state_bf16; // 0: FP32 state_io, 1: BF16 state_io
};

// Stage 1 of Exact Chunked Parallel Gated DeltaNet (C=16, Dk=128):
// Computes WY transform T = (I + A)^-1, W = T(beta*Gamma*K), U = T(beta*V),
// M = causal(gamma * Q K^T), Q_scaled = Gamma*Q, K_end = gamma_end * K across all (hv, chunk) in parallel!
// Grid: (Hv, num_chunks, 1), Threadgroup: (128, 1, 1) (4 SIMDs = 128 threads = 1 thread per Dk dim).
kernel void gdn_chunk16_prep(
    const device float* q            [[buffer(0)]], // [T, Hk, 128]
    const device float* k            [[buffer(1)]], // [T, Hk, 128]
    const device float* v            [[buffer(2)]], // [T, Hv, Dv]
    const device float* g            [[buffer(3)]], // [T, Hv]
    const device float* beta         [[buffer(4)]], // [T, Hv]
    device float* W_out              [[buffer(5)]], // [Hv, num_chunks*16, 128]
    device float* U_out              [[buffer(6)]], // [Hv, num_chunks*16, Dv]
    device float* Qs_out             [[buffer(7)]], // [Hv, num_chunks*16, 128]
    device float* Ke_out             [[buffer(8)]], // [Hv, num_chunks*16, 128]
    device float* M_out              [[buffer(9)]], // [Hv, num_chunks, 16, 16]
    device float* decay_out          [[buffer(10)]],// [Hv, num_chunks]
    constant GdnChunkParams& p       [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint hv = tgid.x;
    uint b = tgid.y;
    if (hv >= p.Hv || b >= p.num_chunks) return;
    uint hk = hv / (p.Hv / p.Hk);
    uint t0 = b * 16u;
    uint cb = min(16u, p.T - t0);
    uint T_pad = p.num_chunks * 16u;

    threadgroup float K_s[16][128]; // 8 KB
    threadgroup float A_s[16][16];  // 1 KB
    threadgroup float T_s[16][16];  // 1 KB
    threadgroup float L_s[16];      // cumulative log(g)
    threadgroup float G_s[16];      // exp(L_s[i]) = Gamma_i
    threadgroup float B_s[16];      // beta_i

    if (tid < 16u) {
        float gv = (tid < cb) ? g[size_t(t0 + tid) * p.Hv + hv] : 1.0f;
        B_s[tid] = (tid < cb) ? beta[size_t(t0 + tid) * p.Hv + hv] : 0.0f;
        L_s[tid] = log(max(gv, 1e-20f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint i = 1u; i < 16u; ++i) L_s[i] += L_s[i - 1u];
        for (uint i = 0u; i < 16u; ++i) G_s[i] = exp(L_s[i]);
        decay_out[size_t(hv) * p.num_chunks + b] = G_s[15];
    }

    // Load K_s[0..15][0..127] (1 col per thread across 128 threads!)
    for (uint i = 0u; i < 16u; ++i) {
        K_s[i][tid] = (i < cb) ? k[(size_t(t0 + i) * p.Hk + hk) * 128u + tid] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute strictly lower-triangular A[i][j] = beta_i * exp(L_i - L_j) * dot(k_i, k_j)
    uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    for (uint i = simd_gid; i < 16u; i += 4u) {
        float ki0 = K_s[i][d0], ki1 = K_s[i][d1], ki2 = K_s[i][d2], ki3 = K_s[i][d3];
        float bi = B_s[i];
        float li = L_s[i];
        for (uint j = 0u; j < i; ++j) {
            float dp = simd_sum(ki0 * K_s[j][d0] + ki1 * K_s[j][d1] + ki2 * K_s[j][d2] + ki3 * K_s[j][d3]);
            if (lane == 0u) {
                A_s[i][j] = (i < cb) ? (bi * exp(li - L_s[j]) * dp) : 0.0f;
            }
        }
        if (lane == 0u) {
            for (uint j = i; j < 16u; ++j) A_s[i][j] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel column-wise inversion T = (I + A)^-1 (16 columns in parallel across threads 0..15!)
    if (tid < 16u) {
        uint j = tid;
        for (uint i = 0u; i < j; ++i) T_s[i][j] = 0.0f;
        T_s[j][j] = 1.0f;
        for (uint i = j + 1u; i < 16u; ++i) {
            float s = 0.0f;
            for (uint m = j; m < i; ++m) s += A_s[i][m] * T_s[m][j];
            T_s[i][j] = -s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute W = T * (beta * Gamma * K) and K_end = exp(L_15 - L_i) * K (1 Dk col per thread!)
    size_t dk_base = (size_t(hv) * T_pad + t0) * 128u;
    float bgk[16];
    for (uint m = 0u; m < 16u; ++m) bgk[m] = B_s[m] * G_s[m] * K_s[m][tid];
    float L_end = L_s[15];
    for (uint i = 0u; i < 16u; ++i) {
        float wv = 0.0f;
        if (i < cb) {
            for (uint m = 0u; m <= i; ++m) wv += T_s[i][m] * bgk[m];
            Ke_out[dk_base + size_t(i) * 128u + tid] = exp(L_end - L_s[i]) * K_s[i][tid];
        } else {
            Ke_out[dk_base + size_t(i) * 128u + tid] = 0.0f;
        }
        W_out[dk_base + size_t(i) * 128u + tid] = wv;
    }

    // Compute Q_scaled = Gamma * Q and M[i][j] = exp(L_i - L_j) * dot(q_i, k_j) (j <= i)
    device float* M_dst = M_out + (size_t(hv) * p.num_chunks + b) * 256u;
    for (uint i = simd_gid; i < 16u; i += 4u) {
        float qi0 = 0.0f, qi1 = 0.0f, qi2 = 0.0f, qi3 = 0.0f;
        if (i < cb) {
            const device float* qp = q + (size_t(t0 + i) * p.Hk + hk) * 128u;
            qi0 = qp[d0]; qi1 = qp[d1]; qi2 = qp[d2]; qi3 = qp[d3];
        }
        float gi = G_s[i];
        device float* qsd = Qs_out + dk_base + size_t(i) * 128u;
        qsd[d0] = qi0 * gi; qsd[d1] = qi1 * gi; qsd[d2] = qi2 * gi; qsd[d3] = qi3 * gi;

        float li = L_s[i];
        for (uint j = 0u; j <= i; ++j) {
            float dp = simd_sum(qi0 * K_s[j][d0] + qi1 * K_s[j][d1] + qi2 * K_s[j][d2] + qi3 * K_s[j][d3]);
            if (lane == 0u) M_dst[i * 16u + j] = (i < cb) ? (exp(li - L_s[j]) * dp) : 0.0f;
        }
        if (lane == 0u) {
            for (uint j = i + 1u; j < 16u; ++j) M_dst[i * 16u + j] = 0.0f;
        }
    }

    // Compute U = T * (beta * V) across all Dv cols
    size_t dv_base = (size_t(hv) * T_pad + t0) * p.Dv;
    for (uint d = tid; d < p.Dv; d += 128u) {
        float bv[16];
        for (uint m = 0u; m < 16u; ++m) {
            bv[m] = (m < cb) ? (B_s[m] * v[(size_t(t0 + m) * p.Hv + hv) * p.Dv + d]) : 0.0f;
        }
        for (uint i = 0u; i < 16u; ++i) {
            float uv = 0.0f;
            if (i < cb) {
                for (uint m = 0u; m <= i; ++m) uv += T_s[i][m] * bv[m];
            }
            U_out[dv_base + size_t(i) * p.Dv + d] = uv;
        }
    }
}

// Stage 2 of Exact Chunked Parallel Gated DeltaNet (C=16, Dk=128, FP32 hardware simdgroup_float8x8 MMA!):
// Holds S_tile[16, 128] in 8 KB SRAM across all chunks -> reads/writes state_io ONCE total!
// Grid: (Dv/16, Hv, 1) -> 256 TGs for Qwen4-35B-A3B, Threadgroup: (128, 1, 1) (4 SIMDs = 2x2 tiles).
kernel void gdn_chunk16_state_mma(
    const device float* W_in         [[buffer(0)]], // [Hv, num_chunks*16, 128]
    const device float* U_in         [[buffer(1)]], // [Hv, num_chunks*16, Dv]
    const device float* Qs_in        [[buffer(2)]], // [Hv, num_chunks*16, 128]
    const device float* Ke_in        [[buffer(3)]], // [Hv, num_chunks*16, 128]
    const device float* M_in         [[buffer(4)]], // [Hv, num_chunks, 16, 16]
    const device float* decay_in     [[buffer(5)]], // [Hv, num_chunks]
    device uchar* state_io_raw       [[buffer(6)]], // [Hv, Dv, 128] (FP32 or BF16)
    device float* y_out              [[buffer(7)]], // [T, Hv, Dv]
    constant GdnChunkParams& p       [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]])
{
    uint dv0 = tgid.x * 16u;
    uint hv = tgid.y;
    if (dv0 >= p.Dv || hv >= p.Hv) return;

    threadgroup float S_s[16 * 128];   // 8 KB: [16 (dv), 128 (dk)]
    threadgroup float X_s[16 * 32];    // 2 KB: streaming BK=32 tile of W / Qs / Ke
    threadgroup float Vn_s[16 * 16];   // 1 KB: V_new [16, 16]
    threadgroup float Aux_s[16 * 16];  // 1 KB: M_b [16, 16] -> Y_b [16, 16]

    // Load S_s[16, 128] ONCE from DRAM (FP32 or BF16 -> FP32 SRAM)
    size_t s_off = (size_t(hv) * p.Dv + dv0) * 128u;
    if (p.state_bf16) {
        const device ushort* s16 = reinterpret_cast<const device ushort*>(state_io_raw) + s_off;
        for (uint i = tid; i < 16u * 128u; i += 128u) S_s[i] = bf16_to_f32(s16[i]);
    } else {
        const device float* s32 = reinterpret_cast<const device float*>(state_io_raw) + s_off;
        for (uint i = tid; i < 16u * 128u; i += 128u) S_s[i] = s32[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = (simd_gid >> 1) * 8u; // 0 or 8
    uint sg_n = (simd_gid & 1u) * 8u; // 0 or 8
    uint sg_k = (simd_gid & 1u) * 16u;
    uint T_pad = p.num_chunks * 16u;

    uint x_row = tid >> 3;        // 0..15
    uint x_col = (tid & 7u) * 4u; // 0..28

    for (uint b = 0u; b < p.num_chunks; ++b) {
        uint t0 = b * 16u;
        size_t dk_off = (size_t(hv) * T_pad + t0) * 128u;
        size_t dv_off = (size_t(hv) * T_pad + t0) * p.Dv + dv0;

        // 1. WS_T [16, 16] = W_b [16, 128] @ S_s [16, 128]^T
        simdgroup_float8x8 cw = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            float4 v = *reinterpret_cast<const device float4*>(W_in + dk_off + size_t(x_row) * 128u + k0 + x_col);
            *reinterpret_cast<threadgroup float4*>(X_s + x_row * 32u + x_col) = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 a, bm;
                simdgroup_load(a, X_s, 32, ulong2(ks, sg_m), false);
                simdgroup_load(bm, S_s, 128, ulong2(k0 + ks, sg_n), true);
                simdgroup_multiply_accumulate(cw, a, bm, cw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(cw, Vn_s, 16, ulong2(sg_n, sg_m), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // V_new[16, 16] = U_b[16, 16] - WS_T[16, 16]; simultaneously load M_b into Aux_s[16, 16]
        const device float* M_src = M_in + (size_t(hv) * p.num_chunks + b) * 256u;
        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 4;
            uint c = i & 15u;
            Vn_s[i] = U_in[dv_off + size_t(r) * p.Dv + c] - Vn_s[i];
            Aux_s[i] = M_src[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Y_b [16, 16] = M_b @ V_new + Qs_b @ S_s^T
        simdgroup_float8x8 cy = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a, bm;
            simdgroup_load(a, Aux_s, 16, ulong2(ks, sg_m), false);
            simdgroup_load(bm, Vn_s, 16, ulong2(sg_n, ks), false);
            simdgroup_multiply_accumulate(cy, a, bm, cy);
        }
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            float4 v = *reinterpret_cast<const device float4*>(Qs_in + dk_off + size_t(x_row) * 128u + k0 + x_col);
            *reinterpret_cast<threadgroup float4*>(X_s + x_row * 32u + x_col) = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 a, bm;
                simdgroup_load(a, X_s, 32, ulong2(ks, sg_m), false);
                simdgroup_load(bm, S_s, 128, ulong2(k0 + ks, sg_n), true);
                simdgroup_multiply_accumulate(cy, a, bm, cy);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(cy, Aux_s, 16, ulong2(sg_n, sg_m), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Write valid Y_b rows to y_out [T, Hv, Dv]
        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 4;
            uint c = i & 15u;
            if (t0 + r < p.T) {
                y_out[(size_t(t0 + r) * p.Hv + hv) * p.Dv + dv0 + c] = Aux_s[i];
            }
        }

        // 3. S_s [16, 128] = decay * S_s + V_new^T [16, 16] @ Ke_b [16, 128]
        float dec = decay_in[size_t(hv) * p.num_chunks + b];
        for (uint i = tid; i < 16u * 128u; i += 128u) S_s[i] *= dec;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            float4 v = *reinterpret_cast<const device float4*>(Ke_in + dk_off + size_t(x_row) * 128u + k0 + x_col);
            *reinterpret_cast<threadgroup float4*>(X_s + x_row * 32u + x_col) = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 cs0, cs1;
            simdgroup_load(cs0, S_s, 128, ulong2(k0 + sg_k, sg_m), false);
            simdgroup_load(cs1, S_s, 128, ulong2(k0 + sg_k + 8u, sg_m), false);
            for (uint ms = 0u; ms < 16u; ms += 8u) {
                simdgroup_float8x8 vt, ke0, ke1;
                simdgroup_load(vt, Vn_s, 16, ulong2(sg_m, ms), true);
                simdgroup_load(ke0, X_s, 32, ulong2(sg_k, ms), false);
                simdgroup_load(ke1, X_s, 32, ulong2(sg_k + 8u, ms), false);
                simdgroup_multiply_accumulate(cs0, vt, ke0, cs0);
                simdgroup_multiply_accumulate(cs1, vt, ke1, cs1);
            }
            simdgroup_store(cs0, S_s, 128, ulong2(k0 + sg_k, sg_m), false);
            simdgroup_store(cs1, S_s, 128, ulong2(k0 + sg_k + 8u, sg_m), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write final S_s[16, 128] ONCE back to DRAM (FP32 or BF16)
    if (p.state_bf16) {
        device ushort* s16 = reinterpret_cast<device ushort*>(state_io_raw) + s_off;
        for (uint i = tid; i < 16u * 128u; i += 128u) s16[i] = f32_to_bf16(S_s[i]);
    } else {
        device float* s32 = reinterpret_cast<device float*>(state_io_raw) + s_off;
        for (uint i = tid; i < 16u * 128u; i += 128u) s32[i] = S_s[i];
    }
}

struct GdnNormGateParams {
    uint T;
    uint Hv;
    uint Dv;
    float eps;
    uint use_sigmoid; // 1 = sigmoid (Qwen4), 0 = silu
    uint z_stride;    // Hv*Dv when unfused, Hv*Dv + 2*Hv when reading directly from fused zba!
};

// One SIMD group (32 lanes) per (t, hv).
kernel void gdn_rmsnorm_gated(
    const device float* x            [[buffer(0)]], // [T, Hv, Dv]
    const device float* z            [[buffer(1)]], // [T, z_stride]
    const device float* weight       [[buffer(2)]], // [Dv] (1-centered!)
    device float* out                [[buffer(3)]], // [T, Hv, Dv]
    constant GdnNormGateParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint hv = tgid.x;
    uint t = tgid.y;
    if (hv >= p.Hv || t >= p.T) return;

    size_t base = (size_t(t) * p.Hv + hv) * p.Dv;
    size_t z_base = size_t(t) * p.z_stride + size_t(hv) * p.Dv;
    float ss = 0.0f;
    for (uint d = lane; d < p.Dv; d += 32u) {
        float v = x[base + d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    float inv_rms = rsqrt(ss / float(p.Dv) + p.eps);

    for (uint d = lane; d < p.Dv; d += 32u) {
        float normed = x[base + d] * inv_rms * weight[d];
        float zv = z[z_base + d];
        float gate = p.use_sigmoid ? act_sigmoid(zv) : act_silu(zv);
        out[base + d] = normed * gate;
    }
}

// ============================================================================
// 7. Qwen Sparse Attention (QSA): Prep QKV/RoPE, Indexer Pool/Score/TopK, GQA
// ============================================================================

struct QsaPrepParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float eps;
    uint kv_dtype; // 0=F32, 1=BF16, 2=Q8 (symmetric int8 + per-token per-head FP32 scale)
};

// Splits qg [T, Hq, 2*D] -> q_out [T, Hq, D] (normed+RoPE) + gate_out [T, Hq*D],
// normalizes+RoPEs k [T, Hkv, D], and appends k & v into KV cache at [past_len..past_len+T-1].
// Grid: (Hq + Hkv, T, 1), Threadgroup: (32, 1, 1)
kernel void qsa_prep_qkv_append(
    const device float* qg           [[buffer(0)]], // [T, Hq, 2*D]
    const device float* k_in         [[buffer(1)]], // [T, Hkv, D]
    const device float* v_in         [[buffer(2)]], // [T, Hkv, D]
    const device float* q_gamma      [[buffer(3)]], // [D]
    const device float* k_gamma      [[buffer(4)]], // [D]
    device float* q_out              [[buffer(5)]], // [T, Hq, D]
    device float* gate_out           [[buffer(6)]], // [T, Hq, D]
    device uchar* k_cache            [[buffer(7)]], // [Hkv, max_seq, D] (f32, bf16, or int8)
    device uchar* v_cache            [[buffer(8)]], // [Hkv, max_seq, D] (f32, bf16, or int8)
    device float* k_scales           [[buffer(9)]], // [Hkv, max_seq] (for Q8)
    device float* v_scales           [[buffer(10)]], // [Hkv, max_seq] (for Q8)
    constant QsaPrepParams& p        [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;
    float pos = float(p.past_len + t);
    uint half_rot = p.rotary_dim >> 1;

    if (idx < p.Hq) {
        uint h = idx;
        const device float* src_q = qg + (size_t(t) * p.Hq + h) * (2u * p.head_dim);
        const device float* src_g = src_q + p.head_dim;
        device float* dst_q = q_out + (size_t(t) * p.Hq + h) * p.head_dim;
        device float* dst_g = gate_out + (size_t(t) * p.Hq + h) * p.head_dim;

        float ss = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = src_q[d];
            ss += v * v;
            dst_g[d] = src_g[d];
        }
        ss = simd_sum(ss);
        float inv_rms = rsqrt(ss / float(p.head_dim) + p.eps);

        for (uint d = lane; d < half_rot; d += 32u) {
            float q0 = src_q[d] * inv_rms * q_gamma[d];
            float q1 = src_q[d + half_rot] * inv_rms * q_gamma[d + half_rot];
            float freq = pos * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
            float c = cos(freq);
            float s = sin(freq);
            dst_q[d] = q0 * c - q1 * s;
            dst_q[d + half_rot] = q1 * c + q0 * s;
        }
        for (uint d = p.rotary_dim + lane; d < p.head_dim; d += 32u) {
            dst_q[d] = src_q[d] * inv_rms * q_gamma[d];
        }
    } else {
        uint h = idx - p.Hq;
        if (h >= p.Hkv) return;
        const device float* src_k = k_in + (size_t(t) * p.Hkv + h) * p.head_dim;
        const device float* src_v = v_in + (size_t(t) * p.Hkv + h) * p.head_dim;
        size_t scale_idx = size_t(h) * p.max_seq + (p.past_len + t);
        size_t cache_row = scale_idx * p.head_dim;

        float ss = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = src_k[d];
            ss += v * v;
        }
        ss = simd_sum(ss);
        float inv_rms = rsqrt(ss / float(p.head_dim) + p.eps);

        if (p.kv_dtype == 2u) {
            threadgroup float k_tmp[256]; // head_dim <= 256
            float k_amax = 0.0f;
            for (uint d = lane; d < half_rot; d += 32u) {
                float k0 = src_k[d] * inv_rms * k_gamma[d];
                float k1 = src_k[d + half_rot] * inv_rms * k_gamma[d + half_rot];
                float freq = pos * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                float r0 = k0 * c - k1 * s;
                float r1 = k1 * c + k0 * s;
                k_tmp[d] = r0;
                k_tmp[d + half_rot] = r1;
                k_amax = max(k_amax, max(fabs(r0), fabs(r1)));
            }
            for (uint d = p.rotary_dim + lane; d < p.head_dim; d += 32u) {
                float r = src_k[d] * inv_rms * k_gamma[d];
                k_tmp[d] = r;
                k_amax = max(k_amax, fabs(r));
            }
            float k_scale = max(simd_max(k_amax) / 127.0f, 1e-8f);
            float k_inv = 1.0f / k_scale;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device char* k_dst = reinterpret_cast<device char*>(k_cache) + cache_row;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                k_dst[d] = char(clamp(rint(k_tmp[d] * k_inv), -127.0f, 127.0f));
            }
            if (lane == 0u) k_scales[scale_idx] = k_scale;

            float v_amax = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                v_amax = max(v_amax, fabs(src_v[d]));
            }
            float v_scale = max(simd_max(v_amax) / 127.0f, 1e-8f);
            float v_inv = 1.0f / v_scale;
            device char* v_dst = reinterpret_cast<device char*>(v_cache) + cache_row;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                v_dst[d] = char(clamp(rint(src_v[d] * v_inv), -127.0f, 127.0f));
            }
            if (lane == 0u) v_scales[scale_idx] = v_scale;
        } else {
            auto store_kv = [&](device uchar* buf, size_t off, float val) {
                if (p.kv_dtype == 1u) {
                    reinterpret_cast<device ushort*>(buf)[off] = f32_to_bf16(val);
                } else {
                    reinterpret_cast<device float*>(buf)[off] = val;
                }
            };

            for (uint d = lane; d < half_rot; d += 32u) {
                float k0 = src_k[d] * inv_rms * k_gamma[d];
                float k1 = src_k[d + half_rot] * inv_rms * k_gamma[d + half_rot];
                float freq = pos * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                store_kv(k_cache, cache_row + d, k0 * c - k1 * s);
                store_kv(k_cache, cache_row + d + half_rot, k1 * c + k0 * s);
            }
            for (uint d = p.rotary_dim + lane; d < p.head_dim; d += 32u) {
                store_kv(k_cache, cache_row + d, src_k[d] * inv_rms * k_gamma[d]);
            }
            for (uint d = lane; d < p.head_dim; d += 32u) {
                store_kv(v_cache, cache_row + d, src_v[d]);
            }
        }
    }
}

struct IndexerPrepParams {
    uint T;
    uint past_len;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float eps;
    uint kv_is_bf16;
};

// Normalizes + RoPEs indexer Q heads and appends raw indexer K + position to indexer cache.
// Grid: (n_heads + 1, T, 1), Threadgroup: (32, 1, 1)
kernel void qsa_indexer_prep(
    const device float* iqk          [[buffer(0)]], // [T, (n_heads+1)*D]
    const device float* q_gamma      [[buffer(1)]], // [D]
    device float* iq_out             [[buffer(2)]], // [T, n_heads, D]
    device uchar* ik_raw_cache       [[buffer(3)]], // [max_seq, D]
    device int* ipos_cache           [[buffer(4)]], // [max_seq]
    constant IndexerPrepParams& p    [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;
    uint pos_i = p.past_len + t;
    float pos = float(pos_i);
    uint half_rot = p.rotary_dim >> 1;

    const device float* row = iqk + size_t(t) * (p.n_heads + 1u) * p.head_dim;
    if (idx < p.n_heads) {
        const device float* src = row + idx * p.head_dim;
        device float* dst = iq_out + (size_t(t) * p.n_heads + idx) * p.head_dim;
        float ss = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = src[d];
            ss += v * v;
        }
        ss = simd_sum(ss);
        float inv_rms = rsqrt(ss / float(p.head_dim) + p.eps);

        for (uint d = lane; d < half_rot; d += 32u) {
            float q0 = src[d] * inv_rms * q_gamma[d];
            float q1 = src[d + half_rot] * inv_rms * q_gamma[d + half_rot];
            float freq = pos * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
            float c = cos(freq);
            float s = sin(freq);
            dst[d] = q0 * c - q1 * s;
            dst[d + half_rot] = q1 * c + q0 * s;
        }
        for (uint d = p.rotary_dim + lane; d < p.head_dim; d += 32u) {
            dst[d] = src[d] * inv_rms * q_gamma[d];
        }
    } else {
        const device float* src_k = row + p.n_heads * p.head_dim;
        size_t off = size_t(pos_i) * p.head_dim;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            if (p.kv_is_bf16) {
                reinterpret_cast<device ushort*>(ik_raw_cache)[off + d] = f32_to_bf16(src_k[d]);
            } else {
                reinterpret_cast<device float*>(ik_raw_cache)[off + d] = src_k[d];
            }
        }
        if (lane == 0u) ipos_cache[pos_i] = int(pos_i);
    }
}

struct IndexerPoolParams {
    uint start_block;
    uint num_blocks;
    uint compress_ratio;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float eps;
    uint kv_is_bf16;
};

// Pools complete blocks [start_block .. start_block + num_blocks - 1]: mean -> k_layernorm -> RoPE.
// Stores pooled keys in BF16 when kv_is_bf16 != 0 (halves memory & scoring bandwidth!), else FP32.
// Grid: (num_blocks, 1, 1), Threadgroup: (32, 1, 1)
kernel void qsa_indexer_pool_blocks(
    const device uchar* ik_raw_cache [[buffer(0)]],
    const device int* ipos_cache     [[buffer(1)]],
    const device float* k_gamma      [[buffer(2)]],
    device uchar* ik_pooled_cache    [[buffer(3)]], // [max_blocks, head_dim] (BF16 or FP32)
    constant IndexerPoolParams& p    [[buffer(4)]],
    uint bid_rel                     [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    if (bid_rel >= p.num_blocks) return;
    uint b = p.start_block + bid_rel;
    uint raw_start = b * p.compress_ratio;
    float inv_r = 1.0f / float(p.compress_ratio);
    float pos = float(ipos_cache[raw_start]);
    uint half_rot = p.rotary_dim >> 1;

    threadgroup float mean_buf[256]; // head_dim <= 256
    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint r = 0; r < p.compress_ratio; ++r) {
            size_t idx = size_t(raw_start + r) * p.head_dim + d;
            float val = p.kv_is_bf16
                            ? bf16_to_f32(reinterpret_cast<const device ushort*>(ik_raw_cache)[idx])
                            : reinterpret_cast<const device float*>(ik_raw_cache)[idx];
            acc += val;
        }
        float m = acc * inv_r;
        mean_buf[d] = m;
        ss += m * m;
    }
    ss = simd_sum(ss);
    float inv_rms = rsqrt(ss / float(p.head_dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    size_t dst_off = size_t(b) * p.head_dim;
    auto store_pooled = [&](uint d, float val) {
        if (p.kv_is_bf16) {
            reinterpret_cast<device ushort*>(ik_pooled_cache)[dst_off + d] = f32_to_bf16(val);
        } else {
            reinterpret_cast<device float*>(ik_pooled_cache)[dst_off + d] = val;
        }
    };
    for (uint d = lane; d < half_rot; d += 32u) {
        float k0 = mean_buf[d] * inv_rms * k_gamma[d];
        float k1 = mean_buf[d + half_rot] * inv_rms * k_gamma[d + half_rot];
        float freq = pos * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
        float c = cos(freq);
        float s = sin(freq);
        store_pooled(d, k0 * c - k1 * s);
        store_pooled(d + half_rot, k1 * c + k0 * s);
    }
    for (uint d = p.rotary_dim + lane; d < p.head_dim; d += 32u) {
        store_pooled(d, mean_buf[d] * inv_rms * k_gamma[d]);
    }
}

struct IndexerScoreParams {
    uint T;
    uint past_len;
    uint n_heads;
    uint head_dim;
    uint max_complete_blocks;
    uint compress_ratio;
    uint block_topk;
    uint kv_is_bf16;
};

// Computes QSA block scores: sum_h max(0, dot(iq[t,h], ik_pooled[b])) / sqrt(head_dim).
// Vectorized for head_dim == 128 (loads ik_pooled[b] ONCE per block in registers -> 8x less bandwidth!).
// Grid: (ceil(max_complete_blocks / 4), T, 1), Threadgroup: (32, 4, 1)
kernel void qsa_indexer_scores(
    const device float* iq           [[buffer(0)]], // [T, n_heads, head_dim]
    const device uchar* ik_pooled    [[buffer(1)]], // [max_blocks, head_dim] (BF16 or FP32)
    device float* scores             [[buffer(2)]], // [T, max_complete_blocks]
    constant IndexerScoreParams& p   [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint b = tgid.x * 4u + simd_gid;
    uint t = tgid.y;
    if (b >= p.max_complete_blocks || t >= p.T) return;

    uint query_end = p.past_len + t + 1u;
    uint valid_blocks = query_end / p.compress_ratio;
    if (b >= valid_blocks) {
        if (lane == 0u) scores[size_t(t) * p.max_complete_blocks + b] = -3.4028234663852886e38f;
        return;
    }

    float total = 0.0f;
    if (p.head_dim == 128u) {
        size_t k_off = size_t(b) * 128u + lane * 4u;
        float4 kv;
        if (p.kv_is_bf16) {
            ushort4 u = *reinterpret_cast<const device packed_ushort4*>(
                reinterpret_cast<const device ushort*>(ik_pooled) + k_off);
            kv = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
        } else {
            kv = *reinterpret_cast<const device float4*>(
                reinterpret_cast<const device float*>(ik_pooled) + k_off);
        }
        for (uint h = 0; h < p.n_heads; ++h) {
            float4 qv = *reinterpret_cast<const device float4*>(iq + (size_t(t) * p.n_heads + h) * 128u + lane * 4u);
            float dot_val = simd_sum(dot(qv, kv));
            total += max(dot_val, 0.0f);
        }
    } else {
        size_t k_off = size_t(b) * p.head_dim;
        for (uint h = 0; h < p.n_heads; ++h) {
            const device float* q_ptr = iq + (size_t(t) * p.n_heads + h) * p.head_dim;
            float dot_val = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                float kv = p.kv_is_bf16
                               ? bf16_to_f32(reinterpret_cast<const device ushort*>(ik_pooled)[k_off + d])
                               : reinterpret_cast<const device float*>(ik_pooled)[k_off + d];
                dot_val += q_ptr[d] * kv;
            }
            dot_val = simd_sum(dot_val);
            total += max(dot_val, 0.0f);
        }
    }
    if (lane == 0u) {
        scores[size_t(t) * p.max_complete_blocks + b] = total * rsqrt(float(p.head_dim));
    }
}

// Exact GPU 4-pass 8-bit Radix Top-K over ANY number of blocks (up to 1M context!).
// One threadgroup (256 threads) per token t. Writes top block_topk block indices to selected_blocks[t, :].
kernel void qsa_select_topk_blocks(
    const device float* scores       [[buffer(0)]], // [T, max_complete_blocks]
    device uint* selected_blocks     [[buffer(1)]], // [T, block_topk]
    constant IndexerScoreParams& p   [[buffer(2)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    if (t >= p.T) return;
    uint query_end = p.past_len + t + 1u;
    uint valid_blocks = query_end / p.compress_ratio;
    if (valid_blocks <= p.block_topk) return; // dense causal arm handles this row

    const device float* row = scores + size_t(t) * p.max_complete_blocks;
    device uint* out = selected_blocks + size_t(t) * p.block_topk;

    threadgroup atomic_uint hist[256];
    threadgroup uint prefix_val;
    threadgroup uint remain_k;
    threadgroup atomic_uint out_cursor;

    if (tid == 0u) {
        prefix_val = 0u;
        remain_k = p.block_topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 passes from MSB byte (shift=24) to LSB byte (shift=0) to find exact K-th largest sortable key.
    for (int pass = 3; pass >= 0; --pass) {
        uint shift = uint(pass * 8);
        uint mask_above = (pass == 3) ? 0u : (~0u << (shift + 8u));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cur_prefix = prefix_val;
        for (uint b = tid; b < valid_blocks; b += 256u) {
            uint key = float_to_sortable_uint(row[b]);
            if ((key & mask_above) == cur_prefix) {
                uint bucket = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rk = remain_k;
            for (int bucket = 255; bucket >= 0; --bucket) {
                uint cnt = atomic_load_explicit(&hist[bucket], memory_order_relaxed);
                if (rk <= cnt) {
                    prefix_val = cur_prefix | (uint(bucket) << shift);
                    remain_k = rk;
                    break;
                }
                rk -= cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh = prefix_val;
    if (tid == 0u) atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass A: collect all strictly greater than threshold.
    for (uint b = tid; b < valid_blocks; b += 256u) {
        uint key = float_to_sortable_uint(row[b]);
        if (key > thresh) {
            uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
            if (pos < p.block_topk) out[pos] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass B: fill ties == threshold deterministically by highest block index (recency bias, matching MLX).
    if (tid == 0u) {
        uint cur = atomic_load_explicit(&out_cursor, memory_order_relaxed);
        for (int b = int(valid_blocks) - 1; b >= 0 && cur < p.block_topk; --b) {
            uint key = float_to_sortable_uint(row[b]);
            if (key == thresh) {
                out[cur++] = uint(b);
            }
        }
    }
}

struct QsaAttnParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint compress_ratio;
    uint block_topk;
    float scale;
    uint kv_dtype;   // 0=F32, 1=BF16, 2=Q8
    uint num_splits; // 1 for standard single-TG GQA, >1 (e.g. 8) for FlashDecoding Split-KV
};

inline float4 bf16x4_to_f32(ushort4 v) {
    return float4(bf16_to_f32(v.x), bf16_to_f32(v.y), bf16_to_f32(v.z), bf16_to_f32(v.w));
}

// Online FlashAttention GQA kernel supporting BOTH dense causal and QSA sparse selected blocks + tail,
// fused with sigmoid output gate (output * sigmoid(gate)). Supports F32, BF16, and 8-bit Q8 KV caches
// with vectorized 4-wide loads (packed_char4 / packed_ushort4 / float4) for head_dim == 256!
// Grid: (Hq, T, 1), Threadgroup: (256, 1, 1) (8 SIMD groups = 256 threads).
kernel void qsa_sparse_gqa_gated(
    const device float* q            [[buffer(0)]], // [T, Hq, D]
    const device uchar* k_cache      [[buffer(1)]], // [Hkv, max_seq, D]
    const device uchar* v_cache      [[buffer(2)]], // [Hkv, max_seq, D]
    const device uint* sel_blocks    [[buffer(3)]], // [T, block_topk]
    const device float* gate         [[buffer(4)]], // [T, Hq, D]
    device float* out                [[buffer(5)]], // [T, Hq, D]
    const device float* k_scales     [[buffer(6)]], // [Hkv, max_seq] (for Q8)
    const device float* v_scales     [[buffer(7)]], // [Hkv, max_seq] (for Q8)
    constant QsaAttnParams& p        [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint hq = tgid.x;
    uint t = tgid.y;
    if (hq >= p.Hq || t >= p.T) return;

    uint hkv = hq / (p.Hq / p.Hkv);
    uint query_end = p.past_len + t + 1u;
    uint complete_cnt = query_end / p.compress_ratio;
    bool use_sparse = (complete_cnt > p.block_topk);
    uint tail_start = complete_cnt * p.compress_ratio;
    uint tail_len = query_end - tail_start;
    uint num_attend = use_sparse ? (p.block_topk * p.compress_ratio + tail_len) : query_end;

    const device float* q_ptr = q + (size_t(t) * p.Hq + hq) * p.head_dim;
    size_t kv_head_scale_base = size_t(hkv) * p.max_seq;
    size_t kv_head_base = kv_head_scale_base * p.head_dim;
    const device uint* my_blocks = sel_blocks + size_t(t) * p.block_topk;
    uint sparse_body = p.block_topk * p.compress_ratio;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_out[8][256]; // head_dim <= 256

    float max_score = -3.4028234663852886e38f;
    float sum_exp = 0.0f;

    if (p.head_dim == 256u) {
        // Vectorized contiguous 8 dims/lane (2 x float4 / packed_char4 / packed_ushort4 -> 4x fewer KV loads!)
        uint d0 = lane * 8u;
        const device float4* q4 = reinterpret_cast<const device float4*>(q_ptr + d0);
        float4 qr0 = q4[0] * p.scale;
        float4 qr1 = q4[1] * p.scale;
        float4 or0 = float4(0.0f), or1 = float4(0.0f);

        for (uint idx = simd_gid; idx < num_attend; idx += 8u) {
            uint kv_pos;
            if (!use_sparse) {
                kv_pos = idx;
            } else if (idx < sparse_body) {
                uint b_slot = idx / p.compress_ratio;
                uint b_off = idx - b_slot * p.compress_ratio;
                kv_pos = my_blocks[b_slot] * p.compress_ratio + b_off;
            } else {
                kv_pos = tail_start + (idx - sparse_body);
            }

            size_t s_off = kv_head_scale_base + size_t(kv_pos);
            size_t row_off = kv_head_base + size_t(kv_pos) * 256u + d0;
            float score;
            if (p.kv_dtype == 2u) {
                const device packed_char4* kp = reinterpret_cast<const device packed_char4*>(
                    reinterpret_cast<const device char*>(k_cache) + row_off);
                score = simd_sum(dot(qr0, float4(char4(kp[0]))) + dot(qr1, float4(char4(kp[1])))) * k_scales[s_off];
            } else if (p.kv_dtype == 1u) {
                const device packed_ushort4* kp = reinterpret_cast<const device packed_ushort4*>(
                    reinterpret_cast<const device ushort*>(k_cache) + row_off);
                score = simd_sum(dot(qr0, bf16x4_to_f32(ushort4(kp[0]))) + dot(qr1, bf16x4_to_f32(ushort4(kp[1]))));
            } else {
                const device float4* kp = reinterpret_cast<const device float4*>(
                    reinterpret_cast<const device float*>(k_cache) + row_off);
                score = simd_sum(dot(qr0, kp[0]) + dot(qr1, kp[1]));
            }

            float new_max = max(max_score, score);
            float factor = exp(max_score - new_max);
            float w = exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + w;

            if (p.kv_dtype == 2u) {
                float wv = w * v_scales[s_off];
                const device packed_char4* vp = reinterpret_cast<const device packed_char4*>(
                    reinterpret_cast<const device char*>(v_cache) + row_off);
                or0 = or0 * factor + wv * float4(char4(vp[0]));
                or1 = or1 * factor + wv * float4(char4(vp[1]));
            } else if (p.kv_dtype == 1u) {
                const device packed_ushort4* vp = reinterpret_cast<const device packed_ushort4*>(
                    reinterpret_cast<const device ushort*>(v_cache) + row_off);
                or0 = or0 * factor + w * bf16x4_to_f32(ushort4(vp[0]));
                or1 = or1 * factor + w * bf16x4_to_f32(ushort4(vp[1]));
            } else {
                const device float4* vp = reinterpret_cast<const device float4*>(
                    reinterpret_cast<const device float*>(v_cache) + row_off);
                or0 = or0 * factor + w * vp[0];
                or1 = or1 * factor + w * vp[1];
            }
        }
        if (lane == 0u) { tg_max[simd_gid] = max_score; tg_sum[simd_gid] = sum_exp; }
        *reinterpret_cast<threadgroup float4*>(&tg_out[simd_gid][d0]) = or0;
        *reinterpret_cast<threadgroup float4*>(&tg_out[simd_gid][d0 + 4u]) = or1;
    } else {
        float q_reg[8];
        float o_reg[8];
        uint n_el = 0;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            q_reg[n_el] = q_ptr[d] * p.scale;
            o_reg[n_el] = 0.0f;
            ++n_el;
        }
        for (uint idx = simd_gid; idx < num_attend; idx += 8u) {
            uint kv_pos;
            if (!use_sparse) {
                kv_pos = idx;
            } else if (idx < sparse_body) {
                uint b_slot = idx / p.compress_ratio;
                uint b_off = idx - b_slot * p.compress_ratio;
                kv_pos = my_blocks[b_slot] * p.compress_ratio + b_off;
            } else {
                kv_pos = tail_start + (idx - sparse_body);
            }

            size_t s_off = kv_head_scale_base + size_t(kv_pos);
            size_t row_off = kv_head_base + size_t(kv_pos) * p.head_dim;
            float score = 0.0f;
            uint e = 0;
            if (p.kv_dtype == 2u) {
                const device char* k_row = reinterpret_cast<const device char*>(k_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) score += q_reg[e++] * float(k_row[d]);
                score = simd_sum(score) * k_scales[s_off];
            } else if (p.kv_dtype == 1u) {
                const device ushort* k_row = reinterpret_cast<const device ushort*>(k_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) score += q_reg[e++] * bf16_to_f32(k_row[d]);
                score = simd_sum(score);
            } else {
                const device float* k_row = reinterpret_cast<const device float*>(k_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) score += q_reg[e++] * k_row[d];
                score = simd_sum(score);
            }

            float new_max = max(max_score, score);
            float factor = exp(max_score - new_max);
            float w = exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + w;

            e = 0;
            if (p.kv_dtype == 2u) {
                float wv = w * v_scales[s_off];
                const device char* v_row = reinterpret_cast<const device char*>(v_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) { o_reg[e] = o_reg[e] * factor + wv * float(v_row[d]); ++e; }
            } else if (p.kv_dtype == 1u) {
                const device ushort* v_row = reinterpret_cast<const device ushort*>(v_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) { o_reg[e] = o_reg[e] * factor + w * bf16_to_f32(v_row[d]); ++e; }
            } else {
                const device float* v_row = reinterpret_cast<const device float*>(v_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) { o_reg[e] = o_reg[e] * factor + w * v_row[d]; ++e; }
            }
        }
        if (lane == 0u) { tg_max[simd_gid] = max_score; tg_sum[simd_gid] = sum_exp; }
        uint e = 0;
        for (uint d = lane; d < p.head_dim; d += 32u) tg_out[simd_gid][d] = o_reg[e++];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        float g_max = -3.4028234663852886e38f;
        for (uint sg = 0; sg < 8u; ++sg) g_max = max(g_max, tg_max[sg]);

        float g_sum = 0.0f;
        float acc = 0.0f;
        for (uint sg = 0; sg < 8u; ++sg) {
            if (tg_sum[sg] > 0.0f) {
                float fac = exp(tg_max[sg] - g_max);
                g_sum += tg_sum[sg] * fac;
                acc += tg_out[sg][tid] * fac;
            }
        }
        float attn_val = (g_sum > 0.0f) ? (acc / g_sum) : 0.0f;
        size_t o_idx = (size_t(t) * p.Hq + hq) * p.head_dim + tid;
        out[o_idx] = attn_val * act_sigmoid(gate[o_idx]);
    }
}

// FlashDecoding Split-KV Stage 1 for long-context Decode/Verify (T <= 4, num_attend >= 256):
// Splits num_attend across `num_splits` TGs per (hq, t) -> 16*8 = 128 TGs saturating 16-40 GPU cores!
// Grid: (Hq, T, num_splits), Threadgroup: (128, 1, 1) (4 SIMDs, 4 KB SRAM -> high residency!).
kernel void qsa_sparse_gqa_split_kv(
    const device float* q            [[buffer(0)]], // [T, Hq, D]
    const device uchar* k_cache      [[buffer(1)]], // [Hkv, max_seq, D]
    const device uchar* v_cache      [[buffer(2)]], // [Hkv, max_seq, D]
    const device uint* sel_blocks    [[buffer(3)]], // [T, block_topk]
    device float* part_out           [[buffer(4)]], // [T, Hq, num_splits, D]
    device float2* part_ms           [[buffer(5)]], // [T, Hq, num_splits] (max, sum_exp)
    const device float* k_scales     [[buffer(6)]], // [Hkv, max_seq]
    const device float* v_scales     [[buffer(7)]], // [Hkv, max_seq]
    constant QsaAttnParams& p        [[buffer(8)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint hq = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (hq >= p.Hq || t >= p.T || sp >= p.num_splits) return;

    uint hkv = hq / (p.Hq / p.Hkv);
    uint query_end = p.past_len + t + 1u;
    uint complete_cnt = query_end / p.compress_ratio;
    bool use_sparse = (complete_cnt > p.block_topk);
    uint tail_start = complete_cnt * p.compress_ratio;
    uint tail_len = query_end - tail_start;
    uint num_attend = use_sparse ? (p.block_topk * p.compress_ratio + tail_len) : query_end;

    uint per_split = (num_attend + p.num_splits - 1u) / p.num_splits;
    uint lo = sp * per_split;
    uint hi = min(num_attend, lo + per_split);
    size_t ms_idx = (size_t(t) * p.Hq + hq) * p.num_splits + sp;
    if (lo >= hi) {
        if (tid == 0u) part_ms[ms_idx] = float2(-3.4028234663852886e38f, 0.0f);
        return;
    }

    const device float* q_ptr = q + (size_t(t) * p.Hq + hq) * p.head_dim;
    size_t kv_head_scale_base = size_t(hkv) * p.max_seq;
    size_t kv_head_base = kv_head_scale_base * p.head_dim;
    const device uint* my_blocks = sel_blocks + size_t(t) * p.block_topk;
    uint sparse_body = p.block_topk * p.compress_ratio;

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_out[4][256]; // 4 KB

    float max_score = -3.4028234663852886e38f;
    float sum_exp = 0.0f;

    if (p.head_dim == 256u) {
        uint d0 = lane * 8u;
        const device float4* q4 = reinterpret_cast<const device float4*>(q_ptr + d0);
        float4 qr0 = q4[0] * p.scale;
        float4 qr1 = q4[1] * p.scale;
        float4 or0 = float4(0.0f), or1 = float4(0.0f);

        for (uint idx = lo + simd_gid; idx < hi; idx += 4u) {
            uint kv_pos;
            if (!use_sparse) {
                kv_pos = idx;
            } else if (idx < sparse_body) {
                uint b_slot = idx / p.compress_ratio;
                uint b_off = idx - b_slot * p.compress_ratio;
                kv_pos = my_blocks[b_slot] * p.compress_ratio + b_off;
            } else {
                kv_pos = tail_start + (idx - sparse_body);
            }

            size_t s_off = kv_head_scale_base + size_t(kv_pos);
            size_t row_off = kv_head_base + size_t(kv_pos) * 256u + d0;
            float score;
            if (p.kv_dtype == 2u) {
                const device packed_char4* kp = reinterpret_cast<const device packed_char4*>(
                    reinterpret_cast<const device char*>(k_cache) + row_off);
                score = simd_sum(dot(qr0, float4(char4(kp[0]))) + dot(qr1, float4(char4(kp[1])))) * k_scales[s_off];
            } else if (p.kv_dtype == 1u) {
                const device packed_ushort4* kp = reinterpret_cast<const device packed_ushort4*>(
                    reinterpret_cast<const device ushort*>(k_cache) + row_off);
                score = simd_sum(dot(qr0, bf16x4_to_f32(ushort4(kp[0]))) + dot(qr1, bf16x4_to_f32(ushort4(kp[1]))));
            } else {
                const device float4* kp = reinterpret_cast<const device float4*>(
                    reinterpret_cast<const device float*>(k_cache) + row_off);
                score = simd_sum(dot(qr0, kp[0]) + dot(qr1, kp[1]));
            }

            float new_max = max(max_score, score);
            float factor = exp(max_score - new_max);
            float w = exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + w;

            if (p.kv_dtype == 2u) {
                float wv = w * v_scales[s_off];
                const device packed_char4* vp = reinterpret_cast<const device packed_char4*>(
                    reinterpret_cast<const device char*>(v_cache) + row_off);
                or0 = or0 * factor + wv * float4(char4(vp[0]));
                or1 = or1 * factor + wv * float4(char4(vp[1]));
            } else if (p.kv_dtype == 1u) {
                const device packed_ushort4* vp = reinterpret_cast<const device packed_ushort4*>(
                    reinterpret_cast<const device ushort*>(v_cache) + row_off);
                or0 = or0 * factor + w * bf16x4_to_f32(ushort4(vp[0]));
                or1 = or1 * factor + w * bf16x4_to_f32(ushort4(vp[1]));
            } else {
                const device float4* vp = reinterpret_cast<const device float4*>(
                    reinterpret_cast<const device float*>(v_cache) + row_off);
                or0 = or0 * factor + w * vp[0];
                or1 = or1 * factor + w * vp[1];
            }
        }
        if (lane == 0u) { tg_max[simd_gid] = max_score; tg_sum[simd_gid] = sum_exp; }
        *reinterpret_cast<threadgroup float4*>(&tg_out[simd_gid][d0]) = or0;
        *reinterpret_cast<threadgroup float4*>(&tg_out[simd_gid][d0 + 4u]) = or1;
    } else {
        float q_reg[8];
        float o_reg[8];
        uint n_el = 0;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            q_reg[n_el] = q_ptr[d] * p.scale;
            o_reg[n_el] = 0.0f;
            ++n_el;
        }
        for (uint idx = lo + simd_gid; idx < hi; idx += 4u) {
            uint kv_pos;
            if (!use_sparse) {
                kv_pos = idx;
            } else if (idx < sparse_body) {
                uint b_slot = idx / p.compress_ratio;
                uint b_off = idx - b_slot * p.compress_ratio;
                kv_pos = my_blocks[b_slot] * p.compress_ratio + b_off;
            } else {
                kv_pos = tail_start + (idx - sparse_body);
            }
            size_t s_off = kv_head_scale_base + size_t(kv_pos);
            size_t row_off = kv_head_base + size_t(kv_pos) * p.head_dim;
            float score = 0.0f;
            uint e = 0;
            if (p.kv_dtype == 2u) {
                const device char* k_row = reinterpret_cast<const device char*>(k_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) score += q_reg[e++] * float(k_row[d]);
                score = simd_sum(score) * k_scales[s_off];
            } else if (p.kv_dtype == 1u) {
                const device ushort* k_row = reinterpret_cast<const device ushort*>(k_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) score += q_reg[e++] * bf16_to_f32(k_row[d]);
                score = simd_sum(score);
            } else {
                const device float* k_row = reinterpret_cast<const device float*>(k_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) score += q_reg[e++] * k_row[d];
                score = simd_sum(score);
            }
            float new_max = max(max_score, score);
            float factor = exp(max_score - new_max);
            float w = exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + w;
            e = 0;
            if (p.kv_dtype == 2u) {
                float wv = w * v_scales[s_off];
                const device char* v_row = reinterpret_cast<const device char*>(v_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) { o_reg[e] = o_reg[e] * factor + wv * float(v_row[d]); ++e; }
            } else if (p.kv_dtype == 1u) {
                const device ushort* v_row = reinterpret_cast<const device ushort*>(v_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) { o_reg[e] = o_reg[e] * factor + w * bf16_to_f32(v_row[d]); ++e; }
            } else {
                const device float* v_row = reinterpret_cast<const device float*>(v_cache) + row_off;
                for (uint d = lane; d < p.head_dim; d += 32u) { o_reg[e] = o_reg[e] * factor + w * v_row[d]; ++e; }
            }
        }
        if (lane == 0u) { tg_max[simd_gid] = max_score; tg_sum[simd_gid] = sum_exp; }
        uint e = 0;
        for (uint d = lane; d < p.head_dim; d += 32u) tg_out[simd_gid][d] = o_reg[e++];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s_max = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
    float f0 = (tg_sum[0] > 0.0f) ? exp(tg_max[0] - s_max) : 0.0f;
    float f1 = (tg_sum[1] > 0.0f) ? exp(tg_max[1] - s_max) : 0.0f;
    float f2 = (tg_sum[2] > 0.0f) ? exp(tg_max[2] - s_max) : 0.0f;
    float f3 = (tg_sum[3] > 0.0f) ? exp(tg_max[3] - s_max) : 0.0f;
    float s_sum = tg_sum[0] * f0 + tg_sum[1] * f1 + tg_sum[2] * f2 + tg_sum[3] * f3;

    if (tid == 0u) part_ms[ms_idx] = float2(s_max, s_sum);
    device float* dst = part_out + ms_idx * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        dst[d] = tg_out[0][d] * f0 + tg_out[1][d] * f1 + tg_out[2][d] * f2 + tg_out[3][d] * f3;
    }
}

// FlashDecoding Split-KV Stage 2: reduces `num_splits` partials + applies fused sigmoid output gate!
// Grid: (Hq, T, 1), Threadgroup: (min(256, head_dim), 1, 1).
kernel void qsa_sparse_gqa_reduce(
    const device float* part_out     [[buffer(0)]], // [T, Hq, num_splits, D]
    const device float2* part_ms     [[buffer(1)]], // [T, Hq, num_splits]
    const device float* gate         [[buffer(2)]], // [T, Hq, D]
    device float* out                [[buffer(3)]], // [T, Hq, D]
    constant QsaAttnParams& p        [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint hq = tgid.x;
    uint t = tgid.y;
    if (hq >= p.Hq || t >= p.T || tid >= p.head_dim) return;

    size_t base_sp = (size_t(t) * p.Hq + hq) * p.num_splits;
    float g_max = -3.4028234663852886e38f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float2 ms = part_ms[base_sp + sp];
        if (ms.y > 0.0f) g_max = max(g_max, ms.x);
    }

    float g_sum = 0.0f;
    float acc = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float2 ms = part_ms[base_sp + sp];
        if (ms.y > 0.0f) {
            float fac = exp(ms.x - g_max);
            g_sum += ms.y * fac;
            acc += part_out[(base_sp + sp) * p.head_dim + tid] * fac;
        }
    }
    float attn_val = (g_sum > 0.0f) ? (acc / g_sum) : 0.0f;
    size_t o_idx = (size_t(t) * p.Hq + hq) * p.head_dim + tid;
    out[o_idx] = attn_val * act_sigmoid(gate[o_idx]);
}

// ============================================================================
// 8. Lightning MTP Fusion & Fast GPU Argmax
// ============================================================================

struct MtpFuseParams {
    uint T;
    uint hc_count;
    uint D;
};

kernel void mtp_fuse_add(
    const device float* proj_embed   [[buffer(0)]], // [T, D]
    const device float* proj_hidden  [[buffer(1)]], // [T, hc_count, D]
    device float* out                [[buffer(2)]], // [T, hc_count, D]
    constant MtpFuseParams& p        [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;

    float pe = proj_embed[size_t(t) * p.D + d];
    size_t base = size_t(t) * p.hc_count * p.D + d;
    for (uint c = 0; c < p.hc_count; ++c) {
        size_t idx = base + size_t(c) * p.D;
        out[idx] = pe + proj_hidden[idx];
    }
}

struct MtpFuseNormParams {
    uint rows;      // T * hc_count
    uint hc_count;
    uint D;
    float eps;
};

// Fused MTP embed+hidden combine + attn_hc RMSNorm (saves 1 barrier + 1 dispatch + 1 DRAM round-trip per draft step!).
// Grid: (T * hc_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void mtp_fuse_add_and_rmsnorm(
    const device float* proj_embed   [[buffer(0)]], // [T, D]
    const device float* proj_hidden  [[buffer(1)]], // [T, hc_count, D]
    device float* out_H              [[buffer(2)]], // [T, hc_count, D]
    const device float* gamma        [[buffer(3)]], // [hc_count, D]
    device float* normed_out         [[buffer(4)]], // [T, hc_count, D]
    constant MtpFuseNormParams& p    [[buffer(5)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    if (row >= p.rows) return;
    threadgroup float red[8];
    uint t = row / p.hc_count;
    uint c = row - t * p.hc_count;
    const device float* pe_row = proj_embed + size_t(t) * p.D;
    const device float* ph_row = proj_hidden + size_t(row) * p.D;
    device float* h_row = out_H + size_t(row) * p.D;
    const device float* g_row = gamma + size_t(c) * p.D;
    device float* y_row = normed_out + size_t(row) * p.D;

    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float v = pe_row[i] + ph_row[i];
        h_row[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += red[i];
    float inv_rms = rsqrt(total / float(p.D) + p.eps);

    for (uint i = tid; i < p.D; i += 256u) {
        y_row[i] = h_row[i] * inv_rms * g_row[i];
    }
}

// Multi-core 2-stage parallel GPU argmax over large vocab (64 TGs/row saturating all 16-40 GPU cores with float4!).
// Stage 1 Grid: (64, T, 1), Threadgroup: (256, 1, 1) -> writes [T, 64] partial (val, idx).
kernel void argmax_rows_split64(
    const device float* logits       [[buffer(0)]], // [T, V]
    device float* part_vals          [[buffer(1)]], // [T, 64]
    device uint* part_idxs           [[buffer(2)]], // [T, 64]
    constant uint2& dims             [[buffer(3)]], // (V, T)
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint split = tgid.x;
    uint t = tgid.y;
    if (t >= dims.y) return;
    const device float* row = logits + size_t(t) * dims.x;

    float best_v = -3.4028234663852886e38f;
    uint best_i = 0u;
    uint V4 = dims.x >> 2;
    const device float4* row4 = reinterpret_cast<const device float4*>(row);
    for (uint i4 = split * 256u + tid; i4 < V4; i4 += 64u * 256u) {
        float4 v = row4[i4];
        uint base = i4 << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
    }
    if (split == 0u) {
        for (uint i = (V4 << 2) + tid; i < dims.x; i += 256u) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    threadgroup float vals[256];
    threadgroup uint idxs[256];
    vals[tid] = best_v;
    idxs[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (vals[tid + stride] > vals[tid] ||
                (vals[tid + stride] == vals[tid] && idxs[tid + stride] < idxs[tid])) {
                vals[tid] = vals[tid + stride];
                idxs[tid] = idxs[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        part_vals[size_t(t) * 64u + split] = vals[0];
        part_idxs[size_t(t) * 64u + split] = idxs[0];
    }
}

// Stage 2 Grid: (T, 1, 1), Threadgroup: (64, 1, 1) -> reduces 64 partial candidates per row.
kernel void argmax_rows_reduce64(
    const device float* part_vals    [[buffer(0)]], // [T, 64]
    const device uint* part_idxs     [[buffer(1)]], // [T, 64]
    device int* out_ids              [[buffer(2)]], // [T]
    constant uint& T_rows            [[buffer(3)]],
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    if (t >= T_rows) return;
    threadgroup float vals[64];
    threadgroup uint idxs[64];
    vals[tid] = part_vals[size_t(t) * 64u + tid];
    idxs[tid] = part_idxs[size_t(t) * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 32u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (vals[tid + stride] > vals[tid] ||
                (vals[tid + stride] == vals[tid] && idxs[tid + stride] < idxs[tid])) {
                vals[tid] = vals[tid + stride];
                idxs[tid] = idxs[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_ids[t] = int(idxs[0]);
}

// Single-pass GPU argmax over vocab for each of T rows (used for greedy decode & MTP verify).
// Grid: (1, T, 1), Threadgroup: (256, 1, 1)
kernel void argmax_rows(
    const device float* logits       [[buffer(0)]], // [T, V]
    device int* out_ids              [[buffer(1)]], // [T]
    constant uint2& dims             [[buffer(2)]], // (V, T)
    uint t                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]])
{
    if (t >= dims.y) return;
    const device float* row = logits + size_t(t) * dims.x;

    float best_v = -3.4028234663852886e38f;
    uint best_i = 0u;
    for (uint i = tid; i < dims.x; i += 256u) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float vals[256];
    threadgroup uint idxs[256];
    vals[tid] = best_v;
    idxs[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (vals[tid + stride] > vals[tid] ||
                (vals[tid + stride] == vals[tid] && idxs[tid + stride] < idxs[tid])) {
                vals[tid] = vals[tid + stride];
                idxs[tid] = idxs[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_ids[t] = int(idxs[0]);
}
