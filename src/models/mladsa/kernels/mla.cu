// src/models/mladsa/kernels/mla.cu - see mla.hpp. A window's attention is the shared basalt/kernels/mqa_chunk.cuh
// stage (a block per chunk of cells, then a merge), with 64 rope dims behind the latent and fp16 rows. A prompt's is on
// the fp16 tensor cores, one block per (token, 32 heads) over all of the token's cells with a running softmax, so no
// partial sums go through device memory (the m16n8k16 fragment layout is hy4flash's attend_mma).
#include "models/mladsa/kernels/mla.hpp"

#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/mqa_chunk.cuh"
#include "basalt/throw.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>

namespace basalt::models::mladsa {
namespace {

namespace mqa = basalt::kernels::mqa;
static_assert(kLatent == mqa::kLatent, "the MQA stage reads a 512-wide latent");

// cos and sin of pair `pair` (of kRope / 2) at position `pos`
__device__ __forceinline__ void rope_angle(const Rope& r, int64_t pos, int pair, float& c, float& s) {
    const float inv = powf(r.freq_base, -2.0f * (float) pair / (float) kRope);
    kernels::rope_scaled_angle((float) pos * inv, r.scaling.freq_scale, r.scaling.corr_low, r.scaling.corr_high,
                               r.scaling.ext_factor, r.scaling.attn_factor, pair, c, s);
}

__device__ __forceinline__ void rotate(float& a, float& b, float c, float s) {
    const float x = a, y = b;
    a = x * c - y * s;
    b = x * s + y * c;
}

// One block per token.
__global__ void __launch_bounds__(256) latent_write_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps,
                                                           const Rope rope, uint16_t* __restrict__ cache, int64_t pos0) {
    __shared__ float red[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* in = x + (size_t) t * kRowValues;
    uint16_t* out = cache + (size_t) (pos0 + t) * kRowValues;
    const float v0 = in[tid], v1 = in[tid + 256];
    float sq = v0 * v0 + v1 * v1;
#pragma unroll
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += red[i];
    const float inv = rsqrtf(total / (float) kLatent + eps);
    __half* h = reinterpret_cast<__half*>(out);
    h[tid] = __float2half(v0 * inv * w[tid]);
    h[tid + 256] = __float2half(v1 * inv * w[tid + 256]);
    if (tid < kRope / 2) {
        float a = in[kLatent + 2 * tid], b = in[kLatent + 2 * tid + 1], c, s;
        rope_angle(rope, pos0 + t, tid, c, s);
        rotate(a, b, c, s);
        h[kLatent + 2 * tid] = __float2half(a);
        h[kLatent + 2 * tid + 1] = __float2half(b);
    }
}

// One block per (head, token).
__global__ void __launch_bounds__(256) query_split_kernel(const float* __restrict__ q, float* __restrict__ nope_out,
                                                          float* __restrict__ rows, int nope, int H, int64_t pos0,
                                                          const Rope rope) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t head = (size_t) t * H + h;
    const float* in = q + head * (nope + kRope);
    for (int i = tid; i < nope; i += 256) nope_out[head * nope + i] = in[i];
    if (tid < kRope / 2) {
        float a = in[nope + 2 * tid], b = in[nope + 2 * tid + 1], c, s;
        rope_angle(rope, pos0 + t, tid, c, s);
        rotate(a, b, c, s);
        rows[head * kRowValues + kLatent + 2 * tid] = a;
        rows[head * kRowValues + kLatent + 2 * tid + 1] = b;
    }
}

__global__ void rows_put_kernel(const float* __restrict__ src, float* __restrict__ dst, int n, int ld) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    if (i < n) dst[(size_t) h * ld + i] = src[(size_t) h * n + i];
}

__device__ __forceinline__ float wval(const float* w, size_t i) { return w[i]; }
__device__ __forceinline__ float wval(const uint16_t* w, size_t i) {
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w)[i]);
}

// One warp per (output, head, token): a lane sums every 32nd input, its own terms in order, then the lanes meet.
template <class W>
__global__ void __launch_bounds__(256) heads_gemv_kernel(const float* __restrict__ x, int ldx, const W* __restrict__ w,
                                                         float* __restrict__ y, int ldy, int N, int K, int H) {
    const int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const size_t row = ((size_t) h * N + n) * K;
    const size_t head = (size_t) blockIdx.z * H + h;
    const float* xh = x + head * ldx;
    float acc = 0.f;
    for (int k = lane; k < K; k += 32) acc = fmaf(wval(w, row + k), xh[k], acc);
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[head * ldy + n] = acc;
}

// A cache cell: kLatent fp16 latent values (the value and the key's first dims), then the key's rope dims.
struct RowF16 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    using RawR = uint32_t;
    using Scales = mqa::NoScales;
    static constexpr int kRowBytes = kRowValues * 2;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint2*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ RawR loadr(const uint8_t* r, int i) {
        return reinterpret_cast<const uint32_t*>(r)[kLatent / 2 + i];
    }
    static __device__ __forceinline__ void cvt2(const uint32_t& v, float k[2]) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
        k[0] = f.x;
        k[1] = f.y;
    }
    static __device__ __forceinline__ void cvt4(const uint2& v, const Scales&, int, float k[4]) {
        cvt2(v.x, k);
        cvt2(v.y, k + 2);
    }
    static __device__ __forceinline__ void cvtr(const uint32_t& v, float k[2]) { cvt2(v, k); }
};

// One block per (chunk of 64 selected cells, group of HB heads, token).
template <int HB>
__global__ void __launch_bounds__(mqa::kThreads) partial_kernel(const float* __restrict__ q, const uint16_t* __restrict__ cache,
                                                                const int32_t* __restrict__ ids, float scale, int H, int n_sel,
                                                                int n_chunks, float* o_part, float* ml) {
    constexpr int QS = kRowValues / 4;
    const int c = blockIdx.x, head0 = blockIdx.y * HB, t = blockIdx.z, tid = threadIdx.x;
    __shared__ float4 qs[HB * QS];
    __shared__ float sc[HB][mqa::kChunk];
    __shared__ int rowid[mqa::kChunk];
    int r = -1;
    if (tid < mqa::kChunk) {
        const int j = c * mqa::kChunk + tid;
        if (j < n_sel) r = ids[(size_t) t * n_sel + j];
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < mqa::kChunk && r >= 0);
    float* mlp0 = ml + (((size_t) t * H + head0) * n_chunks + c) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }
    const float4* qg = reinterpret_cast<const float4*>(q + ((size_t) t * H + head0) * kRowValues);
    for (int i = tid; i < HB * QS; i += mqa::kThreads) qs[i] = qg[i];
    __syncthreads();
    float* o0 = o_part + (((size_t) t * H + head0) * n_chunks + c) * kLatent;
    mqa::chunk<RowF16, RowF16, HB, kRope>(false, reinterpret_cast<const uint8_t*>(cache), scale, qs, sc, rowid, mlp0,
                                          (size_t) n_chunks * 2, o0, (size_t) n_chunks * kLatent);
}

// One block per (head, token): the chunks' partials into the head's latent, without a sink.
__global__ void __launch_bounds__(kLatent / 2) merge_kernel(const float* __restrict__ o_part, const float* __restrict__ ml,
                                                            int n_chunks, int H, float* __restrict__ out) {
    const size_t head = (size_t) blockIdx.y * H + blockIdx.x;
    const float sinks[1] = {-INFINITY};
    float2 v[1];
    mqa::merge<1, false>(o_part + head * n_chunks * kLatent, 0, ml + head * n_chunks * 2, 0, n_chunks, sinks, nullptr, v);
    reinterpret_cast<float2*>(out + head * kLatent)[threadIdx.x] = v[0];
}

constexpr int kMmaGroups = 2;               // groups of 16 heads a block
constexpr int kMmaHeads = 16 * kMmaGroups;
constexpr int kMmaThreads = 256 * kMmaGroups;
constexpr int kMmaCells = 32;               // cells a tile
constexpr int kLd = kRowValues + 8;         // a row of shared memory in fp16, padded for ldmatrix
constexpr int kPLd = kMmaCells + 8;
constexpr size_t kMmaSmem = (size_t) (kMmaHeads * kLd + kMmaCells * kLd + kMmaHeads * kPLd) * sizeof(uint16_t) +
                            (size_t) (2 * kMmaHeads * kMmaCells + 2 * kMmaHeads) * sizeof(float);

// One block per (32 heads, token). A tile of cells goes through shared memory once and serves as the keys and, its first
// kLatent dims, as the values. Eight warps a group of heads: the scores' two halves of the row by four runs of eight
// cells, then each warp keeps kLatent / 8 values of the group's output.
__global__ void __launch_bounds__(kMmaThreads, 1) attend_mma_kernel(const float* __restrict__ q, const uint16_t* __restrict__ cache,
                                                                    const int32_t* __restrict__ ids, float scale, int H, int n_sel,
                                                                    float* __restrict__ out) {
    using kernels::mma_f16::f32_to_h_clamped;
    using kernels::mma_f16::ldsm4;
    using kernels::mma_f16::ldsm4t;
    using kernels::mma_f16::mma16816h;
    extern __shared__ __align__(16) unsigned char smraw[];
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + kMmaHeads * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + kMmaHeads * kPLd);   // [2][heads][cells]
    float* alpha_s = sp + 2 * kMmaHeads * kMmaCells;
    float* inv_s = alpha_s + kMmaHeads;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = blockIdx.x * kMmaHeads, t = blockIdx.y;
    const int32_t* row_ids = ids + (size_t) t * n_sel;

    // the queries, scaled, as fp16; heads past H are zeros and write nothing
    for (int i = tid; i < kMmaHeads * (kRowValues / 4); i += kMmaThreads) {
        const int h = i / (kRowValues / 4), e4 = i - h * (kRowValues / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (h0 + h < H) v = reinterpret_cast<const float4*>(q + ((size_t) t * H + h0 + h) * kRowValues)[e4];
        const __half2 a = __halves2half2(f32_to_h_clamped(v.x * scale), f32_to_h_clamped(v.y * scale));
        const __half2 b = __halves2half2(f32_to_h_clamped(v.z * scale), f32_to_h_clamped(v.w * scale));
        *reinterpret_cast<uint2*>(qh + h * kLd + e4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }

    const int id = lane >> 3, r8 = lane & 7, rg = w % kMmaGroups, dq = w / kMmaGroups;
    const int kh = (w / kMmaGroups) & 1, cp = w / (2 * kMmaGroups);
    // a warp keeps the softmax of two heads
    float m[2] = {-FLT_MAX, -FLT_MAX}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    // a lane's 16-byte pieces of one cell: kParts of the latent and, on the first lanes, one of the rope dims
    constexpr int kLanes = 8 * kMmaGroups, kParts = (kLatent / 8) / kLanes;
    const int c_load = tid / kLanes, part = tid % kLanes;
    uint4 pre[kParts], pre_rope;
    int pre_cell = -1;
    auto fetch = [&](int j0) {
        const int j = j0 + c_load;
        pre_cell = j < n_sel ? row_ids[j] : -1;
        const uint4* row = reinterpret_cast<const uint4*>(cache + (size_t) (pre_cell < 0 ? 0 : pre_cell) * kRowValues);
#pragma unroll
        for (int i = 0; i < kParts; ++i) pre[i] = pre_cell >= 0 ? row[i * kLanes + part] : make_uint4(0, 0, 0, 0);
        pre_rope = pre_cell >= 0 && part < kRope / 8 ? row[kLatent / 8 + part] : make_uint4(0, 0, 0, 0);
    };

    fetch(0);
    for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
        // bit i: cell i of the tile is one of the token's
        const uint32_t valid = __ballot_sync(0xffffffffu, j0 + lane < n_sel && row_ids[min(j0 + lane, n_sel - 1)] >= 0);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kParts; ++i) *reinterpret_cast<uint4*>(ks + c_load * kLd + (i * kLanes + part) * 8) = pre[i];
        if (part < kRope / 8) *reinterpret_cast<uint4*>(ks + c_load * kLd + kLatent + part * 8) = pre_rope;
        __syncthreads();
        if (j0 + kMmaCells < n_sel) fetch(j0 + kMmaCells);

        {   // S = Q K^T, half of the row a warp
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            constexpr int kSteps = kRowValues / 2 / 32;
#pragma unroll
            for (int kk = 0; kk < kSteps; ++kk) {
                const int kb = (kh * kSteps + kk) * 32;
                uint32_t b[4], ah0[4], ah1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
                ldsm4(ah0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                mma16816h(c, ah0, b[0], b[1]);
                mma16816h(c, ah1, b[2], b[3]);
            }
            const int row = rg * 16 + (lane >> 2), col = cp * 8 + (lane & 3) * 2;
            float* s = sp + kh * kMmaHeads * kMmaCells;
            s[row * kMmaCells + col] = c[0];
            s[row * kMmaCells + col + 1] = c[1];
            s[(row + 8) * kMmaCells + col] = c[2];
            s[(row + 8) * kMmaCells + col + 1] = c[3];
        }
        __syncthreads();

#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh;
            const bool on = (valid >> lane) & 1;
            const float sc = on ? sp[h * kMmaCells + lane] + sp[(kMmaHeads + h) * kMmaCells + lane] : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[hh], mx);
            const float alpha = expf(m[hh] - nm);
            const float p = on ? expf(sc - nm) : 0.f;
            float sum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                inv_s[h] = 1.f / l[hh];
            }
        }
        __syncthreads();

        {   // O = O alpha + P V
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0;
                acc[j][1] *= a0;
                acc[j][2] *= a1;
                acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < kMmaCells / 16; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * (kLatent / 8) + jj * 16 + (id >> 1) * 8);
                    mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();
    const int row = rg * 16 + (lane >> 2);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int h = row + 8 * half;
        if (h0 + h >= H) continue;
        float* o = out + ((size_t) t * H + h0 + h) * kLatent + dq * (kLatent / 8) + (lane & 3) * 2;
        const float inv = inv_s[h];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            *reinterpret_cast<float2*>(o + j * 8) = make_float2(acc[j][2 * half] * inv, acc[j][2 * half + 1] * inv);
    }
}

// One block per row.
__global__ void __launch_bounds__(kIndexerDim) indexer_rows_kernel(float* __restrict__ x, const float* __restrict__ w,
                                                                   const float* __restrict__ b, float eps, const Rope rope,
                                                                   int64_t pos0, int rows_per_token) {
    __shared__ float red[4];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* r = x + (size_t) row * kIndexerDim;
    float v = r[tid];
    if (w) {
        float sum = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) red[warp] = sum;
        __syncthreads();
        const float mean = (red[0] + red[1] + red[2] + red[3]) / (float) kIndexerDim;
        __syncthreads();
        float sq = (v - mean) * (v - mean);
#pragma unroll
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        const float var = (red[0] + red[1] + red[2] + red[3]) / (float) kIndexerDim;
        v = (v - mean) * rsqrtf(var + eps) * w[tid] + b[tid];
        r[tid] = v;
    }
    __syncthreads();
    if (tid < kRope / 2) {
        const int i = rope.idx_pairs ? 2 * tid : tid, j = rope.idx_pairs ? 2 * tid + 1 : tid + kRope / 2;
        float a = r[i], c_ = r[j], c, s;
        rope_angle(rope, pos0 + row / rows_per_token, tid, c, s);
        rotate(a, c_, c, s);
        r[i] = a;
        r[j] = c_;
    }
}

__global__ void window_ids_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ out, int n_sel, int window,
                                  int64_t offset, int64_t pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, n = n_sel + window;
    if (i >= n) return;
    int32_t v;
    if (i < n_sel) {
        v = ids[(size_t) t * n_sel + i];
    } else {
        const int64_t q = pos0 + t - (i - n_sel);
        v = q < 0 ? -1 : (int32_t) (offset + q);
    }
    out[(size_t) t * n + i] = v;
}

// One block per row: the row's square sum and its dot with w, read in one pass.
template <class W>
__global__ void __launch_bounds__(256) loop_beta_kernel(const float* __restrict__ x, const W* __restrict__ w,
                                                        const float* __restrict__ b, float* __restrict__ beta, int E) {
    __shared__ float sq_w[8], dot_w[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* in = x + (size_t) t * E;
    float sq = 0.f, dot = 0.f;
    for (int i = tid; i < E; i += 256) {
        const float v = in[i];
        sq = fmaf(v, v, sq);
        dot = fmaf(v, wval(w, (size_t) i), dot);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, o);
        dot += __shfl_xor_sync(0xffffffffu, dot, o);
    }
    if (lane == 0) {
        sq_w[warp] = sq;
        dot_w[warp] = dot;
    }
    __syncthreads();
    if (tid != 0) return;
    sq = 0.f;
    dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sq += sq_w[i];
        dot += dot_w[i];
    }
    beta[t] = 1.f / (1.f + expf(-(dot * rsqrtf(sq / (float) E + FLT_EPSILON) + b[0])));
}

__global__ void loop_mix_kernel(float* __restrict__ x, const float* __restrict__ in, const float* __restrict__ beta, int E) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= E) return;
    const size_t at = (size_t) t * E + i;
    x[at] = fmaf(x[at] - in[at], beta[t], in[at]);
}

template <class W>
void launch_gemv(const float* x, int ldx, const W* w, float* y, int ldy, int N, int K, int H, int T, cudaStream_t stream) {
    heads_gemv_kernel<W><<<dim3((unsigned) ((N + 7) / 8), (unsigned) H, (unsigned) T), 256, 0, stream>>>(x, ldx, w, y, ldy, N, K, H);
}

template <class W>
void launch_beta(const float* x, const W* w, const float* b, float* beta, int T, int E, cudaStream_t stream) {
    loop_beta_kernel<W><<<(unsigned) T, 256, 0, stream>>>(x, w, b, beta, E);
}

}  // namespace

void window_ids(const int32_t* ids, int32_t* out, int n_sel, int window, int64_t offset, int64_t pos0, int T,
                cudaStream_t stream) {
    window_ids_kernel<<<dim3((unsigned) ((n_sel + window + 255) / 256), (unsigned) T), 256, 0, stream>>>(ids, out, n_sel, window,
                                                                                                        offset, pos0);
}

void loop_beta(const float* x, const float* w, const float* b, float* beta, int T, int E, cudaStream_t stream) {
    launch_beta(x, w, b, beta, T, E, stream);
}

void loop_beta(const float* x, const uint16_t* w, const float* b, float* beta, int T, int E, cudaStream_t stream) {
    launch_beta(x, w, b, beta, T, E, stream);
}

void loop_mix(float* x, const float* in, const float* beta, int T, int E, cudaStream_t stream) {
    loop_mix_kernel<<<dim3((unsigned) ((E + 255) / 256), (unsigned) T), 256, 0, stream>>>(x, in, beta, E);
}

void latent_write(const float* x, const float* w, float eps, const Rope& rope, uint16_t* cache, int64_t pos0, int T,
                  cudaStream_t stream) {
    latent_write_kernel<<<(unsigned) T, 256, 0, stream>>>(x, w, eps, rope, cache, pos0);
}

void query_split(const float* q, float* nope_out, float* rows, int nope, int H, int64_t pos0, int T, const Rope& rope,
                 cudaStream_t stream) {
    query_split_kernel<<<dim3((unsigned) H, (unsigned) T), 256, 0, stream>>>(q, nope_out, rows, nope, H, pos0, rope);
}

void rows_put(const float* src, float* dst, int n, int ld, int H, cudaStream_t stream) {
    rows_put_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) H), 256, 0, stream>>>(src, dst, n, ld);
}

void heads_gemv(const float* x, int ldx, const float* w, float* y, int ldy, int N, int K, int H, int T, cudaStream_t stream) {
    launch_gemv(x, ldx, w, y, ldy, N, K, H, T, stream);
}

void heads_gemv(const float* x, int ldx, const uint16_t* w, float* y, int ldy, int N, int K, int H, int T, cudaStream_t stream) {
    launch_gemv(x, ldx, w, y, ldy, N, K, H, T, stream);
}

size_t attend_work_floats(int T, int H, int n_sel) {
    const size_t n_chunks = (size_t) (n_sel + mqa::kChunk - 1) / mqa::kChunk;
    return (size_t) T * H * n_chunks * (kLatent + 2);
}

void attend(const float* q, const uint16_t* cache, const int32_t* ids, float* out, float scale, int T, int H, int n_sel,
            float* work, cudaStream_t stream) {
    const int n_chunks = (n_sel + mqa::kChunk - 1) / mqa::kChunk;
    float* ml = work + (size_t) T * H * n_chunks * kLatent;
    if (H % 16 == 0)
        partial_kernel<16><<<dim3((unsigned) n_chunks, (unsigned) (H / 16), (unsigned) T), mqa::kThreads, 0, stream>>>(
            q, cache, ids, scale, H, n_sel, n_chunks, work, ml);
    else
        partial_kernel<8><<<dim3((unsigned) n_chunks, (unsigned) (H / 8), (unsigned) T), mqa::kThreads, 0, stream>>>(
            q, cache, ids, scale, H, n_sel, n_chunks, work, ml);
    merge_kernel<<<dim3((unsigned) H, (unsigned) T), kLatent / 2, 0, stream>>>(work, ml, n_chunks, H, out);
}

bool attend_prompt_ready() {
    static kernels::mma_f16::MmaSmemCache smem;
    return kernels::mma_f16::mma_smem_ready(smem, attend_mma_kernel, kMmaSmem);
}

void attend_prompt(const float* q, const uint16_t* cache, const int32_t* ids, float* out, float scale, int T, int H, int n_sel,
                   cudaStream_t stream) {
    if (!attend_prompt_ready())
        throw_runtime("mladsa: the card refuses the prompt attention's shared memory");
    attend_mma_kernel<<<dim3((unsigned) ((H + kMmaHeads - 1) / kMmaHeads), (unsigned) T), kMmaThreads, kMmaSmem, stream>>>(
        q, cache, ids, scale, H, n_sel, out);
}

void indexer_rows(float* x, const float* w, const float* b, float eps, const Rope& rope, int64_t pos0, int T, int rows_per_token,
                  cudaStream_t stream) {
    indexer_rows_kernel<<<(unsigned) (T * rows_per_token), kIndexerDim, 0, stream>>>(x, w, b, eps, rope, pos0, rows_per_token);
}

}  // namespace basalt::models::mladsa
