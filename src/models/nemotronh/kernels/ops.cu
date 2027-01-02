// src/models/nemotronh/kernels/ops.cu - see ops.hpp.
//
// The selective scan keeps a head's state in registers for the whole window: a block per head, a thread per (p, 32 of
// the N state columns), the token's B, C and x shared, and the read of S C summed across the threads of one p by warp
// shuffles.
#include "models/nemotronh/kernels/ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <cmath>

namespace basalt::models::nemotronh {
namespace {

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

__global__ void k_mamba_conv(const float* __restrict__ in, int ld, const float* __restrict__ w, const float* __restrict__ bias,
                             const float* __restrict__ hist, float* __restrict__ out, int C, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t = blockIdx.y;
    float acc = bias ? bias[c] : 0.0f;
    for (int k = 0; k < K; ++k) {
        const int j = t - (K - 1) + k;
        const float x = j >= 0 ? in[(size_t) j * ld + c] : hist[(size_t) ((K - 1) + j) * C + c];
        acc = fmaf(w[(size_t) c * K + k], x, acc);
    }
    out[(size_t) t * C + c] = silu(acc);
}

__global__ void k_conv_hist_update(float* __restrict__ hist, const float* __restrict__ in, int ld, int T, int C, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int i = 0; i < K - 1; ++i) {   // ascending: an old row is read before anything overwrites it
        const int pos = T + i;          // in [hist ; window]
        hist[(size_t) i * C + c] = pos >= K - 1 ? in[(size_t) (pos - (K - 1)) * ld + c] : hist[(size_t) pos * C + c];
    }
}

// An asynchronous copy of one float into shared memory; cp_commit closes the group and cp_wait waits for every group.
__device__ __forceinline__ void cp4(float* dst, const float* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::); }

// A block is `pp` of a head's channels: a thread carries 32 states of one channel, TPP threads a channel. A step's inputs
// (x, B, C, dt) are global reads of the window's rows; `stage` steps of them are copied into shared memory while the stage
// before computes. There B and C of state n = part * 32 + j lie at j * TPP + part, so the TPP threads of a channel read
// neighbouring words (state order would put them all in one bank).
template <int TPP>
__global__ void k_ssd_scan(const float* __restrict__ xbc, const float* __restrict__ dt_raw, int ld_dt, const float* __restrict__ A,
                           const float* __restrict__ D, const float* __restrict__ dt_bias, float* __restrict__ state,
                           float* __restrict__ y, int T, int H, int P, int G, int N, float* __restrict__ snap, int snap_row,
                           int stage, int pp) {
    extern __shared__ float sh[];
    const int row_floats = P + 2 * N + 1;   // x [P], B [N], C [N], dt
    const int h = blockIdx.x, tid = threadIdx.x;
    const int p = blockIdx.y * pp + tid / TPP, part = tid % TPP;
    const int g = h / (H / G);
    const int HP = H * P, CD = HP + 2 * G * N;
    const auto load = [&](int t0, float* to) {
        for (int t = t0; t < min(t0 + stage, T); ++t, to += row_floats) {
            const float* row = xbc + (size_t) t * CD;
            for (int i = tid; i < P; i += blockDim.x) cp4(to + i, row + h * P + i);
            for (int i = tid; i < N; i += blockDim.x) {
                const int at = (i % 32) * TPP + i / 32;
                cp4(to + P + at, row + HP + g * N + i);
                cp4(to + P + N + at, row + HP + G * N + g * N + i);
            }
            if (tid == t % (int) blockDim.x) cp4(to + P + 2 * N, dt_raw + (size_t) t * ld_dt + h);
        }
        cp_commit();
    };
    const size_t at = ((size_t) h * P + p) * N + part * 32;
    union {
        float4 v[8];
        float f[32];
    } s = {};
    // The last block of a head may hold fewer channels. Its other threads run the steps too, since a warp's shuffles take
    // every lane, but read no state and write nothing.
    const bool live = p < P;
    if (live) {
#pragma unroll
        for (int j = 0; j < 8; ++j) s.v[j] = reinterpret_cast<const float4*>(state + at)[j];
    }
    const float a = A[h], d = D[h], db = dt_bias[h];
    load(0, sh);
    for (int t0 = 0, turn = 0; t0 < T; t0 += stage, turn ^= 1) {
        cp_wait();
        __syncthreads();   // the stage is in, and no thread still reads the buffer the next copy takes
        if (t0 + stage < T) load(t0 + stage, sh + (turn ^ 1) * stage * row_floats);
        for (int t = t0; t < min(t0 + stage, T); ++t) {
            const float* in = sh + (turn * stage + t - t0) * row_floats;
            const float dt = softplus(in[P + 2 * N] + db), dA = __expf(dt * a), xp = in[min(p, P - 1)], dx = dt * xp;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s.f[j] = fmaf(s.f[j], dA, dx * in[P + j * TPP + part]);
                acc = fmaf(s.f[j], in[P + N + j * TPP + part], acc);
            }
#pragma unroll
            for (int o = TPP / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (live && part == 0) y[(size_t) t * HP + h * P + p] = fmaf(d, xp, acc);
            if (live && snap && t == snap_row) {
#pragma unroll
                for (int j = 0; j < 8; ++j) reinterpret_cast<float4*>(snap + at)[j] = s.v[j];
            }
        }
    }
    if (live) {
#pragma unroll
        for (int j = 0; j < 8; ++j) reinterpret_cast<float4*>(state + at)[j] = s.v[j];
    }
}

__global__ void k_gated_group_norm(const float* __restrict__ y, const float* __restrict__ z, int ld_z, const float* __restrict__ w,
                                   float* __restrict__ out, int n, int gsize, float eps) {
    const int grp = blockIdx.x, t = blockIdx.y;
    const float* yr = y + (size_t) t * n + (size_t) grp * gsize;
    const float* zr = z + (size_t) t * ld_z + (size_t) grp * gsize;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < gsize; i += blockDim.x) {
        const float v = yr[i] * silu(zr[i]);
        ss = fmaf(v, v, ss);
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float) gsize + eps);
    float* o = out + (size_t) t * n + (size_t) grp * gsize;
    const float* wr = w + (size_t) grp * gsize;
    for (int i = threadIdx.x; i < gsize; i += blockDim.x) o[i] = wr[i] * (yr[i] * silu(zr[i]) * scale);
}

__global__ void k_kv_write(const float* __restrict__ k, const float* __restrict__ v, __half* __restrict__ kc, __half* __restrict__ vc,
                           int64_t pos0, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    kc[pos0 + i] = __float2half(k[i]);
    vc[pos0 + i] = __float2half(v[i]);
}

__global__ void k_relu2(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = fmaxf(x[i], 0.0f);
    x[i] = v * v;
}

}  // namespace

void mamba_conv(const float* in, int ld, const float* w, const float* bias, const float* hist, float* out, int T, int C, int K,
                cudaStream_t stream) {
    if (T <= 0) return;
    k_mamba_conv<<<dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, stream>>>(in, ld, w, bias, hist, out, C, K);
}

void conv_hist_update(float* hist, const float* in, int ld, int T, int C, int K, cudaStream_t stream) {
    if (T <= 0 || K <= 1) return;
    k_conv_hist_update<<<(unsigned) ((C + 255) / 256), 256, 0, stream>>>(hist, in, ld, T, C, K);
}

void ssd_scan(const float* xbc, const float* dt_raw, int ld_dt, const float* A, const float* D, const float* dt_bias, float* state,
              float* y, int T, int H, int P, int G, int N, cudaStream_t stream, float* snap, int snap_row) {
    if (T <= 0) return;
    const int tpp = N / 32;
    // 32 channels a block: with a whole head a block, the card's SMs outnumber the blocks
    const int pp = std::min(P, 32);
    const unsigned threads = (unsigned) (pp * tpp);
    const dim3 grid((unsigned) H, (unsigned) ((P + pp - 1) / pp));
    // two stages of rows in shared memory: 16 steps each, fewer when the rows would pass the 48 KB a launch may take
    const size_t row_bytes = (size_t) (P + 2 * N + 1) * sizeof(float);
    const int stage = (int) std::max<size_t>(1, std::min<size_t>(16, 48 * 1024 / (2 * row_bytes)));
    const size_t smem = 2 * stage * row_bytes;
    switch (tpp) {
#define SSD_CASE(K) case K: k_ssd_scan<K><<<grid, threads, smem, stream>>>(xbc, dt_raw, ld_dt, A, D, dt_bias, state, y, T, H, P, G, N, snap, snap_row, stage, pp); break;
        SSD_CASE(1) SSD_CASE(2) SSD_CASE(4) SSD_CASE(8) SSD_CASE(16) SSD_CASE(32)
#undef SSD_CASE
        default: break;   // the session checked N at the open
    }
}

void gated_group_norm(const float* y, const float* z, int ld_z, const float* w, float* out, int T, int n, int groups, float eps,
                      cudaStream_t stream) {
    if (T <= 0) return;
    k_gated_group_norm<<<dim3((unsigned) groups, (unsigned) T), 256, 0, stream>>>(y, z, ld_z, w, out, n, n / groups, eps);
}

void kv_write(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int64_t pos0, int T, int n_kv, int hd, cudaStream_t stream) {
    const int64_t n = (int64_t) T * n_kv * hd;
    if (n <= 0) return;
    k_kv_write<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(k, v, (__half*) kc, (__half*) vc, pos0 * n_kv * hd, n);
}

void relu2(float* x, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    k_relu2<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(x, n);
}

}  // namespace basalt::models::nemotronh
