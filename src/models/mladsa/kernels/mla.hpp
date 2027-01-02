// src/models/mladsa/kernels/mla.hpp - the mladsa layers' own kernels: the latent cache write, the query split and
// assembly around MLA's per-head matrices, those matrices' products in float, the attention over the selected cells, and
// the indexer's norm and rotation.
//
// Every activation is fp32 and every pointer device memory; `stream` orders the launches. A latent cache cell is
// [kRowValues] fp16: the normed latent (kLatent), then the rotated key dims (kRope).
#pragma once

#include "basalt/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::mladsa {

constexpr int kLatent = 512;              ///< the KV latent's width
constexpr int kRope = 64;                 ///< rotated query and key dims
constexpr int kRowValues = kLatent + kRope;
constexpr int kMaxSelected = 2048;        ///< cells a token attends
constexpr int kIndexerDim = 128;

/// The rotation both rope forms apply: the trained frequencies of `n_rot` = kRope dims at `freq_base`, scaled as
/// `scaling` says (llama.cpp's rope_yarn arguments).
struct Rope {
    float freq_base = 1e5f;
    bool idx_pairs = false;   ///< indexer_rows rotates dims (2i, 2i + 1), else (i, i + kRope / 2)
    kernels::RopeKernelArgs scaling;
};

/// Row t of x [T][kRowValues] (latent | key rope dims) into cache cell pos0 + t of `cache`: the latent RMS-normed with
/// weight `w`, the rope dims rotated in consecutive pairs (2i, 2i + 1) at position pos0 + t.
void latent_write(const float* x, const float* w, float eps, const Rope& rope, uint16_t* cache, int64_t pos0, int T,
                  cudaStream_t stream);

/// Of q [T][H][nope + kRope]: the nope dims into nope_out [T][H][nope], the rope dims rotated in consecutive pairs into
/// rows [T][H][kRowValues] at [kLatent ..] (the absorbed query goes in front of them).
void query_split(const float* q, float* nope_out, float* rows, int nope, int H, int64_t pos0, int T, const Rope& rope,
                 cudaStream_t stream);

/// Rows [H][n] of src into dst rows `ld` floats apart.
void rows_put(const float* src, float* dst, int n, int ld, int H, cudaStream_t stream);

/// y[t][h][n] = sum_k w[h][n][k] x[t][h][k] over T tokens' H heads with their own matrices: `ldx` floats between x rows,
/// `ldy` between y rows. K a multiple of 16. The weights are fp32 or bf16.
void heads_gemv(const float* x, int ldx, const float* w, float* y, int ldy, int N, int K, int H, int T, cudaStream_t stream);
void heads_gemv(const float* x, int ldx, const uint16_t* w, float* y, int ldy, int N, int K, int H, int T, cudaStream_t stream);

/// Attention of each token's H heads over its selected cells: query rows q [T][H][kRowValues] (absorbed | rope), cells
/// cache[ids[t][j]] (ids -1 padded to n_sel), softmax of `scale` times the dot, the weighted sum of the cells' latents
/// into out [T][H][kLatent]. H is a multiple of 8. `work` holds attend_work_floats(T, H, n_sel) floats.
size_t attend_work_floats(int T, int H, int n_sel);
void attend(const float* q, const uint16_t* cache, const int32_t* ids, float* out, float scale, int T, int H, int n_sel,
            float* work, cudaStream_t stream);

/// Whether the current card takes attend_prompt's shared memory: asked when the prompt path opens.
bool attend_prompt_ready();

/// attend() for a prompt's rows, on the fp16 tensor cores (the scaled query and the probabilities are rounded to fp16):
/// the same arguments, no work buffer. A row's result does not depend on the other rows of the call.
void attend_prompt(const float* q, const uint16_t* cache, const int32_t* ids, float* out, float scale, int T, int H, int n_sel,
                   cudaStream_t stream);

/// The rows of a second cycle's attention: out[t] = ids[t][0 .. n_sel) then the `window` positions up to pos0 + t of the
/// second cycle's cache, `offset` cells behind the first's (-1 before position 0).
void window_ids(const int32_t* ids, int32_t* out, int n_sel, int window, int64_t offset, int64_t pos0, int T,
                cudaStream_t stream);

/// beta[t] = sigmoid(w . rms_norm(x[t]) + b), the norm without a weight and with FP32's epsilon; w is fp32 or bf16.
void loop_beta(const float* x, const float* w, const float* b, float* beta, int T, int E, cudaStream_t stream);
void loop_beta(const float* x, const uint16_t* w, const float* b, float* beta, int T, int E, cudaStream_t stream);

/// x[t] = in[t] + (x[t] - in[t]) * beta[t] over rows of E.
void loop_mix(float* x, const float* in, const float* beta, int T, int E, cudaStream_t stream);

/// Rows of kIndexerDim: LayerNorm with weight and bias (eps), then the first kRope dims rotated in pairs (Rope::idx_pairs)
/// at the row's position. `rows_per_token` rows share position pos0 + t (the query's heads; 1 for keys, with w = null:
/// no norm).
void indexer_rows(float* x, const float* w, const float* b, float eps, const Rope& rope, int64_t pos0, int T,
                  int rows_per_token, cudaStream_t stream);

}  // namespace basalt::models::mladsa
