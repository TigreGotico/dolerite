// src/models/mladsa/session.cpp - one mladsa conversation and its forward pass.
//
// A layer is x += attention(rms_norm(x)), then x += mlp(rms_norm(x)). The attention is MLA: the query through a low-rank
// pair (q_a, its norm, q_b), the key and value from one latent (kv_a, its norm) with rotated dims behind it, the query's
// other dims absorbed by a per-head matrix into the latent's space, and the result expanded by a per-head matrix. A token
// attends the cells the lightning indexer picks among the ones up to its own: its query heads dotted with every cell's
// indexer key, relu'd, weighted per head, the top_k kept. A layer without an indexer takes the last one's selection. The
// MLP is a dense SwiGLU in the leading layers, else sigmoid-routed experts through the expert tier plus a shared expert.
//
// A loop model runs its middle layers two times. The second cycle takes the first's selections, and its attention reads
// the first cycle's cells and the last `window` cells of a cache of its own, in one softmax. A gate per cycle and token
// mixes the cycle's output with its input.
#include "models/mladsa/session.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/kernels/indexer.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/mladsa/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::mladsa {

namespace {

constexpr int kF32 = 0, kQ8_0 = 8, kQ4_K = 12, kBF16 = 30;
constexpr float kIndexerNormEps = 1e-6f;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("mladsa: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

bool shape_is(const DevTensor& w, int K, uint64_t rows) {
    uint64_t n = 1;
    for (size_t a = 1; a < w.shape.size(); ++a) n *= w.shape[a];
    return !w.shape.empty() && w.shape[0] == (uint64_t) K && n == rows;
}

}  // namespace

MlaDsaSession::MlaDsaSession(MlaDsaModel& model, std::string& err) : model_(model), g_(model.geo()) {
    const Geometry& g = g_;
    n_vocab_ = g.n_vocab;
    head_.init(n_vocab_, [this](size_t bytes) {   // freed with the window's scratch
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) (void) cudaGetLastError();
        else s_.blocks.push_back(p);
        return p;
    });
    context_ = (uint64_t) model.context();
    // llama.cpp's YaRN arguments: the rotation's magnitude comes out at 1, and the temperature goes into the scores
    kernels::RopeScaling rs;
    rs.type = g.orig_ctx > 0.f ? kernels::RopeScalingType::YaRN : kernels::RopeScalingType::None;
    rs.freq_base = g.freq_base;
    rs.factor = g.rope_factor;
    rs.orig_ctx = g.orig_ctx;
    rs.ext_factor = 1.0;
    rs.attn_factor = 1.0 / (1.0 + 0.1 * std::log((double) g.rope_factor));
    rs.beta_fast = g.beta_fast;
    rs.beta_slow = g.beta_slow;
    rope_.freq_base = g.freq_base;
    rope_.idx_pairs = g.idx_pairs;
    rope_.scaling = rs.kernel_args(kRope);
    const double mscale = 1.0 + 0.1 * g.yarn_log_mul * std::log((double) g.rope_factor);
    kq_scale_ = (float) (mscale * mscale / std::sqrt((double) (g.nope + kRope)));
    idx_scale_ = (float) (1.0 / std::sqrt((double) kIndexerDim * g.idx_heads));
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        err = "mladsa: cannot create a CUDA stream";
        return;
    }
    int n_full = 0;
    for (int l = 0; l < g.n_layers; ++l) key_index_.push_back(g.full[(size_t) l] ? n_full++ : -1);
    plan_visits();
    sel_cap_ = (int) std::min<uint64_t>((uint64_t) g.top_k, context_);
    const size_t n_slots = (size_t) g.n_layers + g.loop_width();
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&latent_), n_slots * context_ * kRowValues * sizeof(uint16_t)),
            "the latent cache", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&keys_), (size_t) n_full * context_ * kIndexerDim * sizeof(float)),
            "the indexer's key cache", err) ||
        !alloc_window(err))
        return;
    std::memset(h_join_, 0, 64);
    kernels::load_weighted_sum_block();   // moe() queues it behind the join word
    cur_ = &s_;
    std::string why;
    if (!open_prompt_path(why)) {
        basalt::log::warn("basalt mladsa session", "prompt path off (%s): prompts are read %d tokens a window", why.c_str(), kMaxWindow);
        pmoe_.reset();
    }
    basalt::log::info("basalt mladsa session", "context=%llu caches=%.1f MiB", (unsigned long long) context_,
                      (double) context_ * (n_slots * kRowValues * 2.0 + n_full * kIndexerDim * 4.0) / 1048576.0);
}

// The layers in the order the pass visits them, and where each one's cache and selection are. Selection buffer 0 holds
// the last full layer's outside the loop; each full layer inside it keeps a buffer of its own for the second cycle.
void MlaDsaSession::plan_visits() {
    const Geometry& g = g_;
    const int width = g.loop_width();
    int last = 0;
    for (int i = 0; i < g.n_layers + width; ++i) {
        Visit v;
        v.second = i >= g.loop_end && i < g.loop_end + width;
        v.layer = i < g.loop_end ? i : i - width;
        v.slot = v.second ? g.n_layers + v.layer - g.loop_start : v.layer;
        v.select = !v.second && g.full[(size_t) v.layer];
        if (v.select) last = v.layer >= g.loop_start && v.layer < g.loop_end ? n_sel_bufs_++ : 0;
        v.sel = v.second ? visits_[(size_t) (i - width)].sel : last;
        if (width && (i == g.loop_start || i == g.loop_end)) v.cycle = i == g.loop_end;
        v.cycle_end = width && (i + 1 == g.loop_end || i + 1 == g.loop_end + width);
        visits_.push_back(v);
    }
}

bool MlaDsaSession::gate_start(int cycle, const float* x, float* in, float* beta, int T, std::string& err) {
    const int E = g_.n_embd;
    const std::string name = "loop_gate_" + std::to_string(cycle);
    const DevTensor *w = need(-1, (name + ".weight").c_str(), err), *b = need(-1, (name + ".bias").c_str(), err);
    if (!err.empty()) return false;
    if ((w->type != kF32 && w->type != kBF16) || b->type != kF32 || !shape_is(*w, E, 1)) {
        err = "mladsa: " + name + " is not a row of the width in F32 or BF16 with an F32 bias";
        return false;
    }
    if (!ck(cudaMemcpyAsync(in, x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "the cycle's input", err))
        return false;
    if (w->type == kF32) loop_beta(x, (const float*) w->ptr, (const float*) b->ptr, beta, T, E, stream_);
    else loop_beta(x, (const uint16_t*) w->ptr, (const float*) b->ptr, beta, T, E, stream_);
    return true;
}

bool MlaDsaSession::alloc_scratch(Scratch& s, int rows, std::string& err) {
    const Geometry& g = g_;
    // the prompt path's attention takes all of a chunk's rows at once and needs no partials
    const bool chunk = rows > kMaxWindow;
    const size_t T = rows, A = std::min(rows, kAttendRows), E = (size_t) g.n_embd, H = (size_t) g.n_head, IH = (size_t) g.idx_heads;
    const size_t SF = (size_t) g.n_ff_exp * std::max(g.n_shared, 1);
    const size_t MLP = std::max<size_t>(g.n_ff, SF);
    const int n_sel = sel_cap_, window = g.loop_width() ? g.window : 0;
    auto f = [&](auto*& q, size_t n) {
        if (!err.empty()) return;
        void* v = nullptr;
        if (!ck(cudaMalloc(&v, std::max<size_t>(n, 1) * sizeof(*q)), "the window scratch", err)) return;
        s.blocks.push_back(v);
        q = static_cast<std::remove_reference_t<decltype(q)>>(v);
    };
    f(s.x, T * E);
    f(s.normed, T * E);
    f(s.mix, T * E);
    f(s.aux, T * E);
    f(s.qr, T * g.q_lora);
    f(s.qrn, T * g.q_lora);
    f(s.q, T * H * (g.nope + kRope));
    f(s.kv, T * kRowValues);
    f(s.nope, T * H * g.nope);
    f(s.qabs, T * H * kRowValues);
    f(s.absorbed, H * kLatent);
    f(s.ao, T * H * kLatent);
    f(s.vo, T * H * g.v_dim);
    f(s.iq, T * IH * kIndexerDim);
    f(s.ik, T * kIndexerDim);
    f(s.iw, T * IH);
    f(s.scores, A * context_);
    f(s.ids, T == kMaxWindow ? (size_t) n_sel_bufs_ * T * n_sel : 0);
    f(s.out_n, T);
    f(s.work, chunk ? 0 : attend_work_floats(T, g.n_head, n_sel + window));
    f(s.wids, window ? T * (n_sel + window) : 0);
    f(s.cin, window ? T * E : 0);
    f(s.beta, window ? T : 0);
    f(s.gate, T * MLP);
    f(s.up, T * MLP);
    f(s.h, T * MLP);
    f(s.rlogits, T * g.n_expert);
    f(s.rweights, T * g.n_used);
    f(s.rids, T * g.n_used);
    return err.empty();
}

bool MlaDsaSession::alloc_window(std::string& err) {
    const Geometry& g = g_;
    const size_t T = kMaxWindow, E = (size_t) g.n_embd, H = (size_t) g.n_head;
    const size_t MLP = std::max<size_t>(g.n_ff, (size_t) g.n_ff_exp * std::max(g.n_shared, 1));
    if (!alloc_scratch(s_, kMaxWindow, err)) return false;
    auto f = [&](auto*& q, size_t n) {
        if (!err.empty()) return;
        void* v = nullptr;
        if (!ck(cudaMalloc(&v, std::max<size_t>(n, 1) * sizeof(*q)), "the window scratch", err)) return;
        s_.blocks.push_back(v);
        q = static_cast<std::remove_reference_t<decltype(q)>>(v);
    };
    f(ex_rows_, (size_t) kernels::kMaxSumRows * E);
    f(rows_, T * n_vocab_);
    f(pick_, T);
    f(iota_, (size_t) context_);
    if (!err.empty()) return false;
    std::vector<int32_t> ascending((size_t) context_);
    for (size_t p = 0; p < ascending.size(); ++p) ascending[p] = (int32_t) p;
    if (!ck(cudaMemcpy(iota_, ascending.data(), ascending.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "positions", err))
        return false;
    // a product's q8_1 input: a window's rows of the widest input, or one token's columns of every head
    const size_t widest = std::max({E, (size_t) g.q_lora, H * g.v_dim, MLP, (size_t) 32});
    const size_t per_head = H * std::max<size_t>(g.nope, kLatent);
    return ck(cudaMalloc(&dq8_, std::max(T * widest, per_head) / 32 * 36), "the q8_1 rows", err) &&
           ck(cudaMalloc(&x_q8_, T * E / 32 * 36), "the experts' q8_1 rows", err) &&
           ck(cudaMalloc(&ex_scr_, kernels::native_expert_scratch_bytes(kernels::kMaxSumRows, std::max(g.n_ff_exp, 32))),
              "the experts' scratch", err) &&
           ck(cudaMalloc(&plan_dev_[0], sizeof(kernels::ExpertPlan)), "the expert plan", err) &&
           ck(cudaMalloc(&plan_dev_[1], sizeof(kernels::ExpertPlan)), "the expert plan", err) &&
           ck(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_), T * g.n_used * sizeof(int32_t), cudaHostAllocDefault),
              "the pinned picks", err) &&
           ck(cudaHostAlloc(reinterpret_cast<void**>(&h_x_), T * E * sizeof(float), cudaHostAllocDefault), "the pinned rows", err) &&
           ck(cudaHostAlloc(&h_join_, 64, cudaHostAllocMapped | cudaHostAllocPortable), "the join word", err) &&
           ck(cudaHostGetDevicePointer(&d_join_, h_join_, 0), "the join word's mapping", err) &&
           ck(cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming), "the picks' event", err);
}

MlaDsaSession::~MlaDsaSession() {
    finish_pending();
    if (stream_) cudaStreamSynchronize(stream_);
    pmoe_.reset();
    for (Scratch* sc : {&s_, &ws_})
        for (void* q : sc->blocks) cudaFree(q);
    for (void* q : mmq_pad_) cudaFree(q);
    for (void* q : {(void*) latent_, (void*) keys_, dq8_, x_q8_, ex_scr_, plan_dev_[0], plan_dev_[1], 
                    (void*) lp_, (void*) lp_pick_})
        if (q) cudaFree(q);
    for (void* q : {(void*) h_ids_, (void*) h_x_, h_join_, (void*) h_sids_})
        if (q) cudaFreeHost(q);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    if (stream_) cudaStreamDestroy(stream_);
}

void MlaDsaSession::finish_pending() {
    if (!pend_.on) return;
    core::ExpertTier* tier = model_.tier();
    tier->finish_cpu();
    pend_.jw.raise();
    tier->promote(pend_.layer, pend_.lk);
    pend_.on = false;
}

const DevTensor* MlaDsaSession::need(int layer, const char* suffix, std::string& err) const {
    const std::string name = layer < 0 ? std::string(suffix) : "blk." + std::to_string(layer) + "." + suffix;
    const DevTensor* t = model_.tensor(name);
    if (!t) err = "mladsa: the pack has no " + name;
    return t;
}

bool MlaDsaSession::proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err) {
    if (!w) return false;
    if (!shape_is(*w, K, (uint64_t) N)) {
        err = "mladsa: '" + w->name + "' is not the " + std::to_string(K) + " x " + std::to_string(N) + " the geometry wants";
        return false;
    }
    if (w->type == kF32) {
        kernels::f32_rows_dot(x, (const float*) w->ptr, y, T, N, K, stream_);
    } else if (w->type == kBF16) {
        kernels::f32_rows_dot(x, (const uint16_t*) w->ptr, y, T, N, K, stream_);
    } else if (cur_ == &ws_) {
        return wide_proj(*w, x, y, T, N, K, err);
    } else if (kernels::native_mmvq_supported(w->type)) {
        kernels::native_quantize_q8_1(x, dq8_, K, T, stream_);
        kernels::native_mmvq(w->type, w->ptr, dq8_, y, K, N, T, stream_);
    } else {
        err = "mladsa: '" + w->name + "' is " + ggml_type_name((uint32_t) w->type) + ", which the products do not take";
        return false;
    }
    return true;
}

bool MlaDsaSession::heads_proj(const DevTensor* w, const float* x, int ldx, float* y, int ldy, int T, int N, int K,
                               std::string& err) {
    const int H = g_.n_head;
    if (!shape_is(*w, K, (uint64_t) N * H)) {
        err = "mladsa: '" + w->name + "' is not " + std::to_string(H) + " matrices of " + std::to_string(K) + " x " + std::to_string(N);
        return false;
    }
    if (w->type == kF32) {
        heads_gemv(x, ldx, (const float*) w->ptr, y, ldy, N, K, H, T, stream_);
    } else if (w->type == kBF16) {
        heads_gemv(x, ldx, (const uint16_t*) w->ptr, y, ldy, N, K, H, T, stream_);
    } else if (cur_ == &ws_ || (w->type != kQ8_0 && pmoe_)) {
        return wide_heads(*w, x, ldx, y, ldy, T, N, K, err);
    } else if (w->type == kQ8_0 && ldx == K) {
        for (int t = 0; t < T; ++t) {   // head h's matrix times column h
            float* yt = y + (size_t) t * H * ldy;
            kernels::native_quantize_q8_1(x + (size_t) t * H * ldx, dq8_, K, H, stream_);
            float* out = ldy == N ? yt : cur_->absorbed;
            kernels::native_q8_0_mmvq_heads(w->ptr, dq8_, out, K, N, H, stream_);
            if (out != yt) rows_put(out, yt, N, ldy, H, stream_);
        }
    } else {
        err = "mladsa: the per-head matrices '" + w->name + "' are " + ggml_type_name((uint32_t) w->type) +
              "; without the prompt path the products take F32, BF16 and Q8_0";
        return false;
    }
    return true;
}

bool MlaDsaSession::embed(const int32_t* tokens, int T, float* out, std::string& err) {
    const int E = g_.n_embd;
    const TensorRef* te = model_.pack().find("token_embd.weight");
    if (!te || te->shape.empty() || (int) te->shape[0] != E) {
        err = "mladsa: token_embd.weight is not the geometry's width";
        return false;
    }
    const uint64_t row = te->type == kF32 ? 4ull * E : te->type == kBF16 ? 2ull * E : te->type == kQ8_0 ? (uint64_t) E / 32 * 34
                         : te->type == kQ4_K ? (uint64_t) E / 256 * 144 : 0;
    if (!row) {
        err = "mladsa: token_embd.weight is " + std::string(ggml_type_name((uint32_t) te->type)) + ", which the pass does not read";
        return false;
    }
    std::vector<float> host((size_t) T * E);
    std::vector<uint8_t> buf(row);
    for (int t = 0; t < T; ++t) {
        const int32_t v = tokens[t];
        if (v < 0 || v >= n_vocab_) {
            err = "mladsa: token id " + std::to_string(v) + " is outside the vocabulary";
            return false;
        }
        if (!platform::pread_all(model_.read_fd(), buf.data(), row, te->offset + (uint64_t) v * row)) {
            err = "mladsa: cannot read the embedding of token " + std::to_string(v);
            return false;
        }
        float* dst = host.data() + (size_t) t * E;
        if (te->type == kF32) dequantize_f32(buf.data(), dst, E);
        else if (te->type == kBF16) dequantize_bf16(buf.data(), dst, E);
        else if (te->type == kQ4_K)
            for (int b = 0; b < E / 256; ++b) dequantize_q4_K(buf.data() + b * 144, dst + b * 256);
        else
            for (int b = 0; b < E / 32; ++b) dequantize_q8_0(buf.data() + b * 34, dst + b * 32);
    }
    return ck(cudaMemcpyAsync(out, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "the embedding", err);
}

bool MlaDsaSession::indexer(int layer, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    Scratch& s = *cur_;
    const int E = g.n_embd, IH = g.idx_heads, D = kIndexerDim;
    const DevTensor *wq = need(layer, "indexer.attn_q_b.weight", err), *wk = need(layer, "indexer.attn_k.weight", err),
                    *wp = need(layer, "indexer.proj.weight", err), *nw = need(layer, "indexer.k_norm.weight", err),
                    *nb = need(layer, "indexer.k_norm.bias", err);
    if (!err.empty()) return false;
    if (nw->type != kF32 || nb->type != kF32) {
        err = "mladsa: the indexer's norm is not F32";
        return false;
    }
    if (!proj(wq, s.qrn, s.iq, T, IH * D, g.q_lora, err) || !proj(wk, s.normed, s.ik, T, D, E, err) ||
        !proj(wp, s.normed, s.iw, T, IH, E, err))
        return false;
    // the rotation llama.cpp applies after this (Hadamard) is orthonormal and leaves every dot as it is
    indexer_rows(s.iq, nullptr, nullptr, 0.f, rope_, pos, T, IH, stream_);
    indexer_rows(s.ik, (const float*) nw->ptr, (const float*) nb->ptr, kIndexerNormEps, rope_, pos, T, 1, stream_);
    float* keys = keys_ + (size_t) key_index_[(size_t) layer] * context_ * D;
    if (!ck(cudaMemcpyAsync(keys + (size_t) pos * D, s.ik, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
            "the indexer keys", err))
        return false;
    // a token's own position bounds the cells it may pick, so every row scores all the cells the call reaches
    const int n_cells = (int) pos + T;
    for (int t0 = 0; t0 < T; t0 += kAttendRows) {
        const int n = std::min(kAttendRows, T - t0);
        kernels::idx_score(s.iq + (size_t) t0 * IH * D, s.iw + (size_t) t0 * IH, keys, iota_ + pos + t0, s.scores, n, n_cells, IH, D,
                           1, idx_scale_, stream_);
        kernels::idx_select(s.scores, sel_ + (size_t) t0 * n_sel_, s.out_n, n, n_cells, n_sel_, stream_);
    }
    return true;
}

bool MlaDsaSession::attention(const Visit& v, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int layer = v.layer;
    Scratch& s = *cur_;
    const int E = g.n_embd, H = g.n_head, Q = g.nope + kRope;
    const DevTensor *qa = need(layer, "attn_q_a.weight", err), *qn = need(layer, "attn_q_a_norm.weight", err),
                    *qb = need(layer, "attn_q_b.weight", err), *kva = need(layer, "attn_kv_a_mqa.weight", err),
                    *kvn = need(layer, "attn_kv_a_norm.weight", err), *kb = need(layer, "attn_k_b.weight", err),
                    *vb = need(layer, "attn_v_b.weight", err), *wo = need(layer, "attn_output.weight", err);
    if (!err.empty()) return false;
    if (qn->type != kF32 || kvn->type != kF32) {
        err = "mladsa: the latent norms are not F32";
        return false;
    }
    if (!proj(qa, s.normed, s.qr, T, g.q_lora, E, err)) return false;
    kernels::rms_norm_rows(s.qr, (const float*) qn->ptr, s.qrn, T, g.q_lora, g.rms_eps, stream_);
    n_sel_ = (int) std::min<int64_t>(g.top_k, pos + T);
    if (v.select && !indexer(layer, T, pos, err)) return false;
    if (!proj(qb, s.qrn, s.q, T, H * Q, g.q_lora, err) || !proj(kva, s.normed, s.kv, T, kRowValues, E, err)) return false;
    uint16_t* cache = latent_ + (size_t) v.slot * context_ * kRowValues;
    latent_write(s.kv, (const float*) kvn->ptr, g.rms_eps, rope_, cache, pos, T, stream_);
    query_split(s.q, s.nope, s.qabs, g.nope, H, pos, T, rope_, stream_);
    if (!heads_proj(kb, s.nope, g.nope, s.qabs, kRowValues, T, kLatent, g.nope, err)) return false;
    const uint16_t* cells = cache;
    const int32_t* ids = sel_;
    int width = n_sel_;
    if (v.second) {
        // the first cycle's cells by the selection, then this cache's window, addressed from the first's start
        cells = latent_ + (size_t) layer * context_ * kRowValues;
        window_ids(ids, s.wids, n_sel_, g.window, (int64_t) (v.slot - layer) * (int64_t) context_, pos, T, stream_);
        ids = s.wids;
        width += g.window;
    }
    if (cur_ == &ws_) attend_prompt(s.qabs, cells, ids, s.ao, kq_scale_, T, H, width, stream_);
    else attend(s.qabs, cells, ids, s.ao, kq_scale_, T, H, width, s.work, stream_);
    if (!heads_proj(vb, s.ao, kLatent, s.vo, g.v_dim, T, g.v_dim, kLatent, err)) return false;
    return proj(wo, s.vo, s.mix, T, E, H * g.v_dim, err);
}

bool MlaDsaSession::swiglu(int layer, const char* suffix, int ff, float* out, int T, std::string& err) {
    const std::string sfx(suffix);
    const DevTensor *gate = need(layer, ("ffn_gate" + sfx).c_str(), err), *up = need(layer, ("ffn_up" + sfx).c_str(), err),
                    *down = need(layer, ("ffn_down" + sfx).c_str(), err);
    if (!err.empty()) return false;
    const int E = g_.n_embd;
    Scratch& s = *cur_;
    if (!proj(gate, s.normed, s.gate, T, ff, E, err) || !proj(up, s.normed, s.up, T, ff, E, err)) return false;
    kernels::swiglu_scaled(s.gate, s.up, nullptr, nullptr, s.h, T, ff, ff, stream_);
    return proj(down, s.h, out, T, E, ff, err);
}

kernels::RouterArgs MlaDsaSession::router_args() const {
    kernels::RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = g_.n_embd;
    ra.k = g_.n_used;
    ra.weight_scale = g_.expert_scale;
    ra.gate = kernels::RouterGate::Sigmoid;
    return ra;
}

bool MlaDsaSession::moe(int layer, int T, std::string& err) {
    const Geometry& g = g_;
    Scratch& s = *cur_;
    const int E = g.n_embd, K = g.n_used;
    core::ExpertTier* tier = model_.tier();
    const kernels::NativeExpertLayout& L = model_.expert_layout(layer);
    const DevTensor *gate = need(layer, "ffn_gate_inp.weight", err);
    const DevTensor* bias = model_.tensor("blk." + std::to_string(layer) + ".exp_probs_b.bias");
    if (!err.empty()) return false;
    if (gate->type != kF32 || (bias && bias->type != kF32)) {
        err = "mladsa: layer " + std::to_string(layer) + "'s router is not F32";
        return false;
    }
    const kernels::RouterArgs ra = router_args();
    kernels::router(s.normed, (const float*) gate->ptr, bias ? (const float*) bias->ptr : nullptr, T, ra, s.rlogits, s.rids,
                    s.rweights, stream_);
    if (!ck(cudaMemcpyAsync(h_ids_, s.rids, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "expert ids", err) ||
        !ck(cudaMemcpyAsync(h_x_, s.normed, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, stream_), "expert activation", err) ||
        !ck(cudaEventRecord(ids_ready_, stream_), "expert ids", err))
        return false;
    // the shared expert, on the card while the host and the CPU work on the routed experts
    if (g.n_shared > 0 && !swiglu(layer, "_shexp.weight", g.n_ff_exp * g.n_shared, s.aux, T, err)) return false;
    // the ids wait behind the last layer's word: its CPU share ends here at the latest
    finish_pending();
    if (!ck(cudaEventSynchronize(ids_ready_), "expert ids", err)) return false;
    using kernels::kBlockTokens, kernels::kMaxSumRows;
    for (int t0 = 0; t0 < T; t0 += kBlockTokens) {
        const int nt = std::min(kBlockTokens, T - t0);
        // this block's bus fetch may replace an expert the block before still has queued on the card
        if (t0 > 0 && !ck(cudaStreamSynchronize(stream_), "the block before", err)) return false;
        tier->pump(layer, 2 + nt);
        kernels::native_quantize_q8_1(s.normed + (size_t) t0 * E, x_q8_, E, nt, stream_);
        int32_t uniq[kMaxSumRows];
        int uidx[kMaxSumRows];
        core::ExpertTier::Use use[kMaxSumRows];
        int nu = 0;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[(size_t) (t0 + t) * K + k];
                int u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) {
                    uniq[nu] = e;
                    use[nu] = core::ExpertTier::Use{};
                    ++nu;
                }
                uidx[t * K + k] = u;
                core::ExpertTier::Use& us = use[u];
                us.tok[us.nt] = t;
                us.row[us.nt] = t * K + k;
                ++us.nt;
            }
        // each block of the window has its own host rows: the card may still be summing the block before while the CPU
        // writes this one's
        const size_t at = (size_t) t0 * K * E;
        float* const host_rows = model_.host_rows() + at;
        const float* const host_rows_dev = model_.host_rows_dev() + at;
        core::ExpertTier::Lookup lk;
        if (!tier->lookup(layer, uniq, nu, lk, err)) return false;
        const int n_fetched = tier->fetch(layer, lk, use);
        bool cpu = false, reading = false;
        for (int i = 0; i < nu; ++i) {
            cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            reading = reading || lk.reading[i];
        }
        if (cpu) tier->start_cpu_window(layer, h_x_ + (size_t) t0 * E, lk, use, host_rows);
        kernels::RowPtrs rp{};
        for (int r = 0; r < nt * K; ++r) {
            const int i = uidx[r];
            rp.p[r] = lk.dev[i] ? ex_rows_ + (size_t) r * E : lk.dropped[i] ? tier->zero_row() : host_rows_dev + (size_t) r * E;
        }
        const auto gpu_share = [&](kernels::ExpertPlan& pl, int ngroups, int nentries, void* dev_plan) {
            kernels::put_words(&pl, dev_plan, kernels::kPlanWords, stream_);
            const kernels::ExpertPlan* dp = (const kernels::ExpertPlan*) dev_plan;
            kernels::native_expert_grouped(L, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ngroups, nentries, x_q8_, ex_scr_, ex_rows_,
                                           stream_);
        };
        kernels::ExpertPlan held{}, fetched{};
        int ngh = 0, neh = 0, ngf = 0, nef = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i]) continue;
            kernels::ExpertPlan& pl = lk.fetched[i] ? fetched : held;
            int& ng = lk.fetched[i] ? ngf : ngh;
            int& ne = lk.fetched[i] ? nef : neh;
            pl.ptr[ng] = (unsigned long long) lk.dev[i];
            pl.start[ng] = ne;
            for (int j = 0; j < use[i].nt; ++j) {
                pl.dst[ne] = use[i].row[j];
                pl.tok[ne] = use[i].tok[j];
                ++ne;
            }
            ++ng;
        }
        held.start[ngh] = neh;
        held.ng[0] = ngh;
        if (ngh) gpu_share(held, ngh, neh, plan_dev_[0]);
        if (n_fetched) {
            fetched.start[ngf] = nef;
            fetched.ng[0] = ngf;
            if (!tier->await_fetch(stream_, err)) {
                if (cpu) tier->finish_cpu();   // the pool still writes the host rows
                return false;
            }
            if (ngf) gpu_share(fetched, ngf, nef, plan_dev_[1]);
        }
        core::JoinWord jw;
        if (cpu || reading) {
            jw.word = (uint32_t*) h_join_;
            jw.value = ++join_seq_;
            jw.armed = true;
            kernels::wait_flag_ge((const uint32_t*) d_join_, jw.value, stream_);
        }
        kernels::weighted_sum_block(rp, s.rweights + (size_t) t0 * K, nt, K, E, s.mix + (size_t) t0 * E, stream_);
        if (cpu && !reading && T <= kBlockTokens && (ran_sizes_ >> T & 1) != 0) {
            // the sum and the layers that follow are queued behind the word while the pool is still computing; its share
            // ends before the host next waits for the card (finish_pending)
            pend_.on = true;
            pend_.layer = layer;
            pend_.lk = lk;
            pend_.jw = jw;
            jw.armed = false;
            tier->mark_gap(stream_);
            break;
        }
        if (cpu) tier->finish_cpu();
        if (reading) {
            if (!tier->await_reads(err)) return false;
            tier->start_cpu_window(layer, h_x_ + (size_t) t0 * E, lk, use, host_rows, /*reading=*/true);
            tier->finish_cpu();
        }
        jw.raise();
        if (cpu || reading) tier->promote(layer, lk);
        tier->mark_gap(stream_);
    }
    if (g.n_shared > 0) kernels::add_scaled(s.mix, s.aux, nullptr, (int64_t) T * E, stream_);
    return true;
}

bool MlaDsaSession::run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err) {
    const Geometry& g = g_;
    Scratch& s = s_;
    const int E = g.n_embd;
    if (T <= 0 || T > kMaxWindow) {
        err = "mladsa: a window of " + std::to_string(T) + " tokens; the pass runs 1 to " + std::to_string(kMaxWindow);
        return false;
    }
    if (pos < 0 || (uint64_t) pos + (uint64_t) T > context_) {
        err = "mladsa: the window reaches position " + std::to_string(pos + T) + ", past the " + std::to_string(context_) +
              "-token cache";
        return false;
    }
    if (core::ExpertTier* tier = model_.tier()) tier->begin_token(T);
    cur_ = &s_;
    if (!embed(tokens, T, s.x, err)) return false;
    bool ok = true;
    for (const Visit& v : visits_) {
        const int l = v.layer;
        const DevTensor *an = need(l, "attn_norm.weight", err), *fn = need(l, "ffn_norm.weight", err);
        ok = an && fn && (v.cycle < 0 || gate_start(v.cycle, s.x, s.cin, s.beta, T, err));
        if (!ok) break;
        sel_ = s.ids + (size_t) v.sel * kMaxWindow * sel_cap_;
        kernels::rms_norm_rows(s.x, (const float*) an->ptr, s.normed, T, E, g.rms_eps, stream_);
        ok = attention(v, T, pos, err);
        if (!ok) break;
        kernels::add_scaled(s.x, s.mix, nullptr, (int64_t) T * E, stream_);
        kernels::rms_norm_rows(s.x, (const float*) fn->ptr, s.normed, T, E, g.rms_eps, stream_);
        ok = l < g.n_dense ? swiglu(l, ".weight", g.n_ff, s.mix, T, err) : moe(l, T, err);
        if (!ok) break;
        kernels::add_scaled(s.x, s.mix, nullptr, (int64_t) T * E, stream_);
        if (v.cycle_end) loop_mix(s.x, s.cin, s.beta, T, E, stream_);
    }
    const DevTensor* on = ok ? need(-1, "output_norm.weight", err) : nullptr;
    const DevTensor* head = model_.tensor("output.weight") ? model_.tensor("output.weight") : model_.tensor("token_embd.weight");
    if (!on || !head) {
        finish_pending();
        return false;
    }
    const int rows = std::max(1, std::min(logit_rows, T));
    kernels::rms_norm_rows(s.x + (size_t) (T - rows) * E, (const float*) on->ptr, s.normed, rows, E, g.rms_eps, stream_);
    // the head's kernel depends on the row count and may not be loaded: nothing may hold the stream while it is launched
    finish_pending();
    if (!proj(head, s.normed, rows_, rows, n_vocab_, E, err)) return false;
    ran_sizes_ |= 1u << T;
    logit_rows_ = rows;
    ran_ = true;
    return ck(cudaGetLastError(), "the forward pass", err);
}

model::Result MlaDsaSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "mladsa: an empty decode window"};
    if (std::string why = core::penalty_refusal(r); !why.empty()) return {model::Status::Refused, why};
    if (r.n_tokens > kMaxWindow)
        return {model::Status::Refused, "mladsa: a window of " + std::to_string(r.n_tokens) + " rows; at most " + std::to_string(kMaxWindow)};
    const int rows = r.row_tokens ? r.n_tokens : 1;
    std::string err;
    if (!run(r.tokens, r.n_tokens, r.pos, rows, err)) return {model::Status::Error, err};
    if (!head_.draw({rows_, stream_}, r, rows, kMaxWindow, sampling_, pick_, err)) return {model::Status::Error, "mladsa: " + err};
    return {};
}

model::Result MlaDsaSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "mladsa: an empty prompt chunk"};
    if (r.pos == 0)
        if (core::ExpertTier* t = model_.tier()) t->forget_use();
    std::string err;
    for (int done = 0; done < r.n_tokens;) {
        const int left = r.n_tokens - done;
        // a long read stays on the prompt path to its end: a short last piece rounds as the rows before it do
        const bool span = pmoe_ && r.n_tokens >= kPromptMin;
        const int piece = std::min(span ? span_ : kMaxWindow, left);
        const bool ok = span ? run_span(r.tokens + done, piece, r.pos + done, err) : run(r.tokens + done, piece, r.pos + done, 1, err);
        if (!ok) return {model::Status::Error, err};
        done += piece;
        if (r.progress) r.progress(done);
        if (r.stop && r.stop()) return {};
    }
    return {};
}

std::unique_ptr<model::ModelSession> make_session(MlaDsaModel& model, std::string& err) {
    auto s = std::make_unique<MlaDsaSession>(model, err);
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::mladsa
