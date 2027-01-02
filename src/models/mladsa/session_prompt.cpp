// src/models/mladsa/session_prompt.cpp - the prompt path: a span of tokens read a layer at a time. The attention and the
// dense parts run in chunks of kPromptChunk rows through the MMQ products, the routed experts once over the whole span
// (prefill/expert_prompt.hpp). The caches, the selection and the kernels are the decode window's.
#include "models/mladsa/session.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/expert_sum.hpp"
#include "basalt/prefill/expert_prompt.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/mladsa/model.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mladsa {

namespace mmq = prefill::mmq;

namespace {

constexpr int kF32 = 0, kBF16 = 30;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("mladsa: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

bool MlaDsaSession::open_prompt_path(std::string& err) {
    const Geometry& g = g_;
    const Pack& p = model_.pack();
    const int H = g.n_head, E = g.n_embd;
    prefill::ExpertPromptSpec spec;
    spec.area = "mladsa";
    spec.n_expert = g.n_expert;
    spec.n_used = g.n_used;
    spec.width = E;
    spec.n_ff = g.n_ff_exp;
    spec.gated = true;
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = p.experts[(size_t) l];
        spec.layers.push_back({e.gu_type, e.d_type, e.blob_bytes,
                               e.blob_bytes ? model_.expert_layout(l) : kernels::NativeExpertLayout{}, 0.0f});
    }
    if (!prefill::expert_prompt_usable(spec)) {
        err = "the build or the experts' formats have no MMQ product";
        return false;
    }
    // every matrix a chunk multiplies needs an MMQ product at its rows, unless it is in float
    size_t widest = (size_t) E;
    for (int l = 0; l < g.n_layers; ++l) {
        std::vector<std::pair<std::string, int>> names = {{"attn_q_a.weight", g.q_lora}, {"attn_q_b.weight", H * (g.nope + kRope)},
                                                          {"attn_kv_a_mqa.weight", kRowValues}, {"attn_k_b.weight", kLatent},
                                                          {"attn_v_b.weight", g.v_dim}, {"attn_output.weight", E}};
        if (g.full[(size_t) l]) {
            names.push_back({"indexer.attn_q_b.weight", g.idx_heads * kIndexerDim});
            names.push_back({"indexer.attn_k.weight", kIndexerDim});
            names.push_back({"indexer.proj.weight", g.idx_heads});
        }
        const bool dense = l < g.n_dense;
        if (dense || g.n_shared > 0) {
            const std::string sfx = dense ? ".weight" : "_shexp.weight";
            const int ff = dense ? g.n_ff : g.n_ff_exp * g.n_shared;
            names.push_back({"ffn_gate" + sfx, ff});
            names.push_back({"ffn_up" + sfx, ff});
            names.push_back({"ffn_down" + sfx, E});
        }
        for (const auto& [name, rows] : names) {
            const DevTensor* t = model_.tensor("blk." + std::to_string(l) + "." + name);
            if (!t || t->shape.empty()) {
                err = "the pack has no blk." + std::to_string(l) + "." + name;
                return false;
            }
            widest = std::max(widest, (size_t) t->shape[0]);
            if (t->type == kF32 || t->type == kBF16) continue;
            if (!mmq::supported(t->type) || !mmq::fits(t->type, rows)) {
                err = "blk." + std::to_string(l) + "." + name + " has no MMQ product";
                return false;
            }
            const int64_t tile = ((int64_t) t->type << 32) | (uint32_t) rows;
            if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) mmq_tiles_.push_back(tile);
        }
    }
    if (!attend_prompt_ready()) {
        err = "the card refuses the prompt attention's shared memory";
        return false;
    }
    if (!alloc_scratch(ws_, kPromptChunk, err)) return false;
    mmq_ = std::make_unique<mmq::Context>();
    for (span_ = g.loop_width() ? kPromptSpanLoop : kPromptSpan;; span_ = kPromptSpanLoop) {
        const size_t taken = ws_.blocks.size();
        if (alloc_span(spec, widest, err)) break;
        // free what this span took: a smaller one, or the decode path, needs it
        (void) cudaGetLastError();
        pmoe_.reset();
        while (ws_.blocks.size() > taken) {
            cudaFree(ws_.blocks.back());
            ws_.blocks.pop_back();
        }
        if (h_sids_) cudaFreeHost(h_sids_);
        h_sids_ = nullptr;
        if (span_ == kPromptSpanLoop) return false;
        basalt::log::warn("basalt mladsa session", "prompt spans of %d tokens: %s", kPromptSpanLoop, err.c_str());
        err.clear();
    }
    mmq::iota(wids_, (int) kPromptChunk + 512, stream_);
    // every tile a chunk's projections take, readied now: their modules then count before the expert tier is sized
    for (int64_t tile : mmq_tiles_) mmq::load((int) (tile >> 32), (int64_t) (uint32_t) tile);
    return ck(cudaDeviceSynchronize(), "the prompt path", err);
}

// The buffers whose size follows the span, and the experts' staging.
bool MlaDsaSession::alloc_span(const prefill::ExpertPromptSpec& spec, size_t widest, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, H = g.n_head;
    pmoe_ = std::make_unique<prefill::ExpertPrompt>(spec, stream_);
    const size_t S = span_, K = (size_t) g.n_used, C = kPromptChunk;
    const size_t xq = std::max(mmq::q8_bytes(C, (int64_t) widest),
                               mmq::q8_bytes((int64_t) C * H, std::max(g.nope, kLatent)));
    auto dev = [&](auto*& q, size_t n) {
        if (!err.empty()) return;
        void* v = nullptr;
        if (!ck(cudaMalloc(&v, n * sizeof(*q)), "the prompt span", err)) return;
        ws_.blocks.push_back(v);
        q = static_cast<std::remove_reference_t<decltype(q)>>(v);
    };
    uint8_t* xq_bytes = nullptr;
    dev(xq_bytes, xq);
    wxq_ = xq_bytes;
    dev(wids_, C + 512);
    dev(wbounds_, 2);
    dev(hids_, (size_t) H * C);
    dev(hbounds_, (size_t) H + 1);
    dev(sx_, S * E);
    dev(snorm_, S * E);
    dev(sesum_, S * E);
    dev(srids_, S * K);
    dev(srw_, S * K);
    dev(ssel_, (size_t) n_sel_bufs_ * S * sel_cap_);
    if (g.loop_width()) {
        dev(scin_, S * E);
        dev(sbeta_, S);
    }
    if (!err.empty()) return false;
    if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&h_sids_), S * K * sizeof(int32_t), cudaHostAllocDefault), "the span's pinned picks", err) ||
        !pmoe_->init(span_, err))
        return false;
    return true;
}

const void* MlaDsaSession::mmq_weight(const DevTensor& w, int K, std::string& err) {
    const size_t past = mmq::read_past_bytes(w.type, K);
    if (!past) return w.ptr;
    // the products read the last row of a matrix whose rows are not whole 256-value tiles on to the next tile: such a
    // weight gets a copy of its own with a zeroed tail
    for (size_t i = 0; i < mmq_src_.size(); ++i)
        if (mmq_src_[i] == w.ptr) return mmq_pad_[i];
    void* pad = nullptr;
    if (!ck(cudaMalloc(&pad, w.bytes + past), w.name.c_str(), err)) return nullptr;
    if (!ck(cudaMemcpy(pad, w.ptr, w.bytes, cudaMemcpyDeviceToDevice), w.name.c_str(), err) ||
        !ck(cudaMemset((uint8_t*) pad + w.bytes, 0, past), w.name.c_str(), err)) {
        cudaFree(pad);
        return nullptr;
    }
    mmq_src_.push_back(w.ptr);
    mmq_pad_.push_back(pad);
    return pad;
}

bool MlaDsaSession::wide_proj(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err) {
    const void* wdev = mmq_weight(w, K, err);
    if (!wdev) return false;
    mmq::quantize(x, nullptr, wxq_, w.type, K, K, T, stream_);
    if (wbounds_host_[1] != T) {
        wbounds_host_[1] = T;
        if (!ck(cudaMemcpyAsync(wbounds_, wbounds_host_, sizeof wbounds_host_, cudaMemcpyHostToDevice, stream_), "the chunk's bounds", err) ||
            !ck(cudaStreamSynchronize(stream_), "the chunk's bounds", err))
            return false;
    }
    mmq::Product q;
    q.w = wdev;
    q.type = w.type;
    q.w_rows = N;
    q.w_cols = K;
    q.expert_bytes = mmq::matrix_bytes(w.type, N, K);
    q.n = 1;
    q.xq = wxq_;
    q.bounds = wbounds_;
    q.ids = wids_;
    q.total_rows = T;
    q.max_rows = T;
    q.dst = y;
    q.ld_dst = N;
    mmq_->run(q, stream_);
    return true;
}

// The H matrices as H experts of one product: expert h's rows are token 0 .. T-1's column h.
bool MlaDsaSession::wide_heads(const DevTensor& w, const float* x, int ldx, float* y, int ldy, int T, int N, int K,
                               std::string& err) {
    const int H = g_.n_head;
    const void* wdev = mmq_weight(w, K, err);
    if (!wdev) return false;
    if (hn_ != T) {
        hn_ = T;
        hids_host_.resize((size_t) H * T);
        hbounds_host_.resize((size_t) H + 1);
        for (int h = 0; h <= H; ++h) hbounds_host_[(size_t) h] = h * T;
        for (int h = 0; h < H; ++h)
            for (int t = 0; t < T; ++t) hids_host_[(size_t) h * T + t] = t * H + h;
        if (!ck(cudaMemcpyAsync(hids_, hids_host_.data(), hids_host_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "the heads' rows", err) ||
            !ck(cudaMemcpyAsync(hbounds_, hbounds_host_.data(), hbounds_host_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "the heads' bounds", err))
            return false;
    }
    mmq::quantize(x, hids_, wxq_, w.type, K, ldx, (int64_t) H * T, stream_);
    mmq::Product q;
    q.w = wdev;
    q.type = w.type;
    q.w_rows = N;
    q.w_cols = K;
    q.expert_bytes = mmq::matrix_bytes(w.type, N, K);
    q.n = H;
    q.xq = wxq_;
    q.bounds = hbounds_;
    q.ids = hids_;
    q.total_rows = (int64_t) H * T;
    q.max_rows = T;
    q.dst = y;
    q.ld_dst = ldy;
    mmq_->run(q, stream_);
    return true;
}

bool MlaDsaSession::run_span(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    if (pos < 0 || (uint64_t) pos + (uint64_t) T > context_) {
        err = "mladsa: the span reaches position " + std::to_string(pos + T) + ", past the " + std::to_string(context_) +
              "-token cache";
        return false;
    }
    finish_pending();
    if (core::ExpertTier* tier = model_.tier()) tier->settle();
    cur_ = &ws_;
    bool ok = embed(tokens, T, sx_, err);
    for (const Visit& v : visits_) {
        const int l = v.layer;
        const DevTensor *an = need(l, "attn_norm.weight", err), *fn = need(l, "ffn_norm.weight", err);
        ok = ok && an && fn && err.empty() && (v.cycle < 0 || gate_start(v.cycle, sx_, scin_, sbeta_, T, err));
        for (int off = 0; ok && off < T; off += kPromptChunk) {
            const int n = std::min(kPromptChunk, T - off);
            float* x = sx_ + (size_t) off * E;
            sel_ = ssel_ + ((size_t) v.sel * span_ + off) * sel_cap_;
            kernels::rms_norm_rows(x, (const float*) an->ptr, ws_.normed, n, E, g.rms_eps, stream_);
            ok = attention(v, n, pos + off, err);
            if (!ok) break;
            kernels::add_scaled(x, ws_.mix, nullptr, (int64_t) n * E, stream_);
            if (l >= g.n_dense) continue;
            kernels::rms_norm_rows(x, (const float*) fn->ptr, ws_.normed, n, E, g.rms_eps, stream_);
            ok = swiglu(l, ".weight", g.n_ff, ws_.mix, n, err);
            if (ok) kernels::add_scaled(x, ws_.mix, nullptr, (int64_t) n * E, stream_);
        }
        if (ok && l >= g.n_dense) ok = span_moe(l, T, err);
        if (ok && v.cycle_end) loop_mix(sx_, scin_, sbeta_, T, E, stream_);
        if (!ok) break;
    }
    const DevTensor* on = ok ? need(-1, "output_norm.weight", err) : nullptr;
    const DevTensor* head = model_.tensor("output.weight") ? model_.tensor("output.weight") : model_.tensor("token_embd.weight");
    ok = ok && on && head;
    if (ok) kernels::rms_norm_rows(sx_ + (size_t) (T - 1) * E, (const float*) on->ptr, ws_.normed, 1, E, g.rms_eps, stream_);
    cur_ = &s_;   // the head reads one row
    ok = ok && proj(head, ws_.normed, rows_, 1, n_vocab_, E, err);
    if (!ok) return false;
    logit_rows_ = 1;
    ran_ = true;
    return ck(cudaGetLastError(), "the prompt span", err);
}

// The router, the experts' rows and the shared expert a chunk at a time, the shared expert's output joining the residual
// at once, the routed experts' once they have run over the whole span.
bool MlaDsaSession::span_moe(int layer, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, K = g.n_used;
    const DevTensor *fn = need(layer, "ffn_norm.weight", err), *gate = need(layer, "ffn_gate_inp.weight", err);
    const DevTensor* bias = model_.tensor("blk." + std::to_string(layer) + ".exp_probs_b.bias");
    if (!err.empty()) return false;
    const kernels::RouterArgs ra = router_args();
    for (int off = 0; off < T; off += kPromptChunk) {
        const int n = std::min(kPromptChunk, T - off);
        float* x = sx_ + (size_t) off * E;
        float* normed = snorm_ + (size_t) off * E;
        kernels::rms_norm_rows(x, (const float*) fn->ptr, normed, n, E, g.rms_eps, stream_);
        kernels::router(normed, (const float*) gate->ptr, bias ? (const float*) bias->ptr : nullptr, n, ra, ws_.rlogits,
                        srids_ + (size_t) off * K, srw_ + (size_t) off * K, stream_);
        if (g.n_shared > 0) {
            if (!ck(cudaMemcpyAsync(ws_.normed, normed, (size_t) n * E * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "the chunk", err) ||
                !swiglu(layer, "_shexp.weight", g.n_ff_exp * g.n_shared, ws_.aux, n, err))
                return false;
            kernels::add_scaled(x, ws_.aux, nullptr, (int64_t) n * E, stream_);
        }
    }
    if (!ck(cudaMemcpyAsync(h_sids_, srids_, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "expert ids", err) ||
        !ck(cudaStreamSynchronize(stream_), "expert ids", err))
        return false;
    if (!pmoe_->routed(*model_.tier(), layer, T, snorm_, h_sids_, srw_, sesum_, err)) return false;
    kernels::add_scaled(sx_, sesum_, nullptr, (int64_t) T * E, stream_);
    return true;
}

}  // namespace basalt::models::mladsa
