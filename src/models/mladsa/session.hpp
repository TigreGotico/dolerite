// src/models/mladsa/session.hpp - one mladsa conversation: the latent and indexer-key caches, the window scratch, and the
// forward pass a request runs through.
//
// Both caches are read by position only, so a read at position 0 starts over without clearing them: a token attends the
// cells the indexer selects among 0 .. its own. A prompt is read a layer at a time over spans of up to kPromptSpan
// tokens (session_prompt.cpp), shorter ones in the decode's windows.
#pragma once

#include "basalt/core/head_draws.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "models/mladsa/kernels/mla.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/prefill/expert_prompt.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/mladsa/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mladsa {

class MlaDsaModel;
struct DevTensor;

/// One layer of the pass: its weights, its latent cache, its selection buffer. A loop's second cycle has caches of its
/// own and takes the first's selections.
struct Visit {
    int layer = 0, slot = 0, sel = 0;
    bool select = false;   ///< runs the indexer into its buffer
    bool second = false;   ///< in the loop's second cycle
    int cycle = -1;        ///< at a cycle's first layer: which
    bool cycle_end = false;
};

/// The widest window the pass runs: the packed products take that many columns.
constexpr int kMaxWindow = 8;
/// The prompt path: a span's tokens, its chunk of dense rows, the rows one attention launch takes, the shortest span.
/// A loop model keeps a selection buffer for each indexer layer of the loop, so its span is half as long.
constexpr int kPromptSpan = 8192, kPromptSpanLoop = 4096, kPromptChunk = 256, kAttendRows = 32, kPromptMin = 64;

class MlaDsaSession final : public model::ModelSession {
public:
    MlaDsaSession(MlaDsaModel& model, std::string& err);
    ~MlaDsaSession() override;
    MlaDsaSession(const MlaDsaSession&) = delete;
    MlaDsaSession& operator=(const MlaDsaSession&) = delete;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    void end_prompt() override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    int max_window() const override { return 1; }

private:
    struct Scratch {
        float *x, *normed, *mix, *aux;                     // [T][E]
        float *qr, *qrn;                                   // [T][q_lora]
        float *q, *kv, *nope, *qabs, *absorbed, *ao, *vo;  // the attention's rows
        float *iq, *ik, *iw, *scores;                      // the indexer's
        int32_t *ids, *out_n;                              // [n_sel_bufs][T][top_k], [T]
        int32_t* wids;                                     // a second cycle's attention rows: selection, then window
        float *cin, *beta;                                 // a cycle's input [T][E] and its gate [T]
        float* work;                                       // the attention's chunk partials
        float *gate, *up, *h;                              // [T][widest MLP]
        float *rlogits, *rweights;
        int32_t* rids;
        std::vector<void*> blocks;
    };
    void plan_visits();
    /// Keeps x, a cycle's input, in `in` and writes the cycle's gate of each row into `beta`.
    bool gate_start(int cycle, const float* x, float* in, float* beta, int T, std::string& err);
    /// The per-token buffers for `rows` rows.
    bool alloc_scratch(Scratch& s, int rows, std::string& err);
    bool alloc_window(std::string& err);
    bool open_prompt_path(std::string& err);
    bool alloc_span(const prefill::ExpertPromptSpec& spec, size_t widest, std::string& err);
    bool run_span(const int32_t* tokens, int T, int64_t pos, std::string& err);
    bool span_moe(int layer, int T, std::string& err);
    const void* mmq_weight(const DevTensor& w, int K, std::string& err);
    bool wide_proj(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err);
    bool wide_heads(const DevTensor& w, const float* x, int ldx, float* y, int ldy, int T, int N, int K, std::string& err);
    kernels::RouterArgs router_args() const;
    /// The CPU's share of the last decode MoE layer, left running while the host queued what follows: waited for, its
    /// word raised, its misses promoted.
    void finish_pending();
    /// The model over `T` <= kMaxWindow tokens at positions pos .. pos + T - 1; the last `logit_rows` rows' logits land
    /// in `rows_`.
    bool run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err);
    bool embed(const int32_t* tokens, int T, float* out, std::string& err);
    /// y[T][N] = x[T][K] . w, `w` the pack tensor [K] x N (GGUF order): fp32, bf16 or packed.
    bool proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err);
    /// y[t][h][N] = w[h] x[t][h][K] for the per-head matrices `w` (GGUF [K, N, H]); x and y rows `ldx`/`ldy` apart.
    bool heads_proj(const DevTensor* w, const float* x, int ldx, float* y, int ldy, int T, int N, int K, std::string& err);
    bool attention(const Visit& v, int T, int64_t pos, std::string& err);
    bool indexer(int layer, int T, int64_t pos, std::string& err);
    bool swiglu(int layer, const char* suffix, int ff, float* out, int T, std::string& err);
    bool moe(int layer, int T, std::string& err);
    const DevTensor* need(int layer, const char* suffix, std::string& err) const;

    MlaDsaModel& model_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    uint64_t context_ = 0;
    int span_ = 0;                   // the prompt path's span of this model
    int n_sel_ = 0;                  // the current call's selection width
    int32_t* sel_ = nullptr;         // [T][n_sel_]: the current call's selection, kept by the layers that have no indexer
    int32_t* iota_ = nullptr;        // [context] the positions
    Rope rope_;
    float kq_scale_ = 0.f, idx_scale_ = 0.f;
    // caches
    uint16_t* latent_ = nullptr;     // [n_layers][context][kRowValues] fp16
    float* keys_ = nullptr;          // [n_full][context][kIndexerDim]
    std::vector<int> key_index_;     // per layer: its key cache, or -1
    std::vector<Visit> visits_;
    int n_sel_bufs_ = 1;
    Scratch s_{}, ws_{};             // a window's, a prompt chunk's
    Scratch* cur_ = nullptr;
    void* dq8_ = nullptr;            // q8_1 columns of a product's input
    void* x_q8_ = nullptr;           // the experts' q8_1 activations
    void* ex_scr_ = nullptr;         // native_expert_grouped's scratch
    float* ex_rows_ = nullptr;       // the rows the card's experts write
    void* plan_dev_[2] = {nullptr, nullptr};
    int32_t* h_ids_ = nullptr;       // pinned: the router's picks of a window
    float* h_x_ = nullptr;           // pinned: the experts' activations of a window
    cudaEvent_t ids_ready_ = nullptr;
    struct PendingCpu {
        bool on = false;
        int layer = -1;
        core::ExpertTier::Lookup lk;
        core::JoinWord jw;
    } pend_;
    void* h_join_ = nullptr;
    void* d_join_ = nullptr;
    uint32_t join_seq_ = 0;
    // the prompt path (null: none)
    std::unique_ptr<prefill::ExpertPrompt> pmoe_;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    std::vector<int64_t> mmq_tiles_;                // (type << 32 | rows) of the products' tiles
    std::vector<const void*> mmq_src_;              // weights that needed a padded copy ...
    std::vector<void*> mmq_pad_;                    // ... and the copies
    void* wxq_ = nullptr;                           // a product's quantized rows
    int32_t* wids_ = nullptr;                       // the identity rows
    int32_t* wbounds_ = nullptr;
    int32_t wbounds_host_[2] = {0, 0};
    int32_t* hids_ = nullptr;                       // [H * T] the heads' rows, head by head
    int32_t* hbounds_ = nullptr;
    std::vector<int32_t> hids_host_, hbounds_host_;
    int hn_ = 0;                                    // the T they are for
    float *sx_ = nullptr, *snorm_ = nullptr, *sesum_ = nullptr, *srw_ = nullptr;   // the span's rows
    int32_t* srids_ = nullptr;                      // the span's picks
    int32_t* ssel_ = nullptr;                       // the span's selections, buffer by buffer
    float *scin_ = nullptr, *sbeta_ = nullptr;      // a cycle's input and gate over the span
    int32_t* h_sids_ = nullptr;
    int sel_cap_ = 0;
    // logits and sampling
    int n_vocab_ = 0;
    float* rows_ = nullptr;          // [kMaxWindow][n_vocab]
    int logit_rows_ = 0;
    int32_t* pick_ = nullptr;
    float* lp_ = nullptr;
    int32_t* lp_pick_ = nullptr;
    core::HeadDraws head_;            // the bias, and the draws on the last window\'s rows
    kernels::SamplerParams sampling_{};
    bool ran_ = false;
    // Window sizes a pass has run: their kernels are loaded, so a later one may queue layers behind the join word.
    // A launch that loads a kernel while the stream waits for the host never returns.
    uint32_t ran_sizes_ = 0;
};

std::unique_ptr<model::ModelSession> make_session(MlaDsaModel& model, std::string& err);

}  // namespace basalt::models::mladsa
