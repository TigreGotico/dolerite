// tests/models/gqamoe/logits.cpp - the logits a pack gives for token ids, for the comparison with llama.cpp.
//
//     gqamoe_logits PACK.basalt IDS.txt OUT.f32 MODE [--context N] [--expert-cache N] [--expert-ram N] [--expert-vram N] [--resident-gib G] [--ram-mib N] [--bus-share X] [--before OTHER.txt]
// (glm5next_logits is the same program.)
//
// MODE: `tokens` decodes one token a window and writes every position's row; `whole` reads the prompt in one read and
// writes the last row, then decodes the ids of --then (if given) one by one and writes their rows; `chunks` reads it in
// reads of 17 and 300 and writes the row after each; `ring` (1500 ids) fails when a resume over sliding cells a longer
// read overwrote is allowed; `rewind` reads it whole, reads its last 100 ids again (the row after them), then asks for a
// resume 900 positions back and prints the answer; `repeat` reads it whole 40 times and fails unless every read gives
// the same row. `--before` reads another prompt first.
//
// A read prints `read to N` at the end of each of its pieces.
//
// `--expert-ram` holds N experts a layer in RAM, so the rest are read from the file; `--expert-vram` at most N on
// the card; `--resident-gib` is --resident-budget-gib.
//
// `repeat` with 5 to 8 ids (one window of two blocks of experts) and an --expert-cache below the experts checks that the
// second block's CPU share does not overwrite host rows the card still sums for the first. It sees that race only when
// the card lags the host (a few ms of delay before each block's sum does it).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {

void require(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::exit(1);
}

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    require((bool) f, "cannot read " + path);
    std::vector<int32_t> ids;
    for (int32_t v; f >> v;) ids.push_back(v);
    return ids;
}

struct Run {
    model::ModelSession& s;
    int64_t n_vocab;
    std::FILE* out;

    void row() {
        std::vector<float> l((size_t) n_vocab);
        require(s.copy_logits(0, l.data()).ok(), "copy_logits");
        std::fwrite(l.data(), sizeof(float), l.size(), out);
    }
    void decode(const std::vector<int32_t>& ids, int64_t pos, bool write) {
        for (size_t i = 0; i < ids.size(); ++i) {
            model::DecodeRequest r;
            r.tokens = ids.data() + i;
            r.n_tokens = 1;
            r.pos = pos + (int64_t) i;
            const model::Result res = s.decode_window(r);
            require(res.ok(), "decode: " + res.message);
            if (write) row();
        }
    }
    void read(const std::vector<int32_t>& ids, int64_t pos, int n) {
        model::PrefillRequest r;
        r.tokens = ids.data() + pos;
        r.n_tokens = r.total_tokens = n;
        r.pos = pos;
        r.progress = [](int done) { std::printf("read to %d\n", done); };
        const model::Result res = s.prefill_chunk(r);
        require(res.ok(), "prefill: " + res.message);
        s.end_prompt();
    }
};

}  // namespace

int main(int argc, char** argv) {
    require(argc >= 5, "usage: gqamoe_logits PACK IDS OUT tokens|whole|chunks|ring|rewind|repeat [--context N] [--expert-cache N] [--ram-mib N] [--bus-share X] [--before F] [--then F]");
    const std::string pack_path = argv[1], mode = argv[4];
    int64_t context = 4096;
    int expert_cache = 0, expert_ram = -1, expert_vram = -1;
    double resident_gib = 0, bus_share = -1;
    std::string before, then;
    for (int i = 5; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--context") context = std::atoll(argv[i + 1]);
        else if (a == "--expert-cache") expert_cache = std::atoi(argv[i + 1]);
        else if (a == "--expert-ram") expert_ram = std::atoi(argv[i + 1]);
        else if (a == "--expert-vram") expert_vram = std::atoi(argv[i + 1]);
        else if (a == "--resident-gib") resident_gib = std::atof(argv[i + 1]);
        else if (a == "--bus-share") bus_share = std::atof(argv[i + 1]);
        else if (a == "--ram-mib") resident_gib = std::atof(argv[i + 1]) / 1024.0;
        else if (a == "--before") before = argv[i + 1];
        else if (a == "--then") then = argv[i + 1];
        else require(false, "unknown option " + a);
    }
    const std::vector<int32_t> ids = read_ids(argv[2]);
    core::ModelFile pack;
    std::string err;
    require(pack.open(pack_path, err) && pack.load_meta(err) && pack.register_gguf_view(err), "open pack: " + err);
    GgufFile meta(pack_path);
    models::register_builtin_models();
    const auto* adapter = model::adapter_for(meta, err);
    require(adapter != nullptr, err);
    model::LoadRequest request;
    request.paths = {pack_path};
    request.max_context = context;
    request.sessions = 1;
    request.expert_cache = expert_cache;
    request.diag_tier_ram = expert_ram;
    request.diag_tier_vram = expert_vram;
    request.resident_budget = (uint64_t) (resident_gib * 1073741824.0);
    request.diag_tier_frozen = expert_cache > 0;
    request.bus_share = bus_share;
    request.bus_share_given = bus_share >= 0;
    require(program::parse_gpu_mode("", request.gpus.mode, err), err);
    model::GpuCards::Card card;
    cudaDeviceProp props{};
    size_t free = 0, total = 0;
    require(cudaGetDeviceProperties(&props, 0) == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess, "no device");
    card.free = free;
    card.info.name = props.name;
    card.info.cc_major = props.major;
    card.info.cc_minor = props.minor;
    card.info.vram = total;
    card.label = "GPU 0";
    request.gpus.cards.push_back(card);
    model::Started started;
    const model::Result up = adapter->start(request, started);
    require(up.ok(), "start: " + up.message);
    for (auto& session : started.sessions) require(session->prepare().ok(), "prepare session");
    std::FILE* out = std::fopen(argv[3], "wb");
    require(out != nullptr, "cannot write");
    Run run{*started.sessions[0], started.model->desc().n_vocab, out};
    if (!before.empty()) {
        const std::vector<int32_t> other = read_ids(before);
        run.read(other, 0, (int) other.size());
        run.decode({other.front(), other.back()}, (int64_t) other.size(), false);
    }
    if (mode == "tokens") {
        run.decode(ids, 0, true);
    } else if (mode == "whole") {
        run.read(ids, 0, (int) ids.size());
        run.row();
        if (!then.empty()) run.decode(read_ids(then), (int64_t) ids.size(), true);
    } else if (mode == "chunks") {
        for (size_t at = 0, k = 0; at < ids.size(); ++k) {
            const int n = (int) std::min<size_t>(k % 2 ? 300 : 17, ids.size() - at);
            run.read(ids, (int64_t) at, n);
            run.row();
            at += (size_t) n;
        }
    } else if (mode == "repeat") {
        std::vector<std::vector<float>> seen;
        for (int i = 0; i < 40; ++i) {
            std::vector<float> l((size_t) run.n_vocab);
            run.read(ids, 0, (int) ids.size());
            require(run.s.copy_logits(0, l.data()).ok(), "copy_logits");
            if (std::find(seen.begin(), seen.end(), l) == seen.end()) seen.push_back(std::move(l));
        }
        std::fwrite(seen[0].data(), sizeof(float), seen[0].size(), out);
        require(seen.size() == 1, "40 reads of one prompt gave " + std::to_string(seen.size()) + " different rows");
    } else if (mode == "ring") {
        // a long read, a resume near its end, then a resume over cells the long read wrote again
        const int n = (int) ids.size();
        require(n == 1500, "ring wants 1500 ids and a window of 512");
        run.read(ids, 0, n);
        require(run.s.can_resume(n - 500, n - 490), "a resume 500 positions back is refused");
        run.read(ids, n - 500, 10);
        require(!run.s.can_resume(n - 900, n - 890), "a resume over cells the longer read wrote again is allowed");
    } else if (mode == "rewind") {
        const int n = (int) ids.size();
        require(n > 900, "rewind wants more than 900 ids");
        run.read(ids, 0, n);
        run.row();
        require(run.s.can_resume(n - 100, n), "a resume 100 positions back is refused");
        run.read(ids, n - 100, 100);
        run.row();
        std::printf("resume 900 back: %s\n", run.s.can_resume(n - 900, n) ? "allowed" : "refused");
    } else {
        require(false, "unknown mode " + mode);
    }
    std::fclose(out);
    std::printf("ok %zu\n", ids.size());
    return 0;
}
