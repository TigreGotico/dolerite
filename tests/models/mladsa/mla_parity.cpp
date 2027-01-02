// tests/models/mladsa/mla_parity.cpp - the mladsa kernels against double CPU references at Xing4.1's geometry (the loop's at GLM-5.4's): the latent
// cache write and the query split with their YaRN rotation, the per-head matrices, the attention over selected cells (and
// the same tokens one at a time, which must give the same bits), the indexer's norm and rotation, and a loop's gate, mix
// and window rows. Ends with each
// kernel's time per call.
#include "models/mladsa/kernels/mla.hpp"

#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include "basalt/platform/clock.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <random>
#include <vector>

using namespace basalt::models::mladsa;
namespace bk = basalt::kernels;

namespace {

int failures = 0;
std::mt19937 rng(7);

std::vector<float> rnd(size_t n, float scale = 1.f) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc((void**) &d, std::max<size_t>(h.size(), 1) * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-300));
    const bool ok = rel < tol && std::isfinite(rel);
    std::printf("%-44s rel %.2e  max abs %.2e  %s\n", what, rel, mx, ok ? "ok" : "FAIL");
    failures += !ok;
}

constexpr float kBase = 1e5f, kFactor = 32.f, kOrig = 32768.f;
// the kernels' angle is a float, as ggml's is: a few thousand radians keep 2.4e-4 rad
constexpr double kRopeTol = 1e-4;

Rope rope() {
    bk::RopeScaling rs;
    rs.type = bk::RopeScalingType::YaRN;
    rs.freq_base = kBase;
    rs.factor = kFactor;
    rs.orig_ctx = kOrig;
    rs.ext_factor = 1.0;
    rs.attn_factor = 1.0 / (1.0 + 0.1 * std::log(32.0));
    Rope r;
    r.freq_base = kBase;
    r.scaling = rs.kernel_args(kRope);
    return r;
}

// ggml's rope_yarn in double: the angle of pair `pair` at `pos`, the magnitude coming out at 1
double angle(int64_t pos, int pair) {
    const double extrap = (double) pos * std::pow((double) kBase, -2.0 * pair / kRope);
    const auto corr = [](double n_rot) {
        return std::floor(kRope * std::log(kOrig / (n_rot * 2 * std::numbers::pi)) / (2 * std::log((double) kBase)));
    };
    const double lo = std::max(0.0, corr(32.0));
    const double hi = std::min((double) kRope - 1, std::ceil(kRope * std::log(kOrig / (2 * std::numbers::pi)) / (2 * std::log((double) kBase))));
    const double y = (pair - lo) / std::max(0.001, hi - lo);
    const double mix = 1.0 - std::min(1.0, std::max(0.0, y));
    return extrap / kFactor * (1 - mix) + extrap * mix;
}

void rot(double a, double b, double th, double& x, double& y) {
    x = a * std::cos(th) - b * std::sin(th);
    y = a * std::sin(th) + b * std::cos(th);
}

std::vector<float> f16_row(const std::vector<float>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(__float2half(v[i]));
    return out;
}

void check_latent_write() {
    const int T = 8;
    const int64_t pos = 40000;
    const float eps = 1e-5f;
    auto x = rnd((size_t) T * kRowValues), w = rnd(kLatent, 0.3f);
    float *dx = dev(x), *dw = dev(w);
    std::vector<uint16_t> zero((size_t) (pos + T) * kRowValues);
    uint16_t* dc = dev(zero);
    latent_write(dx, dw, eps, rope(), dc, pos, T, nullptr);
    auto c = host(dc + (size_t) pos * kRowValues, (size_t) T * kRowValues);
    std::vector<float> got(c.size());
    for (size_t i = 0; i < c.size(); ++i) got[i] = __half2float(*reinterpret_cast<const __half*>(&c[i]));
    std::vector<double> ref(c.size());
    for (int t = 0; t < T; ++t) {
        const float* in = x.data() + (size_t) t * kRowValues;
        double sq = 0;
        for (int i = 0; i < kLatent; ++i) sq += (double) in[i] * in[i];
        const double inv = 1.0 / std::sqrt(sq / kLatent + eps);
        double* r = ref.data() + (size_t) t * kRowValues;
        for (int i = 0; i < kLatent; ++i) r[i] = in[i] * inv * w[i];
        for (int p = 0; p < kRope / 2; ++p)
            rot(in[kLatent + 2 * p], in[kLatent + 2 * p + 1], angle(pos + t, p), r[kLatent + 2 * p], r[kLatent + 2 * p + 1]);
    }
    report("latent_write (pos 40000)", got, ref, 5e-4);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dc);
}

void check_query_and_indexer() {
    const int T = 8, H = 128, nope = 128, Q = nope + kRope;
    const int64_t pos = 3000;
    auto q = rnd((size_t) T * H * Q);
    float *dq = dev(q), *dn = dev(std::vector<float>((size_t) T * H * nope)), *dr = dev(std::vector<float>((size_t) T * H * kRowValues));
    query_split(dq, dn, dr, nope, H, pos, T, rope(), nullptr);
    auto n = host(dn, (size_t) T * H * nope);
    auto r = host(dr, (size_t) T * H * kRowValues);
    std::vector<double> nref(n.size()), rref((size_t) T * H * kRope);
    std::vector<float> rgot(rref.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const size_t head = (size_t) t * H + h;
            for (int i = 0; i < nope; ++i) nref[head * nope + i] = q[head * Q + i];
            for (int p = 0; p < kRope / 2; ++p)
                rot(q[head * Q + nope + 2 * p], q[head * Q + nope + 2 * p + 1], angle(pos + t, p), rref[head * kRope + 2 * p],
                    rref[head * kRope + 2 * p + 1]);
            for (int i = 0; i < kRope; ++i) rgot[head * kRope + i] = r[head * kRowValues + kLatent + i];
        }
    report("query_split: nope dims", n, nref, 1e-7);
    report("query_split: rotated dims", rgot, rref, kRopeTol);

    const int heads = 64;
    auto x = rnd((size_t) T * heads * kIndexerDim), w = rnd(kIndexerDim, 0.3f), b = rnd(kIndexerDim, 0.1f);
    for (bool norm : {false, true}) {
        float *dx = dev(x), *dw = dev(w), *db = dev(b);
        const int per = norm ? 1 : heads, rows = T * per;
        indexer_rows(dx, norm ? dw : nullptr, norm ? db : nullptr, 1e-6f, rope(), pos, T, per, nullptr);
        auto got = host(dx, (size_t) rows * kIndexerDim);
        std::vector<double> ref(got.size());
        for (int row = 0; row < rows; ++row) {
            double* o = ref.data() + (size_t) row * kIndexerDim;
            const float* in = x.data() + (size_t) row * kIndexerDim;
            double mean = 0, var = 0;
            for (int i = 0; i < kIndexerDim; ++i) mean += in[i];
            mean /= kIndexerDim;
            for (int i = 0; i < kIndexerDim; ++i) var += (in[i] - mean) * (in[i] - mean);
            var /= kIndexerDim;
            for (int i = 0; i < kIndexerDim; ++i)
                o[i] = norm ? (in[i] - mean) / std::sqrt(var + 1e-6) * w[i] + b[i] : (double) in[i];
            for (int p = 0; p < kRope / 2; ++p) {
                const double a = o[p], c = o[p + kRope / 2];
                rot(a, c, angle(pos + row / per, p), o[p], o[p + kRope / 2]);
            }
        }
        report(norm ? "indexer_rows: keys (norm and rope)" : "indexer_rows: query heads (rope)", got, ref, kRopeTol);
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(db);
    }
    cudaFree(dq);
    cudaFree(dn);
    cudaFree(dr);
}

void check_heads_gemv() {
    const int H = 128;
    for (auto [N, K] : {std::pair<int, int>{512, 128}, {128, 512}}) {
        const int ldx = K + 32, ldy = N + 16;
        auto x = rnd((size_t) H * ldx), w = rnd((size_t) H * N * K, 0.1f);
        std::vector<uint16_t> wb(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            const __nv_bfloat16 v = __float2bfloat16(w[i]);
            std::memcpy(&wb[i], &v, 2);
        }
        for (bool bf : {false, true}) {
            float *dx = dev(x), *dy = dev(std::vector<float>((size_t) H * ldy));
            float* dw = bf ? nullptr : dev(w);
            uint16_t* dwb = bf ? dev(wb) : nullptr;
            if (bf) heads_gemv(dx, ldx, dwb, dy, ldy, N, K, H, 1, nullptr);
            else heads_gemv(dx, ldx, dw, dy, ldy, N, K, H, 1, nullptr);
            auto all = host(dy, (size_t) H * ldy);
            std::vector<float> got((size_t) H * N);
            std::vector<double> ref(got.size());
            for (int h = 0; h < H; ++h)
                for (int n = 0; n < N; ++n) {
                    got[(size_t) h * N + n] = all[(size_t) h * ldy + n];
                    double acc = 0;
                    for (int k = 0; k < K; ++k) {
                        const size_t i = ((size_t) h * N + n) * K + k;
                        double wv = w[i];
                        if (bf) {
                            __nv_bfloat16 v;
                            std::memcpy(static_cast<void*>(&v), &wb[i], 2);
                            wv = __bfloat162float(v);
                        }
                        acc += wv * x[(size_t) h * ldx + k];
                    }
                    ref[(size_t) h * N + n] = acc;
                }
            char what[64];
            std::snprintf(what, sizeof what, "heads_gemv %d x %d %s", N, K, bf ? "bf16" : "fp32");
            report(what, got, ref, 2e-6);
            cudaFree(dx);
            cudaFree(dy);
            cudaFree(dw);
            cudaFree(dwb);
        }
    }
}

void check_attend() {
    const int T = 4, H = 128, n_sel = 200, cells = 300;
    const float scale = 0.13f;
    auto q = rnd((size_t) T * H * kRowValues, 0.4f);
    auto kv = f16_row(rnd((size_t) cells * kRowValues, 0.4f));
    std::vector<uint16_t> cache(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
        const __half v = __float2half(kv[i]);
        std::memcpy(&cache[i], &v, 2);
    }
    std::vector<int32_t> ids((size_t) T * n_sel, -1);
    for (int t = 0; t < T; ++t) {   // token t has 70 + 37 t selected cells, scattered, the rest padding
        std::vector<int32_t> all(cells);
        for (int i = 0; i < cells; ++i) all[(size_t) i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        for (int j = 0; j < 70 + 37 * t; ++j) ids[(size_t) t * n_sel + j] = all[(size_t) j];
    }
    float *dq = dev(q), *out = dev(std::vector<float>((size_t) T * H * kLatent)),
          *work = dev(std::vector<float>(attend_work_floats(T, H, n_sel)));
    uint16_t* dc = dev(cache);
    int32_t* di = dev(ids);
    attend(dq, dc, di, out, scale, T, H, n_sel, work, nullptr);
    auto got = host(out, (size_t) T * H * kLatent);
    std::vector<double> ref(got.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const float* qr = q.data() + ((size_t) t * H + h) * kRowValues;
            std::vector<double> s;
            std::vector<int> id;
            double mx = -1e300;
            for (int j = 0; j < n_sel; ++j) {
                const int c = ids[(size_t) t * n_sel + j];
                if (c < 0) continue;
                double d = 0;
                for (int i = 0; i < kRowValues; ++i) d += (double) qr[i] * kv[(size_t) c * kRowValues + i];
                s.push_back(d * scale);
                id.push_back(c);
                mx = std::max(mx, s.back());
            }
            double den = 0;
            double* o = ref.data() + ((size_t) t * H + h) * kLatent;
            for (size_t j = 0; j < s.size(); ++j) {
                const double p = std::exp(s[j] - mx);
                den += p;
                for (int i = 0; i < kLatent; ++i) o[i] += p * kv[(size_t) id[j] * kRowValues + i];
            }
            for (int i = 0; i < kLatent; ++i) o[i] /= den;
        }
    report("attend 4 tokens x 128 heads, 200 cells", got, ref, 1e-4);
    // one token at a time: the same bits
    std::vector<float> one(got.size());
    for (int t = 0; t < T; ++t) {
        attend(dq + (size_t) t * H * kRowValues, dc, di + (size_t) t * n_sel, out, scale, 1, H, n_sel, work, nullptr);
        auto r = host(out, (size_t) H * kLatent);
        std::copy(r.begin(), r.end(), one.begin() + (size_t) t * H * kLatent);
    }
    const bool same = one == got;
    std::printf("%-44s %s\n", "attend: one token at a time, same bits", same ? "ok" : "FAIL");
    failures += !same;
    cudaFree(dq);
    cudaFree(out);
    cudaFree(work);
    cudaFree(dc);
    cudaFree(di);
}

// The prompt's attention against the double reference and the window's kernel: tiles of cells with masked ones in the
// middle (a second cycle's rows), more than one block of heads with the last part full, magnitudes that make the softmax
// rescale between tiles, and a row that keeps its bits whatever rows are beside it.
void check_attend_prompt(int H) {
    const int T = 5, n_sel = 300, cells = 500;
    const float scale = 0.13f;
    auto q = rnd((size_t) T * H * kRowValues, 0.4f);
    auto kv = f16_row(rnd((size_t) cells * kRowValues, 0.4f));
    // late cells score higher, so that the running maximum moves between tiles
    for (int c = 0; c < cells; ++c)
        for (int i = 0; i < kRowValues; ++i) kv[(size_t) c * kRowValues + i] += (float) c / cells * q[(size_t) i];
    kv = f16_row(kv);
    std::vector<uint16_t> cache(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
        const __half v = __float2half(kv[i]);
        std::memcpy(&cache[i], &v, 2);
    }
    std::vector<int32_t> ids((size_t) T * n_sel, -1);
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> all(cells);
        for (int i = 0; i < cells; ++i) all[(size_t) i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + 70 + 50 * t);
        for (int j = 0; j < 70 + 50 * t; ++j) ids[(size_t) t * n_sel + j + (j >= 40 ? 10 : 0)] = all[(size_t) j];
    }
    float *dq = dev(q), *out = dev(std::vector<float>((size_t) T * H * kLatent)),
          *work = dev(std::vector<float>(attend_work_floats(T, H, n_sel)));
    uint16_t* dc = dev(cache);
    int32_t* di = dev(ids);
    attend_prompt(dq, dc, di, out, scale, T, H, n_sel, nullptr);
    auto got = host(out, (size_t) T * H * kLatent);
    std::vector<double> ref(got.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const float* qr = q.data() + ((size_t) t * H + h) * kRowValues;
            std::vector<double> sc;
            std::vector<int> id;
            double mx = -1e300;
            for (int j = 0; j < n_sel; ++j) {
                const int c = ids[(size_t) t * n_sel + j];
                if (c < 0) continue;
                double d = 0;
                for (int i = 0; i < kRowValues; ++i) d += (double) qr[i] * kv[(size_t) c * kRowValues + i];
                sc.push_back(d * scale);
                id.push_back(c);
                mx = std::max(mx, sc.back());
            }
            double den = 0;
            double* o = ref.data() + ((size_t) t * H + h) * kLatent;
            for (size_t j = 0; j < sc.size(); ++j) {
                const double p = std::exp(sc[j] - mx);
                den += p;
                for (int i = 0; i < kLatent; ++i) o[i] += p * kv[(size_t) id[j] * kRowValues + i];
            }
            for (int i = 0; i < kLatent; ++i) o[i] /= den;
        }
    char what[80];
    // the scaled query and the probabilities are fp16: 2e-3 relative
    std::snprintf(what, sizeof what, "attend_prompt %d tokens x %d heads", T, H);
    report(what, got, ref, 2e-3);
    attend(dq, dc, di, out, scale, T, H, n_sel, work, nullptr);
    auto chunked = host(out, (size_t) T * H * kLatent);
    std::snprintf(what, sizeof what, "attend_prompt %d heads against attend", H);
    report(what, got, std::vector<double>(chunked.begin(), chunked.end()), 2e-3);
    attend_prompt(dq + (size_t) 3 * H * kRowValues, dc, di + (size_t) 3 * n_sel, out, scale, 1, H, n_sel, nullptr);
    auto one = host(out, (size_t) H * kLatent);
    const bool same = std::equal(one.begin(), one.end(), got.begin() + (size_t) 3 * H * kLatent);
    std::printf("%-44s %s\n", "attend_prompt: a row alone, same bits", same ? "ok" : "FAIL");
    failures += !same;
    cudaFree(dq);
    cudaFree(out);
    cudaFree(work);
    cudaFree(dc);
    cudaFree(di);
}

void check_loop() {
    // a rope without scaling in consecutive pairs, as GLM-5.4's indexer
    const int T = 3, heads = 32;
    const int64_t pos = 900;
    Rope r;
    r.freq_base = 8e6f;
    r.idx_pairs = true;
    auto x = rnd((size_t) T * heads * kIndexerDim);
    float* dx = dev(x);
    indexer_rows(dx, nullptr, nullptr, 0.f, r, pos, T, heads, nullptr);
    auto got = host(dx, x.size());
    std::vector<double> ref(x.begin(), x.end());
    for (int row = 0; row < T * heads; ++row)
        for (int p = 0; p < kRope / 2; ++p) {
            const size_t i = (size_t) row * kIndexerDim + 2 * p;
            const double th = (double) (pos + row / heads) * std::pow(8e6, -2.0 * p / kRope);
            rot(x[i], x[i + 1], th, ref[i], ref[i + 1]);
        }
    report("indexer_rows: consecutive pairs, no scaling", got, ref, kRopeTol);
    cudaFree(dx);

    const int rows = 5, E = 6144;
    auto in = rnd((size_t) rows * E), out = rnd((size_t) rows * E), w = rnd((size_t) E, 0.02f), b = rnd(1);
    std::vector<uint16_t> wb(w.size());
    std::vector<float> wf(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        const __nv_bfloat16 v = __float2bfloat16(w[i]);
        std::memcpy(&wb[i], &v, 2);
        wf[i] = __bfloat162float(v);
    }
    float *din = dev(in), *dout = dev(out), *dw = dev(w), *db = dev(b), *beta = dev(std::vector<float>(rows));
    uint16_t* dwb = dev(wb);
    for (bool bf : {false, true}) {
        if (bf) loop_beta(din, dwb, db, beta, rows, E, nullptr);
        else loop_beta(din, dw, db, beta, rows, E, nullptr);
        auto g = host(beta, (size_t) rows);
        std::vector<double> bref(rows);
        for (int t = 0; t < rows; ++t) {
            double sq = 0, dot = 0;
            for (int i = 0; i < E; ++i) {
                const double v = in[(size_t) t * E + i];
                sq += v * v;
                dot += v * (bf ? wf[(size_t) i] : w[(size_t) i]);
            }
            bref[(size_t) t] = 1.0 / (1.0 + std::exp(-(dot / std::sqrt(sq / E + 1.19209290e-7) + b[0])));
        }
        report(bf ? "loop_beta bf16" : "loop_beta fp32", g, bref, 1e-6);
    }
    loop_mix(dout, din, beta, rows, E, nullptr);
    auto mixed = host(dout, out.size());
    auto g = host(beta, (size_t) rows);
    std::vector<double> mref(out.size());
    for (size_t i = 0; i < out.size(); ++i) mref[i] = in[i] + ((double) out[i] - in[i]) * g[i / E];
    report("loop_mix", mixed, mref, 1e-6);

    const int n_sel = 300, window = 128;
    const int64_t offset = 5000000, p0 = 100;
    std::vector<int32_t> ids((size_t) 2 * n_sel, -1);
    for (int i = 0; i < 90; ++i) ids[(size_t) i] = ids[(size_t) n_sel + i] = i;
    int32_t *di = dev(ids), *dj = dev(std::vector<int32_t>((size_t) 2 * (n_sel + window), 7));
    window_ids(di, dj, n_sel, window, offset, p0, 2, nullptr);
    auto j = host(dj, (size_t) 2 * (n_sel + window));
    bool same = true;
    for (int t = 0; t < 2; ++t)
        for (int i = 0; i < n_sel + window; ++i) {
            const int64_t q = p0 + t - (i - n_sel);
            const int32_t want = i < n_sel ? ids[(size_t) t * n_sel + i] : q < 0 ? -1 : (int32_t) (offset + q);
            same &= j[(size_t) t * (n_sel + window) + i] == want;
        }
    std::printf("%-44s %s\n", "window_ids, window past position 0", same ? "ok" : "FAIL");
    failures += !same;
    for (float* q : {din, dout, dw, db, beta}) cudaFree(q);
    cudaFree(dwb);
    cudaFree(di);
    cudaFree(dj);
}

template <class F>
void bench(const char* what, F f) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) f();
    cudaDeviceSynchronize();
    std::printf("BENCH %-38s %9.1f us\n", what, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
}

void benches() {
    const int H = 128, n_sel = kMaxSelected, cells = 32768, nope = 128;
    std::vector<int32_t> ids((size_t) 8 * n_sel);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) ((i * 13) % cells);
    float *q = dev(rnd((size_t) 8 * H * kRowValues, 0.4f)), *out = dev(std::vector<float>((size_t) 8 * H * kLatent)),
          *work = dev(std::vector<float>(attend_work_floats(8, H, n_sel))), *wk = dev(rnd((size_t) H * kLatent * nope, 0.1f)),
          *x = dev(rnd((size_t) 8 * H * (nope + kRope))), *rows = dev(std::vector<float>((size_t) 8 * H * kRowValues));
    uint16_t* cache = dev(std::vector<uint16_t>((size_t) cells * kRowValues, 0x3c00));
    int32_t* di = dev(ids);
    for (int T : {1, 8}) {
        char what[64];
        std::snprintf(what, sizeof what, "attend %d tokens x 2048 cells", T);
        bench(what, [&] { attend(q, cache, di, out, 0.13f, T, H, n_sel, work, nullptr); });
        std::snprintf(what, sizeof what, "attend_prompt %d tokens x 2048 cells", T);
        bench(what, [&] { attend_prompt(q, cache, di, out, 0.13f, T, H, n_sel, nullptr); });
    }
    {
        float *qs = dev(rnd((size_t) 256 * H * kRowValues, 0.4f)), *os = dev(std::vector<float>((size_t) 256 * H * kLatent)),
              *ws = dev(std::vector<float>(attend_work_floats(32, H, n_sel)));
        std::vector<int32_t> many((size_t) 256 * n_sel);
        for (size_t i = 0; i < many.size(); ++i) many[i] = (int32_t) ((i * 13) % cells);
        int32_t* dm = dev(many);
        bench("attend 32 tokens x 2048 cells", [&] { attend(qs, cache, dm, os, 0.13f, 32, H, n_sel, ws, nullptr); });
        bench("attend_prompt 256 tokens x 2048 cells", [&] { attend_prompt(qs, cache, dm, os, 0.13f, 256, H, n_sel, nullptr); });
        for (float* p : {qs, os, ws}) cudaFree(p);
        cudaFree(dm);
    }
    for (auto [n_in, n_out] : {std::pair<int, int>{128, 512}, {512, 128}}) {
        const size_t bytes = bk::native_mmvq_weight_bytes(8, n_in, (size_t) n_out * H);
        uint8_t *wq = dev(std::vector<uint8_t>(bytes, 1)), *xq = dev(std::vector<uint8_t>(bk::native_q8_1_bytes(n_in, H), 1));
        char what[64];
        std::snprintf(what, sizeof what, "q8_0 heads %d x %d", n_in, n_out);
        cudaStream_t stream = nullptr;
        cudaStreamCreate(&stream);
        bench(what, [&] { bk::native_q8_0_mmvq_heads(wq, xq, out, n_in, n_out, H, stream); });
        cudaStreamDestroy(stream);
        cudaFree(wq);
        cudaFree(xq);
    }
    bench("heads_gemv 512 x 128, fp32", [&] { heads_gemv(x, nope, wk, rows, kRowValues, kLatent, nope, H, 1, nullptr); });
    bench("query_split 8 tokens", [&] { query_split(x, out, rows, nope, H, 100, 8, rope(), nullptr); });
    bench("latent_write 8 tokens", [&] { latent_write(x, wk, 1e-5f, rope(), cache, 100, 8, nullptr); });
}

}  // namespace

int main() {
    check_latent_write();
    check_query_and_indexer();
    check_heads_gemv();
    check_attend();
    // H % 32 != 0: the last block's upper heads are masked
    check_attend_prompt(128);
    check_attend_prompt(72);
    check_loop();
    benches();
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
