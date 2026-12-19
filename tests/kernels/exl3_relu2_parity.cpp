// tests/kernels/exl3_relu2_parity.cpp - NemoChonk's non-gated relu^2 EXL3 experts (exl3_moe_relu2_batch) against
// the format's decoder in double precision.
//
//     build/exl3_relu2_parity                      synthetic random blobs at the NemoChonk geometry (768 x 4096)
//     build/exl3_relu2_parity --blob blob.bin      one real blob extracted from the converted pack
//
// The reference: w = diag(suh) H inner H diag(svh) per matrix in double (exl3_dequant_inner), uv = w1 x, the
// activation c = bf16(clamp * tanh(uv / clamp)), h = max(c, 0)^2, y = w2 h, out = sum_e weight_e y_e.  Checks:
// (a) batch output within tolerance of the reference, every count 1 .. 10;
// (b) an expert's contribution does not depend on the batch's other members.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;

namespace {

constexpr int NE = 768;    // the NemoChonk latent width (expert input)
constexpr int NF = 4096;   // the expert feed-forward width
constexpr int kType = 166; // 160 + 2 K at K = 3
constexpr float kClamp = 16.0f;

#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

void put_f16(uint8_t* p, float v) {
    const uint16_t b = k::f16_from_f32(v);
    std::memcpy(p, &b, 2);
}
double get_f16(const uint8_t* p, int i) {
    uint16_t b;
    std::memcpy(&b, p + 2 * i, 2);
    return (double) k::f32_from_f16(b);
}

void hadamard_d(double* v, int n) {
    for (int b0 = 0; b0 < n; b0 += 128) {
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = v[b0 + j], c = v[b0 + j + len];
                    v[b0 + j] = a + c;
                    v[b0 + j + len] = a - c;
                }
        for (int i = 0; i < 128; ++i) v[b0 + i] /= std::sqrt(128.0);
    }
}

// y = (H (inner (H (suh * x)))) * svh in double; inner is [n_out][n_in]
void matrix_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out,
              const double* x, double* y) {
    std::vector<double> xr((size_t) n_in);
    for (int i = 0; i < n_in; ++i) xr[(size_t) i] = x[i] * get_f16(suh, i);
    hadamard_d(xr.data(), n_in);
    for (int r = 0; r < n_out; ++r) {
        double s = 0;
        const float* w = inner.data() + (size_t) r * n_in;
        for (int i = 0; i < n_in; ++i) s += (double) w[i] * xr[(size_t) i];
        y[r] = s;
    }
    hadamard_d(y, n_out);
    for (int r = 0; r < n_out; ++r) y[r] *= get_f16(svh, r);
}

// the fp32 -> bf16 rounding of the production kernels, round to nearest even on the high half
float bf16_round(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1;
    u += 0x7fff + lsb;
    u &= 0xffff0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

struct BlobGeo {
    size_t trellis, vec_off, bytes;
};
BlobGeo geo() {
    const size_t trellis = cpu::exl3_matrix_bytes(kType, NE, NF);
    return {trellis, 2 * trellis + 256, 2 * trellis + 256 + 4 * (size_t) (NE + NF)};
}

// a random non-gated blob: any bit stream is a valid trellis; the vectors signed, suh small and svh near 1
void random_blob(uint8_t* blob, std::mt19937& rng) {
    const BlobGeo g = geo();
    for (size_t i = 0; i < 2 * g.trellis; ++i) blob[i] = (uint8_t) rng();
    std::memset(blob + 2 * g.trellis, 0, g.vec_off - 2 * g.trellis);
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    uint8_t* v = blob + g.vec_off;
    const int n[4] = {NE, NF, NF, NE};
    for (int m = 0; m < 4; ++m)
        for (int i = 0; i < n[m]; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
}

// the reference expert in double: dequantized inners, applied as the non-gated relu^2 pipeline
void reference_one(const uint8_t* blob, const double* x, double* y) {
    const BlobGeo g = geo();
    std::vector<float> w1((size_t) NE * NF), w2((size_t) NE * NF);
    cpu::exl3_dequant_inner(kType, blob, NE, NF, w1.data());
    cpu::exl3_dequant_inner(kType, blob + g.trellis, NF, NE, w2.data());
    const uint8_t* vec = blob + g.vec_off;
    const uint8_t* suh1 = vec;
    const uint8_t* svh1 = vec + 2 * NE;
    const uint8_t* suh2 = vec + 2 * (NE + NF);
    const uint8_t* svh2 = vec + 2 * (NE + 2 * NF);
    std::vector<double> uv((size_t) NF), hh((size_t) NF);
    matrix_d(w1, suh1, svh1, NE, NF, x, uv.data());
    for (int r = 0; r < NF; ++r) {
        const float c = bf16_round(kClamp * tanhf((float) uv[(size_t) r] / kClamp));
        hh[(size_t) r] = c > 0.0f ? (double) c * c : 0.0;
    }
    matrix_d(w2, suh2, svh2, NF, NE, hh.data(), y);
}

struct Err {
    double max_abs = 0, rel = 0, max_rel = 0;
    size_t nonfinite = 0;
};
Err err_of(const std::vector<float>& a, const std::vector<double>& b) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) d += std::fabs(b[i]);
    const double floor_ = 0.05 * d / (double) b.size() + 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) { ++e.nonfinite; continue; }
        const double x = std::fabs((double) a[i] - b[i]);
        e.max_abs = std::max(e.max_abs, x);
        e.max_rel = std::max(e.max_rel, x / std::max(std::fabs(b[i]), floor_));
        n += x;
    }
    e.rel = n / (d + 1e-30);
    return e;
}

// The tolerances accommodate the activation's intrinsic boundary noise: c is rounded to bf16 (a load-bearing part
// of the model, exactly as the q8_1 production path computes it), so a uv value within pipeline noise of a rounding
// boundary flips c by one full bf16 step (2^-7 at unit magnitude, then squared).  Any correct implementation pair
// disagrees there; expert 2 of the synthetic set carries two such elements.  Structural faults (offsets, transforms,
// indexing) are orders of magnitude larger than this floor.
int fails = 0;
void report(const char* what, const Err& e, double rel_tol = 5e-4, double max_rel_tol = 1e-2) {
    const bool ok = e.nonfinite == 0 && e.rel < rel_tol && e.max_rel < max_rel_tol;
    if (!ok) ++fails;
    std::printf("  %-34s max_abs %.3g rel %.3g max_rel %.3g%s%s\n", what, e.max_abs, e.rel, e.max_rel,
                e.nonfinite ? " NONFINITE" : "", ok ? "" : "  <-- FAIL");
}

// one batch over device blobs, x the fp32 latent row; returns expert_sum
std::vector<float> gpu_batch(const std::vector<std::vector<uint8_t>>& blobs, const std::vector<float>& weights,
                             int count, const std::vector<float>& x, size_t scratch_bytes) {
    const BlobGeo g = geo();
    k::Relu2ExpertBatch batch{};
    std::vector<uint8_t*> dev((size_t) count);
    for (int i = 0; i < count; ++i) {
        CK(cudaMalloc(&dev[(size_t) i], g.bytes));
        CK(cudaMemcpy(dev[(size_t) i], blobs[(size_t) i].data(), g.bytes, cudaMemcpyHostToDevice));
        batch.ptr[i] = dev[(size_t) i];
        batch.weight[i] = weights[(size_t) i];
    }
    batch.count = count;
    float* dx = nullptr;
    float* dsum = nullptr;
    void* dsc = nullptr;
    CK(cudaMalloc(&dx, NE * 4));
    CK(cudaMalloc(&dsum, NE * 4));
    CK(cudaMalloc(&dsc, scratch_bytes));
    CK(cudaMemcpy(dx, x.data(), NE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dsum, 0, NE * 4));
    const bool ok = k::exl3_moe_relu2_batch(kType, g.bytes, batch, dx, dsc, dsum, NE, NF, kClamp, nullptr);
    if (!ok) {
        std::fprintf(stderr, "exl3_moe_relu2_batch returned false\n");
        std::exit(1);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> out((size_t) NE);
    CK(cudaMemcpy(out.data(), dsum, NE * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) CK(cudaFree(dev[(size_t) i]));
    CK(cudaFree(dx));
    CK(cudaFree(dsum));
    CK(cudaFree(dsc));
    return out;
}


// one grouped launch over device blobs: groups of rows, row r reading token tok[r] of xs and expert blob of its
// group; returns the unweighted y rows
std::vector<float> gpu_grouped(const std::vector<std::vector<uint8_t>>& blobs, const std::vector<int>& group_of_row,
                               const std::vector<int>& tok, const std::vector<std::vector<float>>& xs,
                               size_t scratch_bytes) {
    const BlobGeo g = geo();
    const int rows = (int) group_of_row.size();
    int ng = 0;
    for (int gr : group_of_row) ng = std::max(ng, gr + 1);
    std::vector<int> start((size_t) ng + 1, 0);
    for (int r = 0; r < rows; ++r) start[(size_t) group_of_row[(size_t) r] + 1]++;
    for (int i = 1; i <= ng; ++i) start[(size_t) i] += start[(size_t) i - 1];

    std::vector<uint8_t*> dev((size_t) ng);
    std::vector<unsigned long long> hptr((size_t) ng);
    for (int i = 0; i < ng; ++i) {
        CK(cudaMalloc(&dev[(size_t) i], g.bytes));
        CK(cudaMemcpy(dev[(size_t) i], blobs[(size_t) i].data(), g.bytes, cudaMemcpyHostToDevice));
        hptr[(size_t) i] = (unsigned long long) dev[(size_t) i];
    }
    const int ntok = (int) xs.size();
    float* dx = nullptr;
    CK(cudaMalloc(&dx, (size_t) ntok * NE * 4));
    for (int t = 0; t < ntok; ++t)
        CK(cudaMemcpy(dx + (size_t) t * NE, xs[(size_t) t].data(), NE * 4, cudaMemcpyHostToDevice));

    unsigned long long* dptr = nullptr;
    int32_t* dstart = nullptr;
    int32_t* dng = nullptr;
    int32_t* dtok = nullptr;
    float* dy = nullptr;
    void* dsc = nullptr;
    CK(cudaMalloc(&dptr, (size_t) ng * 8));
    CK(cudaMalloc(&dstart, (size_t) (ng + 1) * 4));
    CK(cudaMalloc(&dng, 4));
    CK(cudaMalloc(&dtok, (size_t) rows * 4));
    CK(cudaMalloc(&dy, (size_t) rows * NE * 4));
    CK(cudaMalloc(&dsc, scratch_bytes));
    CK(cudaMemcpy(dptr, hptr.data(), (size_t) ng * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dstart, start.data(), (size_t) (ng + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtok, tok.data(), (size_t) rows * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dy, 0, (size_t) rows * NE * 4));
    const bool ok = k::exl3_moe_relu2_grouped(kType, g.bytes, dptr, dstart, dng, dtok, rows, dx, dsc, dy, NE, NF,
                                              kClamp, nullptr);
    if (!ok) {
        std::fprintf(stderr, "exl3_moe_relu2_grouped returned false\n");
        std::exit(1);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> out((size_t) rows * NE);
    CK(cudaMemcpy(out.data(), dy, (size_t) rows * NE * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < ng; ++i) CK(cudaFree(dev[(size_t) i]));
    CK(cudaFree(dx));
    CK(cudaFree(dptr));
    CK(cudaFree(dstart));
    CK(cudaFree(dng));
    CK(cudaFree(dtok));
    CK(cudaFree(dy));
    CK(cudaFree(dsc));
    return out;
}


// the CPU pool's exact single-threaded pipeline (cpu_moe.cpp drain sequence): prep with w1.suh, rows of w1,
// finish + relu^2 + prep with w2.suh, rows of w2, finish, into y — the numerics the hybrid path will produce
void cpu_pipeline_one(const uint8_t* blob, const float* x, float* y) {
    const BlobGeo g = geo();
    const cpu::Exl3Isa isa = cpu::exl3_isa_ok(cpu::Exl3Isa::avx512)   ? cpu::Exl3Isa::avx512
                             : cpu::exl3_isa_ok(cpu::Exl3Isa::avx2) ? cpu::Exl3Isa::avx2
                                                                    : cpu::Exl3Isa::scalar;
    const uint8_t* vec = blob + g.vec_off;
    cpu::Exl3Act a1{}, a2{};
    std::vector<float> uv((size_t) NF);
    cpu::exl3_prep(isa, x, vec, NE, a1);
    {
        const cpu::Exl3Act* ap[1] = {&a1};
        float* outp[1] = {uv.data()};
        cpu::exl3_rows(isa, kType, blob, NE, ap, 1, outp, 0, NF);
    }
    cpu::exl3_finish(isa, uv.data(), vec + 2 * NE, 0, NF);
    for (int i = 0; i < NF; ++i) {
        const float v = uv[(size_t) i];
        if (v <= 0.0f) uv[(size_t) i] = 0.0f;
        else {
            const float c = bf16_round(kClamp * tanhf(v / kClamp));
            uv[(size_t) i] = c * c;
        }
    }
    cpu::exl3_prep(isa, uv.data(), vec + 2 * (NE + NF), NF, a2);
    std::vector<float> yy((size_t) NE);
    {
        const cpu::Exl3Act* ap[1] = {&a2};
        float* outp[1] = {yy.data()};
        cpu::exl3_rows(isa, kType, blob + g.trellis, NF, ap, 1, outp, 0, NE);
    }
    cpu::exl3_finish(isa, yy.data(), vec + 2 * (NE + NF) + 2 * NF, 0, NE);
    for (int i = 0; i < NE; ++i) y[i] = yy[(size_t) i];
}

}  // namespace


// one gb launch over device blobs: the verify shape — (token, expert) pairs grouped by expert, the output
// weight-accumulated into T token rows.  experts list the blob index per group slot (repetition allowed: it exercises
// the >32-expert plan loop); grp_tok[g] the token indices of group g.
std::vector<float> gpu_gb(const std::vector<std::vector<uint8_t>>& blobs, const std::vector<int>& experts,
                          const std::vector<std::vector<int>>& grp_tok,
                          const std::vector<std::vector<float>>& grp_w, const std::vector<std::vector<float>>& xs,
                          size_t scratch_bytes) {
    const BlobGeo g = geo();
    const int T = (int) xs.size();
    k::Relu2ExpertGroupBatch batch{};
    const int ng = (int) experts.size();
    std::vector<uint8_t*> dev((size_t) ng);
    int gp = 0;
    for (int gi = 0; gi < ng; ++gi) {
        CK(cudaMalloc(&dev[(size_t) gi], g.bytes));
        CK(cudaMemcpy(dev[(size_t) gi], blobs[(size_t) experts[(size_t) gi]].data(), g.bytes, cudaMemcpyHostToDevice));
        batch.ptr[gi] = dev[(size_t) gi];
        batch.start[gi] = (uint8_t) gp;
        for (size_t u = 0; u < grp_tok[(size_t) gi].size(); ++u) {
            batch.tok[gp] = (uint8_t) grp_tok[(size_t) gi][u];
            batch.weight[gp] = grp_w[(size_t) gi][u];
            ++gp;
        }
    }
    batch.start[ng] = (uint8_t) gp;
    batch.n_experts = ng;
    float* dx = nullptr;
    float* dsum = nullptr;
    void* dsc = nullptr;
    CK(cudaMalloc(&dx, (size_t) T * NE * 4));
    CK(cudaMalloc(&dsum, (size_t) T * NE * 4));
    CK(cudaMalloc(&dsc, scratch_bytes));
    std::vector<float> xflat((size_t) T * NE);
    for (int t = 0; t < T; ++t)
        std::copy(xs[(size_t) t].begin(), xs[(size_t) t].end(), xflat.begin() + (size_t) t * NE);
    CK(cudaMemcpy(dx, xflat.data(), (size_t) T * NE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dsum, 0, (size_t) T * NE * 4));
    const bool ok = k::exl3_moe_relu2_gb(kType, g.bytes, batch, dx, dsc, dsum, NE, NF, kClamp, nullptr);
    if (!ok) {
        std::fprintf(stderr, "exl3_moe_relu2_gb returned false\n");
        std::exit(1);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> out((size_t) T * NE);
    CK(cudaMemcpy(out.data(), dsum, (size_t) T * NE * 4, cudaMemcpyDeviceToHost));
    for (int gi = 0; gi < ng; ++gi) CK(cudaFree(dev[(size_t) gi]));
    CK(cudaFree(dx));
    CK(cudaFree(dsum));
    CK(cudaFree(dsc));
    return out;
}

int main(int argc, char** argv) {
    const BlobGeo g = geo();
    std::printf("exl3_relu2_parity: trellis %zu vec_off %zu blob %zu\n", g.trellis, g.vec_off, g.bytes);
    if (g.bytes != 2379008) {
        std::printf("blob size mismatch with nemochonk-exl3-nongated-v1 (2,379,008)\n");
        return 1;
    }
    std::mt19937 rng(20261217);

    // inputs as hidden states have them: random normal plus a dominant component
    std::vector<float> xf((size_t) NE);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : xf) v = nd(rng);
    xf[700] = 60.f;
    std::vector<double> x(xf.begin(), xf.end());

    std::vector<std::vector<uint8_t>> blobs(10, std::vector<uint8_t>(g.bytes));
    bool real = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--blob" && i + 1 < argc) {
            const char* path = argv[++i];
            FILE* f = std::fopen(path, "rb");
            if (f == nullptr) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
            for (int m = 0; m < 10; ++m) {
                if (std::fseek(f, 0, SEEK_SET) != 0 || std::fread(blobs[(size_t) m].data(), 1, g.bytes, f) != g.bytes) {
                    std::fprintf(stderr, "short read\n");
                    return 1;
                }
            }
            std::fclose(f);
            real = true;
            std::printf("real blob mode: %s\n", path);
        }
    }
    if (!real)
        for (int m = 0; m < 10; ++m) random_blob(blobs[(size_t) m].data(), rng);

    // weights as the router emits them
    std::vector<float> weights(10);
    std::uniform_real_distribution<float> wd(0.02f, 0.2f);
    for (auto& v : weights) v = wd(rng);

    const size_t scratch_bytes = k::exl3_relu2_scratch_bytes(10, NE, NF);

    // (a) every batch count
    for (int count = 1; count <= 10; ++count) {
        std::vector<double> ref((size_t) NE, 0.0);
        for (int m = 0; m < count; ++m) {
            std::vector<double> y((size_t) NE);
            reference_one(blobs[(size_t) m].data(), x.data(), y.data());
            for (int i = 0; i < NE; ++i) ref[(size_t) i] += (double) weights[(size_t) m] * y[(size_t) i];
        }
        const std::vector<float> out = gpu_batch(blobs, weights, count, xf, scratch_bytes);
        char what[64];
        std::snprintf(what, sizeof what, "count %d", count);
        report(what, err_of(out, ref));
    }

    // (b) position independence: expert 3 with weight 1 inside the full batch vs its reference alone
    {
        std::vector<float> w3solo(10, 0.0f);
        w3solo[3] = 1.0f;
        std::vector<double> y3((size_t) NE);
        reference_one(blobs[3].data(), x.data(), y3.data());
        std::vector<double> ref((size_t) NE);
        for (int i = 0; i < NE; ++i) ref[(size_t) i] = y3[(size_t) i];
        const std::vector<float> out = gpu_batch(blobs, w3solo, 10, xf, scratch_bytes);
        report("expert 3 alone in batch of 10", err_of(out, ref));
    }

    // (c0) rounding-boundary sensitivity: how far the reference output moves when uv is perturbed by one fp32 ulp
    // near a bf16 rounding boundary — the intrinsic comparison noise floor of this activation
    {
        const BlobGeo gg = geo();
        std::vector<float> w1((size_t) NE * NF);
        cpu::exl3_dequant_inner(kType, blobs[2].data(), NE, NF, w1.data());
        const uint8_t* vec = blobs[2].data() + gg.vec_off;
        std::vector<double> uv((size_t) NF);
        matrix_d(w1, vec, vec + 2 * NE, NE, NF, x.data(), uv.data());
        int near = 0, tot = 0;
        double worst_step = 0;
        for (int r = 0; r < NF; ++r) {
            const float u = (float) uv[(size_t) r];
            const float c0 = bf16_round(kClamp * tanhf(u / kClamp));
            // perturb uv by the pipeline noise scale and look at the c movement in units of the bf16 step
            for (double scale : {1e-7, 1e-6}) {
                const float c1 = bf16_round(kClamp * tanhf((float) (u * (1.0 + scale)) / kClamp));
                const float c2 = bf16_round(kClamp * tanhf((float) (u * (1.0 - scale)) / kClamp));
                const float d = std::max(std::fabs(c1 - c0), std::fabs(c2 - c0));
                if (d > 0 && scale == 1e-6) {
                    ++near;
                    worst_step = std::max((double) d, worst_step);
                }
            }
            if (c0 != 0) ++tot;
        }
        std::printf("  expert 2: %d/%d active elements flip c under 1e-6 uv noise, worst step %g\n", near, tot, worst_step);
    }

    // (c) every expert solo at weight 1, alone in a batch of one and inside the full batch
    for (int m = 0; m < 10; ++m) {
        std::vector<float> ws(10, 0.0f);
        ws[(size_t) m] = 1.0f;
        std::vector<double> y((size_t) NE);
        reference_one(blobs[(size_t) m].data(), x.data(), y.data());
        std::vector<double> ref((size_t) NE);
        for (int i = 0; i < NE; ++i) ref[(size_t) i] = y[(size_t) i];
        const std::vector<float> out10 = gpu_batch(blobs, ws, 10, xf, scratch_bytes);
        char what[64];
        std::snprintf(what, sizeof what, "expert %d solo, batch 10", m);
        report(what, err_of(out10, ref));
    }

    // (d) the grouped prefill shape: 3 experts, 6 rows over 4 distinct tokens, unweighted rows out
    {
        std::vector<std::vector<float>> xs(4, std::vector<float>((size_t) NE));
        std::vector<std::vector<double>> xd(4, std::vector<double>((size_t) NE));
        for (int t = 0; t < 4; ++t) {
            for (int i = 0; i < NE; ++i) xs[(size_t) t][(size_t) i] = nd(rng) * (float) (t + 1) * 0.5f;
            xs[(size_t) t][(size_t) (100 * t + 37)] = 40.f + 10.f * (float) t;   // a dominant component per token
            for (int i = 0; i < NE; ++i) xd[(size_t) t][(size_t) i] = (double) xs[(size_t) t][(size_t) i];
        }
        // groups: expert0 rows0-1, expert2 rows2-4, expert5 row5 (group_of_row must be nondecreasing)
        const std::vector<int> grp = {0, 0, 1, 1, 1, 2};
        const std::vector<int> tok = {0, 3, 1, 2, 0, 2};
        const std::vector<int> exp_of_grp = {0, 2, 5};
        std::vector<std::vector<uint8_t>> gblobs(3);
        for (int i = 0; i < 3; ++i) gblobs[(size_t) i] = blobs[(size_t) exp_of_grp[(size_t) i]];
        const std::vector<float> yrows = gpu_grouped(gblobs, grp, tok, xs, scratch_bytes);
        double worst_rel = 0, worst_maxrel = 0;
        size_t nonfinite = 0;
        for (int r = 0; r < 6; ++r) {
            std::vector<double> ref((size_t) NE);
            reference_one(gblobs[(size_t) grp[(size_t) r]].data(), xd[(size_t) tok[(size_t) r]].data(), ref.data());
            std::vector<float> out(yrows.begin() + (size_t) r * NE, yrows.begin() + (size_t) (r + 1) * NE);
            const Err e = err_of(out, ref);
            worst_rel = std::max(worst_rel, e.rel);
            worst_maxrel = std::max(worst_maxrel, e.max_rel);
            nonfinite += e.nonfinite;
        }
        Err agg;
        agg.rel = worst_rel;
        agg.max_rel = worst_maxrel;
        agg.nonfinite = nonfinite;
        report("grouped 3x2 rows, worst row", agg);
    }

    // (e) the CPU hybrid pipeline's exact numerics, per expert
    for (int m = 0; m < 3; ++m) {
        std::vector<double> ref((size_t) NE);
        reference_one(blobs[(size_t) m].data(), x.data(), ref.data());
        std::vector<float> out((size_t) NE);
        cpu_pipeline_one(blobs[(size_t) m].data(), xf.data(), out.data());
        char what[64];
        std::snprintf(what, sizeof what, "cpu pipeline, expert %d", m);
        // the CPU rows path quantizes the activations to int16 per 128-block (its speed design, shared with
        // deepseek41's production experts): the canonical exl3_cpu_parity tolerance is rel 1e-3 PER MATRIX, and the
        // two chained matrices plus the relu^2 boundary sensitivity compound to a few times that here.
        report(what, err_of(out, ref), 5e-3, 1e-1);
    }

    // (f) the verify shape: weighted (token, expert) pairs accumulated into per-token rows.  Two configs: 6 experts
    // with an empty one (9 pairs), and 40 experts over repeated blobs at exactly kMaxPairs (80) — the latter
    // exercises the plan kernel's strided pointer loop beyond one warp.
    {
        std::vector<std::vector<float>> xs(4, std::vector<float>((size_t) NE));
        std::vector<std::vector<double>> xd(4, std::vector<double>((size_t) NE));
        for (int t = 0; t < 4; ++t) {
            for (int i = 0; i < NE; ++i) xs[(size_t) t][(size_t) i] = nd(rng) * (float) (t + 1) * 0.5f;
            xs[(size_t) t][(size_t) (100 * t + 37)] = 40.f + 10.f * (float) t;
            for (int i = 0; i < NE; ++i) xd[(size_t) t][(size_t) i] = (double) xs[(size_t) t][(size_t) i];
        }
        auto check_gb = [&](const char* what, const std::vector<int>& experts,
                            const std::vector<std::vector<int>>& grp_tok,
                            const std::vector<std::vector<float>>& grp_w) {
            const size_t sc = k::exl3_relu2_scratch_bytes(80, NE, NF);
            const std::vector<float> out = gpu_gb(blobs, experts, grp_tok, grp_w, xs, sc);
            std::vector<std::vector<double>> ref(4, std::vector<double>((size_t) NE, 0.0));
            for (size_t gi = 0; gi < experts.size(); ++gi) {
                for (size_t u = 0; u < grp_tok[gi].size(); ++u) {
                    const int t = grp_tok[gi][u];
                    std::vector<double> y((size_t) NE);
                    reference_one(blobs[(size_t) experts[gi]].data(), xd[(size_t) t].data(), y.data());
                    for (int i = 0; i < NE; ++i) ref[(size_t) t][(size_t) i] += (double) grp_w[gi][u] * y[(size_t) i];
                }
            }
            double worst_rel = 0, worst_maxrel = 0;
            size_t nonfinite = 0;
            for (int t = 0; t < 4; ++t) {
                std::vector<float> row(out.begin() + (size_t) t * NE, out.begin() + (size_t) (t + 1) * NE);
                const Err e = err_of(row, ref[(size_t) t]);
                worst_rel = std::max(worst_rel, e.rel);
                worst_maxrel = std::max(worst_maxrel, e.max_rel);
                nonfinite += e.nonfinite;
            }
            Err agg;
            agg.rel = worst_rel;
            agg.max_rel = worst_maxrel;
            agg.nonfinite = nonfinite;
            report(what, agg);
        };
        check_gb("gb 6 experts, 9 pairs, one empty",
                 {0, 1, 2, 3, 4, 5},
                 {{0, 2}, {1}, {0, 1, 2, 3}, {}, {3}, {0, 1}},
                 {{0.15f, 0.11f}, {0.2f}, {0.09f, 0.07f, 0.13f, 0.05f}, {}, {0.18f}, {0.06f, 0.14f}});
        std::vector<int> ex40(40);
        std::vector<std::vector<int>> tok40(40);
        std::vector<std::vector<float>> w40(40);
        for (int gi = 0; gi < 40; ++gi) {
            ex40[(size_t) gi] = gi % 10;
            tok40[(size_t) gi] = {gi % 4, (gi + 1) % 4};
            w40[(size_t) gi] = {0.05f + 0.003f * (float) gi, 0.04f + 0.002f * (float) gi};
        }
        check_gb("gb 40 experts, 80 pairs (kMaxPairs boundary)", ex40, tok40, w40);
    }
    std::printf(fails == 0 ? "exl3_relu2_parity: PASS\n" : "exl3_relu2_parity: %d FAILURES\n", fails);
    return fails == 0 ? 0 : 1;
}
