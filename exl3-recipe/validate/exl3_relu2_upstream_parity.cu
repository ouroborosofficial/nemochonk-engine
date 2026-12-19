// exl3_relu2_upstream_parity.cu - upstream native_expert_grouped in the relu2 gateless form against the format's
// decoder in double precision.  Geometry and reference math transcribed from the fork's proven
// tests/kernels/exl3_relu2_parity.cpp; the GPU invocation is upstream's grouped API.
//
//   nvcc -o exl3_relu2_upstream_parity exl3_relu2_upstream_parity.cu kernels.lib kernels_cpu.lib ...
//
// Cases: (a) one expert one entry; (b) 5 experts, 23 entries over 7 tokens, scrambled dst rows;
//        (c) entries wide enough to exercise multi-entry rows kernel bands.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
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
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;

constexpr int NE = 768;
constexpr int NF = 4096;
constexpr int kType = 166;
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

struct BlobGeo { size_t trellis, vec_off, bytes; };
BlobGeo geo() {
    const size_t trellis = cpu::exl3_matrix_bytes(kType, NE, NF);
    return {trellis, 2 * trellis + 256, 2 * trellis + 256 + 4 * (size_t) (NE + NF)};
}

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

struct Err { double max_abs = 0, rel = 0, max_rel = 0; size_t nonfinite = 0; };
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

int fails = 0;
void report(const char* what, const Err& e, double rel_tol = 5e-4, double max_rel_tol = 1e-2) {
    const bool ok = e.nonfinite == 0 && e.rel < rel_tol && e.max_rel < max_rel_tol;
    if (!ok) ++fails;
    std::printf("  %-40s max_abs %.3g rel %.3g max_rel %.3g%s%s\n", what, e.max_abs, e.rel, e.max_rel,
                e.nonfinite ? " NONFINITE" : "", ok ? "" : "  <-- FAIL");
}

// One grouped launch through upstream's API: ngroups blobs, entries grouped by blob in row order, entry e reading
// token tok[e] of xs and writing row dst[e] of the output.  Returns the output rows [cap][NE].
std::vector<float> gpu_grouped(const std::vector<std::vector<uint8_t>>& blobs, const std::vector<int>& grp_of_entry,
                               const std::vector<int>& tok, const std::vector<int>& dst,
                               const std::vector<std::vector<float>>& xs) {
    const BlobGeo g = geo();
    const int cap = (int) tok.size();
    const int ngroups = (int) blobs.size();
    // start[] in group order, entries already grouped by the caller
    std::vector<int> start((size_t) ngroups + 1, 0);
    for (int e = 0; e < cap; ++e) start[(size_t) grp_of_entry[(size_t) e] + 1]++;
    for (int i = 1; i <= ngroups; ++i) start[(size_t) i] += start[(size_t) i - 1];

    std::vector<unsigned long long> hptr((size_t) ngroups);
    std::vector<uint8_t*> dev((size_t) ngroups);
    for (int i = 0; i < ngroups; ++i) {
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
    int32_t *dstart = nullptr, *dng = nullptr, *dtok = nullptr, *ddst = nullptr;
    float* dout = nullptr;
    void* dsc = nullptr;
    CK(cudaMalloc(&dptr, (size_t) ngroups * 8));
    CK(cudaMalloc(&dstart, (size_t) (cap + 2) * 4));
    CK(cudaMalloc(&dng, 4));
    CK(cudaMalloc(&dtok, (size_t) cap * 4));
    CK(cudaMalloc(&ddst, (size_t) cap * 4));
    CK(cudaMalloc(&dout, (size_t) cap * NE * 4));
    CK(cudaMemcpy(dptr, hptr.data(), (size_t) ngroups * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dstart, start.data(), (size_t) (ngroups + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dng, &ngroups, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtok, tok.data(), (size_t) cap * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddst, dst.data(), (size_t) cap * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dout, 0, (size_t) cap * NE * 4));

    k::NativeExpertLayout L = k::native_expert_layout(kType, kType, NE, NF);
    k::native_expert_gateless(L, kClamp);
    L.bytes = g.bytes;
    const size_t scr_bytes = k::native_expert_scratch_bytes(L, cap);
    CK(cudaMalloc(&dsc, scr_bytes));

    k::native_expert_grouped(L, dptr, dstart, dng, ddst, dtok, ngroups, cap, dx, dsc, dout, nullptr, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> out((size_t) cap * NE);
    CK(cudaMemcpy(out.data(), dout, (size_t) cap * NE * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < ngroups; ++i) CK(cudaFree(dev[(size_t) i]));
    CK(cudaFree(dx)); CK(cudaFree(dptr)); CK(cudaFree(dstart)); CK(cudaFree(dng));
    CK(cudaFree(dtok)); CK(cudaFree(ddst)); CK(cudaFree(dout)); CK(cudaFree(dsc));
    return out;
}

int main() {
    std::mt19937 rng(1234);
    const BlobGeo g = geo();
    std::printf("blob geometry: trellis %zu vec_off %zu bytes %zu\n", g.trellis, g.vec_off, g.bytes);

    // (a) one expert, one entry, identity plan
    {
        std::vector<uint8_t> blob(g.bytes);
        random_blob(blob.data(), rng);
        std::vector<float> xf((size_t) NE);
        std::uniform_real_distribution<float> xd(-1.f, 1.f);
        for (auto& v : xf) v = xd(rng);
        std::vector<double> x((size_t) NE), y((size_t) NE);
        for (int i = 0; i < NE; ++i) x[(size_t) i] = xf[(size_t) i];
        reference_one(blob.data(), x.data(), y.data());

        std::vector<std::vector<uint8_t>> blobs = {blob};
        std::vector<std::vector<float>> xs = {xf};
        std::vector<float> out = gpu_grouped(blobs, {0}, {0}, {0}, xs);
        std::vector<float> row(out.begin(), out.begin() + NE);
        report("single expert single entry", err_of(row, y));
    }

    // (b) 5 experts, 23 entries over 7 tokens, scrambled dst rows
    {
        const int ngroups = 5, cap = 23, ntok = 7;
        std::vector<std::vector<uint8_t>> blobs((size_t) ngroups);
        for (auto& b : blobs) { b.assign(g.bytes, 0); random_blob(b.data(), rng); }
        std::vector<std::vector<float>> xs((size_t) ntok);
        std::uniform_real_distribution<float> xd(-1.f, 1.f);
        for (auto& x : xs) { x.assign((size_t) NE, 0); for (auto& v : x) v = xd(rng); }
        std::vector<int> grp((size_t) cap), tok((size_t) cap), dst((size_t) cap);
        std::vector<int> order((size_t) cap);
        int e = 0;
        std::uniform_int_distribution<int> td(0, ntok - 1);
        const int per[5] = {3, 8, 1, 6, 5};
        for (int gi = 0; gi < ngroups; ++gi)
            for (int j = 0; j < per[gi]; ++j, ++e) { grp[(size_t) e] = gi; tok[(size_t) e] = td(rng); }
        for (int i = 0; i < cap; ++i) order[(size_t) i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        for (int i = 0; i < cap; ++i) dst[(size_t) i] = order[(size_t) i];

        std::vector<float> out = gpu_grouped(blobs, grp, tok, dst, xs);
        for (int i = 0; i < cap; ++i) {
            std::vector<double> x((size_t) NE), y((size_t) NE);
            for (int j = 0; j < NE; ++j) x[(size_t) j] = xs[(size_t) tok[(size_t) i]][(size_t) j];
            reference_one(blobs[(size_t) grp[(size_t) i]].data(), x.data(), y.data());
            std::vector<float> row(out.begin() + (size_t) dst[(size_t) i] * NE, out.begin() + (size_t) (dst[(size_t) i] + 1) * NE);
            char lab[64];
            std::snprintf(lab, sizeof lab, "entry %d (expert %d tok %d -> row %d)", i, grp[(size_t) i], tok[(size_t) i], dst[(size_t) i]);
            report(lab, err_of(row, y));
        }
    }

    // (c) a real blob from the spliced pack, one entry
    if (true) {
        std::vector<uint8_t> blob(g.bytes);
        FILE* fp = std::fopen("blob-l0e0.bin", "rb");
        if (!fp) { std::printf("blob-l0e0.bin missing, skipping real-blob case\n"); }
        else {
            if (std::fread(blob.data(), 1, g.bytes, fp) != g.bytes) { std::printf("short blob read\n"); return 1; }
            std::fclose(fp);
            std::vector<float> xf((size_t) NE);
            std::uniform_real_distribution<float> xd(-1.f, 1.f);
            for (auto& v : xf) v = xd(rng);
            std::vector<double> x((size_t) NE), y((size_t) NE);
            for (int i = 0; i < NE; ++i) x[(size_t) i] = xf[(size_t) i];
            reference_one(blob.data(), x.data(), y.data());
            std::vector<std::vector<uint8_t>> blobs = {blob};
            std::vector<std::vector<float>> xs = {xf};
            std::vector<float> out = gpu_grouped(blobs, {0}, {0}, {0}, xs);
            std::vector<float> row(out.begin(), out.begin() + NE);
            report("REAL pack blob single entry", err_of(row, y));
        }
    }

    // (d) the CPU split evaluation of the real blob, exactly as pool.cpp runs it: input prep at the non-gated
    // tail positions, raw w1 rows, the relu2 finish, the w2 prep, rows + finish.  Exercises the production fmt
    // construction (native_fmt + native_fmt_gateless + the tier stride override).
    {
        std::vector<uint8_t> blob(g.bytes);
        FILE* fp = std::fopen("blob-l0e0.bin", "rb");
        if (!fp) { std::printf("blob-l0e0.bin missing, skipping cpu case\n"); }
        else {
            if (std::fread(blob.data(), 1, g.bytes, fp) != g.bytes) { std::printf("short blob read\n"); return 1; }
            std::fclose(fp);
            std::vector<float> xf((size_t) NE);
            std::uniform_real_distribution<float> xd(-1.f, 1.f);
            for (auto& v : xf) v = xd(rng);
            std::vector<double> x((size_t) NE), y((size_t) NE);
            for (int i = 0; i < NE; ++i) x[(size_t) i] = xf[(size_t) i];
            reference_one(blob.data(), x.data(), y.data());

            cpu::NativeFmt f;
            std::string err;
            if (!cpu::native_fmt(kType, kType, NE, NF, f, err)) { std::printf("native_fmt failed\n"); return 1; }
            cpu::native_fmt_gateless(f, kClamp);
            f.bytes = g.bytes;   // the tier slot-stride override
            std::printf("cpu fmt: tail %zu bytes %zu down_off %zu (expect tail %d bytes %zu)\n",
                        (size_t) f.tail, (size_t) f.bytes, (size_t) f.down_off, 4 * (NE + NF), g.bytes);

            const cpu::Exl3Isa isa = cpu::exl3_isa();
            const uint8_t* vec = blob.data() + f.bytes - f.tail;
            cpu::Exl3Act act, dact;
            cpu::exl3_prep(isa, xf.data(), vec, NE, act);
            std::vector<float> ff((size_t) NF, 0.f), out((size_t) NE, 0.f);
            const cpu::Exl3Act* ap = &act;
            float* ffp = ff.data();
            cpu::exl3_relu2_up_rows_prepped(isa, f, blob.data(), &ap, 1, &ffp, 0, NF);
            cpu::exl3_relu2_finish(isa, f, blob.data(), 1, &ffp, kClamp);
            const uint8_t* suh2 = vec + 2 * (NE + NF);
            cpu::exl3_prep(isa, ff.data(), suh2, NF, dact);
            const cpu::Exl3Act* dp = &dact;
            float* outp = out.data();
            cpu::exl3_down_rows_prepped(isa, f, blob.data(), &dp, 1, &outp, 0, NE);
            report("CPU split path REAL blob", err_of(out, y), 5e-3, 1e-1);   // chained int16 tolerance, as the fork
        }
    }
    std::printf(fails ? "FAILURES: %d\n" : "all clean\n", fails);
    return fails ? 1 : 0;
}
