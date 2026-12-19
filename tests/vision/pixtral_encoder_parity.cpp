// tests/vision/pixtral_encoder_parity.cpp - the NemoChonk/Pixtral tower on the model file's own projector.
//
//   pixtral_encoder_parity <model.basalt> [--dump DIR] [--max]
//
// Encodes deterministic pictures with the CPU reference and the streaming CUDA encoder at the production geometry,
// compares every matching tap (embedding, both layer boundaries, the merger norm and the adapter output), and reports
// relative L2, maximum absolute error and cosine.  --dump writes the prepared patches, plan and encoder outputs as raw
// float32 files for an external reference implementation.  --max adds the square 1540-pixel canvas as a CUDA capacity
// and final-chunking smoke test (no host reference: the CPU tower is intentionally a small-picture reference).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/core/model_file.hpp"
#include "basalt/vision/pixtral.hpp"

using namespace basalt::vision;

namespace {

int g_fail = 0;

void verdict(const std::string& what, double got, double gate, bool less = true) {
    const bool ok = less ? got <= gate : got >= gate;
    std::printf("%-64s %10.3e (%s %.1e) %s\n", what.c_str(), got, less ? "<=" : ">=", gate, ok ? "ok" : "FAIL");
    g_fail += !ok;
}

struct Stats {
    double rel_l2 = 0, max_abs = 0, cosine = 0;
};

Stats compare(const std::vector<float>& a, const std::vector<float>& b) {
    Stats s;
    if (a.size() != b.size() || a.empty()) return {-1.0, -1.0, -1.0};
    double d2 = 0, a2 = 0, b2 = 0, ab = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - b[i];
        d2 += d * d;
        a2 += (double) a[i] * a[i];
        b2 += (double) b[i] * b[i];
        ab += (double) a[i] * b[i];
        s.max_abs = std::max(s.max_abs, std::abs(d));
    }
    s.rel_l2 = std::sqrt(d2 / std::max(b2, 1e-300));
    s.cosine = ab / std::sqrt(std::max(a2 * b2, 1e-300));
    return s;
}

uint32_t xorshift(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

Image picture(int w, int h, uint32_t seed) {
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t) w * h * 3);
    uint32_t s = seed ? seed : 1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = ((size_t) y * w + x) * 3;
            // Smooth low-frequency structure plus salt-and-pepper high frequencies: both sides of the cubic kernel.
            const int base = (x * 5 + y * 3) & 255;
            for (int c = 0; c < 3; ++c) {
                const uint32_t r = xorshift(s);
                const int noise = (int) (r & 63) - 31;
                const int spike = (r & 511) == 0 ? 127 : 0;
                img.rgb[i + c] = (uint8_t) std::clamp(base + noise + spike + c * 17, 0, 255);
            }
        }
    }
    return img;
}

bool write_f32(const std::string& path, const float* data, size_t n) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, sizeof(float), n, f) == n;
    std::fclose(f);
    return ok;
}

void dump_case(const std::string& dir, const std::string& name, const Image& img, const PixtralPlan& plan,
               const std::vector<float>& patches, const std::vector<float>& cpu, const std::vector<float>& cuda) {
    const std::string p = dir + "/" + name;
    std::FILE* f = std::fopen((p + ".plan").c_str(), "w");
    if (f) {
        std::fprintf(f, "src %d %d\ncanvas %d %d\npatch_grid %d %d\nmerge_grid %d %d\nvisual %d\nrows %d\n",
                     img.w, img.h, plan.canvas.w, plan.canvas.h, plan.gx, plan.gy, plan.ow, plan.oh,
                     plan.visual(), plan.rows());
        std::fclose(f);
    }
    if (!write_f32(p + ".patches.f32", patches.data(), patches.size())) std::printf("warning: cannot write patches for %s\n", name.c_str());
    if (!write_f32(p + ".cpu.f32", cpu.data(), cpu.size())) std::printf("warning: cannot write CPU output for %s\n", name.c_str());
    if (!cuda.empty() && !write_f32(p + ".cuda.f32", cuda.data(), cuda.size()))
        std::printf("warning: cannot write CUDA output for %s\n", name.c_str());
}

struct Case {
    std::string name;
    int w = 0, h = 0;
    uint32_t seed = 0;
};

bool finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: pixtral_encoder_parity <model.basalt> [--dump DIR] [--max]\n");
        return 2;
    }
    std::string dump_dir;
    bool max_case = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump_dir = argv[++i];
        else if (a == "--max") max_case = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }

    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(argv[1], err, true) || file.range("vision/mmproj").empty()) {
        std::fprintf(stderr, "cannot open the model or its vision/mmproj section: %s\n", err.c_str());
        return 2;
    }
    Mmproj mp;
    if (!mp.open(file.range("vision/mmproj"), err, kPixtralProjector, true)) {
        std::fprintf(stderr, "cannot open the Pixtral projector: %s\n", err.c_str());
        return 2;
    }
    const Hparams& hp = mp.hp();
    std::printf("projector: E=%d F=%d layers=%d heads=%d patch=%d merge=%d image=%d proj=%d\n",
                hp.embd, hp.ffn, hp.layers, hp.heads, hp.patch, hp.merge, hp.image_size, hp.proj);

    PixtralCpuEncoder cpu;
    if (!cpu.init(mp, 0, true, err)) {
        std::fprintf(stderr, "cannot initialise the CPU encoder: %s\n", err.c_str());
        return 2;
    }
    PixtralCudaEncoder cuda_enc;
    bool have_cuda = cuda_enc.open(mp, err) && cuda_enc.create(err);
    if (!have_cuda) {
        std::fprintf(stderr, "cannot initialise the CUDA encoder: %s\n", err.c_str());
        return 2;
    }

    const std::vector<Case> cases = {
        {"small24", 31, 67, 101},       // 24 patches: the short-tile path
        {"tile140", 177, 113, 202},     // 140 patches: crosses the 128-key attention tile
        {"wide96", 239, 41, 303},       // a wide resize/grid, still small enough for the host tower
        {"longdown", 4000, 10, 304},    // long-side scaling, then a 2.6x horizontal downsample
    };
    int max_visual = 0;
    std::vector<std::pair<Case, PixtralPlan>> prepared;
    for (const Case& c : cases) {
        const Image img = picture(c.w, c.h, c.seed);
        PixtralPlan plan;
        std::vector<float> patches;
        if (!pixtral_prepare(img, hp, plan, patches, err)) {
            std::fprintf(stderr, "cannot prepare %s: %s\n", c.name.c_str(), err.c_str());
            return 2;
        }
        max_visual = std::max(max_visual, plan.visual());
        prepared.push_back({c, plan});
    }

    void* arena = nullptr;
    size_t arena_bytes = cuda_enc.arena_bytes(max_visual);
    if (cudaMalloc(&arena, arena_bytes) != cudaSuccess) {
        std::fprintf(stderr, "cannot allocate %.1f MiB of vision parity workspace\n", (double) arena_bytes / (1u << 20));
        return 2;
    }
    if (!cuda_enc.attach(arena, arena_bytes, max_visual, err)) {
        std::fprintf(stderr, "cannot attach the CUDA encoder: %s\n", err.c_str());
        cudaFree(arena);
        return 2;
    }
    std::printf("workspace: %.1f MiB for %d merged tokens\n", (double) arena_bytes / (1u << 20), max_visual);

    for (const auto& [c, plan] : prepared) {
        const Image img = picture(c.w, c.h, c.seed);
        std::vector<float> patches;
        PixtralPlan again;
        if (!pixtral_prepare(img, hp, again, patches, err) || again.gx != plan.gx || again.gy != plan.gy) {
            std::fprintf(stderr, "deterministic preparation changed for %s\n", c.name.c_str());
            cudaFree(arena);
            return 2;
        }
        std::map<std::string, std::vector<float>> cpu_taps, cuda_taps;
        const auto collect = [](std::map<std::string, std::vector<float>>& into) {
            return [&into](const std::string& name, const float* data, size_t n) { into[name] = std::vector<float>(data, data + n); };
        };
        std::vector<float> out_cpu, out_cuda;
        if (!cpu.encode(patches, plan, out_cpu, collect(cpu_taps))) {
            std::fprintf(stderr, "the CPU encoder failed for %s\n", c.name.c_str());
            cudaFree(arena);
            return 2;
        }
        if (!cuda_enc.encode(patches, plan, out_cuda, collect(cuda_taps))) {
            std::fprintf(stderr, "the CUDA encoder failed for %s: %s\n", c.name.c_str(), cuda_enc.last_error().c_str());
            cudaFree(arena);
            return 2;
        }
        verdict(c.name + " finite outputs", finite(out_cpu) && finite(out_cuda) ? 1.0 : 0.0, 1.0, false);
        const Stats out = compare(out_cuda, out_cpu);
        std::printf("%s: patches=%d visual=%d rows=%d  out relL2=%.3e maxAbs=%.3e cos=%.8f\n",
                    c.name.c_str(), plan.patches(), plan.visual(), plan.rows(), out.rel_l2, out.max_abs, out.cosine);
        verdict(c.name + " output relative L2, CUDA against CPU", out.rel_l2, 5e-2);
        verdict(c.name + " output cosine, CUDA against CPU", out.cosine, 0.999, false);
        double worst_rel = 0, worst_cos = 1;
        std::string worst;
        size_t matched = 0;
        for (const auto& [name, ref] : cpu_taps) {
            auto it = cuda_taps.find(name);
            if (it == cuda_taps.end()) continue;
            const Stats s = compare(it->second, ref);
            if (s.rel_l2 > worst_rel) {
                worst_rel = s.rel_l2;
                worst_cos = s.cosine;
                worst = name;
            }
            ++matched;
        }
        std::printf("%s: %zu matched taps; worst %s relL2=%.3e cos=%.8f\n",
                    c.name.c_str(), matched, worst.c_str(), worst_rel, worst_cos);
        verdict(c.name + " matched encoder tap count", (double) matched, 63.0, false);
        verdict(c.name + " worst tap relative L2", worst_rel, 8e-2);
        if (!dump_dir.empty()) dump_case(dump_dir, c.name, img, plan, patches, out_cpu, out_cuda);
    }

    cuda_enc.detach();
    cudaFree(arena);

    if (max_case) {
        const Image img = picture(hp.image_size, hp.image_size, 404);
        PixtralPlan plan;
        std::vector<float> patches;
        if (!pixtral_prepare(img, hp, plan, patches, err)) {
            std::fprintf(stderr, "cannot prepare the maximum canvas: %s\n", err.c_str());
            return 2;
        }
        if (plan.visual() != pixtral_max_visual(hp)) {
            std::fprintf(stderr, "the square maximum canvas plans %d visual rows, expected %d\n",
                         plan.visual(), pixtral_max_visual(hp));
            return 2;
        }
        arena_bytes = cuda_enc.arena_bytes(plan.visual());
        if (cudaMalloc(&arena, arena_bytes) != cudaSuccess) {
            std::fprintf(stderr, "cannot allocate %.1f MiB for the maximum-canvas smoke test\n",
                         (double) arena_bytes / (1u << 20));
            return 2;
        }
        if (!cuda_enc.attach(arena, arena_bytes, plan.visual(), err)) {
            std::fprintf(stderr, "cannot attach the maximum-capacity encoder: %s\n", err.c_str());
            cudaFree(arena);
            return 2;
        }
        std::vector<float> out;
        const bool ok = cuda_enc.encode(patches, plan, out);
        std::printf("max1540: patches=%d visual=%d rows=%d encode=%s", plan.patches(), plan.visual(), plan.rows(),
                    ok ? "ok" : cuda_enc.last_error().c_str());
        if (ok) {
            double n2 = 0;
            for (float x : out) n2 += (double) x * x;
            std::printf(" rms=%.6e finite=%d", std::sqrt(n2 / std::max<size_t>(out.size(), 1)), (int) finite(out));
        }
        std::printf("\n");
        verdict("maximum-canvas encode succeeds", ok ? 1.0 : 0.0, 1.0, false);
        verdict("maximum-canvas output finite", finite(out) ? 1.0 : 0.0, 1.0, false);
        cuda_enc.detach();
        cudaFree(arena);
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
