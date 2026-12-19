// src/vision/pixtral_cuda.cu - streaming CUDA implementation of the Pixtral patch-merge tower.
#include "basalt/vision/pixtral.hpp"

#include "pixtral_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include <cublas_v2.h>

namespace basalt::vision {

namespace {

constexpr size_t kAlign = 256;
constexpr int kKeyTile = 128;
constexpr int kMaxChunkRows = 2048;
constexpr size_t kBlasBytes = 32u << 20;

size_t aligned(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

struct LayerOffsets {
    size_t an = 0, fn = 0, q = 0, k = 0, v = 0, wo = 0, w1 = 0, w2 = 0, w3 = 0, total = 0;
};

struct HeadOffsets {
    size_t patch = 0, merge = 0, adain = 0, adaout = 0, lnpre = 0, premm = 0, freq = 0, total = 0;
};

struct WorkOffsets {
    size_t head = 0, layer0 = 0, layer1 = 0, patchbf = 0, x = 0, g = 0, act = 0, q = 0, k = 0, v = 0,
           out = 0, score = 0, prob = 0, att = 0, state_m = 0, state_l = 0, blas = 0, total = 0;
};

void put(size_t& at, size_t& field, size_t bytes) {
    field = at;
    at += aligned(bytes);
}

LayerOffsets layer_layout(int E, int F) {
    LayerOffsets r;
    size_t at = 0;
    put(at, r.an, (size_t) E * 2);
    put(at, r.fn, (size_t) E * 2);
    put(at, r.q, (size_t) E * E * 2);
    put(at, r.k, (size_t) E * E * 2);
    put(at, r.v, (size_t) E * E * 2);
    put(at, r.wo, (size_t) E * E * 2);
    put(at, r.w1, (size_t) F * E * 2);
    put(at, r.w2, (size_t) E * F * 2);
    put(at, r.w3, (size_t) F * E * 2);
    r.total = at;
    return r;
}

HeadOffsets head_layout(int E, int P, int patch) {
    HeadOffsets r;
    const size_t pv = (size_t) 3 * patch * patch;
    size_t at = 0;
    put(at, r.patch, (size_t) E * pv * 2);
    put(at, r.merge, (size_t) E * 4 * E * 2);
    put(at, r.adain, (size_t) P * E * 2);
    put(at, r.adaout, (size_t) P * P * 2);
    put(at, r.lnpre, (size_t) E * 2);
    put(at, r.premm, (size_t) E * 2);
    put(at, r.freq, 64 * 4);
    r.total = at;
    return r;
}

int chunk_rows(int max_visual) { return std::max(1, std::min(kMaxChunkRows, max_visual * 4)); }

WorkOffsets work_layout(const Hparams& hp, int max_visual) {
    WorkOffsets r;
    const int E = hp.embd, F = hp.ffn, H = hp.heads, P = hp.proj, patch = hp.patch;
    const int m = max_visual, n = 4 * m, chunk = chunk_rows(max_visual);
    const size_t pv = (size_t) 3 * patch * patch;
    const LayerOffsets lo = layer_layout(E, F);
    const HeadOffsets ho = head_layout(E, P, patch);
    size_t at = 0;
    put(at, r.head, ho.total);
    put(at, r.layer0, lo.total);
    put(at, r.layer1, lo.total);
    put(at, r.patchbf, (size_t) n * pv * 2);
    put(at, r.x, (size_t) n * E * 4);
    put(at, r.g, (size_t) chunk * 2 * F * 4);
    put(at, r.act, ((size_t) n * E + (size_t) chunk * F) * 2);
    put(at, r.q, (size_t) n * E * 2);
    put(at, r.k, (size_t) n * E * 2);
    put(at, r.v, (size_t) n * E * 2);
    put(at, r.out, (size_t) m * P * 4);
    put(at, r.score, (size_t) n * H * kKeyTile * 4);
    put(at, r.prob, (size_t) n * H * kKeyTile * 2);
    put(at, r.att, (size_t) n * E * 4);
    put(at, r.state_m, (size_t) n * H * 4);
    put(at, r.state_l, (size_t) n * H * 4);
    put(at, r.blas, kBlasBytes);
    r.total = at;
    return r;
}

const char* cublas_text(cublasStatus_t s) {
    switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "success";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED: return "allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE: return "invalid value";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "architecture mismatch";
    case CUBLAS_STATUS_MAPPING_ERROR: return "mapping error";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "execution failed";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "internal error";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "not supported";
    case CUBLAS_STATUS_LICENSE_ERROR: return "license error";
    default: return "unknown cuBLAS error";
    }
}

}  // namespace

struct PixtralCudaEncoder::Impl {
    struct SrcLayer {
        const void *an = nullptr, *fn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *wo = nullptr;
        const void *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    };

    const Mmproj* mp = nullptr;
    Hparams hp;
    std::vector<SrcLayer> src;
    const void *patch = nullptr, *merge = nullptr, *adain = nullptr, *adaout = nullptr, *lnpre = nullptr, *premm = nullptr;

    cudaStream_t stream = nullptr, copy_stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t copied[2] = {nullptr, nullptr}, done[2] = {nullptr, nullptr};
    bool created = false;

    char* arena = nullptr;
    size_t bytes = 0;
    int max_visual = 0, chunk = 0;
    LayerOffsets lo;
    HeadOffsets ho;
    WorkOffsets wo;

    std::string err;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        for (cudaEvent_t& e : copied)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t& e : done)
            if (e) cudaEventDestroy(e);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
    }

    bool fail(const std::string& text) {
        if (err.empty()) err = text;
        return false;
    }

    bool cuda_ok(cudaError_t st, const char* what) {
        if (st == cudaSuccess) return true;
        return fail(std::string(what) + ": " + cudaGetErrorString(st));
    }

    bool blas_ok(cublasStatus_t st, const char* what) {
        if (st == CUBLAS_STATUS_SUCCESS) return true;
        return fail(std::string(what) + ": cuBLAS " + cublas_text(st));
    }

    template <class T>
    T* at(size_t off) const { return (T*) (arena + off); }

    bool upload(void* dst, const void* host_src, size_t n, const char* what) {
        return cuda_ok(cudaMemcpyAsync(dst, host_src, n, cudaMemcpyHostToDevice, stream), what);
    }

    bool queue_layer(int layer) {
        const int slot = layer & 1;
        const SrcLayer& s = src[(size_t) layer];
        char* base = arena + (slot == 0 ? wo.layer0 : wo.layer1);
        if (!cuda_ok(cudaStreamWaitEvent(copy_stream, done[slot], 0), "waiting for a vision layer slot")) return false;
        const std::pair<size_t, const void*> copies[] = {
            {lo.an, s.an}, {lo.fn, s.fn}, {lo.q, s.q}, {lo.k, s.k}, {lo.v, s.v},
            {lo.wo, s.wo}, {lo.w1, s.w1}, {lo.w2, s.w2}, {lo.w3, s.w3},
        };
        const size_t sizes[] = {(size_t) hp.embd * 2, (size_t) hp.embd * 2, (size_t) hp.embd * hp.embd * 2,
                                (size_t) hp.embd * hp.embd * 2, (size_t) hp.embd * hp.embd * 2,
                                (size_t) hp.embd * hp.embd * 2, (size_t) hp.ffn * hp.embd * 2,
                                (size_t) hp.embd * hp.ffn * 2, (size_t) hp.ffn * hp.embd * 2};
        for (int i = 0; i < 9; ++i) {
            if (!cuda_ok(cudaMemcpyAsync(base + copies[i].first, copies[i].second, sizes[i], cudaMemcpyHostToDevice,
                                         copy_stream),
                         "copying a vision layer"))
                return false;
        }
        return cuda_ok(cudaEventRecord(copied[slot], copy_stream), "recording a vision-layer copy");
    }

    bool gemm(const void* x, const void* w, float* y, int m, int n, int k, const char* what) {
        const float one = 1.0f, zero = 0.0f;
        // Row-major x [m,k] and w [n,k], row-major y [m,n]: in cuBLAS's column-major view this is
        // y^T = w x^T, so A=w with OP_T and B=x with OP_N.
        return blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, CUDA_R_16BF, k, x,
                                    CUDA_R_16BF, k, &zero, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT),
                       what);
    }

    bool attention(int n) {
        const int H = hp.heads, D = hp.embd / H;
        float* score = at<float>(wo.score);
        __half* prob = at<__half>(wo.prob);
        float* acc = at<float>(wo.att);
        float* mstate = at<float>(wo.state_m);
        float* lstate = at<float>(wo.state_l);
        const __half* qh = at<const __half>(wo.q);
        const __half* kh = at<const __half>(wo.k);
        const __half* vh = at<const __half>(wo.v);
        if (!cuda_ok(cudaMemsetAsync(lstate, 0, (size_t) n * H * 4, stream), "clearing vision attention state"))
            return false;
        const float one = 1.0f, zero = 0.0f, scale = 1.0f / sqrtf((float) D);
        const long long matrix_stride = (long long) n * D;
        const long long score_stride = (long long) n * kKeyTile;
        for (int k0 = 0; k0 < n; k0 += kKeyTile) {
            const int kt = std::min(kKeyTile, n - k0);
            const bool first = k0 == 0;
            // score[row,key] = q[row,.] k[key,.]^T, batched by head; all matrices are fp16 and score fp32.
            if (!blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, kt, n, D, &one, kh + (size_t) k0 * D,
                                                    CUDA_R_16F, D, matrix_stride, qh, CUDA_R_16F, D, matrix_stride,
                                                    &zero, score, CUDA_R_32F, kKeyTile, score_stride, H,
                                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                         "vision attention qk"))
                return false;
            pix_attention_softmax(score, prob, acc, mstate, lstate, n, kt, kKeyTile, first, scale, stream);
            // acc[row,dim] += p[row,key] v[key,dim].  In the column-major view both row-major operands are already
            // transposed, so both are OP_N.
            const float beta = first ? 0.0f : 1.0f;
            if (!blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, n, kt, &one, vh + (size_t) k0 * D,
                                                    CUDA_R_16F, D, matrix_stride, prob, CUDA_R_16F, kKeyTile,
                                                    score_stride, &beta, acc, CUDA_R_32F, D, matrix_stride, H,
                                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                         "vision attention pv"))
                return false;
        }
        pix_attention_finish(acc, lstate, at<__nv_bfloat16>(wo.act), n, stream);
        return true;
    }

    bool add_rows(float* x, const float* y, int count, const char* what) {
        const float one = 1.0f;
        return blas_ok(cublasSaxpy(blas, count, &one, y, 1, x, 1), what);
    }

    bool tap_copy(const PixtralTapFn& tap, const char* name, const float* dev_src, size_t count) {
        if (!tap) return true;
        std::vector<float> host(count);
        if (!cuda_ok(cudaMemcpyAsync(host.data(), dev_src, count * 4, cudaMemcpyDeviceToHost, stream), "copying a vision tap") ||
            !cuda_ok(cudaStreamSynchronize(stream), "synchronizing a vision tap"))
            return false;
        tap(name, host.data(), count);
        return true;
    }

    bool tap_copy_bf16(const PixtralTapFn& tap, const char* name, const __nv_bfloat16* dev_src, size_t count) {
        if (!tap) return true;
        std::vector<__nv_bfloat16> host(count);
        if (!cuda_ok(cudaMemcpyAsync(host.data(), dev_src, count * 2, cudaMemcpyDeviceToHost, stream), "copying a vision tap") ||
            !cuda_ok(cudaStreamSynchronize(stream), "synchronizing a vision tap"))
            return false;
        std::vector<float> wide(count);
        for (size_t i = 0; i < count; ++i) wide[i] = __bfloat162float(host[i]);
        tap(name, wide.data(), count);
        return true;
    }

    std::string numbered(const char* base, int layer) const { return std::string(base) + "." + std::to_string(layer); }
};

PixtralCudaEncoder::PixtralCudaEncoder() : impl_(new Impl) {}
PixtralCudaEncoder::~PixtralCudaEncoder() = default;

namespace {

bool need_tensor(const Mmproj& mp, const std::string& name, int64_t elems, const void*& out, std::string& err) {
    const TensorRef* t = mp.need(name, 30, elems, err);
    if (!t) return false;
    out = t->data;
    return true;
}

}  // namespace

bool PixtralCudaEncoder::open(const Mmproj& mp, std::string& err) {
    Impl& d = *impl_;
    // CUDA handles and events, when already created, are owned for the encoder's lifetime; opening another file only
    // replaces the host tensor references and layout.
    d.mp = nullptr;
    d.src.clear();
    d.patch = d.merge = d.adain = d.adaout = d.lnpre = d.premm = nullptr;
    d.err.clear();
    d.hp = mp.hp();
    const Hparams& h = d.hp;
    if (mp.projector() != kPixtralProjector || h.embd != 2048 || h.ffn != 6144 || h.layers != 30 || h.heads != 16 ||
        h.patch != 14 || h.merge != 2 || h.proj <= 0 || h.embd / h.heads != 128) {
        err = "unexpected Pixtral projector hyper-parameters";
        return false;
    }
    const int64_t E = h.embd, F = h.ffn, P = h.proj;
    const int64_t pv = 3ll * h.patch * h.patch;
    if (!need_tensor(mp, "vision_encoder.patch_conv.weight", E * pv, d.patch, err) ||
        !need_tensor(mp, "vision_encoder.ln_pre.weight", E, d.lnpre, err) ||
        !need_tensor(mp, "pre_mm_projector_norm.weight", E, d.premm, err) ||
        !need_tensor(mp, "patch_merger.merging_layer.weight", E * 4 * E, d.merge, err) ||
        !need_tensor(mp, "vision_language_adapter.w_in.weight", P * E, d.adain, err) ||
        !need_tensor(mp, "vision_language_adapter.w_out.weight", P * P, d.adaout, err))
        return false;
    d.src.resize((size_t) h.layers);
    for (int l = 0; l < h.layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        Impl::SrcLayer& s = d.src[(size_t) l];
        if (!need_tensor(mp, p + "attention_norm.weight", E, s.an, err) ||
            !need_tensor(mp, p + "ffn_norm.weight", E, s.fn, err) ||
            !need_tensor(mp, p + "attention.wq.weight", E * E, s.q, err) ||
            !need_tensor(mp, p + "attention.wk.weight", E * E, s.k, err) ||
            !need_tensor(mp, p + "attention.wv.weight", E * E, s.v, err) ||
            !need_tensor(mp, p + "attention.wo.weight", E * E, s.wo, err) ||
            !need_tensor(mp, p + "feed_forward.w1.weight", F * E, s.w1, err) ||
            !need_tensor(mp, p + "feed_forward.w2.weight", E * F, s.w2, err) ||
            !need_tensor(mp, p + "feed_forward.w3.weight", F * E, s.w3, err))
            return false;
    }
    d.mp = &mp;
    d.lo = layer_layout(h.embd, h.ffn);
    d.ho = head_layout(h.embd, h.proj, h.patch);
    return true;
}

bool PixtralCudaEncoder::create(std::string& err) {
    Impl& d = *impl_;
    if (d.mp == nullptr) {
        err = "the Pixtral encoder is not open";
        return false;
    }
    if (d.created) return true;
    if (!d.cuda_ok(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking), "creating the vision stream") ||
        !d.cuda_ok(cudaStreamCreateWithFlags(&d.copy_stream, cudaStreamNonBlocking), "creating the vision copy stream")) {
        err = d.err;
        return false;
    }
    for (cudaEvent_t& e : d.copied)
        if (!d.cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "creating a vision copy event")) {
            err = d.err;
            return false;
        }
    for (cudaEvent_t& e : d.done)
        if (!d.cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "creating a vision layer event")) {
            err = d.err;
            return false;
        }
    if (!d.blas_ok(cublasCreate(&d.blas), "creating the vision cuBLAS handle") ||
        !d.blas_ok(cublasSetStream(d.blas, d.stream), "binding the vision cuBLAS handle")) {
        err = d.err;
        return false;
    }
    d.created = true;
    return true;
}

size_t PixtralCudaEncoder::arena_bytes(int max_visual) const {
    if (impl_->mp == nullptr || max_visual <= 0) return 0;
    return work_layout(impl_->hp, max_visual).total;
}

bool PixtralCudaEncoder::attach(void* arena, size_t bytes, int max_visual, std::string& err) {
    Impl& d = *impl_;
    if (!d.created || d.mp == nullptr) {
        err = "the Pixtral encoder is not created";
        return false;
    }
    if (max_visual <= 0 || max_visual > pixtral_max_visual(d.hp)) {
        err = "invalid Pixtral token capacity";
        return false;
    }
    d.wo = work_layout(d.hp, max_visual);
    if (arena == nullptr || bytes < d.wo.total) {
        err = "the Pixtral device region is too small";
        return false;
    }
    d.arena = (char*) arena;
    d.bytes = bytes;
    d.max_visual = max_visual;
    d.chunk = chunk_rows(max_visual);
    d.err.clear();
    const Hparams& h = d.hp;
    const int64_t E = h.embd, P = h.proj;
    const int64_t pv = 3ll * h.patch * h.patch;
    bool ok =
        d.upload(d.arena + d.ho.patch, d.patch, (size_t) E * pv * 2, "copying the patch embedding") &&
        d.upload(d.arena + d.ho.merge, d.merge, (size_t) E * 4 * E * 2, "copying the patch merger") &&
        d.upload(d.arena + d.ho.adain, d.adain, (size_t) P * E * 2, "copying the adapter input projection") &&
        d.upload(d.arena + d.ho.adaout, d.adaout, (size_t) P * P * 2, "copying the adapter output projection") &&
        d.upload(d.arena + d.ho.lnpre, d.lnpre, (size_t) E * 2, "copying the input norm") &&
        d.upload(d.arena + d.ho.premm, d.premm, (size_t) E * 2, "copying the merger norm");
    std::vector<float> freq(64);
    const float theta = h.rope_theta > 0.0f ? h.rope_theta : 10000.0f;
    for (int i = 0; i < 64; ++i) freq[(size_t) i] = powf(theta, -2.0f * (float) i / 128.0f);
    ok = ok && d.upload(d.arena + d.ho.freq, freq.data(), freq.size() * 4, "copying the rotary frequencies") &&
         d.cuda_ok(cudaStreamSynchronize(d.stream), "synchronizing the vision-head upload") &&
         d.blas_ok(cublasSetWorkspace(d.blas, d.arena + d.wo.blas, kBlasBytes), "giving vision cuBLAS its workspace");
    if (!ok) err = d.err;
    return ok;
}

void PixtralCudaEncoder::detach() {
    Impl& d = *impl_;
    if (d.stream) cudaStreamSynchronize(d.stream);
    if (d.copy_stream) cudaStreamSynchronize(d.copy_stream);
    d.arena = nullptr;
    d.bytes = 0;
    d.max_visual = 0;
    d.chunk = 0;
}

bool PixtralCudaEncoder::encode(const std::vector<float>& patches, const PixtralPlan& plan, std::vector<float>& out,
                                const PixtralTapFn& tap) {
    Impl& d = *impl_;
    d.err.clear();
    if (d.arena == nullptr || d.mp == nullptr) return d.fail("the Pixtral encoder is not attached");
    const Hparams& h = d.hp;
    const int E = h.embd, F = h.ffn, P = h.proj;
    const int gx = plan.gx, gy = plan.gy;
    if (gx <= 0 || gy <= 0 || (gx & 1) || (gy & 1) || gx * h.patch != plan.canvas.w || gy * h.patch != plan.canvas.h ||
        plan.visual() > d.max_visual)
        return d.fail("invalid Pixtral image plan");
    const int n = gx * gy, m = n / 4, PV = 3 * h.patch * h.patch;
    if ((int64_t) patches.size() != (int64_t) n * PV) return d.fail("the patch input has the wrong length");
    const int chunk = std::min(d.chunk, n);
    float* x = d.at<float>(d.wo.x);
    float* g = d.at<float>(d.wo.g);
    float* output = d.at<float>(d.wo.out);
    __nv_bfloat16* patchbf = d.at<__nv_bfloat16>(d.wo.patchbf);
    __nv_bfloat16* act = d.at<__nv_bfloat16>(d.wo.act);
    __nv_bfloat16* hidden = act + (size_t) n * E;
    __half* qh = d.at<__half>(d.wo.q);
    __half* kh = d.at<__half>(d.wo.k);
    __half* vh = d.at<__half>(d.wo.v);
    const void* patch_w = d.arena + d.ho.patch;
    const void* merge_w = d.arena + d.ho.merge;
    const void* adain_w = d.arena + d.ho.adain;
    const void* adaout_w = d.arena + d.ho.adaout;
    const __nv_bfloat16* lnpre = (const __nv_bfloat16*) (d.arena + d.ho.lnpre);
    const __nv_bfloat16* premm = (const __nv_bfloat16*) (d.arena + d.ho.premm);
    const float* freq = (const float*) (d.arena + d.ho.freq);

    bool ok = d.cuda_ok(cudaMemcpyAsync(x, patches.data(), (size_t) n * PV * 4, cudaMemcpyHostToDevice, d.stream),
                        "uploading image patches");
    if (ok) {
        pix_to_bf16(x, patchbf, (size_t) n * PV, d.stream);
        ok = d.gemm(patchbf, patch_w, x, n, E, PV, "the vision patch embedding") &&
             (pix_rmsnorm_f32(x, lnpre, n, h.eps, d.stream), true) &&
             d.tap_copy(tap, "embed", x, (size_t) n * E);
    }

    if (ok) ok = d.queue_layer(0);
    for (int layer = 0; ok && layer < h.layers; ++layer) {
        const int slot = layer & 1;
        char* lw = d.arena + (slot == 0 ? d.wo.layer0 : d.wo.layer1);
        const __nv_bfloat16* an = (const __nv_bfloat16*) (lw + d.lo.an);
        const __nv_bfloat16* fn = (const __nv_bfloat16*) (lw + d.lo.fn);
        const void* wq = lw + d.lo.q;
        const void* wk = lw + d.lo.k;
        const void* wv = lw + d.lo.v;
        const void* wo = lw + d.lo.wo;
        const void* w1 = lw + d.lo.w1;
        const void* w2 = lw + d.lo.w2;
        const void* w3 = lw + d.lo.w3;
        ok = d.cuda_ok(cudaStreamWaitEvent(d.stream, d.copied[slot], 0), "waiting for a vision layer");
        if (!ok) break;

        pix_rmsnorm_bf16(x, an, act, n, h.eps, d.stream);
        // The three q/k/v products have disjoint output rows but identical input rows.  Running them as three chunks
        // keeps the product tile small without giving up the tensor-core width.
        for (int r0 = 0; ok && r0 < n; r0 += chunk) {
            const int rows = std::min(chunk, n - r0);
            const __nv_bfloat16* xr = act + (size_t) r0 * E;
            ok = d.gemm(xr, wq, g, rows, E, E, "vision wq") &&
                 d.gemm(xr, wk, g + (size_t) rows * E, rows, E, E, "vision wk") &&
                 d.gemm(xr, wv, g + (size_t) rows * 2 * E, rows, E, E, "vision wv");
            if (!ok) break;
            pix_qkv_epilogue(g, freq, qh, kh, vh, n, r0, rows, gx, d.stream);
        }
        if (!ok) break;
        ok = d.attention(n);
        for (int r0 = 0; ok && r0 < n; r0 += chunk) {
            const int rows = std::min(chunk, n - r0);
            ok = d.gemm(act + (size_t) r0 * E, wo, g, rows, E, E, "vision attention output") &&
                 d.add_rows(x + (size_t) r0 * E, g, rows * E, "vision attention residual");
        }
        if (!ok) break;
        ok = d.tap_copy(tap, d.numbered("ffn_inp", layer).c_str(), x, (size_t) n * E);
        if (!ok) break;

        pix_rmsnorm_bf16(x, fn, act, n, h.eps, d.stream);
        for (int r0 = 0; ok && r0 < n; r0 += chunk) {
            const int rows = std::min(chunk, n - r0);
            const __nv_bfloat16* xr = act + (size_t) r0 * E;
            ok = d.gemm(xr, w1, g, rows, F, E, "vision feed-forward gate") &&
                 d.gemm(xr, w3, g + (size_t) rows * F, rows, F, E, "vision feed-forward up");
            if (!ok) break;
            pix_silu_gate(g, hidden + (size_t) r0 * F, rows, F, d.stream);
            ok = d.gemm(hidden + (size_t) r0 * F, w2, g, rows, E, F, "vision feed-forward down") &&
                 d.add_rows(x + (size_t) r0 * E, g, rows * E, "vision feed-forward residual");
        }
        if (!ok) break;
        ok = d.tap_copy(tap, d.numbered("layer_out", layer).c_str(), x, (size_t) n * E);
        ok = ok && d.cuda_ok(cudaEventRecord(d.done[slot], d.stream), "recording a finished vision layer");
        if (ok && layer + 1 < h.layers) ok = d.queue_layer(layer + 1);
    }

    if (ok) {
        pix_rmsnorm_bf16(x, premm, act, n, h.eps, d.stream);
        ok = d.tap_copy_bf16(tap, "post_ln", act, (size_t) n * E);
    }
    if (ok) {
        __nv_bfloat16* merge_in = (__nv_bfloat16*) d.at<void>(d.wo.score);
        __nv_bfloat16* gelu = (__nv_bfloat16*) d.at<void>(d.wo.prob);
        pix_merge_input(act, merge_in, gx, m, d.stream);
        // The transformer chunks rows through g; the merger and adapter must do the same.  At the square canvas
        // m is 3025 rows while the transformer chunk is 2048, so one unchunked product here would run past g.
        for (int m0 = 0; ok && m0 < m; m0 += chunk) {
            const int rows = std::min(chunk, m - m0);
            ok = d.gemm(merge_in + (size_t) m0 * 4 * E, merge_w, g, rows, E, 4 * E, "the patch merger");
            if (!ok) break;
            pix_to_bf16(g, hidden + (size_t) m0 * E, (size_t) rows * E, d.stream);
            ok = d.gemm(hidden + (size_t) m0 * E, adain_w, g, rows, P, E, "the vision adapter input");
            if (!ok) break;
            pix_gelu_tanh(g, gelu + (size_t) m0 * P, (size_t) rows * P, d.stream);
            ok = d.gemm(gelu + (size_t) m0 * P, adaout_w, output + (size_t) m0 * P, rows, P, P,
                        "the vision adapter output");
        }
    }

    if (ok) {
        out.resize((size_t) m * P);
        ok = d.cuda_ok(cudaMemcpyAsync(out.data(), output, out.size() * 4, cudaMemcpyDeviceToHost, d.stream),
                       "copying the vision embeddings") &&
             d.cuda_ok(cudaStreamSynchronize(d.stream), "synchronizing the vision encoder");
        if (ok && tap) tap("out", out.data(), out.size());
    } else {
        cudaStreamSynchronize(d.stream);
    }
    cudaStreamSynchronize(d.copy_stream);
    return ok;
}

size_t PixtralCudaEncoder::device_bytes() const { return impl_->bytes; }
std::string PixtralCudaEncoder::last_error() const { return impl_->err; }

}  // namespace basalt::vision
