// src/models/nemochonk/session_vision.cpp - the NemoChonk/Pixtral image path: reference preprocessing, the
// streaming vision encoder's transient VRAM loan, break/end embedding splice rows, and embedding-row prefill.
#include "models/nemochonk/session.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/nemochonk/expert_stream.h"

#include <algorithm>
#include <cstring>

namespace basalt::models::nemochonk {

namespace {

constexpr int kTypeBf16 = 30;

float f32_of_bf16(uint16_t x) {
    const uint32_t u = (uint32_t) x << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// One row of token_embd.weight as exact fp32 widenings of its BF16 values.  The break/end rows spliced between
// visual rows must be bit-identical to the rows an ordinary token lookup would have produced.
bool read_token_embedding(NemoModel& m, int32_t token, std::vector<float>& out, std::string& err) {
    const Geometry& g = m.geo();
    const int H = g.n_embd;
    const TensorRef* embd = m.pack().find("token_embd.weight");
    if (embd == nullptr || embd->type != kTypeBf16 || embd->bytes != (uint64_t) g.n_vocab * H * 2) {
        err = "token_embd.weight is not the resident-file BF16 [vocab,hidden] table";
        return false;
    }
    if (token < 0 || token >= g.n_vocab) {
        err = "image token id " + std::to_string(token) + " is outside the vocabulary";
        return false;
    }
    std::vector<uint16_t> host((size_t) H);
    const uint64_t row_bytes = (uint64_t) H * 2;
    if (!platform::pread_all(m.embd_fd(), host.data(), row_bytes, embd->offset + (uint64_t) token * row_bytes)) {
        err = "cannot read token embedding row " + std::to_string(token);
        return false;
    }
    out.resize((size_t) H);
    for (int i = 0; i < H; ++i) out[(size_t) i] = f32_of_bf16(host[(size_t) i]);
    return true;
}

}  // namespace

model::Result NemoSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                        model::ImageGrid& grid) {
    rows.clear();
    n_rows = 0;
    grid = {};
    if (!m_.vision_enabled()) return {model::Status::NotImplemented, "nemochonk: started without --vision"};
    if (data == nullptr || bytes == 0) return {model::Status::Error, "nemochonk: an empty image"};

    std::string err;
    core::OnDevice here(m_.device());
    if (!m_.open_vision(err)) return {model::Status::Error, "nemochonk vision: " + err};
    const vision::Hparams& hp = m_.vision_projector().hp();

    // Decode and resize/patchify on the host before touching the card: a large image's seconds of CPU work do not
    // needlessly hold the expert cache's VRAM loan.
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha))
        return {model::Status::Error, "nemochonk image: " + err};
    if (!alpha.empty()) {
        // mistral-common converts to RGB over an opaque white background before resizing.
        for (size_t i = 0; i < (size_t) img.w * img.h; ++i) {
            const int a = alpha[i];
            for (int c = 0; c < 3; ++c)
                img.rgb[i * 3 + c] = (uint8_t) ((img.rgb[i * 3 + c] * a + 255 * (255 - a) + 127) / 255);
        }
    }
    vision::PixtralPlan plan;
    std::vector<float> patches;
    if (!vision::pixtral_prepare(img, hp, plan, patches, err)) return {model::Status::Error, "nemochonk image: " + err};

    // The encoder arena is transient.  Prefer free memory when the configured reserve still remains; otherwise drop
    // the dynamic expert LRU (a cache, never correctness state) and take its contiguous bytes for this ENC command.
    const auto lend_dynamic = [&](std::string& lend_err) -> bool {
        ExpertStream* es = m_.expert_stream();
        if (es == nullptr || !es->enabled() || es->dynamic_bytes() == 0 || es->dynamic_lent()) return true;
        vision_gate_ = std::unique_lock<std::mutex>(es->gate());
        if (!es->lend_dynamic(lend_err)) {
            vision_gate_.unlock();
            return false;
        }
        vision_lent_ = true;
        return true;
    };
    if (!m_.vision_attached()) {
        size_t free_b = 0, total_b = 0;
        bool need_loan = true;
        if (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) {
            (void) total_b;
            const uint64_t need = (uint64_t) m_.vision_workspace_bytes() + m_.vram_reserve_bytes();
            need_loan = (uint64_t) free_b < need;
        }
        if (need_loan && !lend_dynamic(err)) {
            release_vision_loan();
            return {model::Status::Error, "nemochonk vision: " + err};
        }
        if (!m_.attach_vision(err)) {
            // cudaMemGetInfo's byte count says nothing about the one contiguous block the arena needs.  If the first
            // attempt did not use the expert-cache loan, retry after it before refusing the picture.
            if (!vision_lent_) {
                err.clear();
                if (!lend_dynamic(err)) {
                    release_vision_loan();
                    return {model::Status::Error, "nemochonk vision: " + err};
                }
                err.clear();
            }
            if (!m_.attach_vision(err)) {
                release_vision_loan();
                return {model::Status::Error, "nemochonk vision: " + err};
            }
        }
    }

    std::vector<float> visual;
    if (!m_.vision_encoder().encode(patches, plan, visual)) {
        err = m_.vision_encoder().last_error();
        if (err.empty()) err = "the Pixtral encoder failed";
        release_vision_loan();
        return {model::Status::Error, "nemochonk vision: " + err};
    }
    const int H = m_.geo().n_embd;
    if ((int64_t) visual.size() != (int64_t) plan.visual() * H) {
        release_vision_loan();
        return {model::Status::Error, "nemochonk vision: the encoder returned the wrong row count"};
    }

    std::vector<float> br, end;
    if (!read_token_embedding(m_, hp.image_break, br, err) || !read_token_embedding(m_, hp.image_end, end, err)) {
        release_vision_loan();
        return {model::Status::Error, "nemochonk vision: " + err};
    }

    // Reference sequence order per merged grid row: ow visual adapter rows then one row-end position.  The final
    // row-end is [IMG_END], the others [IMG_BREAK].  Basalt splices every row externally, so copying these two token
    // embeddings preserves the exact vector sequence even though the prompt uses pad ids throughout the block.
    rows.resize((size_t) plan.rows() * H);
    for (int y = 0; y < plan.oh; ++y) {
        float* dst = rows.data() + (size_t) y * (plan.ow + 1) * H;
        const float* src = visual.data() + (size_t) y * plan.ow * H;
        std::copy(src, src + (size_t) plan.ow * H, dst);
        const std::vector<float>& tail = y + 1 == plan.oh ? end : br;
        std::copy(tail.begin(), tail.end(), dst + (size_t) plan.ow * H);
    }
    n_rows = plan.rows();
    grid = {plan.ow, plan.oh};
    return {};
}

void NemoSession::release_vision_loan() {
    core::OnDevice here(m_.device());
    if (stream_ != nullptr) (void) cudaStreamSynchronize(stream_);
    m_.release_vision();
    if (vision_lent_) {
        if (ExpertStream* es = m_.expert_stream(); es != nullptr && es->enabled()) {
            std::string err;
            if (!es->reclaim_dynamic(err))
                basalt::log::warn("basalt nemochonk", "the dynamic expert cache stays closed after vision: %s", err.c_str());
        }
        vision_lent_ = false;
    }
    if (vision_gate_.owns_lock()) vision_gate_.unlock();
}

void NemoSession::images_done() {
    release_vision_loan();
}

model::Result NemoSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) {
    if (rows == nullptr || n_rows <= 0) return {model::Status::Error, "nemochonk: an empty image embedding block"};
    if (pos < 0 || pos + n_rows > ctx_) return {model::Status::Refused, "nemochonk: the image passes the context"};
    const int32_t image_token = m_.vision_enabled() && m_.vision_projector().hp().image_token > 0
                                    ? m_.vision_projector().hp().image_token
                                    : 0;
    if (image_token <= 0) return {model::Status::Error, "nemochonk: started without --vision"};

    // The same mixed-text path as a request's surrounding tokens: one [IMG] pad id stands behind every row for
    // token-state validation and the id-based MTP prefix, while the embedding row itself overrides what enters the
    // transformer.
    std::vector<int32_t> ids((size_t) n_rows, image_token);
    model::PrefillImageSpan span;
    span.pos = pos;
    span.rows = rows;
    span.n_rows = n_rows;
    span.grid = grid;
    model::PrefillRequest req;
    req.tokens = ids.data();
    req.n_tokens = n_rows;
    req.pos = pos;
    req.total_tokens = n_rows;
    req.images = &span;
    req.n_images = 1;
    return prefill_chunk(req);
}

}  // namespace basalt::models::nemochonk
