// basalt/vision/pixtral.hpp - the Pixtral patch-merge vision tower: 14-pixel patches, no learned positions,
// 2D rotary attention, a 2x2 patch merger and a two-product language adapter.
//
// The tensors stay in the projector file's mapping.  The CUDA encoder copies only the small head into its device
// region; the 30 transformer layers stream through two layer slots while they run, so the region is hundreds of
// MiB rather than the tower's multi-GiB weight image.
#pragma once

#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::vision {

inline constexpr const char* kPixtralProjector = "nemochonk_patch_merge";

/// A picture's encoder canvas and token grid.  The canvas is whole merge cells (patch * merge pixels a side);
/// `visual` rows come out of the adapter, while `rows` is the prompt block with one row-end position per line.
struct PixtralPlan {
    Size canvas;
    int gx = 0, gy = 0;       ///< patch grid
    int ow = 0, oh = 0;       ///< merged-token grid
    int patches() const { return gx * gy; }
    int visual() const { return ow * oh; }
    int rows() const { return (ow + 1) * oh; }
};

/// Mistral's image sizing: scale the long side to at most hp.image_size with Python's round-to-even, then ceil each
/// side independently to whole patch*merge cells.  False with `err` for an empty or impossible projector geometry.
bool pixtral_plan(int w, int h, const Hparams& hp, PixtralPlan& plan, std::string& err);

/// The largest merged-token count of the projector's square canvas.
int pixtral_max_visual(const Hparams& hp);

/// Mistral's input preparation: resize the decoded RGB picture straight to `plan.canvas` with OpenCV-compatible
/// float32 INTER_CUBIC (A=-0.75, four taps, clamped edges, no anti-alias widening), normalize by 255 and hp.mean/std,
/// and emit raster-order patch rows [patches][3*patch*patch] in channel-row-column order.  `plan` is recomputed from
/// the source size; the canvas is exact, so there is no padding image.
bool pixtral_prepare(const Image& src, const Hparams& hp, PixtralPlan& plan, std::vector<float>& patches,
                     std::string& err);

using PixtralTapFn = std::function<void(const std::string& name, const float* data, size_t n)>;

/// The CPU reference encoder.  fp32 activations; `round_bf16` rounds each product input to bf16, as the CUDA path does.
class PixtralCpuEncoder {
public:
    /// `mp` must outlive the encoder.  threads <= 0: all cores.
    bool init(const Mmproj& mp, int threads, bool round_bf16, std::string& err);
    /// patches: [plan.patches()][3 * patch * patch], channel-row-column, patches in raster order.  out:
    /// [plan.visual()][hp.proj].
    bool encode(const std::vector<float>& patches, const PixtralPlan& plan, std::vector<float>& out,
                const PixtralTapFn& tap = {});

private:
    struct Layer {
        const uint16_t *an = nullptr, *fn = nullptr;
        const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        const uint16_t *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    };
    const Mmproj* mp_ = nullptr;
    int threads_ = 1;
    bool round_ = false;
    const uint16_t *patch_w_ = nullptr, *ln_pre_ = nullptr, *pre_mm_ = nullptr;
    const uint16_t *merge_w_ = nullptr, *adapter_in_ = nullptr, *adapter_out_ = nullptr;
    std::vector<Layer> layers_;
};

/// The CUDA encoder.  `open` validates the projector and keeps borrowing its tensors (`mp` must outlive the encoder);
/// `attach` places the head, two layer slots and the work buffers in one caller-supplied device region.  The layer
/// weights are copied from the host mapping through those slots on every encode, overlapped with the layer before.
class PixtralCudaEncoder {
public:
    PixtralCudaEncoder();
    ~PixtralCudaEncoder();
    PixtralCudaEncoder(const PixtralCudaEncoder&) = delete;
    PixtralCudaEncoder& operator=(const PixtralCudaEncoder&) = delete;

    bool open(const Mmproj& mp, std::string& err);
    bool create(std::string& err);
    /// Device bytes needed for `max_visual` merged tokens (the largest picture is pixtral_max_visual).
    size_t arena_bytes(int max_visual) const;
    bool attach(void* arena, size_t bytes, int max_visual, std::string& err);
    void detach();

    /// As PixtralCpuEncoder::encode.  The output copy is synchronous.
    bool encode(const std::vector<float>& patches, const PixtralPlan& plan, std::vector<float>& out,
                const PixtralTapFn& tap = {});

    size_t device_bytes() const;
    std::string last_error() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::vision
