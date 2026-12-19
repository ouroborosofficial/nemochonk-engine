// src/vision/pixtral.cpp - the Pixtral image grid arithmetic.
#include "basalt/vision/pixtral.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::vision {

namespace {

int py_round(double x) {
    const double lo = std::floor(x), frac = x - lo;
    if (frac < 0.5) return (int) lo;
    if (frac > 0.5) return (int) lo + 1;
    const long long whole = (long long) lo;
    return (int) lo + (int) (whole & 1ll);
}

int ceil_div(int a, int b) { return (a - 1) / b + 1; }   // positive arguments, exactly Python's (a - 1) // b + 1

int clampi(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }

// OpenCV's INTER_CUBIC coefficient curve (A=-0.75), evaluated in fp32 exactly as imgproc/resize does.
void cubic_coeffs(float x, float c[4]) {
    constexpr float A = -0.75f;
    c[0] = ((A * (x + 1.0f) - 5.0f * A) * (x + 1.0f) + 8.0f * A) * (x + 1.0f) - 4.0f * A;
    c[1] = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    const float z = 1.0f - x;
    c[2] = ((A + 2.0f) * z - (A + 3.0f)) * z * z + 1.0f;
    c[3] = 1.0f - c[0] - c[1] - c[2];
}

struct ResizeTab {
    int base = 0;
    float a[4] = {};
};

std::vector<ResizeTab> cubic_tabs(int src_n, int dst_n) {
    std::vector<ResizeTab> tab((size_t) dst_n);
    // OpenCV computes the destination/source ratio first and then its reciprocal, both in double precision.
    const double inv_scale = (double) dst_n / (double) src_n;
    const double scale = 1.0 / inv_scale;   // source pixels per destination pixel
    for (int i = 0; i < dst_n; ++i) {
        float f = (float) (((double) i + 0.5) * scale - 0.5);
        const int base = (int) std::floor(f);
        f -= (float) base;
        tab[(size_t) i].base = base;
        cubic_coeffs(f, tab[(size_t) i].a);
    }
    return tab;
}

}  // namespace

bool pixtral_plan(int w, int h, const Hparams& hp, PixtralPlan& plan, std::string& err) {
    plan = {};
    if (w <= 0 || h <= 0) {
        err = "an empty image";
        return false;
    }
    if (hp.image_size <= 0 || hp.patch <= 0 || hp.merge <= 0 || hp.image_size % (hp.patch * hp.merge) != 0) {
        err = "invalid Pixtral projector geometry";
        return false;
    }
    int sw = w, sh = h;
    const double ratio = std::max((double) h / (double) hp.image_size, (double) w / (double) hp.image_size);
    if (ratio > 1.0) {
        sw = std::max(1, py_round((double) w / ratio));
        sh = std::max(1, py_round((double) h / ratio));
    }
    const int cell = hp.patch * hp.merge;
    plan.ow = ceil_div(sw, cell);
    plan.oh = ceil_div(sh, cell);
    plan.canvas = {plan.ow * cell, plan.oh * cell};
    plan.gx = plan.canvas.w / hp.patch;
    plan.gy = plan.canvas.h / hp.patch;
    return true;
}

int pixtral_max_visual(const Hparams& hp) {
    if (hp.image_size <= 0 || hp.patch <= 0 || hp.merge <= 0) return 0;
    const int side = hp.image_size / (hp.patch * hp.merge);
    return side * side;
}

bool pixtral_prepare(const Image& src, const Hparams& hp, PixtralPlan& plan, std::vector<float>& patches,
                     std::string& err) {
    patches.clear();
    if (!pixtral_plan(src.w, src.h, hp, plan, err)) return false;
    if ((int64_t) src.rgb.size() != (int64_t) src.w * src.h * 3) {
        err = "the decoded image's RGB byte count does not match its dimensions";
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        if (!(hp.std[c] > 0.0f)) {
            err = "the Pixtral projector has an invalid normalization std";
            return false;
        }
    }

    const int sw = src.w, sh = src.h;
    const int dw = plan.canvas.w, dh = plan.canvas.h;
    const std::vector<ResizeTab> xt = cubic_tabs(sw, dw);
    const std::vector<ResizeTab> yt = cubic_tabs(sh, dh);

    // Horizontal-pass rows are computed once and kept in a four-row ring.  The vertical window moves monotonically,
    // so this is OpenCV's resize order without materializing a potentially huge full-height intermediate image.
    std::vector<float> ring[4];
    int ring_row[4] = {-1, -1, -1, -1};
    const size_t row_floats = (size_t) dw * 3;
    for (auto& r : ring) r.resize(row_floats);
    const auto horizontal_row = [&](int y, const float*& row) {
        const int slot = y & 3;
        if (ring_row[slot] != y) {
            float* out = ring[slot].data();
            const uint8_t* in = src.rgb.data() + (size_t) y * sw * 3;
            for (int x = 0; x < dw; ++x) {
                const ResizeTab& t = xt[(size_t) x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        const int xx = clampi(t.base - 1 + j, 0, sw - 1);
                        v += (float) in[(size_t) xx * 3 + c] * t.a[j];
                    }
                    out[(size_t) x * 3 + c] = v;
                }
            }
            ring_row[slot] = y;
        }
        row = ring[slot].data();
    };

    std::vector<float> canvas((size_t) dw * dh * 3);
    for (int y = 0; y < dh; ++y) {
        const ResizeTab& t = yt[(size_t) y];
        const float* rows[4] = {};
        for (int j = 0; j < 4; ++j) {
            const int yy = clampi(t.base - 1 + j, 0, sh - 1);
            horizontal_row(yy, rows[j]);
        }
        float* out = canvas.data() + (size_t) y * row_floats;
        for (size_t i = 0; i < row_floats; ++i) {
            out[i] = rows[0][i] * t.a[0] + rows[1][i] * t.a[1] + rows[2][i] * t.a[2] + rows[3][i] * t.a[3];
        }
    }

    const int p = hp.patch;
    const int pv = p * p;
    patches.resize((size_t) plan.patches() * 3 * pv);
    for (int py = 0; py < plan.gy; ++py) {
        for (int px = 0; px < plan.gx; ++px) {
            float* dst = patches.data() + ((size_t) py * plan.gx + px) * 3 * pv;
            for (int c = 0; c < 3; ++c) {
                for (int iy = 0; iy < p; ++iy) {
                    for (int ix = 0; ix < p; ++ix) {
                        const int x = px * p + ix, y = py * p + iy;
                        const float v = canvas[((size_t) y * dw + x) * 3 + c] / 255.0f;
                        dst[((size_t) c * p + iy) * p + ix] = (v - hp.mean[c]) / hp.std[c];
                    }
                }
            }
        }
    }
    return true;
}

}  // namespace basalt::vision
