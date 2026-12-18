// src/models/nemochonk/pack_test.cpp - open_pack against the real converted pack (no GPU: the header, the meta and
// the layout sections only).  NEMOCHONK_PACK points at the .basalt file; unset, the test skips with a pass.
#include "models/nemochonk/pack.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace basalt::models::nemochonk;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    const char* path = std::getenv("NEMOCHONK_PACK");
    if (!path || !*path) {
        std::printf("nemochonk pack test: NEMOCHONK_PACK unset, skipping the real-pack validation\n");
        return 0;
    }
    Pack p;
    std::string err;
    if (!open_pack(path, p, err)) {
        std::printf("FAIL: open_pack: %s\n", err.c_str());
        return 1;
    }
    const Geometry& g = p.geo;
    check(g.n_blocks == 40, "40 blocks, got " + std::to_string(g.n_blocks));
    check(g.n_sublayers == 72, "72 sublayers, got " + std::to_string(g.n_sublayers));
    check(g.pattern == kNanoPattern, "the pattern is the verified NemoChonk-Nano one");
    check(g.n_embd == 3072, "width 3072");
    check(g.n_vocab == 262144, "vocab 262144, got " + std::to_string(g.n_vocab));
    check(g.context_length == 1048576, "the trained 1 MiB context");
    check(g.attn_heads == 16 && g.attn_kv_heads == 1 && g.head_dim == 256, "the sparse-MQA shape 16 x 256, one KV head");
    check(g.idx_heads == 4 && g.idx_dim == 128 && g.idx_top_k == 2048, "the indexer 4 x 128, top-2048");
    check(g.gdp_heads == 24 && g.gdp_key_dim == 128 && g.gdp_value_dim == 64, "the GDP shape 24 heads, 128 keys, 64 values");
    check(g.gdp_conv_kernel == 4 && g.gdp_householder == 3, "conv width 4, 3 householder reflections");
    check(g.streams == 3 && g.max_forget == 0.1f, "three streams, max forget 0.1");
    check(g.n_expert == 512 && g.n_used == 10 && g.n_ff_exp == 4096 && g.n_latent == 768 && g.n_shared == 1,
          "the latent MoE 512 experts, top-10, ff 4096, latent 768, one shared");
    check(g.expert_weights_scale == 3.16f, "the router's 3.16 scale");
    check(g.activation_clamp == 16.0f, "the clamped-relu2 scale 16");
    check(g.mtp_layers == 1 && g.mtp_depth == 3, "the MTP tree: one layer, depth 3");

    check((int) p.tensors.size() == 1160, "1160 tensors, got " + std::to_string(p.tensors.size()));
    check(p.experts.size() == 40, "the expert table spans the 40 blocks");
    int moe = 0;
    for (const ExpertLayer& e : p.experts) {
        if (e.block < 0) continue;
        ++moe;
        check(e.blob_bytes == expert_blob_bytes(g.n_latent, g.n_ff_exp), "the expert blob is the latent geometry's");
        check(e.blob_bytes == 3342336, "the blob is 3,342,336 bytes (the converted pack's), got " +
                                       std::to_string(e.blob_bytes));
    }
    check(moe == 28, "28 MoE blocks carry experts, got " + std::to_string(moe));
    check(p.experts[3].block == 3 && p.experts[4].block == 4 && p.experts[0].block == -1,
          "blocks 3 and 4 hold the first MoE layers, block 0 none");
    check(!p.experts_range.empty() && p.experts_range.bytes == 47915728896ull,
          "the experts section is the converted 44.6 GiB");
    check(!p.mtp_experts_range.empty() && p.mtp_experts.block == 0, "the MTP layer's experts are present");
    check(!p.mtp_gguf.empty() && !p.vision.empty(), "the mtp/gguf and vision/mmproj sections are present");

    // spot-check the tensor table: the types the conversion contract fixes
    if (const TensorRef* t = p.find("blk.4.gate.weight")) {
        check(t->type == 30, "the router gate is BF16 in the pack (the fp32 matmul widens exactly)");
    } else {
        check(false, "blk.4.gate.weight present");
    }
    if (const TensorRef* t = p.find("blk.4.router_biases")) {
        check(t->type == 0 && t->bytes == 512 * 4, "router_biases is F32 [512]");
    } else {
        check(false, "blk.4.router_biases present");
    }
    if (const TensorRef* t = p.find("blk.3.attention.wq.qscale_weight")) {
        check(t->type == 0, "the qscale tables are F32");
    } else {
        check(false, "blk.3.attention.wq.qscale_weight present");
    }
    if (const TensorRef* t = p.find("wide_residual_readout.read_logit")) {
        check(t->type == 30 && t->bytes == 6, "the final readout logit is the bf16 [3]");
    } else {
        check(false, "wide_residual_readout.read_logit present");
    }

    if (failures == 0) std::printf("nemochonk pack test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
