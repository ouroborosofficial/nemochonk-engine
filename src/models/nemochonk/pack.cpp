// src/models/nemochonk/pack.cpp - reads the NemoChonk pack's meta section: the geometry from gguf_kv, the tensor
// table, the experts layouts of the trunk and the MTP layer, and the side GGUF ranges.
#include "models/nemochonk/pack.hpp"

#include "basalt/model/pack_json.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace basalt::models::nemochonk {

namespace {

using core::Json;
using namespace basalt::model::pack_json;

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ2_K = 10;
constexpr int kTypeQ3_K = 11;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeBf16 = 30;
constexpr int kTypeMxfp4 = 39;

bool supported_expert_type(int t) {
    if (kernels::cpu::exl3_supported(t)) return true;
    return ggml_row_bytes(t, 256) > 0 && t != kTypeBf16 && t != kTypeF32;
}

bool dense_quant_allowed(const std::string& name) {
    // 2D projection matrices that may be stored in Q8_0 (or Q6_K) in quantized packs.
    auto ends = [&](const char* suf) {
        const size_t n = std::strlen(suf);
        return name.size() >= n && name.compare(name.size() - n, n, suf) == 0;
    };
    return name == "output.weight" ||
           ends("attention.wq.weight") || ends("attention.wk.weight") ||
           ends("attention.wv.weight") || ends("attention.wo.weight") ||
           ends("attention.wo_gate.weight") || ends("attention.indexer.wq_b.weight") ||
           ends("shared_experts.w1.weight") || ends("shared_experts.w2.weight") ||
           ends("ffn.ffn.w1.weight") || ends("ffn.ffn.w2.weight") ||
           ends("routed_expert_down_proj.weight") || ends("routed_expert_up_proj.weight");
}

const Json* kv_of(const Json& meta, const char* key) {
    const Json* gk = meta.get("gguf_kv");
    return gk ? gk->get(key) : nullptr;
}

// the geometry keys are the converter's "nemochonk."-prefixed gguf_kv entries
double kv_num(const Json& meta, const char* suffix, double d = 0) {
    return num_or(kv_of(meta, (std::string("nemochonk.") + suffix).c_str()), d);
}

// Parses one experts.layout v5 text: "<label> <gu_type> <d_type> <offset> <blob_bytes>" a line, one per MoE layer,
// with the header "# experts v5: ... nemochonk blob=w1(up)|w2(down), non-gated)".  `labels` are the labels the
// layout must carry, in any order (the trunk's MoE block indices, or {0} for the MTP layer).
bool parse_expert_layout(const std::vector<uint8_t>& text, const std::vector<int>& labels, uint64_t section_bytes,
                         int n_expert, std::vector<ExpertLayer>& out, std::string& err) {
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    int version = 0, seen = 0;
    std::vector<uint8_t> has(labels.size(), 0);
    out.clear();
    out.resize(labels.size());
    uint64_t prev_end = 0;
    bool contiguous = true;
    while (std::getline(in, line)) {
        if (line.rfind("# experts v", 0) == 0) version = std::atoi(line.c_str() + 11);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long label = -1, gu = -1, d = -1;
        unsigned long long off = 0, blob = 0;
        if (!(ls >> label >> gu >> d >> off >> blob) || blob == 0) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        size_t slot = labels.size();
        for (size_t i = 0; i < labels.size(); ++i)
            if (labels[i] == (int) label) slot = i;
        if (slot == labels.size()) {
            err = "experts.layout: layer label " + std::to_string(label) + " is not a MoE layer of this model";
            return false;
        }
        if (has[slot]) {
            err = "experts.layout: duplicate layer " + std::to_string(label);
            return false;
        }
        if (!supported_expert_type((int) gu) || !supported_expert_type((int) d)) {
            err = "experts.layout: layer " + std::to_string(label) + " types " + std::to_string(gu) + "/" +
                  std::to_string(d) + ": unsupported ggml expert quant type";
            return false;
        }
        if ((uint64_t) off > section_bytes || blob * (uint64_t) n_expert > section_bytes - (uint64_t) off) {
            err = "experts.layout: layer " + std::to_string(label) + " runs past the end of experts";
            return false;
        }
        has[slot] = 1;
        out[slot] = {(int) label, (int) gu, (int) d, (uint64_t) off, (uint64_t) blob};
        if ((uint64_t) off != prev_end) contiguous = false;
        prev_end = (uint64_t) off + blob * (uint64_t) n_expert;
        ++seen;
    }
    if ((size_t) seen != labels.size()) {
        err = "experts.layout lists " + std::to_string(seen) + " layers, the model has " + std::to_string(labels.size());
        return false;
    }
    if (version != 5) {
        err = "experts.layout: version " + std::to_string(version) + ", the NemoChonk converter writes v5";
        return false;
    }
    if (!contiguous) {
        err = "experts.layout: the layers do not tile the experts section contiguously";
        return false;
    }
    return true;
}

}  // namespace

uint64_t ggml_row_bytes(int type, int n) {
    if (n <= 0) return 0;
    auto mult = [&](int bs, uint64_t ts) -> uint64_t {
        return (n % bs == 0) ? (uint64_t) (n / bs) * ts : 0;
    };
    switch (type) {
        case 0:  return (uint64_t) n * 4;     // F32
        case 8:  return mult(32, 34);         // Q8_0
        case 9:  return mult(32, 36);         // Q8_1
        case 10: return mult(256, 84);        // Q2_K
        case 11: return mult(256, 110);       // Q3_K
        case 12: return mult(256, 144);       // Q4_K
        case 13: return mult(256, 176);       // Q5_K
        case 14: return mult(256, 210);       // Q6_K
        case 15: return mult(256, 292);       // Q8_K
        case 16: return mult(256, 66);        // IQ2_XXS
        case 17: return mult(256, 74);        // IQ2_XS
        case 18: return mult(256, 98);        // IQ3_XXS
        case 21: return mult(256, 110);       // IQ3_S
        case 22: return mult(256, 82);        // IQ2_S
        case 30: return (uint64_t) n * 2;     // BF16
        case 39: return mult(32, 17);         // MXFP4
        case 42: return mult(64, 18);         // Q2_0
        default: return 0;
    }
}

uint64_t expert_blob_bytes_typed(int gu_type, int d_type, int n_latent, int n_ff) {
    if (kernels::cpu::exl3_supported(gu_type) && kernels::cpu::exl3_supported(d_type)) {
        // nemochonk-exl3-nongated-v1: [w1.trellis | w2.trellis] contiguous, then 256 bytes of mul1/descriptor/pad,
        // then the fp16 vector tail [w1.suh | w1.svh | w2.suh | w2.svh], 4 (n_latent + n_ff) bytes.
        if (gu_type != d_type) return 0;   // the v1 layout is fixed-rate across both matrices
        const uint64_t trellis = (uint64_t) kernels::cpu::exl3_matrix_bytes(gu_type, n_latent, n_ff);
        if (trellis == 0) return 0;
        return 2 * trellis + 256 + (uint64_t) (4 * (n_latent + n_ff));
    }
    const uint64_t up_row = ggml_row_bytes(gu_type, n_latent);
    const uint64_t down_row = ggml_row_bytes(d_type, n_ff);
    if (up_row == 0 || down_row == 0) return 0;
    return (uint64_t) n_ff * up_row + (uint64_t) n_latent * down_row;
}

uint64_t expert_blob_bytes(int n_latent, int n_ff) {
    return expert_blob_bytes_typed(kTypeMxfp4, kTypeMxfp4, n_latent, n_ff);
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    p.geo = {};
    p.tensors.clear();
    p.experts.clear();
    p.experts_range = {};
    p.mtp_experts = {};
    p.mtp_experts_range = {};
    p.mtp_gguf = {};
    p.vision = {};
    p.gguf_path.clear();
    if (!p.file.open(path, err, true) || !p.file.load_meta(err)) return false;
    const core::ModelFile::Section* gguf_sec = p.file.find("gguf");
    if (!gguf_sec) {
        err = path + ": missing gguf section";
        return false;
    }
    p.gguf_path = gguf_sec->path;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "nemochonk") {
        err = path + ": not a nemochonk pack";
        return false;
    }
    const Json* tj = meta.get("tensors");
    if (!tj || !tj->is_object()) {
        err = path + ": meta has no tensors";
        return false;
    }

    // ---- geometry: the nemochonk.* gguf_kv keys the converter writes
    Geometry& g = p.geo;
    g.n_blocks = (int) kv_num(meta, "block_count");
    g.n_sublayers = (int) kv_num(meta, "sublayer_count");
    if (const Json* s = kv_of(meta, "nemochonk.layer_pattern"); s && s->is_string()) g.pattern = s->s;
    g.context_length = (int64_t) kv_num(meta, "context_length");
    g.n_embd = (int) kv_num(meta, "embedding_length");
    g.n_vocab = (int) kv_num(meta, "vocab_size");
    g.rms_eps = (float) kv_num(meta, "attention.layer_norm_rms_epsilon", 1e-5);
    g.attn_heads = (int) kv_num(meta, "attention.head_count");
    g.attn_kv_heads = (int) kv_num(meta, "attention.head_count_kv");
    g.head_dim = (int) kv_num(meta, "attention.key_length");
    g.idx_heads = (int) kv_num(meta, "attention.indexer.head_count");
    g.idx_dim = (int) kv_num(meta, "attention.indexer.key_length");
    g.idx_top_k = (int) kv_num(meta, "attention.indexer.top_k");
    g.idx_norm_eps = (float) kv_num(meta, "attention.indexer.layer_norm_epsilon", 1e-6);
    g.gdp_heads = (int) kv_num(meta, "gdp.head_count");
    g.gdp_v_heads = (int) kv_num(meta, "gdp.value_head_count");
    g.gdp_key_dim = (int) kv_num(meta, "gdp.key_length");
    g.gdp_value_dim = (int) kv_num(meta, "gdp.value_length");
    g.gdp_conv_kernel = (int) kv_num(meta, "gdp.conv_kernel_size", 4);
    g.gdp_householder = (int) kv_num(meta, "gdp.householder_count", 3);
    g.streams = (int) kv_num(meta, "residual.stream_count", 3);
    g.max_forget = (float) kv_num(meta, "residual.max_forget", 0.1);
    g.n_expert = (int) kv_num(meta, "expert_count");
    g.n_used = (int) kv_num(meta, "expert_used_count");
    g.n_ff_exp = (int) kv_num(meta, "expert_feed_forward_length");
    g.n_latent = (int) kv_num(meta, "expert_latent_length");
    g.n_shared = (int) kv_num(meta, "expert_shared_count");
    g.expert_weights_scale = (float) kv_num(meta, "expert_weights_scale", 3.16);
    g.activation_clamp = (float) kv_num(meta, "activation_clamp_scale", 16.0);
    g.mtp_layers = (int) kv_num(meta, "mtp.layer_count");
    g.mtp_depth = (int) kv_num(meta, "mtp.depth");
    if (const Json* t = kv_of(meta, "tokenizer.ggml.tokens"); t && t->is_array() && t->count <= (uint64_t) INT_MAX)
        g.n_vocab = (int) t->count;

    if (g.n_blocks <= 0 || g.n_embd <= 0 || g.n_vocab <= 0 || g.n_expert <= 0 || g.n_used <= 0 ||
        g.n_used > g.n_expert || g.n_ff_exp <= 0 || g.n_latent <= 0 || g.streams != 3 || g.pattern.empty()) {
        err = path + ": meta gguf_kv is incomplete or invalid for a nemochonk pack";
        return false;
    }
    if ((int) g.pattern.size() != g.n_sublayers) {
        err = path + ": the layer pattern's length is not nemochonk.sublayer_count";
        return false;
    }
    if (!parse_topology(g.pattern, g.topo, err)) {
        err = path + ": " + err;
        return false;
    }
    if (g.topo.n_blocks() != g.n_blocks) {
        err = path + ": the layer pattern parses to " + std::to_string(g.topo.n_blocks()) + " blocks, nemochonk.block_count says " +
              std::to_string(g.n_blocks);
        return false;
    }

    // the topology cross-check: the converter's own arrays must agree with the parsed pattern, position for position
    auto positions_of = [&](const std::vector<int>& blocks, bool ffn) {
        std::vector<int64_t> out;
        for (int b : blocks) out.push_back(ffn ? g.topo.blocks[(size_t) b].ffn_pos : g.topo.blocks[(size_t) b].mixer_pos);
        return out;
    };
    auto check_array = [&](const char* key, const std::vector<int64_t>& want, const char* what) -> bool {
        std::vector<double> got = numbers(kv_of(meta, (std::string("nemochonk.") + key).c_str()));
        if (got.size() != want.size()) {
            err = path + ": nemochonk." + key + " count " + std::to_string(got.size()) + " != the pattern's " +
                  std::to_string(want.size());
            return false;
        }
        for (size_t i = 0; i < want.size(); ++i)
            if ((int64_t) got[i] != want[i]) {
                err = path + ": nemochonk." + key + " disagrees with the layer pattern (" + what + ")";
                return false;
            }
        return true;
    };
    std::vector<int64_t> all_mixers;
    for (const Block& b : g.topo.blocks) all_mixers.push_back(b.mixer_pos);
    if (!check_array("mixer_positions", all_mixers, "every mixer's sublayer position") ||
        !check_array("attention.sublayers", positions_of(g.topo.dsa_blocks, false), "the DSA positions") ||
        !check_array("moe.sublayers", positions_of(g.topo.moe_blocks, false), "the MoE positions") ||
        !check_array("dense_ffn.sublayers", positions_of(g.topo.dense_blocks, true), "the dense FFN positions"))
        return false;
    {
        std::vector<double> got = numbers(kv_of(meta, "nemochonk.mixer_only.blocks"));
        if (got.size() != g.topo.mixer_only_blocks.size()) {
            err = path + ": nemochonk.mixer_only.blocks count disagrees with the layer pattern";
            return false;
        }
        for (size_t i = 0; i < got.size(); ++i)
            if ((int) got[i] != g.topo.mixer_only_blocks[i]) {
                err = path + ": nemochonk.mixer_only.blocks disagrees with the layer pattern";
                return false;
            }
    }

    // ---- tensors: offsets are relative to the gguf section start; types by the conversion contract
    for (const auto& [name, t] : tj->members) {
        if (!t.is_object()) {
            err = path + ": tensor " + name + " is not an object";
            return false;
        }
        const Json* off_j = t.get("offset");
        if (!off_j || off_j->type != Json::Type::Int || off_j->neg) {
            err = path + ": tensor " + name + " has no valid offset";
            return false;
        }
        TensorRef r;
        r.name = name;
        r.type = (int) num_or(t.get("type_id"), -1);
        // the type contract of the checkpoint conversion: router biases and the qscale tables are F32,
        // everything else of the text model BF16
        const bool f32 = name.size() >= 14 && name.compare(name.size() - 14, 14, ".qscale_weight") == 0;
        bool router_bias = false;
        if (name.compare(0, 4, "blk.") == 0 && name.size() >= 13 &&
            name.compare(name.size() - 13, 13, "router_biases") == 0)
            router_bias = true;
        const int want = (f32 || router_bias) ? kTypeF32 : kTypeBf16;
        const bool ok_type = (r.type == want) ||
                             (want == kTypeBf16 && dense_quant_allowed(name) &&
                              (r.type == kTypeQ8_0 || r.type == kTypeQ6_K));
        if (!ok_type) {
            err = path + ": tensor " + name + " has ggml type " + std::to_string(r.type) + ", expected " +
                  std::string(want == kTypeF32 ? "F32 (0)" : "BF16 (30) or Q8_0 (8)");
            return false;
        }
        if (const Json* sh = t.get("shape"); sh && sh->is_array())
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        const Json* bytes_j = t.get("bytes");
        if (!bytes_j || bytes_j->type != Json::Type::Int || bytes_j->neg) {
            err = path + ": tensor " + name + " has an invalid byte size";
            return false;
        }
        r.bytes = bytes_j->u64();
        const uint64_t rel_off = off_j->u64();
        if (rel_off > gguf_sec->bytes || r.bytes > gguf_sec->bytes - rel_off) {
            err = path + ": tensor " + name + " runs past the end of the gguf section";
            return false;
        }
        r.offset = gguf_sec->offset + rel_off;
        r.path = gguf_sec->path;
        p.tensors.emplace(name, std::move(r));
    }

    // the tensor census of the inventory: every tensor the topology says a block carries must be in the table
    for (const Block& b : g.topo.blocks) {
        for (const std::string& suffix : block_tensor_suffixes(b)) {
            if (!p.find(b.index, suffix.c_str())) {
                err = path + ": missing tensor blk." + std::to_string(b.index) + "." + suffix;
                return false;
            }
        }
    }
    for (const TensorSlot& s : kGlobalTensors) {
        if (!p.find(s.suffix)) {
            err = path + ": missing tensor " + std::string(s.suffix);
            return false;
        }
    }

    // ---- the experts section and its v5 layout, indexed by engine block (non-MoE blocks stay empty)
    p.experts_range = p.file.range("experts");
    if (p.experts_range.empty()) {
        err = path + ": missing experts section";
        return false;
    }
    {
        std::vector<uint8_t> text;
        if (!p.file.read("experts.layout", text, err)) return false;
        std::vector<ExpertLayer> layers;
        if (!parse_expert_layout(text, g.topo.moe_blocks, p.experts_range.bytes, g.n_expert, layers, err)) return false;
        p.experts.assign((size_t) g.n_blocks, {});
        for (size_t i = 0; i < layers.size(); ++i) {
            const uint64_t want_blob = expert_blob_bytes_typed(layers[i].gu_type, layers[i].d_type, g.n_latent, g.n_ff_exp);
            if (want_blob == 0 || layers[i].blob_bytes != want_blob) {
                err = "experts.layout: layer " + std::to_string(layers[i].block) + " blob " +
                      std::to_string(layers[i].blob_bytes) + " != expected " + std::to_string(want_blob);
                return false;
            }
            p.experts[(size_t) layers[i].block] = layers[i];
        }
    }
    p.expert_popularity.clear();
    if (p.file.find("experts.popularity") != nullptr) {
        std::vector<uint8_t> raw;
        if (p.file.read("experts.popularity", raw, err)) {
            const size_t want_elems = g.topo.moe_blocks.size() * (size_t) g.n_expert;
            if (raw.size() == want_elems * sizeof(int32_t)) {
                p.expert_popularity.resize(want_elems);
                std::memcpy(p.expert_popularity.data(), raw.data(), raw.size());
            }
        }
    }

    // ---- the MTP layer's experts (one layer, label 0) and the side GGUF images
    p.mtp_experts_range = p.file.range("mtp/experts");
    if (!p.mtp_experts_range.empty()) {
        std::vector<uint8_t> text;
        if (!p.file.read("mtp/experts.layout", text, err)) return false;
        std::vector<ExpertLayer> layers;
        if (!parse_expert_layout(text, {0}, p.mtp_experts_range.bytes, g.n_expert, layers, err)) return false;
        p.mtp_experts = layers.front();
    }
    p.mtp_gguf = p.file.range("mtp/gguf");
    p.vision = p.file.range("vision/mmproj");
    return true;
}

}  // namespace basalt::models::nemochonk
