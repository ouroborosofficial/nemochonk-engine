// src/models/nemochonk/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.  The keys are the `nemochonk.*` gguf_kv entries the converter writes
// (tools/convert/checkpoint_nemochonk.py model_kv).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::nemochonk {

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string("nemochonk.") + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "nemochonk") return "architecture is '" + arch->s + "', this adapter requires 'nemochonk'";
    for (const char* k : {"block_count", "embedding_length", "vocab_size", "expert_count", "expert_used_count",
                          "expert_feed_forward_length", "expert_latent_length", "residual.stream_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero nemochonk.") + k;
    // the hybrid pattern is the graph: a pack without it has no layer loop
    const MetaValue* pattern = g.get("nemochonk.layer_pattern");
    if (!pattern || pattern->s.empty()) return "missing nemochonk.layer_pattern";
    if (key_u(g, "sublayer_count") != pattern->s.size())
        return "nemochonk.sublayer_count does not match the layer pattern's length";
    if (key_u(g, "residual.stream_count") != 3)
        return "nemochonk.residual.stream_count is not 3: the wide-residual graph is written for three streams";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = "nemochonk";
    d.n_layers = (int64_t) key_u(g, "block_count");   // engine blocks, not the 72 sublayers
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_vocab = (int64_t) key_u(g, "vocab_size");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    // every routed expert is ggml MXFP4 (type 39) on both projections, in the MoE blocks only; the per-layer
    // vectors fill at load, when the experts layout says which blocks carry them.
    return d;
}

}  // namespace basalt::models::nemochonk
