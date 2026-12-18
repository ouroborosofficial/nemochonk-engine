// src/models/nemochonk/pack.hpp - the NemoChonk .basalt pack as the loader sees it: the geometry from the meta
// section's gguf_kv (the nemochonk.* keys of tools/convert/checkpoint_nemochonk.py model_kv), the tensor table,
// the experts layouts of the trunk and the MTP layer, and the side GGUF ranges.
//
// The pack's sections, as the converter writes them:
//   tokenizer/*           the extracted tekken BPE tables (vocab.json, merges.txt, specials.json, token_type.json,
//                         tokenizer.json) - real extraction, not a stub, when weights-extract was present
//   experts               the trunk's 28 MoE layers x 512 experts, each blob w1(up) rows then w2(down) rows of
//                         ggml MXFP4 (type 39), NON-GATED: there is no gate matrix
//   experts.layout        v5 text: "<block> 39 39 <offset> <blob_bytes>" per MoE block (block = engine block index)
//   gguf                  every non-expert text tensor as raw BF16/F32 bytes, offsets in meta.tensors relative to
//                         the section start; scaled-BF16 projections as their exact BF16 weight plus the exact F32
//                         <base>.qscale_weight [out, in/32]
//   mtp/experts{,.layout} the shared MTP layer's experts, same form (one layer, label 0)
//   mtp/gguf              the MTP tree's non-expert tensors, a real GGUF image
//   vision/mmproj         the Pixtral-style vision tower as a BF16 GGUF image
//   meta                  the tensor map, topology, conversion records and audit metadata
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/nemochonk/graph.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

struct Geometry {
    int n_blocks = 0, n_sublayers = 0;
    std::string pattern;                 // the 72-char hybrid layer pattern
    Topology topo;
    int n_embd = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;               // attention.layer_norm_rms_epsilon: every RMSNorm of the model
    // sparse-MQA attention (the 8 DSA blocks)
    int attn_heads = 0, attn_kv_heads = 0, head_dim = 0;
    // the DSA indexer (one per attention block)
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    float idx_norm_eps = 1e-6f;          // the two biased LayerNorms, the only biased norms of the model
    // GDP linear attention (the 32 linear blocks)
    int gdp_heads = 0, gdp_v_heads = 0, gdp_key_dim = 0, gdp_value_dim = 0;
    int gdp_conv_kernel = 4, gdp_householder = 3;
    // the wide residual
    int streams = 3;
    float max_forget = 0.1f;
    // the latent MoE
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_latent = 0, n_shared = 0;
    float expert_weights_scale = 3.16f;  // the routed-scale inside the renormalized router weights
    float activation_clamp = 16.0f;      // relu(16*tanh(x/16))^2, bf16 rounding after the tanh
    // the MTP draft layer tree (its graph semantics are Tier-3; the geometry is needed for the memory plan)
    int mtp_layers = 0, mtp_depth = 0;
    // stream width: streams x n_embd, the [T, 9216] stream-major residual tensor
    int stream_width() const { return streams * n_embd; }
};

struct TensorRef {
    std::string name;
    int type = 0;                   // ggml type id: 0 = F32, 30 = BF16 in this pack
    std::vector<uint64_t> shape;    // GGUF order, innermost first
    uint64_t offset = 0;            // absolute file offset (inside the part file `path`)
    uint64_t bytes = 0;
    std::string path;               // the part file that holds the gguf section
};

/// One MoE layer's experts of the experts section: 512 uniform experts, one blob each of w1(up) rows then
/// w2(down) rows in ggml MXFP4 (type 39), non-gated.  The blob layout is the K2 lane's contract; the tier moves
/// the bytes without reading them.
struct ExpertLayer {
    int block = -1;                 // the engine block these experts belong to (-1/empty for a non-MoE block)
    int gu_type = 0, d_type = 0;    // both 39 (MXFP4) in this pack; gu is the up projection, there is no gate
    uint64_t offset = 0;            // inside the experts section
    uint64_t blob_bytes = 0;        // one expert's bytes: w1 rows then w2 rows
    uint64_t total_bytes(int n_expert) const { return blob_bytes * (uint64_t) n_expert; }
    uint64_t blob_offset(int e, int n_expert) const {
        (void) n_expert;
        return offset + (uint64_t) e * blob_bytes;
    }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    /// The trunk's experts, indexed by engine BLOCK (size n_blocks); blocks without a MoE FFN keep block = -1.
    std::vector<ExpertLayer> experts;
    core::FileRange experts_range;
    /// Optional per-layer popularity ranking (n_moe_layers * n_expert int32 expert IDs, hottest first per MoE layer).
    std::vector<int32_t> expert_popularity;
    ExpertLayer mtp_experts;        // the one MTP layer's experts (valid when mtp_experts_range is not empty)
    core::FileRange mtp_experts_range;
    core::FileRange mtp_gguf;       // the mtp/gguf section: the MTP tree's dense tensors as a GGUF image
    core::FileRange vision;         // the vision/mmproj section: the vision tower as a GGUF image
    std::string gguf_path;          // the part file that holds the `gguf` section and so every tensor of `tensors`

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int block, const char* suffix) const {
        return find("blk." + std::to_string(block) + "." + suffix);
    }
};

/// The bytes of one routed-expert blob of this geometry (w1 rows then w2 rows in ggml MXFP4 blocks of 32 values,
/// 17 bytes a block): ff x latent/32 x 17 for the up projection, then latent x ff/32 x 17 for the down one.
uint64_t expert_blob_bytes(int n_latent, int n_ff);

/// Exact bytes of one row of `n` weights in ggml quant type `type` (0 when unsupported).
uint64_t ggml_row_bytes(int type, int n);

/// Exact bytes of one non-gated routed-expert blob: w1(up) [n_ff x n_latent] in `gu_type`,
/// then w2(down) [n_latent x n_ff] in `d_type`.  Returns 0 if either type is unsupported.
uint64_t expert_blob_bytes_typed(int gu_type, int d_type, int n_latent, int n_ff);

/// Opens the pack and fills `p`.  False with `err` when it is not a NemoChonk pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::nemochonk
