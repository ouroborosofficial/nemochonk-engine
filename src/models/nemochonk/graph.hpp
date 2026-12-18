// src/models/nemochonk/graph.hpp - the 40-block topology of the 72-sublayer hybrid pattern: the layer loop's
// structure, free of the runtime so a host test can check it against the pack without a GPU.
//
// The pattern (params.json hybrid_layer_pattern, one char per sublayer, nemochonk.layer_pattern in the pack):
//   M = GDP linear-attention mixer, * = sparse-MQA (DSA) mixer, - = dense FFN, E = MoE FFN.
// A mixer starts a new block; an FFN char belongs to the mixer immediately before it; a mixer followed by another
// mixer has no FFN (a mixer-only block).  The verified NemoChonk-Nano pattern is
//   M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
// 40 blocks: 32 GDP mixers, 8 DSA mixers (blocks 3,7,12,17,22,27,32,36), 28 MoE FFNs, 4 dense FFNs
// (blocks 0,1,38,39), 8 mixer-only blocks (2,6,11,16,21,26,31,35).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

enum class MixerType : uint8_t { Gdp, Dsa };
enum class FfnType : uint8_t { None, Dense, Moe };

/// One engine block of the layer loop.  `mixer_pos`/`ffn_pos` are sublayer indices in the 72-char pattern (the
/// checkpoint's layers.N numbering); the pack stores every tensor under the BLOCK index (blk.<block>.*), with a
/// MoE block's whole FFN parameter set consolidated at the mixer's position in the source checkpoint.
struct Block {
    int index = 0;             // engine block index, 0..39 (the blk.<index> of the pack's tensors)
    int mixer_pos = 0;         // sublayer position of the mixer in the 72-char pattern
    MixerType mixer = MixerType::Gdp;
    int ffn_pos = -1;          // sublayer position of the FFN (-1: mixer-only block)
    FfnType ffn = FfnType::None;
    bool has_ffn() const { return ffn != FfnType::None; }
    bool is_moe() const { return ffn == FfnType::Moe; }
    bool is_dsa() const { return mixer == MixerType::Dsa; }
};

/// The topology: 40 blocks in graph order, plus the reverse lookups the layer loop and the expert tier need.
struct Topology {
    std::vector<Block> blocks;                    // [block index]
    std::vector<int> pos_to_block;                // [sublayer position] -> block index, size = pattern length
    std::vector<int> dsa_blocks;                  // block indices of the sparse-MQA mixers, in order (8)
    std::vector<int> gdp_blocks;                  // block indices of the GDP mixers, in order (32)
    std::vector<int> moe_blocks;                  // block indices with a MoE FFN, in order (28) - the expert tier's layers
    std::vector<int> dense_blocks;                // block indices with a dense FFN, in order (4: 0,1,38,39)
    std::vector<int> mixer_only_blocks;           // block indices without an FFN, in order (8)
    int tier_layer_of(int block) const;           // block -> its MoE layer of the expert tier (-1: not a MoE block)

    int n_blocks() const { return (int) blocks.size(); }
    int n_sublayers() const { return (int) pos_to_block.size(); }
};

/// Parses the hybrid pattern into the block table.  A mixer character starts a block; '-'/'E' is its FFN.
/// False with `err` when the pattern is malformed.
bool parse_topology(const std::string& pattern, Topology& out, std::string& err);

/// The verified NemoChonk-Nano 72-sublayer pattern.
constexpr const char* kNanoPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// ---- the per-block tensor inventory (the pack's blk.<block>.<suffix> names, checkpoint contract section 9) ----
// Every tensor a block carries, by kind, as the converter writes them (NEMOCHONK_LAYOUT in
// tools/convert/checkpoint_nemochonk.py).  `scaled` marks a scaled-BF16 weight: the pack then carries a sibling
// `<base>.qscale_weight` F32 tensor of shape [out, in/32], and the BF16 alone is NOT the effective matrix (the
// reference quantization's fp8 rounding is a precision contract the Tier-2 kernels implement; SPEC-GRAPH section 9).
struct TensorSlot {
    const char* suffix;
    bool scaled;
};

// every block: the mixer pre-norm and the attention connection triplet (read/write/retention logits, all [3])
extern const TensorSlot kMixerCommonTensors[4];
// a GDP mixer's own tensors (plain BF16, none quantized)
extern const TensorSlot kGdpTensors[13];
// a DSA mixer's own tensors, its indexer included (the indexer k_norm bias follows its weight: one biased LayerNorm)
extern const TensorSlot kDsaTensors[11];
// every FFN-bearing block: the ffn pre-norm and the ffn connection triplet
extern const TensorSlot kFfnCommonTensors[4];
// a MoE block's FFN tensors, consolidated under the block index (plus the read-only shortcut readout)
extern const TensorSlot kMoeTensors[9];
// a dense FFN block's pair (both scaled-BF16)
extern const TensorSlot kDenseFfnTensors[2];

/// The global tensors of the text model (outside any block).
extern const TensorSlot kGlobalTensors[4];

/// The qscale tensor of a scaled-BF16 weight name ("blk.7.attention.wq.weight" -> "blk.7.attention.wq.qscale_weight").
std::string qscale_name(const std::string& weight);

/// The full list of tensor suffixes block `b` carries in the pack (without the blk.<n>. prefix), in inventory order,
/// the qscale of every scaled weight right after its weight.
std::vector<std::string> block_tensor_suffixes(const Block& b);

}  // namespace basalt::models::nemochonk
