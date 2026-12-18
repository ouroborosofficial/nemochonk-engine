// src/models/nemochonk/graph.cpp - the hybrid-pattern parse and the per-block tensor inventory.
#include "models/nemochonk/graph.hpp"

namespace basalt::models::nemochonk {

int Topology::tier_layer_of(int block) const {
    for (size_t i = 0; i < moe_blocks.size(); ++i)
        if (moe_blocks[i] == block) return (int) i;
    return -1;
}

bool parse_topology(const std::string& pattern, Topology& out, std::string& err) {
    out = {};
    if (pattern.empty()) {
        err = "empty hybrid layer pattern";
        return false;
    }
    int cur = -1;
    for (size_t pos = 0; pos < pattern.size(); ++pos) {
        const char ch = pattern[pos];
        if (ch == 'M' || ch == '*') {
            Block b;
            b.index = (int) out.blocks.size();
            b.mixer_pos = (int) pos;
            b.mixer = ch == 'M' ? MixerType::Gdp : MixerType::Dsa;
            out.blocks.push_back(b);
            cur = b.index;
        } else if (ch == '-' || ch == 'E') {
            if (cur < 0 || out.blocks[(size_t) cur].ffn_pos >= 0) {
                err = "hybrid layer pattern: FFN at " + std::to_string(pos) + " has no single mixer before it";
                return false;
            }
            out.blocks[(size_t) cur].ffn_pos = (int) pos;
            out.blocks[(size_t) cur].ffn = ch == '-' ? FfnType::Dense : FfnType::Moe;
        } else {
            err = "hybrid layer pattern: unknown character '" + std::string(1, ch) + "' at " + std::to_string(pos);
            return false;
        }
    }
    out.pos_to_block.assign(pattern.size(), -1);
    for (const Block& b : out.blocks) {
        out.pos_to_block[(size_t) b.mixer_pos] = b.index;
        if (b.ffn_pos >= 0) out.pos_to_block[(size_t) b.ffn_pos] = b.index;
        (b.is_dsa() ? out.dsa_blocks : out.gdp_blocks).push_back(b.index);
        if (b.ffn == FfnType::Moe) out.moe_blocks.push_back(b.index);
        else if (b.ffn == FfnType::Dense) out.dense_blocks.push_back(b.index);
        else out.mixer_only_blocks.push_back(b.index);
    }
    return true;
}

const TensorSlot kMixerCommonTensors[4] = {
    {"attention_norm.weight", false},
    {"attention_connection.reader.read_logit", false},
    {"attention_connection.writer.write_logit", false},
    {"attention_connection.writer.discount.retention_logit", false},
};

const TensorSlot kGdpTensors[13] = {
    {"attention.wq.weight", false},          // [3072, 3072]  q = 24 heads x 128
    {"attention.wk.weight", false},          // [9216, 3072]  k = 24 heads x 3 householder x 128
    {"attention.wv.weight", false},          // [4608, 3072]  v = 24 heads x 3 householder x 64
    {"attention.wo_gate.weight", false},     // [1536, 3072]  the output gate, 24 x 64
    {"attention.wo.weight", false},          // [3072, 1536]  o_proj
    {"attention.w_decay.weight", false},     // [24, 3072]
    {"attention.w_beta.weight", false},      // [72, 3072]    24 heads x 3 householder
    {"attention.decay.A_log", false},        // [24]
    {"attention.decay.dt_bias", false},      // [24]
    {"attention.q_conv1d.weight", false},    // [3072, 4]
    {"attention.k_conv1d.weight", false},    // [9216, 4]
    {"attention.v_conv1d.weight", false},    // [4608, 4]
    {"attention.o_norm.weight", false},      // [1536]  gated group RMSNorm, groups of 64
};

const TensorSlot kDsaTensors[11] = {
    {"attention.wq.weight", true},                   // [4096, 3072] 16 heads x 256
    {"attention.wk.weight", true},                   // [256, 3072]  1 KV head
    {"attention.wv.weight", true},                   // [256, 3072]
    {"attention.wo.weight", true},                   // [3072, 4096] o_proj
    {"attention.indexer.q_input_norm.weight", false},// [3072] biased LayerNorm, eps 1e-6
    {"attention.indexer.q_input_norm.bias", false},  // [3072]
    {"attention.indexer.wq_b.weight", true},         // [512, 3072] 4 heads x 128
    {"attention.indexer.wk.weight", false},          // [128, 3072] plain BF16
    {"attention.indexer.weights_proj.weight", false},// [4, 3072]   plain BF16
    {"attention.indexer.k_norm.weight", false},      // [128] biased LayerNorm, eps 1e-6
    {"attention.indexer.k_norm.bias", false},        // [128]
};

const TensorSlot kFfnCommonTensors[4] = {
    {"ffn_norm.weight", false},
    {"ffn_connection.reader.read_logit", false},
    {"ffn_connection.writer.write_logit", false},
    {"ffn_connection.writer.discount.retention_logit", false},
};

const TensorSlot kMoeTensors[9] = {
    {"gate.weight", false},                    // [512, 3072] the router, fp32 compute
    {"router_biases", false},                  // [512] F32, added in score space
    {"routed_expert_down_proj.weight", false}, // [768, 3072] latent down-projection (reads the shortcut input)
    {"routed_expert_norm.weight", false},      // [768] RMSNorm on the combined expert output
    {"routed_expert_up_proj.weight", false},   // [3072, 768] latent up-projection
    {"shared_experts.w1.weight", true},        // [4096, 3072] (reads the post-mixer ffn input)
    {"shared_experts.w2.weight", true},        // [3072, 4096]
    {"shortcut_moe_pre_norm.weight", false},   // [3072] RMSNorm after the shortcut read mix
    {"shortcut_moe_reader.read_logit", false}, // [3] the read-only shortcut readout - there is no shortcut writer
};

const TensorSlot kDenseFfnTensors[2] = {
    {"ffn.ffn.w1.weight", true},   // [12288, 3072]
    {"ffn.ffn.w2.weight", true},   // [3072, 12288]
};

const TensorSlot kGlobalTensors[4] = {
    {"token_embd.weight", false},                  // [262144, 3072] untied embedding, read per token
    {"output.weight", false},                      // [262144, 3072] untied head, fp32 matmul
    {"output_norm.weight", false},                 // [3072] the final RMSNorm (checkpoint norm.weight)
    {"wide_residual_readout.read_logit", false},   // [3] the dedicated final readout
};

std::string qscale_name(const std::string& weight) {
    constexpr const char* kWeight = ".weight";
    if (weight.size() > 7 && weight.compare(weight.size() - 7, 7, kWeight) == 0)
        return weight.substr(0, weight.size() - 7) + ".qscale_weight";
    return weight + ".qscale_weight";
}

std::vector<std::string> block_tensor_suffixes(const Block& b) {
    std::vector<std::string> out;
    auto add = [&](const TensorSlot* slots, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            out.push_back(slots[i].suffix);
            if (slots[i].scaled) out.push_back(qscale_name(slots[i].suffix));
        }
    };
    add(kMixerCommonTensors, 4);
    add(b.mixer == MixerType::Gdp ? kGdpTensors : kDsaTensors, b.mixer == MixerType::Gdp ? 13 : 11);
    if (!b.has_ffn()) return out;
    add(kFfnCommonTensors, 4);
    if (b.ffn == FfnType::Moe) add(kMoeTensors, 9);
    else if (b.ffn == FfnType::Dense) add(kDenseFfnTensors, 2);
    return out;
}

}  // namespace basalt::models::nemochonk
