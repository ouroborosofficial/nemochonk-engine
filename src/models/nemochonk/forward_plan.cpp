// src/models/nemochonk/forward_plan.cpp - builds the forward plan: the op sequence of the layer loop against the
// pack's tensor table, every reference resolved.
#include "models/nemochonk/forward_plan.hpp"

namespace basalt::models::nemochonk {

namespace {

std::string bt(int block, const char* suffix) { return "blk." + std::to_string(block) + "." + suffix; }

}  // namespace

bool build_forward_plan(const Topology& topo, ForwardPlan& plan, std::string& err,
                        const std::function<bool(const std::string&)>& has_tensor) {
    plan.ops.clear();
    plan.block_op_start.assign((size_t) topo.n_blocks(), -1);
    auto need = [&](Op& op, const std::string& name) -> bool {
        if (!has_tensor(name)) {
            err = "the graph needs tensor " + name + ", the pack does not carry it";
            return false;
        }
        op.tensors.push_back(name);
        return true;
    };

    {
        Op embed{OpKind::Embed, -1,
                 "bf16 rows gathered per token; all three streams start as copies of the same embedding row "
                 "(the stream-major [T, 9216] stream tensor is the residual the whole graph reads and writes)",
                 {}};
        if (!need(embed, "token_embd.weight")) return false;
        plan.ops.push_back(std::move(embed));
    }

    for (const Block& b : topo.blocks) {
        plan.block_op_start[(size_t) b.index] = (int) plan.ops.size();

        // 1. the attention connection's readout: the streams as the block enters, mix then RMSNorm
        Op read{OpKind::ReadMix, b.index,
                "mix = sum_s sigmoid(read_logit[s]) * stream[s] (UNNORMALIZED, fp32 accumulation over the bf16 "
                "stream values); x_mix = RMSNorm(mix, attention_norm.weight, fp32, eps 1e-5), cast to bf16",
                {}};
        if (!need(read, bt(b.index, "attention_connection.reader.read_logit")) ||
            !need(read, bt(b.index, "attention_norm.weight")))
            return false;
        plan.ops.push_back(std::move(read));

        // 2. the mixer
        if (b.mixer == MixerType::Gdp) {
            Op mix{OpKind::GdpMixer, b.index,
                   "GDP linear attention (lane K1): q/k/v projections, the causal short conv1d (kernel 4, the raw "
                   "pre-conv inputs of the last 3 positions are the conv state), the householder-expanded keys "
                   "(k: 24 heads x 3 x 128, v: 24 x 3 x 64), the fp32 [24,64,128] recurrent state per sequence, "
                   "decay/beta from A_log/dt_bias/w_decay/w_beta, the gated group RMSNorm (o_norm, groups of 64) "
                   "and the fp32-ish output projection; y_attn = wo(out), width 3072",
                   {}};
            for (const TensorSlot& s : kGdpTensors)
                if (!need(mix, bt(b.index, s.suffix))) return false;
            plan.ops.push_back(std::move(mix));
        } else {
            Op mix{OpKind::DsaMixer, b.index,
                   "sparse-MQA attention (lane K3): q 16x256, one KV head of 256 (the fp8 528-byte cache rows with "
                   "their four fp32 scales), NoPE - no rotary anywhere; the indexer (4 heads x 128, biased LayerNorms "
                   "eps 1e-6, weights_proj) scores every cached position and picks the top 2048 (idx_top_k); the "
                   "attention itself runs over the selected positions only; y_attn = wo(out), width 3072",
                   {}};
            for (const TensorSlot& s : kDsaTensors) {
                if (!need(mix, bt(b.index, s.suffix))) return false;
                if (s.scaled && !need(mix, bt(b.index, qscale_name(s.suffix).c_str()))) return false;
            }
            plan.ops.push_back(std::move(mix));
        }

        // 3. the attention write: one write, every stream, then the graph order moves on
        {
            Op write{OpKind::WriteStreams, b.index,
                     "the attention write: stream[s] = stream[s] * (1 - 0.1*sigmoid(-retention_logit[s])) + y_attn * "
                     "(2*sigmoid(write_logit[s])), the fp32 fused multiply-add rounded to bf16 per write; the SAME "
                     "update to all three streams, scaled per stream",
                     {}};
            if (!need(write, bt(b.index, "attention_connection.writer.write_logit")) ||
                !need(write, bt(b.index, "attention_connection.writer.discount.retention_logit")))
                return false;
            plan.ops.push_back(std::move(write));
        }

        if (!b.has_ffn()) continue;

        // 4. the ffn connection's readout of the post-attention streams
        Op fread{OpKind::ReadMix, b.index,
                 "the FFN input x_sc: same readout math over the post-attention-write streams (read-after-write: "
                 "this read sees the attention write of this same block), RMSNorm with ffn_norm.weight",
                 {}};
        if (!need(fread, bt(b.index, "ffn_connection.reader.read_logit")) ||
            !need(fread, bt(b.index, "ffn_norm.weight")))
            return false;
        plan.ops.push_back(std::move(fread));

        // 5. the FFN itself
        if (b.ffn == FfnType::Dense) {
            Op ffn{OpKind::DenseFfn, b.index,
                   "the dense FFN (lane K6): h = relu(16*tanh(w1 x / 16))^2 (the bf16 rounding after the tanh is a "
                   "precision contract), y = w2 h; 3072 -> 12288 -> 3072, no gate, both weights scaled-BF16 "
                   "(the qscale contract: BF16 tensor x its fp32 [out, in/32] scale table)",
                   {}};
            if (!need(ffn, bt(b.index, "ffn.ffn.w1.weight")) || !need(ffn, bt(b.index, "ffn.ffn.w1.qscale_weight")) ||
                !need(ffn, bt(b.index, "ffn.ffn.w2.weight")) || !need(ffn, bt(b.index, "ffn.ffn.w2.qscale_weight")))
                return false;
            plan.ops.push_back(std::move(ffn));
        } else {
            // the latent MoE: the shortcut readout is a THIRD, read-only mix of the SAME pre-mixer streams the
            // attention read - not of x_sc and not of the post-write streams
            Op router{OpKind::MoeRouter, b.index,
                      "the shortcut path (read-only, there is no shortcut writer): shortcut = RMSNorm(read_mix of the "
                      "BLOCK-ENTRY streams with shortcut_moe_reader.read_logit, shortcut_moe_pre_norm); "
                      "router (lane K5): logits = shortcut @ gate.weight^T in FP32, keys = sigmoid(logits) + "
                      "router_biases added in score space, top-10 of 512 by key, weights = sigmoid(logits) of the "
                      "selected renormalized to sum 1, scaled by 3.16 (expert_weights_scale)",
                      {}};
            if (!need(router, bt(b.index, "shortcut_moe_reader.read_logit")) ||
                !need(router, bt(b.index, "shortcut_moe_pre_norm.weight")) ||
                !need(router, bt(b.index, "gate.weight")) || !need(router, bt(b.index, "router_biases")))
                return false;
            plan.ops.push_back(std::move(router));

            Op routed{OpKind::MoeRouted, b.index,
                      "the latent routed experts (lane K2): h = shortcut @ down_proj^T (3072->768); per selected "
                      "expert the NON-GATED pair up(768->4096) then down(4096->768) of the experts-section blob "
                      "(MXFP4, w1 rows then w2 rows), activation relu(16*tanh(x/16))^2 with the bf16 tanh rounding; "
                      "the weighted sum over the 768-wide latent outputs, RMSNorm(768) with routed_expert_norm, "
                      "up_proj 768->3072",
                      {}};
            if (!need(routed, bt(b.index, "routed_expert_down_proj.weight")) ||
                !need(routed, bt(b.index, "routed_expert_norm.weight")) ||
                !need(routed, bt(b.index, "routed_expert_up_proj.weight")))
                return false;
            plan.ops.push_back(std::move(routed));

            Op shared{OpKind::MoeShared, b.index,
                      "the ONE shared expert reads x_sc - the POST-MIXER ffn input, not the shortcut: "
                      "3072->4096->3072, same non-gated clamped-relu2 activation, both weights scaled-BF16",
                      {}};
            if (!need(shared, bt(b.index, "shared_experts.w1.weight")) ||
                !need(shared, bt(b.index, "shared_experts.w1.qscale_weight")) ||
                !need(shared, bt(b.index, "shared_experts.w2.weight")) ||
                !need(shared, bt(b.index, "shared_experts.w2.qscale_weight")))
                return false;
            plan.ops.push_back(std::move(shared));
        }

        // 6. the ffn write: shared + routed are summed FIRST, then written once (two pending updates, one write)
        {
            Op write{OpKind::WriteStreams, b.index,
                     "the ffn write: y_ffn = shared_out + routed_out summed first, then ONE write to every stream "
                     "with the ffn connection's coefficients",
                     {}};
            if (!need(write, bt(b.index, "ffn_connection.writer.write_logit")) ||
                !need(write, bt(b.index, "ffn_connection.writer.discount.retention_logit")))
                return false;
            plan.ops.push_back(std::move(write));
        }
    }

    // 7+8. the dedicated final readout, the output norm and the fp32 untied head
    {
        Op fin{OpKind::FinalReadout, -1,
               "the dedicated wide_residual_readout: same readout math, then RMSNorm with output_norm.weight "
               "(the checkpoint's final norm.weight)",
               {}};
        if (!need(fin, "wide_residual_readout.read_logit") || !need(fin, "output_norm.weight")) return false;
        plan.ops.push_back(std::move(fin));
    }
    {
        Op head{OpKind::Head, -1,
                "the untied head: logits = x @ output.weight^T in FP32 (the only fp32 matmul of the model besides "
                "the router); no softcap, no tie with the embedding",
                {}};
        if (!need(head, "output.weight")) return false;
        plan.ops.push_back(std::move(head));
    }
    return true;
}

}  // namespace basalt::models::nemochonk
