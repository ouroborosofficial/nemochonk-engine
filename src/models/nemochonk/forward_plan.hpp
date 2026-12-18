// src/models/nemochonk/forward_plan.hpp - the layer loop of the 40-block wide-residual graph as host data: the exact
// op sequence of one forward pass, in the order SPEC-GRAPH section 10 fixes it, with every tensor reference resolved.
// Tier-1 builds and validates this plan; the Tier-2 kernel lanes (K1-K7) implement the ops it names, in this order,
// with these precision contracts.  The plan is free of the runtime: a host test can check it against the pack.
//
// THE ONE FORWARD PASS, as the verified reference implementation orders it (the 18-point checklist of
// docs/nemochonk/SPEC-GRAPH.md, section 10).  For each token position, in engine-block order 0..39:
//
//   block boundary, mixer first:
//     1. READ  the attention connection's readout mix of the three streams (unnormalized sigmoid coefficients),
//        RMSNorm it (attention_norm, fp32 math, eps 1e-5) -> x_mix, the mixer's input
//     2. MIXER the GDP linear attention or the sparse-MQA attention of the block -> y_attn (width 3072)
//     3. WRITE y_attn once to every stream: stream[s] = stream[s] * r[s] + y_attn * w[s], bf16 rounding after the
//        fused multiply-add; the SAME update vector to all three streams, scaled per stream
//     4. FFN-bearing blocks: READ the ffn connection's mix, RMSNorm (ffn_norm) -> x_sc, the FFN's input
//     5. FFN: the dense FFN (blocks 0,1,38,39), or the latent MoE (28 blocks) -> y_ffn
//     6. WRITE y_ffn to every stream by the ffn connection's coefficients
//   after the last block:
//     7. READOUT the dedicated final readout mix (wide_residual_readout.read_logit), RMSNorm (output_norm)
//     8. HEAD logits = out @ output.weight^T in fp32 (the untied head matmul is fp32, embeddings untied, no softcap)
//
// Read-after-write across the total order of the 72 sublayers is the graph's memory consistency rule: every read
// sees the writes of every earlier sublayer and no later one.  A fused write+read kernel reads the POST-write values.
//
// The MoE shortcut dataflow (SPEC-GRAPH section 7) is the non-obvious part: the router's gate input AND the routed
// experts' latent down-projection input are NOT the FFN input x_sc but a THIRD readout of the streams at block entry:
//   shortcut = RMSNorm(read_mix(streams, shortcut_moe_reader.read_logit), shortcut_moe_pre_norm)   (read-only!)
//   router:  logits = shortcut @ gate.weight^T in fp32; keys = sigmoid(logits) + router_biases (score space);
//            top-10 of 512 by key; weights = sigmoid(logits) renormalized to sum 1, then x 3.16
//   latent:  h = shortcut @ down_proj^T (3072 -> 768); experts h -> relu(16*tanh(x/16))^2 -> (768->4096->768, non-gated);
//            RMSNorm over the 768 latent (routed_expert_norm); up_proj (768 -> 3072)
//   shared:  s = x_sc (the POST-MIXER ffn input!) -> 3072->4096->3072 with the same non-gated clamped activation
//   y_ffn = shared_out + up(norm(sum_e w_e * expert_e(down(shortcut))))
// The shared expert reads x_sc; the routed path reads the shortcut; there is no elementwise gate (the activation is
// relu(16 tanh(x/16))^2 applied to the up projection alone), and there is exactly one shared expert.
#pragma once

#include "basalt/models/nemochonk/wide_residual.hpp"
#include "models/nemochonk/graph.hpp"

#include <functional>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

/// The kinds of compute op of one forward pass, in the order they first appear.  `Kernel*` marks the Tier-2 lane
/// that implements the op on the GPU; the read/write ops are lane K4 (the wide-residual machinery).
enum class OpKind : uint8_t {
    Embed,            // gather the token rows of token_embd.weight, write all three streams (K7)
    ReadMix,          // wide-residual readout: sigmoid coefficients x streams, RMSNorm (K4)
    WriteStreams,     // wide-residual write: r[s] decay + w[s] x update, per stream, bf16 rounding (K4)
    GdpMixer,         // the GDP linear attention of a GDP block (K1)
    DsaMixer,         // the sparse-MQA attention of a DSA block, indexer top-2048 included (K3)
    DenseFfn,         // the dense FFN of blocks 0,1,38,39: 3072->12288->3072, clamped relu2 (K6)
    MoeRouter,        // fp32 gate matmul, sigmoid keys + bias, top-10 of 512, renormalized x3.16 (K5)
    MoeRouted,        // the latent routed experts: down 3072->768, experts, norm(768), up 768->3072 (K2)
    MoeShared,        // the one shared expert 3072->4096->3072, clamped relu2 (K2's activation, dense kernel)
    FinalReadout,     // the dedicated wide_residual_readout mix + output_norm (K4)
    Head,             // the fp32 untied-head matmul + sampler input (K7)
};

/// One op of the forward pass.  `tensors` are the pack tensor names it reads (blk.<block>.<suffix> or a global),
/// already resolved against the pack: the plan refuses a pack that misses one.
struct Op {
    OpKind kind;
    int block = -1;                 // the engine block, -1 for the global ops (embed, readout, head)
    std::string note;               // the precision contract, for the implementer
    std::vector<std::string> tensors;
};

/// The whole forward pass, in execution order.  Per block: ReadMix(attention) -> the mixer -> WriteStreams,
/// then for FFN blocks ReadMix(ffn) -> the FFN ops -> WriteStreams.  The shortcut readout of a MoE block is part of
/// its MoeRouter/MoeRouted ops (a third, read-only mix of the SAME pre-mixer stream state).
struct ForwardPlan {
    std::vector<Op> ops;
    /// Per engine block: the position of the block's ops in `ops` (the mixer read starts it).
    std::vector<int> block_op_start;
};

/// Builds the forward plan of a parsed topology against a tensor-exists predicate (the pack's table).  False with
/// `err` naming the first tensor the graph needs and the pack does not carry.
bool build_forward_plan(const Topology& topo, ForwardPlan& plan, std::string& err,
                        const std::function<bool(const std::string&)>& has_tensor);

}  // namespace basalt::models::nemochonk
