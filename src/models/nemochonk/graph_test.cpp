// src/models/nemochonk/graph_test.cpp - the hybrid-pattern parse, the per-block tensor inventory against the
// converter's census, and the forward plan's op sequence, checked on the verified NemoChonk-Nano pattern (no GPU).
#include "models/nemochonk/forward_plan.hpp"
#include "models/nemochonk/graph.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace basalt::models::nemochonk;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

bool eq(const std::vector<int>& got, std::initializer_list<int> want) {
    return got == std::vector<int>(want);
}

}  // namespace

int main() {
    // ---- the parse of the verified pattern
    Topology topo;
    std::string err;
    check(parse_topology(kNanoPattern, topo, err), "the verified pattern parses: " + err);
    check(topo.n_blocks() == 40, "40 blocks, got " + std::to_string(topo.n_blocks()));
    check(topo.n_sublayers() == 72, "72 sublayers, got " + std::to_string(topo.n_sublayers()));
    check(eq(topo.dsa_blocks, {3, 7, 12, 17, 22, 27, 32, 36}), "the 8 DSA blocks are 3,7,12,17,22,27,32,36");
    check(topo.gdp_blocks.size() == 32, "32 GDP blocks, got " + std::to_string(topo.gdp_blocks.size()));
    check(topo.moe_blocks.size() == 28, "28 MoE blocks, got " + std::to_string(topo.moe_blocks.size()));
    check(eq(topo.dense_blocks, {0, 1, 38, 39}), "the 4 dense-FFN blocks are 0,1,38,39");
    check(eq(topo.mixer_only_blocks, {2, 6, 11, 16, 21, 26, 31, 35}), "the 8 mixer-only blocks");
    // the converter's own arrays, cross-checked in pack.cpp, agree with these positions
    check(eq({topo.blocks[3].mixer_pos, topo.blocks[7].mixer_pos}, {5, 12}),
          "attention.sublayers begins 5,12 (blocks 3 and 7)");
    check(topo.blocks[0].mixer_pos == 0 && topo.blocks[0].ffn_pos == 1, "block 0: mixer at 0, dense FFN at 1");
    check(topo.blocks[1].mixer_pos == 2 && topo.blocks[1].ffn_pos == 3, "block 1: mixer at 2, dense FFN at 3");
    check(topo.blocks[2].mixer_pos == 4 && topo.blocks[2].ffn_pos == -1, "block 2: mixer-only at 4");
    check(topo.blocks[3].mixer_pos == 5 && topo.blocks[3].ffn_pos == 6, "block 3: DSA at 5, MoE at 6");
    check(topo.blocks[39].mixer_pos == 70 && topo.blocks[39].ffn_pos == 71, "block 39 closes the pattern");
    // the tier mapping: block 3 is the first MoE layer, block 4 the second
    check(topo.tier_layer_of(3) == 0 && topo.tier_layer_of(4) == 1 && topo.tier_layer_of(0) == -1,
          "tier_layer_of: the MoE blocks in order, -1 elsewhere");
    // every sublayer position maps to its block and back
    for (const Block& b : topo.blocks) {
        check(topo.pos_to_block[(size_t) b.mixer_pos] == b.index, "pos_to_block round-trips the mixer of block " +
                                                                  std::to_string(b.index));
        if (b.ffn_pos >= 0)
            check(topo.pos_to_block[(size_t) b.ffn_pos] == b.index, "pos_to_block round-trips the ffn of block " +
                                                                    std::to_string(b.index));
    }

    // ---- the tensor census of the inventory, per block kind (the converter's census asserts these exact counts)
    auto census_of = [&](int block) {
        return (int) block_tensor_suffixes(topo.blocks[(size_t) block]).size();
    };
    check(census_of(0) == 25, "a dense GDP block carries 25 tensors (17 mixer + 8 ffn), got " + std::to_string(census_of(0)));
    check(census_of(2) == 17, "a mixer-only GDP block carries 17 tensors, got " + std::to_string(census_of(2)));
    check(census_of(3) == 35, "a DSA+MoE block carries 35 tensors, got " + std::to_string(census_of(3)));
    check(census_of(4) == 32, "a GDP+MoE block carries 32 tensors, got " + std::to_string(census_of(4)));

    // ---- the forward plan over a complete synthetic table
    std::set<std::string> table;
    for (const Block& b : topo.blocks)
        for (const std::string& s : block_tensor_suffixes(b)) table.insert("blk." + std::to_string(b.index) + "." + s);
    for (const TensorSlot& g : kGlobalTensors) table.insert(g.suffix);
    // the inventory totals 1160 tensors over the 40 blocks plus the 4 globals, the pack's own count
    check((int) table.size() == 1160, "the inventory totals 1160 tensors, got " + std::to_string(table.size()));

    ForwardPlan plan;
    check(build_forward_plan(topo, plan, err, [&](const std::string& n) { return table.count(n) != 0; }),
          "the forward plan builds against the full table: " + err);
    // embed(1) + 3 per block (read, mixer, write) + dense ffn blocks +3 (read, ffn, write)
    //   + MoE blocks +5 (read, router, routed, shared, write) + readout + head = 275
    check((int) plan.ops.size() == 275, "275 ops in the forward plan, got " + std::to_string(plan.ops.size()));
    check(plan.ops.front().kind == OpKind::Embed, "the pass opens with the embedding");
    check(plan.ops.back().kind == OpKind::Head, "the pass closes with the head");
    check(plan.ops[(size_t) plan.ops.size() - 2].kind == OpKind::FinalReadout, "the readout precedes the head");
    // per block kind, the mixer op and the FFN op ordering
    const int start3 = plan.block_op_start[3];
    check(plan.ops[(size_t) start3].kind == OpKind::ReadMix && plan.ops[(size_t) start3 + 1].kind == OpKind::DsaMixer &&
              plan.ops[(size_t) start3 + 2].kind == OpKind::WriteStreams &&
              plan.ops[(size_t) start3 + 3].kind == OpKind::ReadMix &&
              plan.ops[(size_t) start3 + 4].kind == OpKind::MoeRouter &&
              plan.ops[(size_t) start3 + 5].kind == OpKind::MoeRouted &&
              plan.ops[(size_t) start3 + 6].kind == OpKind::MoeShared &&
              plan.ops[(size_t) start3 + 7].kind == OpKind::WriteStreams,
          "block 3 (DSA+MoE): read, dsa, write, read, router, routed, shared, write");
    const int start0 = plan.block_op_start[0];
    check(plan.ops[(size_t) start0 + 1].kind == OpKind::GdpMixer && plan.ops[(size_t) start0 + 4].kind == OpKind::DenseFfn,
          "block 0 (GDP+dense): the gdp mixer and the dense ffn in place");
    const int start2 = plan.block_op_start[2];
    check(plan.ops[(size_t) start2 + 2].kind == OpKind::WriteStreams && plan.block_op_start[3] == start2 + 3,
          "block 2 (mixer-only): exactly three ops");
    // a missing tensor fails the plan, naming it
    {
        ForwardPlan broken;
        std::string berr;
        check(!build_forward_plan(topo, broken, berr,
                                  [&](const std::string& n) { return n != "blk.0.attention_norm.weight" && table.count(n) != 0; }),
              "a missing tensor fails the plan");
        check(berr.find("blk.0.attention_norm.weight") != std::string::npos, "the failure names the tensor: " + berr);
    }
    // malformed patterns fail the parse
    {
        Topology bad;
        std::string perr;
        check(!parse_topology("", bad, perr), "the empty pattern fails");
        check(!parse_topology("-M", bad, perr), "an FFN without a mixer fails");
        check(!parse_topology("MX", bad, perr), "an unknown character fails");
        check(!parse_topology("M--", bad, perr), "two FFNs on one mixer fail");
    }

    if (failures == 0) std::printf("nemochonk graph test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
