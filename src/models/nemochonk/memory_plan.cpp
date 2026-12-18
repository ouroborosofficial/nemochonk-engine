// src/models/nemochonk/memory_plan.cpp - the dry run of a NemoChonk start (memory_plan.hpp): plan()'s dense tensors
// from the pack's table, the full-context GDP/DSA session state, width-one workspaces, and the same runtime-sized
// expert-stream cache rules as ExpertStream::open.  One card in this integration.
#include "models/nemochonk/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/nemochonk/expert_stream.h"

#include <algorithm>

namespace basalt::models::nemochonk {

namespace {

constexpr int64_t kDefaultContext = 262144;
// One width-one session's small device work set outside the KV/state arrays: activation workspace, logits row,
// expert staging, DSA decode workspace and block tables.  The exact pieces are carved in NemoSession::init_device;
// 8 MiB is deliberately conservative rather than a second copy of their arithmetic.
constexpr uint64_t kSessionWorkspace = 8ull << 20;
// CUDA context/module/runtime memory the dry run cannot attribute to one cudaMalloc.  The auto cache additionally
// leaves kExpertStreamAutoReserveBytes free after this point.
constexpr uint64_t kCudaRuntime = 128ull << 20;

}  // namespace

void NemoModel::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (req.gpus.mode != program::GpuMode::One) {
        p.reason = "nemochonk: the dry run covers one card; gpu-mode peer is the Tier-2 expert-tier integration";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) {
        r.ok = !req.paths.empty() && open_pack(req.paths.front(), r.pack, r.err);
        if (req.paths.empty()) r.err = "no model path";
    });
    if (!read.ok) {
        p.reason = "nemochonk: " + read.err;
        return;
    }
    const Geometry& g = read.pack.geo;
    CacheFormat fmt = CacheFormat::Q4;
    if (!ask.kv.empty() && ask.kv != "fp8" && ask.kv != "q4" && ask.kv != "bf16") {
        p.reason = "nemochonk: --kv " + ask.kv + ": q4, fp8 or bf16";
        return;
    }
    if (ask.kv == "fp8") fmt = CacheFormat::Fp8;
    else if (ask.kv == "bf16") fmt = CacheFormat::Bf16;
    int64_t want = std::min(ask.context > 0 ? ask.context : kDefaultContext, g.context_length);
    const int n_sess = std::max(req.sessions, 1);
    p.kv = cache_format_name(fmt);
    p.context = want;
    p.longest = g.context_length;
    p.experts_total = (int64_t) g.topo.moe_blocks.size() * g.n_expert;
    for (int block : g.topo.moe_blocks) p.experts_total_bytes += read.pack.experts[(size_t) block].total_bytes(g.n_expert);
    p.host.available = ask.host_available;

    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.visible = ask.cards[0].visible;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    const bool streaming_requested = req.diag_tier_vram != 0;
    c.reserve = (uint64_t) std::max(req.vram_reserve_mib, 0) << 20;
    if (streaming_requested) c.reserve = std::max(c.reserve, kExpertStreamAutoReserveBytes);

    // load(): every dense tensor to the card, one allocation each; the token embedding stays in the file.
    for (const auto& [name, t] : read.pack.tensors) {
        if (name == "token_embd.weight") continue;
        if (name.size() >= 14 && name.compare(name.size() - 14, 14, ".qscale_weight") == 0) continue;
        c.weights += core::cuda_malloc_bytes(t.bytes);
    }
    if (c.weights > c.free) {
        p.why = "nemochonk: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    }

    // NemoSession allocates the whole configured context at start: main DSA rows, indexer pages and the fixed GDP
    // recurrent+convolution state.  There is no separately held --kv-pool floor in this integration.
    const uint64_t per_token = kv_bytes_per_token(g, fmt);
    const uint64_t gdp_per_seq = gdp_state_bytes(g);
    const uint64_t kv_one_seq_full = (uint64_t) want * per_token + gdp_per_seq;
    c.kv_per_token = per_token;
    c.kv = kv_one_seq_full * (uint64_t) n_sess;
    c.kv_full = c.kv;
    c.workspace = kSessionWorkspace * (uint64_t) n_sess;
    c.runtime = kCudaRuntime + kernels::sampler_wide_bytes(g.n_vocab);

    const uint64_t fixed = c.weights + c.kv + c.workspace + c.runtime + c.vision + c.reserve;
    if (p.why.empty() && fixed > c.free) {
        p.why = "nemochonk: out of device memory before expert streaming: weights, full-context KV, workspace and reserve need " +
                std::to_string(fixed >> 20) + " MiB, " + std::to_string(c.free >> 20) + " MiB are free";
        // Report the largest context that would fit the same conservative rule, so the largest-context probe remains useful.
        const uint64_t without_kv = fixed - c.kv;
        if (c.free > without_kv && per_token > 0) {
            const uint64_t kv_room = c.free - without_kv;
            const uint64_t one = kv_room / (uint64_t) n_sess;
            if (one > gdp_per_seq) {
                want = (int64_t) ((one - gdp_per_seq) / per_token);
                p.context = want;
            }
        }
    }

    // ExpertStream::open's sizing rules.  The cache is a hot LRU tier, not expert residency: experts absent from it
    // are streamed through the pinned ring from the host source.  They are not CPU-computed and are not committed
    // host RAM in the file-backed bootstrap, so HostMemory::experts/expert_bytes remain zero.
    const int n_layers = (int) g.topo.moe_blocks.size();
    uint64_t blob_bytes = 0;
    if (!g.topo.moe_blocks.empty()) blob_bytes = read.pack.experts[(size_t) g.topo.moe_blocks.front()].blob_bytes;
    int slots = 0;
    if (p.why.empty() && streaming_requested && blob_bytes > 0 && fixed < c.free) {
        const uint64_t room = c.free - fixed;
        const int fits_slots = (int) (room / blob_bytes);
        const int minimum = n_layers * g.n_used;
        if (req.diag_tier_vram > 0) {
            const int wanted = n_layers * req.diag_tier_vram;
            slots = req.diag_tier_vram >= g.n_used && wanted <= fits_slots ? wanted : 0;
        } else if (req.expert_cache > 0) {
            slots = req.expert_cache >= minimum && req.expert_cache <= fits_slots ? (int) req.expert_cache : 0;
        } else {
            slots = fits_slots >= minimum ? fits_slots : 0;
        }
    }
    c.experts = slots;
    c.experts_full = slots;
    c.expert_bytes = blob_bytes * (uint64_t) slots;
    p.cards.push_back(c);
    if (slots > 0) {
        p.host.pinned = (uint64_t) kExpertStreamPinSlots * blob_bytes + (uint64_t) n_sess * 256;
    }
}

}  // namespace basalt::models::nemochonk
