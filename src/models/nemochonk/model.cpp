// src/models/nemochonk/model.cpp - loads a NemoChonk pack: the dense tensors of the text model onto the GPU (the
// token embedding stays in the file, its rows read per token), the experts as the section the tier will serve, the
// wide-residual coefficients computed on host, and the sessions of the skeleton.
#include "models/nemochonk/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/nemochonk/cpu_moe.hpp"
#include "models/nemochonk/expert_stream.h"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"
#include "models/nemochonk/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::nemochonk {

namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBf16 = 30;

// the default context of a start that passes no --max-context: a fraction of the trained 1 MiB, what the caches of
// the 8 DSA layers make practical on one card; the engine's shared default applies when smaller
constexpr int64_t kDefaultContext = 262144;
constexpr int64_t kMinContext = 4096;

}  // namespace

NemoModel::NemoModel() = default;

NemoModel::~NemoModel() {
    {
        core::OnDevice here(device_);
        release_vision();
        for (auto& [name, t] : dev_) {
            if (t.ptr) cudaFree(t.ptr);
        }
        for (auto& [name, t] : mtp_dev_) {
            if (t.ptr) cudaFree(t.ptr);
        }
        if (gdp_conv_w_ != nullptr) cudaFree(gdp_conv_w_);
        if (gdp_a_log_ != nullptr) cudaFree(gdp_a_log_);
        if (gdp_dt_bias_ != nullptr) cudaFree(gdp_dt_bias_);
        if (mtp_copy_stream_ != nullptr) {
            cudaStreamSynchronize((cudaStream_t) mtp_copy_stream_);
            cudaStreamDestroy((cudaStream_t) mtp_copy_stream_);
        }
        if (mtp_promo_event_ != nullptr) cudaEventDestroy((cudaEvent_t) mtp_promo_event_);
        for (auto& sl : mtp_slots_) {
            if (sl.event != nullptr) cudaEventDestroy((cudaEvent_t) sl.event);
        }
        if (mtp_vram_pool_ != nullptr) cudaFree(mtp_vram_pool_);
        if (mtp_experts_pinned_ && mtp_experts_ram_ != nullptr) cudaHostUnregister(mtp_experts_ram_);
        if (mtp_vram_lookups_ > 0) {
            basalt::log::info("basalt nemochonk", "MTP expert VRAM cache: %llu/%llu hit (%.1f%%)",
                              (unsigned long long) mtp_vram_hits_, (unsigned long long) mtp_vram_lookups_,
                              100.0 * (double) mtp_vram_hits_ / (double) mtp_vram_lookups_);
        }
    }
    if (mtp_experts_ram_ != nullptr) platform::free_aligned(mtp_experts_ram_);
    if (embd_fd_ >= 0) platform::close_fd(embd_fd_);
    if (experts_fd_ >= 0) platform::close_fd(experts_fd_);
    if (mtp_fd_ >= 0) platform::close_fd(mtp_fd_);
}

bool NemoModel::open_vision(std::string& err) {
    if (vision_open_) return true;
    if (pack_.vision.empty()) {
        err = "the pack has no vision/mmproj section";
        return false;
    }
    if (!vision_mp_.open(pack_.vision, err, vision::kPixtralProjector, true)) return false;
    const vision::Hparams& h = vision_mp_.hp();
    if (h.proj != pack_.geo.n_embd || h.image_token <= 0 || h.image_break <= 0 || h.image_end <= 0) {
        err = "the Pixtral projector does not match the text model";
        vision_mp_.release();
        return false;
    }
    if (!vision_enc_.open(vision_mp_, err) || !vision_enc_.create(err)) {
        vision_mp_.release();
        return false;
    }
    vision_workspace_bytes_ = vision_enc_.arena_bytes(vision::pixtral_max_visual(h));
    vision_open_ = true;
    return true;
}

bool NemoModel::attach_vision(std::string& err) {
    if (!open_vision(err)) return false;
    if (vision_arena_ != nullptr) return true;
    const cudaError_t e = cudaMalloc(&vision_arena_, vision_workspace_bytes_);
    if (e != cudaSuccess) {
        err = std::string("cudaMalloc the Pixtral encoder arena: ") + cudaGetErrorString(e);
        return false;
    }
    if (!vision_enc_.attach(vision_arena_, vision_workspace_bytes_, vision::pixtral_max_visual(vision_mp_.hp()), err)) {
        cudaFree(vision_arena_);
        vision_arena_ = nullptr;
        return false;
    }
    return true;
}

void NemoModel::release_vision() {
    if (vision_arena_ == nullptr) return;
    vision_enc_.detach();
    cudaFree(vision_arena_);
    vision_arena_ = nullptr;
}

const DevTensor* NemoModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

const DevTensor* NemoModel::mtp_tensor(const std::string& name) const {
    auto it = mtp_dev_.find(name);
    return it == mtp_dev_.end() ? nullptr : &it->second;
}

const uint8_t* NemoModel::mtp_expert_blob(int expert) const {
    if (mtp_experts_ram_ == nullptr || expert < 0 || expert >= pack_.geo.n_expert) return nullptr;
    return mtp_experts_ram_ + (size_t) expert * pack_.mtp_experts.blob_bytes;
}

void NemoModel::mtp_lookup_hybrid(const int32_t* experts, int count, MtpHybridPlan& out) {
    out.n_gpu = 0;
    out.n_cpu = 0;
    if (experts == nullptr || count <= 0) return;
    if (count > MtpHybridPlan::kMaxReq) count = MtpHybridPlan::kMaxReq;
    if (!mtp_vram_ready()) {
        for (int i = 0; i < count; ++i) {
            out.cpu_idx[out.n_cpu] = i;
            out.cpu_blobs[out.n_cpu] = mtp_expert_blob(experts[i]);
            ++out.n_cpu;
        }
        return;
    }

    std::lock_guard<std::mutex> lk(mtp_lru_mu_);
    cudaStream_t cstream = (cudaStream_t) mtp_copy_stream_;
    cudaEvent_t pevent = (cudaEvent_t) mtp_promo_event_;
    int promo_left = 0;
    if (mtp_experts_pinned_ && cstream != nullptr && pevent != nullptr) {
        if (mtp_promo_inflight_ && cudaEventQuery(pevent) == cudaSuccess) mtp_promo_inflight_ = false;
        if (!mtp_promo_inflight_) promo_left = 4;
    }

    int hit_slots[MtpHybridPlan::kMaxReq];
    int n_hits = 0;
    int promo_queued = 0;
    const size_t blob_bytes = (size_t) pack_.mtp_experts.blob_bytes;

    for (int i = 0; i < count; ++i) {
        const int e = experts[i];
        if (e < 0 || e >= 512) continue;
        ++mtp_vram_lookups_;
        const int sl = mtp_slot_of_exp_[(size_t) e];
        if (sl >= 0) {
            MtpCacheSlot& s = mtp_slots_[(size_t) sl];
            if (s.bg_filling && cudaEventQuery((cudaEvent_t) s.event) == cudaSuccess) s.bg_filling = false;
            if (!s.bg_filling) {
                ++mtp_vram_hits_;
                s.tick = ++mtp_tick_;
                s.in_use = true;
                hit_slots[n_hits++] = sl;
                out.gpu_idx[out.n_gpu] = i;
                out.gpu_slots[out.n_gpu] = sl;
                out.gpu_ptrs[out.n_gpu] = mtp_vram_pool_ + (size_t) sl * mtp_vram_stride_;
                ++out.n_gpu;
                continue;
            }
        }
        const uint8_t* src = mtp_expert_blob(e);
        out.cpu_idx[out.n_cpu] = i;
        out.cpu_blobs[out.n_cpu] = src;
        ++out.n_cpu;

        if (promo_left > 0 && sl < 0 && src != nullptr) {
            int victim_idx = -1;
            uint64_t best_tick = UINT64_MAX;
            for (int j = 0; j < mtp_vram_slots_; ++j) {
                const MtpCacheSlot& cand = mtp_slots_[(size_t) j];
                if (cand.in_use || cand.bg_filling) continue;
                if (cand.owner < 0) { victim_idx = j; break; }
                if (cand.tick < best_tick) { best_tick = cand.tick; victim_idx = j; }
            }
            if (victim_idx >= 0) {
                MtpCacheSlot& v = mtp_slots_[(size_t) victim_idx];
                if (v.owner >= 0) mtp_slot_of_exp_[(size_t) v.owner] = -1;
                v.owner = e;
                v.tick = ++mtp_tick_;
                v.bg_filling = true;
                mtp_slot_of_exp_[(size_t) e] = victim_idx;
                uint8_t* dst = mtp_vram_pool_ + (size_t) victim_idx * mtp_vram_stride_;
                cudaError_t ce = cudaSuccess;
                if (v.event_valid) ce = cudaStreamWaitEvent(cstream, (cudaEvent_t) v.event, 0);
                if (ce == cudaSuccess) ce = cudaMemcpyAsync(dst, src, blob_bytes, cudaMemcpyHostToDevice, cstream);
                if (ce == cudaSuccess) ce = cudaEventRecord((cudaEvent_t) v.event, cstream);
                if (ce == cudaSuccess) {
                    v.event_valid = true;
                    --promo_left;
                    ++promo_queued;
                } else {
                    v.bg_filling = false;
                    v.owner = -1;
                    mtp_slot_of_exp_[(size_t) e] = -1;
                }
            } else {
                promo_left = 0;
            }
        }
    }
    if (promo_queued > 0) {
        if (cudaEventRecord(pevent, cstream) == cudaSuccess) mtp_promo_inflight_ = true;
        (void) cudaStreamQuery(cstream);
    }
    for (int k = 0; k < n_hits; ++k) mtp_slots_[(size_t) hit_slots[k]].in_use = false;
}

void NemoModel::mtp_note_use(const int* slots, int n_slots, void* compute_stream) {
    if (!mtp_vram_ready() || slots == nullptr || n_slots <= 0) return;
    std::lock_guard<std::mutex> lk(mtp_lru_mu_);
    cudaStream_t cs = (cudaStream_t) compute_stream;
    for (int i = 0; i < n_slots; ++i) {
        const int sl = slots[i];
        if (sl >= 0 && sl < mtp_vram_slots_) {
            MtpCacheSlot& s = mtp_slots_[(size_t) sl];
            if (cudaEventRecord((cudaEvent_t) s.event, cs) == cudaSuccess) s.event_valid = true;
        }
    }
}

bool NemoModel::expert_blob_offset(int block, int expert, uint64_t& offset) const {
    offset = 0;
    if (block < 0 || block >= (int) pack_.experts.size()) return false;
    const ExpertLayer& layer = pack_.experts[(size_t) block];
    if (layer.block < 0 || expert < 0 || expert >= pack_.geo.n_expert) return false;
    const uint64_t rel = layer.blob_offset(expert, pack_.geo.n_expert);
    offset = pack_.experts_range.offset + rel;
    return true;
}

const void* NemoModel::gdp_conv_weights(int ordinal) const {
    return (const uint8_t*) gdp_conv_w_ + (size_t) ordinal * (16896ull * 4 * 2);
}

const float* NemoModel::gdp_a_log(int ordinal) const {
    return gdp_a_log_ + (size_t) ordinal * 24;
}

const float* NemoModel::gdp_dt_bias(int ordinal) const {
    return gdp_dt_bias_ + (size_t) ordinal * 24;
}

bool NemoModel::load(core::LoadPlan& reads, std::string& err) {
    uint64_t total = 0;
    const int dense_file = reads.file_fd(embd_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        // the untied embedding stays in the file: its rows are gathered per token (262144 x 3072 bf16 = 1.5 GiB of
        // table a token touches one row of), exactly the deepseek41 arrangement
        if (name == "token_embd.weight") continue;
        // Skip unused .qscale_weight provenance tables (never read for FFN/shared_experts, nor for pre-converted Q8_0 DSA weights).
        if (name.size() >= 14 && name.compare(name.size() - 14, 14, ".qscale_weight") == 0) {
            const std::string wname = name.substr(0, name.size() - 14) + ".weight";
            const TensorRef* wt = pack_.find(wname);
            const bool is_dsa_attn = name.find(".attention.") != std::string::npos;
            if (!is_dsa_attn || (wt != nullptr && wt->type != kTypeBf16)) continue;
        }
        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        core::OnDevice here(device_);
        if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = dense_file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = device_;
        it.conv = core::Conv::Copy;
        reads.add(it);
        total += d.bytes;
        dev_.emplace(name, std::move(d));
    }

    // Expert bytes are deliberately not a load item.  The whole section is 44.6 GiB on the target pack, larger than
    // the workstation's spare RAM; committing a second host copy (including a pagefile-backed one) both slows the
    // load and competes with the production system.  ExpertStream maps this file range after sessions are sized and
    // lets the OS page cache be the host tier; --diag-tier-vram 0 keeps the synchronous per-expert fallback.
    const uint64_t expert_bytes = pack_.experts_range.bytes;
    basalt::log::info("basalt nemochonk",
                      "experts: %.2f GiB remain file-backed (no committed host copy)",
                      (double) expert_bytes / (1024.0 * 1024.0 * 1024.0));

    basalt::log::info("basalt nemochonk", "%zu dense tensors, %.2f GiB on the GPU (the token embedding stays in the file)",
                      dev_.size(), (double) total / (1024.0 * 1024.0 * 1024.0));

    // Load the 1-layer repeated MTP drafter's dense GGUF tensors when --spec >= 2.
    if (spec_ >= 2 && !pack_.mtp_gguf.empty() && !pack_.mtp_experts_range.empty()) {
        try {
            GgufFile mtp_g(pack_.mtp_gguf.path, pack_.mtp_gguf.offset, pack_.mtp_gguf.bytes);
            mtp_fd_ = platform::open_fd_utf8(pack_.mtp_gguf.path);
            if (mtp_fd_ < 0) {
                err = "cannot open MTP section file " + pack_.mtp_gguf.path;
                return false;
            }
            const int mtp_file = reads.file_fd(mtp_fd_);
            const uint64_t data_base = pack_.mtp_gguf.offset + mtp_g.data_start();
            uint64_t mtp_total = 0;
            for (const auto& t : mtp_g.tensors()) {
                DevTensor d;
                d.type = (int) t.type;
                d.bytes = tensor_payload_bytes(t);
                d.shape.assign(t.shape.begin(), t.shape.end());
                core::OnDevice here(device_);
                if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
                    err = "out of device memory loading MTP tensor " + t.name;
                    return false;
                }
                core::LoadItem it;
                it.file = mtp_file;
                it.off = data_base + t.offset;
                it.bytes = d.bytes;
                it.dev = d.ptr;
                it.device = device_;
                it.conv = core::Conv::Copy;
                reads.add(it);
                mtp_total += d.bytes;
                mtp_dev_.emplace(t.name, std::move(d));
            }
            basalt::log::info("basalt nemochonk", "MTP drafter: %zu tensors queued (%.1f MiB before Q8_0 compact)",
                              mtp_dev_.size(), (double) mtp_total / (1024.0 * 1024.0));
        } catch (const std::exception& ex) {
            basalt::log::warn("basalt nemochonk", "MTP drafter disabled (failed to open mtp/gguf: %s)", ex.what());
            mtp_dev_.clear();
        }
    }
    return true;
}

// the wide-residual coefficients of every connection, computed on host from the checkpoint values: the pack stores
// the [3] logits as bf16; read_coefs/write_coefs (wide_residual.hpp) are the reference math of SPEC-GRAPH section 4
bool NemoModel::fill_coefs(std::string& err) {
    const Geometry& g = pack_.geo;
    auto read_logits = [&](const std::string& name, float out[kStreams]) -> bool {
        const TensorRef* t = pack_.find(name);
        if (!t || t->type != kTypeBf16 || t->bytes != (uint64_t) kStreams * 2) {
            err = name + ": the connection logits are not the bf16 [3] the graph expects";
            return false;
        }
        uint8_t raw[kStreams * 2];
        if (!platform::pread_all(embd_fd_, raw, sizeof(raw), t->offset)) {
            err = name + ": cannot read the connection logits";
            return false;
        }
        for (int s = 0; s < kStreams; ++s) {
            const uint32_t bits = (uint32_t) (raw[2 * s] | (uint32_t) raw[2 * s + 1] << 8) << 16;
            std::memcpy(out + s, &bits, 4);
        }
        return true;
    };
    coefs_.assign((size_t) g.n_blocks, {});
    for (const Block& b : g.topo.blocks) {
        ConnectionCoefs& c = coefs_[(size_t) b.index];
        float rd[kStreams], wr[kStreams], ret[kStreams];
        const std::string base = "blk." + std::to_string(b.index) + ".";
        if (!read_logits(base + "attention_connection.reader.read_logit", rd)) return false;
        if (!read_logits(base + "attention_connection.writer.write_logit", wr)) return false;
        if (!read_logits(base + "attention_connection.writer.discount.retention_logit", ret)) return false;
        c.att_read = read_coefs(rd);
        c.att_write = write_coefs(wr, ret, g.max_forget);
        if (!b.has_ffn()) continue;
        if (!read_logits(base + "ffn_connection.reader.read_logit", rd)) return false;
        if (!read_logits(base + "ffn_connection.writer.write_logit", wr)) return false;
        if (!read_logits(base + "ffn_connection.writer.discount.retention_logit", ret)) return false;
        c.ffn_read = read_coefs(rd);
        c.ffn_write = write_coefs(wr, ret, g.max_forget);
        if (b.ffn == FfnType::Moe) {
            if (!read_logits(base + "shortcut_moe_reader.read_logit", rd)) return false;
            c.shortcut_read = read_coefs(rd);
        }
    }
    float fin[kStreams];
    if (!read_logits("wide_residual_readout.read_logit", fin)) return false;
    final_readout_ = read_coefs(fin);
    coefs_done_ = true;
    return true;
}

bool NemoModel::prepare_weights(std::string& err) {
    core::OnDevice here(device_);
    const Geometry& g = pack_.geo;

    auto cuda_err = [&](const char* what, cudaError_t e) {
        err = std::string(what) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + ")";
        return false;
    };
    auto weight = [&](int block, const char* suffix, int rows, int cols) -> const DevTensor* {
        const std::string name = "blk." + std::to_string(block) + "." + suffix;
        const DevTensor* w = tensor(name);
        const uint64_t want = (uint64_t) rows * cols * 2;
        if (w == nullptr || w->ptr == nullptr || w->type != kTypeBf16 || w->bytes != want) {
            err = name + ": expected a resident BF16 [" + std::to_string(rows) + "," + std::to_string(cols) + "] weight";
            return nullptr;
        }
        return w;
    };

    // DSA's projection matrices are the one place where the scaled-BF16 fp8 grid is a numerics contract: the
    // validated oracle materializes qscale-divided/e4m3-rounded/rescaled effective weights.  The MoE shared expert
    // and dense FFN deliberately do NOT do this conversion: their torch oracle contract is the checkpoint BF16 as
    // the effective weight (torch_ref/layers.py scaled_bf16).
    struct ScaledJob { const char* suffix; int rows, cols; };
    constexpr ScaledJob jobs[] = {
        {"attention.wq.weight", 4096, 3072},
        {"attention.wk.weight", 256, 3072},
        {"attention.wv.weight", 256, 3072},
        {"attention.wo.weight", 3072, 4096},
        {"attention.indexer.wq_b.weight", 512, 3072},
    };
    for (int block : g.topo.dsa_blocks) {
        for (const ScaledJob& job : jobs) {
            const std::string wname = "blk." + std::to_string(block) + "." + job.suffix;
            const DevTensor* w = tensor(wname);
            if (w == nullptr || w->ptr == nullptr) {
                err = wname + ": missing resident DSA projection";
                return false;
            }
            if (w->type != kTypeBf16) continue;   // pre-converted and quantized offline (e.g. Q8_0)
            if (w->bytes != (uint64_t) job.rows * job.cols * 2) {
                err = wname + ": expected BF16 [" + std::to_string(job.rows) + "," + std::to_string(job.cols) + "]";
                return false;
            }
            const std::string qname = qscale_name(wname);
            const DevTensor* qs = tensor(qname);
            const uint64_t qbytes = (uint64_t) job.rows * (job.cols / 32) * 4;
            if (qs == nullptr || qs->ptr == nullptr || qs->type != kTypeF32 || qs->bytes != qbytes) {
                err = qname + ": expected the resident F32 [out,in/32] qscale table";
                return false;
            }
            nk::convert_scaled_bf16((uint16_t*) w->ptr, (const float*) qs->ptr, job.rows, job.cols, nullptr);
        }
    }
    if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) return cuda_err("scaled-BF16 weight conversion", e);
    // Free temporary DSA qscale buffers now that conversion has finished.
    for (auto it = dev_.begin(); it != dev_.end(); ) {
        if (it->first.size() >= 14 && it->first.compare(it->first.size() - 14, 14, ".qscale_weight") == 0) {
            if (it->second.ptr) cudaFree(it->second.ptr);
            it = dev_.erase(it);
        } else {
            ++it;
        }
    }

    // Prepare MTP drafter weights: apply scaled-BF16 effective conversion where qscale_weight exists,
    // free temporary qscales, and compact large 2D BF16 projections to Q8_0 (~85 MiB VRAM, 2x faster GEMV).
    if (!mtp_dev_.empty()) {
        struct MtpScaledJob { const char* name; int rows, cols; };
        constexpr MtpScaledJob mtp_scaled[] = {
            {"mtp_linear.weight", 3072, 6144},
            {"blk.0.attention.wq.weight", 4096, 3072},
            {"blk.0.attention.wk.weight", 256, 3072},
            {"blk.0.attention.wv.weight", 256, 3072},
            {"blk.0.attention.wo.weight", 3072, 4096},
            {"blk.0.attention.indexer.wq_b.weight", 512, 3072},
            {"blk.0.shared_experts.w1.weight", 4096, 3072},
            {"blk.0.shared_experts.w2.weight", 3072, 4096},
        };
        for (const MtpScaledJob& job : mtp_scaled) {
            auto wit = mtp_dev_.find(job.name);
            if (wit == mtp_dev_.end() || wit->second.type != kTypeBf16) continue;
            const std::string qname = qscale_name(job.name);
            auto qit = mtp_dev_.find(qname);
            if (qit != mtp_dev_.end() && qit->second.ptr != nullptr && qit->second.type == kTypeF32) {
                nk::convert_scaled_bf16((uint16_t*) wit->second.ptr, (const float*) qit->second.ptr,
                                        job.rows, job.cols, nullptr);
            }
        }
        if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) return cuda_err("MTP scaled-BF16 conversion", e);
        for (auto it = mtp_dev_.begin(); it != mtp_dev_.end(); ) {
            if (it->first.size() >= 14 && it->first.compare(it->first.size() - 14, 14, ".qscale_weight") == 0) {
                if (it->second.ptr) cudaFree(it->second.ptr);
                it = mtp_dev_.erase(it);
            } else {
                ++it;
            }
        }
        // Compact large 2D BF16 projections to Q8_0 on GPU (lossless-quality drafter, 2x smaller + 2x faster).
        struct MtpQ8Job { const char* name; int rows, cols; };
        constexpr MtpQ8Job mtp_q8[] = {
            {"mtp_linear.weight", 3072, 6144},
            {"blk.0.attention.wq.weight", 4096, 3072},
            {"blk.0.attention.wk.weight", 256, 3072},
            {"blk.0.attention.wv.weight", 256, 3072},
            {"blk.0.attention.wo.weight", 3072, 4096},
            {"blk.0.attention.indexer.wq_b.weight", 512, 3072},
            {"blk.0.shared_experts.w1.weight", 4096, 3072},
            {"blk.0.shared_experts.w2.weight", 3072, 4096},
            {"blk.0.routed_expert_down_proj.weight", 768, 3072},
            {"blk.0.routed_expert_up_proj.weight", 3072, 768},
        };
        uint64_t mtp_final_bytes = 0;
        for (const MtpQ8Job& job : mtp_q8) {
            auto wit = mtp_dev_.find(job.name);
            if (wit == mtp_dev_.end() || wit->second.type != kTypeBf16) continue;
            const int64_t elems = (int64_t) job.rows * job.cols;
            const uint64_t q8_bytes = (uint64_t) job.rows * ggml_row_bytes(kTypeQ8_0, job.cols);
            void* q8_ptr = nullptr;
            if (cudaMalloc(&q8_ptr, q8_bytes) != cudaSuccess) return cuda_err("cudaMalloc MTP Q8_0", cudaErrorMemoryAllocation);
            nk::quantize_bf16_to_q8_0((const uint16_t*) wit->second.ptr, q8_ptr, elems, nullptr);
            if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
                cudaFree(q8_ptr);
                return cuda_err("MTP Q8_0 quantize", e);
            }
            cudaFree(wit->second.ptr);
            wit->second.ptr = q8_ptr;
            wit->second.type = kTypeQ8_0;
            wit->second.bytes = q8_bytes;
        }
        for (const auto& [k, v] : mtp_dev_) mtp_final_bytes += v.bytes;
        basalt::log::info("basalt nemochonk", "MTP drafter weights prepared: %zu tensors, %.1f MiB VRAM (Q8_0 compacted)",
                          mtp_dev_.size(), (double) mtp_final_bytes / (1024.0 * 1024.0));
    }

    // K1 consumes one concatenated dim-first [16896][4] BF16 convolution table and fp32 A_log/dt_bias per layer.
    // The pack carries q/k/v as three already dim-first BF16 [dim][4] tensors and the two scalar tables as BF16,
    // so this is a layout concatenation plus exact widening, not a numerics conversion.
    constexpr uint64_t q_conv_bytes = 3072ull * 4 * 2;
    constexpr uint64_t k_conv_bytes = 9216ull * 4 * 2;
    constexpr uint64_t v_conv_bytes = 4608ull * 4 * 2;
    constexpr uint64_t conv_layer_bytes = q_conv_bytes + k_conv_bytes + v_conv_bytes;
    const size_t n_gdp = g.topo.gdp_blocks.size();
    if (n_gdp == 0) {
        err = "the topology has no GDP blocks";
        return false;
    }
    if (cudaError_t e = cudaMalloc(&gdp_conv_w_, conv_layer_bytes * n_gdp); e != cudaSuccess)
        return cuda_err("cudaMalloc GDP convolution weights", e);
    if (cudaError_t e = cudaMalloc((void**) &gdp_a_log_, n_gdp * 24 * sizeof(float)); e != cudaSuccess)
        return cuda_err("cudaMalloc GDP A_log", e);
    if (cudaError_t e = cudaMalloc((void**) &gdp_dt_bias_, n_gdp * 24 * sizeof(float)); e != cudaSuccess)
        return cuda_err("cudaMalloc GDP dt_bias", e);

    for (size_t ord = 0; ord < n_gdp; ++ord) {
        const int block = g.topo.gdp_blocks[ord];
        const DevTensor* qc = weight(block, "attention.q_conv1d.weight", 3072, 4);
        const DevTensor* kc = weight(block, "attention.k_conv1d.weight", 9216, 4);
        const DevTensor* vc = weight(block, "attention.v_conv1d.weight", 4608, 4);
        const DevTensor* alog = weight(block, "attention.decay.A_log", 24, 1);
        const DevTensor* dtb = weight(block, "attention.decay.dt_bias", 24, 1);
        if (qc == nullptr || kc == nullptr || vc == nullptr || alog == nullptr || dtb == nullptr) return false;
        uint8_t* dst = (uint8_t*) gdp_conv_w_ + ord * conv_layer_bytes;
        if (cudaError_t e = cudaMemcpy(dst, qc->ptr, q_conv_bytes, cudaMemcpyDeviceToDevice); e != cudaSuccess)
            return cuda_err("copy GDP q convolution weights", e);
        if (cudaError_t e = cudaMemcpy(dst + q_conv_bytes, kc->ptr, k_conv_bytes, cudaMemcpyDeviceToDevice); e != cudaSuccess)
            return cuda_err("copy GDP k convolution weights", e);
        if (cudaError_t e = cudaMemcpy(dst + q_conv_bytes + k_conv_bytes, vc->ptr, v_conv_bytes, cudaMemcpyDeviceToDevice); e != cudaSuccess)
            return cuda_err("copy GDP v convolution weights", e);
        nk::bf16_to_f32((const uint16_t*) alog->ptr, gdp_a_log_ + ord * 24, 24, nullptr);
        nk::bf16_to_f32((const uint16_t*) dtb->ptr, gdp_dt_bias_ + ord * 24, 24, nullptr);
    }

    if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) return cuda_err("weight preparation", e);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return cuda_err("weight preparation kernel launch", e);
    basalt::log::info("basalt nemochonk",
                      "weights prepared: %zu DSA scaled-BF16 projection sets effective-converted, %zu GDP layer tables adapted",
                      g.topo.dsa_blocks.size(), n_gdp);
    return true;
}

core::ExpertTierSpec NemoModel::tier_spec() const {
    // the integration contract of lane K2: the tier moves these blobs without reading them.  Where the shared
    // expert kernels assume a gated [gate|up|down] blob of input width n_embd, NemoChonk's blob is NON-GATED
    // [w1 up rows | w2 down rows] of input width 768 (the latent), activation relu(16*tanh(x/16))^2 - the tier
    // kernels' adaptation is the lane's work, this spec is what they are given.
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt nemochonk";
    s.name = "nemochonk";
    s.n_layers = (int) g.topo.moe_blocks.size();
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;    // the expert input width is the latent, as ernie55's latent MoE already arranges
    s.n_ff = g.n_ff_exp;
    for (int block : g.topo.moe_blocks) {
        const ExpertLayer& e = pack_.experts[(size_t) block];
        core::ExpertTierSpec::Layer tl;
        tl.gu_type = e.gu_type;
        tl.d_type = e.d_type;
        tl.offset = e.offset;
        tl.blob_bytes = e.blob_bytes;
        tl.clamp = 0.0f;
        s.layers.push_back(tl);
        s.share_stride = std::max<uint64_t>(s.share_stride, e.blob_bytes);
    }
    s.path = pack_.experts_range.path;
    s.fd = experts_fd_;
    s.range = pack_.experts_range;
    s.gpus = gpus_;
    s.diag_tier_ram = tiers_.diag_tier_ram;
    s.diag_tier_vram = tiers_.diag_tier_vram;
    s.diag_tier_frozen = tiers_.diag_tier_frozen;
    s.route_tail_skip = tiers_.route.tail_skip;
    s.route_prior = tiers_.route.prior;
    s.vram_reserve_mib = tiers_.vram_reserve_mib;
    s.expert_cache = tiers_.expert_cache;
    s.resident_budget = tiers_.resident_budget;
    s.pool_workers = tiers_.pool_workers;
    s.pool_affinity = tiers_.pool_affinity;
    s.pool_affinity_given = tiers_.pool_affinity_given;
    s.expert_profile = tiers_.expert_profile;
    s.share_max_tokens = 8192;
    return s;
}

core::KvFloorShape NemoModel::kv_floor_shape() const {
    // the KV floor arithmetic of --kv-pool full|N: the caches a conversation of p positions maps, over the model's
    // 8 DSA layers; the GDP state is a fixed per-sequence cost the shape counts in every conversation
    const Geometry& g = pack_.geo;
    const uint64_t per_token = kv_bytes_per_token(g, cache_format_);
    const uint64_t fixed = gdp_state_bytes(g);
    core::KvFloorShape shape;
    shape.plan.slots = std::max(tiers_.sessions, 1);
    shape.plan.context = ctx_;
    shape.plan.conv = [per_token, fixed](int64_t p) { return fixed + (uint64_t) p * per_token; };
    return shape;
}

model::Result NemoModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "nemochonk: no model path"};
    std::string err;
    path_ = req.paths.front();
    if (!open_pack(path_, pack_, err)) return {model::Status::Error, "nemochonk: " + err};
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = "nemochonk";
    desc_.n_layers = g.n_blocks;   // engine blocks, not the 72 sublayers
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    for (int block : g.topo.moe_blocks) {
        desc_.expert_gate_up_type.push_back(pack_.experts[(size_t) block].gu_type);
        desc_.expert_down_type.push_back(pack_.experts[(size_t) block].d_type);
    }
    embd_fd_ = platform::open_fd_utf8(pack_.gguf_path);
    experts_fd_ = platform::open_fd_utf8(pack_.experts_range.path);
    if (embd_fd_ < 0 || experts_fd_ < 0)
        return {model::Status::Error, "nemochonk: cannot open " + (embd_fd_ < 0 ? pack_.gguf_path : pack_.experts_range.path)};
    if (!req.kv.empty() && req.kv != "fp8" && req.kv != "q4" && req.kv != "bf16")
        return {model::Status::Error, "nemochonk: --kv " + req.kv + ": q4, fp8 or bf16"};
    cache_format_ = req.kv == "fp8" ? CacheFormat::Fp8 : (req.kv == "bf16" ? CacheFormat::Bf16 : CacheFormat::Q4);
    diag_dump_ = req.diag_dump;
    tiers_ = req;
    gpus_ = req.gpus;
    spec_ = req.spec >= 2 ? std::min(req.spec, 8) : 0;
    vision_requested_ = req.vision;
    if (!load(reads, err)) return {model::Status::Error, "nemochonk: " + err};

    // the context: the requested one capped by the trained length; size across all concurrent sessions
    // leaving room for the dynamic+static VRAM expert cache.
    const int n_sess = std::max(req.sessions, 1);
    ctx_ = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (g.context_length > 0) ctx_ = std::min(ctx_, g.context_length);
    {
        core::OnDevice here(device_);
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why))
            return {model::Status::Error, "nemochonk: cannot query the free device memory: " + why};
        const uint64_t extra_dsa = (!mtp_dev_.empty()) ? (kv_row_bytes(cache_format_) + (cache_format_ == CacheFormat::Bf16 ? kIndexRowBf16 : kIndexRowFp8)) : 0;
        const uint64_t per_tok = kv_bytes_per_token(g, cache_format_) + extra_dsa;
        const uint64_t gdp_b = gdp_state_bytes(g);
        const uint64_t kv_budget = (free_b * 3) / 4;
        const uint64_t kv_total = (uint64_t) n_sess * ((uint64_t) ctx_ * per_tok + gdp_b);
        if (kv_total > kv_budget) {
            const uint64_t per_sess_room = kv_budget / (uint64_t) n_sess;
            const int64_t fits = per_sess_room > gdp_b ? (int64_t) ((per_sess_room - gdp_b) / per_tok) : 0;
            if (fits < kMinContext)
                return {model::Status::Error,
                        "nemochonk: out of device memory: " + std::to_string(n_sess) + " sessions x " +
                            std::to_string(kMinContext) +
                            " tokens of KV do not fit beside the weights; lower --max-running or --max-context"};
            ctx_ = fits;
            basalt::log::info("basalt nemochonk",
                              "context shrunk to %lld tokens (%d sessions): the DSA caches of the ask did not fit",
                              (long long) ctx_, n_sess);
        }
        basalt::log::info("basalt nemochonk",
                          "context %lld tokens x %d session(s) (DSA caches: %.2f GiB total, --kv %s; GDP state %.1f MiB/seq)",
                          (long long) ctx_, n_sess,
                          (double) ((uint64_t) n_sess * (uint64_t) ctx_ * per_tok) / (1024.0 * 1024.0 * 1024.0),
                          cache_format_name(cache_format_), (double) gdp_b / (1024.0 * 1024.0));
    }
    if (!fill_coefs(err)) return {model::Status::Error, "nemochonk: " + err};

    // the skeleton sessions: the forward plan validated, the compute refused until the Tier-2 lanes land
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        auto s = std::make_unique<NemoSession>(*this);
        if (!s->init(err)) return {model::Status::Error, "nemochonk: " + err};
        sessions.push_back(std::move(s));
    }
    return {};
}

model::Result NemoModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (!prepare_weights(err)) return {model::Status::Error, "nemochonk: " + err};

    // Load the 512 MXFP4 MTP experts (~1.71 GiB) into aligned host RAM for zero-VRAM AVX-512 drafting.
    if (!mtp_dev_.empty() && !pack_.mtp_experts_range.empty() && pack_.mtp_experts.blob_bytes > 0) {
        const size_t want_bytes = (size_t) pack_.mtp_experts_range.bytes;
        mtp_experts_ram_ = (uint8_t*) platform::alloc_aligned(want_bytes, 4096);
        if (mtp_experts_ram_ != nullptr) {
            const int fd = platform::open_fd_utf8(pack_.mtp_experts_range.path);
            bool ok_read = false;
            if (fd >= 0) {
                ok_read = platform::pread_all(fd, mtp_experts_ram_, want_bytes, pack_.mtp_experts_range.offset);
                platform::close_fd(fd);
            }
            if (ok_read) {
                mtp_experts_ram_bytes_ = want_bytes;
                mtp_ready_ = true;
                if (cudaHostRegister(mtp_experts_ram_, want_bytes, cudaHostRegisterPortable) == cudaSuccess) {
                    mtp_experts_pinned_ = true;
                } else {
                    (void) cudaGetLastError();
                }
                int want_mtp_slots = 160;
                if (const char* ev = std::getenv("BASALT_MTP_VRAM_SLOTS"); ev != nullptr && ev[0] != '\0')
                    want_mtp_slots = std::clamp(std::atoi(ev), 0, pack_.geo.n_expert);
                mtp_slot_of_exp_.fill(-1);
                if (want_mtp_slots > 0) {
                    const size_t stride = ((size_t) pack_.mtp_experts.blob_bytes + 255ull) & ~255ull;
                    const size_t pool_bytes = (size_t) want_mtp_slots * stride;
                    if (cudaMalloc(&mtp_vram_pool_, pool_bytes) == cudaSuccess) {
                        mtp_vram_slots_ = want_mtp_slots;
                        mtp_vram_stride_ = stride;
                        mtp_slots_.resize((size_t) want_mtp_slots);
                        bool ok_ev = true;
                        for (auto& sl : mtp_slots_) {
                            cudaEvent_t ev_t = nullptr;
                            if (cudaEventCreateWithFlags(&ev_t, cudaEventDisableTiming) != cudaSuccess) { ok_ev = false; break; }
                            sl.event = ev_t;
                        }
                        cudaStream_t cs = nullptr;
                        cudaEvent_t pe = nullptr;
                        if (ok_ev &&
                            cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess &&
                            cudaEventCreateWithFlags(&pe, cudaEventDisableTiming) == cudaSuccess) {
                            mtp_copy_stream_ = cs;
                            mtp_promo_event_ = pe;
                        } else {
                            if (cs) cudaStreamDestroy(cs);
                            if (pe) cudaEventDestroy(pe);
                            for (auto& sl : mtp_slots_) if (sl.event) cudaEventDestroy((cudaEvent_t) sl.event);
                            mtp_slots_.clear();
                            cudaFree(mtp_vram_pool_);
                            mtp_vram_pool_ = nullptr;
                            mtp_vram_slots_ = 0;
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                basalt::log::info("basalt nemochonk",
                                  "MTP drafter ready: %d MXFP4 experts (%.2f GiB RAM%s, %d VRAM LRU slots = %.0f MiB), --spec %d",
                                  pack_.geo.n_expert, (double) want_bytes / (1024.0 * 1024.0 * 1024.0),
                                  mtp_experts_pinned_ ? " pinned" : "",
                                  mtp_vram_slots_,
                                  (double) ((size_t) mtp_vram_slots_ * mtp_vram_stride_) / (1024.0 * 1024.0),
                                  spec_);
            } else {
                platform::free_aligned(mtp_experts_ram_);
                mtp_experts_ram_ = nullptr;
                basalt::log::warn("basalt nemochonk", "MTP experts read failed; native MTP drafter disabled");
            }
        }
    }

    for (auto& base : sessions) {
        auto* s = dynamic_cast<NemoSession*>(base.get());
        if (s == nullptr) return {model::Status::Error, "nemochonk: a session of another model is in the session list"};
        if (!s->init_device(err)) return {model::Status::Error, "nemochonk: " + err};
    }

    // The cache is deliberately sized only at this point: dense weights, weight-prep copies, full-context session
    // state, workspaces and the sampler reserve have all landed, so cudaMemGetInfo is the real room left beside the
    // already-running production server.  --diag-tier-vram 0 is the documented v1 fallback; positive values retain
    // their diagnostic meaning of a fixed per-layer slot count.
    if (!expert_stream_tried_) {
        expert_stream_tried_ = true;
        if (tiers_.diag_tier_vram == 0) {
            basalt::log::info("basalt nemochonk", "expert streaming v2 disabled by --diag-tier-vram 0; using the synchronous v1 path");
        } else if (!pack_.geo.topo.moe_blocks.empty()) {
            uint64_t max_blob = 0;
            for (int block : pack_.geo.topo.moe_blocks)
                max_blob = std::max(max_blob, pack_.experts[(size_t) block].blob_bytes);
            ExpertStreamParams esp;
            esp.device = device_;
            esp.path = pack_.experts_range.path;
            esp.section_offset = pack_.experts_range.offset;
            esp.section_bytes = pack_.experts_range.bytes;
            esp.layers = &pack_.experts;
            esp.moe_blocks = &pack_.geo.topo.moe_blocks;
            esp.popularity = pack_.expert_popularity.empty() ? nullptr : &pack_.expert_popularity;
            esp.n_expert = pack_.geo.n_expert;
            esp.blob_bytes = max_blob;
            esp.requested_slots = tiers_.expert_cache > 0 ? tiers_.expert_cache : 0;
            esp.fixed_slots_per_layer = tiers_.diag_tier_vram > 0 ? tiers_.diag_tier_vram : 0;
            esp.vram_reserve_mib = tiers_.vram_reserve_mib;
            // Enable Zero-NVMe Non-Duplicated VRAM + Cold-RAM automatically for quantized packs (<= 38 GiB).
            bool zero_nvme = pack_.experts_range.bytes <= (38ull << 30);
            if (const char* env_zn = std::getenv("BASALT_ZERO_NVME"); env_zn != nullptr && env_zn[0] != '\0')
                zero_nvme = (std::atoi(env_zn) != 0);
            esp.zero_nvme = zero_nvme;
            auto stream = std::make_unique<ExpertStream>();
            std::string stream_err;
            if (stream->open(esp, stream_err)) {
                basalt::log::info("basalt nemochonk",
                                  "expert streaming v2 (%s): %d VRAM slots (%.2f GiB; %d static + %d dyn), %.2f GiB cold RAM, %d pin slots",
                                  stream->is_zero_nvme() ? "zero-NVMe" : "file-mmap",
                                  stream->slots(), (double) stream->cache_bytes() / (1024.0 * 1024.0 * 1024.0),
                                  stream->static_slots(), stream->dyn_slots(),
                                  (double) stream->cold_ram_bytes() / (1024.0 * 1024.0 * 1024.0),
                                  stream->pin_slots());
                expert_stream_ = std::move(stream);
                // Initialize hybrid AVX-512 CPU MoE pool for zero-PCIe cold-expert decode when zero-NVMe is active.
                bool want_cpu_moe = expert_stream_->is_zero_nvme();
                if (const char* env_cm = std::getenv("BASALT_CPU_MOE"); env_cm != nullptr && env_cm[0] != '\0')
                    want_cpu_moe = (std::atoi(env_cm) != 0);
                if (want_cpu_moe && !pack_.geo.topo.moe_blocks.empty()) {
                    const ExpertLayer& el0 = pack_.experts[(size_t) pack_.geo.topo.moe_blocks.front()];
                    if (NemoCpuMoePool::supports(el0.gu_type, el0.d_type)) {
                        int n_w = 0;
                        if (const char* ew = std::getenv("BASALT_CPU_MOE_WORKERS"); ew != nullptr && ew[0] != '\0')
                            n_w = std::atoi(ew);
                        cpu_moe_pool_ = std::make_unique<NemoCpuMoePool>(n_w);
                    }
                }
            } else {
                basalt::log::warn("basalt nemochonk",
                                  "expert streaming v2 unavailable (%s); falling back to the synchronous v1 path",
                                  stream_err.c_str());
            }
        }
    }
    // Ensure CPU MoE pool is available for MXFP4 MTP drafting even if trunk hybrid CPU MoE is disabled.
    if (mtp_ready_ && cpu_moe_pool_ == nullptr) {
        int n_w = 0;
        if (const char* ew = std::getenv("BASALT_CPU_MOE_WORKERS"); ew != nullptr && ew[0] != '\0')
            n_w = std::atoi(ew);
        cpu_moe_pool_ = std::make_unique<NemoCpuMoePool>(n_w);
    }
    return {};
}

}  // namespace basalt::models::nemochonk
