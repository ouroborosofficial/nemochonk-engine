// src/models/nemochonk/expert_stream.cpp - see expert_stream.h.
#include "models/nemochonk/expert_stream.h"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <numeric>
#include <thread>

namespace basalt::models::nemochonk {

namespace {

constexpr int kCopyWorkers = 4;

std::string cuda_text(const char* what, cudaError_t e) {
    return std::string(what) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + ")";
}

}  // namespace

struct ExpertStream::Impl {
    enum PinState : int { PinFree = 0, PinAssigned = 1, PinReading = 2, PinDma = 3 };

    struct PinSlot {
        uint8_t* ptr = nullptr;
        int state = PinFree;
        cudaEvent_t dma_done = nullptr;
    };

    struct CacheSlot {
        int owner = -1;                    // compact key: moe layer ordinal * n_expert + expert
        uint64_t tick = 0;
        bool filling = false;
        bool bg_filling = false;           // async background promotion in flight on copy_stream
        bool event_valid = false;
        cudaEvent_t event = nullptr;
    };

    struct Job {
        int cache_slot = -1;
        int pin_slot = -1;
        const uint8_t* src_ptr = nullptr;  // direct pointer into cold_ram_buf or mapped file
        uint64_t bytes = 0;
    };

    ExpertStreamParams p;
    platform::MappedFile map;
    const uint8_t* source_base = nullptr;
    bool opened = false;
    bool zero_nvme_active = false;
    std::string error;

    // Zero-NVMe non-duplicated storage: static-hot VRAM + committed (and pinned when possible) cold RAM.
    uint8_t* static_vram_dev = nullptr;
    uint64_t static_vram_bytes = 0;
    int static_slot_count = 0;
    uint8_t* cold_ram_buf = nullptr;
    uint64_t cold_ram_bytes_ = 0;
    bool cold_ram_pinned = false;
    std::vector<void*> pinned_cold_chunks;
    std::vector<const uint8_t*> static_ptr_by_key;   // [n_layers * n_expert] -> VRAM ptr or nullptr
    std::vector<const uint8_t*> cold_ptr_by_key;     // [n_layers * n_expert] -> RAM ptr or nullptr

    // Dynamic-LRU VRAM cache (either full cache in mmap mode, or cold-expert cache in zero-NVMe mode).
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t bg_promo_event = nullptr;
    bool bg_promo_inflight = false;
    uint8_t* cache_dev = nullptr;
    uint64_t slot_stride = 0;              // max_blob_bytes across layers
    int dyn_slot_count = 0;
    uint64_t dyn_vram_bytes = 0;
    std::vector<CacheSlot> slots;
    std::vector<int> key_slot;             // [moe layer][expert] -> dyn cache slot, -1 absent
    std::vector<int> layer_of_block;       // engine block -> MoE ordinal, -1 otherwise
    std::vector<uint64_t> layer_blob_bytes;
    std::vector<int> layer_begin;
    std::vector<int> layer_end;

    uint8_t* pin_alloc = nullptr;
    uint8_t* pin_base = nullptr;
    std::vector<PinSlot> pins;

    std::mutex gate_mu;
    std::mutex mu;
    std::mutex submit_mu;
    std::condition_variable cv_jobs;
    std::condition_variable cv_ready;
    std::deque<Job> jobs;
    int active_jobs = 0;
    std::vector<std::thread> workers;
    bool quit = false;
    bool cache_lent = false;
    uint64_t tick = 0;
    uint64_t lookups = 0;
    uint64_t static_hits = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t cpu_evals = 0;
    uint64_t bg_promos = 0;

    int layer_count() const { return p.moe_blocks == nullptr ? 0 : (int) p.moe_blocks->size(); }

    void set_error_locked(const std::string& e) {
        if (error.empty()) error = e;
        cv_ready.notify_all();
    }

    static std::string cuda_error(const char* what, cudaError_t e) { return cuda_text(what, e); }

    bool valid_locked(std::string& err) const {
        if (!error.empty()) {
            err = "expert stream: " + error;
            return false;
        }
        return true;
    }

    void collect_pins_locked() {
        for (PinSlot& pin : pins) {
            if (pin.state != PinDma) continue;
            const cudaError_t e = cudaEventQuery(pin.dma_done);
            if (e == cudaSuccess) {
                pin.state = PinFree;
            } else if (e != cudaErrorNotReady) {
                set_error_locked(cuda_error("cudaEventQuery expert staging copy", e));
            }
        }
    }

    int alloc_pin_locked(std::unique_lock<std::mutex>& lk, std::string& err) {
        for (;;) {
            if (!valid_locked(err)) return -1;
            collect_pins_locked();
            for (int i = 0; i < (int) pins.size(); ++i) {
                if (pins[(size_t) i].state == PinFree) {
                    pins[(size_t) i].state = PinAssigned;
                    return i;
                }
            }
            cv_ready.wait_for(lk, std::chrono::microseconds(100));
        }
    }

    int choose_victim_locked(int layer) {
        const int n = (int) slots.size();
        const auto scan = [&](int begin, int end, int& empty, int& oldest) {
            empty = -1;
            oldest = -1;
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (int i = begin; i < end; ++i) {
                CacheSlot& s = slots[(size_t) i];
                if (s.owner < 0) {
                    empty = i;
                    return;
                }
                if (s.bg_filling && cudaEventQuery(s.event) == cudaSuccess) {
                    s.bg_filling = false;
                }
                if (!s.filling && !s.bg_filling && s.tick < oldest_tick) {
                    oldest_tick = s.tick;
                    oldest = i;
                }
            }
        };
        int empty = -1, oldest = -1;
        if (layer >= 0 && layer < (int) layer_begin.size())
            scan(layer_begin[(size_t) layer], layer_end[(size_t) layer], empty, oldest);
        if (empty >= 0) return empty;
        if (oldest >= 0) return oldest;
        scan(0, n, empty, oldest);
        if (empty >= 0) return empty;
        return oldest;
    }

    void worker_main() {
        (void) cudaSetDevice(p.device);
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_jobs.wait(lk, [&] { return quit || !jobs.empty(); });
                if (quit) return;
                job = jobs.front();
                jobs.pop_front();
                ++active_jobs;
                pins[(size_t) job.pin_slot].state = PinReading;
            }

            std::memcpy(pins[(size_t) job.pin_slot].ptr, job.src_ptr, (size_t) job.bytes);

            bool wait_prior = false;
            cudaEvent_t slot_event = nullptr;
            cudaEvent_t pin_event = pins[(size_t) job.pin_slot].dma_done;
            uint8_t* dst = nullptr;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (quit) return;
                CacheSlot& s = slots[(size_t) job.cache_slot];
                wait_prior = s.event_valid;
                slot_event = s.event;
                dst = cache_dev + (size_t) job.cache_slot * slot_stride;
            }

            cudaError_t e = cudaSuccess;
            {
                std::lock_guard<std::mutex> submit(submit_mu);
                if (wait_prior) e = cudaStreamWaitEvent(copy_stream, slot_event, 0);
                if (e == cudaSuccess)
                    e = cudaMemcpyAsync(dst, pins[(size_t) job.pin_slot].ptr, (size_t) job.bytes,
                                        cudaMemcpyHostToDevice, copy_stream);
                if (e == cudaSuccess) e = cudaEventRecord(slot_event, copy_stream);
                if (e == cudaSuccess) e = cudaEventRecord(pin_event, copy_stream);
            }

            std::lock_guard<std::mutex> lk(mu);
            if (e != cudaSuccess) {
                --active_jobs;
                pins[(size_t) job.pin_slot].state = PinFree;
                set_error_locked(cuda_error("queueing an expert H2D copy", e));
                cv_ready.notify_all();
                continue;
            }
            CacheSlot& s = slots[(size_t) job.cache_slot];
            s.event_valid = true;
            s.filling = false;
            pins[(size_t) job.pin_slot].state = PinDma;
            --active_jobs;
            cv_ready.notify_all();
        }
    }

    bool load_zero_nvme_partitions(int layers_n, int static_per_layer, std::string& err) {
        const size_t total_keys = (size_t) layers_n * (size_t) p.n_expert;
        static_ptr_by_key.assign(total_keys, nullptr);
        cold_ptr_by_key.assign(total_keys, nullptr);

        // Compute exact static VRAM and 4096-byte-aligned per-layer cold RAM slices.
        uint64_t need_static = 0;
        uint64_t need_cold = 0;
        std::vector<uint64_t> layer_cold_off((size_t) layers_n, 0);
        std::vector<uint64_t> layer_cold_sz((size_t) layers_n, 0);
        for (int li = 0; li < layers_n; ++li) {
            const uint64_t eb = layer_blob_bytes[(size_t) li];
            need_static += (uint64_t) static_per_layer * eb;
            need_cold = (need_cold + 4095ull) & ~4095ull;
            layer_cold_off[(size_t) li] = need_cold;
            const uint64_t lsz = (uint64_t) (p.n_expert - static_per_layer) * eb;
            layer_cold_sz[(size_t) li] = lsz;
            need_cold += lsz;
        }
        need_cold = (need_cold + 4095ull) & ~4095ull;

        if (need_static > 0) {
            const cudaError_t e = cudaMalloc((void**) &static_vram_dev, (size_t) need_static);
            if (e != cudaSuccess) {
                err = "expert stream: " + cuda_error("cudaMalloc static VRAM experts", e);
                return false;
            }
            static_vram_bytes = need_static;
            static_slot_count = layers_n * static_per_layer;
        }
        if (need_cold > 0) {
            cold_ram_buf = (uint8_t*) platform::alloc_aligned((size_t) need_cold, 4096);
            if (cold_ram_buf == nullptr) {
                err = "expert stream: out of host RAM for " + std::to_string(need_cold >> 20) + " MiB of cold experts";
                return false;
            }
            cold_ram_bytes_ = need_cold;
        }

        // Assign every (layer, expert) either a static VRAM address OR a cold RAM address (never both!).
        uint64_t s_off = 0;
        const bool have_pop = (p.popularity != nullptr && p.popularity->size() == total_keys);
        std::vector<uint8_t> is_static(total_keys, 0);
        for (int li = 0; li < layers_n; ++li) {
            const uint64_t eb = layer_blob_bytes[(size_t) li];
            uint64_t c_off = layer_cold_off[(size_t) li];
            std::vector<int32_t> order((size_t) p.n_expert);
            if (have_pop) {
                const int32_t* row = p.popularity->data() + (size_t) li * p.n_expert;
                std::memcpy(order.data(), row, (size_t) p.n_expert * sizeof(int32_t));
            } else {
                std::iota(order.begin(), order.end(), 0);
            }
            for (int r = 0; r < p.n_expert; ++r) {
                const int e = order[(size_t) r];
                if (e < 0 || e >= p.n_expert) continue;
                const size_t key = (size_t) li * p.n_expert + (size_t) e;
                if (r < static_per_layer) {
                    is_static[key] = 1;
                    static_ptr_by_key[key] = static_vram_dev + s_off;
                    s_off += eb;
                } else {
                    cold_ptr_by_key[key] = cold_ram_buf + c_off;
                    c_off += eb;
                }
            }
        }

        // One-time sequential read of the pack's experts section -> direct placement into VRAM / RAM.
        const int fd = platform::open_fd_utf8(p.path);
        if (fd < 0) {
            err = "expert stream: cannot open pack file for zero-NVMe load: " + p.path;
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        // Read in 32-expert sequential chunks (~70 MiB) to saturate NVMe read bandwidth.
        constexpr int kChunkExperts = 32;
        const size_t chunk_cap = (size_t) kChunkExperts * (size_t) slot_stride;
        uint8_t* stage = nullptr;
        bool stage_pinned = (cudaHostAlloc((void**) &stage, chunk_cap, cudaHostAllocDefault) == cudaSuccess);
        if (!stage_pinned) {
            (void) cudaGetLastError();
            stage = (uint8_t*) platform::alloc_aligned(chunk_cap, 4096);
        }
        if (stage == nullptr) {
            platform::close_fd(fd);
            err = "expert stream: out of memory for sequential loader staging buffer";
            return false;
        }

        bool ok = true;
        for (int li = 0; li < layers_n && ok; ++li) {
            const int block = (*p.moe_blocks)[(size_t) li];
            const ExpertLayer& el = (*p.layers)[(size_t) block];
            const uint64_t eb = el.blob_bytes;
            for (int e0 = 0; e0 < p.n_expert && ok; e0 += kChunkExperts) {
                const int cnt = std::min(kChunkExperts, p.n_expert - e0);
                const uint64_t file_off = p.section_offset + el.offset + (uint64_t) e0 * eb;
                const uint64_t bytes = (uint64_t) cnt * eb;
                if (!platform::pread_all(fd, stage, (size_t) bytes, file_off)) {
                    err = "expert stream: sequential read failed at layer " + std::to_string(li);
                    ok = false;
                    break;
                }
                for (int j = 0; j < cnt; ++j) {
                    const int e = e0 + j;
                    const size_t key = (size_t) li * p.n_expert + (size_t) e;
                    const uint8_t* src = stage + (size_t) j * (size_t) eb;
                    if (is_static[key]) {
                        cudaError_t ce = cudaMemcpyAsync((void*) static_ptr_by_key[key], src, (size_t) eb,
                                                         cudaMemcpyHostToDevice, copy_stream);
                        if (ce != cudaSuccess) {
                            err = "expert stream: " + cuda_error("static VRAM expert upload", ce);
                            ok = false;
                            break;
                        }
                    } else {
                        std::memcpy((void*) cold_ptr_by_key[key], src, (size_t) eb);
                    }
                }
                // Wait before reusing stage buffer for next chunk.
                if (ok && cudaStreamSynchronize(copy_stream) != cudaSuccess) {
                    err = "expert stream: static VRAM upload sync failed";
                    ok = false;
                }
            }
        }
        if (stage_pinned) (void) cudaFreeHost(stage);
        else platform::free_aligned(stage);
        platform::close_fd(fd);
        if (!ok) return false;

        // Pin each MoE layer's 4096-aligned cold slice so NO expert blob ever straddles a registration boundary.
        const char* pin_env = std::getenv("BASALT_PIN_COLD_RAM");
        const bool want_pin = (pin_env == nullptr || std::strcmp(pin_env, "0") != 0);
        cold_ram_pinned = false;
        if (want_pin && cold_ram_buf != nullptr && cold_ram_bytes_ > 0) {
            bool all_ok = true;
            for (int li = 0; li < layers_n; ++li) {
                const size_t sz = (size_t) ((layer_cold_sz[(size_t) li] + 4095ull) & ~4095ull);
                if (sz == 0) continue;
                void* ptr = cold_ram_buf + layer_cold_off[(size_t) li];
                const cudaError_t re = cudaHostRegister(ptr, sz, cudaHostRegisterDefault);
                if (re != cudaSuccess) {
                    (void) cudaGetLastError();
                    all_ok = false;
                    break;
                }
                pinned_cold_chunks.push_back(ptr);
            }
            if (all_ok) {
                cold_ram_pinned = true;
            } else {
                for (void* ptr : pinned_cold_chunks) (void) cudaHostUnregister(ptr);
                pinned_cold_chunks.clear();
            }
        }

        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        basalt::log::info("basalt nemochonk",
                          "zero-NVMe tier loaded in %.1fs: %d static VRAM (%.2f GiB) + %d dyn-LRU VRAM (%.2f GiB) + %d cold RAM (%.2f GiB)%s%s",
                          secs,
                          static_slot_count, (double) static_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                          dyn_slot_count, (double) dyn_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                          (layers_n * p.n_expert - static_slot_count),
                          (double) cold_ram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                          have_pop ? " [popularity-ranked]" : " [default-order]",
                          cold_ram_pinned ? " [pinned direct-DMA]" : " [bounce-copy]");
        return true;
    }

    bool open(const ExpertStreamParams& params, std::string& err) {
        close();
        p = params;
        if (p.layers == nullptr || p.moe_blocks == nullptr || p.n_expert <= 0 || p.blob_bytes == 0 ||
            p.section_bytes == 0 || p.path.empty()) {
            err = "expert stream: malformed open parameters";
            return false;
        }
        const int layers_n = layer_count();
        if (layers_n <= 0) {
            err = "expert stream: no MoE layers";
            return false;
        }
        if ((int) p.layers->size() <= *std::max_element(p.moe_blocks->begin(), p.moe_blocks->end())) {
            err = "expert stream: a MoE block is outside the pack's expert-layer table";
            return false;
        }
        layer_of_block.assign(p.layers->size(), -1);
        layer_blob_bytes.assign((size_t) layers_n, 0);
        slot_stride = 0;
        uint64_t sum_layer_blob = 0;
        for (int i = 0; i < layers_n; ++i) {
            const int block = (*p.moe_blocks)[(size_t) i];
            if (block < 0 || block >= (int) p.layers->size()) {
                err = "expert stream: MoE block " + std::to_string(block) + " is outside the pack";
                return false;
            }
            const ExpertLayer& el = (*p.layers)[(size_t) block];
            const uint64_t total = el.total_bytes(p.n_expert);
            if (el.block < 0 || el.blob_bytes == 0 || el.offset > p.section_bytes || total > p.section_bytes - el.offset) {
                err = "expert stream: the experts layout of block " + std::to_string(block) + " is malformed";
                return false;
            }
            layer_of_block[(size_t) block] = i;
            layer_blob_bytes[(size_t) i] = el.blob_bytes;
            slot_stride = std::max(slot_stride, el.blob_bytes);
            sum_layer_blob += el.blob_bytes;
        }

        core::OnDevice here(p.device);
        cudaError_t e = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            err = "expert stream: " + cuda_error("cudaStreamCreate expert copy stream", e);
            close();
            return false;
        }
        e = cudaEventCreateWithFlags(&bg_promo_event, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            err = "expert stream: " + cuda_error("cudaEventCreate bg promo event", e);
            close();
            return false;
        }

        const int minimum = layers_n * 10;
        int wanted_total = 0;
        if (p.fixed_slots_per_layer > 0) {
            if (p.fixed_slots_per_layer < 10) {
                err = "expert stream: --diag-tier-vram below 10 cannot hold one block's selected experts";
                close();
                return false;
            }
            wanted_total = layers_n * p.fixed_slots_per_layer;
        } else if (p.requested_slots > 0) {
            wanted_total = p.requested_slots;
        } else {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                err = "expert stream: cannot query free device memory";
                close();
                return false;
            }
            (void) total_b;
            const uint64_t reserve = std::max<uint64_t>(kExpertStreamAutoReserveBytes,
                                                        (uint64_t) std::max(p.vram_reserve_mib, 0) << 20);
            if ((uint64_t) free_b <= reserve) {
                err = "expert stream: free VRAM does not leave the streaming reserve";
                close();
                return false;
            }
            wanted_total = (int) ((free_b - reserve) / slot_stride);
        }
        if (wanted_total < minimum) {
            err = "expert stream: only " + std::to_string(wanted_total) + " expert slots fit; at least " +
                  std::to_string(minimum) + " are needed";
            close();
            return false;
        }

        // Decide zero-NVMe non-duplicated VRAM + Cold-RAM mode vs file-backed fallback.
        const bool use_zero_nvme = p.zero_nvme && p.resident_base == nullptr;
        int static_per_layer = 0;
        if (use_zero_nvme) {
            const int per_layer_total = std::min(p.n_expert, wanted_total / layers_n);
            if (per_layer_total >= p.n_expert) {
                static_per_layer = p.n_expert;
                dyn_slot_count = 0;
            } else {
                int dyn_cfg = kExpertStreamDynSlotsPerLayer;
                if (const char* env_dyn = std::getenv("BASALT_DYN_SLOTS"); env_dyn != nullptr && env_dyn[0] != '\0') {
                    const int v = std::atoi(env_dyn);
                    if (v >= 10) dyn_cfg = v;
                }
                const int dyn_per_layer = std::min(per_layer_total, std::max(10, dyn_cfg));
                static_per_layer = std::max(0, per_layer_total - dyn_per_layer);
                // Recompute static_per_layer using exact sum_layer_blob when variable blob sizes exist.
                if (static_per_layer > 0) {
                    size_t free_b = 0, total_b = 0;
                    (void) cudaMemGetInfo(&free_b, &total_b);
                    const uint64_t reserve = std::max<uint64_t>(kExpertStreamAutoReserveBytes,
                                                                (uint64_t) std::max(p.vram_reserve_mib, 0) << 20);
                    const uint64_t dyn_bytes = (uint64_t) layers_n * dyn_per_layer * slot_stride;
                    if (free_b > reserve + dyn_bytes && p.fixed_slots_per_layer == 0 && p.requested_slots == 0) {
                        const int exact_static = (int) ((free_b - reserve - dyn_bytes) / sum_layer_blob);
                        static_per_layer = std::min(p.n_expert - 1, std::max(0, exact_static));
                    }
                }
                dyn_slot_count = layers_n * dyn_per_layer;
                dyn_vram_bytes = (uint64_t) dyn_slot_count * slot_stride;
            }
            zero_nvme_active = true;
            if (!load_zero_nvme_partitions(layers_n, static_per_layer, err)) {
                close();
                return false;
            }
        } else {
            source_base = p.resident_base;
            if (source_base == nullptr) {
                platform::MapOptions mo;
                mo.offset = p.section_offset;
                mo.bytes = p.section_bytes;
                std::string map_err;
                auto mapped = platform::MappedFile::open_ro(p.path, &map_err, mo);
                if (!mapped) {
                    err = "expert stream: cannot map the experts section: " + map_err;
                    close();
                    return false;
                }
                map = std::move(*mapped);
                source_base = map.data();
            }
            dyn_slot_count = wanted_total;
        }

        // Allocate dynamic-LRU VRAM cache (when cold experts exist or in file-backed mode).
        if (dyn_slot_count > 0) {
            const bool exact_size = p.fixed_slots_per_layer > 0 || p.requested_slots > 0;
            for (;;) {
                dyn_vram_bytes = (uint64_t) dyn_slot_count * slot_stride;
                e = cudaMalloc((void**) &cache_dev, (size_t) dyn_vram_bytes);
                if (e == cudaSuccess) break;
                (void) cudaGetLastError();
                if (exact_size || dyn_slot_count <= minimum) {
                    err = "expert stream: " + cuda_error("cudaMalloc dynamic expert cache", e);
                    close();
                    return false;
                }
                const int smaller = std::max(minimum, dyn_slot_count * 3 / 4);
                if (smaller >= dyn_slot_count) {
                    err = "expert stream: " + cuda_error("cudaMalloc dynamic expert cache", e);
                    close();
                    return false;
                }
                dyn_slot_count = smaller;
            }

            layer_begin.assign((size_t) layers_n, 0);
            layer_end.assign((size_t) layers_n, 0);
            const int base = dyn_slot_count / layers_n;
            const int rem = dyn_slot_count % layers_n;
            int at = 0;
            for (int i = 0; i < layers_n; ++i) {
                const int n = base + (i < rem ? 1 : 0);
                layer_begin[(size_t) i] = at;
                at += n;
                layer_end[(size_t) i] = at;
            }
            slots.resize((size_t) dyn_slot_count);
            key_slot.assign((size_t) layers_n * p.n_expert, -1);
            for (CacheSlot& s : slots) {
                e = cudaEventCreateWithFlags(&s.event, cudaEventDisableTiming);
                if (e != cudaSuccess) {
                    err = "expert stream: " + cuda_error("cudaEventCreate expert slot", e);
                    close();
                    return false;
                }
            }

            if (!cold_ram_pinned) {
                const size_t alignment = 4096;
                const size_t ring_bytes = (size_t) kExpertStreamPinSlots * (size_t) slot_stride + alignment;
                e = cudaHostAlloc((void**) &pin_alloc, ring_bytes, cudaHostAllocDefault);
                if (e != cudaSuccess) {
                    err = "expert stream: " + cuda_error("cudaHostAlloc expert staging ring", e);
                    close();
                    return false;
                }
                const uintptr_t raw = (uintptr_t) pin_alloc;
                pin_base = (uint8_t*) ((raw + alignment - 1) & ~(uintptr_t) (alignment - 1));
                pins.resize((size_t) kExpertStreamPinSlots);
                for (int i = 0; i < kExpertStreamPinSlots; ++i) {
                    pins[(size_t) i].ptr = pin_base + (size_t) i * (size_t) slot_stride;
                    e = cudaEventCreateWithFlags(&pins[(size_t) i].dma_done, cudaEventDisableTiming);
                    if (e != cudaSuccess) {
                        err = "expert stream: " + cuda_error("cudaEventCreate expert staging slot", e);
                        close();
                        return false;
                    }
                }

                quit = false;
                try {
                    for (int i = 0; i < kCopyWorkers; ++i) workers.emplace_back([this] { worker_main(); });
                } catch (const std::exception& ex) {
                    err = std::string("expert stream: cannot start copy workers: ") + ex.what();
                    close();
                    return false;
                }
            }
        }
        opened = true;
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            cv_jobs.notify_all();
            cv_ready.notify_all();
        }
        for (std::thread& t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
        jobs.clear();

        core::OnDevice here(p.device);
        if (copy_stream != nullptr) {
            (void) cudaStreamSynchronize(copy_stream);
            (void) cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }
        if (bg_promo_event != nullptr) {
            (void) cudaEventDestroy(bg_promo_event);
            bg_promo_event = nullptr;
        }
        bg_promo_inflight = false;
        for (CacheSlot& s : slots) {
            if (s.event != nullptr) (void) cudaEventDestroy(s.event);
            s.event = nullptr;
        }
        for (PinSlot& pin : pins) {
            if (pin.dma_done != nullptr) (void) cudaEventDestroy(pin.dma_done);
            pin.dma_done = nullptr;
        }
        slots.clear();
        pins.clear();
        key_slot.clear();
        layer_begin.clear();
        layer_end.clear();
        layer_of_block.clear();
        layer_blob_bytes.clear();
        static_ptr_by_key.clear();
        cold_ptr_by_key.clear();
        if (cache_dev != nullptr) {
            (void) cudaFree(cache_dev);
            cache_dev = nullptr;
        }
        if (static_vram_dev != nullptr) {
            (void) cudaFree(static_vram_dev);
            static_vram_dev = nullptr;
        }
        for (void* ptr : pinned_cold_chunks) {
            (void) cudaHostUnregister(ptr);
        }
        pinned_cold_chunks.clear();
        cold_ram_pinned = false;
        if (cold_ram_buf != nullptr) {
            platform::free_aligned(cold_ram_buf);
            cold_ram_buf = nullptr;
        }
        if (pin_alloc != nullptr) {
            (void) cudaFreeHost(pin_alloc);
            pin_alloc = nullptr;
            pin_base = nullptr;
        }
        if (opened && lookups > 0) {
            basalt::log::info("basalt nemochonk",
                              "expert tier (%s): %llu/%llu hit (%.1f%%; %llu static, %llu dyn-hit), %llu RAM/file fills, %llu CPU evals (%llu bg-promo)",
                              zero_nvme_active ? "zero-NVMe" : "file-mmap",
                              (unsigned long long) cache_hits, (unsigned long long) lookups,
                              100.0 * (double) cache_hits / (double) lookups,
                              (unsigned long long) static_hits,
                              (unsigned long long) (cache_hits - static_hits),
                              (unsigned long long) cache_misses,
                              (unsigned long long) cpu_evals,
                              (unsigned long long) bg_promos);
        }
        map.reset();
        source_base = nullptr;
        static_vram_bytes = 0;
        static_slot_count = 0;
        cold_ram_bytes_ = 0;
        dyn_slot_count = 0;
        dyn_vram_bytes = 0;
        slot_stride = 0;
        zero_nvme_active = false;
        cache_lent = false;
        active_jobs = 0;
        tick = 0;
        lookups = 0;
        static_hits = 0;
        cache_hits = 0;
        cache_misses = 0;
        cpu_evals = 0;
        bg_promos = 0;
        error.clear();
        opened = false;
    }

    bool lend_dynamic(std::string& err) {
        if (!opened) {
            err = "expert stream: not open";
            return false;
        }
        if (cache_dev == nullptr || cache_lent) return true;
        {
            std::unique_lock<std::mutex> lk(mu);
            // active_jobs covers a worker's host memcpy after it popped its job; jobs alone do not.  Decode calls are
            // quiescent by the lending contract, so once both are empty no worker can touch cache_dev again.
            cv_ready.wait(lk, [&] { return jobs.empty() && active_jobs == 0; });
        }
        cudaError_t e = cudaSuccess;
        {
            std::lock_guard<std::mutex> submit(submit_mu);
            e = cudaStreamSynchronize(copy_stream);
        }
        if (e != cudaSuccess) {
            err = "expert stream: " + cuda_error("synchronizing lent expert copies", e);
            return false;
        }
        e = cudaFree(cache_dev);
        if (e != cudaSuccess) {
            err = "expert stream: " + cuda_error("cudaFree lent dynamic expert cache", e);
            return false;
        }
        cache_dev = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (CacheSlot& s : slots) {
                s.owner = -1;
                s.tick = 0;
                s.filling = false;
                s.bg_filling = false;
                s.event_valid = false;
            }
            std::fill(key_slot.begin(), key_slot.end(), -1);
            for (PinSlot& pin : pins) pin.state = PinFree;
            bg_promo_inflight = false;
            cache_lent = true;
        }
        return true;
    }

    bool reclaim_dynamic(std::string& err) {
        if (!opened) {
            err = "expert stream: not open";
            return false;
        }
        if (!cache_lent) return true;
        core::OnDevice here(p.device);
        void* ptr = nullptr;
        const cudaError_t e = cudaMalloc(&ptr, (size_t) dyn_vram_bytes);
        if (e != cudaSuccess) {
            err = "expert stream: " + cuda_error("cudaMalloc reclaimed dynamic expert cache", e);
            return false;
        }
        cache_dev = (uint8_t*) ptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            cache_lent = false;
        }
        return true;
    }

    bool prepare(int block, const int32_t* experts, int count, Prepared& out, std::string& err) {
        out.refs.clear();
        out.order.clear();
        if (!opened || experts == nullptr || count <= 0) {
            err = "expert stream: malformed prepare request";
            return false;
        }
        if (cache_lent) {
            // A failed reclaim after the last picture is retried here rather than becoming a permanent decoder fault.
            std::string reclaim_err;
            if (!reclaim_dynamic(reclaim_err)) {
                err = reclaim_err;
                return false;
            }
        }
        if (block < 0 || block >= (int) layer_of_block.size() || layer_of_block[(size_t) block] < 0) {
            err = "expert stream: block " + std::to_string(block) + " is not a MoE block";
            return false;
        }
        const int layer = layer_of_block[(size_t) block];
        const ExpertLayer& el = (*p.layers)[(size_t) block];
        for (int i = 0; i < count; ++i) {
            if (experts[i] < 0 || experts[i] >= p.n_expert) {
                err = "expert stream: expert id " + std::to_string(experts[i]) + " is outside the layer";
                return false;
            }
        }
        std::vector<const void*> prefetch_addr;
        std::vector<uint64_t> prefetch_bytes;
        std::vector<Job> pending;

        std::vector<int> touched_slots;
        touched_slots.reserve((size_t) count);
        std::unique_lock<std::mutex> lk(mu);
        for (int i = 0; i < count; ++i) {
            const int expert = experts[i];
            const int key = layer * p.n_expert + expert;
            ++lookups;

            // Fast path: immutable static VRAM expert (zero LRU/event/copy overhead!).
            if (zero_nvme_active && static_ptr_by_key[(size_t) key] != nullptr) {
                ++static_hits;
                ++cache_hits;
                Ref r;
                r.expert = expert;
                r.cache_slot = -1;
                r.static_ptr = static_ptr_by_key[(size_t) key];
                r.filling = false;
                out.refs.push_back(r);
                continue;
            }

            int slot = key_slot[(size_t) key];
            bool is_miss = false;
            bool was_filling = false;
            if (slot < 0) {
                is_miss = true;
                ++cache_misses;
                for (;;) {
                    if (!valid_locked(err)) return false;
                    slot = choose_victim_locked(layer);
                    if (slot >= 0) break;
                    cv_ready.wait(lk);
                }
                CacheSlot& victim = slots[(size_t) slot];
                if (victim.owner >= 0) key_slot[(size_t) victim.owner] = -1;
                victim.owner = key;
                victim.tick = ++tick;
                victim.filling = true;
                key_slot[(size_t) key] = slot;

                const uint8_t* src = zero_nvme_active
                    ? cold_ptr_by_key[(size_t) key]
                    : (source_base + el.blob_offset(expert, p.n_expert));
                if (zero_nvme_active && cold_ram_pinned) {
                    // Direct zero-copy PCIe H2D DMA from pinned cold RAM -> VRAM (zero CPU memcpy!).
                    uint8_t* dst = cache_dev + (size_t) slot * slot_stride;
                    cudaError_t ce = cudaSuccess;
                    if (victim.event_valid) ce = cudaStreamWaitEvent(copy_stream, victim.event, 0);
                    if (ce == cudaSuccess)
                        ce = cudaMemcpyAsync(dst, src, (size_t) el.blob_bytes, cudaMemcpyHostToDevice, copy_stream);
                    if (ce == cudaSuccess) ce = cudaEventRecord(victim.event, copy_stream);
                    if (ce != cudaSuccess) {
                        err = "expert stream: " + cuda_error("direct pinned expert H2D copy", ce);
                        return false;
                    }
                    victim.event_valid = true;
                } else {
                    const int pin = alloc_pin_locked(lk, err);
                    if (pin < 0) return false;
                    pending.push_back(Job{slot, pin, src, el.blob_bytes});
                    if (!zero_nvme_active && map) {
                        prefetch_addr.push_back(src);
                        prefetch_bytes.push_back(el.blob_bytes);
                    }
                }
            } else {
                ++cache_hits;
                if (slots[(size_t) slot].bg_filling && cudaEventQuery(slots[(size_t) slot].event) == cudaSuccess) {
                    slots[(size_t) slot].bg_filling = false;
                }
                was_filling = slots[(size_t) slot].filling || slots[(size_t) slot].bg_filling;
                slots[(size_t) slot].tick = ++tick;
                // Pin hit slot for the duration of this prepare() so later misses in the same batch cannot evict it.
                if (!was_filling) {
                    slots[(size_t) slot].filling = true;
                    touched_slots.push_back(slot);
                }
            }
            Ref r;
            r.expert = expert;
            r.cache_slot = slot;
            r.static_ptr = nullptr;
            r.filling = is_miss || was_filling;
            out.refs.push_back(r);
        }
        // Release temporary hit pins, and in pinned direct-DMA mode release miss pins (H2D is already stream-ordered).
        for (int s : touched_slots) slots[(size_t) s].filling = false;
        if (zero_nvme_active && cold_ram_pinned) {
            for (const Ref& r : out.refs) {
                if (r.cache_slot >= 0) slots[(size_t) r.cache_slot].filling = false;
            }
        }
        lk.unlock();

        if (!prefetch_addr.empty() && map)
            platform::advise_willneed(prefetch_addr.data(), prefetch_bytes.data(), prefetch_addr.size());
        if (!pending.empty()) {
            {
                std::lock_guard<std::mutex> jobs_lk(mu);
                for (const Job& job : pending) jobs.push_back(job);
            }
            cv_jobs.notify_all();
        }

        // Hit-first execution: static VRAM & dynamic hits run immediately while cold misses DMA in parallel.
        for (int i = 0; i < count; ++i) {
            if (!out.refs[(size_t) i].filling) out.order.push_back(i);
        }
        for (int i = 0; i < count; ++i) {
            if (out.refs[(size_t) i].filling) out.order.push_back(i);
        }
        return true;
    }

    bool lookup_hybrid(int block, const int32_t* experts, int count, HybridPlan& out,
                       bool bg_promote, std::string& err) {
        out.n_gpu = 0;
        out.n_cpu = 0;
        if (!opened || !zero_nvme_active || experts == nullptr || count <= 0 || count > HybridPlan::kMaxReq) {
            err = "expert stream: malformed lookup_hybrid request";
            return false;
        }
        if (cache_lent) {
            // A failed reclaim after the last picture is retried here rather than becoming a permanent decoder fault.
            std::string reclaim_err;
            if (!reclaim_dynamic(reclaim_err)) {
                err = reclaim_err;
                return false;
            }
        }
        if (block < 0 || block >= (int) layer_of_block.size() || layer_of_block[(size_t) block] < 0) {
            err = "expert stream: block " + std::to_string(block) + " is not a MoE block";
            return false;
        }
        const int layer = layer_of_block[(size_t) block];
        const ExpertLayer& el = (*p.layers)[(size_t) block];

        std::lock_guard<std::mutex> lk(mu);
        if (!valid_locked(err)) return false;

        // Check if copy_stream is idle so we can promote a small burst of cold misses asynchronously
        // while CPU computes them in parallel (zero current-layer stall, 4-6x faster LRU warmup!).
        static const int kBgBurstSpec = []() {
            const char* v = std::getenv("BASALT_HYBRID_BG_K");
            int x = (v && v[0]) ? std::atoi(v) : 2;
            return std::clamp(x, 0, 16);
        }();
        int promo_left = 0;
        if (bg_promote && cold_ram_pinned && dyn_slot_count > 0) {
            if (bg_promo_inflight) {
                if (cudaEventQuery(bg_promo_event) == cudaSuccess) bg_promo_inflight = false;
            }
            if (!bg_promo_inflight) {
                promo_left = (count > 10) ? kBgBurstSpec : std::min(kBgBurstSpec, 1);
            }
        }
        int promo_queued = 0;

        // First mark any dynamic hits in this request so background promotion cannot evict them.
        int hit_slots[HybridPlan::kMaxReq];
        int n_hit_slots = 0;
        for (int i = 0; i < count; ++i) {
            const int expert = experts[i];
            if (expert < 0 || expert >= p.n_expert) {
                err = "expert stream: expert id outside layer";
                return false;
            }
            const int key = layer * p.n_expert + expert;
            ++lookups;

            if (static_ptr_by_key[(size_t) key] != nullptr) {
                ++static_hits;
                ++cache_hits;
                Ref r;
                r.expert = expert;
                r.cache_slot = -1;
                r.static_ptr = static_ptr_by_key[(size_t) key];
                r.filling = false;
                out.gpu_refs[out.n_gpu] = r;
                out.gpu_idx[out.n_gpu] = i;
                out.n_gpu++;
                continue;
            }

            const int slot = dyn_slot_count > 0 ? key_slot[(size_t) key] : -1;
            if (slot >= 0) {
                CacheSlot& s = slots[(size_t) slot];
                if (s.bg_filling && cudaEventQuery(s.event) == cudaSuccess) {
                    s.bg_filling = false;
                }
                if (!s.filling && !s.bg_filling) {
                    ++cache_hits;
                    s.tick = ++tick;
                    s.filling = true;
                    hit_slots[n_hit_slots++] = slot;
                    Ref r;
                    r.expert = expert;
                    r.cache_slot = slot;
                    r.static_ptr = nullptr;
                    r.filling = false;
                    out.gpu_refs[out.n_gpu] = r;
                    out.gpu_idx[out.n_gpu] = i;
                    out.n_gpu++;
                    continue;
                }
            }

            // Cold RAM miss (or bg fill still in flight): run on CPU immediately with zero PCIe wait!
            ++cpu_evals;
            const uint8_t* src = cold_ptr_by_key[(size_t) key];
            out.cpu_blobs[out.n_cpu] = src;
            out.cpu_idx[out.n_cpu] = i;
            out.n_cpu++;

            // Optionally promote up to promo_left cold misses into dyn-LRU in the background.
            if (promo_left > 0 && slot < 0 && src != nullptr) {
                const int victim_idx = choose_victim_locked(layer);
                if (victim_idx >= 0) {
                    CacheSlot& victim = slots[(size_t) victim_idx];
                    if (victim.owner >= 0) key_slot[(size_t) victim.owner] = -1;
                    victim.owner = key;
                    victim.tick = ++tick;
                    victim.bg_filling = true;
                    key_slot[(size_t) key] = victim_idx;
                    uint8_t* dst = cache_dev + (size_t) victim_idx * slot_stride;
                    cudaError_t ce = cudaSuccess;
                    if (victim.event_valid) ce = cudaStreamWaitEvent(copy_stream, victim.event, 0);
                    if (ce == cudaSuccess)
                        ce = cudaMemcpyAsync(dst, src, (size_t) el.blob_bytes, cudaMemcpyHostToDevice, copy_stream);
                    if (ce == cudaSuccess) ce = cudaEventRecord(victim.event, copy_stream);
                    if (ce == cudaSuccess) {
                        victim.event_valid = true;
                        --promo_left;
                        ++promo_queued;
                        ++bg_promos;
                    } else {
                        victim.bg_filling = false;
                        victim.owner = -1;
                        key_slot[(size_t) key] = -1;
                    }
                } else {
                    promo_left = 0;
                }
            }
        }
        if (promo_queued > 0) {
            if (cudaEventRecord(bg_promo_event, copy_stream) == cudaSuccess) bg_promo_inflight = true;
            (void) cudaStreamQuery(copy_stream);   // WDDM kick so PCIe DMA overlaps CPU MoE
        }
        for (int k = 0; k < n_hit_slots; ++k) {
            slots[(size_t) hit_slots[k]].filling = false;
        }
        return true;
    }

    const uint8_t* device_blob(const Ref& ref, cudaStream_t stream, std::string& err) {
        if (!opened) {
            err = "expert stream: not open";
            return nullptr;
        }
        if (ref.static_ptr != nullptr) return ref.static_ptr;
        if (ref.cache_slot < 0 || ref.cache_slot >= dyn_slot_count) {
            err = "expert stream: malformed slot reference";
            return nullptr;
        }
        // Fast path for already-resident ready hits (verified complete by lookup_hybrid): zero lock/event overhead!
        if (!ref.filling) {
            return cache_dev + (size_t) ref.cache_slot * slot_stride;
        }
        cudaEvent_t event = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_ready.wait(lk, [&] {
                return !error.empty() || !slots[(size_t) ref.cache_slot].filling;
            });
            if (!valid_locked(err)) return nullptr;
            event = slots[(size_t) ref.cache_slot].event;
        }
        if (event != nullptr) {
            const cudaError_t e = cudaStreamWaitEvent(stream, event, 0);
            if (e != cudaSuccess) {
                err = "expert stream: " + cuda_error("ordering an expert use after its fill", e);
                return nullptr;
            }
        }
        return cache_dev + (size_t) ref.cache_slot * slot_stride;
    }

    bool note_use(const Ref& ref, cudaStream_t stream, std::string& err) {
        if (!opened) {
            err = "expert stream: not open";
            return false;
        }
        if (ref.static_ptr != nullptr) return true;
        if (ref.cache_slot < 0 || ref.cache_slot >= dyn_slot_count) {
            err = "expert stream: malformed slot use";
            return false;
        }
        cudaEvent_t event = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            event = slots[(size_t) ref.cache_slot].event;
        }
        const cudaError_t e = cudaEventRecord(event, stream);
        if (e != cudaSuccess) {
            err = "expert stream: " + cuda_error("recording an expert slot use", e);
            return false;
        }
        return true;
    }
};

ExpertStream::ExpertStream() : impl_(new Impl) {}
ExpertStream::~ExpertStream() { close(); }

bool ExpertStream::open(const ExpertStreamParams& p, std::string& err) { return impl_->open(p, err); }
void ExpertStream::close() { impl_->close(); }
bool ExpertStream::enabled() const { return impl_->opened; }
bool ExpertStream::is_zero_nvme() const { return impl_->zero_nvme_active; }
std::mutex& ExpertStream::gate() { return impl_->gate_mu; }
bool ExpertStream::prepare(int block, const int32_t* experts, int count, Prepared& out, std::string& err) {
    return impl_->prepare(block, experts, count, out, err);
}
bool ExpertStream::lookup_hybrid(int block, const int32_t* experts, int count, HybridPlan& out,
                                 bool bg_promote, std::string& err) {
    return impl_->lookup_hybrid(block, experts, count, out, bg_promote, err);
}
const uint8_t* ExpertStream::device_blob(const Ref& ref, cudaStream_t stream, std::string& err) {
    return impl_->device_blob(ref, stream, err);
}
bool ExpertStream::note_use(const Ref& ref, cudaStream_t stream, std::string& err) {
    return impl_->note_use(ref, stream, err);
}
int ExpertStream::slots() const { return impl_->static_slot_count + impl_->dyn_slot_count; }
int ExpertStream::static_slots() const { return impl_->static_slot_count; }
int ExpertStream::dyn_slots() const { return impl_->dyn_slot_count; }
int ExpertStream::pin_slots() const { return impl_->opened ? (int) impl_->pins.size() : 0; }
uint64_t ExpertStream::cache_bytes() const { return impl_->static_vram_bytes + impl_->dyn_vram_bytes; }
uint64_t ExpertStream::cold_ram_bytes() const { return impl_->cold_ram_bytes_; }
int ExpertStream::slots_for_block(int block) const {
    if (!impl_->opened || block < 0 || block >= (int) impl_->layer_of_block.size()) return 0;
    const int layer = impl_->layer_of_block[(size_t) block];
    if (layer < 0) return 0;
    const int dyn = layer < (int) impl_->layer_begin.size()
        ? (impl_->layer_end[(size_t) layer] - impl_->layer_begin[(size_t) layer]) : 0;
    return (impl_->static_slot_count / std::max(impl_->layer_count(), 1)) + dyn;
}
bool ExpertStream::lend_dynamic(std::string& err) { return impl_->lend_dynamic(err); }
bool ExpertStream::reclaim_dynamic(std::string& err) { return impl_->reclaim_dynamic(err); }
bool ExpertStream::dynamic_lent() const { return impl_->cache_lent; }
uint64_t ExpertStream::dynamic_bytes() const { return impl_->dyn_vram_bytes; }

}  // namespace basalt::models::nemochonk
