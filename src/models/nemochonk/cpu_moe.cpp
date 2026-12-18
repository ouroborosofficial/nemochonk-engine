// src/models/nemochonk/cpu_moe.cpp - see cpu_moe.hpp.
#include "models/nemochonk/cpu_moe.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/log.hpp"
#include "basalt/platform/cpu.hpp"
#include "models/nemochonk/pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(_MSC_VER)
#include <immintrin.h>
#define NEMO_CPU_PAUSE() _mm_pause()
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define NEMO_CPU_PAUSE() _mm_pause()
#else
#define NEMO_CPU_PAUSE() ((void) 0)
#endif

namespace basalt::models::nemochonk {
namespace {

inline float bf16_round_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // Exact RTNE float32 -> BF16 -> float32 (matching GPU __float2bfloat16_rn).
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float y = 0.0f;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

// Each up-task computes 256 contiguous rows (= 1 Q8_K super-block or 8 Q8_0 blocks of h) and immediately
// quantizes that tile into h_q_, avoiding a second barrier or float h[] memory traffic.
constexpr int kUpTile = 256;
constexpr int kDownTile = 24;   // 768 / 24 = 32 tasks across cores

// Spin ~20 ms between layers before sleeping so workers stay hot throughout generation (~8-18 ms/tok).
constexpr int kSpinBeforeSleepUs = 20000;

inline bool act_type_ok(ggml_type t) {
    return t == GGML_TYPE_Q8_K || t == GGML_TYPE_Q8_0;
}

}  // namespace

bool NemoCpuMoePool::supports(int gu_type, int d_type) {
    const ggml_type_traits_cpu* gt = ggml_get_type_traits_cpu((ggml_type) gu_type);
    const ggml_type_traits_cpu* dt = ggml_get_type_traits_cpu((ggml_type) d_type);
    if (gt == nullptr || dt == nullptr || gt->vec_dot == nullptr || dt->vec_dot == nullptr) return false;
    if (!act_type_ok(gt->vec_dot_type) || !act_type_ok(dt->vec_dot_type)) return false;
    const ggml_type_traits_cpu* qg = ggml_get_type_traits_cpu(gt->vec_dot_type);
    const ggml_type_traits_cpu* qd = ggml_get_type_traits_cpu(dt->vec_dot_type);
    return qg != nullptr && qg->from_float != nullptr && qd != nullptr && qd->from_float != nullptr;
}

NemoCpuMoePool::NemoCpuMoePool(int n_workers) {
    const platform::CpuTopology topo = platform::detect_cpu_topology(true, platform::CpuAffinity::All);
    // On dual-CCD CPUs (e.g. 9950X3D with 96 MiB 3D V-Cache on CCD0), default to CCD0's physical cores
    // (1 L3 group) to avoid cross-CCD Infinity Fabric atomic bounces while saturating DDR5 bandwidth.
    std::vector<int> cores = topo.worker_cores;
    const auto l3 = platform::cpu_l3_groups();
    // Default to CCD0's physical cores (1 L3 group, 96 MiB 3D V-Cache on 9950X3D) to avoid cross-CCD
    // Infinity Fabric atomic bounces. Set BASALT_CPU_MOE_ALL_CORES=1 to span all CCDs.
    const bool use_all_cores = []() {
        const char* v = std::getenv("BASALT_CPU_MOE_ALL_CORES");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (!use_all_cores && n_workers <= 0 && l3.size() >= 2 && !l3[0].empty()) {
        std::vector<int> ccd0;
        for (int c : topo.worker_cores) {
            if (std::find(l3[0].begin(), l3[0].end(), c) != l3[0].end()) ccd0.push_back(c);
        }
        if (ccd0.size() >= 4) cores = std::move(ccd0);
    }
    int want = n_workers > 0 ? n_workers : (int) cores.size();
    want = std::max(1, std::min(want, 64));
    n_workers_ = want;
    threads_.reserve((size_t) n_workers_);
    for (int i = 0; i < n_workers_; ++i) {
        threads_.emplace_back([this, i] { worker_main(i); });
        if (i < (int) cores.size()) {
            (void) platform::pin_thread_to_cpus(threads_.back(), {cores[(size_t) i]});
        }
    }
    basalt::log::info("basalt nemochonk", "hybrid CPU MoE pool started: %d worker cores + host (%d physical cores)",
                      n_workers_, n_workers_ + 1);
}

NemoCpuMoePool::~NemoCpuMoePool() {
    quit_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(sleep_mu_);
    }
    sleep_cv_.notify_all();
    for (std::thread& t : threads_) {
        if (t.joinable()) t.join();
    }
}

void NemoCpuMoePool::drain_up(int slot) {
    PhaseSlot& s = slots_[slot];
    const int n_tasks = s.total_tasks;
    const ggml_type_traits_cpu* gt = ggml_get_type_traits_cpu((ggml_type) gu_type_);
    const ggml_type_traits_cpu* qd = ggml_get_type_traits_cpu((ggml_type) d_act_type_);
    const ggml_vec_dot_t dot = gt->vec_dot;
    const ggml_from_float_t quant = qd->from_float;
    const size_t h_blk_bytes = ggml_row_bytes(d_act_type_, kUpTile);
    const int blocks_per_exp = n_ff_ / kUpTile;
    const int n_in = n_in_;
    const float clamp = clamp_;
    const float inv_clamp = 1.0f / clamp;
    const size_t rb = up_row_bytes_;

    alignas(64) float h_tile[kUpTile];
    for (;;) {
        const int t = s.next_task.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tasks) break;
        const int j = t / blocks_per_exp;
        const int blk = t - j * blocks_per_exp;
        const int r0 = blk * kUpTile;
        const uint8_t* w = jobs_[j].blob + (size_t) r0 * rb;
        for (int i = 0; i < kUpTile; ++i) {
            float v = 0.0f;
            dot(n_in, &v, 0, w + (size_t) i * rb, 0, act_q_[0], 0, 1);
            if (v <= 0.0f) {
                h_tile[i] = 0.0f;
            } else {
                const float c = bf16_round_host(clamp * std::tanh(v * inv_clamp));
                h_tile[i] = c * c;
            }
        }
        quant(h_tile, h_q_[j] + (size_t) blk * h_blk_bytes, kUpTile);
        s.done_tasks.fetch_add(1, std::memory_order_release);
    }
}

void NemoCpuMoePool::drain_down(int slot) {
    PhaseSlot& s = slots_[slot];
    const int n_tasks = s.total_tasks;
    const ggml_type_traits_cpu* dt = ggml_get_type_traits_cpu((ggml_type) d_type_);
    const ggml_vec_dot_t dot = dt->vec_dot;
    const int n_ff = n_ff_;
    const int n_in = n_in_;
    const int n_jobs = n_jobs_;
    const size_t up_off = up_bytes_;
    const size_t rb = down_row_bytes_;
    float* out = out_sum_;

    for (;;) {
        const int t = s.next_task.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tasks) break;
        const int r0 = t * kDownTile;
        const int nr = std::min(kDownTile, n_in - r0);
        float acc[kDownTile]{};
        // Stream contiguous kDownTile rows of each expert linearly (L1/L2 prefetch + zero DRAM row thrash).
        for (int j = 0; j < n_jobs; ++j) {
            const uint8_t* base = jobs_[j].blob + up_off + (size_t) r0 * rb;
            const uint8_t* hq = h_q_[j];
            const float w = jobs_[j].weight;
            for (int ri = 0; ri < nr; ++ri) {
                float y = 0.0f;
                dot(n_ff, &y, 0, base + (size_t) ri * rb, 0, hq, 0, 1);
                acc[ri] += w * y;
            }
        }
        for (int ri = 0; ri < nr; ++ri) {
            out[r0 + ri] = acc[ri];
        }
        s.done_tasks.fetch_add(1, std::memory_order_release);
    }
}

void NemoCpuMoePool::drain_up_batch(int slot) {
    PhaseSlot& s = slots_[slot];
    const int n_tasks = s.total_tasks;
    const ggml_type_traits_cpu* gt = ggml_get_type_traits_cpu((ggml_type) gu_type_);
    const ggml_type_traits_cpu* qd = ggml_get_type_traits_cpu((ggml_type) d_act_type_);
    const ggml_vec_dot_t dot = gt->vec_dot;
    const ggml_from_float_t quant = qd->from_float;
    const size_t h_blk_bytes = ggml_row_bytes(d_act_type_, kUpTile);
    const int blocks_per_exp = n_ff_ / kUpTile;
    const int n_in = n_in_;
    const float clamp = clamp_;
    const float inv_clamp = 1.0f / clamp;
    const size_t rb = up_row_bytes_;

    alignas(64) float h_tile[kMaxBatchTok][kUpTile];
    for (;;) {
        const int t = s.next_task.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tasks) break;
        const int j = t / blocks_per_exp;
        const int blk = t - j * blocks_per_exp;
        const int r0 = blk * kUpTile;
        const CpuBatchExpertJob& job = bjobs_[j];
        const int m = job.n_tok;
        const int p0 = bjob_pair_off_[j];
        const uint8_t* w = job.blob + (size_t) r0 * rb;
        // Read each weight row w[i] ONCE in L1 cache and dot against all m tokens assigned to this expert.
        for (int i = 0; i < kUpTile; ++i) {
            const uint8_t* wi = w + (size_t) i * rb;
            for (int u = 0; u < m; ++u) {
                float v = 0.0f;
                dot(n_in, &v, 0, wi, 0, act_q_[job.tok_idx[u]], 0, 1);
                if (v <= 0.0f) {
                    h_tile[u][i] = 0.0f;
                } else {
                    const float c = bf16_round_host(clamp * std::tanh(v * inv_clamp));
                    h_tile[u][i] = c * c;
                }
            }
        }
        for (int u = 0; u < m; ++u) {
            quant(h_tile[u], h_q_[p0 + u] + (size_t) blk * h_blk_bytes, kUpTile);
        }
        s.done_tasks.fetch_add(1, std::memory_order_release);
    }
}

void NemoCpuMoePool::drain_down_batch(int slot) {
    PhaseSlot& s = slots_[slot];
    const int n_tasks = s.total_tasks;
    const ggml_type_traits_cpu* dt = ggml_get_type_traits_cpu((ggml_type) d_type_);
    const ggml_vec_dot_t dot = dt->vec_dot;
    const int n_ff = n_ff_;
    const int n_in = n_in_;
    const int n_jobs = n_jobs_;
    const int B = batch_B_;
    const size_t up_off = up_bytes_;
    const size_t rb = down_row_bytes_;
    float* out = out_sum_;

    for (;;) {
        const int t = s.next_task.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tasks) break;
        const int r0 = t * kDownTile;
        const int nr = std::min(kDownTile, n_in - r0);
        float acc[kDownTile][kMaxBatchTok]{};
        // Stream contiguous kDownTile rows of each expert linearly (L1/L2 prefetch + h_q hot in L1d).
        for (int j = 0; j < n_jobs; ++j) {
            const CpuBatchExpertJob& job = bjobs_[j];
            const uint8_t* base = job.blob + up_off + (size_t) r0 * rb;
            const int p0 = bjob_pair_off_[j];
            const int m = job.n_tok;
            for (int ri = 0; ri < nr; ++ri) {
                const uint8_t* wr = base + (size_t) ri * rb;
                for (int u = 0; u < m; ++u) {
                    float y = 0.0f;
                    dot(n_ff, &y, 0, wr, 0, h_q_[p0 + u], 0, 1);
                    acc[ri][job.tok_idx[u]] += job.weight[u] * y;
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            float* dst = out + (size_t) b * n_in + r0;
            for (int ri = 0; ri < nr; ++ri) {
                dst[ri] = acc[ri][b];
            }
        }
        s.done_tasks.fetch_add(1, std::memory_order_release);
    }
}

void NemoCpuMoePool::worker_main(int /*id*/) {
    uint32_t seen = 0;
    for (;;) {
        uint32_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            const auto t0 = std::chrono::steady_clock::now();
            int spins = 0;
            while ((cur = epoch_.load(std::memory_order_acquire)) == seen) {
                NEMO_CPU_PAUSE();
                if ((++spins & 1023) == 0) {
                    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                    if (elapsed >= kSpinBeforeSleepUs) break;
                }
            }
            if (cur == seen) {
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                std::unique_lock<std::mutex> lk(sleep_mu_);
                sleep_cv_.wait(lk, [&] {
                    return quit_.load(std::memory_order_acquire) ||
                           epoch_.load(std::memory_order_seq_cst) != seen;
                });
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
                cur = epoch_.load(std::memory_order_acquire);
            }
        }
        if (quit_.load(std::memory_order_acquire)) return;
        seen = cur;
        const int slot = (int) (cur & (uint32_t) (kPhaseSlots - 1));
        PhaseSlot& s = slots_[slot];
        s.active_workers.fetch_add(1, std::memory_order_acq_rel);
        if (s.epoch_tag == cur) {
            const int ph = s.phase;
            if (ph == 1) drain_up(slot);
            else if (ph == 2) drain_down(slot);
            else if (ph == 3) drain_up_batch(slot);
            else if (ph == 4) drain_down_batch(slot);
        }
        s.active_workers.fetch_sub(1, std::memory_order_release);
    }
}

bool NemoCpuMoePool::run(int gu_type, int d_type,
                         const CpuExpertJob* jobs, int n_jobs,
                         const float* latent, float* out_sum,
                         int n_in, int n_ff, float clamp) {
    if (n_jobs <= 0) return true;
    if (n_jobs > kMaxJobs || n_in > kMaxIn || n_ff > kMaxFF || (n_ff % kUpTile) != 0) return false;
    const ggml_type_traits_cpu* gt = ggml_get_type_traits_cpu((ggml_type) gu_type);
    const ggml_type_traits_cpu* dt = ggml_get_type_traits_cpu((ggml_type) d_type);
    if (gt == nullptr || dt == nullptr || !act_type_ok(gt->vec_dot_type) || !act_type_ok(dt->vec_dot_type))
        return false;
    const size_t ur = ggml_row_bytes(gu_type, n_in);
    const size_t dr = ggml_row_bytes(d_type, n_ff);
    const size_t hb = ggml_row_bytes((int) dt->vec_dot_type, kUpTile);
    if (ur == 0 || dr == 0 || hb == 0) return false;

    const ggml_type_traits_cpu* qg = ggml_get_type_traits_cpu(gt->vec_dot_type);
    if (qg == nullptr || qg->from_float == nullptr) return false;
    qg->from_float(latent, act_q_[0], n_in);

    gu_type_ = gu_type;
    d_type_ = d_type;
    gu_act_type_ = (int) gt->vec_dot_type;
    d_act_type_ = (int) dt->vec_dot_type;
    n_jobs_ = n_jobs;
    batch_B_ = 1;
    n_in_ = n_in;
    n_ff_ = n_ff;
    up_row_bytes_ = ur;
    up_bytes_ = (size_t) n_ff * ur;
    down_row_bytes_ = dr;
    clamp_ = clamp;
    out_sum_ = out_sum;
    for (int j = 0; j < n_jobs; ++j) jobs_[j] = jobs[j];

    auto wake_and_wait = [&](int phase, int n_tasks, auto drain_fn) {
        const uint32_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        const int slot = (int) (next_ep & (uint32_t) (kPhaseSlots - 1));
        PhaseSlot& s = slots_[slot];
        while (s.active_workers.load(std::memory_order_acquire) != 0) {
            NEMO_CPU_PAUSE();
        }
        s.phase = phase;
        s.total_tasks = n_tasks;
        s.epoch_tag = next_ep;
        s.next_task.store(0, std::memory_order_relaxed);
        s.done_tasks.store(0, std::memory_order_relaxed);
        epoch_.store(next_ep, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mu_);
            sleep_cv_.notify_all();
        }
        drain_fn(slot);
        while (s.done_tasks.load(std::memory_order_acquire) < n_tasks) {
            NEMO_CPU_PAUSE();
        }
    };

    wake_and_wait(1, n_jobs * (n_ff / kUpTile), [&](int slot) { drain_up(slot); });
    wake_and_wait(2, (n_in + kDownTile - 1) / kDownTile, [&](int slot) { drain_down(slot); });
    return true;
}

bool NemoCpuMoePool::run_batch(int gu_type, int d_type,
                               const CpuBatchExpertJob* jobs, int n_jobs,
                               const float* latents, float* out_sum,
                               int B, int n_in, int n_ff, float clamp) {
    if (n_jobs <= 0) {
        std::memset(out_sum, 0, (size_t) B * (size_t) n_in * sizeof(float));
        return true;
    }
    if (B <= 0 || B > kMaxBatchTok || n_jobs > kMaxBatchJobs || n_in > kMaxIn || n_ff > kMaxFF ||
        (n_ff % kUpTile) != 0)
        return false;
    const ggml_type_traits_cpu* gt = ggml_get_type_traits_cpu((ggml_type) gu_type);
    const ggml_type_traits_cpu* dt = ggml_get_type_traits_cpu((ggml_type) d_type);
    if (gt == nullptr || dt == nullptr || !act_type_ok(gt->vec_dot_type) || !act_type_ok(dt->vec_dot_type))
        return false;
    const size_t ur = ggml_row_bytes(gu_type, n_in);
    const size_t dr = ggml_row_bytes(d_type, n_ff);
    const size_t hb = ggml_row_bytes((int) dt->vec_dot_type, kUpTile);
    if (ur == 0 || dr == 0 || hb == 0) return false;

    const ggml_type_traits_cpu* qg = ggml_get_type_traits_cpu(gt->vec_dot_type);
    if (qg == nullptr || qg->from_float == nullptr) return false;
    for (int b = 0; b < B; ++b) {
        qg->from_float(latents + (size_t) b * n_in, act_q_[b], n_in);
    }

    int total_pairs = 0;
    for (int j = 0; j < n_jobs; ++j) {
        if (jobs[j].n_tok <= 0 || jobs[j].n_tok > kMaxBatchTok) return false;
        if (total_pairs + jobs[j].n_tok > kMaxBatchPairs) return false;
        bjobs_[j] = jobs[j];
        bjob_pair_off_[j] = total_pairs;
        total_pairs += jobs[j].n_tok;
    }

    gu_type_ = gu_type;
    d_type_ = d_type;
    gu_act_type_ = (int) gt->vec_dot_type;
    d_act_type_ = (int) dt->vec_dot_type;
    n_jobs_ = n_jobs;
    batch_B_ = B;
    n_in_ = n_in;
    n_ff_ = n_ff;
    up_row_bytes_ = ur;
    up_bytes_ = (size_t) n_ff * ur;
    down_row_bytes_ = dr;
    clamp_ = clamp;
    out_sum_ = out_sum;

    auto wake_and_wait = [&](int phase, int n_tasks, auto drain_fn) {
        const uint32_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        const int slot = (int) (next_ep & (uint32_t) (kPhaseSlots - 1));
        PhaseSlot& s = slots_[slot];
        while (s.active_workers.load(std::memory_order_acquire) != 0) {
            NEMO_CPU_PAUSE();
        }
        s.phase = phase;
        s.total_tasks = n_tasks;
        s.epoch_tag = next_ep;
        s.next_task.store(0, std::memory_order_relaxed);
        s.done_tasks.store(0, std::memory_order_relaxed);
        epoch_.store(next_ep, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mu_);
            sleep_cv_.notify_all();
        }
        drain_fn(slot);
        while (s.done_tasks.load(std::memory_order_acquire) < n_tasks) {
            NEMO_CPU_PAUSE();
        }
    };

    wake_and_wait(3, n_jobs * (n_ff / kUpTile), [&](int slot) { drain_up_batch(slot); });
    wake_and_wait(4, (n_in + kDownTile - 1) / kDownTile, [&](int slot) { drain_down_batch(slot); });
    return true;
}

}  // namespace basalt::models::nemochonk
