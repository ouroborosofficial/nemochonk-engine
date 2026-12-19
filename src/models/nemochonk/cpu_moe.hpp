// src/models/nemochonk/cpu_moe.hpp - low-latency AVX-512 spin-pool for NemoChonk cold routed experts
// and RAM-resident MXFP4 MTP experts.
//
// Evaluates RAM-resident GGUF ReLU^2 experts (up -> bf16(clamp*tanh(x/clamp)) -> relu^2 -> down)
// across physical CPU cores in parallel with GPU mixer / shared-expert / VRAM-hit compute,
// eliminating PCIe H2D stalls on cold expert misses during decode and T=2..8 speculative verify.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <atomic>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define NEMO_CPU_POOL_PAUSE() _mm_pause()
#else
#define NEMO_CPU_POOL_PAUSE() ((void) 0)
#endif
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::nemochonk {

struct CpuExpertJob {
    const uint8_t* blob = nullptr;   // [up_bytes | down_bytes] in host RAM
    float weight = 0.0f;
};

struct CpuBatchExpertJob {
    static constexpr int kMaxTok = 32;
    const uint8_t* blob = nullptr;   // [up_bytes | down_bytes] in host RAM
    int n_tok = 0;                   // 1..kMaxTok tokens routed to this expert
    int tok_idx[kMaxTok]{};          // row index in [0, B)
    float weight[kMaxTok]{};         // router weight for each token
};

class NemoCpuMoePool final {
public:
    explicit NemoCpuMoePool(int n_workers = 0);
    ~NemoCpuMoePool();
    NemoCpuMoePool(const NemoCpuMoePool&) = delete;
    NemoCpuMoePool& operator=(const NemoCpuMoePool&) = delete;

    /// Returns true if ggml CPU dot products exist for (gu_type, d_type) with Q8_K or Q8_0 activations.
    static bool supports(int gu_type, int d_type);

    int workers() const { return n_workers_; }

    /// Evaluates `n_jobs` experts (1..kMaxJobs) on `latent[n_in]` and writes the weighted sum
    /// `sum_j weight[j] * down_j(relu2_clamp(up_j(latent)))` into `out_sum[n_in]`.
    bool run(int gu_type, int d_type,
             const CpuExpertJob* jobs, int n_jobs,
             const float* latent, float* out_sum,
             int n_in, int n_ff, float clamp);

    /// Evaluates `n_jobs` unique experts (1..kMaxBatchJobs) across `B` (1..kMaxBatchTok) tokens.
    /// Reads each expert's up/down weights ONCE across all tokens routed to it, writing
    /// `out_sum[B * n_in]` (zeroed and accumulated).
    bool run_batch(int gu_type, int d_type,
                   const CpuBatchExpertJob* jobs, int n_jobs,
                   const float* latents, float* out_sum,
                   int B, int n_in, int n_ff, float clamp);

private:
    // run_mu_ serializes the public entry points: the batch state (bjobs_, out_sum_, latents, sizes) is published to
    // shared members and read back by the workers across all of a batch's phases, so two callers in flight at once
    // (a prompt chunk reading beside the decode windows is the first one) tear each other's jobs — the workers then
    // dequantize through garbage blob pointers and the process dies. One batch is short, so the mutex costs nothing
    // solo and little enough beside; the workers never take it, so the spin waits inside cannot deadlock.
    std::mutex run_mu_;

    static constexpr int kMaxJobs = 16;
    static constexpr int kMaxBatchTok = CpuBatchExpertJob::kMaxTok;
    static constexpr int kMaxBatchJobs = 256;
    static constexpr int kMaxBatchPairs = kMaxBatchTok * 10;   // <= 160 token-expert pairs
    static constexpr int kMaxIn = 1024;
    static constexpr int kMaxFF = 4096;
    // Q8_K: 292B/256 vals -> 768=876B, 4096=4672B. Q8_0: 34B/32 vals -> 768=816B, 4096=4352B.
    static constexpr size_t kActBufBytes = 2048;
    static constexpr size_t kHQuantBufBytes = 6144;

    void worker_main(int id);
    void drain_up(int slot);
    void drain_down(int slot);
    void drain_up_batch(int slot);
    void drain_down_batch(int slot);

    // Publish one phase to the spin-pool and wait for its tasks: the worker wake + host join + completion spin.
    template <typename F>
    void wake_and_wait(int phase, int n_tasks, F drain_fn) {
        const uint32_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        const int slot = (int) (next_ep & (uint32_t) (kPhaseSlots - 1));
        PhaseSlot& s = slots_[slot];
        while (s.active_workers.load(std::memory_order_acquire) != 0) {
            NEMO_CPU_POOL_PAUSE();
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
            NEMO_CPU_POOL_PAUSE();
        }
    }

    // EXL3 (type-166) evaluation: the same spin-pool phases over the trellis pipeline — rows of w1, the output
    // transform + relu^2 activation + down-prep, rows of w2, then the weighted accumulate — one token per call.
    bool run_exl3(int type, const CpuExpertJob* jobs, int n_jobs, const float* latent, float* out_sum,
                  int n_in, int n_ff, float clamp);
    bool run_batch_exl3(int type, const CpuBatchExpertJob* jobs, int n_jobs, const float* latents, float* out_sum,
                        int B, int n_in, int n_ff, float clamp);
    void drain_exl3b_prep(int slot);
    void drain_exl3b_up(int slot);
    void drain_exl3b_mid(int slot);
    void drain_exl3b_down_rows(int slot);
    void drain_exl3b_acc(int slot);

    void drain_exl3_up(int slot);
    void drain_exl3_mid(int slot);
    void drain_exl3_down(int slot);
    void drain_exl3_acc(int slot);

    static constexpr int kPhaseSlots = 128;   // ~60 ms before slot reuse -> zero barrier stalls, zero wraparound

    struct alignas(64) PhaseSlot {
        std::atomic<int> next_task{0};
        std::atomic<int> done_tasks{0};
        std::atomic<int> active_workers{0};
        uint32_t epoch_tag = 0;
        int phase = 0;
        int total_tasks = 0;
    };

    int n_workers_ = 0;   // background workers (host thread also joins)
    std::vector<std::thread> threads_;

    // Active batch parameters (published before epoch_ bump, read-only during batch).
    int gu_type_ = -1;
    int d_type_ = -1;
    int gu_act_type_ = -1;
    int d_act_type_ = -1;
    int n_jobs_ = 0;
    int batch_B_ = 1;
    int n_in_ = 0;
    int n_ff_ = 0;
    size_t up_row_bytes_ = 0;
    size_t up_bytes_ = 0;
    size_t down_row_bytes_ = 0;
    float clamp_ = 16.0f;
    CpuExpertJob jobs_[kMaxJobs];
    CpuBatchExpertJob bjobs_[kMaxBatchJobs];
    int bjob_pair_off_[kMaxBatchJobs]{};
    float* out_sum_ = nullptr;
    const float* exl3b_latents_ = nullptr;
    int exl3b_pairs_ = 0;

    // Pre-allocated aligned scratch (zero allocation in token path).
    alignas(64) uint8_t act_q_[kMaxBatchTok][kActBufBytes];
    alignas(64) uint8_t h_q_[kMaxBatchPairs][kHQuantBufBytes];

    // EXL3 scratch: prepared activations and per-expert intermediates (decode shape: one token, <= kMaxJobs experts).
    alignas(64) kernels::cpu::Exl3Act exl3_act1_[16];
    alignas(64) kernels::cpu::Exl3Act exl3_act2_[16];
    alignas(64) float exl3_uv_[16][4096];
    alignas(64) float exl3_y_[16][768];

    // multi-token (verify) EXL3 scratch, indexed by pair across the whole batch (<= kMaxBatchPairs pairs)
    alignas(64) kernels::cpu::Exl3Act exl3b_act1_[320];
    alignas(64) kernels::cpu::Exl3Act exl3b_act2_[320];
    alignas(64) float exl3b_uv_[320][4096];
    alignas(64) float exl3b_y_[320][768];


    // Lock-free epoch + per-slot work-stealing ring.
    alignas(64) std::atomic<uint32_t> epoch_{0};
    PhaseSlot slots_[kPhaseSlots];

    std::atomic<bool> quit_{false};
    std::atomic<int> sleepers_{0};
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
};

}  // namespace basalt::models::nemochonk
