#pragma once

// Isolated NemoChonk/ML5 DSA decode-step kernel interface.
// Scope: indexer logits -> top-2048 selection -> position remap -> direct-FP8
// sparse MQA attention.  Projection, normalization, quantization and cache
// insertion are deliberately outside this lane (they are fixture inputs).

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

constexpr int kDsaQHeads = 16;
constexpr int kDsaHeadDim = 256;
constexpr int kDsaIndexHeadsReal = 4;
constexpr int kDsaIndexHeadsPadded = 32;
constexpr int kDsaIndexDim = 128;
constexpr int kDsaTopK = 2048;
constexpr int kDsaIndexPageTokens = 64;
constexpr int kDsaIndexPageBytes = 64 * 132;
constexpr int kDsaKvRowBytes = 528;

struct DsaDecodeParams {
    // Indexer inputs.  q8 is tightly packed [n_rows][32][128] e4m3 bytes.
    // Heads 0..3 are the real indexer heads; heads 4..31 must be exactly zero
    // (or paired with exactly-zero weights).  wfold is tightly packed
    // [n_rows][32] fp32 and already contains a * q_scale / sqrt(512) exactly once;
    // its padded-head entries must also be zero.
    const uint8_t* q8 = nullptr;
    const float* wfold = nullptr;

    // Indexer cache base for the 8448-byte kernel-page view.  A page id p is read
    // at indexer_cache + p*8448; ids need not be dense, so packed/strided runtime
    // views can be represented by the same table units as SPEC-DSA section 3.4.  Within
    // each page bytes 0..8191 are 64 token-major 128-byte keys and bytes
    // 8192..8447 are 64 token-major little-endian fp32 scales.
    const uint8_t* indexer_cache = nullptr;
    const int32_t* indexer_block_table = nullptr;  // [requests][idx_block_table_stride]
    int idx_block_table_stride = 0;

    // Attention q is BF16 storage passed as uint16 bits: [n_rows][16][256].
    const uint16_t* q_bf16 = nullptr;

    // Main KV cache rows are direct 528-byte fp8_ds_mla rows.  kv_cache is the
    // backing base pointer; flat row r is read at kv_cache + r * 528.  In a packed
    // integration the block_stride_rows argument must already account for gaps.
    const uint8_t* kv_cache = nullptr;
    const int32_t* kv_block_table = nullptr;  // [requests][kv_block_table_stride]
    int kv_block_table_stride = 0;
    int kv_page_tokens = 64;       // sparse-attention manager page length A; need not equal indexer width 64
    int kv_block_stride_rows = 64; // unpacked isolated cache: A; packed runtime: stride(0)/C
    int kv_row_count = 0;          // physical flat rows available for defensive masking

    // Exact per-row causal ends (positions 0..end-1 are candidates) and row->request map.
    const int32_t* end_lengths = nullptr;
    const int32_t* token_to_request = nullptr;
    int n_rows = 0;

    // Dense FP32 score workspace geometry.  max_seq_len must be an upper bound on
    // every end length and is used to size table/score coverage.  score_stride is
    // in elements, must be a multiple of 4 and at least max_seq_len.
    int max_seq_len = 0;
    int score_stride = 0;

    // Outputs.  topk_positions is request-relative [n_rows][2048] in this lane's
    // deterministic radix emission order (not a SPEC-required ordering), compacted
    // before -1 tails.  flat_indices is the compacted physical-row form of the same
    // shape; attention output is BF16 bits.
    int32_t* topk_positions = nullptr;
    int32_t* flat_indices = nullptr;
    int32_t* valid_counts = nullptr;
    uint16_t* attn_out_bf16 = nullptr;
    float* lse = nullptr;
    float* max_logits = nullptr;

    // Optional [n_rows][score_stride] device buffer receiving the dense indexer
    // scores.  Leave null in production/benchmark runs; the harness uses it for
    // stage-by-stage oracle parity.
    float* debug_scores = nullptr;

    // Workspace returned by dsa_decode_workspace_bytes.  The function carves scores,
    // radix-selection states and attention split partials from this single allocation.
    void* workspace = nullptr;
    size_t workspace_bytes = 0;

    // 1..16.  16 matches the reference occupancy heuristic for one-row decode at topk 2048.
    int attention_splits = 16;
    // true: multi-block exact radix selection; false: single-block exact radix selection.
    bool use_multi_select = true;
    // true: kv_cache stores 320-byte per-16 int4 rows instead of 528-byte fp8_ds_mla rows.
    bool kv_q4 = false;
};

size_t dsa_decode_workspace_bytes(int n_rows, int score_stride, int attention_splits);

// Enqueues the full decode-step pipeline on stream.  Returns the first CUDA error
// observed while validating/launching; use cudaDeviceSynchronize/cudaGetLastError in
// the caller for completion errors.
cudaError_t dsa_decode(const DsaDecodeParams& p, cudaStream_t stream);
