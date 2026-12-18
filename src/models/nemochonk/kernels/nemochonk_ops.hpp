// src/models/nemochonk/kernels/nemochonk_ops.hpp - the small width-one CUDA operations the lane
// kernels do not own: wide-residual stream reads/writes, biased LayerNorms, exact power-of-two FP8
// cache quantization, and the one-time scaled-BF16 projection conversion.  The large projection
// GEMVs, router, expert FFN, GDP recurrence, DSA attention and LM head are the lane kernels.
//
// Width one is deliberate: this is the correctness-first integration path.  Every entry point is
// stream-ordered and device pointers are device memory unless documented otherwise.
#pragma once

#include "basalt/models/nemochonk/wide_residual.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk::nk {

/// Replicates one BF16 embedding row [hidden] into the three streams [3][hidden].
void replicate_embedding(const uint16_t* embd, uint16_t* streams, int hidden, cudaStream_t stream);

/// The wide-residual readout of one token, the reference fused kernel's exact rounding: alpha is the
/// BF16-rounded sigmoid coefficient (rounded on the host into ReadCoefs), the fp32 mix accumulates
/// exact products, the mix rounds once to BF16, and the RMSNorm consumes the rounded values.  out_mix
/// (fp32 pre-rounding mix) and out_norm_pre are optional diagnostics; out_normed is the BF16 sublayer input.
void wide_read(const uint16_t* streams, const ReadCoefs& coefs, const uint16_t* norm_weight,
               float* out_mix, float* out_norm_pre, uint16_t* out_normed, int hidden, float eps,
               cudaStream_t stream, void* out_q8_1 = nullptr);

/// One wide-residual write of one token, in place: x' = bf16(fma(update, w[s], x*r[s])) per stream.
/// extra_update, when non-null, is widened exactly and added to update in fp32 BEFORE the write's
/// multiply - the reference kernel's EXTRA_UPDATE path, by which the MoE shared and routed branches
/// join inside the write with no intermediate BF16 rounding of their sum.
void wide_write(uint16_t* streams, const uint16_t* update, const uint16_t* extra_update,
                const WriteCoefs& coefs, int hidden, cudaStream_t stream);

/// dst += weight * src in fp32, with the multiplication and addition kept as separate IEEE roundings
/// (the torch oracle's accumulation semantics).
void accumulate_fp32(float* dst, const float* src, float weight, int n, cudaStream_t stream);

/// RMSNorm of an fp32 vector with a BF16 weight.  Either output may be null; out_bf16 rounds once.
/// When add_x is non-null, computes RMSNorm(x + add_x) in registers without an extra add kernel.
void rmsnorm_f32(const float* x, const uint16_t* weight, float* out_fp32, uint16_t* out_bf16, int n,
                 float eps, cudaStream_t stream, void* out_q8_1 = nullptr, const float* add_x = nullptr);

/// Fused 2-output BF16 GEMV sharing BF16 input x[cols] (e.g. GDP w_decay+w_beta or DSA idx_wk+idx_wp).
void bf16_gemv_pair(const uint16_t* W0, uint16_t* O0, int r0,
                    const uint16_t* W1, uint16_t* O1, int r1,
                    const uint16_t* x_bf16, int cols, cudaStream_t stream);

/// Vectorized uint4 + SMEM BF16 GEMV -> fp32 (e.g. router gate.weight [512, 3072]).
void bf16_gemv_f32_fast(const uint16_t* W, const uint16_t* x_bf16, float* out_f32,
                        int rows, int cols, cudaStream_t stream);

/// A BF16-matrix times an fp32 vector, fp32 accumulation.  Used for the latent up-projection, whose
/// input is deliberately not BF16-rounded in the oracle contract.
void gemv_f32input(const uint16_t* W, const float* x, float* pre, uint16_t* out_bf16, int rows,
                   int cols, cudaStream_t stream);

/// Biased, mean-centering LayerNorm (the two indexer norms).  Input is BF16, arithmetic fp32, output
/// BF16.  For the indexer-K path the BF16 result is deliberately the input to FP8 quantization.
void layernorm_biased(const uint16_t* x, const uint16_t* weight, const uint16_t* bias,
                      uint16_t* out_bf16, int n, float eps, cudaStream_t stream);

/// Quantizes the four real indexer-Q heads [4][128] BF16 into the padded [32][128] e4m3 buffer and
/// folds each row scale into its head weight: wfold[h] = head_w[h] * qscale[h] / sqrt(512).
/// Padded heads/weights are written exactly zero.
void indexer_q_quant(const uint16_t* qi_bf16, const uint16_t* head_w_bf16, uint8_t* q8,
                     float* wfold, cudaStream_t stream);

/// Applies the biased indexer-K LayerNorm, rounds once to BF16, quantizes with the exact upward
/// power-of-two row scale, and writes one token into the 64-token page layout at `pos`.
void indexer_k_write(const uint16_t* ki_bf16, const uint16_t* norm_weight, const uint16_t* norm_bias,
                     uint8_t* layer_cache, int64_t pos, cudaStream_t stream);

/// Writes one position's main K/V row in the exact 528-byte fp8_ds_mla layout:
/// bytes 0..511 K0|K1|V0|V1 e4m3, bytes 512..527 the four little-endian fp32 scales in that order.
void main_kv_write_fp8(const uint16_t* k_bf16, const uint16_t* v_bf16, uint8_t* row,
                       cudaStream_t stream);

/// Writes one position's main K/V row in the 320-byte per-16 symmetric 4-bit layout:
/// bytes 0..255 K0|K1|V0|V1 packed nibbles (q+8, q in [-7..+7]), bytes 256..319 thirty-two fp16 group scales.
void main_kv_write_q4(const uint16_t* k_bf16, const uint16_t* v_bf16, uint8_t* row,
                      cudaStream_t stream);

/// In-place one-time conversion of a scaled-BF16 projection to the effective weight the DSA oracle
/// specifies: divide each 32-column block by its positive power-of-two qscale, round to e4m3fn, and
/// multiply the code by the same scale.  The BF16 result is what the runtime GEMV consumes.
void convert_scaled_bf16(uint16_t* W, const float* qscale, int rows, int cols, cudaStream_t stream);

/// Exact BF16 -> fp32 widening, used once at load for GDP's A_log/dt_bias.
void bf16_to_f32(const uint16_t* in, float* out, int n, cudaStream_t stream);

/// fp32 -> BF16 rounding (one rounding at a sublayer boundary after iq_mmvq fp32 output).
void f32_to_bf16(const float* in, uint16_t* out, int n, cudaStream_t stream);

/// BF16 [n] -> ggml block_q8_1 [n/32] in one pass (n a multiple of 32), bit-identical to
/// quantize_q8_1_rows on the widened floats.
void bf16_to_q8_1(const uint16_t* in, void* out_q8_1, int n, cudaStream_t stream);

/// Fused NemoChonk clamped squared-ReLU directly into ggml block_q8_1 [n/32] (n a multiple of 32):
/// h = relu(bf16(clamp * tanh(x / clamp)))^2 -> block_q8_1.  Used for GGUF routed experts and Q8_0 FFNs.
void relu2_quantize_q8_1(const float* in, void* out_q8_1, int n, float clamp, cudaStream_t stream);

/// Direct Q8_0 x Q8_1 __dp4a GEMV with shared-memory x_q8_1 caching (cols multiple of 256).
/// Writes directly to out_bf16 and/or out_f32 with zero intermediate fp32 buffer traffic.
void q8_0_gemv(const void* W_q8_0, const void* x_q8_1, float* out_f32, uint16_t* out_bf16,
               int rows, int cols, cudaStream_t stream);

/// Fused Q8_0 x Q8_1 GEMV + clamped ReLU^2 -> block_q8_1 (w1/sw1: zero ffn_h_pre traffic, 8x SMEM x reuse!).
void q8_0_gemv_relu2_q8_1(const void* W_q8_0, const void* x_q8_1, void* out_q8_1,
                          int rows, int cols, float clamp, cudaStream_t stream);

/// Fused Q8_0 x Q8_1 GEMV -> fp32 + block_q8_1 + optional zeroing of a companion fp32 buffer
/// (routed_expert_down_proj -> latent_ + latent_q8_1_ + zero expert_sum_ in 1 launch!).
void q8_0_gemv_f32_q8_1_zero(const void* W_q8_0, const void* x_q8_1, float* out_f32, void* out_q8_1,
                             float* zero_buf, int rows, int cols, cudaStream_t stream);

/// Fused 3-output Q8_0 x Q8_1 -> BF16 GEMV sharing x_q8_1 (DSA wq/wk/wv in one launch).
void q8_0_gemv_multi3_bf16(const void* W0, uint16_t* O0, int r0,
                           const void* W1, uint16_t* O1, int r1,
                           const void* W2, uint16_t* O2, int r2,
                           const void* x_q8_1, int cols, cudaStream_t stream);

/// Fused 4-output Q8_0 x Q8_1 -> BF16 GEMV sharing x_q8_1 (GDP wq/wk/wv/wo_gate in one launch).
void q8_0_gemv_multi4_bf16(const void* W0, uint16_t* O0, int r0,
                           const void* W1, uint16_t* O1, int r1,
                           const void* W2, uint16_t* O2, int r2,
                           const void* W3, uint16_t* O3, int r3,
                           const void* x_q8_1, int cols, cudaStream_t stream);

/// *p = v on device, stream-ordered: the DSA causal end length of the current token, without a host copy.
void set_i32(int32_t* p, int32_t v, cudaStream_t stream);

// ---- Batched multi-token (B >= 2) prefill / decode_batch kernels ----

void replicate_embedding_batch(const uint16_t* embd, uint16_t* streams, int B, int hidden, cudaStream_t stream);

void wide_read_batch(const uint16_t* streams, const ReadCoefs& coefs, const uint16_t* norm_weight,
                     uint16_t* out_normed, void* out_q8_1, int B, int hidden, float eps, cudaStream_t stream);

void wide_write_batch(uint16_t* streams, const uint16_t* update, const uint16_t* extra_update,
                      const WriteCoefs& coefs, int B, int hidden, cudaStream_t stream);

void rmsnorm_f32_batch(const float* x, const uint16_t* weight, void* out_q8_1, int B, int n,
                       float eps, cudaStream_t stream);

void layernorm_biased_batch(const uint16_t* x, const uint16_t* weight, const uint16_t* bias,
                            uint16_t* out_bf16, void* out_q8_1, int B, int n, float eps, cudaStream_t stream);

/// K-tiled BN=16 Q8_0 x Q8_1 __dp4a GEMM across B tokens (reads each Q8_0 weight once per 16 tokens).
/// Outputs are row-major [B][rows] (with optional row stride ld_out >= rows, 0 -> rows).
void q8_0_gemm_batch(const void* W_q8_0, const void* X_q8_1, float* out_f32, uint16_t* out_bf16,
                     int B, int rows, int cols, int ld_out, cudaStream_t stream);

/// Fused 3-output batched Q8_0 GEMM into separate tightly packed [B][r0], [B][r1], [B][r2] BF16 (DSA wq/wk/wv).
void q8_0_gemm_multi3_bf16_batch(const void* W0, int r0,
                                 const void* W1, int r1,
                                 const void* W2, int r2,
                                 const void* X_q8_1,
                                 uint16_t* out0, uint16_t* out1, uint16_t* out2,
                                 int B, int cols, cudaStream_t stream);

/// Batched DSA cache + indexer prep for B tokens at positions [pos0 .. pos0+B-1] in ONE launch:
/// writes indexer_k, indexer_q8/wfold, main KV (Q4 or FP8), end_lengths, and tok_to_req.
void dsa_prefill_prep_batch(const uint16_t* k_main, const uint16_t* v_main,
                            const uint16_t* qi, const uint16_t* ki, const uint16_t* head_w,
                            const uint16_t* kn_w, const uint16_t* kn_b,
                            uint8_t* layer_indexer, uint8_t* layer_kv, uint64_t kv_row_bytes, bool kv_q4,
                            uint8_t* out_q8, float* out_wfold,
                            int32_t* out_end_lengths, int32_t* out_tok_to_req,
                            int64_t pos0, int B, cudaStream_t stream);

/// Fused 4-output batched Q8_0 GEMM into [B][r0+r1+r2] BF16 (qkv) and [B][r3] BF16 (gate) (GDP).
void q8_0_gemm_multi4_bf16_batch(const void* W0, int r0,
                                 const void* W1, int r1,
                                 const void* W2, int r2,
                                 const void* W3, int r3,
                                 const void* X_q8_1, uint16_t* out_qkv, uint16_t* out_gate,
                                 int B, int cols, cudaStream_t stream);

/// Batched BF16 GEMM across B tokens (for small BF16 matrices: router gate, w_decay/w_beta, idx_wk/idx_wp).
void bf16_gemm_batch(const uint16_t* W, const uint16_t* X, float* out_f32, uint16_t* out_bf16,
                     int B, int rows, int cols, int ld_out, cudaStream_t stream);

/// Gather m rows of block_q8_1 (each nb blocks) from src[ids[k]] -> dst[k].
void gather_q8_1_rows(const void* src_q8_1, const int32_t* ids, void* dst_q8_1,
                      int m, int nb, cudaStream_t stream);

/// Scatter-accumulate dst[ids[k]][j] += weights[k] * src[k][j] for k in [0..m), j in [0..n).
void scatter_accumulate_fp32(float* dst, const float* src, const int32_t* ids, const float* weights,
                             int m, int n, cudaStream_t stream);

/// Atomic scatter-accumulate across multiple experts sharing token rows in one launch.
void scatter_accumulate_fp32_atomic(float* dst, const float* src, const int32_t* ids, const float* weights,
                                    int m, int n, cudaStream_t stream);

/// In-place clamped squared-ReLU on FP32 buffer: x = relu(bf16(clamp * tanh(x / clamp)))^2.
void relu2_f32_inplace(float* x, int n, float clamp, cudaStream_t stream);

/// Pack contiguous FP32 [B][rows] -> BF16 [B][dst_ld] starting at column dst_col0.
void f32_to_bf16_strided(const float* src, uint16_t* dst, int B, int rows, int dst_ld, int dst_col0,
                         cudaStream_t stream);

/// Batched RMSNorm on BF16 [B][n] -> BF16 [B][out_ld] at column out_col0 (with optional Q8_1 output).
void rmsnorm_bf16_batch(const uint16_t* x, const uint16_t* weight, uint16_t* out_bf16,
                        void* out_q8_1, int B, int n, float eps, cudaStream_t stream,
                        int out_ld = 0, int out_col0 = 0);

/// Fused BF16 residual add + RMSNorm: res = a + b (+ c if non-null); writes out_res (optional) and out_norm (BF16/Q8_1).
void bf16_add_rmsnorm_batch(const uint16_t* a, const uint16_t* b_in, const uint16_t* c_in,
                            const uint16_t* weight, uint16_t* out_res, uint16_t* out_norm,
                            void* out_q8_1, int B, int n, float eps, cudaStream_t stream);

/// dst[i] += src[i] in FP32.
void add_f32_inplace(float* dst, const float* src, int n, cudaStream_t stream);

/// Exact GPU argmax and softmax probability max_i exp(l_i - m) / sum_j exp(l_j - m) for one logits row.
void argmax_prob_f32(const float* logits, int n_vocab, int32_t* out_id, float* out_prob, cudaStream_t stream);

/// Quantize a BF16 [n] weight matrix (n multiple of 32) into ggml block_q8_0 [n/32] on GPU.
void quantize_bf16_to_q8_0(const uint16_t* src_bf16, void* dst_q8_0, int64_t n, cudaStream_t stream);

/// Batched BF16-weight x FP32-input GEMM (for unrounded fp32 latent -> BF16 routed_up).
void gemm_f32input_batch(const uint16_t* W, const float* X_f32, uint16_t* out_bf16,
                         int B, int rows, int cols, cudaStream_t stream);

}  // namespace basalt::models::nemochonk::nk
