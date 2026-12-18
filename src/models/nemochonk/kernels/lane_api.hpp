// src/models/nemochonk/kernels/lane_api.hpp - extern-C entry points of the isolated kernel-lane
// artifacts that carry no header of their own.  The implementations are copied verbatim from
// D:/nemochonk-work/kernellanes by the integration build (local copies win when present).
#pragma once

#include <cstddef>
#include <cstdint>

// K2: non-gated MXFP4 latent expert FFN (expert_ffn.cu).
constexpr int K2_ACT_FP32 = 0;
constexpr int K2_IMPL_DIRECT = 0;
constexpr size_t K2_EXPERT_BLOB_BYTES_CONST = 3342336;
extern "C" void k2_expert_ffn_launch(const void* blob, const float* x, float* h, float* y,
                                     float* up_pre, int mode, int impl, void* stream);
extern "C" std::size_t k2_expert_blob_bytes();

// K5: sigmoid+bias top-10 router (router.cu).
extern "C" void k5_router_launch(const float* logits, const float* bias, int n_tokens, int n_expert,
                                 int top_k, int logits_stride, float routed_scale, int32_t* ids,
                                 float* weights, void* stream);

// K6: BF16 GEMV and dense/shared clamped-ReLU^2 FFN (dense_ffn.cu).
extern "C" void k6_bf16_gemv_launch(const void* weight, const void* x_bf16, float* pre,
                                    void* out_bf16, int rows, int cols, void* stream);
extern "C" void k6_dense_ffn_launch(const void* w1, const void* w2, const void* x_bf16,
                                    float* h_pre, void* h_bf16, float* act_pre, void* act_bf16,
                                    float* y_pre, void* y_bf16, int in_dim, int ff_dim, int out_dim,
                                    void* stream);

// K7: embedding/BF16 widening/fp32-output LM head (embed_head.cu).
extern "C" void k7_bf16_widen_launch(const void* in, float* out, long long n, void* stream);
extern "C" void k7_head_gemv_launch(const void* weight, const float* x, const int32_t* row_ids,
                                    float* logits, int rows, int cols, void* stream);
