# SPEC — Repacking NemoChonk MXFP4 expert tensors to Basalt ggml MXFP4 (type 39)

## 1. Checkpoint (source) layout — byte-identical to deepseek41
- codes uint8 [rows, cols/2]: logical col c at byte c>>1, nibble c&1 (0=lo,1=hi). byte i = v[2i] | v[2i+1]<<4
- scales uint8 [rows, cols/32]: raw E8M0 exponent, scale = 2^(s-127). 0xFF = NaN -> fatal at conversion.
- E2M1 codebook {0,.5,1,1.5,2,3,4,6} sign in bit 3.

## 2. ggml block_mxfp4 target — 17 bytes per 32 values (ggml_common.h:147-156)
- block[0] = scale byte verbatim
- block[1+j] for j in 0..15: LOW nibble = value j, HIGH nibble = value j+16 (ground truth mxfp4_avx2_rows.inc:69-72, dequant.hpp:378-385)
- internal decode uses doubled codebook with 2^(e-128) — net semantics identical to checkpoint 2^(s-127); scales pass verbatim.

## 3. Transformation per row per 32-col block (checkpoint 16 bytes b -> target q)
q[2j]   = (b[j] & 0x0F) | (b[j+8] << 4)   for j in 0..7
q[2j+1] = (b[j] >> 4)   | (b[j+8] & 0xF0)
Vectorized impl exists: mxfp4_rows checkpoint_experts.py:50-69 — REUSE DIRECTLY.
Guards: cols%32==0, scales shape exact, no 0xFF.

## 4. Expert blob layout (deepseek41 SwiGLU pattern — NemoChonk DIFFERS, see below)
deepseek41: blob = gate rows | up rows | down rows contiguous; gu_row = n_embd/32*17, d_row = n_ff/32*17; no alignment inside.
Fast kernels need n_embd%64==0, n_ff%64==0, <=16384 (mxfp4_avx2.cpp:22-25). n_embd 768 OK; n_ff 4096 OK.

## 5. NEMOCHONK STRUCTURAL DIFFERENCE — non-gated experts
NemoChonk experts have ONLY w1 (up [4096,384]) + w2 (down [768,2048]): activation is clamped squared-ReLU (non-gated), not SwiGLU.
Blob layout for NemoChonk = up rows | down rows only. Engine expert kernels must support the relu^2 clamp-16 non-gated activation — VERIFY in ExpertTierSpec activation options when implementing the model; this is a real engine gap if absent.
