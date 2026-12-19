# EXL3 integration design — nemochonk-exl3 backend

Status: DESIGN, pre-implementation. Evidence base: quantization_config.json + safetensors index of
`turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` (sc_3.12bpw), exllamav3 source at `/d/nemochonk-work/exl3-ref`,
turboderp's measured KLD curve.

## 1. Why

Measured on this exact model (turboderp, 50k-token in-domain trace, KLD vs full-precision reference):

| bpw | weight GiB (excl. embed) | mean KLD | vs current q3k2k pack (45.7 GB, KLD 0.069) |
|---|---|---|---|
| 2.12 | ~23.5 | 0.0768 | same quality, half the size |
| 2.60 | ~29 | 0.0376 | 1.8x better, much smaller |
| 3.12 | ~34.5 | 0.0194 | **3.5x better, smaller (40.6 GB total download)** |
| 3.60 | ~40 | 0.0117 | 6x better, same size |
| 4.12 | ~45 | 0.0070 | **10x better, same size** |

Noise floor of his measurement 0.00186. Harness differences exist vs our heldout eval (KL 0.069) but
do not move a 3.5-10x conclusion. Additionally the trellis representation is *computable at any rate*
— including custom per-expert allocations, which GGUF block formats cannot express.

## 2. Format facts (sc_3.12bpw quantization_config.json + index)

- 29 MoE layers x 512 experts x 3 matrices (w1/w2/w3), each stored as FOUR tensors:
  - `.trellis` int16 packed trellis stream, shape e.g. [48, 256, 48] — the bulk bytes
  - `.suh` fp16 input-side scale/rotation vector (in_dim/4 entries)
  - `.svh` fp16 output-side scale vector (out_dim entries)
  - `.mul1` int32 codebook multiplier constant (scalar)
- `quant_format: exl3`, per-tensor `bits_per_weight` (mixed rates per tensor, avg 3.12)
- head at 4 bpw, vision tower at 6 bpw, **MTP drafter at 3 bpw** — speculative decoding survives
- codebook: `mul1` family; kernel supports 2/3/4 bpw decode paths
- per-expert blob size is fixed and computable from the config at pack time — same streaming
  contract as current GGUF-style expert blobs

## 3. Kernel surface (exllamav3, MIT license, sm_120 actively optimized upstream)

- `exl3_moe*.cu` — MoE grouped GEMM consuming per-expert POINTER TABLES (trellis/suh/svh);
  tokens pre-sorted by expert assignment; fp16 activation, K_gate/K_up/K_down output scaling,
  fused SiLU-ish act with limit; cooperative launch variant (exl3_moe_coop) plus dp4a path
- `exl3_gemv*.cu` — decode-time narrow-m paths (m<=8), weight-streaming ld.global.cs,
  MMA m16n8k16 fp16 — exactly the single-use streaming access pattern of expert blobs
- `exl3_gemm*.cu` — wider-m paths for prefill/dense/attention/head
- `hadamard*` — input rotation applied in-kernel (grid.sync cooperative structure)
- `exl3_dq.cuh` — the trellis decode primitives (two-word window extraction, dq_dispatch)

## 4. Serving-architecture fit (the key structural insight)

basalt's zero-NVMe expert streaming DMAs fixed-size expert blobs from pinned RAM into VRAM cache
slots, then computes against resident blobs. exllamav3's own CPU offload instead COMPUTES experts
on CPU workers — strictly worse for prefill. The exl3 kernels consume blobs through pointer tables
and do not care where the memory lives. Therefore:

**Keep the entire basalt streaming/cache/prefetch architecture unchanged. Swap the blob format
(GGUF q3k/q2k -> exl3 trellis+suh+svh+mul1) and the matmul kernels (mmq -> exl3 port).**

Integration shape per phase:
- decode verify windows (T<=8 rows/expert): exl3_gemv-style narrow kernel, grouped by expert
- prefill chunks (B=1024, m up to ~350 unique experts x variable rows): exl3_moe grouped GEMM —
  mirroring current k5 router + grouped-by-expert structure, with the same hit-first/DMA-overlap
  machinery reused wholesale
- dense/attention/head: exl3_gemm/gemv as per-shape winners

## 5. Work breakdown (sized honestly — the largest single project item)

1. **Pack conversion** — python tool: read exl3 safetensors shards, repack into .basalt pack layout
   (expert blob sections concatenated trellis+suh+svh+mul1 with per-expert index; dense/attn/head
   tensors in exl3 form; vision tower passthrough at 6bpw; MTP at 3bpw). No requantization —
   byte-transcode only. Days, not weeks.
2. **Kernel port** — the heavy item: exl3_dq + gemv + moe grouped GEMM adapted to basalt's stream
   model (no torch/ATen dependency; raw pointers + our streams). Start with decode path only
   (gemv narrow m<=8), validate numerics against torch reference on ONE expert matrix.
   Prefill batched path second. Cooperatives grid.sync needs care with our priority-stream setup.
3. **Numerical validation gate** — single-expert matrix dequant-matmul vs torch fp32 reference,
   then single-layer, then full-model KLD on the existing heldout harness. Target: match
   turboderp's 0.0194 within measurement noise.
4. **MTP + vision wiring** — drafter head is exl3 too; validate acceptance rates don't regress.
5. **Custom recipe upside (later)** — exllamav3's converter supports per-tensor rates; our
   expert-popularity data enables hot-experts-at-4bpw/cold-at-2.6bpw allocations no GGUF format
   can express. This is the long-term quality ceiling, after the baseline port lands.

## 6. Risks / open questions

- Trellis decode cost at batch — memory-bound decode hides it; prefill compute cost rises vs q3k
  MMQ (trellis viterbi lookups + hadamard) — measure; worst case prefill stays on a hybrid.
- CUDA cooperative launch interacts with our dual-priority-stream pacing — may need the non-coop
  kernel variants or restructure.
- The 2bpw path exists in-kernel — a 24-29 GiB tier becomes possible for 32GB-RAM machines
  (new market) at quality still comparable to the CURRENT 45.7 GB pack.
- Vision tower at 6bpw inside the same pack — the vision branch merge must land first.

## 7. Concrete port design (2026-12-17, post-conversion — implementation contract)

The conversion lane finished: `C:\DiskHold\nemochonk-exl3\nemochonk-exl3-experts.basalt` (42.05 GiB,
bit-exact validated; blob layout `nemochonk-exl3-nongated-v1` in exl3-work/convert/BLOB-LAYOUT.md).
Kernel-port design grounded in a full read of both kernel families:

**Architecture verdict**: the port is an *adaptation*, not authorship. deepseek41's production EXL3
kernels (`src/kernels/cuda/exl3_*.cuh`, ~2100 lines) are tensor-core trellis matmuls with the
pipeline in -> rows(gate+up) -> mid(swiglu) -> rows(down) -> out. NemoChonk's production expert
contract is `iq_moe_relu2_batch` (iq_kernels.cu): non-gated w1/w2, activation
`c = bf16(clamp*tanh(x/clamp)); h = max(c,0)^2` (clamp=16), router-weighted atomic accumulation
into expert_sum, batch of <= 10 experts per launch, input latent fp32 (never bf16-rounded).

**What reuses as-is**:
- `exl3_in_kernel` — launched with grid.x = ne/kHad so m=0 always: exactly the non-gated w1 input
  transform, and the compact xa[cap][ne] layout falls out. vec_off scalar uniform per blob.
- `exl3_rows` trellis matmuls — RowsArgs parameterized: w1 call n_mat=1 mat_off=0 n_in=768
  n_out=4096; w2 call n_mat=1 mat_off=0x120000 n_in=4096 n_out=768. Blob tile order is already
  the engine's native output-major (conversion wrote it so).
- split128/fwht128/mma machinery, mul1 codebook derivation (type 166 = 160+2*3, fixed K=3).

**New device code** (two small kernels + glue):
- `exl3_mid_relu2_kernel`: reads up rows gu[e*nf+i] (single-matrix layout); uv = fwht(up)*w1.svh[i]
  (vec[ne+i]); activation bf16-round(clamp*tanh(uv/clamp)) relu^2; transform fwht(h * w2.suh[i])
  (vec[ne+nf+i]) split into ha. Vector tail indexing fixed contiguous per-matrix: w1.suh[0,ne),
  w1.svh[ne,ne+nf), w2.suh[ne+nf,ne+2nf), w2.svh[ne+2nf,2ne+2nf).
- `exl3_out_accum_kernel`: out = fwht(dn[e*ne+i]) * w2.svh[i] (vec[ne+2nf+i]); atomicAdd
  (expert_sum+i, out*weight[e]) — no ent_dst indirection (single-token decode contract).
- tiny plan kernel writing grp_ptr/grp_start/n_groups into scratch (gated_mlp_plan_kernel precedent)
  — zero H2D copies.

**Host glue**: `exl3_moe_relu2_batch(batch, latent_f32, scratch, expert_sum, ne, nf, clamp, stream)`
mirroring iq_moe_relu2_batch, + scratch-bytes helper (~400 KB at cap 10).

**pack.cpp**: type 166 accepted in the expert layout table; blob bytes =
2*exl3_matrix_bytes(166,768,4096) + 19,712 fixed overhead = 2,379,008 exactly; the q3k2k/MXFP4 row
formulas are bypassed for the type-166 family. Meta `skeleton_gaps` validation expectations updated.

**Session wiring**: run_ffn branches on el.gu_type==166 (like use_k2_mxfp4) into the new batch path;
fp32 latent already exists; expert_sum zeroing already in launch_moe_router_and_latent.
NemoCpuMoePool::supports(166,166) stays false initially — CPU-hybrid auto-skips, streaming GPU path
handles everything (correctness first; AVX-512 non-gated CPU kernels are a follow-up — the in-tree
exl3 cpu kernels are gated-shaped).

**Staging**: (A) kernel variants + host glue compiling; (B) standalone numerics probe vs CPU
reference on real blob bytes (expert_ffn.cu probe pattern); (C) pack.cpp + session wiring,
end-to-end inference; (D) quality validation: KLD vs current pack target matching turboderp's
measured 0.0194, GSM8K/HumanEval re-eval. Multi-token grouped verify path (iq_moe_relu2_grouped
sibling) is a fast-follow — verify must not silently fall back to garbage; check dispatch.
