# SPEC-MOE-MTP — Mistral Large 5 latent MoE, packed-MXFP4 routed experts, MXFP8 numerics, and sequential MTP

Implementation contract for the MoE/MTP half of NemoChonk-Nano-95B-A7B (Mistral
Large 5, `Ministral-3`-family consolidated checkpoint). Companion specs:
`SPEC-GRAPH.md` (block topology, wide residual), `SPEC-DSA.md` (sparse
attention/indexer), `SPEC-GDP.md` (linear attention), `SPEC-MXFP4-REPACK.md`.

All citations are into `D:\nemochonk-work\vllm-fork` (Mistral's vLLM fork,
the reference implementation) unless noted. The FlashInfer kernel citations
are against flashinfer v0.7.6.post1, the version vLLM pins.

**Target platform for a new implementation: single RTX 5080 (SM120, 16 GiB),
BF16 streams, no tensor parallelism.** Where the reference only supports
SM100/SM103 (datacenter Blackwell), this spec says so explicitly and §18
derives the exact kernel requirements for a consumer implementation.

---

## 0. Reading guide and exactness vocabulary

This spec distinguishes four levels of exactness, because confusing them is
the most likely implementation bug source:

- **(E) exact/lossless** — bit-exact by construction (e.g. power-of-two
  scaling of values inside the fp8 dynamic range, MXFP4 dequantization).
- **(D) deterministic** — same inputs ⇒ same bits, but the algorithm itself
  is not unique (e.g. a fixed-order reduction); reproducing it requires the
  same reduction order, not just the same math.
- **(F) fp32-accumulated, order implementation-defined** — products are exact
  in fp32 but the accumulation order is kernel- and shape-dependent; bit-level
  reproduction across kernels is not expected. The reference itself does not
  produce identical bits across backends.
- **(X) nondeterministic** — the reference output depends on scheduling
  (atomics); even two runs of the reference can differ in the low bits.

Where this spec says "the contract" it means the mathematical function; where
bit-exactness is achievable it says (E) or (D) explicitly.

Rounding vocabulary: **RTNE** = round-to-nearest-ties-to-even. `cvt.rn` =
PTX RTNE convert. bf16/fp8 conversions in the reference are RTNE everywhere
unless noted.

---

## 1. Fixed constants and checkpoint facts

### 1.1 params.json → runtime config mapping (exact)

`vllm/transformers_utils/configs/mistral.py:500-647` (`_remap_mistral_large5_args`)
maps the checkpoint `params.json` to runtime fields. Verified values from
`D:\nemochonk-work\weights\params.json`:

| field | value | notes |
|---|---|---|
| `dim` (hidden size H) | 3072 | |
| `n_layers` | 72 | checkpoint sublayers, reorganized into 40 runtime blocks (SPEC-GRAPH) |
| `head_dim` | 256 | sparse-MQA attention |
| `hidden_dim` (dense FFN intermediate) | 12288 | |
| `n_heads` / `n_kv_heads` | 16 / 1 | MQA |
| `norm_eps` | 1e-5 | all RMSNorms unless noted |
| `vocab_size` | 262144 | |
| `tied_embeddings` | false | untied embedding/LM head |
| `rope_theta` | 10000.0 | **dead config — the model is NoPE everywhere** (`nope: "nope"`) |
| `hybrid_layer_pattern` | `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` | 72 sublayers; see SPEC-GRAPH for the block mapping |
| `ffn_type` | `squared_relu` | required; enforced |
| `squared_relu_tanh_clamp_scale` | 16.0 | → `activation_tanh_clamp_scale` (float) |
| `unemb_logits_in_fp32` | true | → `head_dtype = float32` |
| `layer_naming_convention` | `megatron` | required; enforced |

MoE block (`params.json.moe`, all consumed by the remap):

| field | value | runtime field |
|---|---|---|
| `num_experts` | 512 | `n_routed_experts` |
| `num_experts_per_tok` | 10 | `num_experts_per_tok` |
| `num_expert_groups` / `_per_tok` | 1 / 1 | `n_group` / `topk_group` — **no group routing** |
| `routed_scale` | 3.16 | `routed_scaling_factor` (float32) |
| `expert_hidden_dim` | 4096 | `moe_intermediate_size` |
| `num_shared_experts` | 1 | `n_shared_experts` |
| `expert_latent_dim` | 768 | `moe_latent_size` |
| `expert_latent_rms_norm` | true | required; enforced — latent output is RMS-normed before up-projection |
| `shortcut_moe_pos1` | true | required; enforced — the routed branch reads the pre-mixer stream state |
| `experts_fake_quant` | `mxfp4` | experts were QAT-trained in MXFP4; checkpoint ships them pre-packed |
| `renorm_strategy` | `NORMALIZED_SIGMOID` | ⇒ `scoring_func="sigmoid"`, `norm_topk_prob=True` |
| `use_load_balancing_bias` | true | router biases exist and are **not** updated at inference |
| `router_bias_space` | `score` | bias is added to `sigmoid(logit)`, not to the logit |
| `first_k_dense_replace` | 0 | informational; actual dense/MoE split comes from the layer pattern |
| `expert_parallel` / `expert_model_parallel` / `route_every_n` | 1 / 1 / 1 | no EP in the reference configuration |

Quantization block (`params.json.quantization`):

| field | value |
|---|---|
| `qscheme_weight` / `qscheme_act` | `BLOCK` / `BLOCK` (both required, enforced) |
| `qformat_weight` / `qformat_act` | `fp8_e4m3` / `fp8_e4m3` |
| `qdynamic_act` | true — activations quantized dynamically |
| `use_ue8m0_for_qscales` | true — scales stored/served as UE8M0 exponents |
| `block_size_out` / `block_size_in` | 1 / 32 — scale granularity 1×32 elements |
| `quantize_kv_a` | false |
| `quantize_attn_projections` | true — sparse-attention `wq/wk/wv/wo` are MXFP8 |
| `quantize_indexer_q_projection` | true — indexer `wq_b` is MXFP8 (see SPEC-DSA) |
| `converted.PackMxfp4RoutedExperts` | true — experts ship packed, no repack needed |

Wide residual (`params.json.residual.wide_residual`): `num_residuals=3`,
`wide_embedding=false`, `write_init_scale=0.01` (init only), `retention.init=0.999`,
`retention.max_forget=0.1` → `num_residual_streams=3`, `wide_residual_max_forget=0.1`.
Stream dtype for this checkpoint: BF16 (see SPEC-GRAPH §4).

MTP block (`params.json.mtp`): `n_layers=1`, `depth=3`,
`target_activation_layers="-1"`, `norm_strategy="megatron"`, `is_moe=true`,
`nope="nope"`, `shortcut_moe=true`, `dspark=null`, and a nested `dsa` block with
`topk=2048, n_heads=4, head_dim=128, fp8_indexer=true, fp8_kv_cache=false`,
`sharing=null`. Exact draft-config derivation in §14.5.

Validation rules enforced at load (hard errors, not warnings):
`moe.shortcut_moe_pos1` must be true, `moe.expert_latent_rms_norm` must be true,
`ffn_type` must be `squared_relu`, `nope` must be `"nope"`, GDP must have
`n_qk_heads == n_v_heads` with softplus decay and mamba2 output gate.
`index_share_for_mtp_iteration` is explicitly unsupported for ML5 and raises
(`mistral.py` mtp remap branch).

### 1.2 Checkpoint tensor inventory (MoE/MTP-relevant)

Per trunk MoE checkpoint sublayer `layers.N` (28 of them, at checkpoint sublayer
indices `{3,7,11,15,19,23,27,31,35,39·,43,47,51,55,59,63,67,71,...}` — see
SPEC-GRAPH §1 for the exact list; note MoE weights are consolidated at the
**mixer** sublayer index, not the FFN sublayer index):

| tensor | shape | dtype | quantized? |
|---|---|---|---|
| `layers.N.gate.weight` | [512, 3072] | BF16 | no — full precision router |
| `layers.N.router_biases` | [512] | F32 | — |
| `layers.N.routed_expert_down_proj.weight` | [768, 3072] | BF16 | **no — BF16 linear** |
| `layers.N.routed_expert_up_proj.weight` | [3072, 768] | BF16 | **no — BF16 linear** |
| `layers.N.routed_expert_norm.weight` | [768] | BF16 | — |
| `layers.N.experts.E.w1.weight` ×512 | [4096, 384] | U8 packed MXFP4 | see §7 |
| `layers.N.experts.E.w1.weight_scale` ×512 | [4096, 24] | U8 E8M0 | 768/32 = 24 scale cols |
| `layers.N.experts.E.w2.weight` ×512 | [768, 2048] | U8 packed MXFP4 | |
| `layers.N.experts.E.w2.weight_scale` ×512 | [768, 128] | U8 E8M0 | 4096/32 = 128 scale cols |
| `layers.N.shared_experts.w1.weight` | [4096, 3072] | BF16 | MXFP8 via qscale |
| `layers.N.shared_experts.w1.qscale_weight` | [4096, 96] | F32 | 3072/32 = 96 |
| `layers.N.shared_experts.w2.weight` | [3072, 4096] | BF16 | MXFP8 |
| `layers.N.shared_experts.w2.qscale_weight` | [3072, 128] | F32 | 4096/32 = 128 |
| `layers.N.shortcut_moe_reader.read_logit` | [3] | F32 | wide-residual read weights |
| plus the wide-residual `attention_connection.{write,read}_logit` /
  `ffn_connection.{write,read}_logit` triplets and mixer weights per SPEC-GRAPH | | | |

Geometry decode (non-gated FFN, MXFP4 pairs along K):

- W1: latent input K=768 → 768/2 = 384 packed bytes per row; output N=4096 rows.
  Scale columns = 768/32 = 24. Per-expert W1 bytes = 4096·384 + 4096·24 = 1,671,168.
- W2: intermediate input K=4096 → 2048 packed bytes per row; output N=768 rows.
  Scale columns = 4096/32 = 128. Per-expert W2 bytes = 768·2048 + 768·128 = 1,671,168.
- **Per-expert total = 3,342,336 B = 3.1875 MiB; per layer ×512 = 1.59375 GiB;
  28 trunk layers = 44.625 GiB; the MTP draft's experts add one more layer =
  46.21875 GiB total routed-expert bytes.**

Dense FFN layers (checkpoint blocks 0, 1 and the last two — SPEC-GRAPH):
`ffn.ffn.w1.weight` [12288, 3072] BF16 + `qscale_weight` [12288, 96] F32;
`ffn.ffn.w2.weight` [3072, 12288] BF16 + `qscale_weight` [3072, 384] F32.

MTP tensors (all prefixed `mtp_`, see §14.1 for the full table):
one sparse-attention+indexer sublayer, one full latent MoE identical in shape
to the trunk's, `mtp_linear.weight` [3072, 6144] BF16 with
`mtp_linear.qscale_weight` [3072, 192] F32 (6144/32 = 192 — **the MTP input
projection IS MXFP8-quantized**, unlike the latent projections),
`mtp_norm`, `mtp_norm_e`, `mtp_norm_h` [3072] BF16 each, plus
`shortcut_moe_reader.read_logit` [3]. **There are no `mtp` attention/ffn
wide-residual connection triplets** — consequences in §14.3.

### 1.3 Validated checkpoint numerics (empirical, this checkpoint)

Measured directly from the safetensors shards (validation script output,
2026-09; commands in Appendix B):

1. **All `qscale_weight` FP32 tensors are exact positive powers of two.**
   `layers.1.ffn.ffn.w1.qscale_weight`: 100.0000% of entries have zero mantissa
   bits, positive sign, exponent field ∈ [1, 254]; unbiased exponents in
   [−71, −10]. Same for shared-expert and attention qscales.
2. **The BF16 weights are NOT fp8-grid values.** Dividing the BF16 weight by
   its qscale gives values in range [−448, 448] whose per-block absmax lies in
   (224, 448], but only ~6% of values are exactly representable in fp8-e4m3;
   max deviation from the nearest fp8 value is 16.0 in scaled units (half the
   top-bin ulp — the signature of ordinary rounding error). **Consequence:
   the MXFP8 weight conversion at load time (§6) is lossy but deterministic,
   and the fp8 weights — not the BF16 masters — define reference serving
   numerics.** An engine keeping BF16 weights would be more accurate but would
   not bit-match the reference anywhere downstream of the first linear.
3. **MXFP4 expert tensors**: `w1.weight_scale` bytes ∈ [77, 122] (unbiased
   exponents −50..−5, concentrated at 2⁻⁷/2⁻⁶), `w2.weight_scale` bytes ∈
   [119, 122]. No zero scale bytes, no 255 (NaN) bytes anywhere. Nibble
   histogram is sign-symmetric (code c and c+8 equally frequent); codes 0 and 8
   (±0) together ≈ 9.6% of nibbles (the MXFP4 "deadzone"); code 1 (±0.5) most
   frequent; codes 7/15 (±6.0) ≈ 3.3%.
4. **Per-expert byte totals** match §1.2 exactly (3,342,336 B/expert).

---

## 2. Latent MoE block dataflow — the "shortcut MoE"

### 2.1 Exact ordered dataflow

For a runtime MoE block (trunk), the ordered compute is
(`model.py` `MistralLarge5Model` block loop; `moe.py:336-361, 431+`;
SPEC-GRAPH §2-§3):

```
s_in  = stream state at block entry            # [T, 3·3072] bf16, three streams

# 1. mixer input read (from PRE-block state)
x_mix   = wide_read(s_in, attention_connection)   # sigmoid-mixed + RMSNorm, §12

# 2. mixer (GDP or sparse MQA) — its output is WRITTEN back into the streams
s_mid   = wide_write(s_in, mixer_output, attention_connection)

# 3. MoE shortcut read — read-only, from the PRE-block state s_in
#    (same position as the mixer read; this is the "shortcut": the routed
#    branch bypasses the mixer update entirely)
x_sc    = wide_read(s_in, shortcut_moe_reader)    # RMSNorm-mixed bf16 [T, 3072]

# 4. FFN input read — from the POST-mixer state s_mid
x_ffn   = wide_read(s_mid, ffn_connection)        # bf16 [T, 3072]

# 5. shared expert path (consumes the POST-mixer input)
shared  = SharedExperts(x_ffn)                    # §10

# 6. routed path (consumes the PRE-mixer shortcut)
logits  = gate(x_sc)                              # fp32 [T, 512], §3.1
z       = routed_expert_down_proj(x_sc)           # bf16 [T, 768], §11
r       = RoutedExperts(z, logits)                # bf16 [T, 768], §9
r       = routed_expert_norm(r)                   # RMSNorm(768), bf16
routed  = routed_expert_up_proj(r)                # bf16 [T, 3072], §11

# 7. single wide write of the summed branches
s_out   = wide_write(s_mid, shared + routed, ffn_connection)
```

`shortcut_moe_reader` has only `read_logit` [3] — there is no shortcut write;
the read is a pure function of `s_in`. `shortcut_moe_pos1=true` fixes step 3 to
read the pre-mixer state (position-1 in Mistral's internal terminology).

TP note (not applicable to the target single-GPU build, but it shapes the
reference code): the routed-expert output is all-reduced before the latent
norm, and the norm+up-projection run on the reduced tensor; the overlap
machinery (`routed_moe_overlap.py:1-40`) additionally constrains the order of
the three all-reduces per block. None of this changes single-rank numerics.

### 2.2 Tensor shapes and dtypes per stage

| stage | shape | dtype |
|---|---|---|
| streams | [T, 9216] | bf16 |
| x_sc, x_ffn | [T, 3072] | bf16 |
| gate logits | [T, 512] | fp32 |
| z (latent) | [T, 768] | bf16 |
| z quantized (kernel input) | [T, 768] fp8-e4m3 + [T, 24] UE8M0 scales | §5 |
| expert output pre-norm | [T, 768] | bf16 |
| normed latent | [T, 768] | bf16 |
| shared out, routed out | [T, 3072] | bf16 |
| write contribution | [T, 3072] | bf16 (streams stay bf16) |

### 2.3 Weighted residual write interaction

The sum `shared + routed` is computed in bf16 (exactly: each branch produces a
bf16 tensor; the addition `shared + routed` is one bf16-rounded addition —
see `moe.py` forward epilogue) and handed to the wide-residual write, whose
own arithmetic (retention mixing in fp32, single rounding on store) is defined
in SPEC-GRAPH §4. The write is the ONLY point where the two branches combine.

---

## 3. Routing — sigmoid-bias top-k exact contract

### 3.1 Gate GEMM numerics

`gate` is a `GateLinear` (`fused_moe/router/gate_linear.py:26-51`) with
`force_fp32_compute=True` (`moe.py` router construction). Weight [512, 3072]
BF16, no bias. Input is the bf16 shortcut `x_sc` — the gate consumes the
**unquantized** bf16 tensor directly (it is excluded from MXFP8 entirely).

Contract: `logits = x_sc @ W_gate^T` with **fp32 accumulation of exact
bf16 products, output fp32** — level (F). Dispatch tiers for this shape
((3072, 512) is NOT in `FP32_SUPPORTED_SHAPES`, and the weight stays bf16):
- M ≤ 16: cuteDSL `ll_bf16_gemm` (SM90+; bf16 in, fp32 out)
- otherwise: cuBLAS bf16×bf16→fp32 (out_dtype epilogue)
- non-CUDA fallback: `F.linear` in bf16 with fp32 upcast — NOT used on the
  reference platform.

All CUDA tiers are fp32-accumulated; reduction order is implementation-defined.
Because routing decisions are comparisons, engines should reproduce this GEMM
as accurately as possible; exact bit-match is not guaranteed even across the
reference's own tiers, but tie-breaking (§3.2) makes the comparison outcome
robust except for genuinely near-tied scores.

### 3.2 Score computation, bias space, top-k selection, tie-breaking

Routing is `sigmoid_bias_routing` (`moe.py:154`), a custom routing function
plugged into the vLLM router. The Triton kernel `_sigmoid_bias_topk_kernel`
(`moe.py:52-151`) is the reference implementation for selection; a torch
composition computes the weights. Exact algorithm per token row:

```
logits : fp32 [512]              # gate output
bias   : fp32 [512]              # router_biases, loaded once, never updated at inference

# 1. scores and selection keys — bias in SCORE space (router_bias_space="score"):
s_i   = sigmoid(logit_i)              # fp32
key_i = s_i + bias_i                  # fp32 — the SELECTION key

# 2. NaN handling in keys: NaN keys are replaced by +inf before ordering
#    (inside the kernel; NaNs never occur in practice but the behavior is specified)

# 3. ordering: keys are converted to monotonic integers by IEEE bit
#    manipulation (fp32 bits of non-negative floats order like their bit
#    patterns; sign-bit handling flips negative values correctly):
#    ordered = bits(key) XOR (0x80000000 if sign positive-mask...) — standard
#    float-sort trick: bits ^ ((bits >> 31) ? 0xFFFFFFFF : 0x80000000)

# 4. packing: packed_key = (ordered << 32) | (BLOCK_E - 1 - column)
#    with BLOCK_E = 512 (next_pow2(512)). Sorting descending by packed_key
#    therefore breaks exact key ties toward the LOWER expert index
#    (larger BLOCK_E-1-column = smaller column index wins).

# 5. top-k: the 10 largest packed keys are extracted by iterative max
#    reduction (the kernel's sort network / iterative extraction);
#    expert ids decode as id = BLOCK_E - 1 - (packed & 0x7FFFFFFF)

# 6. weights: w_i = s_i for selected experts — sigmoid of the ORIGINAL logit,
#    NOT including the bias.

# 7. renormalization (norm_topk_prob=True, NORMALIZED_SIGMOID):
#    w'_i = w_i / Σ_selected w_j          — fp32 division, NO epsilon added
#    (denominator is a sum of 10 positive sigmoids; zero impossible in practice)

# 8. scaling: final_weight_i = w'_i · 3.16   (routed_scaling_factor, fp32)
```

Citations: kernel selection mechanics `moe.py:52-151`
(`packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)` at
line 78, id decode at lines 85/91); renorm/scale wiring `moe.py:154-200` and
the constructor contract `moe.py:336-361` (`renormalize=True` asserted at
line 167: "ML5 sigmoid routing always renormalizes top-k weights").

Output contract to the expert kernel: `topk_weights` fp32 [T, 10] (already
scaled by 3.16), `topk_ids` int32 [T, 10] in {0..511}. Slot order within the
10 is descending-key order.

### 3.3 What the bias does and does not do

- The bias affects ONLY selection (which experts), never the weight magnitude.
- It is static at inference: no aux-loss-free bias updates are performed
  during serving (the training-time load-balancing feedback loop is absent).
- `n_group=1`, `topk_group=1`: there is no group pre-selection stage at all —
  selection is a flat top-10 over all 512 experts.

### 3.4 Padding / CUDA-graph behavior

vLLM pads token batches for CUDA graphs; padded rows route through the same
math on garbage inputs. The padding mask (`get_moe_padding_mask`) produces
`topk_ids = -1` and `topk_weights = 0` for padded rows, so padded rows
contribute nothing to any output: the finalize either skips row −1
(deterministic unpermute masks `rows < 0` before loading) or adds weighted
zeros (atomic path — weight 0 ⇒ exact no-op). Consumer implementations must
replicate the −1/0 padding convention or guarantee padded outputs are never
read.

---

## 4. Clamped-ReLU² activation — the numerical variants

The activation everywhere in this model (dense FFN, shared expert, routed
experts) is the non-gated **clamped squared ReLU** with clamp scale L = 16.0:

```
act(x) = relu(L · tanh(x / L))²        computed in fp32 from x
```

Three production implementations exist, and they are NOT bit-identical:

**Variant T — Triton elementwise kernel** (`nvidia/mlp.py:17-56`), used for the
dense FFNs and the shared expert:
```
x_fp32  = fp32(bf16_input)                # input already rounded to bf16 once
clamped = 16.0 · tanh_libdevice(x_fp32 · (1/16.0))   # __nv_tanhf, correctly-rounded-ish
relu    = max(0.0, clamped)               # NaN-propagating
out     = bf16(relu · relu)               # ONE rounding, at the store
```
Key facts: input is the bf16 GEMM1 output; there is **no intermediate rounding
after the tanh clamp**; tanh is CUDA libdevice `tanhf` (not the fast sigmoid
composition). `1/16` and `16` are exact powers of two, so the scaling itself
is exact in fp32.

**Variant C — CuTe-DSL fused epilogue** (FlashInfer `moe_activation.py` /
`epilogue.py`), used inside the routed-expert pipeline on fp32 GEMM1
accumulators directly (no bf16 input rounding!):
```
t       = tanh_f32(x / 16)  where  tanh_f32(x) = 2·sigmoid_f32(2x) − 1
          sigmoid_f32(x) = rcp_approx(1 + exp(−x))   # fast approximation!
clamped = 16 · t; relu; square — all fp32
then    MXFP8 requantization of the result (§9.4) — NOT a bf16 store
```
`tanh_f32` via `rcp_approx` is a **fast approximation** (few-ulp error),
different from libdevice tanhf. Also note the input is the raw fp32
accumulator, so the routed-expert activation sees MORE input precision than
the dense/shared path.

**Variant R — torch reference** (`ir.ops`-level descriptions, and the
transformers reference): some references insert a bf16 rounding after the
tanh clamp. SPEC-GRAPH.md currently describes this rounding; treat that as
**superseded** by the production kernels above — neither production path
rounds after the clamp. (If a consumer engine targets the reference vLLM
outputs, variants T and C are the binding contracts.)

Consequence for implementers: the activation function shape is fixed, but the
exact bits depend on (a) input precision (bf16-rounded vs fp32 accumulator),
(b) tanh implementation, (c) output rounding target. §9.4 gives the exact
routed-expert epilogue; §10 the shared/dense one. The mathematical envelope:
`act(x) ∈ [0, 256]`, monotone non-decreasing, `act(x) ≈ x²` for |x| ≪ 16,
`act(x) → 256` as x → +∞, exactly 0 for x ≤ 0 modulo tanh sign.

---

## 5. MXFP8 dynamic activation quantization — exact algorithm

This is the single most reused numerics contract in the model: every MXFP8
linear input, every routed-expert input, and (inside the expert pipeline) the
intermediate activation all use it. Level: **(D) — deterministic and exactly
specified**; every correct implementation must produce identical bits.

### 5.1 Scalar algorithm (per 32-element block)

Source: fused wide-residual kernel `wide_residual.py` (mxfp8 quantize tile),
FlashInfer `mxfp8_quantize` (`fused_moe/cute_dsl/blackwell/utils.py`),
vLLM `_mxfp8_e4m3_quantize` (`quantization/utils/fp8_utils.py`).
All three implement the same algorithm:

```
Input: 32 bf16/fp32 values x[0..31] of one block (aligned along the last dim)

1. amax = max |x[i]|  in fp32. bf16 inputs are exact in fp32; the max is exact.

2. ue8m0 scale exponent selection — "round up to the next power of two of
   amax/448, in exponent space":
     - if amax == 0 (or negative input, impossible for amax): scale byte = 0
     - bit-exact formulation (float_to_ue8m0_fast / the wide-residual kernel):
         bits = ieee754_bits(amax / 448)      # fp32 division, RN
         exponent = (bits >> 23) & 0xFF
         mantissa = bits & 0x7FFFFF
         # round UP (ceil) in exponent space, with the subnormal exception:
         if mantissa != 0 and (exponent != 0 or mantissa > 0x400000):
             exponent += 1
         e8m0 = clamp(exponent, 0, 254)       # byte value; 254 max, no 255/NaN
   Equivalent: scale = 2^ceil(log2(amax/448)) with denormal-edge correction —
   do NOT implement it with floating-point log2; use the bit manipulation,
   the edge cases differ.
   Note: the scale byte is the BIASED exponent of the power-of-two scale:
   scale_value = 2^(e8m0 − 127). Since amax/448 ≤ 2^(e8m0-127) after rounding
   up, every scaled value satisfies |x/scale| ≤ 448: no overflow in step 4.

3. inverse scale construction (exact, bit-level):
     inv_bits = (254 − e8m0) << 23            # fp32 bits of 2^(127−e8m0)
     inv_scale = fp32(inv_bits)  if e8m0 != 0  else  0.0
   Multiplication by inv_scale is EXACT in fp32 for all non-subnormal results
   (power-of-two scaling).

4. quantization: q_i = fp8e4m3_rtne(clamp(x_i · inv_scale, −448, +448))
   The clamp is a no-op given step 2 except at exactly ±448 boundary cases.
   Conversion is RTNE, saturating (fp8e4m3fn has no inf; ±448 = ±S.1111.0 is
   the max finite).

5. outputs: fp8 bytes [32] + one UE8M0 scale byte per block.

Dequantization (exact): x̂_i = fp32(q_i) · 2^(e8m0−127) — exact in fp32
(fp8 values are exact in fp32; power-of-two multiply is exact within range).
```

Precision notes: quantization error ≤ half an fp8 ulp per element, scale
dependent. Zero blocks: scale byte 0, inverse scale 0, all quantized values
±0 — dequantizes to exact zero.

### 5.2 Scale layouts — two incompatible conventions in one model

This is a critical and easy-to-miss detail:

**(a) Swizzled 128×4 layout — for the ordinary MXFP8 LINEAR layers**
(dense FFN, shared expert, attention projections, MTP input projection).
Both the standalone `mxfp8_e4m3_quantize(..., is_sf_swizzled_layout=True)`
and the fused wide-residual read produce it. The physical scale tensor is a
flat byte buffer indexed by:

```
sf_offset(row, group) =
      (group % 4)                       # k4: scale column within 4-wide tile
    + (group // 4) * 512                # kt: 4-column scale tile
    + (row  % 32) * 16                  # row within 32-row atom
    + ((row % 128) // 32) * 4           # which 32-row atom within the 128-row tile
    + (row // 128) * 128 * (H // 32)    # 128-row tile stride
```

where `group ∈ [0, H/32)` is the scale column. This matches `swizzle_mxfp8_scale`
(`mxfp8_utils.py:16-37`) exactly — verify: `view(num_m_tiles, 4, 32,
num_k_tiles, 4).transpose(1, 3)` flattened gives the same offset arithmetic
(tile stride `num_k_tiles·512 = 128·(H/32)` when H/32 divisible by 4, true for
all ML5 hidden dims: 3072/32 = 96, 6144/32 = 192, 12288/32 = 384, 4096/32 = 128).
Rows are padded up to a multiple of 128 when the batch token count is smaller;
padding content is unspecified/must not be read.

**(b) Linear row-major layout — for the ROUTED-EXPERT inputs.**
`_mxfp8_e4m3_quantize` for the MoE runs with `is_scale_swizzled=False`
(`mxfp4_mxfp8_moe_quant_config` in `fused_moe/utils.py`); the FlashInfer
CuTe-DSL kernels consume scales as a flat `[num_tokens, K/32]` uint8 matrix,
row-major, no swizzle (passed as `.view(torch.uint8).reshape(num_tokens, -1)`,
`flashinfer_cutedsl_mxfp4_moe.py` apply). Padding rows: the scale tensor rows
are the true token rows, no 128-row padding requirement on the activation
scales (the WEIGHT scale atoms are separately padded — §8).

**Never mix the two layouts.** The expert pipeline reads linear scales; every
other linear reads swizzled scales.

### 5.3 Fusion into wide-residual reads

The fused wide-read kernel optionally emits the MXFP8 quantization of its
RMS-normed output in the same pass (`wide_residual.py` `_rms_norm_store` +
quantize tile), avoiding a re-read and a round-trip through bf16 in between —
wait, careful: the quantization input is the bf16-rounded norm output. The
fusion conditions, all required (`wide_residual.py`):

- the read has exactly one linear consumer whose kernel advertises
  `input_quant_key == kMxfp8Dynamic` (`quant_activation.py` contract);
- the RMSNorm weight dtype is bf16;
- the hidden size is divisible by 128 (3072 ✓);
- the consumer is not flagged `requires_unquantized_input`.

When any condition fails, the read emits plain bf16 and the consumer's kernel
quantizes internally with the same algorithm (same bits, just slower).
**Numerics are identical either way** — the fusion is a pure optimization.
For the MoE block specifically: `shared_experts.w1` input reads ARE
MXFP8-fused in production; `routed_expert_down_proj` is BF16-unquantized
(§1.2) so the shortcut read emits plain bf16; the router gate consumes bf16.
(For older checkpoints whose latent projections carried qscales, the fused
read would quantize the shortcut and the down-projection would consume MXFP8 —
`fp8_scales.py` documents that format drift. Not this checkpoint.)

---

## 6. MXFP8 weight conversion at load time

The checkpoint stores MXFP8-target weights as **BF16 masters + FP32 power-of-two
qscales**. Conversion happens once at load (`model.py:133-210`, called from the
weight loader around `model.py:950-1028`). Level: **(D) — deterministic, exactly
reproducible; lossy by design** (§1.3.2).

### 6.1 `mxfp8_scale_exponents` (model.py:133)

```
input:  fp32 qscale tensor [N, K/32], all entries exact powers of two (validated §1.3)
output: uint8 tensor [N, K/32] of biased exponents: byte = log2(scale) + 127
```

Implementation: extract the IEEE exponent field `(bits >> 23) & 0xFF` of each
fp32 scale and store as uint8. Because checkpoint scales are exact powers of
two with exponent field ∈ [1, 254], this is a lossless re-encoding — the byte
IS the fp32 exponent field. (E8M0 semantics: value = 2^(byte−127), byte 255 =
NaN which never occurs here.)

### 6.2 `quantize_weight_to_mxfp8` (model.py:152) — the lossy step

```
input:  bf16 weight W [N, K], fp32 qscale S [N, K/32] (power-of-two)
per output row n and 32-column block b:
    scaled = W[n, 32b : 32b+32] / S[n, b]        # fp32 division by power of two — EXACT
    q      = fp8e4m3_rtne(scaled)                # THE lossy rounding (RTNE, saturating)
    (scaled magnitudes never exceed 448 in this checkpoint — validated §1.3 —
     so no clamping ever fires)
output: fp8 e4m3 weight [N, K] uint8-container, paired with the exponent scales of §6.1
```

Dequantized serving weight: `Ŵ[n,k] = fp32(q[n,k]) · 2^(byte[n,k/32]−127)` —
the fp32 product is exact; the effective weight precision is the fp8 grid.
**All downstream numerics must use the converted weights, not the BF16
masters.** The conversion itself is exactly reproducible: division by a power
of two is exact in fp32, and the fp8 RTNE conversion is uniquely defined, so
any correct implementation produces byte-identical fp8 weights. (E)/(D).

### 6.3 Excluded modules — which linears stay BF16

`fp8_scales.py` (read fully; `_DELTA_NET_PROJECTIONS`, `_LATENT_PROJECTIONS`):
the loader scans safetensors headers once; any module family lacking
`qscale_weight` is appended to the ModelOpt exclusion list and stays an
ordinary BF16 linear. For this checkpoint:

- **BF16 (unquantized)**: all GDP/DeltaNet mixer projections; the wide-residual
  embeddings; `routed_expert_down_proj` and `routed_expert_up_proj` in every
  MoE block **including the MTP draft's**; router `gate`; embeddings and LM
  head (`output`); indexer `wk`/`weights_proj`; the elemental wide-residual
  logits.
- **MXFP8 (converted per §6.2)**: dense FFN `w1/w2`; shared-expert `w1/w2`;
  sparse-attention `wq/wk/wv/wo`; indexer `wq_b`; `mtp_linear` in the draft.
- **MXFP4-packed (pass-through, no conversion)**: routed experts `w1/w2` —
  `qscale_act`/`qscale_weight` keys are skipped for them at load since the
  packing is already the serving format.
- Exclusion is all-or-none per family: a partially scaled family is a hard
  error, not a silent fallback.

### 6.4 `dequantize_fp8_weight_to_bf16` (model.py:184)

Used when the user forces BF16 execution of a quantized family: exact inverse
of §6.2 — `W_bf16 = fp8_value · 2^exp` rounded once to bf16 — wait, more
precisely: the fp8 value times the power-of-two scale is exact in fp32, and
because fp8 values scaled by small powers of two fit in bf16 only when the
mantissa allows, the result is the RTNE-bf16 rounding of the exact product.
This path is NOT the reference serving configuration; it exists for the
`--quantization` escape hatch. Mentioned for completeness only.

### 6.5 Weight-scale atom alignment

After conversion, weight scales are stored as UE8M0 bytes `[N, K/32]` linear
row-major. Kernel-specific repacking (e.g. cuBLASLt `torch._scaled_mm` wants
the swizzled layout, b12x wants its own packing) happens per-backend in
`process_weights_after_loading` — a layout transformation only, no numerical
content change. The LINEAR-layout `[N, K/32]` byte matrix is the canonical
form an implementation should adopt internally.

---

## 7. MXFP4 checkpoint format — bit exact

Level: **(E) — the checkpoint bytes are the serving weights; dequantization is
exact.** Sources: `quantization/utils/mxfp4_utils.py:246-310`
(dequant reference), checkpoint validation in Appendix B.

### 7.1 Byte packing and E2M1 LUT

- Weights are uint8 tensors `[E, N, K/2]`; **each byte holds two consecutive
  elements along K: the even element in the LOW nibble, the odd element in the
  HIGH nibble** (`(raw & 0xF)` = even, `(raw >> 4)` = odd —
  `mxfp4_utils.py` `dequantize_mxfp4_e8m0` docstring and LUT indexing).
- Nibble values are fp4-e2m1 codes, sign in the high bit (bit 3 of the nibble):

```
code: 0    1    2    3    4    5    6    7
val:  0.0  0.5  1.0  1.5  2.0  3.0  4.0  6.0
code: 8    9    10   11   12   13   14   15
val:  -0.0 -0.5 -1.0 -1.5 -2.0 -3.0 -4.0 -6.0
```

(no inf/NaN encodings in e2m1; −0.0 is a distinct code and quantizes to exact
zero in all arithmetic).

### 7.2 E8M0 scales

- Scales are uint8 tensors `[E, N, K/32]`, linear row-major, no swizzle, no
  padding in the checkpoint.
- Byte semantics: scale value = 2^(byte − 127). Byte 0 = 2⁻¹²⁷ (a tiny but
  nonzero scale), byte 255 = NaN (never occurs — validated).
- One scale covers 32 consecutive elements along K, matching the nibble pairs:
  element k of row n is covered by scale column ⌊k/32⌋; the block alignment of
  the 2-per-byte packing means each 32-element scale block occupies exactly 16
  consecutive bytes.

### 7.3 Dequantization reference (exact)

```
lut = [0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6]  (fp32)
for each row n, block b (32 elements = 16 bytes), position j in 0..31:
    byte  = weight[n, b*16 + j//2]
    nib   = (byte & 0xF) if j even else (byte >> 4)
    value = lut[nib] * 2^(scale[n, b] - 127)      # fp32 multiply — EXACT
```

Both factors are exact in fp32 and the product of an e2m1 value (≤ 2 mantissa
bits) by a power of two is exact — the entire dequantization is lossless.
Any bitstream-faithful implementation reproduces it exactly. (E)

### 7.4 Online quantization reference (for the BF16 fallback path only)

When a backend cannot consume packed MXFP4, vLLM dequantizes and requantizes
to the backend format; when producing MXFP4 from BF16 masters (not needed for
this checkpoint), `_compute_quant_and_scale` (`mxfp4_utils.py:311-403`) is the
exact algorithm:

```
per 32-block, fp32 throughout:
1. amax; round amax to nearest power-of-two-ish grid: bits(amax) += 0x200000, mask &= 0x7F800000
   (RNE in log space per OCP MX "even" scale mode)
2. e8m0_unbiased = floor(log2(amax')) − 2, clamped to [−127, 127]  (−2 because e2m1 max exponent is 2)
3. scale byte = e8m0_unbiased + 127 (stored as the fp32 exponent of 2^e8m0: bits >> 23)
4. x' = x · 2^(−e8m0_unbiased)  (exact power-of-two scaling)
5. fp32 → e2m1 RTNE with sticky-bit denormal handling:
   - subnormals fold the implicit bit into the mantissa with sticky OR-reduction
   - rounding_bias = ((mantissa >> 22) & 1) + 0x1FFFFF; rounded = (mantissa + bias) >> 22
   - code = min((exponent << 1) + rounded, 0x7); sign bit 3
6. pack even nibble low, odd nibble high: byte = evens | (odds << 4)
```

Consumer engines do not need this unless they retrain/requantize; the
checkpoint is pre-packed.

---

