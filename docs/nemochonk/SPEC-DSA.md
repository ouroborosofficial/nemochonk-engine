# SPEC-DSA — Mistral Large 5 DSA sparse-attention kernel contract

The binding specification for implementing the Mistral Large 5 / NemoChonk
DSA lightning indexer and sparse-MQA attention kernels. It is written so a
kernel author does not need to read the vLLM reference implementation.

All paths below are relative to `D:\nemochonk-work\vllm-fork\vllm\` unless
noted. `N:` means `models\mistral\mistral_large5\nvidia\`.
`P:` is `D:\nemochonk-work\weights\params.json`; `M:` is the checkpoint tensor
manifest `D:\nemochonk-work\tools\manifest.json`. Citations are `file:line`.

This document specifies the reference implementation in this fork, including
places where checkpoint metadata and runtime behavior differ. Differences are
called **CORRECTION** or **CAUTION**, not silently smoothed over.

---

## 0. Scope, platform, and fixed model constants

### 0.1 What is in scope

This spec covers, end to end:

1. the per-layer DSA indexer input projections, normalization, quantization,
   key-cache write, scoring, and top-2048 selection;
2. the main sparse-MQA K/V cache formats and cache writes;
3. conversion of request-relative top-k positions to physical flat cache rows;
4. exact sparse-MQA online-softmax attention semantics for BF16 and FP8 KV;
5. the prefill-only workspace paths;
6. target/draft interaction under sequential MTP speculative decoding;
7. packed KV-cache organization insofar as it affects kernel addressing.

The GDP linear-attention layers, MoE, dense FFN, wide residuals, embeddings,
and vision tower are outside this spec except where they determine the input
tensor to a DSA layer. See `docs\SPEC-GRAPH.md` for those parts.

### 0.2 Platform facts that matter

- The reference `MISTRAL_SPARSE_MQA` attention backend accepts only CUDA
  compute-capability major 9 or 10 (`N/sparse_mqa.py:227-228`). It does not
  advertise support for the RTX 5080's SM120 family, even though the indexer
  DeepGEMM helpers do support SM120 (`platforms/cuda.py:751-757`) and the
  Triton attention source is not arch-specialized.
- On SM100 the backend optionally uses vLLM's FlashMLA sparse-MQA kernels;
  otherwise it uses the Triton kernels specified here
  (`N/sparse_mqa.py:143-166,471-490`). The Triton kernels are the semantic
  reference on SM90 and the fallback on SM100.
- The indexer's MQA-logits interface supports SM90, SM100-family, and
  SM120-family CUDA (`platforms/cuda.py:751-757`). Actual availability also
  requires `VLLM_USE_DEEP_GEMM`, an installed DeepGEMM, and an nvcc >= 12.9
  for its JIT (`utils/deep_gemm.py:166-192`). On SM120 the auto decode top-k
  falls back to the persistent kernel because the cooperative kernel is
  explicitly unavailable on SM11x/SM12x
  (`model_executor/layers/indexer_topk.py:200-204,325-342,477-504`).
- Numerical output need not be bitwise identical across SM90/SM100, Triton vs
  FlashMLA, or different top-k backends. The mathematical contract in this
  document is invariant; reduction order is implementation-specific unless a
  section says otherwise.

### 0.3 Fixed constants for this checkpoint

From `P:params.json`:

```
model hidden size H                = 3072
attention query heads              = 16
attention KV heads                 = 1
attention head dim D               = 256
attention softmax scale            = D^-0.5 = 1/16 = 0.0625
indexer heads IH                   = 4
indexer head dim ID                = 128
indexer top-k K                    = 2048
indexer LayerNorm epsilon          = 1e-6
indexer weights_scale              = ID^-0.5 * IH^-0.5 = 1/sqrt(512)
max positions                      = 1048576
positional encoding                = NONE (NoPE everywhere)
```

The attention scale is set in `N/sparse_mqa.py:754-757`; the indexer constants
in `N/indexer.py:585-625`. `rope_theta` is dead configuration: sparse MQA is
NoPE (`N/sparse_mqa.py:718-719`), the indexer has `rope_head_dim=0` in P and
applies no positions, and the MTP draft deletes `positions`
(`N/mtp.py:273-281`). Implement no rotary, YaRN, or position-dependent scaling.

### 0.4 Sparse layer numbering — checkpoint versus runtime

The checkpoint uses **sublayer** indices in `layers.N`. vLLM uses **block**
indices internally. The sparse-attention mixer positions are:

```
checkpoint sublayer positions: [5, 12, 21, 30, 39, 48, 57, 64]
runtime block indices:         [3, 7, 12, 17, 22, 27, 32, 36]
```

All eight runtime attention blocks have their own indexer; none shares an
indexer or index-K cache (`docs/SPEC-GRAPH.md` §2; parsing in
`transformers_utils/configs/mistral.py:598-634`). The MTP layer is runtime
block 40 because the target trunk has 40 fused blocks
(`N/mtp.py:319-322`), even though its checkpoint tensors are named
`mtp_layers.0.*`.

Do not confuse checkpoint `layers.5.attention...` with runtime
`model.layers.3.self_attn...`.

### 0.5 Established facts — verified / corrected

| Claim | Verdict | Detail |
|---|---|---|
| Indexer cache token row is `[128 key bytes \| 4 scale bytes]` interleaved | **CORRECTION: block-segmented 64-token kernel pages** — an 8192-byte token-major key plane followed by a 256-byte token-major scale plane. DeepGEMM's own docstring describes the interleaved form and is a documentation error | §3.1, §4.1 |
| Indexer has 8 heads padded to 32 (stale source docstring) | **CORRECTION: 4 real heads** padded to 32 with exact zeros; manifest and params are definitive | §4.5 |
| Indexer Q/K amax floors are the Python default `1e-10` | **CORRECTION: effectively 0.0** — the config remapper materializes absent fields with `or 0.0`; zero vectors yield scale zero and zero FP8 codes | §2.4 |
| MTP `dsa.fp8_kv_cache=false` gives the draft a BF16 cache | **NOT HONORED** — one global runtime cache dtype applies to target and draft; reference default is FP8 `fp8_ds_mla` for both | §6.0, §10.3 |
| KV cache dtype is what the checkpoint metadata implies | **CORRECTION** — runtime config verification rewrites `auto` to `fp8_ds_mla` whenever an indexer exists; checkpoint fields are metadata only | §6.0 |
| `rope_theta` and positional scaling apply somewhere in attention | **CORRECTION: dead config** — NoPE everywhere in text attention, indexer, and draft | §0.3 |
| Indexer kernel block ids are dense ordinals | **CORRECTION** — `id = manager_block * kernel_block_stride + subpage` with large gaps across manager blocks; the strided cache view uses the same units | §3.4 |
| Attention physical block stride is `page_tokens * C` | **CORRECTION** — packed BLHNC rows separate one layer's blocks by the whole packed row; use the layer view's `stride(0) // C` | §7.2 |
| The sparse attention kernel is causal | **CORRECTION: no implicit masking at all** — causality is entirely a contract on indexer-produced indices | §8.6 |
| Top-k output order and ties are stable across backends | **CORRECTION** — ordering is backend-dependent; attention must treat entries as a set | §5.2 |
| Indexer score is `relu(sum_h w_h * (q_h . k))` | **CORRECTION** — ReLU is per head before weighting: `sum_h w_h * relu(q_h . k)` | §2.5 |
| Indexer key scales are fp32 in cache | **CORRECTION: arch-dependent** — fp32 off SM100; four replicated UE8M0 exponent bytes on SM100 | §3.2 |
| Checkpoint BF16 projection weights are the runtime weights | **CORRECTION** — the runtime uses the MXFP8-dequantized effective matrices; raw BF16 differs by e4m3 rounding | §1.3 |
| Attention FP8 scale order is K-then-V grouped or V-first | **CORRECTION: exactly `[K0,K1,V0,V1]`** at byte offsets 512/516/520/524 | §6.2 |
| Sparse attention softmax uses a finite sentinel or fp32 probabilities | **CORRECTION** — no sentinel; invalid columns contribute exactly zero; probabilities are cast to BF16 before the V dot | §8.2 |

---

## 1. Checkpoint weights and effective matrices

### 1.1 Tensor inventory for every target sparse layer

For each checkpoint sublayer `L in {5,12,21,30,39,48,57,64}`, M contains
exactly these DSA-relevant tensors (verified for all eight layers):

```
layers.L.attention.wq.weight                    [4096, 3072] BF16
layers.L.attention.wq.qscale_weight             [4096,   96] F32
layers.L.attention.wk.weight                    [ 256, 3072] BF16
layers.L.attention.wk.qscale_weight             [ 256,   96] F32
layers.L.attention.wv.weight                    [ 256, 3072] BF16
layers.L.attention.wv.qscale_weight             [ 256,   96] F32
layers.L.attention.wo.weight                    [3072, 4096] BF16
layers.L.attention.wo.qscale_weight             [3072,  128] F32

layers.L.attention.indexer.q_input_norm.weight  [3072] BF16
layers.L.attention.indexer.q_input_norm.bias    [3072] BF16
layers.L.attention.indexer.wq_b.weight          [ 512, 3072] BF16
layers.L.attention.indexer.wq_b.qscale_weight   [ 512,   96] F32
layers.L.attention.indexer.wk.weight            [ 128, 3072] BF16
layers.L.attention.indexer.weights_proj.weight  [   4, 3072] BF16
layers.L.attention.indexer.k_norm.weight        [ 128] BF16
layers.L.attention.indexer.k_norm.bias          [ 128] BF16
```

The MTP checkpoint tensors `mtp_layers.0.attention.*` have exactly the same
shapes and dtypes. In addition MTP has `mtp_linear.weight [3072,6144]` with
`mtp_linear.qscale_weight [3072,192]`, `mtp_norm*.weight [3072]`, and MoE
weights not covered here.

### 1.2 Weight orientation and row order

All linear algebra in this document is row-major PyTorch convention:

```
y = x @ W.T      for x [T,in], W [out,in], y [T,out]
```

There are no biases in `wq`, `wk`, `wv`, `wo`, `wq_b`, indexer `wk`, or
`weights_proj`.

Output-row layout:

- `wq` rows are q elements in head-major order: row `256*h+d` belongs to
  attention head `h`, dimension `d` (`h=0..15`).
- `wk` and `wv` each produce the single KV head's 256 values.
- At runtime `wq|wk|wv` are packed in that order into one QKV projection
  (`N/model.py:1165-1191`, `N/mtp.py:405-417`) and then split as
  `[4096,256,256]` (`N/sparse_mqa.py:801-802`).
- indexer `wq_b` rows are indexer-head-major: row `128*h+d` belongs to
  indexer head `h`, dimension `d` (`h=0..3`). Its output `[T,512]` is viewed
  as `[T,4,128]` (`N/indexer.py:657-660`).
- indexer `wk` and `weights_proj` are packed at runtime as
  `[wk(128 rows); weights_proj(4 rows)]` in `wk_weights_proj`
  (`N/model.py:1183-1190`, `N/mtp.py:412-416`). Its output columns are
  `[k(0:128) | head_weights(128:132)]` (`N/indexer.py:661-662`).

### 1.3 MXFP8 quantization of projection weights — effective weights

The checkpoint stores BF16 projection weights plus positive power-of-two FP32
block scales. `qscale_weight` has shape `[out, in/32]`: one scale per output
row and per contiguous block of 32 input columns. Spot-checking the actual
checkpoint confirms positive exact powers of two; the loader also asserts this
in the CPU path (`N/model.py:133-149`).

For each block `(r,c)` the vLLM loader computes (`N/model.py:152-181`):

```
S[r,c]     = qscale_weight[r,c]                     # fp32, 2^e
QW[r,i]    = fp8_e4m3fn(clamp(W[r,i] / S[r,c], -448, 448))
scale_u8   = biased exponent e+127 stored as E8M0
```

where `c = floor(i/32)`. The original BF16 `W` is discarded. The matrix used
by the runtime is therefore the MXFP8-dequantized matrix

```
W_eff[r,i] = fp8_value(QW[r,i]) * S[r,c]
```

not the raw checkpoint BF16 `W`. Because e4m3 values and power-of-two scales
are exactly representable, `W_eff` may itself be materialized exactly in BF16
or FP32 for an engine that does not implement MXFP8 GEMM. Do not use the raw
BF16 tensor if bit-faithful behavior matters; it differs by the e4m3 rounding.

This conversion applies to attention `wq/wk/wv/wo` and indexer `wq_b` because
`P:quantization.quantize_attn_projections=true` and
`quantize_indexer_q_projection=true`. Indexer `wk` and `weights_proj` are
explicitly unquantized BF16 (`quant_config=None`, `N/indexer.py:616-623`).
Weight preparation and pairing are in `N/model.py:910-1028`.

Activations of the quantized projections are dynamically MXFP8-quantized by
the linear implementation. That GEMM machinery is outside the DSA kernel
contract; the contract below starts at the BF16 q/k/v/indexer tensors produced
by those projections. A bit-exact engine must reproduce that GEMM separately.

---

## 2. End-to-end decode-token dataflow

Let `T` be the number of model tokens in the step and let `x [T,3072]` be the
BF16 **normed mixer input** to one sparse-attention block. In the target trunk
this is the input-layernormed wide-residual read; it is passed separately as
`normed_hidden_states` so the indexer receives a plain BF16 tensor even when
the QKV projection consumes a pre-quantized activation object
(`N/model.py:476-530`, `N/sparse_mqa.py:796-810`). In MTP it is simply the
RMS-normed block input (`N/mtp.py:167-180`).

### 2.1 Main attention projection

```
qkv = QKVProj(input)                    [T,4608]
q   = qkv[:,    0:4096].view(T,16,256)  bf16
k   = qkv[:, 4096:4352].view(T,256)     bf16
v   = qkv[:, 4352:4608].view(T,256)     bf16
```

The output of attention is flattened to `[T,4096]` and projected by
`wo [3072,4096]` (`N/sparse_mqa.py:740-767,801-813`). Tensor parallelism can
shard heads; the shapes here are the full TP=1 checkpoint shapes.

### 2.2 Indexer projections

Using the same normed `x` (not positional, not rotary, not the output of
`q_input_norm` for the K/weights branch):

```
xq  = LayerNorm3072(x)                  biased, eps=1e-6
qI0 = (xq @ Wq_b_eff.T).view(T,4,128)   bf16

kw  = x @ [Wk; Wweights].T              [T,132] bf16
kI0 = kw[:, 0:128]                      [T,128]
a   = kw[:, 128:132]                    [T,4] raw per-head weights
```

This is exactly `N/indexer.py:657-662`. `LayerNorm` here is mean/variance
LayerNorm with weight **and bias**, not RMSNorm.

### 2.3 Indexer K normalization, quantization, cache insertion

For each token row independently:

```
mu   = mean_d(kI0[d])
var  = mean_d((kI0[d]-mu)^2)
kI1  = (kI0-mu) * rsqrt(var+1e-6) * k_norm.weight + k_norm.bias
kI1  = round_to_bf16(kI1)                  # deliberate
K8, sk = quantize_ue8m0_fp8_per_128(kI1)
write K8 and sk into this layer's indexer K cache at the token slot
```

The explicit fp32 compute and BF16 round before quantization are in
`N/indexer.py:326-345`; quantization and insertion in
`N/indexer.py:260-297,401-420`. Every sparse layer has its own K cache.

### 2.4 Indexer Q quantization and folded head weights

For each `(token t, real head h=0..3)` independently:

```
sq[t,h] = ceil_pow2(max(|qI0[t,h,:]|) / 448)
Q8[t,h] = fp8_e4m3fn(clamp(qI0[t,h] / sq[t,h], -448,448))
wfold[t,h] = a[t,h] * sq[t,h] * (1/sqrt(512))
```

Heads `h=4..31` are zero-padded in both `Q8` and `wfold`. `wfold` is fp32.
The per-head Q scale is **not passed separately** to the logits kernel; it is
folded into `wfold` exactly once (`N/indexer.py:140-159,169-238,664-683`).
This is valid because `sq` is positive:

```
relu((sq*Q8) . (sk*K8)) = sq*sk*relu(Q8 . K8)
```

For this checkpoint the Q and K amax floors are effectively **0.0**, not the
Python default `1e-10`: the config remapper materializes absent fields with
`or 0.0` (`transformers_utils/configs/mistral.py:610-615,916-921`). If amax is
zero the scale is zero and the implementation deliberately uses reciprocal
zero rather than infinity, yielding zero FP8 codes
(`N/indexer.py:92-105`).

### 2.5 Indexer scoring and top-k

For query token `t` at request position `p`, for every causal cached position
`j <= p`:

```
raw[h,j] = sum_d fp8(Q8[t,h,d]) * fp8(K8[j,d])       # FP8 codes as numeric values
score[t,j] = sk[j] * sum_h wfold[t,h] * relu(raw[h,j])
```

Equivalently, in dequantized values,

```
score[t,j] = weights_scale * sum_h a[t,h] * relu( qI_deq[t,h] . kI_deq[j] )
```

The ReLU is **per head before weighting**. Do not ReLU the weighted sum, do
not drop negative head weights, and do not apply another `1/sqrt(128)` unless
it is already included exactly as specified. The independent test reference is
`(q·k).relu() * weights` summed over heads
(`tests/models/kimi_k3/test_dsa_indexer_fused.py:551-553`).

The top-k unit writes up to 2048 request-relative positions into
`topk_indices_buffer[t,:2048]`, with `-1` in the tail. Indexer scoring happens
after the current token's indexer key has been inserted, so the current token
is eligible. Padded rows have effective length zero and remain all `-1`.

### 2.6 Main KV write and sparse attention

The generic `Attention` wrapper writes K/V to the main KV cache before invoking
the sparse attention implementation (`model_executor/layers/attention/attention.py:630-647`;
the backend declares `forward_includes_kv_cache_update=False`,
`N/sparse_mqa.py:176`). Thus the current token is physically present when its
top-k index selects it.

The top-k positions are still request-relative. They are converted to flat
physical rows, compacted to a valid prefix, and then attention computes ordinary
softmax attention over only those rows:

```
z[t,h,j] = 0.0625 * (q[t,h] . k_cache[j])
out[t,h] = sum_j softmax_j(z[t,h,j]) * v_cache[j]
```

There is no additional causal mask in the attention kernel. Causality is
entirely a contract on the indexer-produced indices.

---

## 3. Indexer K cache format and write kernel

### 3.1 Logical entry and kernel-page layout

For this checkpoint `dsa.fp8_indexer=true`; the logical indexer entry is 132
bytes per token (`128` FP8 key bytes + `4` scale bytes)
(`N/indexer.py:459-464`). The CUDA indexer backend requires exactly
**64 tokens per kernel page** (`models/kimi_k3/common/dsa_cache.py:126-131`).
Call this length `I=64`.

The physical layout inside one 64-token kernel page is **not** 132-byte
row-interleaved. It is block-segmented:

```
byte offset within one 64-token kernel page:

0                         8192 (=64*128)           8448 (=64*132)
|  keys, token-major       |  scales, token-major    |
|  token0 key 128B         |  token0 scale 4B        |
|  token1 key 128B         |  token1 scale 4B        |
|  ...                     |  ...                    |
```

For token offset `u` in physical kernel page `b`:

```
key byte d:   base(b) + u*128 + d          d=0..127, u=0..63
scale bytes:  base(b) + 8192 + u*4         4 bytes
```

where `base(b)` is the start of this indexer layer's physical 64-token kernel
page. This is exactly the fused writer (`N/indexer.py:283-296`) and is
independently asserted by the fused-cache test
(`tests/models/kimi_k3/test_dsa_indexer_fused.py:60-92`).

The tensor is nevertheless typed as a logical `[num_pages,64,132]` uint8
container. That shape supplies strides and capacity only; token row `u` of that
logical tensor is **not** the `[128 key bytes | 4 scale bytes]` record of token
`u`. In particular the 4 scale bytes are not at logical row offset 128. A
correct implementation must use the segmented offsets above.

If a longer manager block row holds `A` attention tokens, its indexer-layer
byte page is `A/64` consecutive independent 64-token subpages. Each subpage
has the same 8192-byte key plane followed by a 256-byte scale plane. See §7
for the packed-block strides.

### 3.2 Scale representation

Off SM100 (including SM90 and SM120) the four scale bytes are a little-endian
FP32 power-of-two `sk`.

On SM100-family GPUs only, the writer instead stores the UE8M0 exponent byte
 replicated into all four bytes:

```
packed_u32 = exponent_bits(sk) * 0x01010101
scale = 2^(any_byte - 127)
```

The branch is `mqa_logits_use_mx_scales()` (`utils/deep_gemm.py:695-705`),
the packing is `pack_ue8m0_x4` (`v1/attention/ops/common.py:157-162`), and
the writer passes a typed int32/float32 view (`N/indexer.py:392-416`).

### 3.3 Quantization formula

Input to quantization is the BF16-rounded normalized key `kI1` cast back to
fp32 (`N/indexer.py:340-345`):

```
amax = max_d |kI1[d]|          # floor is 0.0 for this checkpoint
x    = amax / 448
bits = bitcast_u32(x)
sk   = bitcast_f32((bits + 0x007fffff) & 0x7f800000)   # ceil power of two
qs   = 0 if sk == 0 else 1/sk
K8[d] = fp8_e4m3fn(clamp(kI1[d]*qs, -448,448))
```

This is `_ue8m0_scale_from_amax` plus `_fp8_quant_and_cache_write`
(`N/indexer.py:92-105,260-297`). On NVIDIA the FP8 type is e4m3fn (finite max
448); use round-to-nearest-even conversion after the explicit clamp.

### 3.4 Slot mapping and kernel-page block tables

The indexer is self-addressed: its metadata builder derives slots directly
from the indexer kernel block table rather than using the attention layer's
byte-packed manager slots (`models/kimi_k3/common/dsa_cache.py:63-104`).
For compression ratio 1 (ML5), token at request-relative position `p` of
request `r` maps to

```
slot = indexer_kernel_block_table[r, p // 64] * 64 + (p % 64)
```

and negative/PAD source slots remain `-1`
(`v1/attention/backends/mla/compressor_utils.py:34-105,186-229`).

`indexer_kernel_block_table` is not the sparse-attention manager block table.
Because the packed cache cannot be viewed as one contiguous 64-page array,
vLLM maps manager block id `b` and intra-manager subpage `j` to

```
indexer_kernel_block_id = b * kernel_block_stride + j
kernel_block_stride     = manager_block_byte_stride / 8448
```

and creates a strided kernel-page view whose page stride is 8448 bytes
(`v1/worker/utils.py:292-330,379-430`). Thus ids belonging to one manager
block are consecutive in `j`, but ids in different manager blocks can have
large gaps. Do not “correct” these ids to dense ordinals: the strided cache
view is indexed in the same units. In a custom implementation with contiguous
per-layer indexer pages, `kernel_block_stride` may simply equal the number of
subpages per manager block, making the ids dense.

The fused write launches one program per token, loads the slot, returns without
writing when `slot < 0`, masks slots beyond the actual metadata length, and
therefore safely tolerates CUDA-graph padding (`N/indexer.py:319-324,364-420`).
No other bytes of the cache page may be written.

### 3.5 Cache registration

`MistralIndexerCache` is a cache-only module registered in the static forward
context (`N/indexer.py:522-567`). Before binding, the worker maps the packed
manager-block tensor into 64-token kernel pages as described above
(`v1/worker/utils.py:390-430,470-483`); the module then squeezes the singleton
head dimension to `[num_kernel_pages,64,132]` (`N/indexer.py:544-546`). It uses
`SelfAddressedMLASpec`, so `uses_slot_mapping=False` and the custom fused
writer performs the insertion (`models/kimi_k3/common/dsa_cache.py:126-154`).

---

## 4. Indexer logits kernels — exact interface and math

### 4.1 Decode/paged form

The decode call in `sparse_attn_indexer` is
(`model_executor/layers/sparse_attn_indexer.py:1230-1247`):

```
fp8_fp4_paged_mqa_logits(
    q=(Q8 [B,next_n,32,128] fp8, q_scale=None),
    kv_cache=[num_kernel_pages,64,1,132] uint8,
    weights=wfold [B*next_n,32] fp32-or-bf16,
    context_lens=int32 [B,next_n] or [B,1],
    block_tables=int32 [B,max_indexer_kernel_blocks],
    schedule_metadata=...,
    max_model_len=decode_width,
    logits_dtype=fp32 or bf16,
    indices=optional row->request map,
)
```

DeepGEMM's documented tensor contract is in `utils/deep_gemm.py:846-909`; the
3D registered cache is unsqueezed into this 4D form immediately before decode
scoring (`model_executor/layers/sparse_attn_indexer.py:558-575,1101-1105`).
**CAUTION:** that docstring describes the cache as if each token row were
row-interleaved (`utils/deep_gemm.py:867-870`). The writer, unit tests, and
successful kernel behavior all use the segmented 64-token page of §3.1; treat
the prose there as a documentation error, not as a second layout.

Because ML5 folds `sq` into `wfold`, `q_scale` is `None`. On SM100 the adapter
synthesizes unit packed UE8M0 scales; off SM100 it leaves `None`
(`utils/deep_gemm.py:714-739`). Do not apply `sq` a second time.

For each flattened row `r`, request position `j` is valid only for
`0 <= j < context_len(r)`. Columns at and beyond the row end are not cleaned;
the top-k must enforce the end bound. Output shape is `[rows,decode_width]`;
`decode_width` is `max_model_len` without DCP
(`model_executor/layers/sparse_attn_indexer.py:1208-1214`).

### 4.2 Prefill/gathered form

The prefill call is
(`model_executor/layers/sparse_attn_indexer.py:1018-1033`):

```
fp8_fp4_mqa_logits(
    q=(Q8 [rows,32,128], None),
    kv=(k_quant [total_keys,128] fp8, k_scale [total_keys] fp32/int32),
    weights=wfold [rows,32],
    cu_seqlen_ks [rows],
    cu_seqlen_ke [rows],
    max_seqlen_k,
)
```

Keys are gathered contiguously by request into a chunk-local workspace; they
remain quantized. `cu_seqlen_ks[i]` is normally the request's base offset in
that concatenated workspace, and `cu_seqlen_ke[i]` is the causal end. Row `i`
covers `[ks_i,ke_i)`. Output column `c` corresponds to gathered key `ks_i+c`,
so a top-k index `c` is simultaneously relative to the request's context base
— exactly the request-relative position needed downstream. Tails after
`ke-ks` are garbage (`utils/deep_gemm.py:742-789`,
`model_executor/layers/sparse_attn_indexer.py:953-955`).

The metadata kernel sets `ks` to the request row start and `ke` to
`row_start + position + 1` for compress ratio 1
(`v1/attention/backends/mla/indexer.py:509-531`).

### 4.3 Scale placement in the logits math

Let raw FP8 dot be `R[h,j]`. Since one key scale `sk[j]` covers all 128 key
dimensions and positive scales commute with ReLU:

```
score[j] = sk[j] * sum_h wfold[h] * relu(R[h,j])
```

No attention softmax scale is present in the indexer. The only normalization
factor is `weights_scale=1/sqrt(512)`, already inside `wfold`.

### 4.4 Logits dtype and weight rounding

ML5 calls `_set_deepseek_indexer_logits_dtype` during config verification
(`model_executor/models/config.py:2121-2128`). That helper chooses
(`model_executor/models/config.py:74-84`):

```
SM100-family:  logits_dtype = bf16
otherwise:     logits_dtype = fp32
```

unless the user explicitly overrides `attention_config.indexer_logits_dtype`.
On SM100 `wfold` is cast to BF16 after the fp32 fold and the head reduction is
BF16; elsewhere it stays FP32 and reduction is FP32
(`utils/deep_gemm.py:695-705,714-739`). This affects exact top-k ties and
low-bit score rounding, but not the mathematical formula.

### 4.5 Head padding

`n_heads=4` is padded to 32 because DeepGEMM's MQA logits kernels support only
32 or 64 heads (`N/indexer.py:51-56,82-89,589-591`). Q values and folded
weights of padded heads are zero (`N/indexer.py:156-159`). They must contribute
exactly zero. The stale docstring saying "8 heads padded to 32" at
`N/indexer.py:570-571` is wrong for this checkpoint; the manifest and params
are definitive: 4 heads.

---

## 5. Top-k selection contract

### 5.1 Decode rows and speculative rows

The fundamental causal rule is per query token: a query at request-relative
position `p` has exclusive indexer-visible end `p+1`. In a verification step
whose request length after all `n` query tokens is `L`, the chronological rows
are `p_j = L-n+j`, hence

```
end[j] = max(0, L - n + j + 1)       j=0..n-1
```

For ordinary decode `n=1`, so `end=L`. With the checkpoint's depth-3 MTP,
target verification uses up to `next_n=1+num_speculative_tokens=4`; row `j`
cannot see later speculative positions.

There are two metadata representations of the same semantics:

1. **Native multi-token rows.** `context_lens` is `[B,n]`, row `(b,j)` already
   carries `end[j]`, and Q is rectangular `[B,n,32,128]`. When the rows are
   nonuniform, vLLM packs/unpacks Q and top-k with `pack_seq_triton` /
   `unpack_seq_triton`; padded slots are not semantically valid rows
   (`model_executor/layers/sparse_attn_indexer.py:1116-1198`).
2. **Flattened one-token rows.** Each query token becomes its own row with its
   own exact length `(L - query_len) + j + 1`, a copied block-table row, and
   `decode_len=1` (`v1/attention/backends/mla/indexer.py:1275-1344`). SM100
   uses a varlen/indexed form of this representation; SM120 uses flattened
   rows because `_supports_native_decode(4)` is false there
   (`v1/attention/backends/mla/indexer.py:935-993`).

The top-k helper uses per-row lengths directly whenever `seq_lens.numel()` is
the number of output rows; otherwise it expands `[B,1]` lengths with the
formula above (`model_executor/layers/indexer_topk.py:507-527`). Padding rows
have end 0 and must produce only `-1`. Metadata construction sizes the decode
path by the configured `next_n` (`v1/attention/backends/mla/indexer.py:1772-1796`).

### 5.2 Selection semantics

For each row independently:

```
candidates = positions 0 .. end-1
output first min(end,2048) selected positions, request-relative int32
fill the rest of the 2048-wide row with -1
```

Selection is by largest indexer score. It is a flat per-token top-k; there is
no block-level pruning, compression, KV pooling, or candidate mask in ML5.
The output order is not part of the cross-backend contract. The debug torch
path masks tails to `-inf` and calls `torch.topk`
(`model_executor/layers/indexer_topk.py:618-630`), but production radix,
cooperative, persistent, DeepSelect, and FlashInfer kernels may differ in tie
order and sometimes output ordering. Attention must treat the entries as a
set. If bitwise equality with one reference backend is required, reproduce
that backend's ordering as well; the floating-point attention reduction order
follows the order in the row.

Decode backend auto-selection is cooperative when legal, otherwise persistent,
otherwise per-row (`model_executor/layers/indexer_topk.py:325-342`). SM120
excludes cooperative, so persistent is the expected CUDA path there.

### 5.3 Prefill top-k

For prefill row `r` the valid range is `[row_start[r],row_end[r])` in the
gathered workspace. The output index is relative to `row_start[r]`, int32,
with `-1` fill (`model_executor/layers/indexer_topk.py:432-475`). For ML5's
normal causal prefill, `row_start` is the request base in the gathered buffer,
so the output is exactly the request-relative token position.

### 5.4 Buffer ownership and lifetime

The target model allocates one shared `[max_num_batched_tokens,2048]` int32
buffer (`N/model.py:711-719`). Every target sparse layer's indexer:

1. clears its rows to `-1` in the fused Q-quant kernel,
2. writes its own top-k,
3. immediately lets that layer's sparse attention consume it.

The next sparse layer overwrites the same buffer. Therefore an engine either
must preserve this strict layer ordering or give each layer its own buffer.
The MTP model allocates a separate buffer (`N/mtp.py:244-251`); target and
draft never share one.

The buffer clear is fused into Q quantization (`N/indexer.py:161-166,664-672`)
and deliberately skipped in the generic indexer op when the fused path is in
use (`model_executor/layers/sparse_attn_indexer.py:836-842`).

---

## 6. Main sparse-MQA KV cache formats and writes

### 6.0 Runtime cache-dtype selection

ML5 config verification changes an **unspecified/auto** target KV-cache dtype
to `fp8_ds_mla` whenever the text config has an indexer (`index_topk`); it
also initializes the cache block size to 64 when the user did not specify one,
before packed hybrid sizing
(`model_executor/models/config.py:2116-2131`). Thus the reference deployment
uses FP8 attention KV by default even though `cache_config.cache_dtype` began
as `auto`. To use BF16, explicitly pass `--kv-cache-dtype bfloat16` (or the
equivalent config); an explicit user value is not overwritten.

The checkpoint field `dsa.fp8_kv_cache` itself is metadata. It is copied onto
the HF config but is not the branch used by sparse attention; sparse attention
branches only on the resolved runtime `kv_cache_dtype`
(`N/sparse_mqa.py:471-490`). In particular, the draft checkpoint's
`mtp.dsa.fp8_kv_cache=false` does not by itself construct a separate BF16
draft cache in this reference path. Draft cache-dtype overrides are a general
speculative-config feature (`config/speculative.py:516-519,1966-1977`), and
the packed hybrid sizing logic assumes the same attention row width for target
and draft (`N/indexer.py:467-489`). Treat mixed target/draft attention cache
formats as outside the validated ML5 reference configuration.

### 6.1 BF16 cache format

With runtime `kv_cache_dtype="bfloat16"` on a BF16 model, each token is one
contiguous row of 512 BF16 elements (1024 bytes):

```
elements 0..255     K[d]
elements 256..511   V[d]
```

The runtime obtains K/V halves by splitting the row view and calls
`reshape_and_cache_flash` (`N/sparse_mqa.py:548-558`). This is an exact BF16
copy; there are no scales.

### 6.2 FP8 `fp8_ds_mla` row format — 528 bytes

With `kv_cache_dtype="fp8_ds_mla"` every token row is exactly 528 bytes
(`N/sparse_mqa_fp8_cache.py:3-18`):

```
byte range      meaning
0..127          K dimensions 0..127, e4m3fn
128..255        K dimensions 128..255, e4m3fn
256..383        V dimensions 0..127, e4m3fn
384..511        V dimensions 128..255, e4m3fn
512..515        fp32 scale sk0 for K dims 0..127
516..519        fp32 scale sk1 for K dims 128..255
520..523        fp32 scale sv0 for V dims 0..127
524..527        fp32 scale sv1 for V dims 128..255
```

Scale order is `[K0,K1,V0,V1]`, not K scales then all data or V-first. Rows
must be contiguous and the row base/stride 4-byte aligned
(`N/sparse_mqa_fp8_cache.py:82-88`,
`N/sparse_mqa_triton.py:782-790`).

### 6.3 FP8 write formula

For each of the four independent 128-element groups `(part,group)`:

```
x     = bf16 input group cast fp32
amax  = max(max|x|, 448*scale_floor)
raw   = amax/448
scale = ceil_power_of_two(raw) via
        bitcast_f32((bitcast_u32(raw)+0x7fffff) & 0x7f800000)
q     = fp8_e4m3fn(clamp(x/scale,-448,448))
```

`scale_floor` is read from `dsa_fp8_kv_cache_scale_floor`; this checkpoint does
not set it, so it is 0.0 (`N/sparse_mqa.py:500-503`,
`transformers_utils/configs/mistral.py:607-609`). The implementation passes
`448.0*scale_floor` as the amax floor (`N/sparse_mqa_fp8_cache.py:99-109`).
Negative slots are skipped (`N/sparse_mqa_fp8_cache.py:36-44`). One program
handles one token (`num_warps=1`); this affects performance only.

### 6.4 Cache write ordering

The main K/V write happens immediately before sparse attention inside the
`Attention` object, after the indexer has already run in the same layer forward
(`N/sparse_mqa.py:801-812`). CUDA stream ordering therefore guarantees:

1. indexer K of current token written;
2. indexer score/top-k sees it;
3. main K/V current row written;
4. sparse attention reads selected rows.

Do not reorder sparse attention before its KV write. Do not use stale top-k
from a previous layer.

---

## 7. Physical pages, flat rows, and packed hybrid blocks

### 7.1 Logical cache views: attention pages versus indexer pages

Use two distinct page lengths:

```
A = sparse-MQA manager/attention page length, in tokens
I = indexer kernel page length = 64 tokens
```

`A` is the KV-cache manager block length and, for ML5, is normally a multiple
of 64. The sparse-MQA backend supports any multiple-of-64 kernel block, so it
uses `A` directly rather than splitting it (`N/sparse_mqa.py:204-209`). The
indexer backend requires exactly 64-token kernel pages, so the indexer is a
separate strided kernel view even though both kinds of bytes live in the same
packed manager block (§3.4).

The sparse-MQA cache is exposed as

```
kv_cache [num_manager_blocks, 1, A, C]
kv_cache[:,0] -> [num_manager_blocks, A, C]
```

and the indexer cache after kernel-page mapping as

```
indexer_cache [num_kernel_pages, 64, 132] uint8
```

(`N/indexer.py:544-546`, `N/sparse_mqa.py:579-580`). `C` values for sparse MQA:

```
sparse MQA FP8:      528 uint8 bytes/token
sparse MQA BF16:     512 bf16 elements/token (1024 bytes)
indexer FP8:         132 uint8 bytes/token logical entry, block-segmented
```

### 7.2 Packed block-outermost layout (BLHNC) and sparse-MQA flat rows

ML5 normally uses block-outermost packing so one manager block row contains
the pages of attention layers, indexer layers, and GDP states. In that layout,
one layer's consecutive physical manager blocks are separated by the whole
packed row, not by that layer's own page size
(`v1/kv_cache_interface.py:745-764`).

For the sparse-MQA attention cache, the kernel must not assume physical block
stride equals `A*C`. It receives a strided layer view and computes

```
block_stride_rows = attention_layer_view.stride(0) // C
```

in units of flat token rows. `flat_kv_row_view` then constructs a strided
logical rows tensor and requires exact divisibility
(`v1/attention/backends/mla/sparse_utils.py:88-107`). Foreign bytes/pages in
the gaps are never indexed.

For a request-relative position `p`, the **sparse-attention** flat row is

```
block_id = p // A
off      = p % A
flat_row = attention_block_table[req,block_id] * block_stride_rows + off
```

The remap kernel implements exactly this and returns `-1` for negative indices
or out-of-range block-table columns
(`v1/attention/backends/mla/sparse_utils.py:199-232`). Its public comment still
shows the unpadded `* BLOCK_SIZE` formula, but the actual kernel multiplies by
`BLOCK_STRIDE_ROWS` at lines 218-219; the code is authoritative.

Do not use `A`, `attention_block_table`, or `block_stride_rows` for the indexer
cache. Indexer writing and paged scoring use the mapped 64-token kernel block
table and slot units of §3.4. This distinction is essential: the two caches in
one packed manager block deliberately have different page granularities.

### 7.3 Packed hybrid block-size calculation

`packed_hybrid_block_size` sizes one packed row so it can hold the GDP states
associated with the row's attention tokens (`N/indexer.py:492-519`):

```
row_bytes_per_token =
      num_sparse_attn_target * attention_bytes_per_token
    + num_target_indexers    * indexer_entry_bytes
    + draft_full_attn_layers * (attention_bytes_per_token + draft_indexer_entry_bytes)

states_per_row = ceil(num_gdp_layers / ceil(num_gdp_layers / num_sparse_attn_target))
block = alignment * ceil(states_per_row * state_bytes /
                         (alignment * row_bytes_per_token))
block = max(block, user_block_size rounded up to alignment)
```

For the Nano checkpoint in this weights tree at TP=1, FP8 attention KV, and
3 speculative tokens:

```
num_sparse_attn_target = 8
num_target_indexers    = 8
draft layers           = 1
attention bytes/token  = 528
indexer bytes/token    = 132
row_bytes/token        = 8*528 + 8*132 + (528+132) = 5940

GDP state bytes per layer state (num_spec=3):
  conv:      (3072 + 3*(3072+1536)) * (4-1+3) * 2 = 202752 bytes
  recurrent: 24*64*128 * 4                         = 786432 bytes
  total                                            = 989184 bytes

num_gdp=32 -> states_per_row=8
alignment=64
computed block = 64*ceil(8*989184/(64*5940)) = 1344 tokens
```

The GDP shape/dtype inputs are `N/gdp.py:867-908`: the convolution state is
BF16 for a BF16 model with `mamba_cache_dtype=auto`, the recurrent state is
FP32 by default, and the convolution length includes `num_spec` rollback
inputs. Treat 1344 as a concrete reference example, not a required cache
design for a new engine. If BF16 KV is selected, TP changes, speculative
decoding is disabled, or cache-dtype options change, the inputs and result
change.

The platform uses the packed result directly as the attention manager block
size `A` and skips mamba-page padding (`platforms/interface.py:1206-1241`).
Group-wide virtual splitting cannot split packed BLHNC tensors whose block
stride contains other layers (`v1/worker/utils.py:681-736`). That does **not**
mean the indexer runs at `A`: each backend may still receive its own strided
kernel-block view. The sparse-MQA backend accepts `A` because it is a multiple
of 64, while the exact-64 indexer backend maps the packed tensor into 64-token
pages as in §3.4 (`v1/worker/utils.py:292-330,390-430`).

### 7.4 Index remap, valid counts, and order

The remap output has the same `[T,2048]` shape. Valid entries are compacted to
the front and `valid_counts[T]` is the count. For ML5 `NUM_TOPK_TOKENS=2048`
is a power of two, so counting uses a single 2048-wide tile (`BLOCK_N=2048`,
`num_warps=8`) and the compaction is stable in input-column order
(`v1/attention/backends/mla/sparse_utils.py:234-259,529-550`). Tails are `-1`.

The attention kernel also independently masks negative and out-of-range row
indices, but `valid_counts` is the early-exit length. Passing a larger count
only wastes work; passing a smaller count drops selected tokens and is wrong.

---

## 8. Sparse-MQA attention kernel semantics

This section is the exact Triton reference. FlashMLA implementations are
permitted performance equivalents; any custom SM120 kernel should implement
this contract.

### 8.0 SM100 FlashMLA entry points

The SM100 build may use three external FlashMLA wrappers named
`flash_mla_sparse_mqa_fwd`, `flash_mla_sparse_mqa_fp8_fwd`, and
`sparse_mqa_fp8_gather_bf16` (`N/sparse_mqa.py:136-166`). Their source is not
vendored into the checkout before configuration; CMake fetches
`mickaelseznec/FlashMLA` commit `36bfb491238f26b89968803fcc32206b6b7cbe92`
and copies its `flash_mla_interface.py` into `vllm/third_party/flashmla`
(`../cmake/external_projects/flashmla.cmake:19-51`, relative to `vllm/`). At
that commit the relevant
signatures are:

```
flash_mla_sparse_mqa_fwd(q, kv, indices, sm_scale,
                         attn_sink=None, topk_length=None, out=None,
                         num_splits=None)
    q       [s_q,h_q,256] bf16, 1<=h_q<=128
    kv      [s_kv,1,512] bf16 rows [K|V]
    indices [s_q,1,topk] int32, topk positive multiple of 128
    returns (out [s_q,h_q,256] bf16, max_logits fp32, lse fp32)

flash_mla_sparse_mqa_fp8_fwd(...same...)
    kv      [s_kv,1,528] uint8 rows, row stride multiple of 16 bytes

sparse_mqa_fp8_gather_bf16(kv, rows, out=None)
    kv      [s_kv,1,528] uint8
    rows    [num_rows] int32
    out     [num_rows,1,512] bf16
```

Invalid attention indices are `-1` or `>=s_kv`. `topk_length` is the valid
prefix count, exactly the reference's `valid_counts`. ML5 passes no explicit
`num_splits` (`N/sparse_mqa.py:612-643`). These kernels are SM100-only; they
are not a portability requirement for SM120, but their interface confirms the
same row formats and natural-log outputs.

### 8.1 Inputs and outputs

```
q        [T,H,256] bf16, contiguous last dim; H=16 for ML5 (1..128 supported)
kv       [S,1,C]
         FP8: uint8 C=528; BF16: bf16 C=512
indices  [T,1,2048] int32 flat row indices, contiguous last dim
valid    [T] int32 number of valid prefix entries (optional but used by reference)
scale    0.0625
attn_sink None (unsupported)
out      [T,H,256] bf16
lse      [T,H] fp32, natural log
max_logits [T,H] fp32, natural-log-scaled maximum logit
```

Assertions and layout checks are in `N/sparse_mqa_triton.py:742-808`.
`indices` are physical flat rows after §7 conversion, not request positions.
All masked rows must not be read.

### 8.2 Online softmax in base 2

The kernel converts the scale once:

```
sm_scale_log2 = 0.0625 * log2(e)
```

For a tile of up to 64 selected rows (`BLOCK_N=64`):

```
rawlogit = dot(q,k)                    # fp32 accumulation
z2       = rawlogit * sm_scale_log2    # log2-domain scaled logit
m_new    = max(m_old, max_tile(z2))
if all logits so far are -inf: safe_m = 0 else safe_m = m_new
p        = exp2(z2 - safe_m) for valid entries, else 0
rescale  = exp2(m_old - safe_m)
denom    = denom*rescale + sum(p)
acc      = acc*rescale + dot(bf16(p), v)    # fp32 accumulator
```

The `-inf - -inf` NaN guard is explicit (`N/sparse_mqa_triton.py:39-58`).
There is no finite sentinel logit. Invalid columns contribute exactly zero.

Important BF16 numerics:

- q/k/v tile values are BF16 (FP8 values are exactly converted to BF16 in the
  FP8 kernel);
- `tl.dot` accumulates in fp32;
- `p` is cast to BF16 before the probability-times-V dot
  (`N/sparse_mqa_triton.py:108-119`);
- the output accumulator is fp32 and normalized once per split/final pass.

### 8.3 FP8 decomposition optimization

The FP8 kernel splits q and K/V into two 128-wide halves. For each row:

```
qk = (dot(q0,K8_0)*sk0 + dot(q1,K8_1)*sk1) * sm_scale_log2
```

The group scales are fp32 multipliers applied to the fp32 dot results, not to
every element before the dot (`N/sparse_mqa_triton.py:185-197`). Because each
scale is a power of two this is mathematically exact relative to dequantized
BF16 values.

For V:

```
acc0 += dot(bf16(p*sv0), V8_0)
acc1 += dot(bf16(p*sv1), V8_1)
```

with separate 128-wide accumulators (`N/sparse_mqa_triton.py:202-215`). Again
the power-of-two scale is folded into `p` before its BF16 cast. The design is
exact barring subnormal underflow in the cast; do not replace these power-of-
two scales with arbitrary fp32 scales and claim bitwise equivalence.

### 8.4 Final normalization, empty rows, LSE

After all valid entries:

```
if denom > 0:
    out = acc / denom
    lse = ln(denom) + max_logit_natural
    max_logits = max_logit_natural
else:
    out = 0
    lse = +inf
    max_logits = -inf
```

`lse` is natural-log domain. In the non-split kernel the stored conversion is
`(e_max + log2(e_sum)) * ln(2)` (`N/sparse_mqa_triton.py:277-300`). The `+inf`
empty-row LSE is deliberate: the DCP combiner treats it as zero weight
(`N/sparse_mqa.py:689-693`).

### 8.5 Split-K path and merge

For parallelism the selected-index prefix is divided into contiguous chunks.
With `S` splits:

```
split_len = ceil(valid_count / S)
split s covers [s*split_len, min((s+1)*split_len,valid_count))
```

Each split stores a **normalized** fp32 partial output `acc/denom`, plus its
natural-log LSE and max logit (`N/sparse_mqa_triton.py:342-391,560-582`).
Empty splits store zero output and `-inf` LSE/max.

The merge streams splits in order in natural-log domain:

```
M     = running max LSE
w_s   = exp(lse_s - safe_M)
acc   = acc*exp(M_old-safe_M) + w_s*normalized_out_s
denom = denom*exp(M_old-safe_M) + w_s
```

then normalizes once and emits final natural-log LSE
(`N/sparse_mqa_triton.py:585-671`). Since partial outputs are already
normalized, weighting by `exp(lse)` is required; do not merge unnormalized
and normalized partials together.

The split-count heuristic is occupancy-only and may be changed without
changing math. Reference logic (`N/sparse_mqa_triton.py:715-739`):

```
block_h = min(64, max(16, next_pow2(H)))       # 16 for ML5
baseline = T * ceil(H/block_h)
if topk_width <= 128: splits=1
max_useful = min(next_pow2(max(1,topk_width//128)),16)
while splits < max_useful and (
      baseline*splits < sm_count or
      (baseline*splits < 2*sm_count and topk_width//splits > 256)):
    splits *= 2
```

`topk_width` here is the array width 2048, not the per-row valid count.
Reference kernel constants: `BLOCK_N=64`, merge value tile 128, split
candidates up to 16, main kernels `num_stages=2`, 4 warps for `block_h<=32`
and 8 otherwise (`N/sparse_mqa_triton.py:28-36,812-856,889-984`).

### 8.6 No implicit masking

The kernel masks only invalid index entries (`-1` or outside `[0,S)`). It does
not know token positions and applies no causal, sliding-window, sink, ALiBi,
or softcap behavior. Those features are explicitly rejected at initialization
(`N/sparse_mqa.py:446-464`).

---

## 9. Prefill paths and their differences

### 9.1 Indexer prefill

During prefill all current-token indexer keys are written to the paged indexer
cache first, just as in decode. Then, chunk by chunk:

1. quantized keys and scales for the requests' whole causal contexts are
   gathered out of the paged cache into a contiguous workspace
   (`model_executor/layers/sparse_attn_indexer.py:911-924`);
2. dense/gathered MQA logits are computed for query rows of that chunk;
3. row-wise causal top-k writes request-relative positions directly into the
   shared top-k buffer.

Chunking exists only to bound temporary logits/workspace memory
(`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` logic in
`v1/attention/backends/mla/indexer.py:1650-1692`). It must not change the
selection set. A query at request position `p` scores exactly positions
`0..p` of its own request.

For long contexts the gathered workspace is large. Distinguish the two
workspaces:

- the main sparse-MQA BF16 workspace has `factor * max_model_len` rows
  (`N/sparse_mqa.py:129-133`);
- the indexer quantized-K gather workspace is sized to occupy approximately
  the same bytes as the sparse-MLA latent workspace. For ML5 (no MLA latent
  rank) its entry capacity is

```
max_model_len * floor(576*2 / 132) * factor
               = max_model_len * 8 * factor
```

(`N/indexer.py:59-79`; upstream comment and arithmetic at
`v1/attention/backends/mla/indexer.py:908-919`). `factor` defaults to 5 when
`max_model_len <= 256K`, otherwise 2 (`config/vllm.py:2183-2191`). Thus this
is a large memory reservation: at 1M context the default factor is 2, giving
16M 132-byte indexer entries (about 2.0 GiB) before allocator alignment.

On SM100 only, vLLM may replace the dense logits plus separate prefill top-k
with a single fused FP8 MQA+top-k kernel. This is a performance path, not a
semantic variant. Eligibility requires the default-enabled
`VLLM_USE_FUSED_MQA_TOPK`, no batch-invariant mode, no FP4 cache, full context
(no pure DCP shard merge), no candidate-block selection, padded query shape
`(32,128)`, and top-k in `{512,1024,2048}`
(`model_executor/kernels/attention/dsa/fused_mqa_topk.py:15-87`). A chunk uses
it only when its longest row is at least 64K keys for top-2048, total gathered
keys fit `2^20`, and the row/SM occupancy heuristic favors it
(`model_executor/kernels/attention/dsa/fused_mqa_topk.py:90-109`). Its output
contract is the same request-relative int32 set with `-1` tails, but ordering
and kth-score ties are not stable because exact candidates are finalized after
an atomic/scanned tournament (`model_executor/kernels/attention/dsa/fused_mqa_topk.py:148-184`).
SM120 does not use this path.

### 9.2 Main-attention direct-FP8 versus BF16-workspace routes

Prefill tokens in the main sparse attention take one of two mathematically
equivalent routes when the cache is FP8 and DCP is off:

- **direct FP8:** read 528-byte cache rows in the FP8 sparse-MQA kernel;
- **workspace:** dequantize each context row once into a BF16 `[K|V]`
  workspace and run the BF16 kernel.

The routing is a performance heuristic, not part of model semantics. vLLM
orders metadata so direct-FP8 tokens are the prefix `[0,num_fp8_tokens)` and
workspace tokens follow (`N/sparse_mqa.py:260-269`). Decodes always use direct
FP8. Short prefills of long contexts may also use direct FP8; the contiguous
split maximizes the heuristic saving `q_len*threshold - seq_len`
(`N/sparse_mqa.py:94-126,323-352`). Threshold: 256 rows/query on SM100; on
every other CUDA platform (including SM120) the fallback schedule measured on
Hopper applies: 160 rows/query for <=32 heads, scaled per 64-head tile above
that (`N/sparse_mqa.py:94-111`).

Workspace chunks group prefill requests whose total context rows fit the
reserved workspace (`N/sparse_mqa.py:354-405`). Workspace positions are
chunk-local: position `p` of request `r` is at `workspace_start[r]+p`.

### 9.3 FP8 gather/dequantization kernel

For each output workspace row `r` and physical cache row `idx=rows[r]`:

```
if idx invalid: write 512 bf16 zeros
else for group g=0..3:
    vals = fp8 bytes[group g] -> fp32
    scale = fp32 scale[g]
    out[g*128:(g+1)*128] = bf16(vals * scale)
```

This exact group ordering and zero-fill are in
`N/sparse_mqa_triton.py:674-712`. Input/output alignment and dtype contracts
are `N/sparse_mqa_triton.py:1036-1082`. Because scales are powers of two,
this dequantization is exact in normal range.

`_workspace_rows` computes the physical row for every context position using
the same block-table/stride formula as §7 (`N/sparse_mqa.py:696-711`).

### 9.4 Index remapping in workspace mode

For direct-FP8 tokens, remap positions to physical cache rows. For workspace
tokens, the remap instead outputs

```
workspace_start[request] + position
```

(`v1/attention/backends/mla/sparse_utils.py:221-232`). Thus the same sparse
attention kernel can treat
`kv` as either the physical cache row array or the contiguous BF16 workspace
without knowing which semantic space the indices came from. The first
`num_fp8_tokens` tokens and later workspace tokens use separate kernel calls
but share the already-computed index array (`N/sparse_mqa.py:619-643`).

BF16 caches never need this dequantization workspace; all prefill tokens use
the BF16 kernel directly over cache rows.

---

## 10. MTP and speculative-decoding interaction

### 10.1 Draft architecture relevant to DSA

`params.json` says `mtp.n_layers=1`, `mtp.depth=3`, `is_moe=true`,
`shortcut_moe=true`, and `norm_strategy="megatron"`. The generated draft HF
config intentionally sets `n_predict=1` because the single shared sequential
MTP module is invoked repeatedly by the outer speculative algorithm;
`mtp_depth=3` is metadata (`transformers_utils/configs/mistral.py:850-899`).

The draft has one full sparse-MQA block with its own indexer, constructed with
`has_indexer=True` unconditionally (`N/mtp.py:137-147`). Its weights are
independent of the target layer weights and are loaded from `mtp_layers.0.*`.
`index_share_for_mtp_iteration` is unsupported
(`transformers_utils/configs/mistral.py:639-645`).

Input path before the block (`N/mtp.py:270-297`):

```
emb = shared_target_embedding(input_ids)
hid = target final hidden state      # target_activation_layers="-1"
if megatron strategy:
    emb = RMSNorm_e(emb)
    hid = RMSNorm_h(hid)
x = [emb | hid] @ mtp_linear_eff.T   # [T,6144] -> [T,3072]
x, residual = sparse_mqa_moe_block(x)
x = final_RMSNorm(x,residual)
logits use target-shared lm_head
```

`positions` are deleted and unused (`N/mtp.py:273-281`). Embeddings and LM
head are shared from the target (`N/mtp.py:303-304,437-438`). Runtime draft
layer names start at block offset 40 (`N/mtp.py:319-322`).

### 10.2 Draft top-k buffer and caches

The draft allocates its own `[max_num_batched_tokens,2048]` int32 top-k buffer
(`N/mtp.py:244-251`) and its own indexer K cache and attention K/V cache. In
packed-block sizing, each draft full-attention layer contributes both an
attention row and a 132-byte indexer row per token
(`N/indexer.py:467-489`). Weight-name mapping and qkv/indexer packing are in
`N/mtp.py:52-80,405-417`.

### 10.3 CAUTION — MTP `fp8_kv_cache:false` is not honored as a per-layer dtype

The checkpoint says target `dsa.fp8_kv_cache=true` but MTP
`dsa.fp8_kv_cache=false`. In this vLLM fork that flag is **not consulted** for
runtime cache dtype:

- the config parser merely stores `dsa_fp8_kv_cache`
  (`transformers_utils/configs/mistral.py:605-609,927-931`);
- the only consumed sibling is `dsa_fp8_kv_cache_scale_floor`
  (`N/sparse_mqa.py:500-503`);
- ML5 verification defaults the single global `cache_config.cache_dtype` to
  `fp8_ds_mla` whenever `index_topk` exists and the user left it `auto`
  (`model_executor/models/config.py:2121-2128`);
- `Attention` reads only that global cache config
  (`model_executor/layers/attention/attention.py:304-308`);
- MTP passes the same `vllm_config.cache_config` into the same
  `MistralSparseMQAAttention` class (`N/mtp.py:141-147`, `N/sparse_mqa.py:732-790`);
- packed sizing likewise uses one `attn_page_size_1_token` for target and
  draft (`N/indexer.py:467-489`).

Therefore the reference default uses 528-byte FP8 rows for the draft as well
as the target. If the user explicitly selects BF16 KV, both target and draft
use BF16 rows. An independent engine must decide whether to reproduce the
reference runtime or the checkpoint's apparent per-model intent; do not silently
assume the draft is BF16 when comparing against vLLM outputs.

### 10.4 Target verification rows

When the target verifies speculative tokens, multiple query rows per request
can be processed as decode rows. The indexer decode metadata uses
`next_n = 1 + num_speculative_tokens` (`v1/attention/backends/mla/indexer.py:1772-1796`),
so depth-3 MTP has up to four rows/request. Their causal effective lengths are
staggered as in §5.1. Keys for all real tokens are inserted, but row `j` may
select only through its own position.

The sparse-MQA attention backend is initialized with speculation-capable decode
reordering (`N/sparse_mqa.py:290-297`). It does not need to know which row is
a draft position; it simply attends each token over the indices produced for
that row.

### 10.5 Draft decode metadata update

During draft autoregressive iterations there is one query token per request.
`update_draft_decode_metadata` rewrites the indexer decode metadata in-place:
block table rows are the request rows, decode lens are one, indices are the
row numbers, sequence lengths are copied (or compressed if applicable), and
paged-logits scheduling metadata is recomputed without a host sync
(`v1/attention/backends/mla/indexer.py:1944-1997`). An engine does not need
this exact metadata object, but it does need the same invariant: each draft
iteration writes the draft token's indexer key and selects top-k through the
token's own position before running draft sparse attention.

---

## 11. Distributed paths (for completeness; not needed for single-GPU SM120)

### 11.1 Tensor parallelism

Attention Q/O projections are tensor-parallel; the indexer projections are
replicated (`ReplicatedLinear` and TP-disabled merged linear,
`N/indexer.py:608-623`). The indexer scores complete heads on every rank.
Kernel contracts in this spec are per-rank shapes; TP=1 shapes are the full
checkpoint shapes.

### 11.2 Decode context parallelism (DCP)

Under DCP with world size `W` and interleave `I`, request position `p` is
owned by rank

```
owner(p) = (p // I) % W
local(p) = (p // (W*I))*I + (p % I)
```

The remap/filter kernel implements exactly this
(`v1/attention/backends/mla/sparse_utils.py:199-218`). The indexer first
computes local scores/top-k and
then merges them into a global top-k; sparse attention gathers query heads,
filters the global top-k to rows owned by the rank, attends locally, and
combines partial outputs with natural-log LSE (`N/sparse_mqa.py:21-25,646-693`).
Rows owning no selected token produce zero output and `+inf` LSE, which the
combiner interprets as zero weight.

The prefill BF16 workspace route is disabled under DCP because it reads whole
contexts (`N/sparse_mqa.py:320-322`). Prefill context parallelism is rejected
by sparse MQA (`N/sparse_mqa.py:452-455`).

A consumer single-GPU engine can omit DCP entirely.

---

## 12. Numerically delicate points — read before implementing

1. **No positional encoding anywhere in text attention.** Do not apply RoPE
   to q/k/indexer keys.
2. **Two independent scales.** Indexer `weights_scale=1/sqrt(512)` is part of
   selection scores. Attention `scale=1/16` is part of softmax. Never mix them.
3. **ReLU placement.** Indexer score uses `sum_h weight[h]*relu(q_h·k)`, not
   `relu(sum_h weight[h]*(q_h·k))`.
4. **Q scale folding.** FP8 indexer Q scales are folded into fp32 head weights
   exactly once. The logits call receives no real q_scale. Double application
   is a common silent bug.
5. **Indexer cache is block-segmented per 64-token kernel page.** Keys occupy
   the first 8192 bytes; the 256 scale bytes follow. It is not `[132-byte row]`
   interleaved, even though 132 is the logical bytes/token count.
6. **Scale representation is arch-dependent.** FP32 scale on SM90/SM120,
   four replicated UE8M0 exponent bytes on SM100. ML5 Q itself has no MX scale
   payload because of folding.
7. **K LayerNorm rounds to BF16 before quantization.** Keeping the normalized
   key in fp32 changes selected scores.
8. **Amax floors are zero in this checkpoint.** The Python defaults of `1e-10`
   are overridden to 0.0 by config transformation. Zero vectors produce scale
   zero and zero FP8 codes.
9. **All power-of-two scales round upward.** Use the exact bit operation or
   `2^ceil(log2(amax/448))` with correct edge behavior.
10. **Attention FP8 scale order is `[K0,K1,V0,V1]`.** Offsets 512,516,520,524.
11. **Sparse attention probabilities are cast to BF16 before the V dot.**
    Accumulation is fp32. A pure fp32 softmax+V implementation is more accurate
    than reference, not bit-identical.
12. **Split partial outputs are normalized before merging.** Merge with
    natural-log LSE weights.
13. **Empty attention rows return zero and LSE `+inf`**, not `-inf`.
14. **The sparse attention kernel is not causal.** Bad indexer indices are a
    correctness bug that attention cannot detect.
15. **Top-k entries are request-relative until remapped.** Never use them
    directly as physical cache rows.
16. **Packed block stride is not `page_tokens*C`.** Use the layer view's
    stride and integer row units; sparse attention uses manager page length `A`,
    while the indexer independently uses 64-token kernel pages.
17. **Top-k ordering/ties are backend-dependent.** Exact token outputs can
    legitimately differ at score ties; do not design validation that assumes
    a unique top-k order.
18. **Use effective MXFP8 weights, not raw BF16 projection weights** when
    reproducing vLLM numerics.
19. **Indexer input is the normed BF16 hidden state.** The key/weights GEMM
    consumes that same normed input directly, while Q first passes through a
    second biased LayerNorm (`q_input_norm`).
20. **MTP FP8-cache metadata is contradictory.** Reference behavior is global
    cache dtype, not per-layer `mtp.dsa.fp8_kv_cache`.

---

## 13. Minimal implementation pseudocode

### 13.1 One sparse layer, ordinary decode/prefill token batch

```
# inputs
x[T,3072] bf16                  # normed mixer input
positions/request ids/metadata  # only for causality and cache slots

# main qkv (effective MXFP8 weights)
qkv = linear_mxfp8_or_equivalent(x, Wqkv_eff)
q   = qkv[:,0:4096].view(T,16,256)
k   = qkv[:,4096:4352]
v   = qkv[:,4352:4608]

# indexer input transforms
xq    = layernorm_biased(x, q_input_norm.weight, q_input_norm.bias, 1e-6)
qI    = linear(xq, Wq_b_eff).view(T,4,128)
kw    = linear_bf16(x, concat_rows(Wk,Wweights))
kI    = kw[:,0:128]
a     = kw[:,128:132]

# insert indexer key for this token first
kN    = layernorm_biased(kI, k_norm.weight, k_norm.bias, 1e-6)
kN    = bf16_round(kN)
K8,sk = quant_fp8_pow2_per128(kN)
indexer_cache_write(K8,sk,slot)

# quantize Q and fold scale
for t,h in T x 4:
    sq = ceil_pow2(maxabs(qI[t,h])/448)
    Q8[t,h] = fp8(clamp(qI[t,h]/sq,+-448))
    wf[t,h] = a[t,h]*sq/sqrt(512)
pad Q8/wf to 32 heads with zeros
clear topk rows to -1

# score causal cache positions and select
score[t,j] = sk[j] * sum_h wf[t,h]*relu(dot(Q8[t,h],K8[j]))
topk[t,:] = top2048_positions(score[t,0:end[t]-1]), tail -1

# write main KV before attention
main_cache_write(k,v,slot)      # fp8 528-byte or bf16 rows

# remap request positions to rows and compact
rows, valid = remap(topk, block_table, token_to_req)

# sparse softmax attention
out[t,h] = softmax_over_valid_rows(0.0625*q[t,h]·Krow) @ Vrow
return out.reshape(T,4096) @ Wo_eff.T
```

### 13.2 Required causal end rule

```
# normal decode, one row/token:
end[t] = seq_len_of_its_request            # includes current token

# flattened speculative verification row j of n rows in one request:
end[t] = max(0, seq_len_after_all_rows - n + j + 1)

# prefill token at request position p:
end[t] = p + 1
```

---

## 14. KERNEL-REQUIREMENTS checklist

An implementing engine needs the following kernels or exact equivalents.
Performance may differ; semantics may not.

### 14.1 Indexer Q quantization / padding / clear

```
in:  qI [T,4,128] bf16 contiguous last dim
     a  [T,4] bf16/floatcastable
out: Q8 [T,32,128] fp8e4m3fn, zero-padded heads
     wf [T,32] fp32, zero-padded heads
side effect: topk[:T,:2048] = -1
```

Requirements: per-token/head amax; upward power-of-two scale; explicit clamp;
zero-scale safety; folding `a*sq/sqrt512` in fp32.

### 14.2 Indexer K LayerNorm + quantization + cache insert

```
in:  kI [T,128] bf16 contiguous rows
     norm weight/bias [128]
     slot_mapping [Tslots] int64/int32
out: block-segmented indexer cache
```

Requirements: fp32 mean/variance; eps `1e-6`; affine weight+bias; round to
BF16; per-128 upward pow2 FP8 quant; negative slots write nothing; scale in
arch-appropriate 4-byte format; no writes outside the token's own key/scale
slots.

### 14.3 Indexer dense/paged scoring

```
in:  Q8 [rows,32,128], wf [rows,32]
     paged cache or gathered quantized keys/scales
out: score rows in fp32 (or bf16 on SM100-compatible path)
```

Requirements: exact ReLU-before-weighting; one key scale per 128-dim token;
zero contribution of padded heads; no implicit causal extension beyond row end.
Output tails need not be zeroed, but top-k must never read them as candidates.

### 14.4 Decode and prefill top-k

```
in:  scores, per-row exclusive ends, width 2048 output
out: request-relative int32 positions, -1 tail
```

Requirements: independently correct per row; exact end clamp; no future
positions; all-negative or zero-length rows all `-1`; handles rows shorter and
longer than 2048.

### 14.5 Main FP8 KV write

```
in:  k,v [T,256] BF16, slots
out: 528-byte rows
```

Requirements: four independent 128-groups; row/scale byte layout exactly as
§6.2; upward pow2 scales; negative slots skipped; rows contiguous and scale
loads 4-byte aligned.

### 14.6 Index remap/compaction

```
in:  topk [T,2048] request-relative int32
     token_to_req [T], block_table [R,maxblocks]
out: flat row indices [T,2048], valid_counts [T]
```

Requirements: use the sparse-attention manager page token count `A` and its
physical `block_stride_rows` (never the indexer's 64-token page geometry);
negative/oob -> `-1`; valid entries compacted in order to prefix; workspace
prefill positions remap to workspace rows when that route is active.

### 14.7 Sparse-MQA attention BF16/FP8

```
in:  q [T,16,256] bf16
     rows [S,1,512 bf16] or [S,1,528 uint8]
     flat indices [T,1,2048], valid counts
out: [T,16,256] bf16
```

Requirements: scale exactly `0.0625`; online or mathematically equivalent
softmax; no sentinel-logit distortion; invalid rows never read; empty rows
zero; fp32 accumulation; BF16 probability-V product if matching reference
numerics; natural-log LSE if distributed combining is implemented.

### 14.8 Optional FP8 gather workspace kernel

Required only if implementing the reference prefill optimization. Exact
semantics in §9.3. Invalid row indices must emit zeros because workspace rows
may still be referenced defensively by masks.

### 14.9 MTP metadata support

Required for speculative decoding: staggered per-row top-k ends, draft token
cache insertion before scoring, separate draft top-k buffer/caches, and one-token
draft decode iteration. No shared indexer weights or caches with the target.

---

## 15. Acceptance tests for an implementation

1. **Indexer cache layout test.** Write random keys at scattered slots, read
   raw bytes, and verify key/scale offsets exactly as §3.1. This catches the
   common row-interleaving mistake.
2. **Q/K quantization test.** Compare scales against `2^ceil(log2(amax/448))`
   and dequantized FP8 values; include all-zero rows.
3. **Score formula test.** In fp32 reference math over dequantized Q/K,
   compare `sum_h a[h]*relu(q_h·k)/sqrt512` to kernel logits before top-k.
   Use negative and positive head weights.
4. **Causality test.** Construct batch rows for prefill positions and
   speculative verification; assert no output index is greater than the row's
   own request position.
5. **Top-k padding test.** Context lengths 0,1,2047,2048,2049: counts and `-1`
   tails must be exact.
6. **FP8 KV byte test.** Write known K/V values and inspect all 528 bytes,
   including scale order `[K0,K1,V0,V1]`.
7. **Sparse attention oracle.** For random small cases, dequantize rows to
   fp64, compute softmax exactly over the selected set, and compare within
   BF16 accumulation tolerance. Include duplicate indices and empty rows.
8. **No-causality-in-kernel test.** Feed a physically valid future row index
   manually: attention will attend it. This is expected; validate the indexer
   instead of “fixing” attention.
9. **Packed-stride test.** Use a backing allocation with foreign bytes between
   layer blocks and verify `block_stride_rows` addressing.
10. **MTP end-to-end test.** With depth 3, verify each verification row sees a
    strictly increasing causal frontier and each draft iteration sees its own
    newly written draft key.

---

## 16. Compact file map

```
N/sparse_mqa.py              backend, metadata, cache dispatch, layer module
N/sparse_mqa_fp8_cache.py    528-byte FP8 KV writer
N/sparse_mqa_triton.py       exact BF16/FP8 sparse attention + gather kernels
N/indexer.py                 ML5 indexer projections, quant/write, cache spec,
                             packed hybrid sizing
N/mtp.py                     sequential one-layer MTP draft wiring
N/model.py                   layer construction, shared target topk buffer,
                             weight conversion/packing
model_executor/layers/sparse_attn_indexer.py
                             generic indexer scoring orchestration
model_executor/layers/indexer_topk.py
                             top-k backend contracts and causal row-end math
v1/attention/backends/mla/indexer.py
                             indexer metadata, decode/spec rows, prefill chunks
v1/attention/backends/mla/sparse_utils.py
                             flat row views and topk index remap/filter
models/kimi_k3/common/dsa_cache.py
                             self-addressed indexer cache metadata/backend
utils/deep_gemm.py           MQA logits tensor contracts and arch-dependent scales
```

End of SPEC-DSA.
