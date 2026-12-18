# SPEC-GDP — Mistral Large 5 Gated DeltaProduct implementation contract

This is the binding specification for implementing the **Gated DeltaProduct (GDP)**
linear-attention mixer used by the Mistral Large 5 / NemoChonk checkpoint. It is
written for a CUDA-kernel author: the math, tensor layouts, state memory layouts,
dtype/rounding points, decode and prefill dataflow, and backend differences are all
specified here. A correct implementation should not need to read the reference
source, although every important claim is cited back to it.

The contract is for the checkpoint in `D:\nemochonk-work\weights`, running the
unquantized GDP path with BF16 activations and FP32 recurrent state. It does **not**
specify DSA sparse attention, MoE, wide-residual stream mixing, or the rest of the
model graph; those are in `SPEC-GRAPH.md`.

---

## Citation conventions

Unless a full path is written out, these aliases are used:

```
gdp.py           D:\nemochonk-work\vllm-fork\vllm\models\mistral\mistral_large5\nvidia\gdp.py
prep.py          D:\nemochonk-work\vllm-fork\vllm\models\mistral\mistral_large5\nvidia\gdp_decode_prep.py
logdecay.py      D:\nemochonk-work\vllm-fork\vllm\models\mistral\mistral_large5\nvidia\gdp_log_decay.py
model.py         D:\nemochonk-work\vllm-fork\vllm\models\mistral\mistral_large5\nvidia\model.py
fp8_scales.py    D:\nemochonk-work\vllm-fork\vllm\models\mistral\mistral_large5\nvidia\fp8_scales.py
weight_loader.py D:\nemochonk-work\vllm-fork\vllm\model_executor\model_loader\weight_utils.py
model_utils.py   D:\nemochonk-work\vllm-fork\vllm\model_executor\utils.py
mistral_cfg.py   D:\nemochonk-work\vllm-fork\vllm\transformers_utils\configs\mistral.py
conv.py          D:\nemochonk-work\vllm-fork\vllm\model_executor\layers\mamba\ops\causal_conv1d.py
layernorm.py     D:\nemochonk-work\vllm-fork\vllm\model_executor\layers\layernorm.py
layernorm_guard.py D:\nemochonk-work\vllm-fork\vllm\third_party\flash_linear_attention\ops\layernorm_guard.py
mamba_utils.py   D:\nemochonk-work\vllm-fork\vllm\model_executor\layers\mamba\mamba_utils.py
attn_utils.py    D:\nemochonk-work\vllm-fork\vllm\v1\attention\backends\utils.py
gdn_attn.py      D:\nemochonk-work\vllm-fork\vllm\v1\attention\backends\gdn_attn.py
fla_rec.py       D:\nemochonk-work\vllm-fork\vllm\third_party\flash_linear_attention\ops\fused_recurrent.py
fla_chunk.py     D:\nemochonk-work\vllm-fork\vllm\third_party\flash_linear_attention\ops\chunk.py
fla_chunk_h.py   D:\nemochonk-work\vllm-fork\vllm\third_party\flash_linear_attention\ops\chunk_delta_h.py
fla_o.py         D:\nemochonk-work\vllm-fork\vllm\third_party\flash_linear_attention\ops\chunk_o.py
fla_l2.py        D:\nemochonk-work\vllm-fork\vllm\third_party\flash_linear_attention\ops\l2norm.py
fla_utils.py     D:\nemochonk-work\vllm-fork\vllm\third_party\flash_linear_attention\ops\utils.py
gdp_recur.py     D:\nemochonk-work\vllm-fork\vllm\models\nemotron_shortcut\nvidia\gdp_recur.py
test_gdp.py      D:\nemochonk-work\vllm-fork\tests\models\nemotron_shortcut\test_gdp_kernels.py
layer_pattern.py D:\nemochonk-work\vllm-fork\vllm\models\mistral\common\layer_pattern.py
P                D:\nemochonk-work\weights\params.json
M                D:\nemochonk-work\tools\manifest.json
```

`M` is a machine-generated one-line JSON object, so its citations are by exact key
rather than line number. `P` is ordinary line-oriented JSON.

Notation:

```
B       number of flattened tokens in one decode step / kernel batch
T       number of flattened tokens in a prefill batch
Hid     hidden size = 3072
H       number of GDP q/k and value heads = 24
R       num_householder = 3
K       key/query head width = 128
V       value head width = 64
C       causal-conv width = 4
Nspec   number of speculative tokens configured for the runtime (0 for plain decode)
Nslot   number of recurrent/convolution state slots in the cache pool
h       head index, 0 <= h < 24
r       Householder/update index, 0 <= r < 3
d       key coordinate, 0 <= d < 128
e       value coordinate / state row, 0 <= e < 64
```

Matrix notation is row-major. A checkpoint linear weight `W` with shape
`[out, in]` computes `y = x @ W.T`. The projections and convolution have no bias
terms; `decay.dt_bias` is a per-head gate parameter added before softplus, not a
linear-projection bias.

Unless explicitly described as backend-dependent, `bf16(x)` in this document means
conversion to BF16 by round-to-nearest-even, never truncation or stochastic rounding.
The CUDA drop-in implements that conversion bit-for-bit at `gdp_recur.py:61-65`.
BF16-to-FP32 conversion is exact (the drop-in's bit-shift view is at
`gdp_recur.py:59-60`).

---

# 0. Established facts — verified and corrected

| Claim / fact | Verdict | Evidence |
|---|---|---|
| `n_qk_heads = n_v_heads = 24`, `qk_head_dim=128`, `v_head_dim=64`, `conv_kernel_size=4`, `num_householder=3` | **CONFIRMED** | `P:105-117`; translated into `linear_*` config fields at `mistral_cfg.py:565-572`. The config translator explicitly requires equal q/k and value head counts, `output_gate='mamba2'`, and softplus decay (`mistral_cfg.py:551-564`). |
| Decay activation is softplus | **CONFIRMED** | `P:112-114`; constructor/config path above. |
| Decay lower bound | **CORRECTION: `null` for this checkpoint — no clamping is applied** | `P:112-115`. The optional clamp exists in code but is conditional on a non-`None` lower bound (`gdp.py:672-681`); the fused bounded helper shows the exact softplus threshold (`logdecay.py:31-35`). Do not hard-code a `-20` clamp for this checkpoint. |
| `o_norm.weight` | **CORRECTION/DETAIL: length 1536, not length 64** | key `layers.0.attention.o_norm.weight` in `M`, shape `[1536]`; constructor uses `RMSNormGated(output_dim, group_size=64)` (`gdp.py:792-798`). This means 24 independent groups of 64 channels, each with its own slice of the 1536 weights — not one shared 64-vector reused across heads. |
| GDP projections are not FP8-quantized in this checkpoint | **CONFIRMED** | layer-0 `attention.wq/wk/wv/wo_gate/wo` keys in `M` are BF16 and have no paired `qscale` keys. vLLM explicitly treats ML5 DeltaNet mixers without exported FP8 scales as BF16 modules (`fp8_scales.py:3-9`, exclusion logic `fp8_scales.py:159-170`). `w_decay_beta` and conv weights are also explicitly unquantized in the constructor (`gdp.py:739-748`, `gdp.py:777-785`). |
| A_log and dt_bias in memory | **BF16 in checkpoint, FP32 at runtime** | both keys are `[24]` BF16 in `M`; runtime parameters are allocated FP32 (`gdp.py:786-791`). The loader copies checkpoint values into those parameters (`weight_loader.py:1602-1617`) with `copy_` semantics (`model_utils.py:103-110`), so BF16 values are value-preservingly represented in FP32. Implementations should use those FP32 values, not reinterpret the BF16 bits. |
| Positional encoding | **NONE in GDP** | positions are deliberately discarded (`gdp.py:1532-1535`). No RoPE/NoPE scaling or position-dependent term enters this layer. |
| q/k/v/beta flat checkpoint layout | **HEAD-OUTER, HOUSEHOLDER-INNER** | `_split_qkv` and `_beta_logits` (`gdp.py:938-964`, `gdp.py:961-964`). This is a major layout trap; see §1.3. |
| Recurrent state orientation | **`[head, value_dim, key_dim] = [24,64,128]`** | `state_shape` (`gdp.py:867-888`). Key dimension is innermost. |
| Recurrent state dtype | **FP32 by default** | `state_dtype` says recurrent state is FP32 unless cache config explicitly overrides it (`gdp.py:890-902`). The intended NemoChonk/ML5 path uses FP32. |
| Convolution state dtype/content | **cache/model dtype (BF16), raw pre-convolution inputs** | `state_dtype` (`gdp.py:890-902`); decode update stores the new raw input before computing SiLU conv output (`conv.py:858-1116`). |

Layer-0 checkpoint keys verified from `M` (all BF16):

```
layers.0.attention.wq.weight              [3072, 3072]
layers.0.attention.wk.weight              [9216, 3072]
layers.0.attention.wv.weight              [4608, 3072]
layers.0.attention.wo_gate.weight         [1536, 3072]
layers.0.attention.w_decay.weight         [24,   3072]
layers.0.attention.w_beta.weight          [72,   3072]
layers.0.attention.q_conv1d.weight        [3072, 4]
layers.0.attention.k_conv1d.weight        [9216, 4]
layers.0.attention.v_conv1d.weight        [4608, 4]
layers.0.attention.decay.A_log            [24]
layers.0.attention.decay.dt_bias          [24]
layers.0.attention.o_norm.weight          [1536]
layers.0.attention.wo.weight              [3072, 1536]
layers.0.attention_norm.weight            [3072]
```

`attention_norm.weight` belongs to the enclosing model graph, not the GDP mixer
proper; this contract takes the already-normalized mixer input `x` as its input.

The raw consolidated checkpoint numbers sublayers, not post-merge decoder blocks.
The zero-based positions of the 32 `M` characters in the 72-character hybrid pattern
are the GDP sublayers:

```
[0, 2, 4, 7, 9, 11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34,
 36, 38, 41, 43, 45, 47, 50, 52, 54, 56, 59, 61, 63, 66, 68, 70]
```

That pattern detail matters for weight enumeration but not for this per-layer
contract; the grammar is in `layer_pattern.py:9-41` and the config remap in
`mistral_cfg.py:536-545`.

---

# 1. Dimensions, tensors, and exact flat layouts

## 1.1 Dimensions

For this checkpoint (`P:105-117`, constructor `gdp.py:693-727`):

```
Hid        = 3072
H          = 24
R          = 3
K          = 128
V          = 64
C          = 4

q_dim      = H * K         = 24*128      = 3072
k_dim      = H * R * K     = 24*3*128    = 9216
v_dim      = H * R * V     = 24*3*64     = 4608
output_dim = H * V         = 24*64       = 1536

mixed_qkv_dim = q_dim + k_dim + v_dim
              = 3072 + 9216 + 4608
              = 16896

wqkv_gate output width = mixed_qkv_dim + output_dim
                       = 16896 + 1536 = 18432

decay/beta output width = H + H*R = 24 + 72 = 96
```

These formulas are exactly the constructor definitions at `gdp.py:723-727`.
`output_dim` is the input width of the final output projection (`gdp.py:767-775`).

## 1.2 Weight packing order used by the vLLM loader

The checkpoint stores separate tensors. The vLLM loader packs them as follows
(`model.py:1165-1178`):

```
wqkv_gate rows     = concat rows of [wq, wk, wv, wo_gate]       # exactly q,k,v,gate order
w_decay_beta rows  = concat rows of [w_decay, w_beta]           # decay first, beta second
conv1d rows        = concat rows of [q_conv1d, k_conv1d, v_conv1d]
```

Linear weights use the usual dense row-major `[out,in]` layout in the target path:
output row major, input coordinate innermost, computing `x @ W.T`. The convolution
filter is a dense row-major `[16896,4]` tensor: channel row major, tap index
innermost (`weight[c,tap]`); the fused kernel asserts a contiguous filter
(`prep.py:527-537`).

Do not infer another ordering from alphabetical order or file offsets. The semantic
split in the forward pass is the authority (`gdp.py:1535-1564`).

## 1.3 Flat channel ordering — critical

After projection and convolution, the reference interprets flat channels as
**head-outer, Householder-inner** (`gdp.py:938-964`, `gdp.py:961-964`). Activations
are logically `[tokens, channels]` with channel as the innermost dimension. In the
reference target path the full projection output `QG` is a row-major `[B,18432]`
BF16 tensor with strides `(18432,1)`. `mixed_qkv` and `gate` are narrow views of it:
shape `[B,16896]` and `[B,1536]`, respectively, but both normally retain row stride
18432, not 16896/1536. Do not assume dense rows; use the actual strides. The fused
kernel explicitly requires contiguous last dimensions for q/k/v, hidden input, and
projection weights (`prep.py:527-532`).

### q

```
q_flat[c], c = h*128 + d        -> q[h,d]
```

### k

```
k_flat[c], c = h*(3*128) + r*128 + d
             = h*384 + r*128 + d -> k[h,r,d]
```

Thus the first 384 k rows are head 0 updates `r=0,1,2`; rows 384..767 are head 1,
and so on.

### v

```
v_flat[c], c = h*(3*64) + r*64 + e
             = h*192 + r*64 + e -> v[h,r,e]
```

### beta logits

```
beta_flat[i], i = h*3 + r       -> beta_logits[h,r]
```

`w_beta` row `i` therefore produces beta logit for `(h = i//3, r = i%3)`.

### recurrence output and output gate

```
out_flat[j], z_flat[j], j = h*64 + e -> out[h,e], gate[h,e]
```

The output-norm weight index is the same flat index `j`; equivalently group `h` uses
`weight[64*h : 64*(h+1)]` (`layernorm.py:292-393`).

The depthwise conv-weight rows use exactly the same channel order as the q/k/v
projection rows they convolve: q rows `0:3072` in q layout, k rows `3072:12288` in
k layout, and v rows `12288:16896` in v layout. Neither the output gate nor the
decay/beta logits pass through this convolution.

### Trap: upstream FLA examples often use the opposite layout

Some FLA reference code rearranges projections as update/Householder-outer,
head-inner. That is **not** the Mistral consolidated checkpoint layout used here.
The vLLM implementation explicitly views k as `[tokens, H, R, K]` and v as
`[tokens, H, R, V]` (`gdp.py:950-964`) and beta as `[tokens, H, R]`
(`gdp.py:961-964`). Implementing update-outer parsing of the flat checkpoint
output silently permutes heads and is wrong.

Kernels are free to choose a different *internal* layout, but only if they perform
the exact permutation specified here. In particular, when the optional verification
`kv_out` path is enabled, the optimized decode-prep kernel writes an internal
**update-major** layout `[tokens,R,H,D]` for Cake and accounts for it explicitly
(`prep.py:148-170`, `gdp.py:1352-1365`); see §8.

---

# 2. Exact single-token decode dataflow

This section is the primary contract. Batched decode is independent per request
except for kernel tiling. Let `x` be the BF16 mixer input for one token after the
model's `attention_norm`/wide-residual read path. The GDP layer itself receives
`hidden_states` and ignores positions (`gdp.py:1532-1535`). In the target unquantized
BF16 path, `hidden_states` and `qkv_gate_input` are the same tensor/value; the second
forward argument exists only so another configuration can pre-quantize the qkv input
(`gdp.py:1526-1535`).

## 2.1 Projections

### 2.1.1 q/k/v/output-gate projection

Compute one bias-free linear projection (`gdp.py:730-738`, call at
`gdp.py:1535-1542`):

```
QG = x @ W_wqkv_gate.T          # [B,18432], BF16 output in the reference serving dtype
```

Split exactly in packed order (`gdp.py:1535-1542`):

```
mixed_qkv = QG[:, 0:16896]       # q,k,v concatenated, BF16
gate      = QG[:, 16896:18432]   # output gate z, BF16, flat layout h*64+e
```

No activation is applied to `gate` at this point.

### 2.1.2 decay/beta projection

Compute a second bias-free BF16 linear projection (`gdp.py:742-748`; projection
dispatch at `gdp.py:1112-1129`, split at `gdp.py:1553-1555`):

```
DB = x @ W_decay_beta.T          # [B,96], BF16
decay_logits = DB[:, 0:24]       # [B,24], one per head
beta_flat    = DB[:, 24:96]      # [B,72], flat order h*3+r
```

In the unfused reference layout `DB` is row-major with strides `(96,1)`; both narrow
views retain row stride 96 and have contiguous columns. Do not assume `decay_logits`
or `beta_flat` is a dense independent tensor unless the implementation copies it.

The low-latency `ll_bf16` dispatch in `_decay_beta` is a performance optimization,
not different math (`gdp.py:1118-1129`). The fused decode-prep path may compute this
projection inside its own kernel, but it must produce the same BF16-rounded logits
before gate evaluation (§8).

## 2.2 Causal depthwise convolution over q/k/v

`mixed_qkv` has 16896 channels: first q's 3072 rows, then k's 9216, then v's 4608,
matching the stacked conv weight (`gdp.py:777-785`). The convolution is depthwise,
causal, width 4, no bias, followed by SiLU, where `silu(x)=x/(1+exp(-x))`. For every
channel `c` independently:

```
y_c = silu( x_{t-3,c} * w[c,0]
          + x_{t-2,c} * w[c,1]
          + x_{t-1,c} * w[c,2]
          + x_{t,  c} * w[c,3] )
```

where `x_{t,c}` is the **raw BF16 projection output before convolution**. Tap 0 is
the oldest retained token and tap 3 is the current token. This ordering is explicit
in the decode update kernel (`conv.py:858-1116`) and the fused decode-prep contract
(`prep.py:63-115`).

Important numerical details:

- products and accumulation are performed in FP32 (`conv.py:1075-1077`);
- the tap contributions are accumulated in oldest-to-current order, matching the
  decode and fused-prep kernels; reordering is only a last-bit backend difference,
  not a semantic one, unless bitwise parity with those kernels is required
  (`conv.py:1075-1077`, `prep.py:100-106`);
- SiLU is computed on the FP32 accumulator and the result is stored with an implicit
  cast to the output dtype (`conv.py:1107-1116`);
- the conv output is stored/cast back to the activation dtype, BF16 for this path;
- the state stores **raw pre-conv inputs**, not conv outputs and not post-SiLU values;
- the state update and convolution use the newly computed raw input.

Decode state transition for the normal one-token case (`conv.py:974-1116`):

```
old state positions:       s0,s1,s2       # oldest -> newest prior raw inputs
new raw input:             x_t

output uses:               s0,s1,s2,x_t
new state positions:       s1,s2,x_t
```

At sequence start, missing history positions are zero. Prefill uses the same
chronology; see §7.2.

The reference decode wrapper writes conv output back into `mixed_qkv` in place by
default (`conv.py:1182-1185`). That memory reuse is not a semantic requirement, but
an implementation that copies it must still preserve the distinction between raw
input (stored in conv state) and convolved BF16 output (used by the recurrence).

## 2.3 Split conv output into logical tensors

After convolution, split `mixed_qkv` into q/k/v in the original q,k,v order and
reinterpret using the flat layout from §1.3 (`gdp.py:938-964`):

```
q    [B,H,K]      from q_flat
k    [B,H,R,K]    from k_flat
v    [B,H,R,V]    from v_flat
```

These are logical views. If the parent `mixed_qkv` has row stride `S` (normally
18432) and channel stride 1, the reference view strides in elements are:

```
q: shape [B,24,128]       strides (S,128,1)
k: shape [B,24,3,128]     strides (S,384,128,1)
v: shape [B,24,3,64]      strides (S,192,64,1)
```

An optimized kernel may physically store them differently, but it must respect this
logical indexing and must not assume contiguous independent q/k/v allocations.

## 2.4 Compute decay and beta in FP32

See §3 and §4 for the full numerical contract. In decode:

```
g[t,h]    = -exp(A_log[h]) * softplus_fp32(BF16(decay_logits[t,h]).fp32 + dt_bias[h])
beta[t,h,r] = sigmoid_fp32(BF16(beta_logits[t,h,r]).fp32)
```

`g` is a **log decay**, so the multiplicative decay factor is `alpha = exp(g)`.
In the unfused layout `_beta_logits` is normally a strided view with shape `[B,24,3]`
and strides `(96,3,1)` in elements; transposing it for an update-major kernel is a
layout change, not a reordering of the checkpoint math. `_gates` computes exactly
these two quantities in FP32 (`gdp.py:928-936`) by calling `compute_log_decay`
(`gdp.py:672-681`). The fused bounded helper independently shows
the exact softplus threshold used by the kernels (`logdecay.py:31-35`). For this
checkpoint there is no final lower-bound clamp because `lower_bound=null`.

The Cake/FP32-state decode helper passes raw decay/beta logits into Cake and lets
that kernel apply the same gating internally (`gdp.py:575-586`); the FLA fallback
computes FP32 `g` and beta before entering the expanded recurrent kernel
(`gdp.py:1382-1394`, expansion call `gdp.py:454-511`). These are backend
implementations of the same contract, not different layer semantics.

## 2.5 L2-normalize q and k

Before use in the recurrence, normalize each 128-wide q and k vector:

```
qhat[h,d]   = q[h,d]   / sqrt(sum_d q[h,d]^2   + 1e-6)
khat[h,r,d] = k[h,r,d] / sqrt(sum_d k[h,r,d]^2 + 1e-6)
```

The epsilon is exactly `1e-6`. In the decode recurrent kernel the input BF16 values
are converted to FP32, the squared norm is accumulated in FP32, normalization is
kept in FP32 registers, and q is then multiplied by the query scale
(`fla_rec.py:114-137`). The FLA prefill helper applies the same epsilon through
`l2norm_fwd` (`fla_l2.py:86-89`, default `fla_l2.py:139-149`) but stores normalized
q/k back to BF16 before the chunk kernels — an important backend-level rounding
difference discussed in §9. The division above is the mathematical contract; exact
division-by-sqrt versus multiply-by-rsqrt spelling is backend-specific and is called
out in §9.1.

There is no L2 normalization of v.

## 2.6 Recurrent state load

For request `b` with valid state slot `s`:

```
S[e,d] = ssm_state_pool[s, h, e, d]       # FP32, shape [Nslot,24,64,128]
```

Rows `e` are value coordinates; columns `d` are key coordinates. This orientation is
fixed by `state_shape` (`gdp.py:867-888`) and by the kernel update code
(`fla_rec.py:139-181`). Do not transpose it to `[K,V]`.

State slot zero is reserved as a null/empty block in vLLM cache management
(`NULL_BLOCK_ID=0` at `attn_utils.py:56`). The recurrent fallback skips nonpositive
state indices (`fla_rec.py:110-116`), and Cake window mapping writes `-1` for
unallocated snapshots (`gdp.py:513-526`). A production engine should never read real
state from slot 0.

## 2.7 Exact recurrence for one token

For each `(token, head)` independently:

```
alpha = exp(g[h])                         # FP32
qscaled[d] = qhat[d] * (1/sqrt(128))       # FP32

S[e,d] = alpha * S[e,d]                   # decay ONCE per token

for r in 0,1,2:                            # exactly in this order
    kvec[d] = khat[r,d]
    u[e]    = sum_{d=0}^{127} S[e,d] * kvec[d]       # FP32 dot
    delta[e]= v[r,e] - u[e]                          # v BF16 converted to FP32
    S[e,d]  = S[e,d] + beta[r] * delta[e] * kvec[d]  # FP32 outer-product update

out[e] = sum_{d=0}^{127} S[e,d] * qscaled[d]         # FP32 dot
```

Then:

- write `S` back to the sequence's recurrent state slot in FP32;
- write `out[e]` to the activation output as BF16 at flat index `h*64+e`.

This is the same recurrence documented in the CUDA drop-in reference at
`gdp_recur.py:3-16`, implemented in its CUDA body at `gdp_recur.py:220-291`, and
implemented by the FLA fallback at `fla_rec.py:139-181`. The state update is applied
**before** the query read; the output observes the token's own three Householder
updates.

Subtle but mandatory ordering facts:

1. Decay happens exactly once per token, before Householder update `r=0`.
2. No decay is inserted between `r=0,1,2`.
3. The three updates are sequential: update `r=1` sees the state produced by `r=0`,
   and `r=2` sees the state produced by `r=1`.
4. Each Householder update computes `u = S k` from the state as it exists at the
   start of that update; the outer-product correction uses that same `u`.
5. The query is read only after update `r=2`.
6. The default scale is exactly `K^-0.5 = 1/sqrt(128)` when no scale is supplied
   (`fla_rec.py:645-646`; CUDA drop-in default `gdp_recur.py:472`). Materialized as
   IEEE FP32 it is bit pattern `0x3db504f3` (decimal `0.0883883461356163`).
   vLLM's GDP calls do not override it.

## 2.8 Output tensor and output-gated RMSNorm

The recurrence output is logically `[B,H,V]` and is flattened in head-major order:

```
xnorm_in[B,1536], index j = h*64 + e
```

The reference allocates this recurrence-output buffer as a dense `[B,1536]` tensor,
so its normal strides are `(1536,64,1)` when viewed as `[B,24,64]`. The output gate
`z` is the unactivated `wo_gate` projection output with the same logical index
`j=h*64+e`, although as a narrow projection view its row stride is normally 18432.
The final norm is constructed at `gdp.py:792-798`; `eps=1e-5` comes from `norm_eps`
at `P:9`, remapped to `rms_norm_eps` at `mistral_cfg.py:224-229`:

```
RMSNormGated(hidden_size=1536, eps=1e-5, group_size=64,
             norm_before_gate=False, activation='silu')
```

`norm_before_gate=False` means **gate first, then normalize**. The reference
expression is explicit in both the native implementation (`layernorm.py:362-393`)
and the Triton reference (`layernorm_guard.py:37-66`); the kernel performs the gate
before the variance reduction at `layernorm_guard.py:121-146` and applies the
weight/store at `layernorm_guard.py:153-178`. For each head group independently:

```
m[h,e]   = out[h,e] * silu(z[h,e])                    # FP32 internally
var[h]   = (1/64) * sum_{e=0}^{63} m[h,e]^2            # mean square, no mean subtraction
rstd[h]  = 1 / sqrt(var[h] + 1e-5)
y[h,e]   = m[h,e] * rstd[h] * o_norm_weight[h*64 + e]
```

All internal arithmetic is FP32 even though input/output are BF16
(`layernorm.py:367-393`, kernel loads/stores `layernorm_guard.py:121-178`). The
weight is not shared across heads: group h uses its
own contiguous 64-element slice of the `[1536]` checkpoint vector. The final output
of the norm is cast back to BF16.

Do not invert the order. `norm_before_gate=False` is *not*
`RMSNorm(out)*silu(z)`; it is `RMSNorm(out*silu(z))`.

## 2.9 Final output projection

Compute the bias-free row-parallel linear (`gdp.py:767-775`, final call
`gdp.py:1569-1573`):

```
mixer_out = y @ W_o.T       # W_o = wo.weight [3072,1536]
```

Output shape is `[B,3072]`, BF16 in the target path. There is no additional bias,
residual addition, scaling, or activation inside GDP. Any wide-residual writeback is
outside this layer and belongs to `SPEC-GRAPH.md`.

## 2.10 Decode pseudocode oracle

The following is the complete logical one-token oracle. It intentionally shows BF16
rounding boundaries but abstracts away GEMM tiling order. The helper
`bf16_linear_bf16_weights` means BF16 inputs/weights, FP32 multiplication and
accumulation, and a BF16 rounded output tensor; the reduction order is not part of
the contract.

```
# inputs:
#   x BF16 [3072]
#   conv_state BF16 raw values s0[c],s1[c],s2[c] for c in 0..16895
#   S FP32 [24,64,128]
#   all layer weights as in section 1

QG = bf16_linear_bf16_weights(x, W_wqkv_gate)       # [18432]
raw_qkv = QG[0:16896]                                # BF16
z       = QG[16896:18432]                            # BF16

DB = bf16_linear_bf16_weights(x, W_decay_beta)       # [96]
a_logits = DB[0:24]                                  # BF16
b_logits = DB[24:96]                                 # BF16, index h*3+r

# causal conv, independently for c in 0..16895
acc[c] = f32(s0[c])*f32(wconv[c,0]) +
         f32(s1[c])*f32(wconv[c,1]) +
         f32(s2[c])*f32(wconv[c,2]) +
         f32(raw_qkv[c])*f32(wconv[c,3])
qkv_conv[c] = bf16(acc[c] / (1 + exp(-acc[c])))   # reference SiLU spelling
new_conv_state[c] = (s1[c], s2[c], raw_qkv[c])

q  = parse qkv_conv[0:3072]      as [24,128]       # h*128+d
k  = parse qkv_conv[3072:12288]  as [24,3,128]     # h*384+r*128+d
v  = parse qkv_conv[12288:16896] as [24,3,64]      # h*192+r*64+e

for h in 0..23:
    xgate = f32(a_logits[h]) + f32(dt_bias[h])
    sp = xgate <= 20 ? log(1+exp(xgate)) : xgate
    g = -exp(f32(A_log[h])) * sp
    alpha = exp(g)

    Sh = S[h]                                      # FP32 [64,128]
    Sh *= alpha

    qn[d] = f32(q[h,d]) / sqrt(sum_d f32(q[h,d])^2 + 1e-6)
    qs[d] = qn[d] * f32(128^-0.5)

    for r in 0..2:
        kn[d] = f32(k[h,r,d]) / sqrt(sum_d f32(k[h,r,d])^2 + 1e-6)
        beta  = sigmoid(f32(b_logits[h*3+r]))
        u[e]  = sum_d Sh[e,d] * kn[d]
        df[e] = f32(v[h,r,e]) - u[e]
        Sh[e,d] += beta * df[e] * kn[d]

    out[h,e] = bf16( sum_d Sh[e,d] * qs[d] )
    S[h] = Sh                                      # FP32 writeback

# output-gated group RMSNorm
for h in 0..23:
    m[e] = f32(out[h,e]) * silu(f32(z[h*64+e]))
    rstd = 1/sqrt(mean_e(m[e]^2) + 1e-5)
    y[h*64+e] = bf16(m[e] * rstd * f32(o_norm_w[h*64+e]))

return bf16_linear_bf16_weights(y, W_o)             # [3072]
```

## 2.11 Multi-token decode / speculative-verify state semantics

Plain decode is a width-1 window. Speculative verification is a width-`W` window,
but its recurrence is not a parallel attention-like operation: tokens are still
processed in strict chronological order. For each window independently:

1. the initial recurrent state is read from the slot of the last previously accepted
   token, column `num_accepted_tokens-1` in vLLM's window-slot layout
   (`gdp.py:479-485`, `gdp.py:518-522`);
2. for each token in ascending order, apply exactly §2.7 and emit that token's output;
3. after all three Householder updates for that token, write the resulting state
   snapshot to that token's state slot when the slot is valid;
4. negative/unallocated snapshot slots skip the write, while padding/null rows must
   not write real state (`gdp_recur.py:258-267`, `fla_rec.py:152-162`); the CUDA
   drop-in expects int32 read/write index tensors (`gdp_recur.py:475-478`);
5. the next token continues from the evolving in-register state, not from a freshly
   zeroed or independently reloaded state.

Thus verify width changes only cache snapshot indexing and kernel batching. It does
not change the causal convolution, gates, recurrence ordering, output norm, or final
projection. Plain width-1 decode normally reads and writes the same slot in place.

---

# 3. Decay gate — exact contract

## 3.1 Formula

For each token and head:

```
x       = fp32(decay_logits_bf16[h]) + fp32(dt_bias[h])
sp(x)   = log(1 + exp(x))   if x <= 20
        = x                 if x > 20
g[h]    = -exp(fp32(A_log[h])) * sp(x)
alpha   = exp(g[h])
```

Evidence:

- the eager reference `compute_log_decay` uses FP32 `F.softplus` and applies the
  optional clamp only when present (`gdp.py:672-681`);
- the fused Triton helper spells out the default-threshold branch explicitly as
  `x <= 20 ? log(1+exp(x)) : x` (`logdecay.py:31-35`);
- `_gates` calls `compute_log_decay` and converts beta in FP32 (`gdp.py:928-936`);
- CUDA drop-in recurrence documentation and implementation (`gdp_recur.py:8-15`,
  `gdp_recur.py:208-216`).

The softplus threshold is inclusive: exactly `x == 20` takes the logarithmic branch.
`log1p(exp(x))` is the stable implementation of the same exact mathematical branch.
Different references spell it differently: the Triton helper uses `log(1+exp(x))`
(`logdecay.py:31-35`), while the CUDA drop-in uses `log1pf(expf(x))`
(`gdp_recur.py:208-215`). This means bit-level results can differ slightly by backend
even though both implement the specified softplus. Do not omit the threshold and do
not use a different threshold.

## 3.2 No clamp for this checkpoint

The optional form is:

```
if decay_lower_bound is not None:
    g = max(g, decay_lower_bound)
```

but this checkpoint has `lower_bound: null` (`P:112-115`), so **no clamp exists**.
Do not invent one. The checkpoint-specific kernel may omit the clamp path entirely.

## 3.3 Shape and dtype

- `A_log`: `[24]` FP32 runtime parameter.
- `dt_bias`: `[24]` FP32 runtime parameter.
- `decay_logits`: `[B,24]` BF16 projection output.
- `g`: FP32 `[B,24]` logical tensor.

The decay is one scalar per head per token. It is not per key coordinate, per value
coordinate, or per Householder update.

---

# 4. Beta gate — exact contract

For each token, head, and Householder update:

```
beta[h,r] = sigmoid(fp32(beta_logits_bf16[h*3 + r]))
          = 1 / (1 + exp(-fp32(beta_logits_bf16[h*3 + r])))
```

Evidence: `_beta_logits` parses the flat projection output as `[B,H,R]` at
`gdp.py:961-964`; `_gates` evaluates `.float().sigmoid()` and uses that FP32 beta at
`gdp.py:928-936`; Cake's helper passes raw logits for in-kernel sigmoid
(`gdp.py:575-586`); the CUDA recurrence uses IEEE division/exp in its drop-in
(`gdp_recur.py:208-216`).

Important numerical note written in the reference: beta is deliberately evaluated in
FP32 because BF16 rounding can collapse large sigmoid values toward exactly 1 around
`~0.998` (`gdp.py:930-936`). Therefore a conforming kernel must not compute sigmoid
in BF16 and then use that rounded result. The input logits themselves are already
BF16 because the projection output is BF16; that input rounding is part of the
contract.

There is no beta scaling, clamping, shift, or per-value-channel vector. Beta is one
scalar per `(token, head, householder)`.

---

# 5. Householder expansion and why it is exact

The FLA fallback does not implement a special three-update GDP recurrence directly.
It expands each real token into three ordinary gated-delta-rule pseudo-steps
(`gdp.py:122-147`). For real token `t` and Householder index `r`:

```
expanded_q[3t+r]     = q[t]     if r == 2 else 0
expanded_g[3t+r]     = g[t]     if r == 0 else 0
expanded_k[3t+r]     = k[t,r]
expanded_v[3t+r]     = v[t,r]
expanded_beta[3t+r]  = beta[t,r]
```

In prefill, the varlen boundaries are multiplied by three (`cu_seqlens * 3`)
(`gdp.py:160-203`). In decode, they are likewise scaled and each token's state-slot
indices are repeated for its three pseudo-steps so the final slot contains the state
after update `r=2` (`gdp.py:454-511`, especially the repeat at `gdp.py:501-503`).
Only the output at pseudo-step `r=2` is retained (`gdp.py:203` for prefill,
`gdp.py:511` for decode).

Why this is exactly the direct recurrence:

1. At pseudo-step `r=0`, `exp(g)` decays the state once and update 0 is applied.
   Its zero query produces an ignored zero output.
2. At pseudo-step `r=1`, the pseudo-decay is `exp(0)=1`, so the state is unchanged
   except for update 1.
3. At pseudo-step `r=2`, the pseudo-decay is again exactly 1, update 2 is applied,
   and then the real query reads the state.
4. The zero log-decays exponentiate to exactly `1.0`, and multiplication by exactly
   `1.0` introduces no rounding. The zero q rows affect only discarded outputs.
   Therefore, when the underlying pseudo-step arithmetic is performed in the same
   precision/order, expansion is mathematically and bitwise equivalent to the direct
   three-update recurrence.

This matches the source comment: only the first step applies token decay and only
the last step reads with q (`gdp.py:129-135`). It also matches the independently
verified project note in `PLAN.md`.

Kernel authors should normally implement the direct recurrence rather than materialize
this expansion. The expansion is nevertheless normative because it defines the exact
ordering and because the FLA fallback uses it.

---

# 6. State layouts and memory ordering

## 6.1 Recurrent state

Logical and physical reference layout:

```
ssm_state_pool[slot][h][e][d]
shape       [Nslot, 24, 64, 128]
dtype       FP32
innermost   key coordinate d
```

For a contiguous row-major pool, element offset in units of FP32 elements is:

```
off(slot,h,e,d) = ((slot*24 + h)*64 + e)*128 + d
```

That is 196,608 FP32 elements = 786,432 bytes (768 KiB) per state slot.

Evidence: shape construction `gdp.py:883-888`; FP32 default `gdp.py:890-902`; CUDA
drop-in interface/assertions `gdp_recur.py:445-466`. For a Cake-style CUDA kernel,
the drop-in also documents the expected tensor interface: BF16 q `[B,T,H,128]`,
k `[B,T,R,H,128]`, v `[B,T,R,H,64]`, decay `[B,T,H]`, beta `[B,T,R,H]`, FP32
`A_log`/`dt_bias`, BF16 output, FP32 state with innermost stride 1 and 16-byte
alignment (`gdp_recur.py:445-466`). More exactly, the drop-in asserts state data
16-byte-aligned with its first three strides divisible by 4 elements; q/k data
8-byte-aligned with innermost stride 1 and other strides divisible by 4 elements;
and v/output innermost stride 1 (`gdp_recur.py:453-469`). Those are kernel-interface
constraints, not a change to the logical layout contract.

`Nslot` is the number of cache state slots/pages, not a model constant. Each request
has a current read/write slot. Plain decode normally reads and writes the same slot.
Speculative verify may write one snapshot per token; that extension does not change
the per-token math.

The state is persistent across tokens and requests only according to the cache
manager. Fresh state is zero. Do not initialize it to identity or random values.

## 6.2 Convolution state

Logical content:

```
conv_state[slot][c][tau]
c   in 0..16895    channel in packed q,k,v order
tau in 0..2+Nspec  raw-input storage positions; for plain decode Nspec=0 they are
                   exactly the three prior inputs oldest -> newest
dtype BF16 in target path
```

For plain non-speculative decode, only three positions are needed (`C-1=3`).
`state_shape` defines `conv_len = C-1+Nspec` and gives the two supported physical
shapes (`gdp.py:867-883`):

```
dim-first  (DS): [Nslot, conv_dim, conv_len]   # [Nslot,16896,3+Nspec]
token-first:     [Nslot, conv_len, conv_dim]   # [Nslot,3+Nspec,16896]
```

For plain decode this is 50,688 BF16 elements = 101,376 bytes (99 KiB) per slot;
each extra speculative position adds 16,896 BF16 elements = 33,792 bytes per slot.

`is_conv_state_dim_first()` controls which one the engine allocates; the default is
token-first SD unless `VLLM_SSM_CONV_STATE_LAYOUT` overrides it (`mamba_utils.py:35-55`).
The mathematical content is identical. vLLM's `_conv_state_and_weight` always exposes
a logical `[slots, dim, state_len]` view, transposing the physical tensor when needed
(`gdp.py:1275-1286`). For contiguous allocations, the logical-view strides in elements
are:

```
physical DS [Nslot,D,L] -> logical strides (D*L, L,   1)
physical SD [Nslot,L,D] -> logical strides (D*L, 1,   D) after transpose
```

The fused decode-prep kernel consumes that logical view through explicit strides and
asserts the shape in its non-spec path (`prep.py:533-559`); it does not prove that the
underlying allocation is physically DS. A kernel must use the actual strides/layout
rather than assume either physical order.

For plain decode, state positions are exactly:

```
position 0: raw qkv input from t-3
position 1: raw qkv input from t-2
position 2: raw qkv input from t-1
```

After processing token t they become inputs from `t-2,t-1,t`. Missing positions at
sequence start are zero. The state never contains post-conv or post-SiLU data
(`conv.py:974-1116`). Extra positions allocated for speculative decoding are a
rollback/sliding-window implementation detail whose active offset depends on
`num_accepted_tokens`; they do not change the three-input causal convolution. See
§8.5 for that optional path.

## 6.3 State validity and CUDA-graph padding

The FLA kernel treats nonpositive initial-state indices as invalid and returns early
(`fla_rec.py:110-116`); it likewise skips final-state stores unless the target index
is positive (`fla_rec.py:152-162`). Cake uses negative indices to skip unallocated
snapshot writes (`gdp.py:513-526`, `gdp_recur.py:258-267`). CUDA-graph padding rows
may be zeros; they must not corrupt real state slots. A consumer engine should
reserve a null state slot or predicate all state loads/stores on valid request
indices.

---

# 7. Prefill / multi-token contract

Prefill is mathematically the same recurrence applied causally through each sequence.
It differs in batching, convolution state initialization/writeback, and numerical
implementation. A kernel need not reproduce FLA's chunk decomposition bit-for-bit,
but it must implement the same sequence-wise recurrence and state outputs.

## 7.1 Input batching

vLLM prefill packs variable-length sequences into a flat token dimension and uses
`cu_seqlens`/`query_start_loc` boundaries (`gdp.py:1397-1524`). In a mixed
non-speculative batch the one-token decode rows come first and prefill rows follow;
this is why the prefill inputs are sliced from `num_decode_tokens` onward
(`gdp.py:1439-1466`, `gdp.py:1481-1485`). Correspondingly, the prefill-only
`cu_seqlens` are rebased by subtracting `num_decode_tokens`, while the convolution's
non-spec `query_start_loc` still covers the decode-plus-prefill token stream
(`gdn_attn.py:643-660`). For sequence `n` with tokens `t = start_n .. end_n-1`, the
state evolves only within that sequence. There is no cross-sequence convolution or
recurrence.

## 7.2 Prefill causal convolution

The prefill convolution entry point receives `mixed_qkv.transpose(0,1)` so channels
are the leading logical dimension, and uses `causal_conv1d_fn` (`gdp.py:1416-1437`,
`conv.py` prefill path). This is a stride transpose, not a physical copy: because
`mixed_qkv` is normally a narrow view of `[tokens,18432]` projection output, the
kernel sees shape `[16896,tokens]` with channel stride 1 and token stride 18432.
For each sequence independently:

```
y[t,c] = silu( x[t-3,c]*w[c,0] + x[t-2,c]*w[c,1]
             + x[t-1,c]*w[c,2] + x[t,c]*w[c,3] )
```

with zero history before sequence start unless a prior conv state is supplied.

The implementation details are exact:

- the prefill kernel uses exactly `KERNEL_WIDTH-1=3` state positions even if the
  cache allocation is longer for speculative decoding (`conv.py:61-63`);
- prior state entries populate `col0,col1,col2` as oldest-to-newest for width 4;
  the implementation starts at the newest state slot and steps backward
  (`conv.py:120-139`);
- computation accumulates FP32 products in the same oldest-to-current tap order and
  applies SiLU (`conv.py:387-471`, store `conv.py:501-512`);
- the final state stores the last three raw pre-conv inputs of the sequence;
- if sequence length is at least 3, these are exactly `x[L-3],x[L-2],x[L-1]`
  (`conv.py:197-220`);
- for length 1 or 2, old state entries are shifted and the available new raw inputs
  occupy the newest positions (`conv.py:222-292`).

Equivalently, treat the conv state as a three-entry FIFO, append each raw pre-conv
input in sequence order, and retain the newest three entries. Fresh zero history gives:

```
L=1 final state: (0,  0,  x0)
L=2 final state: (0, x0, x1)
L>=3 final state: (x[L-3], x[L-2], x[L-1])
```

With prior history `(p0,p1,p2)`, the same FIFO rule applies; e.g. `L=1` ends as
`(p1,p2,x0)` and `L=2` as `(p2,x0,x1)`. Thus a prefill followed by decode is
seamless: decode sees the same chronological three-token window it would have had if
all tokens were decoded one at a time.

## 7.3 Gates, parsing, normalization

After convolution, prefill uses the same flat parsing (§1.3), the same decay and
beta gates (§§3-4), and the same q/k L2 normalization with eps `1e-6` (§2.5).

In the FLA fallback specifically, q/k are normalized by `l2norm_fwd` before the
chunked kernel (`fla_chunk.py:115-118`). That helper outputs a tensor of the same
dtype as its input, so normalized q/k are rounded back to BF16 before chunking
(`fla_l2.py:139-149`). Decode keeps normalized values in FP32 registers. This is a
known backend numerical difference, not a semantic difference.

## 7.4 Direct recurrence semantics

For every sequence, initialize `S` from the previous recurrent state slot, or zero
for a fresh sequence; the cuDNN and FLA paths both implement that zeroing explicitly
(`gdp.py:1467-1470`, `gdp.py:1509-1511`). For each token in order apply exactly §2.7
and emit `out`. After the final token, write the final `S` to the sequence's state
slot.

The output for token `t` must include token `t`'s own three updates. There is no
non-causal dependence on future tokens.

## 7.5 FLA fallback: expanded pseudo-token implementation

If cuDNN native GDP prefill is unavailable, vLLM:

1. expands q/g/k/v/beta to three pseudo-steps per token as in §5
   (`gdp.py:160-203`);
2. multiplies `cu_seqlens` by three;
3. copies initial states and explicitly zeroes rows for sequences with no prior state
   (`gdp.py:1509-1511`);
4. calls `chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)` (`gdp.py:190-201`);
5. extracts only each real token's final pseudo-step output (`gdp.py:203`);
6. writes the final state back into the FP32 state pool in the target configuration
   (`gdp.py:1524`).

FLA's chunk size is 64 (`fla_utils.py:31-32`). In this fallback those are 64
**expanded pseudo-steps**, because `cu_seqlens` was tripled before the call; they are
not 64 real tokens, and chunk boundaries need not align with a real token's three
Householder updates. Do not confuse this internal chunking with the 64-real-token
prefix-cache checkpoint grid in §7.8.

## 7.6 cuDNN native prefill path

On supported hardware, vLLM can call a native GDP prefill without materializing the
3x expansion (`gdp.py:229-394`). Its externally visible semantics are the same, but
its interface differs:

- q remains `[T,H,K]` per real token;
- k/v are transposed to update-major `[T,R,H,K]` / `[T,R,H,V]`;
- beta logits are likewise update-major and copied to FP32 before entering the kernel
  (`gdp.py:286-305`);
- raw decay logits, FP32 `A_log`, and FP32 `dt_bias` are passed so the kernel can
  compute softplus decay itself for this no-clamp checkpoint;
- decay/beta gate pointers are made contiguous and 16-byte-aligned when needed
  (`gdp.py:290-304`);
- `use_qk_l2norm_in_kernel=True` and `use_beta_sigmoid_in_kernel=True` are set
  (`gdp.py:336-358`);
- scale is explicitly `q.shape[-1] ** -0.5` (`gdp.py:336-345`);
- `state_indices` is a contiguous int32 pool row per sequence, and the output buffer
  is contiguous `[T,H,V]` (`gdp.py:217-221`, `gdp.py:262-280`);
- `cu_seqlens` remain in units of real tokens, unlike the expanded FLA path.

The beta FP32 copy exists because the cuDNN kernel otherwise rounds beta toward the
input-logit dtype; see the comment at `gdp.py:290-295`. This does not undo the BF16
projection rounding, but it avoids a second BF16 rounding after sigmoid.

## 7.7 Chunked-prefill numerical structure

The FLA chunked implementation is algebraically equivalent in exact arithmetic but
not bitwise equivalent to token-serial decode. Internally it:

- computes chunk-local cumulative sums of log decay (`fla_chunk.py:39-41`);
- forms a scaled KKT matrix in FP32 (`fla_chunk.py:42-50`);
- solves triangular systems and writes the result in the activation dtype
  (`fla_chunk.py:51-53`);
- recomputes WY representation tensors (`fla_chunk.py:54-62`);
- propagates chunk-boundary states, keeping chunk-boundary `h` tensors in the q/k
  activation dtype while returning the final state in FP32 (`fla_chunk_h.py:373-378`);
- computes outputs with FP32 tile accumulators but BF16 inputs/intermediates
  (`fla_o.py:94-135`). In particular, the intra-chunk correction matrix is cast to
  the value dtype before its tensor-core dot (`fla_o.py:128-135`). Unlike the
  recurrent decode kernel, this path carries normalized but unscaled q through the
  tiles and multiplies the output terms by `scale` at the end
  (`fla_chunk.py:76-83`, `fla_o.py:113-135`). This is algebraically identical but not
  bitwise identical to pre-scaling q.

Therefore do not require bit equality between a serial FP32 decode oracle and FLA
chunked prefill over long sequences. Require mathematical agreement within a tight
BF16/fp32 tolerance, and compare exact bitwise only when running the same backend,
same chunking, same tile configuration, and same input layout.

## 7.8 Optional prefix-cache checkpoints

When enabled, prefill can export intermediate states on a 64-real-token checkpoint
grid (`FLA_CHUNK_SIZE`, `gdp.py:828-844`). cuDNN prefill counts expanded Householder
updates internally; the reference therefore multiplies the checkpoint interval by
`k.shape[1]` before passing it to cuDNN (`gdp.py:353-365`). Convolution checkpoints
must contain raw pre-conv q/k/v inputs, not conv outputs (`gdp.py:1496-1507`).

Prefix-cache checkpointing is an engine feature, not a change to layer math. If not
implementing prefix caching, it can be omitted provided final per-sequence states
are correct.

---

# 8. Fused decode-prep kernel contract (`gdp_decode_prep`)

vLLM contains an optimized decode-preparation path that fuses:

1. the small decay/beta projection;
2. causal width-4 convolution;
3. state rolling;
4. optionally, for speculative verification with `kv_out`, rearrangement of k/v into
   Cake's preferred update-major layout.

Its use is performance-only when mathematically equivalent. vLLM enables it only for
decode-only batches whose speculative/non-speculative form matches the model
configuration, when convolution width is 4, Cake supports the corresponding decode
window, the decay/beta row count fits the kernel, LoRA/batch-invariant mode is absent,
metadata is present, and the runtime is not in piecewise-CUDA-graph mode
(`gdp.py:1088-1110`). It is documented here because a consumer
CUDA implementation will likely want the same fusion. It does not fuse the large q/k/v
projection: `mixed_qkv` has already been produced and BF16-rounded by `wqkv_gate`
before this kernel runs (`gdp.py:1535-1542`, `gdp.py:1182-1195`).

## 8.1 Convolution portion

The fused kernel's `_conv` helper implements exactly the same recurrence as §2.2:
it loads three prior raw values and the current raw value, multiplies each BF16 input
and BF16 tap after conversion to FP32, sums in FP32, applies SiLU, and casts the
result back to the output dtype (`prep.py:63-115`). The convolution weight indexing is
`weight[c,tap]` (`prep.py:66-76`).

For non-spec decode it asserts that the logical conv-state view has exactly three
positions (`state_len=3`) and one slot per token (`prep.py:533-559`). As explained in
§6.2, this is a strided logical `[slots,dim,state_len]` view, not proof of a physical
DS allocation. The kernel compacts the first two surviving entries once, writes each
current raw input into the state before computing that token's convolution, and rolls
the three-entry register window forward (`prep.py:91-115`).

## 8.2 Projection accumulation and rounding boundary

`gdp_decode_prep` projects only `x @ w_decay_beta.T`; it does not project q/k/v.
The GEMV path accumulates FP32 products/partials and stores the FP32 sum into the
BF16 output tensor (`prep.py:314-324`, allocation at `prep.py:579`). The GEMM/split-K
path likewise reduces FP32 partials before the final store (`prep.py:453-465`).
Thus the decay/beta logits have exactly the same BF16 rounding boundary as the
unfused `w_decay_beta` GEMM. A fused implementation that keeps those logits in FP32
and feeds unrounded values into softplus/sigmoid is not bit-compatible with the
reference and can diverge numerically.

The q/k/v rounding boundary is earlier and equally mandatory: `_conv` reads
`mixed_qkv` values that were already materialized as BF16 by `wqkv_gate`. The fused
kernel does not—and must not—replace them with unrounded FP32 projection accumulators.

## 8.3 Internal k/v rearrangement (verification-only `kv_out` path)

When `kv_out` is requested, `_store_split_qkv` writes the convolved BF16 values from
the checkpoint/logical head-major flat channel order into an update-major physical
buffer (`prep.py:148-170`). This path is for speculative verification windows, not
ordinary one-token decode:
`kv_out` is asserted to be spec-only at `prep.py:561-578` and is allocated only when
the optional verify glue is enabled (`VLLM_MISTRAL_GDN_VERIFY_GLUE`, default off at
`gdp.py:763-766`; allocation at `gdp.py:1172-1181`). With logical input channel
`kc = h*384 + r*128 + d`, the physical k output index within `[R,H,K]` is:

```
r*(H*K) + h*K + d
```

For logical input channel `vc = h*192 + r*64 + e`, the physical v output index within
`[R,H,V]` is `r*(H*V) + h*V + e`. q is already `[H,K]` per token and does not
need a Householder dimension; even in the `kv_out` path, `_store_split_qkv` still
writes the convolved q channels back into `mixed_qkv` in place and diverts only k/v
(`prep.py:148-170`). The resulting `kv_out` layout is contiguous `[tokens,R,H,D]`
(`prep.py:561-578`): k strides are `(9216,3072,128,1)` elements and v strides are
`(4608,1536,64,1)` for this checkpoint. `MistralGDPAttention` transposes it back
to the common logical `[tokens,H,R,D]` interface, then Cake transposes it again
without an extra copy in the optimized path (`gdp.py:1352-1365`, `gdp.py:620-639`).
If a verify window has no valid conv-state slot, the fused path copies its raw k/v
into `kv_out` instead; that matches the in-place path, whose unprocessed rows also
keep raw projection values (`prep.py:116-121`, `prep.py:508-512`).

If implementing the direct unfused path, this rearrangement is optional. What is not
optional is correct interpretation of the original flat rows as head-major.

## 8.4 Decay/beta physical output ordering

The fused prep kernel deliberately writes beta in an update-major order so that the
head dimension is stride-1 for Cake (`prep.py:223-230`). There are two physical
cases:

**Without `kv_out`** (the ordinary decode case), `out` is logically `[B,96]` but beta
columns are permuted. A beta weight row whose checkpoint/logical index is
`j = h*3 + r` is written to column

```
physical_beta_column = 24 + r*24 + h
```

not `24 + h*3 + r`. `_split_decay_beta` then interprets the beta slice as
`[B,R,H]` and transposes it to logical `[B,H,R]` (`prep.py:469-486`). In the usual
dense `[B,96]` output buffer, that logical view has strides `(96,1,24)`; transposing
it back to Cake's `[B,R,H]` interface restores strides `(96,24,1)`, so the head
dimension is innermost/stride-1.

**With `kv_out`** (speculative verification only), `_out_offsets` instead writes all
tokens' decay values into the first flat `B*24` elements and then writes beta as a
dense `[B,R,H]` block. For token `t`, head `h`, update `r`, and checkpoint beta row
`j=h*3+r`, the flat element offsets are:

```
decay_offset = t*24 + h
beta_offset  = B*24 + t*(3*24) + r*24 + h
```

The split helper reads that flat layout and likewise returns a transposed logical
`[B,H,R]` view (`prep.py:198-220`, `prep.py:469-486`). That logical view has strides
`(72,1,24)`; transposing it back to `[B,R,H]` restores dense contiguous strides
`(72,24,1)` within the beta block.

Neither case contradicts the checkpoint's head-major `w_beta` row order. The weight
rows are still interpreted as `h*3+r`; the permutation is purely in where the fused
kernel stores their outputs:

```
checkpoint/projection row order:                    h*3 + r
ordinary fused-prep physical beta column:           24 + r*24 + h
logical beta tensor after the split transpose:      [h,r]
```

## 8.5 Speculative windows

The fused path supports speculative windows by maintaining additional conv-state
positions. The window's conv-state pool row is column 0 of its recurrent
`state_indices` (`gdp.py:1138-1153`). At the start of a verify window the kernel
uses `num_accepted_tokens - 1` as the offset of the first of the three prior raw
positions, compacts/shifts the surviving window back toward the front, and then
appends the raw inputs of the tokens being processed
(`conv.py:858-871`, `prep.py:81-115`, `prep.py:533-559`). This is outside
the minimum plain-decode contract. The per-token convolution and recurrence math are
unchanged: each token still convolves the three newest prior raw inputs plus itself
and the state never stores post-conv values.

---

# 9. Numerically delicate requirements

This section collects the places where a mathematically plausible but numerically
wrong implementation will diverge.

| Operation | Required precision / rounding behavior | Evidence |
|---|---|---|
| q/k/v/gate projection | BF16 inputs/weights, FP32 multiplication/accumulation, BF16 output tensor. GEMM reduction order is backend-dependent, but the BF16 output rounding boundary must exist before convolution. | constructor `gdp.py:730-738`; forward split `gdp.py:1535-1542`. |
| decay/beta projection | BF16 output logits after FP32 multiplication/accumulation. Do not feed unrounded FP32 GEMM accumulators directly into gates if matching reference. | `gdp.py:742-748`, `gdp.py:1112-1129`; fused FP32 accumulation/BF16 store `prep.py:314-324`, `prep.py:453-465`. |
| conv multiplication/accumulation | convert BF16 inputs/weights to FP32; accumulate in FP32; apply SiLU to FP32 accumulator; round output to BF16. | decode `conv.py:1075-1116`; prefill `conv.py:469-512`; fused prep `prep.py:96-115`. |
| conv state | BF16 raw pre-conv inputs, chronological window; never post-SiLU values. | decode store/roll `conv.py:974-987`; prefill final state `conv.py:197-292`. |
| A_log/dt_bias | FP32 runtime values copied/converted from BF16 checkpoint tensors. | `M` keys; `gdp.py:786-791`. |
| softplus/decay | FP32. threshold at `x <= 20`; no clamp for this checkpoint. | `gdp.py:672-681`, `logdecay.py:31-35`, `P:112-115`. |
| beta sigmoid | FP32 sigmoid of BF16-rounded logits; no BF16 sigmoid rounding after evaluation. | `gdp.py:928-936`, `gdp.py:961-964`. |
| q/k L2 norm | FP32 norm computation, eps exactly `1e-6`. Decode uses normalized FP32 in-kernel; FLA prefill rounds normalized q/k back to BF16 before chunk kernels. | `fla_rec.py:114-137`, `fla_l2.py:86-89`, `fla_l2.py:139-149`. |
| query scale | exactly `128^-0.5`; applied to normalized q in decode kernel. | `fla_rec.py:121-137`, `fla_rec.py:645-646`, `gdp_recur.py:472`. |
| recurrence state | FP32 load, FP32 decay/dot/update/output accumulation, FP32 state writeback in the target cache dtype. | `gdp.py:890-902`, `fla_rec.py:139-181`, `gdp_recur.py:445-466`. |
| recurrence output | FP32 dot result cast to BF16 activation output. | `fla_rec.py:149-150`, `gdp_recur.py:287-292`. |
| output gate/norm | FP32 internally; gate multiplies before normalization; group size 64; eps 1e-5; independent weight slice per group. | `gdp.py:792-798`, `P:9`, `layernorm.py:367-393`, `layernorm_guard.py:121-178`. |
| final o_proj | BF16 inputs/weights, FP32 multiplication/accumulation, BF16 output, no bias. GEMM reduction order is not fixed by the reference. | `gdp.py:767-775`, `gdp.py:1569-1573`. |
| positions | none. | `gdp.py:1532-1535`. |

## 9.1 Backend bit-level differences are expected

Do not claim or require cross-backend bitwise equality for all of the following at
once:

- cuBLAS GEMM tiling/reduction order and backend-specific split-K reduction details;
- Triton autotuned tile shapes;
- FLA chunk decomposition;
- Cake/CUDA library fast-math implementations;
- exp/log/sigmoid implementations;
- division-by-sqrt versus multiplication-by-rsqrt in L2 normalization;
- flush-to-zero behavior for denormals.

In particular, the FLA recurrent decode kernel divides by `sqrt(sum+eps)`
(`fla_rec.py:128-131`), the default FLA prefill L2 helper multiplies by
`rsqrt(sum+eps)` (`fla_l2.py:102-106`), and the CUDA drop-in uses `rsqrtf` and then
multiplies each component (`gdp_recur.py:180-198`). These are algebraically the same
normalization but can differ in the last FP32 bits before downstream rounding.

The CUDA drop-in explicitly says it differs from Cake in two ways: it uses IEEE-ish
gate math (`1/(1+expf(-b))`, `log1pf(expf(x))`, `expf`) rather than Cake's approximate
intrinsics, and it keeps denormals where Cake flushes them (`gdp_recur.py:27-32`).
It nevertheless implements the same mathematical recurrence (`gdp_recur.py:3-16`).

The BF16 output tensors of the projections are mandatory rounding boundaries, but
bit-level GEMM reduction order is not portable across libraries. This contract
requires a clean consumer implementation to use FP32 multiplication/accumulation in
those projections; it does not require bitwise equality with any particular cuBLAS
algorithm or split-K choice.

## 9.2 CAKE-compatible reduction-order notes

If the goal is bit-close compatibility with the Cake kernel rather than merely the
mathematical contract, `gdp_recur.py` is the best available in-repo CUDA reference.
It states that each state row's dot-product arithmetic follows Cake's lane-owns-rows
body, including lane width, FP32 FMA chains, and shuffle order (`gdp_recur.py:17-31`).

Relevant exact details:

- lane `u` owns key columns `u*4 + 4*LANES*c + {0,1,2,3}` for increasing chunk `c`
  (`gdp_recur.py:91-95`);
- each lane performs an ordered FP32/f32x2 FMA chain, adds the pair halves, then
  xor-shuffle reductions over offsets `1,2,(4)` depending on lane count
  (`gdp_recur.py:238-255`);
- output dot products use the same style of accumulation/reduction (`gdp_recur.py:268-291`);
- q/k normalization uses FP32 squares, warp shuffles, and `rsqrt(sum+1e-6)` before
  values are placed in shared memory (`gdp_recur.py:180-198`).

These details are optional for a clean implementation unless exact Cake bitwise
parity is an explicit acceptance requirement. They are not optional if that parity
requirement exists.

## 9.3 Validation tolerances

The rounding boundaries and formulas above are mandatory. Tolerances below are only
for comparing implementations whose FP32 reduction order or transcendental library
differs; they are not permission to move a rounding boundary or change the math.

The in-repo GDP kernel tests use these practical tolerances:

- Cake-style decode/verify versus a scalar FP32 recurrence oracle: output
  `atol=2e-3, rtol=2e-2`; state pool `atol=2e-4, rtol=2e-3`
  (`test_gdp.py:139-140`, graph replay checked the same way at `test_gdp.py:148-149`).
- FlashInfer native GDP prefill (internally chunked) versus token-serial recurrence
  over packed lengths as long as 200: final state `atol=5e-3, rtol=2e-2`; per-token
  outputs `atol=2e-2, rtol=2e-2` (`test_gdp.py:242-245`).

A clean FP32 serial decode implementation should normally be much closer than these
backend-compatibility tolerances. Bitwise equality is appropriate when the same
kernel, tile shape, reduction order, math library, and input layout are being
compared; it is not a portable cross-backend requirement.

---

# 10. Backend dispatch and behavioral differences

The vLLM reference contains several implementations. They are not different models:

1. **Cake/FP32-state decode path** — preferred when supported. Consumes raw decay and
   beta logits and computes gates in kernel. vLLM enables it only for CUDA, FP32 state,
   `K=128`, `V=64`, equal q/key and value head counts, a lower-bound case supported by
   the installed Cake binary, and a window width/`num_householder` accepted by
   `is_cake_gdp_supported` (`gdp.py:910-928`, width set `gdp.py:708-715`). At dispatch
   time the windows must also be full: the flattened token count must equal the number
   of state-index entries (`gdp.py:1362-1365`). This checkpoint satisfies the
   model-side shape conditions with `H=24` and `R=3`; there is no documented `H`
   multiple-of-4 requirement in the vLLM gate.
2. **FLA recurrent fallback** — handles decode widths Cake does not and ragged windows.
   Uses the 3x Householder expansion and precomputed gates (`gdp.py:454-511`,
   fallback branch `gdp.py:1382-1394`).
3. **cuDNN native prefill** — direct multi-Householder prefill when the cuDNN GDP
   binding exists and the device is compute-capability family 100 (`gdp.py:705-707`;
   the implementation notes Frost as SM100/SM103/SM107-only at `gdp.py:245-248`).
4. **FLA chunked fallback prefill** — expanded pseudo-token chunked prefill
   (`gdp.py:160-203`).

A consumer engine need only implement one correct decode and one correct prefill
path. It does not need to reproduce vLLM's dispatch table. It does need to preserve
the common external contract:

```
inputs:   logical BF16 q[H,K], k[H,R,K], v[H,R,V] after conv;
          logical BF16 decay[H] and beta[H,R] logits; FP32 A_log/dt_bias
state:    FP32 [slot,24,64,128]
outputs:  BF16 [token,24,64], updated FP32 state
math:     exactly sections 2-5
physical kernel layouts may differ only by explicit permutation
```

---

# 11. Edge cases and non-requirements

## 11.1 Empty or padded rows

CUDA graph capture may pad token batches. Padded rows can produce garbage outputs in
their own output rows, but must not write valid state slots or affect real rows. Use
predicated state indices or a null slot (`fla_rec.py:110-116`, `gdp.py:513-526`).

## 11.2 Zero-length history

At sequence start both conv and recurrent histories are zero. The first output is
therefore not zero in general: even though the initial state is zero, token 0's own
Householder updates populate `S` before the query read. Specifically, the first
update creates a nonzero rank-one state from `v[r=0]` and `khat[r=0]`, and later
updates/the query use it.

## 11.3 Tensor parallelism

The reference divides heads across tensor-parallel ranks (`gdp.py:702-704`) and
uses row-parallel output projection (`gdp.py:767-775`). This specification is written
for the full TP=1 logical layer. If implementing TP, partition complete heads and
their corresponding rows/columns exactly; never split a head's 128-wide key vector or
64-wide value group across ranks without changing the algorithm.

## 11.4 Things that must not be added

- no rotary/positional encoding;
- no attention softmax;
- no scaling of k or v; only normalized q receives the `1/sqrt(128)` scale;
- no beta vector per value channel;
- no decay between Householder updates;
- no decay lower-bound clamp for this checkpoint;
- no projection or convolution bias terms (dt_bias is the decay-gate parameter);
- no mean subtraction in RMSNorm;
- no reuse of a single 64-element output-norm weight across all heads;
- no post-conv values in conv state;
- no cross-request convolution or recurrence contamination.

---

# 12. KERNEL-REQUIREMENTS checklist

A GDP implementation is conforming only if every mandatory box below is satisfied.
Items marked `[OPT]` are performance/implementation options; the rest are mandatory.

## A. Weights and layouts

```
[ ] A1. Load/use all GDP weights as BF16 checkpoint tensors except A_log/dt_bias,
        which are FP32 runtime values converted by value from their BF16 checkpoint
        tensors.
[ ] A2. Treat every linear projection weight as [out,in], computing y=x@W.T with no
        projection bias.
[ ] A3. Pack or otherwise respect q,k,v,gate order exactly: wq, wk, wv, wo_gate.
[ ] A4. Respect decay-first packing of w_decay,w_beta.
[ ] A5. Parse q flat index as h*128+d.
[ ] A6. Parse k flat index as h*384+r*128+d.
[ ] A7. Parse v flat index as h*192+r*64+e.
[ ] A8. Parse beta-projection flat index as h*3+r.
[ ] A9. Parse recurrence output and output-gate flat index as h*64+e.
[ ] A10. Do not copy upstream FLA update-outer projection layouts; if using an
        update-major internal kernel layout, perform the exact permutation in §8.3.
```

## B. Input projections and convolution

```
[ ] B1. Compute mixed_qkv and gate from the same input x.
[ ] B2. Compute decay/beta logits from the same input x.
[ ] B3. Use FP32 multiplication/accumulation for linear projections and round their
        outputs to BF16 before downstream use; reduction order may be implementation
        dependent.
[ ] B4. Preserve the q/k/v BF16 rounding boundary before convolution and the
        decay/beta BF16 rounding boundary before gate evaluation.
[ ] B5. Implement depthwise causal width-4 convolution independently for all 16896
        q/k/v channels.
[ ] B6. Use tap order [oldest, older, newest_prior, current] = w[:,0..3].
[ ] B7. Accumulate conv products in FP32 and apply SiLU to the FP32 accumulator.
[ ] B8. Round conv output to BF16 before recurrence use.
[ ] B9. Store raw pre-conv inputs in conv state, never conv/SiLU outputs.
[ ] B10. For plain decode, roll state as (s0,s1,s2,x)->(s1,s2,x).
[ ] B11. Zero missing history at sequence start.
```

## C. Gates and normalization

```
[ ] C1. Compute xdecay = fp32(bf16_decay_logit) + fp32(dt_bias).
[ ] C2. Compute softplus in FP32 with logarithmic branch for x<=20 and linear branch
        for x>20.
[ ] C3. Compute g = -exp(fp32(A_log))*softplus exactly as written.
[ ] C4. Apply no decay lower-bound clamp for this checkpoint.
[ ] C5. Compute beta = sigmoid(fp32(bf16_beta_logit)) and use the FP32 result.
[ ] C6. Use scalar beta per (token,head,householder).
[ ] C7. L2-normalize every q and k vector with eps exactly 1e-6, using FP32 sum of
        squares.
[ ] C8. Do not normalize v.
[ ] C9. Scale normalized q by exactly 1/sqrt(128) before the state-query dot; do not
        substitute a differently rounded post-dot scaling if bit-level conformance is
        required.
```

## D. Recurrence and state

```
[ ] D1. Use recurrent state layout [slot,head,value,key]=[Nslot,24,64,128], key innermost.
[ ] D2. Use FP32 recurrent state and FP32 recurrence arithmetic.
[ ] D3. Load the correct request state slot and never use null slot 0 as real state.
[ ] D4. For each token/head, multiply the entire state by exp(g) exactly once before
        Householder update r=0.
[ ] D5. Apply Householder updates in order r=0,1,2 with no intervening decay.
[ ] D6. For each update compute u=S@khat from the state at the start of that update.
[ ] D7. Apply S += beta*(v-u) outer khat as a simultaneous outer-product update.
[ ] D8. Let each later Householder update observe all earlier updates from the same
        token.
[ ] D9. Read output only after update r=2: o=S@qhat_scaled.
[ ] D10. Write the updated FP32 state back to the correct slot.
[ ] D11. Emit recurrence output as BF16 in flat head-major order h*64+e.
[ ] D12. Predicate padded/invalid rows so they cannot write real state slots.
```

## E. Output path

```
[ ] E1. Multiply recurrence output by silu(output_gate) before RMS normalization.
[ ] E2. Normalize each 64-channel head group independently using mean square and
        eps exactly 1e-5.
[ ] E3. Use the per-head 64-element slice of the full [1536] o_norm weight; do not
        share one 64-element vector across heads.
[ ] E4. Perform gated-norm internals in FP32 and round output to BF16.
[ ] E5. Apply final wo [3072,1536] as y@wo.T with no bias and no extra activation.
[ ] E6. Do not add residual inside GDP; residual/wide-stream writeback is external.
[ ] E7. Apply no positional encoding anywhere in the layer.
```

## F. Prefill and continuation

```
[ ] F1. Process each packed sequence independently; no cross-sequence conv or state.
[ ] F2. Initialize fresh recurrent state to zero or load the correct prefix state.
[ ] F3. Initialize conv history to zero or load the correct raw prior-token window.
[ ] F4. Apply tokens in strict chronological order mathematically, even if using a
        chunked parallel implementation.
[ ] F5. Emit every token output after that token's own three Householder updates.
[ ] F6. Write final conv state as the last three raw pre-conv inputs, oldest-to-newest.
[ ] F7. Write final recurrent state in [24,64,128] FP32 orientation.
[ ] F8. If using the FLA-style expansion, construct exactly the q/g zero pattern in
        section 5 and retain only the last pseudo-step output.
[ ] F9. If using a native/direct prefill, do not triple cu_seqlens; if using expanded
        FLA prefill, do triple them.
[ ] F10. Document/validate numerical differences from chunked rearrangement; do not
        promise bitwise equality with serial decode for long prefills.
[OPT] F11. Export 64-real-token prefix-cache checkpoints. If implemented, recurrent
        checkpoints must be true state snapshots and conv checkpoints raw pre-conv
        windows.
```

## G. Fused decode-prep implementation, if used

```
[OPT] G1. Fuse decay/beta projection, conv, and layout conversion only if all math
        and rounding boundaries above are preserved.
[ ] G2. If fused, round decay/beta projection outputs to BF16 before gate use and
        consume only the already-BF16 q/k/v projection outputs in convolution.
[ ] G3. If writing Cake-style kv_out, use physical update-major [tokens,R,H,D] with
        index r*(H*D)+h*D+d/e.
[ ] G4. If writing fused beta output in update-major physical order, convert back to
        logical [B,H,R] exactly as in section 8.4.
[OPT] G5. Support speculative verify windows. Plain decode may omit this if the
        engine does not use speculative decoding.
```

## H. Minimum acceptance tests

```
[ ] H1. Stage-wise single-token oracle test: inject fixed BF16 post-projection
        qkv/gate/decay/beta values and compare conv outputs, gates, recurrence output,
        recurrent state, and norm output against section 2.10. Full-projection tests
        may need the section 9.3 tolerance policy because GEMM reduction order varies.
[ ] H2. Three-token serial decode test verifying conv rolling and state continuity.
[ ] H3. Householder ordering negative test: permuting r=0,1,2 must change the output;
        if it does not, the test inputs are too weak.
[ ] H4. Decay-once negative test: applying decay before every Householder update must
        be detected as wrong.
[ ] H5. Layout negative tests proving head-major flat parsing: inject one nonzero
        k/v/beta channel at a time and verify the expected (h,r) is affected.
[ ] H6. Output-norm negative test: shared 64-weight or norm-before-gate implementations
        must fail.
[ ] H7. Prefill-versus-serial-decode continuation test: prefill L tokens, then decode
        one token, and compare both outputs and final states against serial decode
        within the documented numerical tolerance.
[ ] H8. Beta/decay precision test with large positive beta logits and decay pre-additions
        below, exactly at, and above the softplus threshold 20.
[ ] H9. Batched varlen test proving no cross-sequence convolution/recurrence leakage.
[ ] H10. CUDA-graph/padded-row test proving invalid rows do not write valid state.
[OPT] H11. Speculative-window test proving chronological in-window recurrence, correct
        read slot num_accepted-1, per-token snapshot writes, and negative-slot skip.
```

---

# 13. Compact implementation-oriented summary

For engineers who read nothing else, the mandatory decode inner loop is:

```
x BF16 -> projections with FP32 accumulation -> BF16-rounded projection outputs ->
FP32 depthwise conv accumulation -> BF16 conv outputs -> parse head-major q/k/v ->
FP32 gates -> FP32 q/k L2 norms ->

per token/head:
  S[64,128] fp32 *= exp(g)
  for r = 0,1,2:
      u[64]  = S @ khat[r]
      S     += beta[r] * (v[r] - u) outer khat[r]
  out[64] = S @ (qhat * scale_q)     # scale_q = 128^-0.5

-> BF16 out -> multiply by silu(gate) -> per-head 64-wide RMSNorm eps 1e-5 with
   per-head weights -> BF16 -> final wo projection
```

Everything else in this document exists because getting one of those arrows, layouts,
rounding points, or ordering constraints wrong changes the model.

---

## Appendix — key source-file map

```
gdp.py:122-150       Householder expansion helper
gdp.py:160-203       FLA expanded prefill call
gdp.py:229-394       cuDNN native prefill call
gdp.py:454-511       FLA expanded decode fallback
gdp.py:514-557       Cake window-state slot mapping
gdp.py:560-639       Cake decode/FP32-state wrapper
gdp.py:672-681       eager compute_log_decay with conditional clamp
gdp.py:684-808       dimensions, projections, conv weights, A_log/dt_bias, o_norm
gdp.py:867-902       conv/recurrent state shapes and dtypes
gdp.py:910-928       Cake decode support gate
gdp.py:928-936       gates: FP32 log decay and sigmoid beta
gdp.py:938-964       q/k/v split and beta head-major logical shapes
gdp.py:1112-1129     decay/beta projection dispatch
gdp.py:1275-1286     logical conv-state view and filter
gdp.py:1352-1365     kv_out / update-major optimized path
gdp.py:1397-1524     prefill/non-spec forward branch
gdp.py:1532-1573     forward prologue, splits, output norm, final projection
logdecay.py:31-35    explicit FP32 softplus threshold and decay formula
prep.py:63-170       fused convolution and k/v layout kernel helpers
prep.py:198-230      fused decay/beta output offset permutation
prep.py:314-324      fused decay/beta GEMV FP32 accumulation/store
prep.py:453-465      fused decay/beta GEMM split-K FP32 reduction/store
prep.py:469-486      fused beta output split/transposition
prep.py:489-559      gdn_decode_prep interface and layout assertions
conv.py:120-292      prefill initial/final conv-state handling
conv.py:387-471      prefill oldest-to-current tap-order accumulation
conv.py:469-512      prefill FP32 conv accumulation and SiLU
conv.py:858-1116     decode conv-state roll/update, FP32 accumulation, SiLU
conv.py:1169-1185    decode conv input overwritten when no separate output is given
attn_utils.py:56     NULL_BLOCK_ID = 0
gdn_attn.py:643-660  decode-first mixed batches and rebased prefill cu_seqlens
fla_rec.py:110-181   decode q/k normalization, recurrence, state store
fla_rec.py:645-646   default query scale K^-0.5
fla_chunk.py:39-142  chunked prefill composition
fla_chunk.py:262-264 chunked-prefill default query scale
fla_o.py:94-135      chunked-output FP32 accumulation and end scaling
fla_l2.py:86-149     L2 norm epsilon/output behavior
layernorm.py:292-421 RMSNormGated native semantics
layernorm_guard.py:37-66   gated RMSNorm reference expression
layernorm_guard.py:121-178 gated RMSNorm Triton compute
gdp_recur.py:3-32    concise CUDA recurrence contract and precision caveats
gdp_recur.py:59-65   exact BF16/FP32 bit conversions
gdp_recur.py:91-291  CUDA recurrence implementation/reduction order
test_gdp.py:65-81    scalar recurrence oracle used by kernel tests
test_gdp.py:139-149  decode verification tolerances
test_gdp.py:242-245  prefill verification tolerances
```
