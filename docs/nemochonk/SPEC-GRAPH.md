# SPEC-GRAPH — Mistral Large 5 (ML5) model graph contract

The binding specification for any engine implementing this checkpoint. Extracted
from the vLLM reference implementation with `file:line` citations. All paths
below are relative to `D:\nemochonk-work\vllm-fork\vllm\models\mistral\mistral_large5\nvidia\`
unless noted otherwise. `P:` = `D:\nemochonk-work\weights\params.json`,
`M:` = checkpoint manifest `D:\nemochonk-work\tools\manifest.json`.

Notation: `T` = number of tokens in the step, `H = 3072` = hidden size,
`S = 3` = number of residual streams, `W = S*H = 9216` = stream width.
All linear algebra is written row-major: `y = x @ W.T` for weight `W [out, in]`.

---

## 0. Established facts — verified / corrected

| Claim | Verdict | Detail |
|---|---|---|
| 72 sublayers in ~40 blocks: 32 GDP, 8 sparse-MQA, 28 MoE, 4 dense-FFN | **CONFIRMED** | exact table in §2. 8 of the 40 blocks have **no FFN at all** (mixer-only) — a fact missing from the claim. |
| Sparse-MQA attention at positions [5,12,21,30,39,48,57,64] | **CONFIRMED** but these are *sublayer* indices; the *block* indices are [3,7,12,17,22,27,32,36] | §2. |
| Every layer has reader.read_logit [3], writer.write_logit [3], writer.discount.retention_logit [3] | **CONFIRMED with correction**: every *mixer* sublayer has `attention_connection.*` and every *FFN* sublayer has `ffn_connection.*` (9 tensors each, all [3]). The MoE *shortcut* is **read-only**: only `shortcut_moe_reader.read_logit [3]` exists — there is no shortcut writer. | §3, §9 |
| Wide residual with max_forget semantics | **CONFIRMED**, `max_forget = 0.1`; exact formula in §4 | |
| "shortcut MoE" connections exist somehow | **CONFIRMED but the premise is wrong**: they are **not** in `sp_residual.py`. `sp_residual.py` is *sequence-parallelism* machinery (distributed-only, semantics-neutral). The shortcut MoE is the routed-expert input path defined in `moe.py`/`model.py` — see §6. | |
| RoPE / positional encoding | **CORRECTION: there is NO positional encoding anywhere in the text model.** Attention is NoPE. `rope_theta=10000.0` exists in params.json but is **dead config**. GDP explicitly discards positions (`gdp.py:1534` `del positions`). The sparse attention never even receives positions. The indexer is NoPE (`indexer.py:571`, `dsa.rope_head_dim: 0`). No YaRN (`yarn: null`). An engine must not apply rotary anywhere. | §8 |

Other corrections:
- The read mixing weights are **sigmoid**, not softmax, and are **not renormalized** (they do not sum to 1). §4.
- In the consolidated checkpoint, a MoE block's entire MoE parameter set is stored under the **mixer's** sublayer index, not the FFN sublayer index: sublayer positions 6, 8, 10, … (the FFN positions of MoE blocks) contain **zero tensors**. Dense FFNs *are* stored at their own positions (1, 3, 69, 71). The vLLM loader tolerates both because both indices map to the same block (`model.py:291-301` + `layer_pattern.py:44-52`). §9.
- Dense FFNs are at **both ends** of the network: blocks 0, 1 (first two) **and** 38, 39 (last two) — not a standard "first-k-dense" pattern. §2.
- Embeddings are **not tied** and there is **no logit softcap**, but the LM head matmul runs in **fp32**. §1.4.

---

## 1. The full model graph

### 1.0 Hyperparameters (P:params.json, remapped in `transformers_utils/configs/mistral.py:500-647`)

```
hidden_size H            3072        (dim)
n_layers                 72 sublayers -> 40 blocks after parse (mistral.py:543)
vocab                    262144      (untied, tied_embeddings: false)
norm_eps                 1e-5        (rms_norm_eps; attention/ffn/final/o_norm/routed_expert_norm)
indexer norm_eps         1e-6        (dsa.norm_eps; LayerNorms inside the indexer only)
num_residual_streams S   3           (wide_residual.num_residuals)
wide_residual_max_forget 0.1         (wide_residual.retention.max_forget)
activation clamp scale   16.0        (squared_relu_tanh_clamp_scale)
unemb_logits_in_fp32     true -> head_dtype float32 (mistral.py:636-637)
wide_embedding           false       (embedding is NOT wide; repeated into streams)
```

### 1.1 Top-level dataflow

```
input_ids [T]
  |
  v
embed_tokens: VocabParallelEmbedding [262144, 3072]  (model.py:702-707, M:tok_embeddings.weight BF16)
  |  hidden_states [T, 3072] bf16      (NO embedding norm, NO embedding scale)
  v
residual_streams = hidden_states.repeat(1, 3)         (model.py:798)
  |  [T, 9216] bf16 -- stream s occupies columns [s*3072, (s+1)*3072)
  |  all three streams start IDENTICAL: streams[s] = embedding output
  v
40 fused decoder blocks (sequence in section 2)
  |  each block: read streams -> mixer -> write -> [read -> FFN/MoE -> write]
  v
final readout: mix = sum_s sigmoid(readout_logit[s]) * streams[s]   (model.py:766-768, 827-831)
  |
  v
norm: RMSNorm(3072, eps=1e-5)   (model.norm; M:norm.weight [3072] BF16)
  |  [T, 3072] bf16 -- this IS the model output; no further normalization exists
  v
lm_head: ParallelLMHead [262144, 3072]  (model.py:1058-1064; M:output.weight BF16)
  |  matmul performed in FLOAT32 (unemb_logits_in_fp32 -> head_dtype)
  v
logits [T, 262144] fp32 -- NO softcap (softmax_tanh_gating null -> soft_cap=None,
                          model.py:1067-1070), NO logit scale (scale=1.0 default)
```

### 1.2 Embedding init of the streams — exact

`model.py:790-798`:
```
hidden_states = embed_tokens(input_ids)          # [T, 3072] bf16
residual_streams = hidden_states.repeat(1, 3)    # [T, 9216]
```
`wide_embedding: false` means there is **no** per-stream embedding; the same vector
initializes all three streams. `residual_in_fp32` is unset -> streams are bf16
(`model.py:700`); the config supports fp32 streams but this checkpoint does not use it.

### 1.3 Final readout

The last block's write is fused with the final read (model.py:762-768):
```
WideRead(self.wide_residual_readout, self.norm)
```
`wide_residual_readout.read_logit` is a dedicated [3] fp32 parameter
(`wide_residual.py:439`; M: wide_residual_readout.read_logit [3] BF16 in checkpoint).
The output of the model forward **is the already-normed tensor** (model.py:827-831);
`lm_head` consumes it directly.

### 1.4 LM head / logits

- `tied_embeddings: false`; embedding and lm_head are independent [262144, 3072] tensors.
- `head_dtype=float32` (P:unemb_logits_in_fp32, mistral.py:636-637): hidden states and the
  lm_head weight are cast to fp32 for the matmul (`logits_processor.py:146-181`).
- `soft_cap=None` — no tanh softcap; `scale=1.0` — no logit scale.

---

## 2. Exact sublayer ordering

Pattern (P:hybrid_layer_pattern, length 72 — one char per *sublayer*):

```
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

Grammar (`common/layer_pattern.py:9-41`): `M` = GDP linear-attention mixer,
`*` = sparse full-attention mixer, `-` = dense FFN, `E` = MoE FFN.
A mixer starts a new block; an FFN char belongs to the mixer immediately before it;
a mixer followed by another mixer has no FFN. `num_hidden_layers` is remapped to the
number of **blocks** = 40 (`mistral.py:543`).

Block table (blk = block index in the engine; sub = sublayer indices in the 72-char pattern
and the checkpoint's `layers.N` numbering):

```
blk  mixer          ffn    sublayers (chars)      notes
 0   linear_attention dense [0,1]   (M -)         dense FFN 12288
 1   linear_attention dense [2,3]   (M -)         dense FFN 12288
 2   linear_attention none  [4]     (M)           mixer-only
 3   full_attention   moe   [5,6]   (* E)         DSA + MoE
 4   linear_attention moe   [7,8]   (M E)
 5   linear_attention moe   [9,10]  (M E)
 6   linear_attention none  [11]    (M)           mixer-only
 7   full_attention   moe   [12,13] (* E)         DSA + MoE
 8   linear_attention moe   [14,15] (M E)
 9   linear_attention moe   [16,17] (M E)
10   linear_attention moe   [18,19] (M E)
11   linear_attention none  [20]    (M)           mixer-only
12   full_attention   moe   [21,22] (* E)         DSA + MoE
13   linear_attention moe   [23,24] (M E)
14   linear_attention moe   [25,26] (M E)
15   linear_attention moe   [27,28] (M E)
16   linear_attention none  [29]    (M)           mixer-only
17   full_attention   moe   [30,31] (* E)         DSA + MoE
18   linear_attention moe   [32,33] (M E)
19   linear_attention moe   [34,35] (M E)
20   linear_attention moe   [36,37] (M E)
21   linear_attention none  [38]    (M)           mixer-only
22   full_attention   moe   [39,40] (* E)         DSA + MoE
23   linear_attention moe   [41,42] (M E)
24   linear_attention moe   [43,44] (M E)
25   linear_attention moe   [45,46] (M E)
26   linear_attention none  [47]    (M)           mixer-only
27   full_attention   moe   [48,49] (* E)         DSA + MoE
28   linear_attention moe   [50,51] (M E)
29   linear_attention moe   [52,53] (M E)
30   linear_attention moe   [54,55] (M E)
31   linear_attention none  [56]    (M)           mixer-only
32   full_attention   moe   [57,58] (* E)         DSA + MoE
33   linear_attention moe   [59,60] (M E)
34   linear_attention moe   [61,62] (M E)
35   linear_attention none  [63]    (M)           mixer-only
36   full_attention   moe   [64,65] (* E)         DSA + MoE
37   linear_attention moe   [66,67] (M E)
38   linear_attention dense [68,69] (M -)         dense FFN 12288
39   linear_attention dense [70,71] (M -)         dense FFN 12288
```

Totals: 32 GDP mixers, 8 sparse-MQA mixers, 28 MoE FFNs, 4 dense FFNs, 8 mixer-only blocks.
- Sparse attention sublayer positions: [5,12,21,30,39,48,57,64] -> block indices [3,7,12,17,22,27,32,36].
- **Every** full_attention block has a MoE FFN. Every attention block is immediately
  preceded by a mixer-only GDP block (the `M*` pairs at sublayers 4-5, 11-12, 20-21,
  29-30, 38-39, 47-48, 56-57, 63-64).
- Dense FFNs: blocks 0, 1, 38, 39 only.
- All 8 attention layers have their **own indexer**: `dsa.sharing` marks all 8 positions
  `"full"` (P:params.json line 32; parsed in mistral.py:618-634 to `index_topk_pattern` "F").

---

## 3. Per-block sublayer composition (the graph inside a block)

Each decoder block (`MistralLarge5DecoderLayer`, model.py:306-685) fuses one mixer plus
at most one FFN. Objects constructed per block (model.py:330-392):

```
input_layernorm          RMSNorm(3072, eps=1e-5)   (model.py:333)   <- "attention_norm" in ckpt
attention_wide_residual  WideResidualConnection(3, max_forget=0.1)   (model.py:334)
post_attention_layernorm RMSNorm(3072, eps=1e-5)   (model.py:340)   <- "ffn_norm", only if FFN
ffn_wide_residual        WideResidualConnection(3, 0.1)              (model.py:343), only if FFN
self_attn                MistralGDPAttention | MistralSparseMQAAttention
mlp                      MistralLatentMoE | ClampedReLU2FeedForward | None
```

Exact operation sequence (reference = single-GPU eager semantics; the Triton fused
kernels implement *exactly* this ordering, see §4.4):

```
---- block entry ------------------------------------------------------------------
reads at the CURRENT stream state (model.py:415-445, 476-477):
  mixer_read:    x_mix  = rmsnorm( mixread(attention_wide_residual.read_logit) )   [T,3072]
  if MoE block:  x_sc   = rmsnorm( scread(shortcut_wide_residual.read_logit) )     [T,3072]
  (both reads see the SAME pre-block stream state)

1. mixer_output = self_attn(x_mix)      [T, 3072]     (model.py:524-530)

2. attention write (uses attention_connection writer logits), fused with the
   FFN read which sees the POST-WRITE streams (model.py:569-575):
     streams'[s] = streams[s] * ret_att[s] + mixer_output * wr_att[s]   for s in 0..2
     ffn_input   = rmsnorm( mixread(ffn_wide_residual.read_logit, streams') )   [T,3072]

3. FFN:
   dense:  update = ClampedReLU2FeedForward(ffn_input)                 [T,3072]
   MoE:    update = shared_experts(ffn_input) + up(norm(experts(down(x_sc))))   [T,3072]
          (exact dataflow in section 6)

4. ffn write (uses ffn_connection writer logits), fused with the NEXT block's
   entry reads — or, for the last block, the final readout (model.py:679-685):
     streams''[s] = streams'[s] * ret_ffn[s] + update * wr_ffn[s]      for s in 0..2
```

For mixer-only blocks (8 blocks), steps 2-4 collapse: there is no FFN read/write; the
single mixer write happens through `attention_wide_residual` and is fused directly with
the next block's reads (model.py:673-685 — `connection` stays `attention_wide_residual`
because the `if self.mlp is not None` branch at line 550 is skipped).

Total writes per block: 2 for FFN blocks, 1 for mixer-only blocks. Across the network:
40 mixer writes + 32 FFN writes = 72 writes — exactly one per sublayer, matching the
72 writer triplets in the checkpoint (§9).

---

## 4. The wide residual mechanism — EXACT

### 4.1 Stream layout and dtype

```
residual_streams: [T, 9216] contiguous, bf16 (fp32 only if residual_in_fp32, unused here)
stream s        = columns [s*3072, (s+1)*3072)   (stream-major, NOT interleaved)
```
Layout proof: kernel reads `row_ptr + s*HIDDEN_SIZE` (wide_residual.py:177);
torch fallback `hidden_states.unflatten(-1, (num_residuals, -1))` (wide_residual.py:442,474).
Pipeline-parallel intermediate tensors are the full [T, 9216] stream tensor (model.py:210-231).

### 4.2 Parameters — all per-connection, all shape [3], fp32 in memory

```
WideResidualReadout:    read_logit      [3] fp32   (wide_residual.py:439)
WideResidualConnection: + write_logit   [3] fp32   (wide_residual.py:468)
                        + retention_logit [3] fp32 (wide_residual.py:469-471)
                        max_forget = 0.1 (scalar hyperparameter, shared by ALL connections)
```
Checkpoint stores them BF16; they are loaded into fp32 parameters. One scalar per stream,
shared across all 3072 hidden dims and all tokens.

### 4.3 The math (per token row, per stream s)

READ (`WideResidualReadout.read`, wide_residual.py:441-444; kernel lines 192-196):
```
alpha[s] = sigmoid(read_logit[s])                    # NO renormalization across streams
mix      = sum_{s=0..2} alpha[s] * streams[s]        # [3072]
normed   = RMSNorm(mix)                              # consumed by the sublayer
```

WRITE (`WideResidualConnection.write`, wide_residual.py:473-484; kernel lines 176-191):
```
w[s]   = 2 * sigmoid(write_logit[s])                 # range (0, 2)
r[s]   = 1 - max_forget * sigmoid(-retention_logit[s])   # range (0.9, 1.0) with max_forget=0.1
streams'[s] = streams[s] * r[s] + update * w[s]      # SAME update added to all 3 streams,
                                                     # scaled per-stream
```
Note the `-retention_logit` sign: retention increases as retention_logit increases.
`max_forget` bounds the per-write forgetting: each write can erase at most 10% of a stream.
`write_init_scale: 0.01` and `retention.init: 0.999` (P:params.json) are **training-time
initializations only** — they appear nowhere in the inference code; the checkpoint carries
trained logits. Only `max_forget` is inference-relevant.

With two pending updates (MoE blocks), they are summed first (kernel lines 168-173:
`update += extra_update`; fallback model.py:676-677 / wide_residual.py:524-525):
`streams'[s] = streams[s]*r[s] + (update_a + update_b) * w[s]`.

### 4.4 Fused write+read kernel semantics — the reference implementation

`mistral_large5_fused_wide_write_read_rms_norm` (wide_residual.py:115-237, registered at
426-430) performs in ONE pass, per token row, for each stream s in order 0,1,2:

```
x = load streams[row, s]                       # OLD value (bf16)
if WRITE:
    x = fp32(update[row]) * w[s] + fp32(x) * r[s]     # fused multiply-add in fp32
    x = cast(x, stream dtype)                          # rounds to bf16 HERE, per write
    store new_streams[row, s] = x
mix  += sigmoid(read_logit[s])  * fp32(x)      # reads see POST-WRITE values
mix2 += sigmoid(read_logit2[s]) * fp32(x)      # optional second read, same state
```

then RMSNorm(mix) in fp32 with output cast to the norm weight dtype (bf16)
(`_rms_norm_store`, lines 76-83). Up to two reads share one kernel (READ2) — used for
the (mixer, shortcut) read pair at MoE block entry. Optionally the normed output is
MXFP8-quantized in-kernel for the consumer GEMM (lines 84-112) — a numerics-only
optimization; the bf16 semantics are as above.

**Critical ordering guarantee**: a fused write+read reads the *post-write* streams.
Chaining therefore reproduces exact sequential semantics: each sublayer's input read
sees the effect of every preceding write in graph order. The cross-block fusion
(`next_wide_reads`, model.py:757-768) is performance-only.

Torch fallback (`wide_residual.py:514-528`) — same math, with coefficients cast to the
stream dtype before the multiply (an acceptable-but-not-bitexact variant; the Triton
kernel is the NVIDIA reference).

### 4.5 Which connection object is used where — exact inventory

Per block with FFN (32 blocks):
```
connection                 read used for                     write used for
attention_wide_residual    mixer input (input_layernorm)     mixer output
ffn_wide_residual          FFN input (post_attention_layernorm)  FFN output
```
Per mixer-only block (8 blocks): only `attention_wide_residual`, both roles.
MoE blocks additionally have `shortcut_wide_residual` — a `WideResidualReadout`
(**read-only**, no write/retention logits) for the routed-expert input (§6).
Final: one more readout `wide_residual_readout` (read-only) + `norm`.

Total per-model parameter counts: 40 attention connection triplets + 32 ffn connection
triplets + 28 shortcut read logits + 1 final readout logit — all [3].

---

## 5. Norm positions — exact inventory

| Norm | Type | Width | eps | Where applied | Checkpoint name |
|---|---|---|---|---|---|
| input_layernorm | RMSNorm | 3072 | 1e-5 | after mixer-read mix, before mixer projections | `layers.N.attention_norm.weight` |
| post_attention_layernorm | RMSNorm | 3072 | 1e-5 | after ffn-read mix, before FFN/shared-expert w1 | `layers.N.ffn_norm.weight` |
| shortcut_norm | RMSNorm | 3072 | 1e-5 | after shortcut-read mix, before router gate AND routed down-proj | `layers.N.shortcut_moe_pre_norm.weight` |
| final norm | RMSNorm | 3072 | 1e-5 | after final readout mix, before lm_head | `norm.weight` |
| GDP o_norm | RMSNorm**Gated** | 1536 (=24×64), groups of 64 | 1e-5 | inside GDP, see §7.1 | `layers.N.attention.o_norm.weight` |
| routed_expert_norm | RMSNorm | 768 (latent) | 1e-5 | on summed routed-expert output, before up-proj | `layers.N.routed_expert_norm.weight` |
| indexer q_input_norm | **LayerNorm with bias** | 3072 | 1e-6 | on indexer input before wq_b | `layers.N.attention.indexer.q_input_norm.{weight,bias}` |
| indexer k_norm | **LayerNorm with bias** | 128 | 1e-6 | on indexer keys before cache write | `layers.N.attention.indexer.k_norm.{weight,bias}` |

RMSNorm formula (kernel wide_residual.py:76-83): `out = x * rsqrt(mean(x^2) + eps) * w`,
computed in fp32, no mean subtraction, no bias. The two indexer LayerNorms are the only
biased, mean-centering norms in the model.

Weight mapping proof: `model.py:245-250` — `attention_norm.` -> `input_layernorm.`,
`ffn_norm.` -> `post_attention_layernorm.`, `shortcut_moe_pre_norm.` -> `mlp.shortcut_norm.`.

Every sublayer is pre-normed through its readout mix — there is **no** un-normed residual
add anywhere; the streams themselves carry the residual information and are never normed
in-place.

---

## 6. "Shortcut" MoE — exact dataflow

(MistralLatentMoE, moe.py:277-453; wiring model.py:436-445, 549-667.)

The MoE in ML5 is a **latent** MoE with a **shortcut input**: the routed-expert branch
does **not** read the post-mixer FFN input. It reads the streams at *block entry* — the
same stream state the mixer reads — through its own dedicated readout. It "shortcuts"
around the mixer + shared-expert chain. Structure:

```
                         block-entry streams state
                                   |
        +----------------------------+---------------------------+
        |                                                        |
 mixer_read (attention conn)                          shortcut_read (shortcut conn)
 input_layernorm -> x_mix                             shortcut_norm -> x_sc   [T,3072] bf16
        |                                                        |
        v                                            +-----------+------------+
   [mixer: GDP or DSA]                               |                        |
        |                                     gate: GateLinear          routed_expert_down_proj:
        v                                     [512,3072] BF16,          ReplicatedLinear [768,3072]
 attention write                               fp32 compute               |
        |                                        |                        v
        v                                        v                    routed_input [T,768]
 ffn_read (ffn conn)                     router_logits [T,512] fp32          |
 post_attention_layernorm                      |                            v
        |                              sigmoid-bias top-k routing:          v
        v                              keys = sigmoid(logits) + bias  FusedMoE (512 experts,
 shared_experts:                       (router_bias_space="score"),   latent: 768 -> 4096
 ClampedReLU2FeedForward               top-10 of 512,                 -> activation -> 768)
 3072 -> 4096 -> 3072                  weights = sigmoid(logits[sel])      |
        |                              w = w/sum(w) * 3.16                 v
        |                              (moe.py:52-192)              weighted sum [T,768]
        |                                                                 |
        |                                                       routed_expert_norm (RMSNorm 768)
        |                                                                 |
        |                                                       routed_expert_up_proj [3072,768]
        |                                                                 |
        +-------------------------> (+) <---------------------------------+
                                      |
                          update = shared_output + routed_output   [T,3072]
                                      |
                              ffn write (single write)
```

Hard facts:

1. The shortcut read happens **at block entry**, fused with the mixer read
   (model.py:415-445: `input_reads()` returns `(mixer_read, shortcut_read)`).
   Its input is `rmsnorm(mix)` with `shortcut_wide_residual.read_logit` + `shortcut_norm`.
2. **Both** the router gate and the down-projection consume this same normed shortcut
   tensor (moe.py:445-446: `gate(router_input)`, `routed_expert_down_proj(down_proj_input)`;
   the two are the same bf16 tensor modulo optional MXFP8 quantization of the latter).
3. Router (moe.py:154-192): logits fp32 [T,512]; scoring is sigmoid; the load-balancing
   bias is added **in score space** (P:router_bias_space="score"): `keys = sigmoid(logits) + bias`;
   top-k selection over keys with k=10; weights are the *un-biased* sigmoid scores of the
   selected experts, renormalized to sum 1 and multiplied by `routed_scale = 3.16`
   (`renorm_strategy: NORMALIZED_SIGMOID`, `norm_topk_prob=True`, `RoutedScaleMode.ROUTER`
   moe.py:367 — the scale is inside the router weights, not applied again later).
   `router_biases` [512] fp32 exist in the checkpoint (M:layers.N.router_biases F32).
   NaN keys are mapped to +inf in the kernel (moe.py:75) — an artifact of bitonic sort, not semantics.
4. Expert inputs/outputs live in the **latent** space of width 768 (P:moe.expert_latent_dim),
   *not* the model width. `num_experts=512`, `num_experts_per_tok=10`, `expert_hidden_dim=4096`.
5. Each routed expert is a **non-gated** two-matrix FFN: `h = clamped_relu2(x @ w1.T)` then
   `h @ w2.T`; activation `CLAMPED_RELU2_NO_MUL` (moe.py:364, ckpt_names=("w1","w2",None)).
   Checkpoint per expert: `w1.weight [4096, 384] U8` = mxfp4-packed [4096, 768],
   `w1.weight_scale [4096, 24] U8` (UE8M0, 768/32 blocks); `w2.weight [768, 2048] U8` =
   packed [768, 4096], scale [768, 128].
6. `routed_expert_norm` is applied to the **combined** expert output (after the weighted
   sum), before the up-projection (moe.py:450-451) — P:expert_latent_rms_norm=true.
7. `shared_experts` (moe.py:374-381) is a dense `ClampedReLU2FeedForward` with
   intermediate = `moe_intermediate_size * num_shared_experts` = 4096*1 — it reads the
   **post-mixer ffn_input**, *not* the shortcut. `num_shared_experts=1` sizes it; it is
   not a separate routed expert.
8. The two branches are combined by plain addition and written **once** through the ffn
   connection (model.py:664-685). Order of addition is irrelevant; fp32 accumulation in kernel.
9. `shortcut_moe_pos1: true` (P) is validated as a hard requirement (mistral.py:523) — it
   describes the checkpoint storage convention (MoE params at the mixer sublayer index), §9.
10. `sp_residual.py` — despite the user's guess — is **not** the shortcut. It is the
    sequence-parallel (TP-sharded streams) execution path for large prefills on SM100
    (`sp_residual.py:1-19`), a semantics-preserving distribution optimization: identical
    math, rows sharded across ranks, GEMM+reduce-scatter fusion. An engine without tensor
    parallelism can ignore it entirely. Same for `all_reduce_wide_residual.py` — a fused
    TP all-reduce + wide-write/read kernel, distributed-only, mathematically identical to
    `all_reduce(update)` followed by §4.4 (`all_reduce_wide_residual.py:1-11`).

---

## 7. Sublayer internals — shapes and formulas

### 7.1 GDP linear attention (32 blocks) — MistralGDPAttention, gdp.py:684-1573

Config (P:gdp): `n_qk_heads = n_v_heads = 24`, `qk_head_dim = 128`, `v_head_dim = 64`,
`conv_kernel_size = 4`, `num_householder = 3`, softplus decay, no decay lower bound.

Projections — all read the mixer input x_mix [T,3072] (checkpoint shapes from M:layers.0):
```
wqkv_gate = MergedColumnParallel:                       (gdp.py:723-738)
  q    = x @ wq.T      [T, 3072]   wq [3072,3072]   = 24 heads x 128
  k    = x @ wk.T      [T, 9216]   wk [9216,3072]   = 24 heads x 3 householder x 128
  v    = x @ wv.T      [T, 4608]   wv [4608,3072]   = 24 heads x 3 householder x 64
  gate = x @ wo_gate.T [T, 1536]   wo_gate [1536,3072] = 24 x 64 (the output gate)
w_decay_beta (BF16, unquantized):                       (gdp.py:742-748)
  decay_logits = x @ w_decay.T [T, 24]   w_decay [24,3072]
  beta_logits  = x @ w_beta.T  [T, 72]   w_beta  [72,3072]  = 24 x 3
```

Computation:
```
1. causal depthwise conv1d, kernel 4, SiLU activation, over q/k/v channels
   (q_conv1d [3072,4], k_conv1d [9216,4], v_conv1d [4608,4]; gdp.py:779-785, 1313-1324)
2. per-token scalars (fp32, gdp.py:672-681, 930-936):
     log_decay g[t,h] = -exp(A_log[h]) * softplus(decay_logits[t,h] + dt_bias[h])   h in 0..23
     beta[t,h,i]      = sigmoid(beta_logits[t,h,i])                                 i in 0..2
   A_log, dt_bias: [24] fp32 parameters (gdp.py:786-791)
3. gated delta-product recurrence per head h, state S [64, 128] fp32
   (value_dim x key_dim, rows = values; gdp.py:868-888). k,q L2-normalized per head
   inside the kernel (use_qk_l2norm_in_kernel=True, gdp.py:200, 351, 509).
   per token t:  S <- exp(g[t,h]) * S                (decay applied ONCE per token)
     then 3 consecutive Householder delta-rule steps i = 0,1,2 with no further decay:
        S <- S + beta[t,h,i] * (v[t,h,i] - S @ k[t,h,i]) outer k[t,h,i]
        i.e.  S <- S (I - beta k k^T) + beta v k^T   with k = k[t,h,i] [128],
             v = v[t,h,i] [64], beta = beta[t,h,i] scalar
        (the householder updates run as consecutive steps of the delta rule,
         gdp.py:122-147, 169-203)
     then the output is read ONCE, after the token's own 3 updates:
        o[t,h] = S @ q[t,h]    in value space, [64] -> output [T, 24, 64]
     ("Only the first step applies the token's decay… Only the last step reads the
      state with q", gdp.py:129-135.)
   NOTE: implement the exact numerics of a gated delta rule kernel reference; the state
   is fp32, conv state bf16 (gdp.py:890-902).
4. output gate + norm (gdp.py:792-798, 1572):
     o = RMSNormGated(o, gate)  with norm_before_gate=False:
         o = groupRMSNorm(o * silu(gate), groups of head_v_dim=64) * weight
     weight [1536], eps 1e-5  (layernorm.py:294-325)
5. o_proj: [1536] -> [3072]   wo [3072,1536]   (gdp.py:767-775)
```
Positions are explicitly unused (gdp.py:1532-1534). The mixer output is [T, 3072].

### 7.2 Sparse MQA attention (8 blocks) — MistralSparseMQAAttention, sparse_mqa.py:718-813

```
Config: 16 q heads, 1 KV head, head_dim 256, v_head_dim 256, scale = 256^-0.5 = 0.0625
        (sparse_mqa.py:735-757). NOPE — no positional encoding whatsoever.
qkv_proj: x_mix -> q [T,4096], k [T,256], v [T,256]        (sparse_mqa.py:740-756)
  ckpt: wq [4096,3072], wk [256,3072], wv [256,3072] (MXFP8-quantized in ckpt)
indexer (own per layer, all 8 layers "full"): runs on the SAME normed input x_mix
  (sparse_mqa.py:803-810) — see 7.3. It fills topk_indices [T, 2048] int32,
  request-relative positions, -1 padded (sparse_mqa.py:3-8).
attention: standard softmax attention but ONLY over the selected positions:
  out[t,h] = sum_{j in topk(t)} softmax_j(q[t,h] . k[j] * 0.0625) * v[j]
  causal by construction (indexer never selects future positions), no softmax scale
  other than 0.0625, no qk-norm, no gate, no sliding window, no softcap
  (rejected explicitly: sparse_mqa.py:446-451)
K and V are cached per token as one interleaved [K|V] row of 512 values
  (bf16, or fp8_ds_mla 528 bytes/row with per-128 power-of-two scales —
   sparse_mqa.py:13-19; P:dsa.fp8_kv_cache=true)
o_proj: [T, 16*256=4096] -> [T, 3072]   wo [3072,4096]     (sparse_mqa.py:759-767)
```

### 7.3 DSA indexer (inside each of the 8 attention blocks) — MistralLarge5Indexer, indexer.py:570-704

```
config: n_heads = 4, head_dim = 128, topk = 2048, fp8 indexer cache, NoPE,
        norm_eps 1e-6, weights_scale = 128^-0.5 * 4^-0.5   (indexer.py:585-625)
input: the SAME bf16 normed mixer input x_mix (NOT quantized)
q_in    = LayerNorm(x_mix)             biased, eps 1e-6    (indexer.py:608,658)
q       = q_in @ wq_b.T -> [T, 4, 128]          wq_b [512,3072]
kw      = x_mix @ wk_weights_proj.T             wk [128,3072] + weights_proj [4,3072]
k, w    = split -> k [T,128], weights [T,4]     (indexer.py:616-624, 661-662)
k       = LayerNorm(k) per-position, biased, eps 1e-6      (indexer.py:624, 685)
cache:  k written to per-position indexer cache (fp8 + ue8m0 scales)
score:  for each query token t and cache position s (causal: s <= t):
          score(t,s) = sum_{h=0..3} weights[t,h] * relu(q[t,h] . k[s])
        scaled by weights_scale — the standard DSA lightning-indexer formula
        (weights per head multiply per-head q·k logits; relu commutes with unit scales,
         deep_gemm.py:723; kernel interface indexer.py:657-704)
select: top 2048 positions per query token -> topk_indices_buffer [T,2048] int32,
        -1 padded (shared buffer across layers, consumed immediately by the layer's
        own attention; model.py:711-719)
```
Head-count padding to 32 for fp8 kernels is an implementation detail (indexer.py:589-591).

### 7.4 Dense FFN (blocks 0,1,38,39) — ClampedReLU2FeedForward, mlp.py:72-109

```
h = ffn_input @ w1.T            [T, 12288]   w1 [12288, 3072]  (intermediate = hidden_dim)
a = relu(16 * tanh(h / 16))^2   — tanh clamp in fp32 then cast to bf16 BEFORE relu+square:
                                  clamped = 16*tanh(h.float()/16); clamped = bf16(clamped);
                                  a = relu(clamped)^2            (moe.py:195-199, mlp.py:32-35)
out = a @ w2.T                  [T, 3072]    w2 [3072, 12288]
NON-GATED: there is no w3 / no gate multiply. Same activation inside MoE experts and
shared experts (widths 4096 there).
```

### 7.5 MoE — see section 6.

---

## 8. Positional encoding — NONE (verified)

- `rope_theta: 10000.0`, `max_position_embeddings: 1048576` exist in params.json but are
  **never consumed**: sparse attention is NoPE (sparse_mqa.py:719 class docstring),
  `dsa.rope_head_dim: 0`, the indexer is NoPE (indexer.py:571), GDP ignores positions
  (gdp.py:1534 `del positions`), `yarn: null`, `lerope: false`, `nope: "nope"` validated
  at mistral.py:522.
- The `positions` tensor passed through the model is dead weight except inside vision.
  Positional information enters only through the GDP recurrence ordering, the causal
  conv1d, and causal indexer/attention masking.
- Consequence for the engine: implement NO rotary, NO YaRN, NO position-dependent scaling.
  KV cache positions matter only for causality.

---

## 9. Checkpoint layout contract (consolidated Mistral format)

- Tensor naming: `layers.N.*` where N is the **sublayer** index in the 72-char pattern.
  vLLM maps sublayer -> block with `blocks_of_sublayers` (layer_pattern.py:44-52) and
  renames (model.py:234-303).
- **MoE consolidation**: all MoE-block parameters — experts, gate, router_biases,
  shared_experts, routed_expert_{down,norm,up}, ffn_connection, ffn_norm,
  shortcut_moe_reader, shortcut_moe_pre_norm — live under the **mixer's** sublayer index.
  The MoE FFN positions (6, 8, 10, 13, …) contain **zero tensors** (verified in M:
  sublayer 5 holds 2083 tensors incl. all experts; sublayer 6 holds none).
  Dense FFNs DO sit at their own positions 1, 3, 69, 71 as `ffn.ffn.w1/w2`.
- Connection tensors per mixer sublayer: `attention_connection.reader.read_logit [3]`,
  `attention_connection.writer.write_logit [3]`,
  `attention_connection.writer.discount.retention_logit [3]` — all 40 mixer positions.
  Per FFN sublayer: same triple under `ffn_connection.*` — present at the 32 FFH-bearing
  positions **as indexed by their block's mixer position for MoE blocks** (i.e. at the
  same consolidated index). Shortcut: `shortcut_moe_reader.read_logit [3]` only — 28 positions.
  (Verified in M: `attention_connection` at 40 positions [0,2,4,5,7,9,11,…,70],
  `ffn_connection` at 32 positions, `shortcut_moe_reader` at 28 positions — the MoE ones
  coinciding with mixer positions 5,7,9,12,14,…).
  Legacy alias accepted: `attention_reader.` / `_reader.` prefix form (model.py:120-124).
- Globals: `tok_embeddings.weight` [262144,3072] BF16, `output.weight` [262144,3072] BF16,
  `norm.weight` [3072] BF16, `wide_residual_readout.read_logit` [3] BF16.
  `mtp_*` (multi-token-prediction draft) and `vision_*`/`mm_embeddings.*` tensors exist in
  the checkpoint but are outside the text model graph; the loader drops them
  (model.py:278-281).
- Quantization in checkpoint: attention (sparse-MQA) wq/wk/wv/wo, dense-FFN w1/w2,
  shared-expert w1/w2, indexer wq_b are stored as BF16 + fp32 `qscale_weight` [out, in/32]
  pairs and converted to MXFP8 (e4m3 + UE8M0, 1x32 blocks) at load (model.py:152-207,
  910-1031). Routed experts are pre-packed MXFP4 (P:converted.PackMxfp4RoutedExperts).
  GDP projections, conv1d, router gate, routed down/up projections, indexer wk/weights_proj
  are plain BF16. **An engine may implement everything in bf16/fp32 as long as numerics
  match; quantization is a precision contract, not a graph contract.**

---

## 10. End-to-end pseudocode (reference semantics, bf16)

```
def ml5_forward(input_ids):
    x = embed[input_ids]                       # [T,3072]
    S = concat([x, x, x], dim=-1)              # [T,9216], 3 identical streams

    for block in 40 blocks:                    # order of section 2
        # -- entry reads (post previous-write state) --
        mix_a = sum_s sigmoid(att_rd[s]) * S[s]
        x_mix = rmsnorm(mix_a, gamma=input_layernorm)
        if block.is_moe:
            mix_sc = sum_s sigmoid(sc_rd[s]) * S[s]   # SAME stream state as mix_a
            x_sc  = rmsnorm(mix_sc, gamma=shortcut_norm)

        # -- mixer --
        m = gdp(x_mix) if block.linear else sparse_mqa(x_mix)    # [T,3072]

        # -- attention write --
        for s in 0..2:
            S[s] = S[s] * (1 - 0.1*sigmoid(-att_ret[s])) + m * (2*sigmoid(att_wr[s]))

        if not block.has_ffn:
            continue                           # mixer-only block: done

        # -- ffn read (POST-mixer-write state) --
        mix_f = sum_s sigmoid(ffn_rd[s]) * S[s]
        x_ffn = rmsnorm(mix_f, gamma=post_attention_layernorm)

        if block.dense:
            u = dense_ffn(x_ffn)               # 3072->12288->3072 clamped_relu2
        else:  # MoE
            shared = shared_experts(x_ffn)     # 3072->4096->3072 clamped_relu2
            logits = gate(x_sc)                # fp32 [T,512]
            wsel, ids = sigmoid_bias_topk(logits, router_biases, k=10, scale=3.16)
            lat = x_sc @ down.T                # [T,768]
            r = sum_{e in ids} wsel_e * expert_e(lat)      # latent 768-space
            r = rmsnorm(r, gamma=routed_expert_norm) @ up.T          # [T,3072]
            u = shared + r

        # -- ffn write --
        for s in 0..2:
            S[s] = S[s] * (1 - 0.1*sigmoid(-ffn_ret[s])) + u * (2*sigmoid(ffn_wr[s]))

    # -- final readout --
    mix = sum_s sigmoid(readout_rd[s]) * S[s]
    h = rmsnorm(mix, gamma=final_norm)         # [T,3072]
    return fp32(h) @ fp32(output_weight).T     # [T,262144] fp32 logits
```

Precision notes: stream writes round to bf16 after each write (fp32 fused multiply-add
inside); reads accumulate in fp32; RMSNorms compute in fp32 and output bf16; router in
fp32; GDP decay/beta/state in fp32; logits in fp32.

---

## 11. GRAPH-REQUIREMENTS checklist for an implementing engine

```
[ ] 1.  3 residual streams of width 3072 laid out stream-major in a [T, 9216] tensor,
        initialized as 3 IDENTICAL copies of the token embedding. No embedding norm/scale.
[ ] 2.  Exact block sequence of section 2: 40 blocks; mixer type, FFN type, and the 8
        mixer-only blocks at [2,6,11,16,21,26,31,35] exactly as tabulated.
[ ] 3.  Per-write update rule per stream s: x_s <- x_s * (1 - 0.1*sigmoid(-ret[s]))
        + update * (2*sigmoid(wr[s])); the SAME update vector is written to all three
        streams with per-stream scalar write/retention; write rounding to stream dtype
        after each write; max_forget = 0.1 hardcoded into the formula.
[ ] 4.  Read rule: mix = sum_s sigmoid(rd[s]) * x_s — sigmoid, unnormalized, then RMSNorm.
        Every sublayer input is produced this way; there is no plain residual bypass.
[ ] 5.  Read-after-write ordering: a sublayer's FFN read observes the mixer write of its
        own block; each block-entry read observes all previous blocks' writes. Total
        order = 72 sublayer writes in pattern order.
[ ] 6.  MoE shortcut: router gate AND latent down-projection read the BLOCK-ENTRY stream
        state through shortcut_moe_reader.read_logit + shortcut_moe_pre_norm (RMSNorm 3072,
        eps 1e-5) — NOT the post-mixer FFN input. Shared expert reads the post-mixer
        ffn input. Routed + shared outputs summed, written once via the ffn connection.
        Shortcut readout has NO writer.
[ ] 7.  MoE routing exactly: fp32 gate logits; keys = sigmoid(logits) + bias (score space);
        top-10 of 512 by keys; weights = sigmoid(logits) at selected ids, renormalized
        to sum 1, scaled x3.16. No expert groups. No aux loss in inference.
[ ] 8.  Latent MoE geometry: down 3072->768, experts 768->4096->768 non-gated
        clamped-squared-ReLU, RMSNorm(768) on the combined output, up 768->3072.
        Shared expert 3072->4096->3072 same activation. Clamp: relu(16*tanh(x/16))^2
        with the bf16 rounding point AFTER the tanh clamp.
[ ] 9.  Dense FFNs only in blocks 0,1,38,39: 3072->12288->3072, same non-gated activation.
[ ] 10. GDP mixers in all 32 linear blocks: qkv+gate merged projection (3072 -> 3072+9216
        +4608+1536), separate small w_decay [24] / w_beta [72] projections, causal
        depthwise conv1d k=4 with SiLU on q/k/v, fp32 softplus decay
        -exp(A_log)*softplus(d+bias), sigmoid beta in fp32, 3 Householder delta-rule
        updates per token with decay applied once, L2-normalized q/k, fp32 state
        [24,64,128], output gate via group RMSNormGated(64) applied as norm(x*silu(gate)),
        o_proj 1536->3072. NO positions.
[ ] 11. Sparse attention in blocks [3,7,12,17,22,27,32,36]: MQA 16 heads x 256, 1 KV head,
        NoPE, scale 0.0625, top-2048 token selection by the layer's OWN indexer, softmax
        attention over exactly those positions, o_proj 4096->3072. No qk-norm, no gate,
        no sliding window, no softcap.
[ ] 12. Indexer per attention layer: biased LayerNorm(3072,1e-6) -> wq_b [512,3072] ->
        4 heads x 128; shared k = LayerNorm(x @ wk.T) 128-dim biased; per-head weights
        [T,4]; causal top-2048 selection with score sum_h w_h * relu(q_h . k_s);
        fp8 indexer K cache. Output int32 positions, -1 padded.
[ ] 13. NO positional encoding of any kind anywhere in the text model (NoPE): no RoPE,
        no YaRN, no positional scaling. rope_theta in params.json is dead config.
[ ] 14. Norms exactly as tabled in section 5: RMSNorm eps 1e-5 everywhere except the two
        biased LayerNorms (eps 1e-6) inside the indexer.
[ ] 15. Final readout: dedicated read_logit [3] + final RMSNorm; then untied lm_head
        [262144, 3072]; logits computed in fp32; NO softcap, NO logit scale.
[ ] 16. Weight loading per section 9: MoE params consolidated at mixer sublayer indices;
        dense FFNs at their own positions; connection triplets [3] per sublayer;
        shortcut reader read-only. mtp_* and vision tensors excluded from the text graph.
[ ] 17. Dtype contract: bf16 activations/streams, fp32 for router, GDP decay/beta/state,
        wide-residual read/write internal math, logits. Checkpoint MXFP8/MXFP4
        quantization is a precision optimization, not part of the graph contract.
[ ] 18. Distribution features are OPTIONAL and semantics-preserving: sp_residual
        (sequence-parallel streams) and fused all-reduce wide residual are TP-only
        fusions of exactly the math above.
```

---

## Appendix A — file map

```
model.py                 block construction, forward sequencing, weight-name mapping
wide_residual.py         stream read/write math + fused Triton kernel (reference numerics)
moe.py                   latent shortcut MoE, router, clamped relu^2
mlp.py                   dense clamped-ReLU^2 FFN
gdp.py                   GDP linear attention (projections, conv, delta-product, gated norm)
sparse_mqa.py            sparse MQA attention layer + backend
indexer.py               DSA lightning indexer
sp_residual.py           sequence-parallel execution (distributed only; NOT the shortcut)
all_reduce_wide_residual.py  fused TP all-reduce + wide write/read (distributed only)
../common/layer_pattern.py   hybrid pattern grammar
transformers_utils/configs/mistral.py:500-647   params.json -> engine config mapping
```
