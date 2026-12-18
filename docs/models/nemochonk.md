# NemoChonk-Nano-95B-A7B-Preview

Mistral's **NemoChonk Nano 95B-A7B** (Mistral 5 Nano, preview weights). **Tier-2 integration status**: the pack loader,
the 40-block wide-residual graph structure, the memory plan, the serving dialect skeleton and a width-one serial
forward path over the validated kernel lanes are wired. The forward path is correctness-first: experts stream one
blob per selection from system RAM over the bus, prefill is the serial decode step repeated, and the whole thing
is a validation vehicle, not a serving configuration — end-to-end oracle parity validation is pending, see
`.track/ACTIVE-STATUS.md` in the integration workspace. Runs with the same command
as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

Build it from the official checkpoint with the model's own converter
(`tools/convert/checkpoint_nemochonk.py`, registered in `tools/convert/convert.py`):

```sh
python3 tools/convert/convert.py \
  --checkpoint ./NemoChonk-Nano-95B-A7B-Preview \
  --out models/nemochonk.basalt \
  --workers 16
```

- Routed experts (28 MoE blocks × 512 experts, `44.6 GiB`): packed bit for bit as ggml `MXFP4` (`type 39`), the
  non-gated latent pair - each blob is the up projection's rows (768→4096) then the down projection's rows (4096→768).
- Dense projections (`gguf`, `9.7 GiB`): every non-expert tensor as raw `BF16`; the scaled-BF16 projections carry their
  exact fp32 `<base>.qscale_weight [out, in/32]` scale tables beside them; router biases and the qscale tables as `F32`.
- The shared MTP draft layer (`mtp/gguf` + `mtp/experts`) and the Pixtral-style vision tower (`vision/mmproj`) are
  carried as GGUF images; their runtime is Tier-3.

## Architecture

The `nemochonk` architecture (code in `src/models/nemochonk/`): 40 engine blocks over the 72-sublayer hybrid pattern
`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
(`M` = GDP linear-attention mixer, `*` = sparse-MQA mixer, `-` = dense FFN, `E` = MoE FFN), a three-stream wide residual,
and no positional encoding anywhere:

- **Wide residual:** three residual streams of width 3072. Every sublayer reads an unnormalized sigmoid mix of the
  streams (RMSNorm on the mix) and writes one update vector to every stream, scaled per stream by `2·sigmoid(write_logit)`
  with a bounded decay `1 - 0.1·sigmoid(-retention_logit)`; the final logits come from a dedicated readout.
- **Mixers:** 32× GDP linear attention (24 heads, key 128 / value 64, 3 Householder reflections, causal conv width 4,
  fp32 recurrent state per sequence) and 8× sparse-MQA attention (16×256 heads, one KV head, fp8 KV rows with a
  top-2048 Lightning-style indexer, blocks 3, 7, 12, 17, 22, 27, 32, 36).
- **MoE (28 blocks):** 512 routed experts, top-10, in the 768-wide latent space, non-gated with the clamped activation
  `relu(16·tanh(x/16))²`, plus one shared expert. The router and the routed down-projection read a dedicated read-only
  shortcut mix of the streams; the shared expert reads the post-mixer FFN input. Router keys are `sigmoid(logits) + bias`
  in fp32, weights renormalized and scaled by 3.16.
- **Dense FFN:** blocks 0, 1, 38, 39, 3072→12288→3072 with the same clamped activation.
- **Head:** untied embedding and output, the head matmul in fp32, no softcap.

## Flags

`--kv fp8` (the default) or `--kv bf16` for the attention caches; `--kv-pool`, `--max-context`, `--max-running` as
usual. Speculative decoding is off in the skeleton (the MTP drafter is Tier-3 work).
