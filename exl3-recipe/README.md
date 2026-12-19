# Recipe: a 95B-class MoE on a 16 GB GPU — Mistral 5 Nano with EXL3 experts

The current serving engine is the **`mistral5-exl3` branch of this repository**: upstream Basalt v0.9 plus
our type-166 EXL3 expert port, including the non-gated relu² variant that the production NemoChonk-95B
quantization uses. This directory is the recipe that produced it — the conversion pipeline, the pack splice
tool, the validation harness, and the production config. It is what lets a **95B-parameter mixture-of-experts
model run at interactive speed on a single 16 GB consumer GPU with system RAM holding the cold experts** —
no multi-GPU, no cloud. (`main` remains the original v0.8-based fork engine, kept as the rollback state.)

Validated on an RTX 5080 (16 GB) + 64 GB RAM, Windows 11, 2026-12-19.

## Numbers first

| measure | this recipe | notes |
|---|---:|---|
| decode, spec depth 4, solo | **228.8 tok/s** | MTP drafting, repetitive-text workload |
| decode raw, solo | 119.2 tok/s | no speculation |
| prefill | **~1625 tok/s** | EXL3 density halves the PCIe streaming that dominates prefill |
| decode during a 32k prefill | 240–390 chars/s | **zero starvation** — the multi-client point |
| 4-way concurrent | ~50 tok/s per slot, ~196 aggregate | uniform across slots |
| model footprint | 42.6 GiB pack | ~13.3 GiB on card, rest in RAM, nothing on SSD |

Reference points on the same machine: the pre-migration fork engine decoded at ~104 raw/~140 spec with
412 tok/s prefill and decode starvation during any concurrent prefill. A 35B-A3B dense-ish MoE
(Qwen4 NVFP4) is still ~2× faster at concurrency — this recipe is the *quality-per-memory* play, not the
throughput one.

## Why it works

Mistral 5 Nano is a 512-expert-per-layer MoE with ~7B active parameters. The dense trunk and the hot
experts fit in 16 GB easily — the problem is the ~30+ GiB of cold experts. The architecture that makes
it interactive:

1. **EXL3 trellis quantization of the experts** (type 166 = K=3, non-gated relu² experts,
   768×4096 geometry): ~2.3 MiB per expert instead of ~3.5 MiB MXFP4 — more experts on card, less RAM
   traffic, less PCIe streaming at prefill.
2. **The CPU pool evaluates RAM-resident experts in parallel with GPU compute** instead of streaming
   them over PCIe at use time. An AVX-512 host CPU chews through the trellis rows while the GPU runs
   the mixer, shared experts, and the on-card experts. Cold-expert latency hides almost entirely.
3. **Dynamic LRU expert cache** moves hot experts onto the card as traffic shifts.
4. **Upstream v0.9 scheduler**: prefill no longer starves decode — concurrent clients stay interactive
   during someone else's 32k-token ingestion.

## Using it

You need: a basalt pack whose expert tensors are EXL3 type-166 (non-gated relu², gate/up fused as one
w1 matrix) — either converted per the EXL3 format or spliced as below — and this branch built per
`docs/building.md` (Windows + CUDA 13 + MSVC here; Linux works too).

```
basalt.exe serve --config production.json
```

```json
{
  "version": 2,
  "models": [
    {
      "model": "C:/models/basalt-upstream/Mistral-5-Nano-Preview-EXL3.basalt",
      "alias": "nemochonk-95b-exl3",
      "kv": "fp8",
      "max-context": 262144,
      "max-running": 4,
      "spec": 4,
      "vram-reserve-mib": 2048
    }
  ],
  "server": { "port": 8080 }
}
```

Notes on the knobs:

- `spec` is a **depth**: 0 disables drafting, 4 is the useful default. spec=1 is nearly worthless.
- `kv`: upstream supports fp8/int8 only. fp8 at 262k context is the memory watch-item — keep
  `vram-reserve-mib 2048`.
- `max-running 4` is conservative; the binding constraint is KV memory, not experts.

### Pack splicing (what we actually did)

The production pack was **spliced**: the dense trunk of an upstream-mistral5 MXFP4 conversion plus the
type-166 expert sections transplanted byte-verbatim from a fork-format pack (the expert blob layout is
upstream-native already — the fork never invented it). Everything is in this directory:
[`splice_exl3_pack.py`](splice_exl3_pack.py) (the transplant), [`inspect_pack.py`](inspect_pack.py)
(pack section inspector), [`convert_exl3_pack.py`](convert_exl3_pack.py) (the original fork-format
conversion pipeline), [`BLOB-LAYOUT.md`](BLOB-LAYOUT.md) (the authoritative byte map),
[`validate/`](validate/) (GPU/CPU kernel parity harness and serving parity/concurrency runners), and
[`configs/`](configs/) (the production config above as a file).

## The blob format, for implementers

Each non-gated type-166 expert blob: `[w1.trellis | w2.trellis | mul1×2, pad | vector tail]` where the
tail is the final 4·(n_embd+n_ff) bytes (19,456 B at 768×4096) holding four fp16 vectors in the order
`[w1.suh(n_embd) | w1.svh(n_ff) | w2.suh(n_ff) | w2.svh(n_embd)]`. The tail anchors at
`blob + slot_stride − tail_bytes` — blobs may carry alignment slack before the tail, so exact-fit
geometry misanchors it. Activation: `c = bf16_rtne(clamp·tanh(uv/clamp)); h = max(c,0)²`, clamp 16.0 —
the bf16 rounding is load-bearing (the model trained against it).

## What had to change (the port, commit `64e6db0`)

- mistral5 hardcoded MXFP4 (type 39) in six places — layer-type plumbing generalized.
- GPU: non-gated relu² mid/out grouped kernels added; the vector tail anchored at the true blob stride;
  prefill slices prompt chunks through the grouped machinery.
- CPU pool: **the non-gated tail positions** — upstream's gateless CPU path was untested dead code
  assuming the gated six-vector layout. The split pool path (prep, rows, finish, down-prep) branches
  on `relu2_cap`; the activation carries the bf16 rounding.
- Validation: GPU kernel rel ~1e-4 and CPU pipeline rel ~1e-3 (intrinsic chained int16 noise envelope)
  against the format's double-precision decoder on real pack blobs; end-to-end greedy serving
  reproduces the reference engine's outputs.

## Honest limitations

- This is the quality-per-memory play. A 35B-class NVFP4 model is still ~2× faster at concurrency on
  the same box, and prefill-hungry agentic traffic is better served there (22k tok/s ingestion).
  nemochonk-EXL3 is the smarter-per-gigabyte tier (AA intelligence 33–36 vs 24–25).
- KV cache is fp8 (no q4 upstream) — full 262k-context multi-slot memory pressure is unmeasured.
- GSM8K/HumanEval regression on this exact stack is pending; the fork evaluation of the same quant
  was GSM8K 98.0%.
- The MTP drafter shares the trunk expert machinery — works, but draft acceptance on agentic code
  traffic is unmeasured here.
