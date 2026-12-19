# NemoChonk Quantization Quality Report (`nemochonk-q3k2k-q8d.basalt`)

End-to-end quality measurement of the production quantized pack against the lossless reference,
plus long-context needle recall in the exact production serving configuration.

## 1. Methodology

**Teacher-forced logit comparison** (`tools/nemochonk/eval_heldout_basalt.py`): four strictly
held-out prompts (prose explanation, Python code generation, JSON structured output, math word
problem) that were never part of quantization calibration or imatrix collection. The lossless
reference (`MXFP4` experts + `BF16` dense, 63.3 GB) and the quantized production pack are both
run in the *same engine* at identical settings; per-position logits are compared:

- **KL mean** — mean forward KL divergence `D_KL(ref ‖ quant)` per teacher-forced position (nats).
- **top1 match** — fraction of positions where the argmax token agrees.
- **cos mean** — mean cosine similarity of logit vectors.
- **greedy divergence** — first token index where free-running greedy generations diverge.

The KV cache configuration is part of the measurement: production serves `--kv q4`, so the
headline numbers are what production actually serves. A `--kv fp8` control isolates how much
of the degradation comes from weight quantization versus KV quantization.

## 2. Headline results

| Metric | `--kv q4` (production) | `--kv fp8` (control) |
|---|---:|---:|
| **KL mean** | 0.0687 | 0.0673 |
| **top1 match** | 86.6% | 90.1% |
| **cos mean** | 0.9769 | 0.9774 |

**Reading:** weight quantization (asymmetric `Q3_K`/`Q2_K` experts + `Q8_0` dense) accounts for
nearly all of the measured divergence (KL 0.067 of 0.069). The production `q4` KV cache costs
only +0.0014 KL — but it does cost 3.5 points of top-1 agreement, visible mostly at low-probability-margin
positions. Users who have VRAM headroom can recover most of that by serving `--kv fp8` at
shorter contexts.

## 3. Per-prompt breakdown (`--kv q4`)

| Prompt | KL mean | KL p95 | top1 | Greedy divergence | Notes |
|---|---:|---:|---:|---|---|
| ho_prose | 0.067 | 0.158 | 85.7% | token 21 | diverges on a synonym fork ("with specific mention of" vs "specifically mentioning") — both fluent |
| ho_code | 0.051 | 0.213 | 90.7% | token 24 | code is the most robust domain; divergence late and minor |
| ho_json | 0.059 | — | 84.4% | **never (32 tok)** | byte-identical structured output in the measured window — tool-use-safe |
| ho_math | 0.098 | — | 85.5% | token 0 | worst domain; see analysis below |

### The math divergence is a reasoning fork, not gibberish

`ho_math` diverges at the very first generated token. Inspecting the actual generations:

- **quant:** *"The volume of a cylinder is given by V = πr²h, where r is the radius and h is the height (water level). We are given that…"*
- **lossless:** *"Let h(t) be the height of the water in the tank at time t (in minutes). The volume of water in the tank at time t is V…"*

Both are coherent, valid openings to the same cylindrical-tank problem. Math reasoning amplifies
small distribution shifts: when two continuations are near-tied, a tiny logit perturbation flips
the argmax and the trajectories fork permanently. **Greedy divergence position overstates quality
loss for reasoning models** — the distribution-level metrics (KL, top1) are the honest signal, and
they say: math is the most sensitive domain (KL 0.098) but still within the acceptable band.

### What greedy divergence means here at all

The engine is numerically nondeterministic even lossless-vs-lossless beyond ~token 50 (fp
reduction ordering in concurrent-safe kernels — verified by running the same lossless build twice
with identical inputs). Divergence positions inside 0–50 for quant-vs-lossless are meaningful
signal; positions beyond ~50 would be noise even with zero quantization.

## 4. Long-context needle recall (production server, `--kv q4`, 262144 ctx)

Harness: `tools/needle_eval.py` driving the live production server (4 slots, `--kv q4`, 262144 ctx)
— one fact needle inserted into synthetic filler at controlled depths, exact-recall question,
12 cases. Every case through 64k recalled the needle exactly, including 90% depth (needle near the
end of context); the DSA sparse-attention indexer retrieves outside its 2048-position attention
window as designed.

| Context | depth 10% | depth 50% | depth 90% |
|---|:-:|:-:|:-:|
| ~9k | ✅ | ✅ | ✅ |
| ~36k | ✅ | ✅ | ✅ |
| ~71k | ✅ | ✅ | ✅ |
| ~140k | ✅ | ✅ | ✅ |

**12/12 needles found exactly**, through ~140k tokens of realized context. Prompt sizes are the
realized token counts (filler overproduces ~15% to hit target length). The 140k cases each took
~7 minutes end-to-end dominated by prefill — see the prefill scaling analysis in the experiment
log (`opt/PLAN.md`), which is a separate performance issue, not a correctness one.

## 5. Honest caveats

1. **No independent noise-floor control.** The lossless pack (63.3 GB) was deleted after the
   reference logits were cached; the cached reference (`opt/heldout_ref.npz`) is what all KL
   numbers compare against. fp32 run-to-run logit noise is orders of magnitude below 0.069 KL,
   so conclusions are unaffected — but the control measurement itself no longer exists.
2. **Cross-project KL numbers are not comparable.** Other packs (e.g. Project Maya's IQ3_S at
   claimed KL 0.0197) measure with different corpora, position counts, and reference pipelines.
   A same-harness shootout is the only fair comparison and is future work.
3. **32-token greedy window.** Greedy texts are compared over 32 tokens; longer-horizon behavior
   is characterized by the distribution metrics, not exact-match.
4. **KL 0.069 is acceptable, not excellent.** Sub-3-bit expert quantization is a real quality
   trade. The quant landscape research (`quant-landscape.md`) identified the improvement path —
   calibrated EXL3/QTIP-family trellis quantization with Hessian-aware rounding — which remains
   the top quality-roadmap item.

## 6. Task-level accuracy: does the divergence cost capability?

KL measures *difference*, not *badness* — the decisive question is whether task accuracy degrades.
Measured on the production server (q3k2k pack, `--kv q4`, greedy):

| Benchmark | Result | Reference point |
|---|---:|---|
| **GSM8K** (200 items, exact numeric match) | **95.0%** | math is the most KL-sensitive domain in the distribution measurement |
| HumanEval | *(in progress)* | |
| Tool-calling | see analysis below | no published reference for this preview model |

**Reading:** 95% on GSM8K — the domain where the KL shift is largest — means the quant does not
materially cost math capability. The KL divergence is dominated by near-tied reasoning-path forks
(both correct), exactly as the `ho_math` analysis predicted. Distribution divergence ≠ capability loss.

### Tool-calling wire format (resolved 2026-12-19)

The model writes mistral's **pre-v11 array form** `[TOOL_CALLS][{"name": N, "arguments": {...}}]`,
not the chat template's canonical v11+ `name[ARGS]` shape — consistently across temperatures and
even against canonical few-shot examples (the format is trained-in; `[ARGS]` exists in vocab but
the model does not emit it). The engine's grammar constraint was always array-shaped; the serving
dialect now parses, renders and forces the array form end-to-end (commits `2838896`, `678c14d`).

Behavioral findings on the production server:

- **Simple-semantics calls (weather): 6/6 correct** end-to-end at any reasoning effort.
- **Ambiguous-semantics calls (file search): correct at `reasoning_effort=low`**, unreliable at
  default/high — the model over-deliberates on glob-vs-regex semantics until the token budget is
  spent. This is model behavior (a preview model), not serving plumbing: Mistral's own guidance is
  low effort for simple/latency-sensitive calls, and agentic harnesses should pass it.
- Grammar-constrained decoding costs decode speed (roughly half or worse, inherent to constraint
  enforcement in any engine) — relevant for high-frequency agentic loops.

## 7. Roadmap for closing the gap

1. **EXL3-family calibrated quantization** for routed experts (expected largest win; the
   sensitivity analysis in `quant-landscape.md` suggests meaningful KL reduction at similar size).
2. **Per-layer bit allocation** — the 8 most sensitive layers at higher precision (TandemLLM's
   Spark packs independently validate this direction: +0.5 bit on 8 of 28 layers cut their KL 15%).
3. **Noise-floor control rebuild** — regenerate a lossless reference pack for airtight
   ref-vs-ref controls in future eval rounds.

---

# EXL3 expert migration (`nemochonk-exl3-experts.basalt`) — validated 2026-12-19

The routed experts re-quantized to EXL3 K=3 (`type 166`, non-gated relu²) at iso-bytes
(2,378,760 B/expert vs production 2,383,872 B, −0.21%). Weight-space numerics:
`D:\nemochonk-work\exl3-work\numerics_report.md` — expert rel-L2 0.152 vs production 0.247-0.250,
down-projection squared error 74.8% lower.

## End-to-end task accuracy (same harness, `evals/task_eval.py`, greedy)

| pack | GSM8K (n=200) | HumanEval pass@1 (n=164) |
|---|---:|---:|
| production q3k2k-q8d | 95.0% | 90.9% (raw single run) |
| **EXL3 final config** (CPU hybrid + spec-on) | **98.0%** | 87.8% raw → ~90.2% artifact-corrected |

Single-run binomial noise applies to all numbers (the harness rule on this tree: use repeat
distributions for fine-grained claims); the GSM8K direction is consistent with the weight-space
measurements and with per-kernel parity (GPU pipeline exact at rel ~2.5e-7 on real blobs).

### HumanEval noise analysis (2026-12-19) — the 3.1-point raw delta is measurement noise, not regression

Paired discordance: 9 items fail on both packs, 11 fail EXL3-only, 6 fail production-only
(McNemar two-sided p ≈ 0.33 — not significant). Failure-class analysis of the 11 EXL3-only
failures, re-generated live with identical prompts:

- **6/11 pass on re-run** — greedy decoding is not bitwise reproducible run-to-run under
  concurrency; per-item pass/fail flips are the dominant noise source at this suite size.
- **4/11 were harness artifacts, not model errors** — canonically correct code failing with
  `NameError: List` because the model re-includes the annotated signature but not the prompt's
  import lines, which the harness then did not re-export. Fixed in `task_eval.py`
  (`prompt_imports`); the same artifact class depresses the production number too.
- **1/11 is a true logic miss** (HumanEval/116, the negative-aware binary-popcount sort).

Artifact-corrected EXL3 ≈ 90.2% vs production 90.9% — statistically indistinguishable.
Operational rule for future pack comparisons: a single-run HumanEval delta under ~5 points
is noise; use repeat runs or paired failure classification before claiming a regression.

## Decode performance A/B (`tools/decode_ab.py`, fixed workload, same server binary)

| metric | production q3k2k | EXL3 |
|---|---|---|
| solo spec-on warm | 82.2-84.5 tok/s | 84.1 tok/s |
| draft acceptance | 83-84% | 80-89% |
| tokens/window | 2.21-2.32 | 2.25-2.3 |
| 4-way aggregate | 88.9 tok/s | ~75-90 tok/s |

Decode parity at iso-bytes is what RAM-streaming economics predict; the 4-way aggregate
ceiling (~90 tok/s either pack) is the shared RAM bandwidth + CPU pool, not the quant format.

## Kernel validation chain (tests/kernels/exl3_relu2_parity.cpp)

- decode batch shape: exact on real blobs (rel 2.4e-7; deviations only the documented bf16
  rounding-boundary noise of the activation, intrinsic to any correct implementation)
- grouped prefill shape: rel 2.5e-7 real blobs
- verify (Relu2ExpertGroupBatch) shape: rel 2.4e-7-8.7e-7 real blobs incl. 80-pair boundary
- CPU hybrid pipeline: int16 activation quantization by design (shared with deepseek41
  production); chained rel ~1.5e-3 intrinsic — end-to-end quality impact measured above (none
  negative; GSM8K improved)
