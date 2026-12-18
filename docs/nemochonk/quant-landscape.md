# NemoChonk sub-MXFP4 quantization landscape

Survey date: 2026-12-19. Research-only deliverable; no engine code is proposed as already written or validated.

## 0. Bottom line

1. **Do not uniformly round all routed experts to scalar 2-bit.** The direct cascade evidence is negative: naive 4-bit-to-2-bit expert requantization in a large MoE moved WikiText perplexity from 3.64 to 5.71 and broke structured JSON/tool output, despite small weight-space RMSE. Uniform scalar 2-bit GPTQ is also catastrophic on dense reference models. This is not a viable production path.
2. **The memory target is tighter than “2.5 bits.”** NemoChonk has exactly 90,194,313,216 routed-expert weights. Because the total is exact, expert mass in GiB is simply `10.5 × effective_bpw`. A 20–24 GiB target means **1.905–2.286 effective bpw including scales/metadata**, not 2.5 bpw. A uniform 2.5 bpw format is already 26.25 GiB.
3. **Best expected quality:** a calibrated, activation-aware, tensor/layer/expert-mixed vector or trellis format in the EXL3/QTIP family, using Hadamard/incoherence rotation and Hessian-aware rounding. Target an average around **2.1–2.25 effective bpw**, not ideological uniform 2.0. Give `down` and sensitive/hot experts more bits than `up`; keep routers, embeddings/head, norms, attention projections, shared/dense paths at bf16/FP8-class precision rather than expert-class 2–3 bit precision.
4. **Best near-term implementable fallback:** GGUF-style importance-matrix quantization with an asymmetric fixed recipe such as `up = IQ2_XXS` (2.0625 bpw) and `down = IQ2_XS` (2.3125 bpw), average **2.1875 bpw / 22.97 GiB**, plus selective promotion if quality fails. This is less sophisticated than EXL3 but has mature MIT-licensed CUDA decode references, fixed-size expert blobs, and exactly fits the memory target.
5. **Hot/cold precision tiering is real and strongly validated, but it is a system design layered on top of a quant format, not a format by itself.** DynaExq’s direct 512-expert/top-10 experiment is highly relevant, and NemoChonk’s own popularity trace is concentrated enough to make tiering attractive. It should be phase 2 after a calibrated low-bit baseline exists.
6. **Dense bf16 → weight-only FP8 is the lowest-risk orthogonal VRAM lever.** Broad 2024–2026 evidence says per-output-channel FP8 E4M3 linear weights, especially with bf16/fp16 activations, are usually near-lossless. It is much safer than 2-bit experts. Full dense-side FP8 would free roughly half of the 9.5–9.7 GiB dense pack in VRAM; attention-only savings are smaller and need a tensor census. It is not the host-RAM expert-store solution, but freed VRAM becomes expert-cache capacity.
7. **Strict oracle parity at cosine ≥0.996 is not assured at ~2.1 bpw.** Published and community evidence says usable-to-good quality is possible, but not losslessness. The correct decision experiment is an offline quantize-simulate-evaluate pilot before writing production CUDA: if the parity gate fails, either the bit target or the parity gate must change.

## 1. Scope, source quality, and research limitation

This report answers six questions:

1. which 2–3 bpw methods have measured quality evidence;
2. whether per-expert or hot/cold mixed precision is validated for MoE;
3. what is known about cascaded requantization when the source is already MXFP4;
4. whether llama.cpp-style imatrix collection is transferable;
5. which packed formats/kernels are realistic on RTX 5080/sm_120;
6. whether dense attention projections can move from bf16 to FP8.

Evidence is graded as:

- **A:** peer-reviewed paper or controlled multi-model benchmark;
- **B:** official project documentation/code plus reproducible benchmarks;
- **C:** model-card/project-maintainer measurements;
- **D:** community artifact or anecdote, useful but not decisive.

Direct page fetching was unavailable in the research environment. Evidence was gathered through search-result extracts and indexed paper/project text. The strongest papers and official repositories are still preferred over blogs, but exact wording should be rechecked before quoting in external documentation. Several practical MoE results are **C/D evidence**, even when they are highly relevant.

## 2. NemoChonk arithmetic: the real bit budget

### 2.1 Exact expert geometry and mass

From `basalt-src/docs/models/nemochonk.md` and `src/models/nemochonk/kernels/expert_ffn.cu`:

- 28 MoE blocks × 512 experts = **14,336 experts**;
- each expert has a non-gated pair:
  - `up`: 4096 rows × 768 input columns;
  - `down`: 768 rows × 4096 input columns;
- each projection has 3,145,728 weights, so each expert has **6,291,456 weights**;
- total routed-expert weights = **90,194,313,216**;
- the current ggml MXFP4 blob layout is 17 bytes per 32 weights (1 E8M0 scale byte + 16 nibble bytes), exactly **4.25 bpw including scale metadata**;
- one current expert blob is exactly **3,342,336 bytes = 3.1875 MiB**;
- total routed-expert mass at 4.25 bpw is **44.625 GiB**.

Derived exact table:

| effective bpw | expert mass | bytes/expert pair | worst-case expert traffic/token* | zero-hit PCIe ceiling** |
|---:|---:|---:|---:|---:|
| 4.25 native MXFP4 | 44.625 GiB | 3,342,336 | 935.85 MB | 30.8 tok/s |
| 2.0000 | 21.000 GiB | 1,572,864 | 440.40 MB | 65.4 tok/s |
| 2.0625 (IQ2_XXS block cost) | 21.656 GiB | 1,622,016 | 454.16 MB | 63.4 tok/s |
| 2.1250 | 22.313 GiB | 1,671,168 | 467.93 MB | 61.5 tok/s |
| 2.1875 (avg IQ2_XXS/IQ2_XS) | 22.969 GiB | 1,720,320 | 481.69 MB | 59.8 tok/s |
| 2.2500 | 23.625 GiB | 1,769,472 | 495.45 MB | 58.1 tok/s |
| 2.3125 (IQ2_XS block cost) | 24.281 GiB | 1,818,624 | 509.21 MB | 56.5 tok/s |
| 2.5000 | 26.250 GiB | 1,966,080 | 550.50 MB | 52.3 tok/s |
| 2.6250 (Q2_K block cost) | 27.563 GiB | 2,064,384 | 578.03 MB | 49.8 tok/s |
| 3.0000 | 31.500 GiB | 2,359,296 | 660.60 MB | 43.6 tok/s |

\* 28 blocks × top-10 × one pair blob per selected expert, assuming no cache reuse.

\** bytes divided by measured pinned H2D bandwidth 28.8 GB/s, ignoring overlap, latency, eviction, and dense compute. These are ceilings, not predictions.

Consequences:

- A format advertised as “2-bit” is only acceptable if its **effective** cost including scales is ≤ about 2.25–2.28 bpw.
- Uniform `Q2_K` at 2.625 bpw is too large for the user’s stated expert-mass target.
- Uniform `IQ2_XS` at 2.3125 bpw is already slightly above 24 GiB.
- `IQ2_XXS` at 2.0625 bpw fits, but uniform use is risky for quality.
- A fixed asymmetric pair `up=IQ2_XXS`, `down=IQ2_XS` averages 2.1875 bpw and is a very convenient budget point.

Host-memory context: the workstation had 61.6 GB total RAM and about 39.7 GB free at measurement time (Windows-reported units in the local notes, effectively binary). In the intended architecture the dense weights are VRAM-resident, so the **RAM master-copy problem is primarily the expert store**. Native experts alone are 44.625 GiB, already larger than the measured free RAM before OS/application headroom. The asymmetric 2.1875 bpw expert store is 22.97 GiB, leaving roughly 16.7 GiB of the originally free RAM for everything else before runtime overhead. Dense FP8 does **not** materially reduce host RAM in this architecture; its first-order benefit is freeing scarce VRAM, which can then hold more expert cache. The two levers multiply system performance even though they act on different memory tiers.

### 2.2 Quantization also multiplies cache capacity

The local popularity measurement in `opt/expert-popularity.md` is small and prefill-only, but it is the best NemoChonk-specific evidence available:

| hottest experts per block | fraction of all 512 experts/block | static selection coverage |
|---:|---:|---:|
| 16 | 3.125% | 33.19% |
| 32 | 6.25% | 49.46% |
| 64 | 12.5% | 69.60% |
| 128 | 25% | 89.71% |
| 256 | 50% | 99.50% |

Independent per-layer LRU simulation:

| slots/block | total slots | measured hit rate |
|---:|---:|---:|
| 32 | 896 | 48.56% |
| 64 | 1,792 | 57.58% |
| 96 | 2,688 | 62.04% |
| 128 | 3,584 | 64.18% |
| 256 | 7,168 | 66.44% |

The infinite-cache repeat rate in that trace is 66.45%. Treat these numbers as indicative, not universal: only 3 sequences / 54 positions / teacher-forced prefill were measured.

Cache implications:

- native blob size is 3.1875 MiB;
- a 2.1875 bpw blob is 1.640625 MiB;
- a 2.0625 bpw blob is 1.546875 MiB.

So the same VRAM bytes hold about **1.94–2.06× as many expert slots** after quantization. This is a nonlinear performance benefit: it reduces bytes per miss *and* raises hit rate. For example, a hypothetical 3.5 GiB expert cache holds about 1,124 native slots (~40/block) but about 2,184 asymmetric-2.1875 slots (~78/block). In the small trace, that moves expected LRU behavior roughly from the high-40s/low-50s percent hit range toward the low-60s. If dense FP8 frees several more GiB, low-bit expert caches can approach the trace’s ~66% temporal-reuse ceiling.

This is why dense FP8 and expert quantization should be evaluated as one memory system, not as independent quality experiments.

### 2.3 A frequency caveat specific to hot/cold tiering

Static frequency coverage and cache hit rate are different metrics:

- **For quality tiering**, selection frequency matters. If the hottest 64/block really cover ~69.6% of selections, giving those experts more precision protects most expert invocations at only 12.5% of expert mass.
- **For performance caching**, temporal ordering matters. The LRU hit rate at 64 slots/block was only ~57.6%, not 69.6%.
- High-precision hot experts are bigger, so they consume more cache slots and cost more PCIe bytes when missed. DynaExq-style tiering is therefore a joint quality/performance optimization, not a free lunch.

### 2.4 Concrete hot/cold budget illustrations

These are **illustrations, not recommended recipes**. Assume the cold tier is IQ2_XXS-like at 2.0625 effective bpw, all experts have equal weight count, the hot tier is chosen statically per block, and there is **one logical stored representation per expert** in the RAM master copy; transient VRAM cache duplication is ignored. The coverage column is only the small local prefill trace:

| hot set | hot precision | cold precision | trace selection coverage | average bpw | expert mass |
|---:|---:|---:|---:|---:|---:|
| hottest 32/block (6.25%) | 4.25 native MXFP4 | 2.0625 | 49.46% | 2.1992 | 23.09 GiB |
| hottest 64/block (12.5%) | 3.00 | 2.0625 | 69.60% | 2.1797 | 22.89 GiB |
| hottest 128/block (25%) | 3.00 | 2.0625 | 89.71% | 2.2969 | 24.12 GiB |
| hottest 64/block (12.5%) | 4.25 native MXFP4 | 2.0625 | 69.60% | 2.3359 | 24.53 GiB |

The table shows why tiering is tempting: a small hot fraction can cover a large fraction of routed invocations. It also shows the tightrope: preserving even 12.5% of experts at native precision already pushes the total above 24 GiB unless the cold tier goes below 2.0625 bpw or fewer experts are hot. A 3-bit hot tier fits more easily, but 3-bit hot experts still require requantization and are not lossless. Frequency coverage is not sensitivity; this table is a budgeting sanity check, not evidence of quality.

### 2.5 What the bit budget buys in performance

The performance value is not linear in bits once caching works. At the fixed asymmetric 2.1875 bpw point, zero-hit expert traffic is about 482 MB/token and the PCIe-only ceiling is ~60 tok/s. But at a 60% hit rate, traffic falls to about 193 MB/token and the PCIe-only ceiling rises to ~149 tok/s. At that point the bf16 dense side becomes the binding memory-bandwidth constraint at roughly 80–85 tok/s before kernel overlap details. In other words:

- at low hit rates, every expert bit matters;
- at high hit rates, **cache capacity and dense weight bytes matter more than squeezing the last 0.1–0.2 bpw out of experts**;
- dense FP8 raises the dense-side ceiling, after which expert traffic can become important again;
- because low-bit blobs double cache capacity, their hit-rate effect may be worth as much as their raw byte reduction.

This coupling argues against sacrificing large amounts of quality to reach exactly 2.0 bpw if a 2.15–2.25 bpw format already makes the working set cache-resident.

## 3. Q1 — methods at 2–3 bpw and their measured quality

### 3.1 Scalar affine GPTQ / RTN / HQQ: simple, fast, but not sufficient alone at 2 bits

**Evidence grade A/B for the methods; negative at uniform 2-bit.**

GPTQ is Apache-2.0 and remains the standard activation-aware scalar rounding algorithm. It uses a Hessian proxy `H = X Xᵀ` (or `XᵀX`, depending orientation) and propagates rounding error into not-yet-quantized weights. Calibration is cheap compared with vector quantization. However, scalar quantization has a hard representational floor at 2 bits.

The VPTQ EMNLP 2024 comparison for Llama-2-7B is the clearest controlled illustration ([paper](https://aclanthology.org/2024.emnlp-main.467.pdf), [HTML](https://arxiv.org/html/2409.17066)):

| method | effective bits | WikiText-2 PPL ↓ | C4 PPL ↓ | AvgQA ↑ |
|---|---:|---:|---:|---:|
| FP16 | 16 | 5.12 | 6.63 | 62.2 |
| GPTQ scalar | 2.125 | **50.75** | **36.76** | **39.16** |
| QuIP# | 2.00 | 6.19 | 8.16 | 58.2 |
| AQLM | 2.02 | 6.64 | 8.56 | 56.5 |
| VPTQ | 2.02 | **6.13** | **8.07** | **58.2** |
| VPTQ | 2.26 | 5.95 | 7.87 | 59.4 |

The exact ordering among vector methods varies by model, context length, and calibration. The robust conclusion is narrower and more important: **scalar-only 2-bit quantization is not competitive**.

HQQ is Apache-2.0, calibration-free, and very fast to apply. It is useful as a baseline and for sensitivity experiments, and the Mixtral offloading paper’s HQQ table shows experts tolerate much lower precision than attention. But calibration-free scalar quantization should not be expected to match activation-aware vector/trellis methods at the same bits.

**NemoChonk verdict:** use scalar GPTQ/HQQ as a low-cost control and calibration harness, not as the production representation.

### 3.2 GGUF K-quants and I-quants: practical formats, mature kernels, weaker theoretical quality

**Evidence grade B for format/kernel readiness; C/B for quality depending on artifact.**

Relevant exact block costs:

| format | exact block bpw | notes |
|---|---:|---|
| IQ2_XXS | 2.0625 | 66 bytes / 256 weights; codebook/grid based, normally calibrated with an importance matrix |
| IQ2_XS | 2.3125 | 74 bytes / 256 weights; same calibration caveat |
| IQ2_S | 2.5625 | 82 bytes / 256 weights |
| Q2_K | 2.625 | 84 bytes / 256 weights; scalar superblock quant |
| IQ3_XXS | 3.0625 | 98 bytes / 256 weights |
| IQ3_S | 3.4375 | 110 bytes / 256 weights |

The whole-model bpw in llama.cpp tables is higher because embeddings/head/attention are often stored in higher-precision types. For NemoChonk’s routed experts alone, the exact block bpw is the relevant cost.

Quality facts and practical reports:

- I-quants are strongly dependent on a model-specific importance matrix; without one, the lowest formats can be poor.
- Larger/sparser models tolerate low bits better than small dense models, but that does not imply near-losslessness.
- A controlled-ish Qwen3-30B-A3B community artifact using attention Q4_K, embeddings Q6_K, `f32` tensors, IQ3_S down projections and IQ2_S gate/up projections had final effective size around 2.99 bpw and WikiText perplexity 7.62 vs 7.32 for a strong reference (+4.2%). That is encouraging, but still above NemoChonk’s bit budget and only one artifact.
- llama.cpp’s quantize documentation warns explicitly that `--allow-requantize` “can severely reduce quality” relative to quantizing from fp16/fp32.

**NemoChonk verdict:** the GGUF family is the most practical fallback because fixed blob sizes, MIT-licensed decode implementations, and exact cost points line up unusually well with the target. It is not the expected quality leader.

### 3.3 AQLM: strong vector-quantization evidence, rigid kernel format

**Evidence grade A for algorithmic quality; B/C for kernel practicality.**

AQLM is Apache-2.0. It uses additive vector quantization with learned codebooks. In the same Llama-2-7B comparison it reached W2/C4 6.64/8.56 at 2.02 bpw and 6.29/8.11 at 2.29 bpw. The format matters operationally:

- CUDA-optimized formats are mainly `1x16` and `2x8`;
- vLLM’s merged AQLM support reported low-QPS speedups over FP16, but high-QPS regressions;
- stock support is not a NemoChonk-like many-small-experts MoE streaming kernel;
- a very recent community SM120 hybrid fork demonstrates that AQLM/NVFP4 expert tiering can be made to run, but it is immature project evidence, not a dependable upstream substrate.

The huge 65,536-entry fp16 codebook for `1x16` is roughly 1 MiB and is shared per layer/tensor configuration. That can be cacheable, but it is a very different access pattern from NemoChonk’s current simple row-packed MXFP4 kernel.

**NemoChonk verdict:** keep as a backup research branch. Do not choose it over EXL3/T16 unless EXL3 integration proves impossible.

### 3.4 VPTQ: excellent paper quality, poor maintenance fit

**Evidence grade A for paper quality; C/D for implementation viability.**

VPTQ is MIT-licensed and the EMNLP paper reports some of the best controlled 2-bit dense-model quality: Llama-2-7B W2 6.13 at 2.02 bpw vs FP16 5.12. However:

- the repository is archived/read-only;
- there are visible algorithm-branch/inference-branch compatibility issues;
- kernel maturity is limited;
- Blackwell/sm_120 readiness was not demonstrated.

**NemoChonk verdict:** do not build the production path on archived VPTQ. Its results still matter scientifically: they prove vector quantization can beat scalar methods by a wide margin at 2 bits.

### 3.5 QuIP# / QTIP / EXL3: the strongest conceptual family, with EXL3 the practical implementation lead

**Evidence grade A for QuIP#/QTIP concepts; B/C for EXL3 measured practice; B for EXL3 licensing/activity.**

QuIP# and QTIP established the key ideas:

- use Hadamard/incoherence processing to make weight matrices closer to i.i.d. Gaussian;
- quantize vectors/trellis states rather than independent scalars;
- use Hessian-aware block LDL feedback/error propagation;
- achieve much better 2–3 bit quality than scalar methods.

The original QuIP#/QTIP code is GPLv3 and research-grade. That is a poor fit for direct integration into Basalt. The important practical development is **EXL3**, an MIT-licensed streamlined QTIP-like implementation in exllamav3.

Relevant EXL3 facts:

- MIT license; active project; Windows/Linux; NVIDIA Turing+;
- explicit Blackwell/sm_120 optimization work and releases;
- fractional bitrates and per-tensor recipes rather than only integer bit widths;
- Hessian-informed LDLQ/trellis quantization, Hadamard/incoherence processing, and fused Viterbi quantizer;
- MoE-specific conversion support including affinity-weighted per-expert Hessians and sensitivity-based allocation;
- experimental CPU/RAM-resident MoE offload exists upstream, proving the project is actively addressing the same architectural regime even if Basalt does not reuse that serving design.

Project-measured Qwen3-30B-A3B results reported for EXL3 ([model card](https://huggingface.co/turboderp/Qwen3-30B-A3B-exl3)):

| bitrate | HumanEval | KL vs FP16 | top-1 agreement |
|---:|---:|---:|---:|
| FP16 reference | 91.46% | 0 | 100% |
| 2.25 bpw | **88.41%** | 0.1416 | 84.78% |
| 3.0 bpw | — | 0.0688 | 89.44% |
| 4.0 bpw | — | 0.0215 | 94.33% |

These are not independent peer-reviewed numbers, but they are directly relevant because Qwen3-30B-A3B is a large sparse MoE. They are also whole-model recipes, potentially with higher-precision head/non-expert tensors, so the stated bpw is not directly comparable to NemoChonk’s expert-only effective bpw. Another self-calibrated EXL3 build at about 2.05 bpw reported mean KLD 0.0576 and +6.15% perplexity; at 3.05 bpw mean KLD 0.0154 and +1.41% perplexity. Treat exact values as project evidence, not universal truth.

Important caveat: EXL3’s reported quality normally starts from full-precision weights. NemoChonk starts from already-lossy MXFP4. The results are evidence for the representation and optimizer, not proof of cascade quality.

**NemoChonk verdict:** EXL3/T16-style quantization is the best long-term quality candidate. Integration complexity and trellis decode cost are the main unknowns.

### 3.6 FLUTE / LUT / NF methods: flexible kernels, insufficient quality evidence at target bits

FLUTE is Apache-2.0 and supports int2/int3/int4, fp2/fp3/fp4, nf2/nf3/nf4, and arbitrary tensor-level lookup tables. It is conceptually attractive because a LUT can encode non-uniform grids. But the published model-zoo quality is not strong enough to make it the leading candidate:

- Llama-3.1-8B NFL W3G64: WikiText 7.23 vs 6.31 unquantized; average tasks 65.66 vs 69.75;
- Llama-3.1-70B NFL W3G64: WikiText 4.29 vs 2.82; average tasks 72.65 vs 75.45;
- 2-bit support exists in source builds but without comparably compelling model-quality evidence;
- kernel support is shape/GPU specialized, and no credible sm_120 validation was found.

**Verdict:** useful design reference; not a primary candidate.

### 3.7 BitBLAS, GemLite, Marlin, LUT-GEMM: kernel references, not quality solutions

- **BitBLAS** is MIT but archived, generated through TVM/TileLang-style infrastructure, and has CUDA 13/new Torch compatibility problems. Poor dependency choice for sm_120.
- **GemLite** is Apache-2.0 Triton/CUDA-style flexible low-bit kernel infrastructure. Useful to learn from, but it does not solve calibration or representation quality.
- **Marlin** is Apache-2.0 and excellent at W4A16, but upstream is fundamentally a 4-bit/8-bit kernel family, not a 2-bit answer. It may be relevant to a high-precision hot tier in other engines; NemoChonk already has a native MXFP4 expert kernel.
- **LUT-GEMM/AnyBCQ** are interesting research systems for sub-4-bit GEMV, but published 2-bit quality is not compelling enough for this use case.

## 4. Q2 — MoE-specific mixed precision and hot/cold expert validation

### 4.1 Experts are much more robust to quantization than attention/shared paths

The strongest simple sensitivity table comes from the Mixtral offloading paper ([arXiv:2312.17238](https://arxiv.org/abs/2312.17238), evidence grade A/B):

| configuration | Wiki2 ↓ | C4 ↓ | MMLU ↑ |
|---|---:|---:|---:|
| FP16 baseline | 3.59 | 6.52 | 70.51 |
| FP16 attention + 4-bit experts | 3.67 | 6.58 | 70.30 |
| FP16 attention + 3-bit experts | 3.96 | 6.78 | 69.32 |
| FP16 attention + 2-bit experts | 4.52 | 7.31 | 66.66 |
| 2-bit attention + FP16 experts | 4.98 | 7.92 | — |
| 2-bit attention + 2-bit experts | 5.97 | 9.11 | 55.26 |

The conclusion is robust even if exact numbers do not transfer: **routed experts tolerate aggressive quantization much better than attention and dense/shared paths**. This supports NemoChonk’s central premise, but it does not say uniform 2-bit is free.

### 4.2 DynaExq directly validates runtime hot/cold precision on a 512-expert top-10 model

DynaExq ([arXiv:2511.15015](https://arxiv.org/html/2511.15015), evidence grade A/B) is unusually relevant because its evaluation includes a Qwen3-style **512-expert, top-10** model, structurally similar to NemoChonk’s routing width.

Reported average benchmark outcomes on the large model:

- uniform INT2: about 73.09;
- uniform INT4: about 78.11;
- DynaExq dynamic mixed precision: about 77.57 at comparable memory budget.

The mechanism is versioned expert residency: hot experts are promoted to higher precision in GPU memory, colder experts remain low precision, and transitions are asynchronous. The important validated principle is not merely “hot experts matter”; it is that **quality can approach high-precision serving while throughput remains close to low-precision serving when precision and residency are co-managed**.

NemoChonk-specific caveats:

- DynaExq assumes versions can be fetched or reconstructed; NemoChonk cannot use NVMe in the serving path.
- If both low and high versions are stored for all experts, memory blows up. The memory-efficient version is one logical representation per expert, with transient dual copies only during promotion/demotion, or a static mixed pack.
- High-precision hot experts increase cache-slot cost and PCIe traffic on misses. The optimum must use measured routing plus sensitivity, not popularity alone.

Weaker practitioner evidence points the same way: Flash-MoE forks report that keeping roughly the hottest quarter of experts at 4-bit and quantizing colder experts to 2-bit preserved coherent JSON/tool output much better than uniform 2-bit while reducing expert mass by about one third. Those claims are uncontrolled project evidence (C/D), but they are directionally consistent with the stronger DynaExq result and with NemoChonk’s measured Zipf-like routing.

### 4.3 Expert-wise and layer-wise allocation beats uniform allocation

Evidence across MC-MoE, PMQ, MoEQuant, QuantMoE-Bench, ProQuant/GEMQ/BitsMoE-style work, and practical community artifacts converges on these principles:

- frequency-only allocation is a useful prior but not sufficient;
- sensitivity varies by layer, projection type, and expert;
- later layers often have different sensitivity and routing concentration than early layers;
- routers, shared experts, attention, embeddings/head, and first/last layers need protection;
- calibration should account for the actual routed distribution, not assume all experts receive equal data.

NemoChonk’s own popularity trace adds another reason for layer-wise allocation: early MoE blocks are much more diffuse than later blocks. Top-16 coverage is only 15–25% in early blocks but reaches ~45–50% in several later blocks. One global hot fraction is therefore unlikely to be optimal.

The most concrete controlled allocation ablation found is from the dsx DeepSeek series (C evidence): at the same total size, moving bits across layers reportedly improved KL from **0.462 to 0.395** and top-1 agreement from **71.5% to 74.1%**; adding Hadamard-rotated experts improved KL slightly further to about **0.382**. These are still large divergences from the teacher, but the ordering is important: cross-layer bit allocation and rotation are not cosmetic tweaks; they are first-order quality levers.

### 4.4 `down` deserves more protection than `up` until NemoChonk measurements say otherwise

Multiple independent lines of evidence point in the same direction:

- llm-compressor practitioners report skipping or raising precision on `down_proj` can improve accuracy;
- W8A8 sensitivity analyses often identify `down_proj` activations/weights as dominant contributors;
- the practical Qwen MoE artifact used IQ3_S for down projections but only IQ2_S for gate/up;
- a DeepSeek/ROCMFP-style cascade improved KL from roughly 0.253 to 0.194 when moving from FP2 everywhere to FP3 for all down projections at the same broad low-bit regime.

This is not a theorem. NemoChonk’s down projection input is the nonnegative clamped-squared activation, so its activation-weighted error landscape may differ. But absent local evidence, **protect `down` before `up`**.

### 4.5 Quantization is not the only byte-reduction lever

A Cache-Prior comparison ([project writeup](https://chiumiento.com/moe-offloading-cache-prior/), [patch](https://github.com/steadfastgaze/moe-offloading-cache-prior), evidence grade C but directly controlled) compared uniform 2-bit experts with trained routing against 4-bit experts plus a router bias toward memory-resident experts, at the same memory and same bytes read per token. On the 512-expert model, the cache-aware 4-bit configuration reportedly had only **0.42–0.48× the KL divergence** of the 2-bit configuration at the budgets where fewer than half the 2-bit experts fit in memory. The result was not universal across all model families, but the 512-expert case is highly relevant to NemoChonk.

This does **not** mean cache-aware routing is currently legal for the oracle-parity build: changing routing is a semantic model change, just as lossy quantization is. It means the lossy-design space should be compared at equal delivered bytes:

- quantize harder but keep exact routing;
- keep higher-bit experts but bias routing toward cached/hot experts;
- combine moderate quantization with hot/cold residency;
- use prediction/prefetch to reduce effective latency without changing bytes.

The best NemoChonk answer may be a hybrid rather than the lowest-bit expert format that physically fits. There is one hard asymmetry: **router bias and caching do not reduce the RAM master-copy mass**. NemoChonk still needs enough quantization to make the expert store memory-resident; cache-aware routing can only reduce PCIe traffic and/or allow a less aggressive bit target once that storage constraint is met.

## 5. Q3 — cascaded requantization from MXFP4

### 5.1 The central fact: lost information cannot be recovered

There are no fp16 originals. The correct target distribution is therefore the **dequantized MXFP4 weights as deployed today**. Any lower-bit representation is a lossy transformation of an already-lossy representation.

This has two opposing implications:

1. **Negative:** MXFP4 has only 16 E2M1 levels per 32-weight power-of-two-scaled group. The E8M0 scale is itself only a power of two, unlike NVFP4’s finer-grained FP8 block scaling; recent FP4 analyses identify scale rounding and poor large-magnitude reconstruction as first-order MXFP4 error sources. Requantization cannot recover information that is absent.
2. **Possibly helpful:** because the source weights are highly structured/discrete, a smart vector quantizer may exploit their lower effective entropy. Also, the practical oracle is the current MXFP4 model, not the unavailable original bf16 model. Matching current behavior may be easier than preserving original full-precision quality.

These do not cancel out by default. Measurement is required.

### 5.2 Direct negative evidence: naive 4-bit → 2-bit expert requantization

Flash-MoE experiments on large MLX MoE experts provide the closest naive-cascade warning (evidence grade C/D):

- uniform affine 4-bit → 2-bit reduced expert storage by ~44%;
- WikiText-2 perplexity degraded from **3.64 to 5.71**;
- structured JSON/tool calling broke (`\name\`-style malformed output);
- weight-space RMSE looked small, approximately 0.001–0.003, because the source 4-bit representation had already compressed dynamic range;
- ternary and 1-bit QJL attempts were much worse.

The crucial lesson is not the exact perplexity number. It is that **weight RMSE is not a sufficient acceptance metric**. End-task structure and long-generation behavior can fail while weight error appears small.

### 5.3 Direct sophisticated-cascade evidence: useful but not near-lossless at ~2 bpw

The `dsx` DeepSeek-V4.1-Flash quant series is the most relevant sophisticated cascade artifact ([comparison card](https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1017-dsx-mxfp4), evidence grade C, unusually detailed):

- native FP8/FP4 teacher;
- per-expert GPTQ using Hessians collected in a layer-streaming pass;
- per-expert/per-layer mixed precision;
- cross-layer bit allocation;
- Hadamard rotation;
- dense tensors high precision.

At average **2.03 bpw**, reported quality versus the quantized teacher was roughly:

- KL ~0.37–0.40;
- top-1 token agreement ~74%;
- perplexity ~10.69 vs teacher ~8.56.

A larger **2.61 bpw** variant improved to roughly:

- KL ~0.197;
- top-1 agreement ~82.6%;
- perplexity ~9.36.

A less aggressive MXFP4-plus-3-bit artifact was much closer:

- KL ~0.049;
- top-1 agreement ~90.6%;
- perplexity ~8.71.

This is exactly the quality slope NemoChonk should expect: **2 bpw can be usable; it is not near-lossless. Moving toward 2.6 bpw buys a large quality improvement, but 2.6 bpw does not fit the current memory target.**

### 5.4 Why llama.cpp requantization anecdotes do not answer the question

llama.cpp warns against requantization by default, but some experiments show Q8_0 → Q4_K is nearly harmless. That does not transfer:

- Q8 is a high-bit, nearly lossless intermediate;
- MXFP4 is already a low-bit, coarse intermediate;
- the PolarQuant cascade study found low-bit preprocessing harmful because information needed downstream had already been destroyed.

NemoChonk is in the risky regime, not the Q8→Q4 regime.

### 5.5 Baseline integrity warning

A DeepSeek benchmark found that conversion itself can silently corrupt the baseline: one default FP8→Q8 conversion introduced KL ≈0.219 before the intended quantization experiment. It also found GPU-dependent numerical measurements because MXFP4 fast paths differ by architecture.

For NemoChonk:

- the practical teacher must be the **current validated MXFP4 engine**, not a newly converted reference unless that reference is proven equivalent;
- kernel paths must be fixed during comparisons;
- do not compare a quantized candidate measured through one dequant/kernel path against an oracle measured through a numerically different path and call the difference quantization error.

## 6. Q4 — imatrix calibration transferability

### 6.1 Yes, the mechanism is transferable

llama.cpp’s importance matrix is conceptually simple: collect activation-energy statistics and use them to weight quantization error. The antirez/ds4 MoE implementation is directly transferable:

- for gate/up-type tensors, record squared inputs to each expert;
- for down tensors, record squared intermediate activations after routing/activation;
- maintain separate statistics per expert;
- pack per-expert vectors in expert order;
- use the statistics only during quantization; inference math is unchanged.

For NemoChonk:

- `up` input dimension is 768;
- `down` input dimension is 4096;
- both statistics can be collected exactly inside the existing oracle or engine because routing is known;
- routing weights should multiply down-projection activation importance if the output contribution is route-weighted.

Per-expert diagonal statistics are small: 4,864 fp32 values per expert if both projections are stored, roughly 280 MB for all 14,336 experts before reduction. That is trivial compared with full Hessians.

There is direct evidence that real activations matter: in the ds4 imatrix work, a real activation imatrix reportedly reduced mean NLL to **0.5223 vs 0.5643** for a synthetic weight-energy fallback (about 7.4% lower), with the authors appropriately noting statistical caveats. This is not a huge effect, but at 2 bpw small calibration advantages are worth having because representational error dominates.

### 6.2 Diagonal imatrix is not full GPTQ/Hessian calibration

An imatrix captures which input channels are usually large/important. It does not capture cross-channel correlations or propagate rounding error optimally. Full GPTQ/LDLQ uses `H = XᵀX` and can compensate correlated dimensions. At 2–3 bpw this difference matters.

Memory is the hidden problem. For one expert:

- up Hessian: 768² fp32 ≈ 2.36 MB;
- down Hessian: 4096² fp32 ≈ 67.1 MB;
- both together ≈ 69.5 MB fp32 per expert.

For 512 experts in one MoE block, that is about **35.6 GB per layer** in fp32, before quantization workspace. It is barely plausible offline on this 61.6 GB machine if processed one layer at a time and carefully reused, but not cheap. fp16 halves it but may hurt factorization stability. Symmetric storage helps only about 2×. This is why the DSX/Flash-MoE style layer-streaming pipelines exist and why diagonal imatrix remains attractive.

Possible implementation spectrum:

1. diagonal imatrix only — cheapest, weakest;
2. block-diagonal or Hadamard-block Hessians — middle ground, aligned with rotation tiles;
3. shared Hessian plus per-expert affinity scaling — cheaper approximation used in EXL3-style conversion;
4. full per-expert Hessians, layer-streamed and discarded immediately — strongest but expensive and complex.

Do not underestimate item 4. It is an offline systems problem, not just a quantizer flag. The no-NVMe rule applies to serving; using local disk as temporary offline calibration/quantization scratch is acceptable if the resulting serving artifact itself is RAM-resident.

### 6.3 Calibration data requirements

Evidence and practice point to:

- 128×2048 C4 segments as the canonical dense-model GPTQ baseline, but not enough for a 14,336-expert MoE if used naively;
- roughly 250k–1M+ tokens as a more plausible starting range;
- self-generated/model-distribution data can improve agreement for reasoning-heavy models;
- include coding, JSON/tool calling, multilingual text, math/reasoning, and the actual chat template;
- use disjoint held-out data for evaluation;
- monitor per-expert sample counts. Cold experts may need forced/oversampled routing offline or fallback shared statistics.

At average uniform routing, each expert in a block sees `N_tokens × 10/512` examples. For 262k tokens this is only about 5,120 examples per expert before skew. That is not luxurious for a 4096-dimensional down Hessian.

## 7. Q5 — packed format and CUDA kernel readiness on RTX 5080/sm_120

### 7.1 NemoChonk’s kernel problem is easier than the general serving problem

Decode is batch-1 expert GEMV:

- `up`: output 4096, reduction 768;
- `down`: output 768, reduction 4096.

Every token touches at most 280 expert pairs. PCIe transfer is the dominant cost. Even a simple fused dequantize+GEMV kernel can be adequate initially because:

- transferring 2-bit expert bytes over PCIe costs milliseconds;
- reading the same bytes once from VRAM costs well under a millisecond in aggregate at 813 GB/s;
- tensor-core efficiency matters much less at batch 1 than memory layout correctness and avoiding extra dequantized-materialization traffic.

The existing `expert_ffn.cu` kernel is already a fused row-wise MXFP4 dequant+GEMV and validates the relevant geometry. A scalar/IQ-like replacement can follow the same structural pattern. A trellis format cannot be dropped into the same loop trivially because its state dependencies and tile layout are more complex.

### 7.2 Format/kernel readiness matrix

| candidate | license | sm_120 readiness | kernel complexity | quality expectation at ~2.1 bpw | fit |
|---|---|---|---|---|---|
| EXL3/T16 trellis | MIT | Good/explicit in exllamav3; T16 artifacts build for CUDA arch 120 | High | Best expected | Best long-term, highest integration risk |
| GGUF IQ2/IQ3 | MIT (llama.cpp) | Good; active MMVQ/MMQ support and Blackwell measurements | Medium | Moderate | Best practical fallback |
| Custom scalar GPTQ/affine | Apache/MIT building blocks | Easy to compile natively | Low | Poor at uniform 2-bit | Control/baseline only |
| AQLM 1x16/2x8 | Apache-2.0 | Unknown/immature; community fork exists | Medium-high | Good | Backup research branch |
| VPTQ | MIT | Unproven, archived repo | Medium-high | Good in papers | Do not depend on it |
| FLUTE NF/int | Apache-2.0 | No credible sm_120 validation | Medium | Unclear/modest | Design reference only |
| GemLite/HQQ scalar | Apache-2.0 | Triton cc120 fixed upstream, but no MoE-specific proof | Low-medium | Weak/moderate | Rapid prototype only |
| BitBLAS | MIT | Poor/archived, CUDA13 issues | High dependency risk | N/A | Avoid |
| Marlin | Apache-2.0 | sm120 support exists upstream but MoE path has had severe bugs | N/A for 2-bit | N/A | Not a 2-bit solution |
| Original QuIP#/QTIP | GPLv3 | Research-grade | High | Strong in papers | Use ideas, not code |

### 7.3 EXL3/T16 is promising but not a drop-in

Positives:

- MIT license;
- active sm_120 work;
- fused/trellis CUDA implementations;
- MoE-aware conversion and mixed bitrate recipes;
- shapes are compatible in principle: NemoChonk reduction dimensions 768 and 4096 are multiples of common 128-wide rotation/tile sizes, and output widths are multiples of 16.

Risks:

- exllamav3 conversion expects conventional HF-style full-precision checkpoints, not NemoChonk’s custom MXFP4 pack;
- trellis layout is tightly coupled to exllamav3 kernels;
- batch-1 PCIe-streaming many-small-expert execution is not the same as exllamav3’s normal serving path;
- the experimental upstream CPU-offload path has its own constraints (reported examples include mul1-codebook experts, top-k ≤ 8, and layer-split operation); NemoChonk’s top-10 routing therefore cannot be assumed compatible;
- runtime Hadamard/input processing cost must be measured, though it is likely minor compared with PCIe in decode;
- numerical parity against the oracle must be re-established, not assumed.

T16/dsx artifacts (C evidence) show that a QTIP-like format can be integrated in a custom consumer-Blackwell MoE serving stack. They do not prove the port is easy.

### 7.4 GGUF IQ formats are the simplest credible fixed-size low-bit pack

The existing NemoChonk pack uses fixed-size expert blobs. A fixed recipe such as `up=IQ2_XXS/down=IQ2_XS` preserves fixed size across all experts while matching budget. That is a major systems advantage:

- no variable-length cache accounting initially;
- mature MIT-licensed decode references exist;
- CUDA kernels for these types are actively optimized in llama.cpp, including Blackwell-relevant work;
- both expert matrices contain an exact multiple of 256 weights and their row lengths (768/4096) are multiples of the relevant 32/256-style block geometries, so there is no padding tax;
- quality can be improved with a NemoChonk-specific imatrix.

The cost is format complexity: IQ2 grids/codebooks are more opaque than scalar affine integers. Lifting decode logic is still much easier than implementing trellis Viterbi decode correctly.

### 7.5 Scalar affine metadata arithmetic is unforgiving

A simple scalar int2 format is not automatically 2.0 bpw:

| scalar design | effective bpw |
|---|---:|
| int2, group32, fp16 symmetric scale | 2.5 |
| int2, group32, 1-byte power-of-two scale | 2.25 |
| int2, group64, fp16 symmetric scale | 2.25 |
| int2, group64, 1-byte scale | 2.125 |
| int2, group128, fp16 symmetric scale | 2.125 |

Asymmetric zero points add further metadata. Larger groups reduce bytes but increase quantization error. This is one reason vector/trellis or carefully designed K/I formats win: they spend metadata bits more efficiently.

## 8. Q6 — dense bf16 → FP8 attention projections

### 8.1 Consensus: FP8 linear weights are low-risk; do not confuse this with FP8 attention math

The strongest broad study, “Give Me BF16 or Give Me Death?” ([arXiv:2411.02355](https://arxiv.org/html/2411.02355), evidence grade A), evaluated FP8/INT8/INT4 across the Llama-3.1 family and found **FP8 W8A8 effectively lossless across model scales** in its tested configuration. [vLLM’s FP8 documentation](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/) similarly recommends:

- static per-output-channel FP8 weights;
- dynamic per-token FP8 activations;
- simple RTN, often no calibration data required;
- about 2× weight-memory reduction with minimal accuracy impact.

NVIDIA ModelOpt’s `fp8_default` recipe quantizes q/k/v/o and MLP/MoE linears to per-tensor FP8 W8A8 and describes FP8 as the safest aggressive option. At the same time, some production NVIDIA recipes conservatively leave attention GEMMs in BF16 while quantizing MoE/MLP GEMMs, showing that “usually safe” is not “automatically safe for every architecture.”

For NemoChonk, the lower-risk first step is **weight-only FP8 W8A16**:

- weights: E4M3, per-output-channel scale;
- activations: bf16/fp16 as today;
- attention score/softmax/value math unchanged;
- KV cache policy unchanged.

This avoids activation quantization error and avoids the separate long-context accumulation problems reported for FP8 attention/KV execution. It still halves dense weight bytes in decode, which is the main memory-bandwidth benefit.

### 8.2 Attention-specific caveats

Attention projections are not all equally sensitive. A component-wise attention-projection study ([arXiv:2609.26173](https://arxiv.org/abs/2609.26173), lower-bit but relevant directionally) finds V projections often dominate attention quantization error and layer identity is usually more predictive than reconstruction error. Practical quantization guides also often exclude first/last layers, `o_proj`, `down_proj`, and `lm_head` when recovering agentic quality.

NemoChonk is not a conventional full-attention transformer: only the sparse-MQA blocks have standard q/k/v/o-style projections, while most mixer blocks are GDP linear-attention variants with their own projection/state structure. Treat transformer component evidence as a prior, not a mapping. The tensor census and per-projection sensitivity measurement are mandatory.

Therefore the prudent rollout is:

1. start with q/k/v/o projection **weights only**, per-output-channel scales;
2. keep routers, norms, embeddings, output head, and mixer state paths unchanged;
3. if parity fails, first exclude the most sensitive layer/projection rather than abandoning FP8;
4. only after W8A16 passes consider W8A8 dynamic activation quantization for prefill/tensor-core acceleration.

### 8.3 Memory-system value is high even if attention-only savings are modest

The dense pack is documented as about 9.7 GiB. Full dense-linear FP8 would free close to 4.8 GiB, but **attention-only FP8 saves less** because dense FFNs, shared experts, output head, embeddings, mixer projections, and scale tables are also in the dense pack. A tensor census is required before quoting a precise VRAM gain.

Even a few GiB freed is architecturally important because it becomes expert-cache capacity. Combined with smaller expert blobs, this is the difference between a cache in the ~40 slots/block regime and one in the ~80–180 slots/block regime in the examples above.

### 8.4 sm_120 kernel feasibility

Consumer Blackwell supports FP8 pathways in current vLLM/TensorRT ecosystems. Marlin FP8 support is explicitly enabled for SM89 and SM120 in the vLLM kernel-generation logic, and vLLM documents W8A8 support on Blackwell. For Basalt, however, the easiest decode implementation is not tensor-core W8A8; it is a fused FP8-weight dequant + bf16/fp32 GEMV. E4M3 decode is simple, and batch-1 dense GEMV remains memory-bound. Tensor-core W8A8 can be deferred to prefill optimization.

## 9. Recommended experimental program

This sequence minimizes wasted CUDA work.

### Phase 0 — census and measurement harness

1. Build an exact dense tensor census: attention q/k/v/o, GDP projections, sparse-MQA projections, dense FFNs, shared experts, embeddings/head, router weights/biases, scale tables.
2. Freeze the oracle/teacher as the current validated MXFP4 engine.
3. Add offline simulation that can replace expert weights in the torch oracle with quantized-dequantized versions without writing a serving kernel.
4. Measure per-layer/per-projection sensitivity by noise injection or one-block-at-a-time quantization.
5. Extend routing telemetry beyond the current 3-sequence prefill panel: include generated decode continuations, code/JSON/tool tasks, reasoning, multilingual, and repeated sessions.

### Phase 1 — dense FP8 pilot

1. Implement offline bf16→E4M3 per-output-channel weight conversion and simulation.
2. Evaluate oracle parity and downstream behavior before writing optimized CUDA.
3. If parity passes, implement fused FP8-weight GEMV.
4. Reallocate freed VRAM to expert cache and measure hit-rate/throughput improvement.

This is likely the highest confidence memory win in the whole program.

### Phase 2 — calibration collection

Collect both cheap and expensive statistics if feasible:

- per-expert diagonal imatrix for `up` and `down`;
- exact routing counts and token-position/context distribution;
- optionally full or block Hessians for a pilot subset before committing to full collection.

Use current MXFP4 activations as the teacher distribution. Include sufficient tokens that even moderately cold experts have meaningful counts; use shared/fallback statistics for extremely cold experts.

### Phase 3 — quantizer bake-off in simulation only

Compare at matched effective bpw, not nominal payload bits:

1. uniform IQ2_XXS;
2. `up=IQ2_XXS/down=IQ2_XS` (2.1875 bpw fixed-size baseline);
3. a simple scalar affine format as control;
4. EXL3/T16-style trellis at approximately the same average bpw;
5. a sensitivity-mixed variant using the best format.

Measure:

- end-to-end logits cosine/KL/top-k agreement vs current MXFP4 oracle;
- perplexity/NLL on held-out calibration-like data;
- JSON/tool-calling validity;
- reasoning length, repetition, looping, and correctness;
- per-layer error propagation;
- effective bytes and estimated PCIe/cache impact.

Do not use weight RMSE as a gate except as a sanity diagnostic.

### Phase 4 — kernel implementation only after simulation passes

Implement in increasing complexity:

1. fixed-size GGUF/IQ-style candidate if it passes;
2. trellis candidate if its simulation advantage is large enough to justify the port;
3. mixed-precision metadata/cache support only after the base representation is stable.

### Phase 5 — hot/cold or dynamic tiering

Only after routing telemetry and base quantization exist:

- compute sensitivity × frequency × layer weighting;
- choose hot experts for higher precision or native MXFP4 retention;
- evaluate joint quality/PCIe/cache effects;
- consider DynaExq-style promotion only if static tiering leaves quality on the table;
- if the parity gate is ever relaxed, benchmark cache-aware routing/router bias at equal RAM and delivered bytes against simply choosing a lower-bit format.

## 10. Ranked shortlist

Compact decision matrix (quality means expected quality at the byte budget, not standalone paper quality):

| rank | candidate | expected quality | implementation cost | NemoChonk system fit | role |
|---:|---|---|---|---|---|
| 1 | EXL3/T16 calibrated mixed precision | High | High | Medium | research-leading expert format |
| 2 | fixed asymmetric GGUF/IQ recipe | Medium | Medium | High | first production-shaped fallback |
| 3 | DynaExq-like hot/cold tiering | Potentially high | High | High architecturally | phase-2 multiplier |
| 4 | dense weight-only FP8 | Very high retention | Low-medium | High | orthogonal do-first lever |
| 5 | scalar GPTQ/HQQ affine | Low at 2-bit | Low | High mechanically | control/ablation only |
| 6 | AQLM/VPTQ/FLUTE branches | Good in some papers | Medium-high | Low/uncertain | do not invest now |

### 1. EXL3/T16-style calibrated mixed precision — best long-term quality path

**Configuration:** tensor/layer/expert-aware trellis/vector quantization, Hadamard rotation, Hessian-aware rounding; target 2.1–2.25 effective bpw; protect `down` more than `up`; protect all non-expert paths.

- Expected quality: **highest** at target bits.
- Implementation cost: **high**.
- License/kernel fit: MIT, active sm_120 ecosystem, but not drop-in.
- Main unknown: cascade quality from MXFP4 and decode integration cost.
- Decision: pursue as the research-leading candidate after simulation proves benefit.

### 2. Fixed asymmetric GGUF/IQ recipe — best practical fallback

**Configuration:** `up=IQ2_XXS` (2.0625 bpw), `down=IQ2_XS` (2.3125 bpw), average 2.1875 bpw / 22.97 GiB, NemoChonk-specific imatrix. Use selective promotion only if needed.

- Expected quality: moderate; likely below trellis but materially better than naive scalar.
- Implementation cost: medium.
- License/kernel fit: strong; fixed-size blobs and mature MIT decode references.
- Main unknown: whether imatrix is enough for NemoChonk’s down projections and oracle parity.
- Decision: best first production-shaped experiment.

### 3. DynaExq-like hot/cold precision tiering — architecturally attractive phase 2

**Configuration:** low-bit cold experts plus higher-precision hot/sensitive experts, potentially retaining selected native MXFP4 experts; allocation uses routing frequency × sensitivity × layer.

- Expected quality: high for a given average bit budget if tiering is done well.
- Implementation cost: high because cache slots, PCIe bytes, kernel dispatch, and versioning become variable.
- License/kernel fit: independent of any one format.
- Main unknown: joint effect on cache hit rate and PCIe traffic; high-precision hot blobs may reduce performance if not co-managed.
- Decision: adopt as a design principle, not as the first implementation.

### 4. Dense weight-only FP8 — do-first orthogonal lever

**Configuration:** FP8 E4M3 per-output-channel weights, bf16/fp16 activations, initially attention projections and then possibly other dense linears; routers/norms/head unchanged.

- Expected quality risk: lowest of all options.
- Implementation cost: low-medium.
- Memory effect: up to ~half of the dense tensors in scope; frees VRAM for expert cache.
- Main unknown: exact attention-only byte savings and model-specific sensitive projections.
- Decision: proceed before or alongside expert quantization.

### 5. Scalar GPTQ/HQQ custom affine 2-bit — control only

**Configuration:** group64/128 scalar int2 or NF2 with activation-aware clipping/GPTQ.

- Expected quality: poor at uniform 2-bit, possibly acceptable in a highly mixed average but not competitive as the main representation.
- Implementation cost: lowest.
- Use: ablation baseline and debugging reference.
- Decision: do not ship as the primary format.

### 6. AQLM/VPTQ/FLUTE branches — do not invest now

These have meaningful research value, but they are dominated for NemoChonk:

- AQLM: good quality but rigid format and uncertain sm_120/MoE fit;
- VPTQ: strong paper results but archived and operationally immature;
- FLUTE: flexible but insufficient 2-bit quality and sm_120 evidence.

### Explicitly rejected

- uniform scalar/RTN 2-bit requantization of all experts;
- uniform `Q2_K` at 2.625 bpw because it misses the memory target;
- treating weight RMSE as evidence of end-to-end quality;
- relying on any NVMe-backed serving path.

## 11. Honest unknowns that must decide the final design

1. **Can any ~2.1–2.25 bpw cascade pass cosine ≥0.996 oracle parity?** No surveyed evidence proves this. The strict gate may require a higher bit budget or a looser behavioral definition of parity.
2. **How much better is trellis/EXL3 than IQ2 on NemoChonk specifically?** Dense-model literature cannot answer this; the formats must be compared at matched effective bytes on the same teacher.
3. **What exact metadata overhead does EXL3/T16 cost at NemoChonk’s shapes?** Nominal trellis bitrates, scale/sign side information, padding, and per-tensor recipe overhead must be accounted before claiming a 2.0/2.25 bpw fit.
4. **Does `down` remain more sensitive after accounting for NemoChonk’s clamped-squared nonnegative activation?** Likely, but not proven.
5. **How much calibration is enough for 14,336 experts?** Especially for cold experts and 4096-dimensional down Hessians.
6. **What is the real generated-decode popularity distribution?** Current evidence is teacher-forced prefill over three short panels only.
7. **What exact fraction of the 9.7 GiB dense pack is attention q/k/v/o?** This determines the VRAM benefit of attention-only FP8.
8. **How much runtime cost do Hadamard/input transforms and trellis decode add?** Probably small relative to PCIe in decode, but unmeasured in Basalt.
9. **Can full or block Hessians be computed within host memory/time constraints?** Full down Hessians are the largest hidden offline cost.
10. **How does concurrency change hot/cold tiering?** Multiple sessions may share hot experts and improve cache reuse, but they also increase bandwidth pressure.
11. **Does the current oracle itself depend on consumer-Blackwell MXFP4 kernel behavior?** If yes, cross-kernel comparisons must control for that before attributing drift to requantization.

## 12. Key sources consulted

Representative sources, grouped by evidentiary role:

### Vector/trellis/scalar quality

- VPTQ, EMNLP 2024: <https://aclanthology.org/2024.emnlp-main.467.pdf> and <https://arxiv.org/html/2409.17066>
- QTIP, NeurIPS 2024: <https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf>
- QuIP#: <https://github.com/Cornell-RelaxML/quip-sharp> (GPLv3)
- QTIP code: <https://github.com/Cornell-RelaxML/qtip> (GPLv3)
- AQLM: <https://github.com/Vahe1994/AQLM> (Apache-2.0)
- GPTQ: <https://github.com/IST-DASLab/gptq> (Apache-2.0)
- HQQ: <https://github.com/mobiusml/hqq> (Apache-2.0)
- FLUTE: <https://github.com/HanGuo97/flute> (Apache-2.0)

### MoE sensitivity and allocation

- Mixtral offloading / MoE sensitivity: <https://arxiv.org/abs/2312.17238>
- DynaExq: <https://arxiv.org/html/2511.15015>
- Cache-Prior controlled comparison: <https://chiumiento.com/moe-offloading-cache-prior/> and <https://github.com/steadfastgaze/moe-offloading-cache-prior>
- NemoChonk local popularity measurement: `opt/expert-popularity.md`

### Cascaded quantization practice

- llama.cpp quantize documentation: <https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md>
- llama.cpp tensor encoding schemes: <https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes>
- dsx MXFP4 + 3-bit / 2-bit comparison card: <https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1017-dsx-mxfp4>
- Lucebox ROCMFP cascade comparison card: <https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF>
- These last two are C/D community evidence; recheck exact revisions before relying on numbers externally.

### Kernels and sm_120

- exllamav3: <https://github.com/turboderp-org/exllamav3> (MIT)
- EXL3 Qwen3-30B-A3B project measurements: <https://huggingface.co/turboderp/Qwen3-30B-A3B-exl3>
- llama.cpp CUDA MMQ/MMVQ sources and Blackwell performance PRs: <https://github.com/ggml-org/llama.cpp>
- vLLM AQLM support PR: <https://github.com/vllm-project/vllm/pull/3287>
- Marlin: <https://github.com/IST-DASLab/marlin> (Apache-2.0)
- vLLM Marlin sm_120 issue/PR history: <https://github.com/vllm-project/vllm/pull/40923>
- BitBLAS/GemLite/FLUTE/VPTQ repositories as cited above

### FP8 dense/attention evidence

- “Give Me BF16 or Give Me Death?”: <https://arxiv.org/html/2411.02355>
- vLLM FP8 W8A8 docs: <https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/>
- NVIDIA ModelOpt PTQ recipes: <https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt_recipes/ptq.md>
- TensorRT-LLM FP8 guide: <https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/fp8-quantization.html>
- vLLM FP8 KV/attention state report: <https://vllm.ai/blog/2026-04-22-fp8-kvcache>

## 13. Final recommendation in one paragraph

Use dense weight-only FP8 as the low-risk first memory lever. For experts, do not ship a naive uniform 2-bit requantization. Run a simulation-first bake-off at a strict effective-byte budget around 2.1–2.25 bpw. The two serious candidates are (a) an EXL3/T16-style calibrated trellis format with sensitivity-aware mixed allocation and (b) a fixed-size IQ2 asymmetric fallback (`up` 2.0625 / `down` 2.3125 bpw). Use NemoChonk-specific routing/activation calibration, protect `down` and all dense/router/head paths, and only then layer hot/cold expert tiering on top. If neither candidate passes the oracle-parity gate, the honest conclusion is that the current 20–24 GiB target is incompatible with lossless-first serving; the decision then becomes relaxing parity or increasing memory, not searching for a magic uniform 2-bit format.
