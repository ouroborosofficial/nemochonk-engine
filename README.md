# NemoChonk Engine

A high-performance local inference engine and asymmetric imatrix quantization toolkit for **Mistral 5 Nano (`NemoChonk-95B-A7B`)**, built on [Basalt](https://github.com/jesdga95/basalt) (`v0.8.0`).

Designed to run a **95B-parameter hybrid Gated-DeltaNet (GDP) + SparseMQA (DSA) + 512-expert Latent MoE + Native 1-Layer Repeated MTP** model at **full 262,144 context** on a single **16 GB consumer GPU + 64 GB host RAM**, with zero NVMe streaming during decode.

> **Status:** Exp 0–7 complete. Full held-out quality & long-context needle reports, and multi-architecture (Ampere / Ada / Hopper / Blackwell) CMake unlocking are actively in progress and this README will be updated as each finishes.

---

## Current Verified Performance

Measured on an **NVIDIA RTX 5080 (16 GB VRAM, `789.5 GB/s` D2D)** + **AMD Ryzen 9 9950X3D (16 cores, 96 MiB 3D V-Cache, 64 GB DDR5)** using the quantized pack **`nemochonk-q3k2k-q8d.basalt` (45.72 GB)**, resident `--serve`, **262,144 context**, `--kv q4`, zero-NVMe:

| Workload | Baseline (Exp 0) | Current (Exp 6) | Speedup | Notes |
|---|---:|---:|---:|---|
| **Solo Decode — Code** (`--spec 8`, default) | `55.66 tok/s` | **`131.94 tok/s`** *(peak `145.63`)* | **`2.37×`** | Native 1-layer repeated MTP (`81.2%` draft accept, `7.58 ms/tok`) |
| **Solo Decode — Prose** (`--spec 8`, default) | `55.66 tok/s` | **`94.45 tok/s`** *(peak `104.73`)* | **`1.70×`** | Native MTP (`65.0%` draft accept, `10.59 ms/tok`) |
| **Solo Decode — Non-Spec** (`--spec 0`) | `55.66 tok/s` | **`77.24–77.86 tok/s`** | **`1.40×`** | Hybrid GPU + AVX-512 CCD0 zero-PCIe MoE (`cv=0.27%`) |
| **Batched Prefill — 1,024 tok** | `~75.8 tok/s` | **`1,712.7 tok/s`** | **`22.6×`** | Chunked (`B<=64`) INT8 Tensor-Core `mmq` + hit-first batched MoE |
| **Batched Prefill — 4,096 tok** | `~75.8 tok/s` | **`1,274.0 tok/s`** | **`16.8×`** | Exact 32/32 greedy parity vs serial prefill |
| **Concurrent Decode (`--max-running 2`)** | `43.20 agg tok/s` | **`78.58 agg tok/s`** | **1.82×** | True batched multi-session `decode_batch`: one dense-weight + LM-head read across all rows of all sessions (bitwise-identical to solo, greedy) |
| **Concurrent Decode (`--max-running 4`)** | `43.20 agg tok/s` | **`86.15 agg tok/s`** | **1.99×** | Same batched path; batch capacity widened to 32 rows (Exp 7b) so 4-slot groups with full speculative windows batch instead of falling back |

Full experiment-by-experiment A/B history is tracked in [`docs/nemochonk/ledger.jsonl`](docs/nemochonk/ledger.jsonl).

---

## Quantization Architecture (`nemochonk-q3k2k-q8d.basalt`)

To fit the 95B-A7B model cleanly into 16 GB VRAM + 64 GB RAM with minimal perplexity loss and zero SSD paging:

| Component | Quantization | Size | Residency |
|---|---|---:|---|
| **Dense trunk (40 blocks: GDP, DSA, shared FFN, router, norms, LM head)** | `Q8_0` | `4.20 GiB` | 100% resident in VRAM |
| **Routed MoE experts (28 layers × 512 experts, non-gated latent `768→4096→768`)** | Asymmetric imatrix **`Q3_K` up + `Q2_K` down** | `36.80 GiB` | Zero-NVMe split: popularity-ranked static VRAM + dynamic-LRU VRAM + pinned direct-DMA cold RAM |
| **MTP drafter dense layer (25 compacted tensors)** | `Q8_0` | `81.9 MiB` | 100% resident in VRAM |
| **MTP drafter routed experts (512 experts)** | Lossless **`MXFP4`** | `1.59 GiB` | Pinned host RAM + **160-slot dynamic-LRU VRAM cache** (`~510 MiB`) |
| **KV & Indexer caches (8 DSA layers, 262K context)** | `--kv q4` (`fp8_ds_mla` / Q4) | — | 100% resident in VRAM (default) |
| **Total pack size** | — | **`45.72 GB`** | Down from `63.32 GB` lossless `nemochonk.basalt` |

> **Weights — download the prebuilt pack from Hugging Face: [ouroborosofficial/nemochonk-nano-95b](https://huggingface.co/ouroborosofficial/nemochonk-nano-95b)** — `nemochonk-q3k2k-q8d.basalt` (45.72 GB). The pack exceeds GitHub's 100 MB file limit and is not stored in git. All quantization, imatrix calibration, popularity profiling, and `.basalt` packing scripts are included under [`tools/nemochonk/`](tools/nemochonk/) so you can also reproduce the exact pack from upstream safetensors.

### Reproducing the Quantized Pack

```bash
# 1. Collect activation imatrix calibration statistics
python tools/nemochonk/collect_imatrix.py --help

# 2. Measure per-layer expert popularity for static VRAM placement
python tools/nemochonk/measure_expert_popularity.py --help

# 3. Quantize routed experts (asymmetric Q3_K up + Q2_K down) & dense weights (Q8_0)
python tools/nemochonk/quant_experts.py --help

# 4. Repack into a single .basalt archive with native MTP sections
python tools/nemochonk/repack_nemochonk_gguf.py --help
```

---

## Key Engine Optimizations

- **Zero-NVMe Non-Duplicated Expert Tier (`src/models/nemochonk/expert_stream.cpp`):** Splits 14,336 experts across static VRAM, dynamic-LRU VRAM, and page-locked direct-DMA cold RAM with zero duplicate copies and async non-blocking background promotion (`BASALT_HYBRID_BG_K=2`).
- **Hybrid GPU + AVX-512 CPU Cold-Expert MoE (`src/models/nemochonk/cpu_moe.cpp`):** Evaluates VRAM hits on GPU and cold RAM misses concurrently on CCD0 AVX-512 cores (skipping `tanh` for `v <= 0`, contiguous expert-outer `drain_down` streaming) to eliminate PCIe DMA stalls.
- **Grouped Multi-Token GPU MoE (`iq_moe_relu2_grouped` in `src/kernels/cuda/iq_kernels.cu`):** Batches all VRAM-hit experts across a speculative/concurrent window into 2 launches/layer via constant memory (`gmoe`: `28.0 ms` → `0.67 ms`, 42× launch-overhead reduction), supporting `Q2_K`, `Q3_K`, `Q4_K`, and `MXFP4`.
- **Register-Resident `BN`-Templated `Q8_0` GEMV/GEMM (`src/models/nemochonk/kernels/nemochonk_ops.cu`):** Templated across `BN ∈ {2,3,4,5,6,8,16}` with fused multi-projection (`multi3` DSA QKV, `multi4` GDP QKV/gate), fused `wide_read→q8_1`, fused `rmsnorm_f32→q8_1`, and `q8_0_gemv_relu2_q8_1`.
- **Native 1-Layer Repeated MTP Speculative Decoding (`src/models/nemochonk/session_mtp.cpp`):** Full GDP state/conv snapshot + exact partial-accept rollback, DSA KV/indexer window verification, confidence early-stop (`BASALT_MTP_MIN_CONF=0.25`), and 160-slot dynamic-LRU VRAM caching for MTP `MXFP4` experts.
- **Batched Prefill (`src/models/nemochonk/session_forward.cpp`):** Chunked `B<=64` INT8 Tensor-Core `mmq` dense GEMMs + exact DSA identity short-circuit for `pos <= 2048`.

---

## GPU-Agnostic Support & Roadmap

NemoChonk's own CUDA & CPU implementation is designed to be **hardware-adaptive** across GPUs and CPUs:
- **Dynamic VRAM sizing:** Automatically queries `cudaMemGetInfo` at startup to size static + dynamic-LRU expert slots to whatever VRAM your GPU has (8 GB, 12 GB, 16 GB, 24 GB, 32 GB, 48 GB, 80 GB+) while respecting OS/WDDM reserves (`--vram-reserve-mib`).
- **Standard CUDA compute paths:** NemoChonk's `Q8_0` GEMV/GEMM (`__dp4a`), grouped MoE (`iq_moe_relu2_grouped`), GDP decode, and DSA decode use standard CUDA primitives portable across **Ampere (`sm_80`/`sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`/`sm_120`/`sm_121`)**.
- **Automatic CPU topology detection:** Detects physical cores and L3/CCD groups (`AVX-512`, `AVX2`, `NEON`) automatically for hybrid cold-expert evaluation.
- **Multi-architecture CMake unlock (next up after Exp 7):** Upstream Basalt's `cmake/target_arch.cmake` currently gates builds to `sm_120`/`sm_121`. We are unlocking `-DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;100;120"` for standalone `-DBASALT_MODELS=nemochonk` builds so any Ampere+ NVIDIA GPU can compile and run out of the box without requiring Blackwell.

---

## Quickstart — zero to chat

**Requirements:** NVIDIA GPU (see note), CUDA 13.0+ toolkit, cmake, Python 3.10+, ~46 GB disk for
the pack, and enough combined VRAM+RAM for the model — the reference configuration is a 16 GB GPU
with 64 GB system RAM; smaller RAM works down to ~48 GB combined because experts yield to the OS
under pressure.

```bash
# 1. Download the quantized pack (45.72 GB)
huggingface-cli download ouroborosofficial/nemochonk-nano-95b nemochonk-q3k2k-q8d.basalt

# 2. Build the engine (Windows / Linux)
cmake --preset release -DBASALT_MODELS=nemochonk
cmake --build --preset release --target basalt

# 3. The HTTP wrapper needs one python package
pip install regex

# 4. Serve — OpenAI- and Anthropic-compatible API on 127.0.0.1:8080
./bin/basalt serve /path/to/nemochonk-q3k2k-q8d.basalt
```

*(Note: until the multi-arch CMake unlock lands, builds target Blackwell — pass
`-DCMAKE_CUDA_ARCHITECTURES=120` on discrete Blackwell GPUs or `121` on GB10/Arm64.)*

```bash
# 5. Chat
curl http://127.0.0.1:8080/v1/chat/completions   -H "Content-Type: application/json"   -d '{"model":"nemochonk-q3k2k-q8d","messages":[{"role":"user","content":"hello"}],"max_tokens":128}'
```

`basalt serve` spawns the Python API wrapper (`serve/`) over the engine child process — OpenAI
`/v1/chat/completions`, `/v1/completions`, `/v1/models`, plus Anthropic `/v1/messages`. For a
multi-model or tuned deployment use a config file instead:

```json
{
  "version": 2,
  "models": [
    { "model": "/path/to/nemochonk-q3k2k-q8d.basalt", "alias": "nemochonk",
      "kv": "q4", "max-context": 262144, "max-running": 4 }
  ],
  "server": { "port": 8080 }
}
```

```bash
./bin/basalt serve --config basalt_config.json
```

### Engine tuning flags

Defaults automatically enable `--kv q4`, `262144` context, zero-NVMe VRAM+RAM expert tiering, hybrid CPU+GPU MoE, and `--spec 8` native MTP speculative decoding. Useful flags & environment overrides:
- `--spec 0|4|6|8` — disable or tune MTP speculative window length (default `8`)
- `--kv q4|fp8` — KV cache quantization (default `q4`)
- `--max-running N` — concurrent request slots
- `BASALT_MTP_VRAM_SLOTS=160` — dynamic-LRU VRAM slots for MTP `MXFP4` experts (`0` to keep 100% in RAM)
- `BASALT_MTP_MIN_CONF=0.25` — MTP draft confidence early-stop threshold
- `BASALT_HYBRID_BG_K=2` — async background VRAM promotion burst per layer

### Run Benchmarks & Quality Evaluation

```bash
# Resident solo decode A/B benchmark
python tools/nemochonk/bench_ab.py --mode solo --samples 6 --max-new 128

# Batched prefill benchmark (p38 / p256 / p1024 / p4096)
python tools/nemochonk/bench_prefill.py

# Held-out quality gate vs lossless reference
python tools/nemochonk/eval_heldout_basalt.py --mode eval --model /path/to/nemochonk-q3k2k-q8d.basalt --kv q4 --max-new 32
```

---

## Documentation & Attribution

- Architecture specifications: [`docs/nemochonk/SPEC-GRAPH.md`](docs/nemochonk/SPEC-GRAPH.md), [`SPEC-GDP.md`](docs/nemochonk/SPEC-GDP.md), [`SPEC-DSA.md`](docs/nemochonk/SPEC-DSA.md), [`SPEC-MOE-MTP.md`](docs/nemochonk/SPEC-MOE-MTP.md)
- Quantization & tier design notes: [`docs/nemochonk/quant-landscape.md`](docs/nemochonk/quant-landscape.md), [`expert-streaming-design.md`](docs/nemochonk/expert-streaming-design.md)
- Built on upstream [Basalt](https://github.com/jesdga95/basalt) (original README preserved at [`docs/UPSTREAM-BASALT-README.md`](docs/UPSTREAM-BASALT-README.md)). See [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).
