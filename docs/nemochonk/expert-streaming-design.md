# NemoChonk expert streaming v2 design

Status: implemented as the **oracle-parity bootstrap architecture**, not yet the user's amended no-NVMe end state. This distinction is now explicit because `opt/CONSTRAINTS.md` contains two incompatible memory directives:

1. the original binding section requires file-backed experts + OS page cache and forbids a 44.6 GiB committed host copy;
2. the later amendment says file-backed mmap streaming is rejected, requires VRAM+RAM residency, and puts lower-bit expert quantization on the critical path because 44.6 GiB does not fit.

With only the present lossless MXFP4 expert mass, both directives cannot be satisfied at once. The implementation in this lane therefore preserves the correctness gate first: a file-backed/page-cache host tier plus pinned DMA ring plus VRAM LRU cache. It is the correctness/prototype substrate. The same pipeline and cache interfaces are the ones a quantized RAM-resident host store must plug into; the quant format itself is a separate lane. Any sub-MXFP4 lossy format cannot preserve the current oracle-parity gate bit-for-bit and needs an explicit user-approved quality gate.

## Measured facts

Machine measurements in `opt/THEORY.md`:

- pinned H2D: 28.8 GB/s; pageable H2D: 20.3 GB/s; device-memory bandwidth: 813 GB/s;
- RTX 5080 16 GB, production server about 2.2 GB resident;
- host RAM 61.6 GB total, about 39.7 GB free at measurement;
- D: scattered expert-size reads only about 1.6-1.7 GB/s, not scaling with four readers;
- one expert blob: exactly 3,342,336 bytes;
- worst-case routed traffic: 28 x 10 x 3,342,336 = 935 MB/token, so zero-reuse pinned PCIe ceiling is about 31 tok/s;
- baseline rigorous ledger: decode median 4.05 tok/s, prefill 9 tokens in about 4.78 s, correctness PASS.

Popularity measurement now exists (`opt/expert-popularity.md`, raw JSON beside it): 3 varied teacher-forced sequences, 54 positions, 15,120 selections, 5,073 distinct `(block, expert)` pairs.

Important results:

| slots per MoE block | total slots | approx cache bytes | measured independent-LRU hit rate |
|---:|---:|---:|---:|
| 16 | 448 | 1.43 GiB | 36.38% |
| 32 | 896 | 2.86 GiB | 48.56% |
| 64 | 1792 | 5.72 GiB | 57.58% |
| 128 | 3584 | 11.43 GiB | 64.18% |
| 256 | 7168 | 22.86 GiB | 66.44% |

Infinite-cache temporal reuse inside the measured traces is 66.45%. Routing is therefore neither hopeless nor highly concentrated. Later blocks are much more concentrated than early blocks; uniform per-layer capacity is a first approximation, and popularity-weighted capacity may become worthwhile after measured decode traces confirm the same shape.

## Bootstrap architecture implemented in this lane

Three levels:

1. **VRAM hot cache.** One contiguous device arena of uniform expert slots, allocated only after dense weights, weight preparation, session state, workspace and sampler reserve are resident. Auto size is real `cudaMemGetInfo` free memory minus the larger of `--vram-reserve-mib` and a 512 MiB safety reserve, with smaller auto retries if the contiguous allocation fails. Keys are `(engine block, expert)`. Replacement is LRU inside uniform per-MoE-block partitions, because the existing shared-tier documentation shows unconstrained global admission lets early layers monopolize capacity.
2. **Small pinned DMA ring.** 96 pinned slots of one blob each, 306 MiB total. This is strictly bounce memory, not a host expert store. Four memcpy workers fill ring slots; one non-blocking copy stream issues pinned-to-VRAM copies.
3. **Memory-mapped pack file as the parity-preserving host source.** Hot bytes live in OS page cache without committed process memory. `platform::advise_willneed` is issued for selected miss ranges before workers are woken. This meets the original constraint, but is explicitly **not** the amended no-NVMe serving end state.

No 44.6 GiB host commit is made. In fact the previous optional whole-section host copy has been removed: expert bytes are never a load item.

## Pipeline timing

Router selections for block `b` are known only after block `b`'s router runs. Within that constraint the pipeline is:

```text
compute stream:  router GEMV + top-k -> latent GEMV continues
control stream:  waits only on router event -> pinned ids/weights D2H -> host event sync
host:            prepare all 10 experts together
                   hits: no transfer
                   misses: choose victim cache slots + pinned ring slots
                           prefetch mapped ranges + queue memcpy jobs
GPU:             hit expert kernels start first
workers:         file/page-cache -> pinned ring, several blobs at once
copy engine:     pinned ring -> victim VRAM slots back-to-back
GPU:             miss expert kernels as individual copy events are queued/ready
```

The router copyback no longer synchronizes the whole compute stream and no longer uses pageable stack memory. This removes a per-MoE-block full-pipeline drain and lets the latent projection overlap the tiny D2H copyback.

## CUDA ordering and cache correctness

Every VRAM slot owns one CUDA event. It forms a linear chain of operations touching that slot:

- before overwrite, the copy stream waits on the previous slot event;
- after H2D copy, the copy stream records the event;
- a compute stream waits on the event before launching the expert kernel;
- after the expert kernel launch, the compute stream records the event as the latest use.

Eviction removes the old key at decision time, so a later lookup cannot mistake incoming bytes for the evicted expert. No host-side eviction synchronization is needed: stream ordering protects prior uses. A model-level gate serializes only the short host-side prepare/launch region across sessions, preventing unchained concurrent re-records; it is not held for GPU completion.

The pinned ring has its own per-slot completion events. A ring slot is not reassigned until its H2D copy has completed.

## Numerics contract

Streaming moves bytes only. The K2 kernel and fp32 expert accumulation are unchanged.

V2 may execute independent expert kernels hit-first. Numerics remain oracle-order because:

- every expert output lands in its own `y[10][768]` fp32 row;
- expert outputs are independent functions of the same latent and their own weights;
- weighted accumulation into `expert_sum` iterates in original router emission order.

`validate-streaming-parity.ps1` is the strong regression gate: v1 and v2 logits should be bit-identical for the same teacher-forced run. `validate-e2e.ps1` remains the oracle-parity gate.

## Fallback and diagnostics

`--diag-tier-vram 0` explicitly disables v2 and keeps the synchronous v1 path. Positive `--diag-tier-vram N` remains a fixed per-layer diagnostic. If v2 cannot initialize, startup logs a warning and falls back to v1 rather than refusing the model.

`--expert-cache N` is an exact total-slot diagnostic override. Auto sizing is the production path.

## End-state no-NVMe design implications

The amendment's target cannot be reached with the current lossless expert mass. The end-state host tier should preserve this lane's externally visible structure but replace the source bytes:

```text
quantized RAM expert store (~20-24 GiB target)
        -> pinned DMA ring (same)
        -> VRAM hot cache (same)
        -> K2-compatible compute (new dequant/kernel path required)
```

Unresolved quant-lane questions that must not be hidden:

- whether a 2-2.5 bpw format can meet quality with grouped residual/scale metadata;
- whether K2 consumes the quant format directly or dequantizes into the present MXFP4 blob contract;
- whether quantization is static offline, calibration-aware, or error-corrected;
- what quality gate replaces oracle parity for the lossy configuration;
- whether dense-side fp8/mxfp4 relief is needed to enlarge the VRAM expert cache.

Until those exist, calling the mmap bootstrap the final serving architecture would be false.

## Validation and benchmark plan

1. Build: `powershell -NoProfile -ExecutionPolicy Bypass -File D:\nemochonk-work\build-nemochonk.ps1 -Target basalt`
2. Oracle validation: `powershell -NoProfile -ExecutionPolicy Bypass -File D:\nemochonk-work\validate-e2e.ps1`
3. v1/v2 regression: `powershell -NoProfile -ExecutionPolicy Bypass -File D:\nemochonk-work\validate-streaming-parity.ps1`
4. Interleaved benchmark: `powershell -NoProfile -ExecutionPolicy Bypass -File D:\nemochonk-work\bench-decode.ps1 -Samples 6 -MaxNew 32`
5. Optional host-memory mechanism probe: `powershell -NoProfile -ExecutionPolicy Bypass -File D:\nemochonk-work\run-measure-memory-tiers.ps1` (large-commit probe remains opt-in and is not a design recommendation).

Report v1 and v2 medians, spread, cache slot count from startup output, and any anomaly. A v2 result above the ~31 tok/s zero-reuse ceiling is not inherently impossible, but it must be explained by measured cache hits.
