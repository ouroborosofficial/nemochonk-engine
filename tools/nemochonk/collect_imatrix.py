"""Collect a real, diverse, high-rank (>=1024 tokens) imatrix + routing trace
directly from the lossless GPU basalt.exe engine, plus save a strictly disjoint
held-out evaluation suite for end-to-end KL & greedy generation quality gates.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

OPT = Path(r"D:\nemochonk-work\opt")
TEKKEN_JSON = Path(r"D:\nemochonk-work\weights\tekken.json")
BASALT_EXE = Path(r"D:\nemochonk-work\basalt-src\bin\basalt.exe")
PACK_PATH = Path(r"D:\nemochonk-work\packs\nemochonk.basalt")

# ---------------------------------------------------------------------------
# Diverse calibration corpus (~1,100+ tokens across 6 domains, truncated to 1024)
# Strictly disjoint from HELDOUT_PROMPTS below.
# ---------------------------------------------------------------------------
CALIB_TEXT = """\
# Systems Architecture & Memory Hierarchy Notes

Modern GPU inference engines balance three independent bottlenecks: arithmetic throughput,
HBM memory bandwidth, and host-to-device interconnect latency. For sparse Mixture-of-Experts
transformers, decode batch size one is strictly bandwidth-bound on the active parameters, while
cold routed experts must reside in host memory without incurring secondary storage faults.
When quantization preserves zero-centered grids and group-wise scaling factors, post-training
compression retains surprising fidelity across reasoning, coding, and factual recall.

Historical perspective: During the early fifteenth century, maritime navigation across the
Mediterranean and Atlantic depended on portolan charts, magnetic compasses, and dead reckoning.
Shipwrights in Portugal adapted lateen sails alongside square rigging on caravels, enabling
vessels to tack closer to headwinds along the West African coast. Trade networks linked timber,
grain, textiles, spices, and silver across ports from Bruges and Lisbon to Alexandria and Genoa.

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import heapq
import math

@dataclass
class CacheEntry:
    key: Tuple[int, int]
    weight_bytes: int
    last_used: int
    freq: int = 1

class AdaptiveTierCache:
    \"\"\"Hybrid LFU/LRU placement policy for sparse expert weights.\"\"\"

    def __init__(self, capacity_slots: int) -> None:
        self.capacity = capacity_slots
        self.clock = 0
        self.entries: Dict[Tuple[int, int], CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def access(self, layer_id: int, expert_id: int, nbytes: int) -> bool:
        self.clock += 1
        key = (layer_id, expert_id)
        if key in self.entries:
            ent = self.entries[key]
            ent.last_used = self.clock
            ent.freq += 1
            self.hits += 1
            return True
        self.misses += 1
        if len(self.entries) >= self.capacity:
            victim = min(
                self.entries.values(),
                key=lambda e: (e.freq * 0.25 + e.last_used * 0.75),
            )
            del self.entries[victim.key]
        self.entries[key] = CacheEntry(key, nbytes, self.clock)
        return False

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
```

```cpp
#include <cstdint>
#include <cmath>
#include <algorithm>

struct RingBuffer {
    uint32_t head = 0;
    uint32_t tail = 0;
    uint32_t mask = 0;
    float* storage = nullptr;

    inline bool push(float v) noexcept {
        if (((head + 1u) & mask) == tail) return false;
        storage[head] = v;
        head = (head + 1u) & mask;
        return true;
    }

    inline bool pop(float& out) noexcept {
        if (tail == head) return false;
        out = storage[tail];
        tail = (tail + 1u) & mask;
        return true;
    }
};
```

Tool call example (JSON):
{
  "tool_call_id": "call_8f3a19c2",
  "function": "query_inventory_metrics",
  "arguments": {
    "warehouse_ids": ["WH-EU-04", "WH-US-11", "WH-AP-02"],
    "window": {"start": "2026-11-01T00:00:00Z", "end": "2026-12-01T00:00:00Z"},
    "include_backorders": true,
    "percentiles": [50, 90, 95, 99],
    "filters": {"category": "industrial_sensors", "min_unit_cost_usd": 42.50}
  },
  "response": {
    "status": "ok",
    "rows_scanned": 148920,
    "summary": {"fill_rate": 0.9842, "median_lead_days": 3.4, "p99_lead_days": 11.8}
  }
}

Mathematical derivation:
Let A in R^{m x n} have singular value decomposition A = U Sigma V^T, where sigma_1 >= sigma_2 >= ... >= sigma_r > 0.
For an input covariance matrix H = E[x x^T] = X^T X / N, the expected squared output perturbation under weight
quantization error Delta W = W_q - W is:
    E[|| (W_q - W) x ||_2^2] = tr(Delta W * H * Delta W^T) = sum_i || (Delta W)_i H^{1/2} ||_2^2.
When H is approximated by its diagonal h_j = E[x_j^2], minimizing the importance-weighted squared error
reduces to choosing scales s and integer codes q_ij to minimize sum_j h_j (w_ij - s * q_ij)^2.
For a non-gated squared-ReLU activation f(u) = relu(c * tanh(u / c))^2, first-order perturbation yields
delta f(u) ~ 2 * f(u)^{1/2} * sech^2(u / c) * delta u, amplifying errors in large positive pre-activations.

SQL & Operations Debugging Log:
SELECT region, COUNT(*) AS active_jobs, AVG(latency_ms) AS mean_ms,
       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms
FROM inference_telemetry
WHERE created_at >= NOW() - INTERVAL '6 hours' AND status = 'completed'
GROUP BY region HAVING COUNT(*) > 50 ORDER BY p95_ms DESC;

2026-12-18T09:14:22Z WARN  scheduler: queue depth reached 19/32 on shard-07; throttling speculative depth 4->2.
2026-12-18T09:14:25Z INFO  allocator: compacted 412 MiB pinned staging slab in 1.8 ms; zero page faults observed.

Multilingual & Scientific Snippet:
La photosynthèse convertit l'énergie lumineuse en énergie chimique selon 6 CO2 + 6 H2O -> C6H12O6 + 6 O2.
Die Thermodynamik beschreibt den Zusammenhang zwischen Wärme, Arbeit und Entropie: dU = T dS - P dV.
日本の高速鉄道（新幹線）は、定時性と安全性で世界的に知られており、1964年の開業以来大きな技術革新を続けています。
المعالجة المتوازية تتيح تقسيم الحسابات المعقدة عبر آلاف النوى الحسابية لخفض زمن الاستجابة بشكل ملحوظ.

Table of thermal & electrical constants:
| Material | Conductivity (W/m·K) | Density (g/cm^3) | Melting Point (K) |
|---|---:|---:|---:|
| Copper | 401 | 8.96 | 1357.8 |
| Aluminum | 237 | 2.70 | 933.5 |
| Silicon | 149 | 2.33 | 1687.0 |
| Diamond | 2200 | 3.51 | 3823.0 |
"""

# ---------------------------------------------------------------------------
# Strictly disjoint held-out evaluation suite (never seen by imatrix!)
# ---------------------------------------------------------------------------
HELDOUT_PROMPTS = [
    {
        "name": "ho_prose",
        "text": (
            "Explain in clear, concise prose why ocean tides occur twice per lunar day "
            "rather than once, including the role of the centrifugal force in the Earth-Moon frame:\n\n"
        ),
    },
    {
        "name": "ho_code",
        "text": (
            "Write a clean Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges all overlapping half-open integer intervals in O(n log n) time, then trace an example:\n\n```python\n"
        ),
    },
    {
        "name": "ho_json",
        "text": (
            "Convert the following flight booking request into strict JSON with keys "
            "`origin`, `destination`, `depart_date`, `passengers`, and `cabin_class`:\n"
            "Request: Book two business-class seats from Zurich (ZRH) to Tokyo Haneda (HND) departing March 14, 2027.\n\n"
            "```json\n"
        ),
    },
    {
        "name": "ho_math",
        "text": (
            "Solve step by step: A cylindrical tank of radius 3 meters is being filled with water "
            "at a constant rate of 2 cubic meters per minute. How fast is the water level rising "
            "in centimeters per minute? Give both the exact expression and a decimal approximation.\n\nSolution:\n"
        ),
    },
]

RECORD_FMT = "<i10i10f768f"
RECORD_SIZE = struct.calcsize(RECORD_FMT)  # 4 + 40 + 40 + 3072 = 3156 bytes


def main() -> int:
    OPT.mkdir(parents=True, exist_ok=True)
    tok = Tekkenizer.from_file(str(TEKKEN_JSON))

    # 1. Save disjoint held-out suite
    ho_out = []
    for item in HELDOUT_PROMPTS:
        ids = list(tok.encode(item["text"], bos=True, eos=False))
        ho_out.append({"name": item["name"], "text": item["text"], "ids": ids, "n_tokens": len(ids)})
    ho_path = OPT / "heldout_prompts.json"
    ho_path.write_text(json.dumps(ho_out, indent=2), encoding="utf-8")
    print(f"Wrote {len(ho_out)} disjoint held-out prompts to {ho_path}:")
    for h in ho_out:
        print(f"  {h['name']:10s}: {h['n_tokens']} tokens")

    # 2. Tokenize calibration corpus (cap at 1024 tokens)
    calib_ids = list(tok.encode(CALIB_TEXT, bos=True, eos=False))
    print(f"\nCalibration corpus raw length: {len(calib_ids)} tokens")
    if len(calib_ids) > 1024:
        calib_ids = calib_ids[:1024]
    print(f"Using {len(calib_ids)} calibration tokens")

    tok_file = OPT / "calib_1024.tokens"
    tok_file.write_text(",".join(str(i) for i in calib_ids), encoding="utf-8")

    raw_bin = OPT / "imatrix_raw.bin"
    if raw_bin.exists():
        raw_bin.unlink()

    # 3. Run lossless basalt.exe to capture exact latents + router selections
    env = os.environ.copy()
    env["BASALT_IMATRIX_OUT"] = str(raw_bin)
    cmd = [
        str(BASALT_EXE),
        "--model", str(PACK_PATH),
        "--tokens-file", str(tok_file),
        "--max-new", "1",
        "--greedy",
        "--max-context", "2048",
    ]
    print(f"\nRunning lossless basalt.exe on {len(calib_ids)} tokens...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print("FATAL: basalt.exe failed:", proc.returncode)
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        return 1
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if any(k in line for k in ("prompt ", "expert streaming", "cache:", "tokens in")):
            print("  [basalt]", line)
    print(f"Capture finished in {dt:.1f}s ({len(calib_ids) / dt:.2f} tok/s)", flush=True)

    # 4. Parse binary records -> compact .npz
    raw_bytes = raw_bin.read_bytes()
    assert len(raw_bytes) % RECORD_SIZE == 0, f"bad size {len(raw_bytes)} vs {RECORD_SIZE}"
    n_rec = len(raw_bytes) // RECORD_SIZE
    assert n_rec % 28 == 0, f"records {n_rec} not divisible by 28 MoE layers"
    n_tok = n_rec // 28
    print(f"Parsed {n_rec} records = {n_tok} tokens x 28 MoE blocks ({len(raw_bytes)/1e6:.1f} MB)")

    # Structured numpy view for instant zero-copy parsing
    rec_dtype = np.dtype([
        ("block", "<i4"),
        ("ids", "<i4", (10,)),
        ("weights", "<f4", (10,)),
        ("latent", "<f4", (768,)),
    ])
    arr = np.frombuffer(raw_bytes, dtype=rec_dtype).reshape(n_tok, 28)
    moe_blocks = arr["block"][0, :].copy()
    assert np.all(arr["block"] == moe_blocks[None, :]), "block order mismatch!"

    latents = np.transpose(arr["latent"], (1, 0, 2))            # [28, n_tok, 768] f32
    router_ids = np.transpose(arr["ids"], (1, 0, 2)).astype(np.int16)      # [28, n_tok, 10]
    router_weights = np.transpose(arr["weights"], (1, 0, 2)).astype(np.float16)

    # Compute global W1 imatrix [28, 768] and per-expert popularity counts [28, 512]
    w1_imatrix = np.mean(latents.astype(np.float64) ** 2, axis=1).astype(np.float32)
    expert_counts = np.zeros((28, 512), dtype=np.int32)
    for li in range(28):
        vals, cnts = np.unique(router_ids[li], return_counts=True)
        expert_counts[li, vals] = cnts

    npz_path = OPT / "imatrix_1024.npz"
    np.savez(
        npz_path,
        moe_blocks=moe_blocks,
        latents=latents.astype(np.float16),
        router_ids=router_ids,
        router_weights=router_weights,
        expert_counts=expert_counts,
        w1_imatrix=w1_imatrix,
        calib_ids=np.array(calib_ids, dtype=np.int32),
    )
    print(f"Saved {npz_path} ({npz_path.stat().st_size/1e6:.1f} MB)")

    # Print true 1024-token expert popularity distribution!
    print("\n=== True Expert Popularity Over Diverse Calibration Tokens ===")
    total_calls = int(expert_counts.sum())
    zero_experts = int((expert_counts == 0).sum())
    print(f"Total calls: {total_calls} ({n_tok} tok x 28 layers x 10 top-k); unseen experts: {zero_experts}/14336")
    for k in [32, 64, 96, 128, 145, 160, 192, 256, 320]:
        cov = 0
        for li in range(28):
            s = np.sort(expert_counts[li])[::-1]
            cov += int(s[:k].sum())
        print(f"  top-{k:3d}/512 per layer ({k*28:5d} slots, {100*k/512:5.1f}% of experts): covers {100*cov/total_calls:5.2f}% of all calls")

    # Clean up raw binary
    raw_bin.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
