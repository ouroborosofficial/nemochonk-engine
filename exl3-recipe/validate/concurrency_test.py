"""Concurrency scaling of the upstream EXL3 production server.

Measures per-request and aggregate decode tok/s at 1/2/4 concurrent generations.
Method: N threads fire simultaneous streaming-less completions of `tokens` tokens each;
per-request rate = tokens / wall. Aggregate = sum. Warmup round excluded.
"""
import json
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
MODEL = "nemochonk-95b-exl3"

PROMPTS = [
    "Write a detailed technical explanation of how photosynthesis works, covering the light reactions and the Calvin cycle.",
    "Write a long story about a deep-sea expedition that discovers something unexpected in a trench.",
    "Explain the history of the Roman Empire in detail, from the republic through the fall of the west.",
    "Write a comprehensive guide to baking sourdough bread at home, including starter maintenance and shaping.",
    "Describe in detail how a modern CPU pipeline works, including fetch, decode, execute, and retirement.",
    "Explain the mathematics of RSA encryption step by step, with a small numeric example.",
    "Write a detailed travel guide for a week in Japan, covering Tokyo, Kyoto, and Osaka.",
    "Explain how vaccines train the immune system, covering innate and adaptive responses in detail.",
]


def generate(prompt, max_tokens):
    body = json.dumps({
        "model": MODEL, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0.7, "stream": False,
    }).encode()
    req = urllib.request.Request(BASE + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    dt = time.time() - t0
    ct = out.get("usage", {}).get("completion_tokens", 0)
    return ct, dt


def round_at(n, tokens=250):
    results = [None] * n

    def worker(i):
        results[i] = generate(PROMPTS[i % len(PROMPTS)], tokens)

    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    rates = []
    for ct, dt in results:
        rates.append(ct / dt if dt else 0)
    total_tokens = sum(ct for ct, _ in results)
    agg = total_tokens / wall if wall else 0
    return rates, agg, wall


def main():
    print("warmup...", flush=True)
    generate(PROMPTS[0], 40)
    print(f"{'conc':>4} {'per-slot tok/s':>38} {'agg tok/s':>10} {'wall':>6}")
    for n in (1, 2, 4):
        rates, agg, wall = round_at(n)
        per = " ".join(f"{r:5.1f}" for r in sorted(rates, reverse=True))
        mean = sum(rates) / len(rates)
        print(f"{n:>4} {per:>38} {agg:>10.1f} {wall:>5.1f}s  (mean per-slot {mean:.1f})", flush=True)


if __name__ == "__main__":
    main()
