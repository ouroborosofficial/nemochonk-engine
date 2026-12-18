"""Noise-controlled A/B benchmark harness for NemoChonk (--serve, default 262K context, --kv q4).

Measures 1 warmup + N (default 6) decode samples inside a single resident --serve process so model load
does not pollute decode timing, reports median / min / max / CV%, verifies exact output token IDs,
and supports both solo (max_running=1) and concurrent (max_running>=2) benchmarks.
"""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

BASALT = r"D:\nemochonk-work\basalt-src\bin\basalt.exe"
MODEL = r"D:\nemochonk-work\packs\nemochonk-q3k2k-q8d.basalt"

# Fixed real Tekken prompt token IDs (ho_prose & ho_code from held-out suite, 48-64 tokens each)
PROMPTS = {
    "ho_code": "1,3,2749,1796,1294,4585,4147,2679,1307,1836,44755,1475,1879,2647,1278,31368,25568,1475,3825,1572,1879,2647,25086,25568,1311,1346,1614,25086,1268,2841,1796,2431,1268,25465,1278,10841,1314,4",
    "ho_prose": "1,3,17912,1307,1401,10356,2878,1278,2431,1475,45966,18477,1791,1391,2647,1399,2647,1278,6193,1475,1278,1327,1391,2841,1796,2431,1268,1294,1475,1278,1327,1391,1314,4",
}

def _start_stderr_drain(proc):
    lines = []
    def _reader():
        for line in proc.stderr:
            lines.append(line.rstrip("\r\n"))
    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return lines, t

def run_solo(model: str, n_samples: int, max_new: int, prompt_name: str, extra_args: list[str], env_extra: dict[str, str]):
    cmd = [BASALT, "--model", model, "--serve"] + extra_args
    env = os.environ.copy()
    env.update(env_extra)
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env
    )
    stderr_lines, stderr_t = _start_stderr_drain(proc)
    ready_ctx = None
    info_lines = []
    while True:
        line = proc.stdout.readline()
        if not line:
            stderr_t.join(timeout=5)
            raise RuntimeError("basalt exited before READY:\n" + "\n".join(stderr_lines[-30:]))
        line = line.strip()
        if line.startswith("INFO "):
            info_lines.append(line)
        elif line.startswith("READY "):
            ready_ctx = int(line.split()[1])
            break

    tok_str = PROMPTS[prompt_name]
    samples = []
    all_out_tokens = []
    total_runs = 1 + n_samples  # 1 warmup + n_samples measured
    for i in range(total_runs):
        req = f"GEN {max_new} temp=0 {tok_str}\n"
        t0 = time.perf_counter()
        proc.stdin.write(req)
        proc.stdin.flush()
        out_toks = []
        done_line = None
        while True:
            line = proc.stdout.readline()
            if not line:
                stderr_t.join(timeout=5)
                raise RuntimeError(f"basalt died during run {i}:\n" + "\n".join(stderr_lines[-30:]))
            line = line.strip()
            if line.startswith("T "):
                out_toks.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                done_line = line
                break
            elif line.startswith("ERR "):
                raise RuntimeError(f"basalt ERR: {line}")
        dt = time.perf_counter() - t0
        if i > 0:
            samples.append({
                "run": i,
                "n_out": len(out_toks),
                "wall_s": dt,
                "done": done_line,
            })
        all_out_tokens.append(out_toks)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)
    stderr_t.join(timeout=5)
    stderr_out = "\n".join(stderr_lines)

    # Exact Basalt DONE format: DONE <produced_n> <prompt_n> <prompt_ms> <decode_ms> <finish> ...
    tps_list = []
    prefill_tps_list = []
    for s in samples:
        parts = s["done"].split()
        produced_n = int(parts[1])
        prompt_n = int(parts[2])
        prompt_ms = float(parts[3])
        decode_ms = float(parts[4])
        # First token is produced during prompt_ms; remaining (produced_n - 1) tokens during decode_ms
        # Match Basalt's standard decode rate: (produced_n - 1) / (decode_ms / 1000) when produced_n > 1
        n_dec = max(1, produced_n - 1)
        tps = n_dec / (decode_ms / 1000.0) if decode_ms > 0 else (produced_n / s["wall_s"])
        ptps = prompt_n / (prompt_ms / 1000.0) if prompt_ms > 0 else 0.0
        tps_list.append(tps)
        prefill_tps_list.append(ptps)

    med = statistics.median(tps_list)
    pmed = statistics.median(prefill_tps_list)
    mean = statistics.mean(tps_list)
    sd = statistics.stdev(tps_list) if len(tps_list) > 1 else 0.0
    cv = (sd / mean * 100.0) if mean > 0 else 0.0

    ref = all_out_tokens[0]
    deterministic = all(t == ref for t in all_out_tokens)

    return {
        "mode": "solo",
        "ready_context": ready_ctx,
        "info": info_lines,
        "prompt": prompt_name,
        "max_new": max_new,
        "n_samples": n_samples,
        "tps_samples": [round(x, 3) for x in tps_list],
        "median_tps": round(med, 3),
        "median_ms_per_tok": round(1000.0 / med, 3),
        "median_prefill_tps": round(pmed, 3),
        "min_tps": round(min(tps_list), 3),
        "max_tps": round(max(tps_list), 3),
        "cv_pct": round(cv, 3),
        "deterministic": deterministic,
        "first_16_tokens": ref[:16],
        "last_done": samples[-1]["done"],
        "stderr_tail": stderr_out.splitlines()[-12:],
    }


def run_concurrent(model: str, max_running: int, max_new: int, n_rounds: int, extra_args: list[str], env_extra: dict[str, str]):
    cmd = [BASALT, "--model", model, "--serve", "--max-running", str(max_running)] + extra_args
    env = os.environ.copy()
    env.update(env_extra)
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env
    )
    stderr_lines, stderr_t = _start_stderr_drain(proc)
    ready_ctx = None
    info_lines = []
    while True:
        line = proc.stdout.readline()
        if not line:
            stderr_t.join(timeout=5)
            raise RuntimeError("basalt exited before READY:\n" + "\n".join(stderr_lines[-30:]))
        line = line.strip()
        if line.startswith("INFO "):
            info_lines.append(line)
        elif line.startswith("READY "):
            ready_ctx = int(line.split()[1])
            break

    p_keys = ["ho_code", "ho_prose"]
    agg_tps = []
    slot_tokens_first = {}
    for r in range(1 + n_rounds):
        t0 = time.perf_counter()
        for slot in range(max_running):
            tok_str = PROMPTS[p_keys[slot % len(p_keys)]]
            proc.stdin.write(f"BGEN {slot} {max_new} temp=0 {tok_str}\n")
        proc.stdin.flush()
        done_slots = set()
        toks = {s: [] for s in range(max_running)}
        while len(done_slots) < max_running:
            line = proc.stdout.readline()
            if not line:
                stderr_t.join(timeout=5)
                raise RuntimeError(f"basalt died in concurrent round {r}:\n" + "\n".join(stderr_lines[-30:]))
            line = line.strip()
            if line.startswith("BT "):
                parts = line.split()
                s = int(parts[1])
                for t in parts[2:]:
                    toks[s].append(int(t))
            elif line.startswith("BDONE "):
                s = int(line.split()[1])
                done_slots.add(s)
            elif line.startswith("ERR "):
                raise RuntimeError(f"basalt ERR: {line}")
        dt = time.perf_counter() - t0
        total_out = sum(len(v) for v in toks.values())
        if r == 0:
            slot_tokens_first = {s: v[:16] for s, v in toks.items()}
        else:
            agg_tps.append(total_out / dt)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)
    stderr_t.join(timeout=5)
    stderr_out = "\n".join(stderr_lines)

    med = statistics.median(agg_tps)
    return {
        "mode": f"concurrent_{max_running}",
        "ready_context": ready_ctx,
        "info": info_lines,
        "max_running": max_running,
        "max_new": max_new,
        "n_rounds": n_rounds,
        "agg_tps_samples": [round(x, 3) for x in agg_tps],
        "median_agg_tps": round(med, 3),
        "median_per_slot_tps": round(med / max_running, 3),
        "slot_first_16": slot_tokens_first,
        "stderr_tail": stderr_out.splitlines()[-12:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--mode", choices=["solo", "concurrent"], default="solo")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--prompt", default="ho_code", choices=list(PROMPTS.keys()))
    ap.add_argument("--max-running", type=int, default=2)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    env_extra = {}
    for kv in args.env:
        k, v = kv.split("=", 1)
        env_extra[k] = v

    if args.mode == "solo":
        res = run_solo(args.model, args.samples, args.max_new, args.prompt, args.extra, env_extra)
    else:
        res = run_concurrent(args.model, args.max_running, args.max_new, args.samples, args.extra, env_extra)

    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
