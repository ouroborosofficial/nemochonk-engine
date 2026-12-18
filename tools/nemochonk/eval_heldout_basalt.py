"""Fast GPU held-out end-to-end KL + greedy-generation quality gate using basalt.exe directly.

Runs all 4 strictly disjoint held-out prompts (ho_prose, ho_code, ho_json, ho_math):
  --mode ref  : captures lossless reference teacher-forced logits + 32 greedy tokens -> opt/heldout_ref.npz
  --mode eval : evaluates a candidate .basalt pack against opt/heldout_ref.npz (KL, cosine, top1/top5, greedy text)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

OPT = Path(r"D:\nemochonk-work\opt")
TEKKEN_JSON = Path(r"D:\nemochonk-work\weights\tekken.json")
BASALT_EXE = Path(r"D:\nemochonk-work\basalt-src\bin\basalt.exe")
VOCAB = 262144


def run_prompt(model_path: Path, ids: list[int], max_new: int, logits_path: Path, logits_all: bool,
               kv: str = "fp8", max_context: int = 4096) -> tuple[list[int], float, str]:
    if logits_path.exists():
        logits_path.unlink()
    env = os.environ.copy()
    env["BASALT_LOGITS_OUT"] = str(logits_path)
    env["BASALT_LOGITS_ALL"] = "1" if logits_all else "0"
    cmd = [
        str(BASALT_EXE),
        "--model", str(model_path),
        "--tokens", ",".join(str(i) for i in ids),
        "--max-new", str(max_new),
        "--greedy",
        "--kv", kv,
        "--max-context", str(max_context),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"basalt failed ({proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    out_all = proc.stdout + "\n" + proc.stderr
    # Parse generated token IDs printed on stdout (first non-log line with comma/space ints or "tokens:")
    gen_ids: list[int] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.replace(",", " ").split()
        if parts and all(p.lstrip("-").isdigit() for p in parts):
            gen_ids = [int(p) for p in parts]
    return gen_ids, dt, out_all


def kl_metrics(ref: np.ndarray, q: np.ndarray) -> dict:
    """ref, q: [T, V] fp32 logits."""
    assert ref.shape == q.shape, f"shape mismatch {ref.shape} vs {q.shape}"
    kls, kls_rev, coss, top1s, top5s = [], [], [], [], []
    for t in range(ref.shape[0]):
        r = ref[t].astype(np.float64)
        x = q[t].astype(np.float64)
        r_m = r - r.max()
        x_m = x - x.max()
        lp_r = r_m - np.log(np.exp(r_m).sum())
        lp_q = x_m - np.log(np.exp(x_m).sum())
        p_r = np.exp(lp_r)
        p_q = np.exp(lp_q)
        kls.append(float(np.sum(p_r * (lp_r - lp_q))))
        kls_rev.append(float(np.sum(p_q * (lp_q - lp_r))))
        cos = float(np.dot(r, x) / (np.linalg.norm(r) * np.linalg.norm(x) + 1e-12))
        coss.append(cos)
        rt5 = np.argpartition(r, -5)[-5:]
        qt5 = np.argpartition(x, -5)[-5:]
        top1s.append(bool(np.argmax(r) == np.argmax(x)))
        top5s.append(len(set(rt5.tolist()) & set(qt5.tolist())))
    return {
        "n_pos": int(ref.shape[0]),
        "kl_mean": float(np.mean(kls)),
        "kl_p95": float(np.percentile(kls, 95)),
        "kl_max": float(np.max(kls)),
        "kl_rev_mean": float(np.mean(kls_rev)),
        "cos_mean": float(np.mean(coss)),
        "cos_min": float(np.min(coss)),
        "top1_match": float(np.mean(top1s)),
        "top5_overlap": float(np.mean(top5s)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "eval"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--kv", default="fp8", choices=["fp8", "q4", "bf16"])
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--out", default=str(OPT / "heldout_eval.json"))
    args = ap.parse_args()

    model_path = Path(args.model)
    prompts = json.loads((OPT / "heldout_prompts.json").read_text(encoding="utf-8"))
    tok = Tekkenizer.from_file(str(TEKKEN_JSON))
    tmp_lg = OPT / "_tmp_logits.bin"

    if args.mode == "ref":
        ref_meta = []
        npz_dict = {}
        for p in prompts:
            name = p["name"]
            ids = p["ids"]
            print(f"[REF] {name} ({len(ids)} prompt tok, max_new={args.max_new})...", flush=True)
            # 1. Greedy generation (also captures logits at prompt[-1] + generated tokens)
            gen_ids, dt, log_text = run_prompt(model_path, ids, args.max_new, tmp_lg, logits_all=True,
                                               kv=args.kv, max_context=args.max_context)
            lg = np.fromfile(tmp_lg, dtype=np.float32).reshape(-1, VOCAB)
            # Teacher-forced logits on prompt positions [0 .. len(ids)-1]
            tf_lg = lg[: len(ids)].copy()
            # Infer generated tokens directly from argmax of lg[len(ids)-1 : len(ids)-1+max_new]
            pred_gen = [int(np.argmax(lg[len(ids) - 1 + i])) for i in range(min(args.max_new, len(lg) - len(ids) + 1))]
            decoded = tok.decode(pred_gen)
            print(f"  done in {dt:.1f}s | logits={lg.shape} | gen: {decoded!r}", flush=True)
            for ln in log_text.splitlines():
                if any(k in ln for k in ("prompt ", "expert streaming", "expert tier", "cache:")):
                    print("   ", ln)
            npz_dict[f"tf_{name}"] = tf_lg.astype(np.float16)
            ref_meta.append({"name": name, "prompt_ids": ids, "gen_ids": pred_gen, "gen_text": decoded, "seconds": dt})
        if tmp_lg.exists():
            tmp_lg.unlink()
        np.savez(OPT / "heldout_ref.npz", **npz_dict)
        (OPT / "heldout_ref.json").write_text(json.dumps(ref_meta, indent=2), encoding="utf-8")
        print(f"\nSaved reference to {OPT / 'heldout_ref.npz'} and {OPT / 'heldout_ref.json'}")
        return 0

    # --mode eval
    ref_npz = np.load(OPT / "heldout_ref.npz")
    ref_meta = {r["name"]: r for r in json.loads((OPT / "heldout_ref.json").read_text(encoding="utf-8"))}
    results = []
    all_kl, all_t1, all_cos = [], [], []
    for p in prompts:
        name = p["name"]
        ids = p["ids"]
        print(f"[EVAL] {name} ({len(ids)} prompt tok, max_new={args.max_new})...", flush=True)
        _, dt, log_text = run_prompt(model_path, ids, args.max_new, tmp_lg, logits_all=True,
                                     kv=args.kv, max_context=args.max_context)
        lg = np.fromfile(tmp_lg, dtype=np.float32).reshape(-1, VOCAB)
        tf_q = lg[: len(ids)]
        tf_r = ref_npz[f"tf_{name}"].astype(np.float32)
        m = kl_metrics(tf_r, tf_q)
        pred_gen = [int(np.argmax(lg[len(ids) - 1 + i])) for i in range(min(args.max_new, len(lg) - len(ids) + 1))]
        decoded = tok.decode(pred_gen)
        ref_gen = ref_meta[name]["gen_ids"]
        first_div = next((i for i, (a, b) in enumerate(zip(ref_gen, pred_gen)) if a != b), None)
        m["first_greedy_div"] = first_div
        m["gen_text"] = decoded
        m["ref_text"] = ref_meta[name]["gen_text"]
        m["seconds"] = dt
        results.append({"name": name, **m})
        all_kl.append(m["kl_mean"])
        all_t1.append(m["top1_match"])
        all_cos.append(m["cos_mean"])
        print(f"  KL={m['kl_mean']:.4f} (p95={m['kl_p95']:.4f}) cos={m['cos_mean']:.5f} top1={m['top1_match']*100:.1f}% top5={m['top5_overlap']:.2f}/5 div@{first_div}", flush=True)
        print(f"  REF : {ref_meta[name]['gen_text']!r}")
        print(f"  EVAL: {decoded!r}", flush=True)
        for ln in log_text.splitlines():
            if any(k in ln for k in ("prompt ", "expert streaming", "expert tier", "zero-NVMe")):
                print("   ", ln)
    if tmp_lg.exists():
        tmp_lg.unlink()
    summary = {
        "model": str(model_path),
        "kl_mean_overall": float(np.mean(all_kl)),
        "top1_match_overall": float(np.mean(all_t1)),
        "cos_mean_overall": float(np.mean(all_cos)),
        "prompts": results,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== OVERALL HELD-OUT VERDICT ({model_path.name}) ===")
    print(f"  Mean KL(ref||quant): {summary['kl_mean_overall']:.4f} nats")
    print(f"  Mean Cosine        : {summary['cos_mean_overall']:.5f}")
    print(f"  Mean Top-1 Match   : {summary['top1_match_overall']*100:.1f}%")
    print(f"  Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
