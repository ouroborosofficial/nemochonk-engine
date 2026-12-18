"""Measure per-layer quantization sensitivity across all 28 MoE layers on unseen held-out activations."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\nemochonk-work\tools")
sys.path.insert(0, r"D:\nemochonk-work\torch_ref")
sys.path.insert(0, r"D:\nemochonk-work\basalt-src\tools")

import ggufq
from graph import parse_blocks
from quant_experts import load_checkpoint_expert, load_manifest
from bench_gguf_quants import quant_dequant_gguf, eval_ho, relu2

Qt = ggufq.GGMLQuantizationType
OPT = Path(r"D:\nemochonk-work\opt")
BASALT_EXE = Path(r"D:\nemochonk-work\basalt-src\bin\basalt.exe")
PACK_PATH = Path(r"D:\nemochonk-work\packs\nemochonk.basalt")


def capture_heldout_latents() -> dict[int, np.ndarray]:
    ho = json.loads((OPT / "heldout_prompts.json").read_text(encoding="utf-8"))
    # Concatenate ho_code + ho_math (109 unseen tokens across code & math!)
    ids = ho[1]["ids"] + ho[3]["ids"]
    tok_file = OPT / "ho_sweep.tokens"
    tok_file.write_text(",".join(str(i) for i in ids), encoding="utf-8")
    raw_bin = OPT / "ho_sweep_raw.bin"
    if raw_bin.exists():
        raw_bin.unlink()
    env = os.environ.copy()
    env["BASALT_IMATRIX_OUT"] = str(raw_bin)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(BASALT_EXE), "--model", str(PACK_PATH), "--tokens-file", str(tok_file),
         "--max-new", "1", "--greedy", "--max-context", "1024"],
        env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    raw_bytes = raw_bin.read_bytes()
    raw_bin.unlink()
    rec_dtype = np.dtype([("block", "<i4"), ("ids", "<i4", (10,)), ("weights", "<f4", (10,)), ("latent", "<f4", (768,))])
    n_tok = len(raw_bytes) // rec_dtype.itemsize // 28
    arr = np.frombuffer(raw_bytes, dtype=rec_dtype).reshape(n_tok, 28)
    moe_blocks = arr["block"][0, :].tolist()
    lat = np.transpose(arr["latent"], (1, 0, 2))
    print(f"Captured {n_tok} held-out tokens across 28 MoE layers in {time.perf_counter()-t0:.1f}s", flush=True)
    return {blk: lat[i].copy() for i, blk in enumerate(moe_blocks)}


def main() -> int:
    ho_lat = capture_heldout_latents()
    im_data = np.load(OPT / "imatrix_1024.npz")
    moe_blocks = im_data["moe_blocks"].tolist()
    lat_all = im_data["latents"].astype(np.float32)
    rids_all = im_data["router_ids"]
    blocks = {b["blk"]: b for b in parse_blocks()}
    man = load_manifest()

    print(f"\n{'Blk':>3s} {'Sub':>3s} | {'Q3_K err (cos)':16s} | {'Q3_K/Q2_K err (cos)':19s} | {'Q2_K err (cos)':16s} | d(Q2-Q32)")
    print("-" * 80)
    rows = []
    for li, blk in enumerate(moe_blocks):
        sub = blocks[blk]["mixer_sub"]
        X_cal = lat_all[li]
        X_t = torch.from_numpy(X_cal).cuda()
        ho_x = ho_lat[blk]
        res = {}
        # Pick the 2 most popular experts in this layer + expert 0 (3 experts/layer for solid signal)
        top_eids = np.argsort(im_data["expert_counts"][li])[::-1][:3].tolist()
        for name, q1t, q2t in [("q3", Qt.Q3_K, Qt.Q3_K), ("q32", Qt.Q3_K, Qt.Q2_K), ("q2", Qt.Q2_K, Qt.Q2_K)]:
            es, cs = [], []
            for eid in top_eids:
                w1, w2 = load_checkpoint_expert(man, sub, eid)
                with torch.no_grad():
                    h_cal = relu2(X_t @ torch.from_numpy(w1).cuda().T)
                    mask = (rids_all[li] == eid).any(axis=1)
                    wt = np.where(mask, 4.0, 1.0).astype(np.float32)
                    wt /= wt.sum()
                    wt_t = torch.from_numpy(wt).cuda()
                    im1 = ((X_t * X_t) * wt_t[:, None]).sum(dim=0).cpu().numpy().astype(np.float32) + 1e-6
                    im2 = ((h_cal * h_cal) * wt_t[:, None]).sum(dim=0).cpu().numpy().astype(np.float32) + 1e-6
                q1, _, _ = quant_dequant_gguf(w1, q1t, im1)
                q2, _, _ = quant_dequant_gguf(w2, q2t, im2)
                er, co = eval_ho(w1, w2, q1, q2, ho_x)
                es.append(er)
                cs.append(co)
            res[name] = (float(np.mean(es)), float(np.mean(cs)))
        delta = res["q2"][0] - res["q32"][0]
        rows.append({"block": blk, "sublayer": sub, "q3": res["q3"], "q32": res["q32"], "q2": res["q2"], "delta": delta})
        print(f"{blk:3d} {sub:3d} | {res['q3'][0]:.4f} ({res['q3'][1]:.4f})  | "
              f"{res['q32'][0]:.4f} ({res['q32'][1]:.4f})     | "
              f"{res['q2'][0]:.4f} ({res['q2'][1]:.4f})  | +{delta:.4f}", flush=True)
    (OPT / "layer_sensitivity.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved {OPT / 'layer_sensitivity.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
