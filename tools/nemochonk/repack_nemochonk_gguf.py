"""Repack lossless nemochonk.basalt -> quantized GGUF .basalt pack (Q8_0 dense + Q3_K/Q2_K experts + popularity).

Streams the experts and gguf sections directly through ModelWriter (zero intermediate temp files on disk),
uses ggml-base.dll across 16 CPU threads with GPU-computed routed-boosted 1024-token imatrix.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\nemochonk-work\basalt-src\tools")
from model_file import ModelFile, ModelWriter, TENSOR_ALIGN

os.add_dll_directory(r"D:\tools\llama-prism\win-cuda13")
ggml = ctypes.CDLL(r"D:\tools\llama-prism\win-cuda13\ggml-base.dll")
ggml.ggml_quantize_init.argtypes = [ctypes.c_int]
ggml.ggml_quantize_init.restype = None
ggml.ggml_quantize_chunk.argtypes = [
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
]
ggml.ggml_quantize_chunk.restype = ctypes.c_size_t

KVAL_MXFP4 = np.array(
    [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

GGML_SPEC = {
    8:  ("Q8_0",    32,  34),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    14: ("Q6_K",    256, 210),
    18: ("IQ3_XXS", 256, 98),
    39: ("MXFP4",   32,  17),
}

DENSE_QUANT_SUFFIXES = (
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
    "attention.wo_gate.weight",
    "attention.indexer.wq_b.weight",
    "shared_experts.w1.weight",
    "shared_experts.w2.weight",
    "ffn.ffn.w1.weight",
    "ffn.ffn.w2.weight",
    "routed_expert_down_proj.weight",
    "routed_expert_up_proj.weight",
)


def should_quantize_dense(name: str) -> bool:
    return name == "output.weight" or any(name.endswith(s) for s in DENSE_QUANT_SUFFIXES)


def dequant_mxfp4(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    b = raw.reshape(rows, cols // 32, 17)
    e = b[:, :, 0].astype(np.int32)
    sc = np.ldexp(np.ones_like(e, dtype=np.float32), e - 127)
    qs = b[:, :, 1:]
    vals = np.concatenate([KVAL_MXFP4[qs & 0xF], KVAL_MXFP4[qs >> 4]], axis=-1) * sc[:, :, None]
    return vals.reshape(rows, cols)


def quantize_f32_matrix(w_f32: np.ndarray, qtype: int, imatrix: np.ndarray | None = None) -> bytes:
    _, bs, ts = GGML_SPEC[qtype]
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = w.shape
    out = np.empty(rows * (cols // bs) * ts, dtype=np.uint8)
    im_ptr = None
    if imatrix is not None:
        im = np.ascontiguousarray(imatrix, dtype=np.float32)
        im_ptr = im.ctypes.data
    n = ggml.ggml_quantize_chunk(qtype, w.ctypes.data, out.ctypes.data, 0, rows, cols, im_ptr)
    if n != out.nbytes:
        raise RuntimeError(f"ggml_quantize_chunk type={qtype} wrote {n} != {out.nbytes}")
    return out.tobytes()


def quantize_f32_matrix_threaded(w_f32: np.ndarray, qtype: int, pool: ThreadPoolExecutor,
                                 imatrix: np.ndarray | None = None) -> bytes:
    """Split large dense matrices (e.g. output.weight [262144, 3072]) by row chunks across threads."""
    rows, cols = w_f32.shape
    if rows < 2048:
        return quantize_f32_matrix(w_f32, qtype, imatrix)
    n_chunks = 16
    step = (rows + n_chunks - 1) // n_chunks
    slices = [w_f32[r0 : min(rows, r0 + step)] for r0 in range(0, rows, step)]
    parts = list(pool.map(lambda s: quantize_f32_matrix(s, qtype, imatrix), slices))
    return b"".join(parts)


def bf16_bytes_to_f32(raw: bytes, rows: int, cols: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def apply_dsa_scaled_bf16_effective(w_f32: np.ndarray, qscale_f32: np.ndarray) -> np.ndarray:
    """Exact match to nemochonk_ops.cu convert_scaled_bf16_kernel: divide by qscale, fp8 e4m3fn round, rescale."""
    rows, cols = w_f32.shape
    with torch.no_grad():
        wt = torch.from_numpy(w_f32).cuda()
        st = torch.from_numpy(qscale_f32).cuda().reshape(rows, cols // 32, 1)
        wb = wt.reshape(rows, cols // 32, 32)
        div = torch.clamp(wb / st, -448.0, 448.0)
        q = div.to(torch.float8_e4m3fn).to(torch.float32)
        eff = (q * st).to(torch.bfloat16).to(torch.float32).reshape(rows, cols)
        return eff.cpu().numpy()


def relu2_clamp16_torch(x: torch.Tensor) -> torch.Tensor:
    c = (16.0 * torch.tanh(x / 16.0)).to(torch.bfloat16).to(torch.float32)
    r = torch.relu(c)
    return r * r


def layer_types_for(recipe: str, blk: int) -> tuple[int, int]:
    if recipe == "q3k2k":
        return 11, 10  # Q3_K up, Q2_K down (3.03125 bpw, 31.83 GiB)
    if recipe == "q3k":
        return 11, 11  # Q3_K uniform (3.4375 bpw, 36.09 GiB)
    if recipe == "q2k":
        return 10, 10  # Q2_K uniform (2.625 bpw, 27.56 GiB)
    if recipe == "ud-q3k2k-lite":
        # 7 most tolerant layers (Q2_K held-out cos >= 0.949) at Q2_K, 21 sensitive layers at Q3_K/Q2_K (30.76 GiB)
        if blk in (4, 29, 32, 33, 34, 36, 37):
            return 10, 10
        return 11, 10
    raise ValueError(f"unknown recipe: {recipe}")


def blob_bytes_of(gu_type: int, d_type: int, n_latent: int = 768, n_ff: int = 4096) -> int:
    _, bs1, ts1 = GGML_SPEC[gu_type]
    _, bs2, ts2 = GGML_SPEC[d_type]
    return n_ff * (n_latent // bs1) * ts1 + n_latent * (n_ff // bs2) * ts2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\nemochonk-work\packs\nemochonk.basalt")
    ap.add_argument("--imatrix", default=r"D:\nemochonk-work\opt\imatrix_1024.npz")
    ap.add_argument("--out", default=r"D:\nemochonk-work\packs\nemochonk-q3k2k-q8d.basalt")
    ap.add_argument("--recipe", default="q3k2k", choices=["q3k2k", "q3k", "q2k", "ud-q3k2k-lite"])
    ap.add_argument("--dense-type", type=int, default=8, choices=[8, 30])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--keep-vision", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    # Initialize ggml quant tables once on main thread before spawning worker threads!
    for ty in (8, 10, 11, 14, 18):
        ggml.ggml_quantize_init(ty)

    src = ModelFile(args.src)
    meta = json.loads(src.read("meta").decode("utf-8"))
    im = np.load(args.imatrix)
    moe_blocks = im["moe_blocks"].tolist()
    lat_all = im["latents"].astype(np.float32)       # [28, 1024, 768]
    rids_all = im["router_ids"]                       # [28, 1024, 10]
    counts_all = im["expert_counts"]                  # [28, 512]

    # Parse source experts.layout
    src_layout_lines = [
        ln.strip() for ln in src.read("experts.layout").decode("utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    src_layers = []
    for ln in src_layout_lines:
        blk, gu, d, off, blob = [int(x) for x in ln.split()]
        src_layers.append((blk, gu, d, off, blob))
    assert [x[0] for x in src_layers] == moe_blocks, "MoE block list mismatch with imatrix!"

    # Precompute new experts.layout + total expert bytes
    new_layout_lines = []
    new_exp_total = 0
    for blk, _, _, _, _ in src_layers:
        gu, d = layer_types_for(args.recipe, blk)
        bb = blob_bytes_of(gu, d)
        new_layout_lines.append(f"{blk} {gu} {d} {new_exp_total} {bb}")
        new_exp_total += bb * 512
    new_layout_header = (
        f"# experts v5: layer gu_type d_type offset blob_bytes "
        f"(n_expert 512, total {new_exp_total}; nemochonk blob=w1(up)|w2(down), non-gated, recipe={args.recipe})"
    )
    new_layout_bytes = (new_layout_header + "\n" + "\n".join(new_layout_lines) + "\n").encode("utf-8")

    # Build experts.popularity [28, 512] int32 (hottest-first per MoE layer)
    pop_order = np.zeros((28, 512), dtype=np.int32)
    for li in range(28):
        # Stable descending sort by routing count
        pop_order[li] = np.argsort(-counts_all[li], kind="mergesort").astype(np.int32)
    pop_bytes = pop_order.tobytes()

    print(f"Repacking {args.src} -> {args.out}")
    print(f"  recipe={args.recipe} ({new_exp_total / 1024**3:.2f} GiB experts), dense={GGML_SPEC.get(args.dense_type, ('BF16',))[0]}, threads={args.threads}", flush=True)

    out_path = Path(args.out)
    tmp_path = out_path.with_suffix(".basalt.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    w = ModelWriter(str(tmp_path))
    pool = ThreadPoolExecutor(max_workers=args.threads)
    try:
        # 1. Copy tokenizer/* verbatim
        for name in src.names():
            if name.startswith("tokenizer/"):
                w.add_bytes(name, src.read(name))

        # 2. Stream quantized experts section directly (0 temp disk space!)
        exp_path, exp_sec_off, _ = src.at("experts")

        def expert_chunks():
            with open(exp_path, "rb") as ef:
                for li, (blk, _gu0, _d0, loff, src_blob) in enumerate(src_layers):
                    t_l0 = time.perf_counter()
                    gu, d = layer_types_for(args.recipe, blk)
                    ef.seek(exp_sec_off + loff)
                    layer_raw = np.frombuffer(ef.read(src_blob * 512), dtype=np.uint8).reshape(512, src_blob)
                    up_src_bytes = 4096 * (768 // 32) * 17

                    # Compute routed-4x-boosted im1 & im2 for all 512 experts on RTX 5080 GPU (~0.3s/layer!)
                    X_t = torch.from_numpy(lat_all[li]).cuda()   # [1024, 768]
                    X2_t = X_t * X_t
                    rids_l = rids_all[li]                        # [1024, 10]

                    w1_list = [None] * 512
                    w2_list = [None] * 512
                    im1_list = [None] * 512
                    im2_list = [None] * 512

                    # Dequant MXFP4 across threads (~0.15s/layer)
                    def dq_one(eid: int):
                        raw = layer_raw[eid]
                        return dequant_mxfp4(raw[:up_src_bytes], 4096, 768), dequant_mxfp4(raw[up_src_bytes:], 768, 4096)

                    dq_res = list(pool.map(dq_one, range(512)))
                    with torch.no_grad():
                        for eid in range(512):
                            w1, w2 = dq_res[eid]
                            w1_list[eid] = w1
                            w2_list[eid] = w2
                            mask = (rids_l == eid).any(axis=1)
                            wt = np.where(mask, 4.0, 1.0).astype(np.float32)
                            wt /= wt.sum()
                            wt_t = torch.from_numpy(wt).cuda()
                            im1_list[eid] = (X2_t * wt_t[:, None]).sum(dim=0).cpu().numpy().astype(np.float32) + 1e-6
                            w1_gpu = torch.from_numpy(w1).cuda()
                            h_cal = relu2_clamp16_torch(X_t @ w1_gpu.T)
                            im2_list[eid] = ((h_cal * h_cal) * wt_t[:, None]).sum(dim=0).cpu().numpy().astype(np.float32) + 1e-6

                    # Quantize all 512 experts across 16 CPU threads!
                    def q_one(eid: int) -> bytes:
                        b1 = quantize_f32_matrix(w1_list[eid], gu, im1_list[eid])
                        b2 = quantize_f32_matrix(w2_list[eid], d, im2_list[eid])
                        return b1 + b2

                    blobs = list(pool.map(q_one, range(512)))
                    dt_l = time.perf_counter() - t_l0
                    elapsed = time.perf_counter() - t_start
                    eta = (elapsed / (li + 1)) * (28 - (li + 1))
                    print(f"  [experts {li+1:2d}/28] blk.{blk:2d} ({GGML_SPEC[gu][0]}/{GGML_SPEC[d][0]}): {dt_l:4.1f}s | elapsed {elapsed:5.1f}s | ETA {eta:5.1f}s", flush=True)
                    yield b"".join(blobs)

        written_exp = w.add_chunks("experts", expert_chunks())
        assert written_exp == new_exp_total, f"experts bytes {written_exp} != {new_exp_total}"
        w.add_bytes("experts.layout", new_layout_bytes)
        w.add_bytes("experts.popularity", pop_bytes)

        # 3. Stream quantized gguf section (Q8_0 dense projections + exact BF16/F32 remaining tensors)
        print("\n[gguf] Quantizing dense 2D projections to Q8_0 (with DSA scaled-BF16 effective conversion)...", flush=True)
        t_g0 = time.perf_counter()
        gguf_path, gguf_sec_off, _ = src.at("gguf")
        tensors = meta["tensors"]
        # Sort by original offset for sequential reads
        ordered_names = sorted(tensors.keys(), key=lambda k: tensors[k]["offset"])
        new_tensors = {}
        dense_vram_before = 0
        dense_vram_after = 0

        def gguf_chunks():
            nonlocal dense_vram_before, dense_vram_after
            pos = 0
            with open(gguf_path, "rb") as gf:
                for name in ordered_names:
                    info = dict(tensors[name])
                    old_off = info["offset"]
                    old_bytes = info["bytes"]
                    if name != "token_embd.weight" and not name.endswith(".qscale_weight"):
                        dense_vram_before += old_bytes

                    # Align to TENSOR_ALIGN (4096)
                    pad = (-pos) % TENSOR_ALIGN
                    if pad:
                        yield b"\0" * pad
                        pos += pad

                    if args.dense_type == 8 and info["type_id"] == 30 and should_quantize_dense(name):
                        cols, rows = int(info["shape"][0]), int(info["shape"][1])
                        gf.seek(gguf_sec_off + old_off)
                        raw = gf.read(old_bytes)
                        w_f32 = bf16_bytes_to_f32(raw, rows, cols)
                        # Apply DSA scaled-BF16 e4m3 effective conversion offline!
                        if ".attention." in name and name.endswith(".weight"):
                            qname = name[:-7] + ".qscale_weight"
                            if qname in tensors:
                                qinfo = tensors[qname]
                                gf.seek(gguf_sec_off + qinfo["offset"])
                                qraw = gf.read(qinfo["bytes"])
                                qs = np.frombuffer(qraw, dtype=np.float32).copy()
                                w_f32 = apply_dsa_scaled_bf16_effective(w_f32, qs)
                        qbytes = quantize_f32_matrix_threaded(w_f32, 8, pool, None)
                        info["type"] = "Q8_0"
                        info["type_id"] = 8
                        info["offset"] = pos
                        info["bytes"] = len(qbytes)
                        new_tensors[name] = info
                        dense_vram_after += len(qbytes)
                        yield qbytes
                        pos += len(qbytes)
                    else:
                        info["offset"] = pos
                        new_tensors[name] = info
                        if name != "token_embd.weight" and not name.endswith(".qscale_weight"):
                            dense_vram_after += old_bytes
                        # Stream verbatim in 16 MiB chunks (token_embd.weight is 1.5 GiB!)
                        gf.seek(gguf_sec_off + old_off)
                        left = old_bytes
                        while left > 0:
                            chunk = gf.read(min(16 << 20, left))
                            yield chunk
                            left -= len(chunk)
                            pos += len(chunk)

        w.add_chunks("gguf", gguf_chunks())
        print(f"  [gguf] done in {time.perf_counter()-t_g0:.1f}s | dense VRAM: {dense_vram_before/1024**3:.2f} GiB -> {dense_vram_after/1024**3:.2f} GiB", flush=True)

        # 4. Copy MTP sections verbatim (and vision only if --keep-vision)
        for sec in ("mtp/experts", "mtp/experts.layout", "mtp/gguf"):
            if sec in src.names():
                sp, soff, ssz = src.at(sec)
                w.add_file(sec, sp, soff, ssz)
        if args.keep_vision and "vision/mmproj" in src.names():
            sp, soff, ssz = src.at("vision/mmproj")
            w.add_file("vision/mmproj", sp, soff, ssz)

        # 5. Write updated meta JSON
        meta["tensors"] = new_tensors
        meta["quant_recipe"] = {
            "experts": args.recipe,
            "dense": GGML_SPEC.get(args.dense_type, ("BF16",))[0],
            "imatrix": Path(args.imatrix).name,
            "routed_boost": 4.0,
        }
        w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        w.close()
    finally:
        pool.shutdown(wait=True)

    if out_path.exists():
        out_path.unlink()
    tmp_path.rename(out_path)
    total_s = time.perf_counter() - t_start
    print(f"\nDONE! Wrote {out_path} ({out_path.stat().st_size / 1024**3:.2f} GiB) in {total_s:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
