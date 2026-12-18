"""Held-out GGUF Q3/IQ3/IQ2 quantization bake-off on real NemoChonk experts via ggml-base.dll."""
import ctypes
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, r'D:\nemochonk-work\tools')
sys.path.insert(0, r'D:\nemochonk-work\torch_ref')
sys.path.insert(0, r'D:\nemochonk-work\basalt-src\tools')

import ggufq
import fullmodel
import measure_expert_popularity as pop
from quant_experts import load_manifest, load_checkpoint_expert, load_calibration_block

os.add_dll_directory(r'D:\tools\llama-prism\win-cuda13')
ggml = ctypes.CDLL(r'D:\tools\llama-prism\win-cuda13\ggml-base.dll')
ggml.ggml_quantize_init.argtypes = [ctypes.c_int]
ggml.ggml_quantize_init.restype = None
ggml.ggml_quantize_chunk.argtypes = [
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
]
ggml.ggml_quantize_chunk.restype = ctypes.c_size_t


def quant_dequant_gguf(w_f32: np.ndarray, qtype_enum, imatrix: np.ndarray | None = None):
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    rows, cols = w.shape
    bs, ts = ggufq.GGML_QUANT_SIZES[qtype_enum]
    out_bytes = rows * (cols // bs) * ts
    dst = np.empty(out_bytes, dtype=np.uint8)
    im_ptr = None
    if imatrix is not None:
        im = np.ascontiguousarray(imatrix, dtype=np.float32)
        im_ptr = im.ctypes.data
    ggml.ggml_quantize_init(int(qtype_enum))
    t0 = time.perf_counter()
    n = ggml.ggml_quantize_chunk(int(qtype_enum), w.ctypes.data, dst.ctypes.data, 0, rows, cols, im_ptr)
    dt = time.perf_counter() - t0
    assert n == out_bytes, f'{n} != {out_bytes}'
    dq = ggufq.dequantize(dst.reshape(rows, -1), qtype_enum)
    return dq.astype(np.float32), out_bytes, dt


def relu2(x: torch.Tensor) -> torch.Tensor:
    c = 16.0 * torch.tanh(x / 16.0)
    return torch.relu(c).square()


def eval_ho(w1, w2, q1, q2, x):
    X = torch.from_numpy(x)
    W1, W2, Q1, Q2 = [torch.from_numpy(a) for a in (w1, w2, q1, q2)]
    with torch.no_grad():
        y0 = relu2(X @ W1.T) @ W2.T
        y1 = relu2(X @ Q1.T) @ Q2.T
        err = float(torch.linalg.vector_norm(y1 - y0) / torch.linalg.vector_norm(y0))
        cos = float((y0.reshape(-1) @ y1.reshape(-1)) / (torch.linalg.vector_norm(y0) * torch.linalg.vector_norm(y1)))
        return err, cos


def bpw_of(qt):
    bs, ts = ggufq.GGML_QUANT_SIZES[qt]
    return ts * 8.0 / bs


def main():
    # Held-out prompt: python-code (disjoint from moe-calibration.npz T006/T016!)
    rows_p, _ = pop.encode_prompts(8)
    ho_ids = rows_p[1]['ids'][:8]
    ho_lat = {}

    def trace(event, block, **tensors):
        if event == 'moe_internals' and int(block['blk']) in (3, 14):
            ho_lat.setdefault(int(block['blk']), []).append(tensors['latent'].detach().cpu().numpy().copy())

    fullmodel.forward(ho_ids, trace=trace, debug_blocks=[3, 14])

    man = load_manifest()
    Qt = ggufq.GGMLQuantizationType
    combos = [
        ('Q3_K',             Qt.Q3_K,    Qt.Q3_K,    False),
        ('Q2_K/Q3_K',        Qt.Q2_K,    Qt.Q3_K,    False),
        ('Q3_K/Q2_K',        Qt.Q3_K,    Qt.Q2_K,    False),
        ('Q2_K',             Qt.Q2_K,    Qt.Q2_K,    False),
        ('IQ3_XXS',          Qt.IQ3_XXS, Qt.IQ3_XXS, False),
        ('IQ2_S',            Qt.IQ2_S,   Qt.IQ2_S,   True),
        ('IQ2_XS/IQ3_XXS',   Qt.IQ2_XS,  Qt.IQ3_XXS, True),
        ('IQ2_XS',           Qt.IQ2_XS,  Qt.IQ2_XS,  True),
        ('IQ2_XXS/IQ2_XS',   Qt.IQ2_XXS, Qt.IQ2_XS,  True),
        ('IQ2_XXS',          Qt.IQ2_XXS, Qt.IQ2_XXS, True),
    ]

    # Preload 6 experts per block + calibration imatrix + held-out x
    cache = {}
    for blk, sub in [(3, 5), (14, 25)]:
        cal_x, _, _ = load_calibration_block(r'D:\nemochonk-work\opt\moe-calibration.npz', blk)
        ho_x = np.concatenate(ho_lat[blk], axis=0).astype(np.float32)
        im1 = np.mean(cal_x * cal_x, axis=0).astype(np.float32) + 1e-6
        experts = []
        for eid in range(6):
            w1, w2 = load_checkpoint_expert(man, sub, eid)
            h_cal = relu2(torch.from_numpy(cal_x) @ torch.from_numpy(w1).T).numpy()
            im2 = np.mean(h_cal * h_cal, axis=0).astype(np.float32) + 1e-6
            experts.append((eid, w1, w2, im2))
        cache[blk] = (im1, ho_x, experts)

    print(f'{"Recipe (up/down)":16s} {"bpw":6s} {"TotGiB":7s} {"Blk":3s} | {"no-im err (cos)":19s} | {"imatrix err (cos)":19s} | ms/exp')
    print('-' * 96)
    for name, q1_t, q2_t, req_im in combos:
        bpw = 0.5 * (bpw_of(q1_t) + bpw_of(q2_t))
        tot_gib = 10.5 * bpw
        for blk in (3, 14):
            im1, ho_x, experts = cache[blk]
            e_no, c_no, e_im, c_im, times = [], [], [], [], []
            for eid, w1, w2, im2 in experts:
                if not req_im:
                    q1_0, _, _ = quant_dequant_gguf(w1, q1_t, None)
                    q2_0, _, _ = quant_dequant_gguf(w2, q2_t, None)
                    er, co = eval_ho(w1, w2, q1_0, q2_0, ho_x)
                    e_no.append(er); c_no.append(co)
                q1_1, _, dt3 = quant_dequant_gguf(w1, q1_t, im1)
                q2_1, _, dt4 = quant_dequant_gguf(w2, q2_t, im2)
                er, co = eval_ho(w1, w2, q1_1, q2_1, ho_x)
                e_im.append(er); c_im.append(co)
                times.append((dt3 + dt4) * 1000.0)
            no_str = f'{np.mean(e_no):.4f} ({np.mean(c_no):.4f})' if e_no else '   (requires im)   '
            print(f'{name:16s} {bpw:6.4f} {tot_gib:6.2f}G {blk:3d} | '
                  f'{no_str:19s} | '
                  f'{np.mean(e_im):.4f} ({np.mean(c_im):.4f})     | {np.mean(times):5.1f}ms',
                  flush=True)


if __name__ == '__main__':
    main()
