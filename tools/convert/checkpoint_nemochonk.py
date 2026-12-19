"""A NemoChonk pack from Mistral's consolidated safetensors checkpoint, for tools/convert/convert.py --checkpoint DIR.

This is a structural converter skeleton written ahead of the engine-side model implementation.  Its lossless default is:

  experts / experts.layout    each routed expert's MXFP4 w1 (up) | w2 (down), repacked bit-exactly into ggml MXFP4
                              rows (type 39).  NemoChonk experts are non-gated: there is no w3/gate matrix.
  gguf                        every non-expert text tensor as BF16 or F32 bytes exactly as stored.  Scaled-BF16
                              projections are stored as their exact BF16 weight plus their exact F32 qscale_weight.
  mtp/experts, mtp/gguf       the shared MTP layer's experts and non-expert tree, in the same forms
  vision/mmproj               the Pixtral-style vision tower, patch merger and language adapter as a BF16 GGUF
  tokenizer/*                 the extracted tekken BPE files when weights-extract/ is present; otherwise the source
                              tekken.json plus an explicit EXTRACTION-TODO.txt stub
  meta                        the tensor map, topology, conversion records and audit metadata

The engine-side tensor names are provisional and centralized in NEMOCHONK_LAYOUT below.  They deliberately keep the
checkpoint's semantic suffixes under engine block indices; when src/models/nemochonk lands, that layout table is the
single place to audit or rename them.  Needs numpy for the expert repack workers.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import multiprocessing
import pathlib
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model_sections as S  # noqa: E402
from checkpoint_experts import mxfp4_experts_job  # noqa: E402
from convert_job import DryWriter  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

MXFP4 = 39
TYPE_ID = {"F32": 0, "BF16": 30, "MXFP4": MXFP4}
EXPERTS_PER_JOB = 16
EXPERT_JOBS_DEPTH = 8
COPY_CHUNK = 16 << 20
MAIN_EXPERT_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")
MTP_EXPERT_RE = re.compile(r"^mtp_layers\.(\d+)\.experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")
LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
VISION_LAYER_RE = re.compile(r"^vision_encoder\.transformer\.layers\.(\d+)\.(.+)$")
QSCALE = ".qscale_weight"
METHODS = {
    "bf16": "BF16 bytes as stored (exact)",
    "f32": "F32 bytes as stored (exact)",
    "scaled_bf16_weight": "BF16 normalized weight bytes as stored; must be paired with qscale_weight before use",
    "scaled_bf16_scale": "F32 qscale_weight bytes as stored (exact)",
    "mxfp4": "E2M1 codes and UE8M0 scales as stored, nibbles moved into ggml MXFP4 blocks; w1(up)|w2(down) only",
}


def _t(shape, dtype="BF16", method="bf16", pack=None):
    """One NEMOCHONK_LAYOUT entry."""
    return {"shape": list(shape), "dtype": dtype, "method": method, "pack": pack}


# --------------------------------------------------------------------------------------------------
# The provisional tensor layout contract.  Keys are checkpoint suffixes; values are the pack suffix, expected
# checkpoint shape, dtype and conversion method.  `None` pack names mean "the same suffix under blk.<block>".
# The topology constants are the verified 72-sublayer/40-block graph (docs/SPEC-GRAPH.md section 2).
NEMOCHONK_LAYOUT = {
    "format": "nemochonk-layout-v0-provisional",
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "blocks": 40,
    "sublayers": 72,
    "moe_storage": "all MoE tensors are checkpointed at the mixer sublayer index; MoE FFN positions are empty",
    "expert_blob": "w1(up) rows then w2(down) rows, ggml MXFP4 type 39; non-gated clamped squared-ReLU expert",
    "globals": {
        "tok_embeddings.weight": _t([262144, 3072], pack="token_embd.weight"),
        "output.weight": _t([262144, 3072], pack="output.weight"),
        "norm.weight": _t([3072], pack="output_norm.weight"),
        "wide_residual_readout.read_logit": _t([3], pack="wide_residual_readout.read_logit"),
    },
    "mixer_common": {
        "attention_norm.weight": _t([3072]),
        "attention_connection.reader.read_logit": _t([3]),
        "attention_connection.writer.write_logit": _t([3]),
        "attention_connection.writer.discount.retention_logit": _t([3]),
    },
    "gdp": {
        "attention.wq.weight": _t([3072, 3072]),
        "attention.wk.weight": _t([9216, 3072]),
        "attention.wv.weight": _t([4608, 3072]),
        "attention.wo_gate.weight": _t([1536, 3072]),
        "attention.wo.weight": _t([3072, 1536]),
        "attention.w_decay.weight": _t([24, 3072]),
        "attention.w_beta.weight": _t([72, 3072]),
        "attention.decay.A_log": _t([24]),
        "attention.decay.dt_bias": _t([24]),
        "attention.q_conv1d.weight": _t([3072, 4]),
        "attention.k_conv1d.weight": _t([9216, 4]),
        "attention.v_conv1d.weight": _t([4608, 4]),
        "attention.o_norm.weight": _t([1536]),
    },
    "dsa": {
        "attention.wq.weight": _t([4096, 3072], method="scaled_bf16"),
        "attention.wk.weight": _t([256, 3072], method="scaled_bf16"),
        "attention.wv.weight": _t([256, 3072], method="scaled_bf16"),
        "attention.wo.weight": _t([3072, 4096], method="scaled_bf16"),
        "attention.indexer.q_input_norm.weight": _t([3072]),
        "attention.indexer.q_input_norm.bias": _t([3072]),
        "attention.indexer.wq_b.weight": _t([512, 3072], method="scaled_bf16"),
        "attention.indexer.wk.weight": _t([128, 3072]),
        "attention.indexer.weights_proj.weight": _t([4, 3072]),
        "attention.indexer.k_norm.weight": _t([128]),
        "attention.indexer.k_norm.bias": _t([128]),
    },
    "ffn_common": {
        "ffn_norm.weight": _t([3072]),
        "ffn_connection.reader.read_logit": _t([3]),
        "ffn_connection.writer.write_logit": _t([3]),
        "ffn_connection.writer.discount.retention_logit": _t([3]),
    },
    "moe": {
        "gate.weight": _t([512, 3072]),
        "router_biases": _t([512], dtype="F32", method="f32"),
        "routed_expert_down_proj.weight": _t([768, 3072]),
        "routed_expert_norm.weight": _t([768]),
        "routed_expert_up_proj.weight": _t([3072, 768]),
        "shared_experts.w1.weight": _t([4096, 3072], method="scaled_bf16"),
        "shared_experts.w2.weight": _t([3072, 4096], method="scaled_bf16"),
        "shortcut_moe_pre_norm.weight": _t([3072]),
        "shortcut_moe_reader.read_logit": _t([3]),
    },
    "dense_ffn": {
        "ffn.ffn.w1.weight": _t([12288, 3072], method="scaled_bf16"),
        "ffn.ffn.w2.weight": _t([3072, 12288], method="scaled_bf16"),
    },
    "mtp_layer": {
        "attention_norm.weight": _t([3072]),
        "ffn_norm.weight": _t([3072]),
        "attention.wq.weight": _t([4096, 3072], method="scaled_bf16"),
        "attention.wk.weight": _t([256, 3072], method="scaled_bf16"),
        "attention.wv.weight": _t([256, 3072], method="scaled_bf16"),
        "attention.wo.weight": _t([3072, 4096], method="scaled_bf16"),
        "attention.indexer.q_input_norm.weight": _t([3072]),
        "attention.indexer.q_input_norm.bias": _t([3072]),
        "attention.indexer.wq_b.weight": _t([512, 3072], method="scaled_bf16"),
        "attention.indexer.wk.weight": _t([128, 3072]),
        "attention.indexer.weights_proj.weight": _t([4, 3072]),
        "attention.indexer.k_norm.weight": _t([128]),
        "attention.indexer.k_norm.bias": _t([128]),
        "gate.weight": _t([512, 3072]),
        "router_biases": _t([512], dtype="F32", method="f32"),
        "routed_expert_down_proj.weight": _t([768, 3072]),
        "routed_expert_norm.weight": _t([768]),
        "routed_expert_up_proj.weight": _t([3072, 768]),
        "shared_experts.w1.weight": _t([4096, 3072], method="scaled_bf16"),
        "shared_experts.w2.weight": _t([3072, 4096], method="scaled_bf16"),
        "shortcut_moe_pre_norm.weight": _t([3072]),
    },
    "mtp_root": {
        "mtp_linear.weight": _t([3072, 6144], method="scaled_bf16"),
        "mtp_norm.weight": _t([3072]),
        "mtp_norm_e.weight": _t([3072]),
        "mtp_norm_h.weight": _t([3072]),
    },
    "vision_root": {
        "vision_encoder.ln_pre.weight": _t([2048]),
        "vision_encoder.patch_conv.weight": _t([2048, 3, 14, 14]),
        "patch_merger.merging_layer.weight": _t([2048, 8192]),
        "pre_mm_projector_norm.weight": _t([2048]),
        "vision_language_adapter.w_in.weight": _t([3072, 2048]),
        "vision_language_adapter.w_out.weight": _t([3072, 3072]),
    },
    "vision_block": {
        "attention.wq.weight": _t([2048, 2048]),
        "attention.wk.weight": _t([2048, 2048]),
        "attention.wv.weight": _t([2048, 2048]),
        "attention.wo.weight": _t([2048, 2048]),
        "attention_norm.weight": _t([2048]),
        "feed_forward.w1.weight": _t([6144, 2048]),
        "feed_forward.w2.weight": _t([2048, 6144]),
        "feed_forward.w3.weight": _t([6144, 2048]),
        "ffn_norm.weight": _t([2048]),
    },
}

EXPECTED_DSA_POSITIONS = (5, 12, 21, 30, 39, 48, 57, 64)
EXPECTED_MOE_POSITIONS = (5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
                          36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66)
EXPECTED_DENSE_POSITIONS = (1, 3, 69, 71)
EXPECTED_MIXER_ONLY_POSITIONS = (4, 11, 20, 29, 38, 47, 56, 63)


def parse_hybrid_pattern(pattern: str) -> tuple[list[dict], dict[int, int]]:
    """The pattern's blocks and sublayer-position -> engine-block map.  A mixer starts a block; '-'/'E' is its FFN."""
    blocks: list[dict] = []
    cur = None
    pos_to_block: dict[int, int] = {}
    for pos, ch in enumerate(pattern):
        if ch in "M*":
            cur = {"block": len(blocks), "mixer_pos": pos, "mixer_type": "gdp" if ch == "M" else "dsa",
                   "ffn_pos": None, "ffn_type": "none"}
            blocks.append(cur)
        elif ch in "-E":
            if cur is None or cur["ffn_pos"] is not None:
                raise S.ConvertError(f"hybrid_layer_pattern: FFN at {pos} has no single mixer before it")
            cur["ffn_pos"] = pos
            cur["ffn_type"] = "dense" if ch == "-" else "moe"
        else:
            raise S.ConvertError(f"hybrid_layer_pattern: unknown character {ch!r} at {pos}")
    for b in blocks:
        pos_to_block[b["mixer_pos"]] = b["block"]
        if b["ffn_pos"] is not None:
            pos_to_block[b["ffn_pos"]] = b["block"]
    return blocks, pos_to_block


def topology(params: dict) -> tuple[list[dict], dict[int, int]]:
    pattern = params.get("hybrid_layer_pattern")
    if pattern != NEMOCHONK_LAYOUT["hybrid_layer_pattern"]:
        raise S.ConvertError("params.json: hybrid_layer_pattern is not the verified NemoChonk-Nano 72-sublayer pattern")
    blocks, pos_to_block = parse_hybrid_pattern(pattern)
    checks = (
        (len(blocks), NEMOCHONK_LAYOUT["blocks"], "block count"),
        (len(pattern), NEMOCHONK_LAYOUT["sublayers"], "sublayer count"),
        (tuple(b["mixer_pos"] for b in blocks if b["mixer_type"] == "dsa"), EXPECTED_DSA_POSITIONS, "DSA positions"),
        (tuple(b["mixer_pos"] for b in blocks if b["ffn_type"] == "moe"), EXPECTED_MOE_POSITIONS, "MoE positions"),
        (tuple(b["ffn_pos"] for b in blocks if b["ffn_type"] == "dense"), EXPECTED_DENSE_POSITIONS, "dense FFN positions"),
        (tuple(b["mixer_pos"] for b in blocks if b["ffn_type"] == "none"), EXPECTED_MIXER_ONLY_POSITIONS, "mixer-only positions"),
    )
    for got, want, what in checks:
        if got != want:
            raise S.ConvertError(f"params.json: unexpected {what}: {got}")
    return blocks, pos_to_block


def qscale_name(weight_name: str) -> str:
    if not weight_name.endswith(".weight"):
        raise S.ConvertError(f"{weight_name}: scaled-BF16 weights must end in .weight")
    return weight_name[:-len(".weight")] + QSCALE


def weight_name_for_qscale(scale_name: str) -> str:
    return scale_name[:-len(QSCALE)] + ".weight"


@dataclass
class TensorItem:
    key: str                 # tensor name inside its section/GGUF
    src: str                 # checkpoint tensor name
    dtype: str               # stored dtype (BF16/F32)
    shape: list[int]         # checkpoint row-major shape
    method: str
    scale_for: str | None = None

    @property
    def ne(self) -> list[int]:
        """GGUF shape order (innermost first)."""
        return list(reversed(self.shape))

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * (4 if self.dtype == "F32" else 2)


class Shards:
    """The consolidated checkpoint's shards by consolidated.safetensors.index.json; headers are lazy, payloads stream."""

    def __init__(self, d, stream: bool, record):
        self.dir = pathlib.Path(d)
        self.stream, self.record = stream, record
        for f in ("params.json", "consolidated.safetensors.index.json"):
            if not (self.dir / f).is_file():
                raise S.ConvertError(f"{self.dir / f} not found")
        self.params = json.loads((self.dir / "params.json").read_text(encoding="utf-8"))
        self.index_path = self.dir / "consolidated.safetensors.index.json"
        self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.where = self.index.get("weight_map")
        if not isinstance(self.where, dict) or not self.where:
            raise S.ConvertError(f"{self.index_path}: no weight_map")
        self.files = sorted(set(self.where.values()))
        self.file_index = {f: i for i, f in enumerate(self.files)}
        self.heads: dict[str, tuple[dict, int]] = {}
        self.records: list[dict] = []

    def header(self, f: str):
        if f not in self.heads:
            p = self.dir / f
            if self.stream and not p.is_file():
                print(f"  waiting for {f} ...", flush=True)
                while not p.is_file():
                    time.sleep(5)
            if not p.is_file():
                raise S.ConvertError(f"{p} not found")
            self.heads[f] = S.read_safetensors_header(p)
            self.records.append(self.record(p))
        return self.heads[f]

    def t(self, name: str):
        """(path, absolute offset, dtype, shape, bytes) of a tensor, reading its shard header on first use."""
        if name not in self.where:
            raise S.ConvertError(f"the checkpoint has no {name}")
        f = self.where[name]
        head, base = self.header(f)
        if name not in head:
            raise S.ConvertError(f"{f}: the index names {name}, but the shard header does not")
        v = head[name]
        a, b = v["data_offsets"]
        return self.dir / f, base + a, v["dtype"], list(v["shape"]), b - a

    def need(self, name, dtype, shape=None):
        _, _, dt, sh, _ = self.t(name)
        dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
        if dt not in dtypes or (shape is not None and sh != list(shape)):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtypes} {list(shape) if shape is not None else ''}")
        return self.t(name)

    def release(self, f: str):
        if self.stream:
            (self.dir / f).unlink(missing_ok=True)


class Plan:
    """Every non-expert tensor routed to the main gguf section or the MTP/vision side GGUFs."""

    def __init__(self, ck: Shards):
        self.ck = ck
        self.blocks, self.pos_to_block = topology(ck.params)
        self.moe_positions = frozenset(b["mixer_pos"] for b in self.blocks if b["ffn_type"] == "moe")
        self.main: dict[str, TensorItem] = {}
        self.mtp: dict[str, TensorItem] = {}
        self.vision: dict[str, TensorItem] = {}
        self.main_pairs: dict[str, str] = {}
        self.mtp_pairs: dict[str, str] = {}
        self.used_qscales: set[str] = set()
        self.unknown: list[str] = []
        for name in ck.where:
            if self._is_expert(name):
                continue
            if name.endswith(QSCALE) and weight_name_for_qscale(name) in ck.where:
                continue                       # consumed with its weight
            if name in NEMOCHONK_LAYOUT["globals"]:
                spec = NEMOCHONK_LAYOUT["globals"][name]
                self._add_spec(self.main, self.main_pairs, spec["pack"] or name, name, spec)
                continue
            lm = LAYER_RE.match(name)
            if lm:
                self._main_layer_tensor(int(lm.group(1)), lm.group(2), name)
                continue
            mm = MTP_LAYER_RE.match(name)
            if mm:
                self._mtp_tensor(int(mm.group(1)), mm.group(2), name)
                continue
            if name in NEMOCHONK_LAYOUT["mtp_root"]:
                spec = NEMOCHONK_LAYOUT["mtp_root"][name]
                self._add_spec(self.mtp, self.mtp_pairs, name, name, spec)
                continue
            if self._is_vision_name(name):
                self._vision_tensor(name)
                continue
            self.unknown.append(name)
        if self.unknown:
            raise S.ConvertError("checkpoint tensors with no place in the pack: " + ", ".join(sorted(self.unknown)[:10]))
        self._check_qscales()
        self._check_census()
        self._check_complete()

    def _is_expert(self, name: str) -> bool:
        m = MAIN_EXPERT_RE.match(name)
        if m:
            l, e = int(m.group(1)), int(m.group(2))
            if l not in self.moe_positions or e >= int(self.ck.params["moe"]["num_experts"]):
                self.unknown.append(name)
            return True
        m = MTP_EXPERT_RE.match(name)
        if m:
            if int(m.group(1)) != 0 or int(m.group(2)) >= int(self.ck.params["moe"]["num_experts"]):
                self.unknown.append(name)
            return True
        return False

    @staticmethod
    def _is_vision_name(name: str) -> bool:
        return name.startswith(("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter."))

    def _spec_for_layer(self, pos: int, suffix: str):
        if pos not in self.pos_to_block:
            return None
        b = self.blocks[self.pos_to_block[pos]]
        if pos == b["mixer_pos"]:
            if suffix in NEMOCHONK_LAYOUT["mixer_common"]:
                return b, NEMOCHONK_LAYOUT["mixer_common"][suffix]
            table = "gdp" if b["mixer_type"] == "gdp" else "dsa"
            if suffix in NEMOCHONK_LAYOUT[table]:
                return b, NEMOCHONK_LAYOUT[table][suffix]
            if b["ffn_type"] == "moe":
                if suffix in NEMOCHONK_LAYOUT["ffn_common"]:
                    return b, NEMOCHONK_LAYOUT["ffn_common"][suffix]
                if suffix in NEMOCHONK_LAYOUT["moe"]:
                    return b, NEMOCHONK_LAYOUT["moe"][suffix]
            return None
        if b["ffn_type"] == "dense" and pos == b["ffn_pos"]:
            if suffix in NEMOCHONK_LAYOUT["ffn_common"]:
                return b, NEMOCHONK_LAYOUT["ffn_common"][suffix]
            if suffix in NEMOCHONK_LAYOUT["dense_ffn"]:
                return b, NEMOCHONK_LAYOUT["dense_ffn"][suffix]
        return None

    def _main_layer_tensor(self, pos: int, suffix: str, src: str):
        found = self._spec_for_layer(pos, suffix)
        if found is None:
            self.unknown.append(src)
            return
        b, spec = found
        key = f"blk.{b['block']}." + (spec["pack"] or suffix)
        self._add_spec(self.main, self.main_pairs, key, src, spec)

    def _mtp_tensor(self, layer: int, suffix: str, src: str):
        spec = NEMOCHONK_LAYOUT["mtp_layer"].get(suffix) if layer == 0 else None
        if spec is None:
            self.unknown.append(src)
            return
        key = f"blk.{layer}." + (spec["pack"] or suffix)
        self._add_spec(self.mtp, self.mtp_pairs, key, src, spec)

    def _vision_tensor(self, src: str):
        spec = NEMOCHONK_LAYOUT["vision_root"].get(src)
        if spec is None:
            m = VISION_LAYER_RE.fullmatch(src)
            if m and 0 <= int(m.group(1)) < int(self.ck.params["vision_encoder"]["num_hidden_layers"]):
                spec = NEMOCHONK_LAYOUT["vision_block"].get(m.group(2))
        if spec is None:
            self.unknown.append(src)
            return
        self._add_spec(self.vision, {}, src, src, spec)

    def _add_spec(self, dst: dict[str, TensorItem], pairs: dict[str, str], key: str, src: str, spec: dict):
        shape, dtype = list(spec["shape"]), spec["dtype"]
        method = spec["method"]
        if method == "scaled_bf16":
            self.ck.need(src, dtype, shape)
            self._put(dst, TensorItem(key, src, dtype, shape, "scaled_bf16_weight"))
            qs = qscale_name(src)
            rows, cols = shape
            self.ck.need(qs, "F32", (rows, cols // 32))
            qkey = qscale_name(key)
            self._put(dst, TensorItem(qkey, qs, "F32", [rows, cols // 32], "scaled_bf16_scale", scale_for=key))
            pairs[key] = qkey
            self.used_qscales.add(qs)
        else:
            self.ck.need(src, dtype, shape)
            self._put(dst, TensorItem(key, src, dtype, shape, method))

    @staticmethod
    def _put(dst: dict[str, TensorItem], item: TensorItem):
        if item.key in dst:
            raise S.ConvertError(f"two checkpoint tensors map to {item.key}: {dst[item.key].src} and {item.src}")
        dst[item.key] = item

    def _check_qscales(self):
        all_q = {n for n in self.ck.where if n.endswith(QSCALE)}
        stray = sorted(all_q - self.used_qscales)
        if stray:
            raise S.ConvertError("unpaired or unrouted qscale_weight tensors: " + ", ".join(stray[:8]))

    def _check_census(self):
        """The 72-position tensor census, including the deliberately empty consolidated-MoE FFN positions."""
        counts = {p: [0, 0] for p in range(len(self.pos_to_block))}     # position -> non-expert, expert tensor count
        for name in self.ck.where:
            m = LAYER_RE.match(name)
            if not m:
                continue
            pos = int(m.group(1))
            if pos not in counts:
                continue
            counts[pos][1 if ".experts." in name else 0] += 1
        n_expert = int(self.ck.params["moe"]["num_experts"]) * 4
        for b in self.blocks:
            mp, fp = b["mixer_pos"], b["ffn_pos"]
            if b["ffn_type"] == "moe":
                want = 35 if b["mixer_type"] == "dsa" else 32
                if counts[mp] != [want, n_expert]:
                    raise S.ConvertError(f"layers.{mp}: census {counts[mp]}, expected [{want}, {n_expert}]")
                if fp is None or counts[fp] != [0, 0]:
                    raise S.ConvertError(f"layers.{fp}: consolidated-MoE FFN position is not empty: {counts[fp]}")
            elif b["ffn_type"] == "dense":
                if counts[mp] != [17, 0] or counts[fp] != [8, 0]:
                    raise S.ConvertError(f"dense block {b['block']}: census mixer {counts[mp]}, ffn {counts[fp]}")
            elif counts[mp] != [17, 0]:
                raise S.ConvertError(f"layers.{mp}: mixer-only census {counts[mp]}, expected [17, 0]")

    def _expected_main(self):
        out = list(NEMOCHONK_LAYOUT["globals"])
        for b in self.blocks:
            mp = b["mixer_pos"]
            for suffix in NEMOCHONK_LAYOUT["mixer_common"]:
                out.append(f"layers.{mp}.{suffix}")
            mixer = "gdp" if b["mixer_type"] == "gdp" else "dsa"
            for suffix in NEMOCHONK_LAYOUT[mixer]:
                out.append(f"layers.{mp}.{suffix}")
            if b["ffn_type"] == "moe":
                for suffix in list(NEMOCHONK_LAYOUT["ffn_common"]) + list(NEMOCHONK_LAYOUT["moe"]):
                    out.append(f"layers.{mp}.{suffix}")
            elif b["ffn_type"] == "dense":
                fp = b["ffn_pos"]
                for suffix in list(NEMOCHONK_LAYOUT["ffn_common"]) + list(NEMOCHONK_LAYOUT["dense_ffn"]):
                    out.append(f"layers.{fp}.{suffix}")
        return out

    def _expected_mtp(self):
        return ([f"mtp_layers.0.{suffix}" for suffix in NEMOCHONK_LAYOUT["mtp_layer"]] +
                list(NEMOCHONK_LAYOUT["mtp_root"]))

    def _expected_vision(self):
        n = int(self.ck.params["vision_encoder"]["num_hidden_layers"])
        out = list(NEMOCHONK_LAYOUT["vision_root"])
        for l in range(n):
            out.extend(f"vision_encoder.transformer.layers.{l}.{suffix}" for suffix in NEMOCHONK_LAYOUT["vision_block"])
        return out

    def _check_complete(self):
        def missing(expected, present_sources, what):
            absent = [x for x in expected if x not in self.ck.where]
            unrouted = [x for x in expected if x in self.ck.where and x not in present_sources]
            if absent or unrouted:
                bits = []
                if absent:
                    bits.append("missing " + ", ".join(absent[:6]))
                if unrouted:
                    bits.append("unrouted " + ", ".join(unrouted[:6]))
                raise S.ConvertError(f"the checkpoint is incomplete for {what}: " + "; ".join(bits))
        missing(self._expected_main(), {t.src for t in self.main.values()}, "the text model")
        missing(self._expected_mtp(), {t.src for t in self.mtp.values()}, "the MTP tree")
        missing(self._expected_vision(), {t.src for t in self.vision.values()}, "the vision tower")

    def physical_order(self) -> list[str]:
        """Main-section tensor order: source-file order and offset order, so writes stream through each shard."""
        rows = []
        for key, item in self.main.items():
            p, off, _, _, _ = self.ck.t(item.src)
            rows.append((self.ck.file_index[p.name], off, key))
        return [x[2] for x in sorted(rows)]

    def parts(self, order: list[str]):
        out = []
        for key in order:
            p, off, _, _, n = self.ck.t(self.main[key].src)
            out.append((str(p), off, n))
        return out

    def conversion_records(self) -> list[dict]:
        rec = []
        for items in (self.main, self.mtp, self.vision):
            for key, t in items.items():
                r = {"name": key, "from": [t.src], "src_type": t.dtype, "dst_type": t.dtype, "method": t.method}
                if t.scale_for:
                    r["scale_for"] = t.scale_for
                rec.append(r)
        return rec


class ExpertSet:
    """One experts section: layers in graph order, experts 0..511 inside each, each blob w1(up) rows then w2(down)."""

    def __init__(self, ck: Shards, kind: str):
        self.ck, self.kind = ck, kind
        moe = ck.params["moe"]
        self.n_expert = int(moe["num_experts"])
        self.latent = int(moe["expert_latent_dim"])
        self.ff = int(moe["expert_hidden_dim"])
        if self.latent != 768 or self.ff != 4096 or self.n_expert != 512:
            raise S.ConvertError("params.json: not the verified 512-expert 768->4096->768 latent MoE")
        self.up_row = self.latent // 32 * 17
        self.down_row = self.ff // 32 * 17
        self.blob = self.ff * self.up_row + self.latent * self.down_row
        self.layers: list[tuple[int, int, int, int]] = []     # checkpoint position, layout layer, offset, blob bytes
        if kind == "main":
            blocks, _ = topology(ck.params)
            positions = [(b["mixer_pos"], b["block"]) for b in blocks if b["ffn_type"] == "moe"]
            prefix = lambda pos, e, role, part: f"layers.{pos}.experts.{e}.{role}.{part}"
            what = "layer"
        elif kind == "mtp":
            positions = [(0, 0)]
            prefix = lambda pos, e, role, part: f"mtp_layers.{pos}.experts.{e}.{role}.{part}"
            what = "mtp layer"
        else:
            raise ValueError(kind)
        self.prefix = prefix
        off = 0
        for pos, label in positions:
            for e in range(self.n_expert):
                base = prefix(pos, e, "w1", "")
                ck.need(base + "weight", "U8", (self.ff, self.latent // 2))
                ck.need(base + "weight_scale", "U8", (self.ff, self.latent // 32))
                base = prefix(pos, e, "w2", "")
                ck.need(base + "weight", "U8", (self.latent, self.ff // 2))
                ck.need(base + "weight_scale", "U8", (self.latent, self.ff // 32))
            self.layers.append((pos, label, off, self.blob))
            off += self.blob * self.n_expert
        self.total = off
        self.what = what

    def layout_text(self) -> bytes:
        head = (f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {self.n_expert}, total {self.total}; "
                "nemochonk blob=w1(up)|w2(down), non-gated)\n")
        return (head + "".join(f"{label} {MXFP4} {MXFP4} {off} {blob}\n"
                               for _, label, off, blob in self.layers)).encode("utf-8")

    def jobs_for_layer(self, pos: int):
        ck = self.ck
        for e0 in range(0, self.n_expert, EXPERTS_PER_JOB):
            batch = []
            for e in range(e0, min(self.n_expert, e0 + EXPERTS_PER_JOB)):
                spec = []
                for role, rows, cols in (("w1", self.ff, self.latent), ("w2", self.latent, self.ff)):
                    wp, woff, _, _, _ = ck.t(self.prefix(pos, e, role, "") + "weight")
                    sp, soff, _, _, _ = ck.t(self.prefix(pos, e, role, "") + "weight_scale")
                    spec.append((str(wp), woff, str(sp), soff, rows, cols))
                batch.append((f"{self.kind} layer {pos} expert {e}", spec))
            yield batch

    def chunks(self, pool):
        for pos, _, _, _ in self.layers:
            for b in S.bounded_imap(pool, mxfp4_experts_job, self.jobs_for_layer(pos), EXPERT_JOBS_DEPTH):
                if isinstance(b, str):
                    raise S.ConvertError(b)
                yield b
            print(f"  {self.kind} layer {pos} experts written", flush=True)


def _copy_range(src, offset: int, size: int, dst) -> None:
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fi.seek(offset)
        left = size
        while left:
            b = fi.read(min(COPY_CHUNK, left))
            if not b:
                raise S.ConvertError(f"{src}: short read at {offset}")
            fo.write(b)
            left -= len(b)


def _natural_key(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


class Converter:
    def __init__(self, ck: Shards, pool, dry: bool, spool_root=None):
        self.ck, self.pool, self.dry = ck, pool, dry
        self.plan = Plan(ck)
        self.experts = ExpertSet(ck, "main")
        self.mtp_experts = ExpertSet(ck, "mtp")
        root = pathlib.Path(spool_root) if spool_root is not None else None
        self.spool = pathlib.Path(tempfile.mkdtemp(prefix="nemochonk-spool-", dir=root))
        self.side_files: dict[str, tuple[pathlib.Path, TensorItem]] = {}
        self.side_prepared = False
        self.validate_qscales()

    def validate_qscales(self):
        """Every FP32 qscale is a positive exact power of two in the UE8M0 range (the reference quantization's form)."""
        import numpy as np
        for table, pairs in ((self.plan.main, self.plan.main_pairs), (self.plan.mtp, self.plan.mtp_pairs)):
            for weight_key, scale_key in pairs.items():
                item = table[scale_key]
                path, off, _, _, n = self.ck.t(item.src)
                q = np.fromfile(path, dtype="<f4", count=n // 4, offset=off)
                mant, exp = np.frexp(q)
                biased = exp + 126                      # q = 2^(exp-1); UE8M0 stores exponent + 127
                ok = (q.size == n // 4 and np.isfinite(q).all() and (q > 0).all()
                      and (mant == 0.5).all() and (biased >= 1).all() and (biased <= 254).all())
                if not ok:
                    raise S.ConvertError(f"{item.src}: qscale_weight is not positive power-of-two FP32 in the UE8M0 range")

    def prepare_side(self):
        """Spool the MTP/vision tensors as contiguous files for GGUFWriter (empty files of the right names in dry-run)."""
        if self.side_prepared:
            return
        for group, table in (("mtp", self.plan.mtp), ("vision", self.plan.vision)):
            d = self.spool / group
            d.mkdir(parents=True, exist_ok=True)
            for i, key in enumerate(sorted(table, key=_natural_key)):
                item = table[key]
                p, off, _, _, n = self.ck.t(item.src)
                out = d / f"{i:04d}"
                if self.dry:
                    out.write_bytes(b"")       # GGUF directory length is size-independent; virtual_size supplies real sizes
                else:
                    _copy_range(p, off, n, out)
                self.side_files[f"{group}/{key}"] = (out, item)
        self.side_prepared = True

    def side_gguf(self, group: str, typed_kv: dict):
        from gguf_writer import GGUFWriter
        table = self.plan.mtp if group == "mtp" else self.plan.vision
        g = GGUFWriter()
        for k, (ty, v) in typed_kv.items():
            g.add(k, v, ty)
        for key in sorted(table, key=_natural_key):
            path, item = self.side_files[f"{group}/{key}"]
            g.add_file(key, item.ne, item.dtype, path)
        return g

    def side_gguf_size(self, g, group: str) -> int:
        """Exact GGUF byte size without reading payload files.  GGUF directory fields are fixed-width, so the zero-byte
        dry-run spool files yield the correct header length; tensor sizes then come from the checkpoint inventory."""
        head = len(next(g.chunks()))
        table = self.plan.mtp if group == "mtp" else self.plan.vision
        n = sum(item.bytes + ((-item.bytes) % g.alignment) for item in table.values())
        return head + n

    def close(self):
        shutil.rmtree(self.spool, ignore_errors=True)


# --------------------------------------------------------------------------------------------------
# Metadata and tokenizer assembly

def validate_params(params: dict):
    """Refuse a checkpoint whose fixed geometry is not the one this layout audits."""
    checks = [
        ("dim", 3072), ("n_layers", 72), ("head_dim", 256), ("n_heads", 16), ("n_kv_heads", 1),
        ("hidden_dim", 12288), ("vocab_size", 262144), ("max_position_embeddings", 1048576),
    ]
    for k, want in checks:
        if params.get(k) != want:
            raise S.ConvertError(f"params.json: {k} is {params.get(k)!r}, expected {want}")
    moe = params.get("moe") or {}
    for k, want in (("num_experts", 512), ("num_experts_per_tok", 10), ("expert_hidden_dim", 4096),
                    ("expert_latent_dim", 768), ("num_shared_experts", 1), ("experts_fake_quant", "mxfp4"),
                    ("renorm_strategy", "NORMALIZED_SIGMOID"), ("router_bias_space", "score")):
        if moe.get(k) != want:
            raise S.ConvertError(f"params.json.moe: {k} is {moe.get(k)!r}, expected {want}")
    if (params.get("vision_encoder") or {}).get("num_hidden_layers") != 30:
        raise S.ConvertError("params.json.vision_encoder: expected 30 layers")
    if (params.get("mtp") or {}).get("n_layers") != 1 or (params.get("mtp") or {}).get("depth") != 3:
        raise S.ConvertError("params.json.mtp: expected n_layers=1, depth=3")


def model_kv(params: dict, name: str, tokenizer_kv: dict, blocks: list[dict]) -> dict:
    moe, dsa, gdp, res, mtp = params["moe"], params["dsa"], params["gdp"], params["residual"], params["mtp"]
    A = "nemochonk."
    kv = {
        "general.architecture": "nemochonk", "general.type": "model", "general.name": name,
        "general.license": "mistral-5-ecosystem-open-weight-license",
        A + "layout_version": NEMOCHONK_LAYOUT["format"],
        A + "block_count": len(blocks), A + "sublayer_count": len(params["hybrid_layer_pattern"]),
        A + "layer_pattern": params["hybrid_layer_pattern"],
        A + "context_length": int(params["max_position_embeddings"]),
        A + "embedding_length": int(params["dim"]), A + "vocab_size": int(params["vocab_size"]),
        A + "attention.layer_norm_rms_epsilon": float(params["norm_eps"]),
        A + "attention.head_count": int(params["n_heads"]), A + "attention.head_count_kv": int(params["n_kv_heads"]),
        A + "attention.key_length": int(params["head_dim"]), A + "attention.value_length": int(params["head_dim"]),
        A + "attention.nope": True,
        A + "attention.indexer.head_count": int(dsa["n_heads"]), A + "attention.indexer.key_length": int(dsa["head_dim"]),
        A + "attention.indexer.top_k": int(dsa["topk"]), A + "attention.indexer.layer_norm_epsilon": float(dsa["norm_eps"]),
        A + "gdp.head_count": int(gdp["n_qk_heads"]), A + "gdp.value_head_count": int(gdp["n_v_heads"]),
        A + "gdp.key_length": int(gdp["qk_head_dim"]), A + "gdp.value_length": int(gdp["v_head_dim"]),
        A + "gdp.conv_kernel_size": int(gdp["conv_kernel_size"]), A + "gdp.householder_count": int(gdp["num_householder"]),
        A + "residual.stream_count": int(res["wide_residual"]["num_residuals"]),
        A + "residual.max_forget": float(res["wide_residual"]["retention"]["max_forget"]),
        A + "expert_count": int(moe["num_experts"]), A + "expert_used_count": int(moe["num_experts_per_tok"]),
        A + "expert_feed_forward_length": int(moe["expert_hidden_dim"]), A + "expert_latent_length": int(moe["expert_latent_dim"]),
        A + "expert_shared_count": int(moe["num_shared_experts"]), A + "expert_weights_scale": float(moe["routed_scale"]),
        A + "expert_weights_norm": True, A + "expert_activation": "clamped_relu2_no_mul",
        A + "activation_clamp_scale": float(params["squared_relu_tanh_clamp_scale"]),
        A + "mixer_positions": [b["mixer_pos"] for b in blocks],
        A + "attention.sublayers": [b["mixer_pos"] for b in blocks if b["mixer_type"] == "dsa"],
        A + "moe.sublayers": [b["mixer_pos"] for b in blocks if b["ffn_type"] == "moe"],
        A + "dense_ffn.sublayers": [b["ffn_pos"] for b in blocks if b["ffn_type"] == "dense"],
        A + "mixer_only.blocks": [b["block"] for b in blocks if b["ffn_type"] == "none"],
        A + "mtp.layer_count": int(mtp["n_layers"]), A + "mtp.depth": int(mtp["depth"]),
        "general.sampling.temp": 1.0, "general.sampling.top_p": 1.0, "general.sampling.top_k": 0,
    }
    kv.update(tokenizer_kv)
    return kv


def mtp_gguf_kv(params: dict, name: str) -> dict:
    moe, mtp = params["moe"], params["mtp"]
    A = "nemochonk_mtp."
    return {
        "general.architecture": ("string", "nemochonk_mtp"), "general.type": ("string", "model"),
        "general.name": ("string", name + " MTP"), "general.license": ("string", "mistral-5-ecosystem-open-weight-license"),
        A + "block_count": ("u32", int(mtp["n_layers"])), A + "depth": ("u32", int(mtp["depth"])),
        A + "embedding_length": ("u32", int(params["dim"])), A + "expert_count": ("u32", int(moe["num_experts"])),
        A + "expert_used_count": ("u32", int(moe["num_experts_per_tok"])),
        A + "expert_latent_length": ("u32", int(moe["expert_latent_dim"])),
        A + "expert_feed_forward_length": ("u32", int(moe["expert_hidden_dim"])),
        A + "layout_version": ("string", NEMOCHONK_LAYOUT["format"]),
    }


def vision_gguf_kv(params: dict, name: str) -> dict:
    vc = params["vision_encoder"]
    C = "clip.vision."
    return {
        "general.architecture": ("string", "clip"), "general.type": ("string", "mmproj"),
        "general.name": ("string", name + " vision"), "general.license": ("string", "mistral-5-ecosystem-open-weight-license"),
        "general.file_type": ("u32", 32),     # GGUF/Llama file-type code for BF16 tensors (not the BF16 type id)
        "clip.has_vision_encoder": ("bool", True), "clip.projector_type": ("string", "nemochonk_patch_merge"),
        "clip.vision.projection_dim": ("u32", int(params["dim"])),
        C + "image_size": ("u32", int(vc["image_size"])), C + "patch_size": ("u32", int(vc["patch_size"])),
        C + "embedding_length": ("u32", int(vc["hidden_size"])), C + "feed_forward_length": ("u32", int(vc["intermediate_size"])),
        C + "block_count": ("u32", int(vc["num_hidden_layers"])), C + "attention.head_count": ("u32", int(vc["num_attention_heads"])),
        C + "spatial_merge_size": ("u32", int(vc["spatial_merge_size"])), C + "num_channels": ("u32", int(vc["num_channels"])),
        C + "attention.layer_norm_epsilon": ("f32", 1e-5), C + "rope.freq_base": ("f32", float(vc.get("rope_theta", 10000.0))),
        C + "image_mean": ("array:f32", [0.48145466, 0.4578275, 0.40821073]),
        C + "image_std": ("array:f32", [0.26862954, 0.26130258, 0.27577711]),
        "nemochonk.vision.image_token_id": ("u32", int(vc["image_token_id"])),
        "nemochonk.vision.image_break_token_id": ("u32", int(vc["image_break_token_id"])),
        "nemochonk.vision.image_end_token_id": ("u32", int(vc["image_end_token_id"])),
        "nemochonk.layout_version": ("string", NEMOCHONK_LAYOUT["format"]),
    }


class TokenizerBundle:
    """The extracted tekken tokenizer if weights-extract exists, otherwise an explicit incomplete-tokenizer stub."""

    CORE = ("vocab.json", "merges.txt", "specials.json")
    OPTIONAL = ("tokenizer.json", "token_type.json", "validation.json", "chat_template.jinja")

    def __init__(self, checkpoint_dir: pathlib.Path):
        d = checkpoint_dir
        candidates = (d.parent / "weights-extract", d / "weights-extract", d / "tokenizer-extract")
        self.dir = next((p for p in candidates if all((p / x).is_file() for x in self.CORE)), None)
        self.tekken = d / "tekken.json"
        self.status = "extracted" if self.dir else "stub-missing-weights-extract"
        self.tokens: list[str] = []
        self.merges: list[str] = []
        self.special_ids: dict[str, int] = {}
        self.token_types: list[int] | None = None
        self.pretokenizer_pattern: str | None = None
        if self.dir:
            self._load()

    def _load(self):
        try:
            vocab = json.loads((self.dir / "vocab.json").read_text(encoding="utf-8"))
            if isinstance(vocab, dict):
                ids = sorted((int(i), t) for t, i in vocab.items())
                self.tokens = [t for _, t in ids]
                if [i for i, _ in ids] != list(range(len(ids))):
                    raise ValueError("vocab ids are not contiguous from 0")
            elif isinstance(vocab, list):
                self.tokens = [x if isinstance(x, str) else x.get("token", x.get("token_str")) for x in vocab]
            self.merges = [x.strip() for x in (self.dir / "merges.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
            sp = json.loads((self.dir / "specials.json").read_text(encoding="utf-8"))
            self._specials(sp)
            if isinstance(sp, dict) and sp.get("pretokenizer_pattern"):
                self.pretokenizer_pattern = str(sp["pretokenizer_pattern"])
            tt_file = self.dir / "token_type.json"
            if tt_file.is_file():
                tt = json.loads(tt_file.read_text(encoding="utf-8"))
                if isinstance(tt, list) and len(tt) == len(self.tokens) and all(isinstance(x, int) for x in tt):
                    self.token_types = tt
        except (OSError, ValueError, TypeError, AttributeError) as e:
            raise S.ConvertError(f"{self.dir}: cannot read the extracted tekken tokenizer: {e}")

    def _specials(self, sp):
        entries = sp.get("specials", sp.get("tokens", sp.get("special_tokens"))) if isinstance(sp, dict) else sp
        if entries is None and isinstance(sp, dict) and all(isinstance(v, int) for v in sp.values()):
            entries = sp
        if isinstance(entries, dict) and "special_ids" in sp:
            self.special_ids = {str(k): int(v) for k, v in sp["special_ids"].items()}
            entries = []
        types = {}
        if isinstance(entries, list):
            for x in entries:
                if not isinstance(x, dict):
                    continue
                tok = x.get("token", x.get("token_str", x.get("content")))
                idx = x.get("id", x.get("token_id", x.get("rank")))
                if tok is None or idx is None:
                    continue
                idx = int(idx)
                ty = x.get("token_type")
                if ty is None:
                    kind = x.get("kind", x.get("type"))
                    control = bool(x.get("is_control", x.get("control", kind == "control")))
                    ty = 3 if control else 4
                types[idx] = int(ty)
                self.special_ids[str(tok)] = idx
        elif isinstance(entries, dict):
            for tok, idx in entries.items():
                if isinstance(idx, int):
                    self.special_ids[str(tok)] = idx
        if self.tokens and types:
            tt = [1] * len(self.tokens)
            for i, ty in types.items():
                if 0 <= i < len(tt):
                    tt[i] = ty
            self.token_types = tt

    def kv(self) -> dict:
        kv = {"tokenizer.ggml.model": "tekken", "tokenizer.ggml.pre": "tekken",
              "nemochonk.tokenizer_status": self.status,
              "nemochonk.tokenizer.token_representation": "gpt2-byte-to-unicode"}
        if self.tokens:
            kv["tokenizer.ggml.tokens"] = self.tokens
        if self.merges:
            kv["tokenizer.ggml.merges"] = self.merges
        if self.token_types:
            kv["tokenizer.ggml.token_type"] = self.token_types
        if self.pretokenizer_pattern:
            kv["nemochonk.tokenizer.pretokenizer_pattern"] = self.pretokenizer_pattern
        for key, want in (("bos", "<s>"), ("eos", "</s>"), ("padding", "<pad>")):
            if want in self.special_ids:
                kv[f"tokenizer.ggml.{key}_token_id"] = self.special_ids[want]
        return kv

    def validation_summary(self) -> dict | None:
        p = (self.dir / "validation.json") if self.dir else None
        if not p or not p.is_file():
            return None
        try:
            x = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return {k: x.get(k) for k in ("oracle", "comparison", "exact_cases", "mismatched_cases",
                                      "exact_match_rate", "decode_mismatches", "regex_gap_cases")}

    def generated_config(self) -> bytes:
        cfg = {
            "model": "tekken", "pre": "tekken", "vocab_size": len(self.tokens), "n_merges": len(self.merges),
            "special_ids": self.special_ids, "pretokenizer_pattern": self.pretokenizer_pattern,
            "token_representation": "gpt2-byte-to-unicode", "add_bos_token": False,
            "note": "tekken runtime support is required; this file is assembled from weights-extract vocab/merges/specials",
        }
        return (json.dumps(cfg, ensure_ascii=False, indent=1) + "\n").encode("utf-8")

    def stub_todo(self) -> bytes:
        text = """NemoChonk tokenizer extraction is missing.

This pack was written before the parallel tekken extraction job produced weights-extract/vocab.json,
weights-extract/merges.txt and weights-extract/specials.json.  tokenizer/tekken.json is the exact upstream
source file, but Basalt does not yet have a tekken runtime path.  Re-run the converter after the extraction
files exist; do not treat this stub as a usable tokenizer.
"""
        return text.encode("utf-8")

    def write(self, job) -> list[str]:
        written = []
        if self.dir:
            for name in self.CORE + self.OPTIONAL:
                p = self.dir / name
                if p.is_file():
                    job.file(f"tokenizer/{name}", p)
                    written.append(f"tokenizer/{name}")
            if "tokenizer/token_type.json" not in written and self.token_types is not None:
                data = json.dumps(self.token_types).encode("utf-8")
                job.bytes("tokenizer/token_type.json", data)
                written.append("tokenizer/token_type.json")
            if "tokenizer/tokenizer.json" not in written:
                job.bytes("tokenizer/tokenizer.json", self.generated_config())
                written.append("tokenizer/tokenizer.json")
            return written
        if self.tekken.is_file():
            job.file("tokenizer/tekken.json", self.tekken)
            written.append("tokenizer/tekken.json")
        job.bytes("tokenizer/EXTRACTION-TODO.txt", self.stub_todo())
        written.append("tokenizer/EXTRACTION-TODO.txt")
        return written


def write_main_gguf(job, c: Converter) -> dict:
    order = c.plan.physical_order()
    t0 = time.time()
    parts = c.plan.parts(order)
    offs = job.w.add_parts("gguf", parts, TENSOR_ALIGN)
    job._report("gguf", job.w.entries[-1][2], time.time() - t0)
    expected_end = max((o + c.plan.main[key].bytes for key, o in zip(order, offs)), default=0)
    if job.w.entries[-1][2] != expected_end:
        raise S.ConvertError(f"gguf: {job.w.entries[-1][2]} bytes written, {expected_end} planned")
    out = {}
    for key, off in zip(order, offs):
        t = c.plan.main[key]
        out[key] = {"type": t.dtype, "type_id": TYPE_ID[t.dtype], "shape": t.ne, "bytes": t.bytes, "offset": off}
    return out


def write_side_gguf(job, c: Converter, section: str, group: str, typed_kv: dict) -> int:
    g = c.side_gguf(group, typed_kv)
    expected = c.side_gguf_size(g, group)
    job.chunks(section, g.chunks(), expected if c.dry else None)
    if job.w.entries[-1][2] != expected:
        raise S.ConvertError(f"{section}: {job.w.entries[-1][2]} bytes written, {expected} planned")
    return expected


def sha256_small(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_pack(job, c: Converter, ck: Shards, params: dict, name: str) -> dict:
    tokenizer = TokenizerBundle(ck.dir)
    tok_kv = tokenizer.kv()
    kv = model_kv(params, name, tok_kv, c.plan.blocks)
    print("planning sections:" if c.dry else "writing sections:", flush=True)
    tokenizer_sections = tokenizer.write(job)
    job.chunks("experts", c.experts.chunks(c.pool), c.experts.total)
    if job.w.entries[-1][2] != c.experts.total:
        raise S.ConvertError(f"experts: {job.w.entries[-1][2]} bytes written, {c.experts.total} planned")
    job.bytes("experts.layout", c.experts.layout_text())
    tensors = write_main_gguf(job, c)
    job.chunks("mtp/experts", c.mtp_experts.chunks(c.pool), c.mtp_experts.total)
    if job.w.entries[-1][2] != c.mtp_experts.total:
        raise S.ConvertError(f"mtp/experts: {job.w.entries[-1][2]} bytes written, {c.mtp_experts.total} planned")
    job.bytes("mtp/experts.layout", c.mtp_experts.layout_text())
    c.prepare_side()
    mtp_bytes = write_side_gguf(job, c, "mtp/gguf", "mtp", mtp_gguf_kv(params, name))
    vision_bytes = write_side_gguf(job, c, "vision/mmproj", "vision", vision_gguf_kv(params, name))
    sizes = {e[0]: e[2] for e in job.w.entries}
    transforms = sorted({t.method for t in list(c.plan.main.values()) + list(c.plan.mtp.values()) + list(c.plan.vision.values())} | {"mxfp4"})
    checkpoint_meta = {
        "dir": ck.dir.name,
        "params_sha256": sha256_small(ck.dir / "params.json"),
        "index_sha256": sha256_small(ck.index_path),
        "experts": {
            "format": "ggml MXFP4 type 39", "blob": "w1(up) rows then w2(down) rows; no w3/gate",
            "source": "w1/w2 U8 packed E2M1 pairs plus U8 UE8M0 scales per 32", "repack": METHODS["mxfp4"],
            "expert_blob_bytes": c.experts.blob, "main_layers": len(c.experts.layers), "mtp_layers": 1,
        },
        "scaled_bf16": {
            "format": "BF16 normalized weight plus F32 qscale_weight [out,in/32], both byte-exact",
            "warning": "the BF16 tensor alone is not the effective runtime matrix; apply FP8 rounding and scales",
            "main_pairs": c.plan.main_pairs, "mtp_pairs": c.plan.mtp_pairs,
        },
        "transforms": {k: METHODS[k] for k in transforms},
    }
    if (ck.dir / "tekken.json").is_file():
        checkpoint_meta["tekken_sha256"] = sha256_small(ck.dir / "tekken.json")
    input_records = [ck.record(ck.dir / f) for f in
                     ("params.json", "consolidated.safetensors.index.json", "tekken.json", "LICENSE.md", "README.md")
                     if (ck.dir / f).is_file()]
    meta = {
        "format": "basalt", "version": 2, "name": name, "arch": "nemochonk",
        "converter": {"tool": "tools/convert/checkpoint_nemochonk.py", "layout": NEMOCHONK_LAYOUT["format"]},
        "sources": input_records + ck.records,
        "gguf_kv": kv,
        "tensors": tensors,
        "conversions": {"compat_bf16": False, "tensors": c.plan.conversion_records()},
        "license": {"name": "Mistral 5 Ecosystem Open-Weight License", "spdx_like": "other", "file": "LICENSE.md"},
        "mistral_params": params,
        "checkpoint": checkpoint_meta,
        "tokenizer": {"status": tokenizer.status, "sections": tokenizer_sections,
                      "extract_dir": str(tokenizer.dir) if tokenizer.dir else None,
                      "validation": tokenizer.validation_summary()},
        "vision": {"mmproj": "vision/mmproj", "mmproj_bytes": vision_bytes, "extra": []},
        "mtp": {"gguf": "mtp/gguf", "gguf_bytes": mtp_bytes,
                "experts": "mtp/experts", "experts_bytes": sizes.get("mtp/experts", 0),
                "layout": "mtp/experts.layout"},
        "skeleton_gaps": [
            "engine-side tensor names and section consumer contracts are provisional",
            "scaled-BF16 is stored as raw pairs; no MXFP8 or dequantized-effective-BF16 transform is implemented yet",
            "tekken tokenizer sections are a stub when weights-extract is absent",
            "MTP graph semantics beyond the checkpoint tree are not defined by this converter",
        ],
    }
    job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return meta


def _dry_record(path: pathlib.Path) -> dict:
    return {"path": path.name, "size": path.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": "omitted in dry-run"}


def build(a, Job, source_record) -> None:
    """--checkpoint DIR of Mistral's consolidated NemoChonk release: the whole pack from DIR."""
    out = pathlib.Path(a.out)
    dry = bool(getattr(a, "dry_run", False))
    if out.exists() and not a.force and not dry:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    if not dry and out.parent and not out.parent.exists():
        raise SystemExit(f"convert: {out.parent} does not exist")
    record = _dry_record if dry else source_record
    try:
        ck = Shards(a.checkpoint, bool(getattr(a, "stream_shards", False)), record)
        validate_params(ck.params)
        topology(ck.params)
        name = a.name or "NemoChonk-Nano-95B-A7B-Preview"
    except S.ConvertError as e:
        raise SystemExit(f"convert: {e}")
    partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
    job = Job(w)
    ok = False
    c = None
    try:
        pool_ctx = contextlib.nullcontext(None) if dry else multiprocessing.Pool(a.workers)
        with pool_ctx as pool:
            c = Converter(ck, pool, dry, spool_root=out.parent)
            write_pack(job, c, ck, ck.params, name)
            w.close()
            ok = True
    except S.ConvertError as e:
        raise SystemExit(f"convert: {e}")
    finally:
        if c is not None:
            c.close()
        if not ok and not dry:
            try:
                w.f.close()
            except (OSError, AttributeError):
                pass
            partial.unlink(missing_ok=True)
    if dry:
        total = sum(e[2] for e in w.entries)
        print("dry-run section plan:")
        for name_, off, size, _ in w.entries:
            print(f"  {name_:<44} offset {off:15d}  {size:15d} B  {size / (1 << 30):9.3f} GiB")
        print(f"dry run ok: {len(w.entries)} sections, {total / (1 << 30):.3f} GiB of section payload; no pack written")
        return
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="convert a consolidated NemoChonk checkpoint to a .basalt pack")
    ap.add_argument("--checkpoint", required=True, metavar="DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from convert_job import Job, source_record
    build(a, Job, source_record)


if __name__ == "__main__":
    main()
