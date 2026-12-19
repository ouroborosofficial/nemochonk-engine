"""Build a NemoChonk .basalt pack whose routed experts are turboderp EXL3/mul1 bytes.

CPU-only, streaming conversion.  The dense/tokenizer/MTP-GGUF/vision/popularity sections of the
production pack are copied byte-for-byte.  Only the trunk and MTP routed-expert payloads, their
layout text, and the meta section are rewritten.  The blob contract is documented in
BLOB-LAYOUT.md beside this file.

Default use:

  python convert_exl3_pack.py

Validation can be rerun without converting:

  python convert_exl3_pack.py --validate-only

This script intentionally does not import or modify anything in the basalt repository.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import time
import uuid
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Iterable

# The validator's Hadamard products are the only threaded numeric work.  Keep the
# default small because other inference/evaluation jobs share this workstation.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import numpy as np  # noqa: E402


# ---------------------------------------------------------------------------
# Constants: .basalt container
# ---------------------------------------------------------------------------

MAGIC = b"BASALTMF"
LEGACY_VERSION = 2
PART_VERSION = 3
SECTION_ALIGN = 2 << 20
HEADER_BYTES = 64 << 10
HEADER = struct.Struct("<8sIIQBB6s32s")
ENTRY = struct.Struct("<64sQQ32sB15s")
MAX_SECTIONS = (HEADER_BYTES - HEADER.size) // ENTRY.size
COPY_CHUNK = 8 << 20
FINGERPRINT_BYTES = 64 << 20


class ConvertError(Exception):
    """An input or output that cannot be accepted; the message says why."""


def build_header(file_bytes: int, table: list[tuple[str, int, int, bytes]]) -> bytes:
    """The 64 KiB version-2 one-file .basalt header, matching tools/model_file.py."""
    if len(table) > MAX_SECTIONS:
        raise ConvertError("too many sections")
    head = HEADER.pack(MAGIC, LEGACY_VERSION, len(table), file_bytes, 0, 0, b"\0" * 6, b"\0" * 32)
    head += b"".join(ENTRY.pack(n.encode(), o, b, d, 0, b"\0" * 15) for n, o, b, d in table)
    return head + b"\0" * (HEADER_BYTES - len(head))


def align_section(n: int) -> int:
    return (n + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN


@dataclass(frozen=True)
class PackSection:
    name: str
    offset: int
    size: int
    digest: bytes
    part: int = 0


class BasaltReader:
    """The one-file production/output pack reader needed for this conversion."""

    def __init__(self, path: pathlib.Path | str):
        self.path = pathlib.Path(path)
        self.f: BinaryIO = self.path.open("rb")
        try:
            head = self.f.read(HEADER_BYTES)
            if len(head) != HEADER_BYTES:
                raise ConvertError(f"{self.path}: short .basalt header")
            magic, version, count, file_bytes, part, extra, _reserved, _pack_id = HEADER.unpack_from(head, 0)
            if magic != MAGIC:
                raise ConvertError(f"{self.path}: not a .basalt model file")
            if version not in (LEGACY_VERSION, PART_VERSION):
                raise ConvertError(f"{self.path}: unsupported .basalt version {version}")
            if part != 0 or extra != 0:
                raise ConvertError(f"{self.path}: this converter handles one-file packs only")
            actual = self.path.stat().st_size
            if actual < file_bytes:
                raise ConvertError(f"{self.path}: truncated ({actual} of {file_bytes} bytes)")
            self.version = version
            self.file_bytes = file_bytes
            self.actual_bytes = actual
            self.sections: dict[str, PackSection] = {}
            for i in range(count):
                raw_name, off, size, digest, pt, _ = ENTRY.unpack_from(head, HEADER.size + i * ENTRY.size)
                name = raw_name.rstrip(b"\0").decode()
                if pt != 0:
                    raise ConvertError(f"{self.path}: section {name} names a later part in a one-file pack")
                if off > file_bytes or size > file_bytes - off:
                    raise ConvertError(f"{self.path}: section {name} runs past the file end")
                if name in self.sections:
                    raise ConvertError(f"{self.path}: duplicate section {name}")
                self.sections[name] = PackSection(name, off, size, digest, pt)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass

    def names(self) -> list[str]:
        return list(self.sections)

    def section(self, name: str) -> PackSection:
        try:
            return self.sections[name]
        except KeyError:
            raise ConvertError(f"{self.path}: missing section {name}") from None

    def read_at(self, offset: int, size: int) -> bytes:
        self.f.seek(offset)
        data = self.f.read(size)
        if len(data) != size:
            raise ConvertError(f"{self.path}: short read at {offset}")
        return data

    def read_section(self, name: str) -> bytes:
        s = self.section(name)
        return self.read_at(s.offset, s.size)

    def copy_into(self, name: str, out: "SectionWriter") -> bytes:
        """Stream one section into `out`; return the sha256 digest of the copied bytes."""
        s = self.section(name)
        self.f.seek(s.offset)
        left = s.size
        while left:
            chunk = self.f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise ConvertError(f"{self.path}: short read in section {name}")
            out.write(chunk)
            left -= len(chunk)
        return out.digest()


class SectionWriter:
    """One open output section; writes are synchronous, so callers may reuse a blob buffer."""

    def __init__(self, owner: "BasaltWriter", name: str, offset: int):
        self.owner = owner
        self.name = name
        self.offset = offset
        self.size = 0
        self._hash = hashlib.sha256()
        self.closed = False

    def write(self, data: bytes | bytearray | memoryview) -> None:
        if self.closed:
            raise ConvertError(f"section {self.name}: write after close")
        if not data:
            return
        self.owner.f.write(data)
        self._hash.update(data)
        self.size += len(data)

    def close(self) -> PackSection:
        if not self.closed:
            self.closed = True
            sec = PackSection(self.name, self.offset, self.size, self._hash.digest())
            self.owner.entries.append(sec)
            self.owner.written_sections[self.name] = sec
        return self.owner.written_sections[self.name]

    def digest(self) -> bytes:
        return self._hash.digest()

    def __enter__(self) -> "SectionWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class BasaltWriter:
    """Streaming one-file version-2 .basalt writer, section-aligned like the production writer."""

    def __init__(self, path: pathlib.Path | str):
        self.path = pathlib.Path(path)
        self.f: BinaryIO = self.path.open("xb")
        try:
            self.f.write(b"\0" * HEADER_BYTES)
        except BaseException:
            self.f.close()
            raise
        self.entries: list[PackSection] = []
        self.written_sections: dict[str, PackSection] = {}

    def start_section(self, name: str) -> SectionWriter:
        if len(name.encode()) >= 64:
            raise ConvertError(f"section name too long: {name}")
        if name in self.written_sections:
            raise ConvertError(f"duplicate section: {name}")
        if len(self.entries) >= MAX_SECTIONS:
            raise ConvertError("too many sections")
        # `entries` is appended at close, so reserve this section against the table-size check.
        if len(self.entries) + 1 > MAX_SECTIONS:
            raise ConvertError("too many sections")
        off = align_section(self.f.tell())
        if off != self.f.tell():
            self.f.write(b"\0" * (off - self.f.tell()))
        return SectionWriter(self, name, off)

    def add_bytes(self, name: str, data: bytes) -> PackSection:
        with self.start_section(name) as sec:
            sec.write(data)
        return self.written_sections[name]

    def close(self) -> None:
        if self.f.closed:
            return
        end = self.f.tell()
        table = [(s.name, s.offset, s.size, s.digest) for s in self.entries]
        self.f.seek(0)
        self.f.write(build_header(end, table))
        self.f.seek(end)
        self.f.flush()
        self.f.close()


# ---------------------------------------------------------------------------
# Constants: EXL3/NemoChonk expert blob
# ---------------------------------------------------------------------------

EXL3_TYPE_BASE = 160
K_BPW = 3.0
K2 = 6
EXL3_TYPE = EXL3_TYPE_BASE + K2  # 166
MUL1_VALUE = 0x83DCD12D

N_LATENT = 768
N_FF = 4096
N_EXPERT = 512
TILE_WORDS = 48
TILE_BYTES = TILE_WORDS * 2
TRELLIS_BYTES = 1_179_648

W1_KT = N_LATENT // 16       # 48 input tiles
W1_NT = N_FF // 16           # 256 output tiles
W2_KT = N_FF // 16           # 256 input tiles
W2_NT = N_LATENT // 16       # 48 output tiles

W1_TRELLIS_OFF = 0
W2_TRELLIS_OFF = 0x120000
W1_MUL1_OFF = 0x240000
W2_MUL1_OFF = 0x240004
DESCRIPTOR_OFF = 0x240008
DESCRIPTOR_BYTES = 120
VECTOR_TAIL_OFF = 0x240100
W1_SUH_OFF = 0x240100
W1_SUH_BYTES = N_LATENT * 2
W1_SVH_OFF = 0x240700
W1_SVH_BYTES = N_FF * 2
W2_SUH_OFF = 0x242700
W2_SUH_BYTES = N_FF * 2
W2_SVH_OFF = 0x244700
W2_SVH_BYTES = N_LATENT * 2
BLOB_BYTES = 0x244D00
VECTOR_TAIL_BYTES = BLOB_BYTES - VECTOR_TAIL_OFF

# Compile-time consistency checks.  These are deliberately plain asserts: a mismatch
# means this file was edited incorrectly, not that an input is bad.
assert W2_TRELLIS_OFF == TRELLIS_BYTES
assert W1_MUL1_OFF == 2 * TRELLIS_BYTES
assert W1_SUH_OFF == VECTOR_TAIL_OFF
assert W1_SVH_OFF == W1_SUH_OFF + W1_SUH_BYTES
assert W2_SUH_OFF == W1_SVH_OFF + W1_SVH_BYTES
assert W2_SVH_OFF == W2_SUH_OFF + W2_SUH_BYTES
assert BLOB_BYTES == W2_SVH_OFF + W2_SVH_BYTES
assert BLOB_BYTES == 2_379_008
assert BLOB_BYTES % 256 == 0 and TRELLIS_BYTES % 256 == 0
assert VECTOR_TAIL_BYTES == 19_456

DESC_STRUCT = struct.Struct("<8s28I")
assert DESC_STRUCT.size == DESCRIPTOR_BYTES
DESC_MAGIC = b"NCEXLB01"
DESC_FLAG_OUTPUT_MAJOR = 1

ROLE_INFO = {
    "w1": {
        "kt": W1_KT,
        "nt": W1_NT,
        "inputs": N_LATENT,
        "outputs": N_FF,
        "trellis_shape": [W1_KT, W1_NT, TILE_WORDS],
        "suh_len": N_LATENT,
        "svh_len": N_FF,
        "suh_bytes": W1_SUH_BYTES,
        "svh_bytes": W1_SVH_BYTES,
        "trellis_off": W1_TRELLIS_OFF,
        "suh_off": W1_SUH_OFF,
        "svh_off": W1_SVH_OFF,
        "mul1_off": W1_MUL1_OFF,
    },
    "w2": {
        "kt": W2_KT,
        "nt": W2_NT,
        "inputs": N_FF,
        "outputs": N_LATENT,
        "trellis_shape": [W2_KT, W2_NT, TILE_WORDS],
        "suh_len": N_FF,
        "svh_len": N_LATENT,
        "suh_bytes": W2_SUH_BYTES,
        "svh_bytes": W2_SVH_BYTES,
        "trellis_off": W2_TRELLIS_OFF,
        "suh_off": W2_SUH_OFF,
        "svh_off": W2_SVH_OFF,
        "mul1_off": W2_MUL1_OFF,
    },
}

EXPECTED_MLUL1_SHAPE: list[int] = []
MAIN_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[12])\.(trellis|suh|svh|mul1)$"
)
MTP_EXPERT_RE = re.compile(r"^mtp\.layers\.0\.ffn\.experts\.(\d+)\.(w[12])\.(trellis|suh|svh|mul1)$")
ITEMSIZE = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


@dataclass(frozen=True)
class TensorInfo:
    key: str
    filename: str
    abs_offset: int
    dtype: str
    shape: tuple[int, ...]
    size: int

    @property
    def end(self) -> int:
        return self.abs_offset + self.size


@dataclass
class MatrixBytes:
    """The four byte ranges of one logical EXL3 matrix.  memoryviews keep their owner alive."""

    trellis: memoryview
    suh: memoryview
    svh: memoryview
    mul1: memoryview
    contiguous: bool


class Exl3Store:
    """Safetensors index/header access plus byte-exact one-matrix-at-a-time reads."""

    def __init__(self, root: pathlib.Path | str):
        self.root = pathlib.Path(root)
        index_path = self.root / "model.safetensors.index.json"
        if not index_path.is_file():
            raise ConvertError(f"{index_path} not found")
        self.index_path = index_path
        self.index = json.loads(index_path.read_text(encoding="utf-8"))
        self.weight_map = self.index.get("weight_map")
        if not isinstance(self.weight_map, dict) or not self.weight_map:
            raise ConvertError(f"{index_path}: no weight_map")
        self._headers: dict[str, tuple[dict, int]] = {}
        self._handles: dict[str, BinaryIO] = {}

    def close(self) -> None:
        for f in self._handles.values():
            try:
                f.close()
            except Exception:
                pass
        self._handles.clear()

    def header(self, filename: str) -> tuple[dict, int]:
        got = self._headers.get(filename)
        if got is not None:
            return got
        path = self.root / filename
        if not path.is_file():
            raise ConvertError(f"{path}: shard named by the index is missing")
        with path.open("rb") as f:
            raw8 = f.read(8)
            if len(raw8) != 8:
                raise ConvertError(f"{path}: short safetensors header")
            n = struct.unpack("<Q", raw8)[0]
            try:
                head = json.loads(f.read(n))
            except Exception as e:
                raise ConvertError(f"{path}: malformed safetensors JSON header: {e}") from None
        got = (head, 8 + n)
        self._headers[filename] = got
        return got

    def info(self, key: str) -> TensorInfo:
        filename = self.weight_map.get(key)
        if filename is None:
            raise ConvertError(f"the EXL3 index has no tensor {key}")
        head, base = self.header(filename)
        if key not in head:
            raise ConvertError(f"{filename}: the index names {key}, but the shard header does not")
        v = head[key]
        shape = tuple(int(x) for x in v.get("shape", []))
        dtype = str(v.get("dtype"))
        a, b = (int(x) for x in v.get("data_offsets", (-1, -1)))
        size = b - a
        item = ITEMSIZE.get(dtype)
        if item is None:
            raise ConvertError(f"{key}: unsupported safetensors dtype {dtype}")
        want = item * int(np.prod(shape, dtype=np.int64)) if shape else item
        if size != want:
            raise ConvertError(f"{key}: {size} bytes, but {dtype} {shape} requires {want}")
        return TensorInfo(key, filename, base + a, dtype, shape, size)

    def handle(self, filename: str) -> BinaryIO:
        f = self._handles.get(filename)
        if f is None:
            # Unbuffered reads avoid speculative multi-megabyte readahead.  Large trellis reads
            # still issue as large contiguous requests; small metadata reads remain one tensor at a time.
            f = (self.root / filename).open("rb", buffering=0)
            self._handles[filename] = f
        return f

    def read_info(self, t: TensorInfo) -> bytes:
        f = self.handle(t.filename)
        f.seek(t.abs_offset)
        data = f.read(t.size)
        if len(data) != t.size:
            raise ConvertError(f"{t.filename}: short read for {t.key}")
        return data

    def read_key(self, key: str) -> bytes:
        return self.read_info(self.info(key))

    def read_span(self, filename: str, offset: int, size: int) -> bytes:
        f = self.handle(filename)
        f.seek(offset)
        data = f.read(size)
        if len(data) != size:
            raise ConvertError(f"{filename}: short contiguous matrix read at {offset}")
        return data

    def read_matrix(self, prefix: str) -> MatrixBytes:
        """Read suh/svh/mul1/trellis for `<prefix>`, normally as their one contiguous shard span.

        The artifact stores these four tensors contiguously per matrix.  Using that span is still
        one-matrix-at-a-time memory behavior (about 1.19 MiB) and avoids tens of thousands of tiny
        random reads.  If a future artifact lays them out differently, every part is read separately.
        """
        infos = {part: self.info(prefix + "." + part) for part in ("suh", "svh", "mul1", "trellis")}
        same_file = len({x.filename for x in infos.values()}) == 1
        ordered = sorted(infos.values(), key=lambda x: x.abs_offset)
        contiguous = same_file and all(a.end == b.abs_offset for a, b in zip(ordered, ordered[1:]))
        if contiguous:
            filename = ordered[0].filename
            span = self.read_span(filename, ordered[0].abs_offset, ordered[-1].end - ordered[0].abs_offset)
            view = memoryview(span)

            def piece(part: str) -> memoryview:
                x = infos[part]
                at = x.abs_offset - ordered[0].abs_offset
                return view[at:at + x.size]

            return MatrixBytes(piece("trellis"), piece("suh"), piece("svh"), piece("mul1"), True)
        return MatrixBytes(
            memoryview(self.read_info(infos["trellis"])),
            memoryview(self.read_info(infos["suh"])),
            memoryview(self.read_info(infos["svh"])),
            memoryview(self.read_info(infos["mul1"])),
            False,
        )


def expert_prefix(kind: int, layer: int, expert: int, role: str) -> str:
    if kind == 0:
        return f"model.language_model.layers.{layer}.ffn.experts.{expert}.{role}"
    if kind == 1:
        return f"mtp.layers.0.ffn.experts.{expert}.{role}"
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Inventory and layout helpers
# ---------------------------------------------------------------------------


def parse_hybrid_moe_blocks(pattern: str) -> list[int]:
    """Engine block indices whose FFN is MoE, following checkpoint_nemochonk.py's topology parser."""
    blocks: list[dict] = []
    cur = None
    for pos, ch in enumerate(pattern):
        if ch in "M*":
            cur = {"block": len(blocks), "mixer_pos": pos, "ffn_type": "none"}
            blocks.append(cur)
        elif ch in "-E":
            if cur is None or cur.get("ffn_type") != "none":
                raise ConvertError(f"layer pattern: FFN at {pos} has no single mixer before it")
            cur["ffn_type"] = "moe" if ch == "E" else "dense"
        else:
            raise ConvertError(f"layer pattern: unknown character {ch!r} at {pos}")
    return [b["block"] for b in blocks if b["ffn_type"] == "moe"]


@dataclass(frozen=True)
class LayoutRow:
    label: int
    gu_type: int
    d_type: int
    offset: int
    blob_bytes: int


def parse_layout_rows(text: bytes | str) -> tuple[int, list[LayoutRow], int | None, int | None]:
    """Parse the five-column v5 layout rows; return (version, rows, n_expert,total) when present."""
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    version = 0
    n_expert = None
    total = None
    rows: list[LayoutRow] = []
    for line in text.splitlines():
        if line.startswith("# experts v"):
            try:
                version = int(line[len("# experts v"):].split(":", 1)[0])
            except ValueError:
                pass
            m = re.search(r"\(n_expert (\d+), total (\d+)", line)
            if m:
                n_expert = int(m.group(1))
                total = int(m.group(2))
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ConvertError(f"experts.layout: bad line {line!r}")
        rows.append(LayoutRow(*(int(x) for x in parts[:5])))
    return version, rows, n_expert, total


def validate_inventory(store: Exl3Store, main_layers: list[int]) -> dict:
    """Validate every expected expert tensor's dtype/shape/extent and every mul1 scalar."""
    t0 = time.time()
    unexpected = []
    main_seen = set()
    mtp_seen = set()
    main_key_count = 0
    mtp_key_count = 0
    for key in store.weight_map:
        if ".ffn.experts." not in key:
            continue
        m = MAIN_EXPERT_RE.match(key)
        if m:
            main_key_count += 1
            main_seen.add(int(m.group(1)))
            continue
        m = MTP_EXPERT_RE.match(key)
        if m:
            mtp_key_count += 1
            mtp_seen.add(0)
            continue
        unexpected.append(key)
    if unexpected:
        raise ConvertError("unexpected expert tensors in EXL3 artifact: " + ", ".join(sorted(unexpected)[:6]))
    if main_seen != set(main_layers):
        raise ConvertError(
            f"EXL3 trunk MoE layers {sorted(main_seen)} do not match the production layout {main_layers}"
        )
    want_main_keys = len(main_layers) * N_EXPERT * 2 * 4
    want_mtp_keys = N_EXPERT * 2 * 4
    if main_key_count != want_main_keys or mtp_key_count != want_mtp_keys:
        raise ConvertError(
            f"expert key census main/mtp is {main_key_count}/{mtp_key_count}, "
            f"expected {want_main_keys}/{want_mtp_keys}"
        )

    matrices: list[tuple[int, int, int, str]] = []
    for layer in main_layers:
        for e in range(N_EXPERT):
            for role in ("w1", "w2"):
                matrices.append((0, layer, e, role))
    for e in range(N_EXPERT):
        for role in ("w1", "w2"):
            matrices.append((1, 0, e, role))

    contiguous_count = 0
    mul1_infos: list[TensorInfo] = []
    shape_census: dict[str, int] = {}
    for kind, layer, e, role in matrices:
        prefix = expert_prefix(kind, layer, e, role)
        ri = ROLE_INFO[role]
        infos = {part: store.info(prefix + "." + part) for part in ("suh", "svh", "mul1", "trellis")}
        checks = (
            ("trellis", "I16", tuple(ri["trellis_shape"]), TRELLIS_BYTES),
            ("suh", "F16", (ri["suh_len"],), ri["suh_bytes"]),
            ("svh", "F16", (ri["svh_len"],), ri["svh_bytes"]),
            ("mul1", "I32", (), 4),
        )
        for part, dtype, shape, size in checks:
            x = infos[part]
            if x.dtype != dtype or x.shape != shape or x.size != size:
                raise ConvertError(f"{x.key}: {x.dtype} {x.shape} {x.size} B, expected {dtype} {shape} {size} B")
            shape_census[f"{role}.{part}:{x.dtype}:{x.shape}:{x.size}"] = (
                shape_census.get(f"{role}.{part}:{x.dtype}:{x.shape}:{x.size}", 0) + 1
            )
        same_file = len({x.filename for x in infos.values()}) == 1
        ordered = sorted(infos.values(), key=lambda x: x.abs_offset)
        if same_file and all(a.end == b.abs_offset for a, b in zip(ordered, ordered[1:])):
            contiguous_count += 1
        mul1_infos.append(infos["mul1"])

    # Read every mul1 scalar exactly once, in physical order per shard.  These reads are four
    # bytes each but are grouped to avoid shard-open churn; no tensor payload is held beyond one read.
    by_file: dict[str, list[TensorInfo]] = {}
    for x in mul1_infos:
        by_file.setdefault(x.filename, []).append(x)
    values: dict[int, int] = {}
    for filename, rows in by_file.items():
        f = store.handle(filename)
        for x in sorted(rows, key=lambda z: z.abs_offset):
            f.seek(x.abs_offset)
            raw = f.read(4)
            if len(raw) != 4:
                raise ConvertError(f"{x.key}: short mul1 read")
            v = int.from_bytes(raw, "little", signed=False)
            values[v] = values.get(v, 0) + 1
    if values != {MUL1_VALUE: len(mul1_infos)}:
        raise ConvertError("mul1 census is " + {hex(k): v for k, v in values.items()}.__str__() +
                           f", expected {len(mul1_infos)} x {MUL1_VALUE:#x}")

    return {
        "main_layers": len(main_layers),
        "mtp_layers": 1,
        "total_moe_layers_including_mtp": len(main_layers) + 1,
        "experts_per_layer": N_EXPERT,
        "main_experts": len(main_layers) * N_EXPERT,
        "mtp_experts": N_EXPERT,
        "matrix_count": len(matrices),
        "tensor_key_count": len(matrices) * 4,
        "contiguous_matrix_spans": contiguous_count,
        "mul1_values": {hex(k): v for k, v in values.items()},
        "fixed_rate_bpw": K_BPW,
        "validation_seconds": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Blob construction
# ---------------------------------------------------------------------------


def make_descriptor(kind: int, layer: int, expert: int) -> bytes:
    fields = [
        1,                      # 0 descriptor version
        DESCRIPTOR_BYTES,       # 1
        BLOB_BYTES,             # 2
        256,                    # 3 alignment
        EXL3_TYPE,              # 4 w1 type
        EXL3_TYPE,              # 5 w2 type
        K2,                     # 6 w1 half-bit rate
        K2,                     # 7 w2 half-bit rate
        N_LATENT,               # 8
        N_FF,                   # 9
        N_EXPERT,               # 10
        layer,                  # 11
        expert,                 # 12
        kind,                   # 13 0 trunk, 1 MTP
        DESC_FLAG_OUTPUT_MAJOR, # 14
        W1_TRELLIS_OFF,         # 15
        W2_TRELLIS_OFF,         # 16
        VECTOR_TAIL_OFF,        # 17
        W1_SUH_OFF,             # 18
        W1_SVH_OFF,             # 19
        W2_SUH_OFF,             # 20
        W2_SVH_OFF,             # 21
        W1_MUL1_OFF,            # 22
        W2_MUL1_OFF,            # 23
        DESCRIPTOR_OFF,         # 24
        MUL1_VALUE,             # 25
        MUL1_VALUE,             # 26
    ]
    if len(fields) != 27:
        raise AssertionError(len(fields))
    zeroed = DESC_STRUCT.pack(DESC_MAGIC, *fields, 0)
    crc = zlib.crc32(zeroed[:-4]) & 0xFFFFFFFF
    return DESC_STRUCT.pack(DESC_MAGIC, *fields, crc)


def put_trellis_output_major(buf: bytearray, raw: memoryview, role: str) -> None:
    """Tile-level transpose `(kt,nt,words) -> (nt,kt,words)` directly into the blob."""
    ri = ROLE_INFO[role]
    if len(raw) != TRELLIS_BYTES:
        raise ConvertError(f"{role}.trellis: {len(raw)} bytes, expected {TRELLIS_BYTES}")
    kt, nt = int(ri["kt"]), int(ri["nt"])
    src = np.frombuffer(raw, dtype="<i2").reshape(kt, nt, TILE_WORDS)
    off = int(ri["trellis_off"])
    dst_bytes = memoryview(buf)[off:off + TRELLIS_BYTES]
    dst = np.frombuffer(dst_bytes, dtype="<i2").reshape(nt, kt, TILE_WORDS)
    dst[...] = src.transpose(1, 0, 2)


def finite_f16_bytes(data: memoryview, what: str) -> None:
    """Refuse Inf/NaN fp16 bit patterns without converting/copying the vector."""
    if len(data) % 2:
        raise ConvertError(f"{what}: odd fp16 byte count")
    u = np.frombuffer(data, dtype="<u2")
    if np.any((u & 0x7C00) == 0x7C00):
        raise ConvertError(f"{what}: non-finite fp16 value")


def fill_blob(store: Exl3Store, buf: bytearray, kind: int, layer: int, expert: int) -> None:
    """Fill `buf` (exactly BLOB_BYTES, zero padding initially) for one expert."""
    if len(buf) != BLOB_BYTES:
        raise AssertionError("blob buffer size")
    matrices: dict[str, MatrixBytes] = {}
    for role in ("w1", "w2"):
        prefix = expert_prefix(kind, layer, expert, role)
        m = store.read_matrix(prefix)
        matrices[role] = m
        put_trellis_output_major(buf, m.trellis, role)

        ri = ROLE_INFO[role]
        if len(m.suh) != int(ri["suh_bytes"]) or len(m.svh) != int(ri["svh_bytes"]):
            raise ConvertError(f"{prefix}: vector byte size mismatch")
        finite_f16_bytes(m.suh, prefix + ".suh")
        finite_f16_bytes(m.svh, prefix + ".svh")
        mul_value = int.from_bytes(m.mul1.tobytes(), "little", signed=False)
        if len(m.mul1) != 4 or mul_value != MUL1_VALUE:
            raise ConvertError(f"{prefix}.mul1 is {mul_value:#x}, expected {MUL1_VALUE:#x}")

        suh_off = int(ri["suh_off"])
        svh_off = int(ri["svh_off"])
        mul_off = int(ri["mul1_off"])
        buf[suh_off:suh_off + len(m.suh)] = m.suh
        buf[svh_off:svh_off + len(m.svh)] = m.svh
        buf[mul_off:mul_off + 4] = m.mul1

    desc = make_descriptor(kind, layer, expert)
    buf[DESCRIPTOR_OFF:DESCRIPTOR_OFF + DESCRIPTOR_BYTES] = desc
    # The 128-byte padding range 0x240080..0x2400ff is zero because the reusable buffer starts
    # zeroed and nothing writes there.  Assert a few words rather than trusting the coverage logic.
    if any(buf[0x240080:0x240100]):
        raise AssertionError("blob padding is not zero")


def layout_text(rows: list[tuple[int, int]], total: int) -> bytes:
    """v5-shaped fixed-stride layout text, annotated as the EXL3 non-gated variant."""
    head = (
        f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {N_EXPERT}, total {total}; "
        "nemochonk-exl3-nongated-v1 blob=w1(up) EXL3|w2(down) EXL3, output-major tiles, "
        "non-gated, recipe=exl3-mul1-3bpw)\n"
    )
    return (head + "".join(f"{label} {EXL3_TYPE} {EXL3_TYPE} {off} {BLOB_BYTES}\n" for label, off in rows)).encode()


def write_expert_section(
    store: Exl3Store,
    writer: BasaltWriter,
    section_name: str,
    kind: int,
    layers: list[int],
) -> tuple[PackSection, list[tuple[int, int]], float]:
    """Stream one generated experts section.  Returns (section, [(label,offset)], seconds)."""
    t0 = time.time()
    rows: list[tuple[int, int]] = []
    running = 0
    buf = bytearray(BLOB_BYTES)
    with writer.start_section(section_name) as sec:
        for li, layer in enumerate(layers):
            rows.append((layer, running))
            for e in range(N_EXPERT):
                fill_blob(store, buf, kind, layer, e)
                sec.write(buf)
                running += BLOB_BYTES
            done_layers = li + 1
            rate = running / (1 << 20) / max(time.time() - t0, 1e-9)
            print(
                f"  {section_name}: layer {layer} done ({done_layers}/{len(layers)}), "
                f"{running / (1 << 30):.3f} GiB, {rate:.0f} MiB/s payload",
                flush=True,
            )
    expected = len(layers) * N_EXPERT * BLOB_BYTES
    out = sec.close()
    if out.size != expected or running != expected:
        raise ConvertError(f"{section_name}: wrote {out.size} bytes, expected {expected}")
    return out, rows, time.time() - t0


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(COPY_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(path: pathlib.Path) -> str:
    """The converter ecosystem's fast file fingerprint: first+last 64 MiB and size."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def small_sha256_if_exists(path: pathlib.Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def build_updated_meta(
    base_meta: dict,
    base_pack: pathlib.Path,
    exl3_root: pathlib.Path,
    base_reader: BasaltReader,
    main_rows: list[tuple[int, int]],
    main_section: PackSection,
    mtp_rows: list[tuple[int, int]],
    mtp_section: PackSection,
    scan: dict,
) -> bytes:
    """Annotate the production metadata as the EXL3-experts variant."""
    meta = base_meta  # deliberate in-place update: avoids a second several-hundred-MB JSON object graph
    old_converter = copy.deepcopy(meta.get("converter") or {})
    old_recipe = copy.deepcopy(meta.get("quant_recipe") or {})
    old_checkpoint_experts = copy.deepcopy((meta.get("checkpoint") or {}).get("experts"))
    base_layout = (meta.get("gguf_kv") or {}).get("nemochonk.layout_version", "nemochonk-layout-v0-provisional")
    variant_layout = f"{base_layout}+exl3-experts-v1"

    kv = meta.setdefault("gguf_kv", {})
    kv["nemochonk.base_layout_version"] = base_layout
    kv["nemochonk.layout_version"] = variant_layout
    kv["nemochonk.experts_format"] = "nemochonk-exl3-nongated-v1"
    kv["nemochonk.experts_blob_bytes"] = BLOB_BYTES
    kv["nemochonk.experts_type_w1"] = EXL3_TYPE
    kv["nemochonk.experts_type_w2"] = EXL3_TYPE
    kv["nemochonk.experts_bits_per_weight"] = K_BPW
    kv["nemochonk.experts_tile_order"] = "output-major"

    meta["converter"] = {
        "tool": "exl3-work/convert/convert_exl3_pack.py",
        "layout": variant_layout,
        "base_layout": base_layout,
        "base_converter": old_converter,
        "experts_layout": "nemochonk-exl3-nongated-v1",
    }

    qr = meta.setdefault("quant_recipe", {})
    previous_experts = qr.get("experts", old_recipe.get("experts"))
    qr["experts_previous"] = previous_experts
    qr["experts"] = "exl3-mul1-3bpw"
    qr["experts_format"] = "nemochonk-exl3-nongated-v1"
    qr["experts_source"] = "turboderp sc_3.12bpw EXL3 safetensors"
    qr["experts_conversion"] = "byte transcode only; tile-order transpose; no requantization"
    qr["mtp_experts"] = "exl3-mul1-3bpw"
    # dense remains whatever the production pack used (Q8_0 in the input artifact).

    shard_records = []
    for name in sorted(set(exl3_store_weight_map_filenames(exl3_root))):
        p = exl3_root / name
        shard_records.append({"path": name, "size": p.stat().st_size})
    source_files = {
        "directory": exl3_root.name,
        "model_index_sha256": sha256_file(exl3_root / "model.safetensors.index.json"),
        "config_sha256": small_sha256_if_exists(exl3_root / "config.json"),
        "quantization_config_sha256": small_sha256_if_exists(exl3_root / "quantization_config.json"),
        "shards": shard_records,
    }
    production_record = {
        "path": base_pack.name,
        "size": base_pack.stat().st_size,
        "fingerprint_sha256_first_last_64mib_and_size": fingerprint(base_pack),
    }

    blob_offsets = {
        "w1_trellis": [W1_TRELLIS_OFF, TRELLIS_BYTES],
        "w2_trellis": [W2_TRELLIS_OFF, TRELLIS_BYTES],
        "w1_mul1": [W1_MUL1_OFF, 4],
        "w2_mul1": [W2_MUL1_OFF, 4],
        "descriptor": [DESCRIPTOR_OFF, DESCRIPTOR_BYTES],
        "zero_padding": [0x240080, 128],
        "w1_suh": [W1_SUH_OFF, W1_SUH_BYTES],
        "w1_svh": [W1_SVH_OFF, W1_SVH_BYTES],
        "w2_suh": [W2_SUH_OFF, W2_SUH_BYTES],
        "w2_svh": [W2_SVH_OFF, W2_SVH_BYTES],
        "blob_bytes": BLOB_BYTES,
    }
    copied_sections = []
    rewritten = {"experts", "experts.layout", "mtp/experts", "mtp/experts.layout", "meta"}
    for name in base_reader.names():
        if name in rewritten:
            continue
        sec = base_reader.section(name)
        copied_sections.append({"section": name, "bytes": sec.size, "sha256": sec.digest.hex()})

    meta["exl3_variant"] = {
        "format": "nemochonk-exl3-nongated-v1",
        "blob_layout_doc": "exl3-work/convert/BLOB-LAYOUT.md",
        "source_artifact": source_files,
        "production_pack": production_record,
        "artifact_scan": scan,
        "geometry": {
            "n_latent": N_LATENT,
            "n_ff": N_FF,
            "n_expert": N_EXPERT,
            "trunk_moe_layers": scan["main_layers"],
            "mtp_moe_layers": 1,
            "total_moe_layers_including_mtp": scan["total_moe_layers_including_mtp"],
        },
        "types": {"w1": EXL3_TYPE, "w2": EXL3_TYPE, "type_formula": "160 + 2*K", "K": K_BPW},
        "tile_order": "output-major: blob tile index nt*KT+kt; 96-byte tile contents unchanged",
        "blob_offsets": blob_offsets,
        "copied_sections_byte_for_byte": copied_sections,
    }

    checkpoint = meta.setdefault("checkpoint", {})
    if old_checkpoint_experts is not None:
        checkpoint["production_mxfp4_experts_before_repack"] = old_checkpoint_experts
    checkpoint["experts"] = {
        "format": "EXL3 mul1 trellis, engine type 166 (160 + 2*3)",
        "blob": "nemochonk-exl3-nongated-v1: w1(up) and w2(down) output-major trellises, mul1 scalars, descriptor, fp16 suh/svh vector tail; no w3/gate",
        "source": "turboderp sc_3.12bpw safetensors; tensors copied bitwise at tile/vector/scalar granularity",
        "repack": "tile-level transpose only (kt,nt,words)->(nt,kt,words); no requantization",
        "expert_blob_bytes": BLOB_BYTES,
        "main_layers": len(main_rows),
        "mtp_layers": len(mtp_rows),
        "main_experts_bytes": main_section.size,
        "mtp_experts_bytes": mtp_section.size,
    }
    transforms = checkpoint.setdefault("transforms", {})
    transforms["exl3_experts"] = "EXL3 trellis/vector/scalar bytes transcoded exactly; tile order transposed for Basalt output-major kernels"

    conversions = meta.setdefault("conversions", {})
    conversions["exl3_experts"] = {
        "method": "byte transcode with output-major tile permutation; dense sections copied byte-for-byte",
        "main_layers": len(main_rows),
        "mtp_layers": len(mtp_rows),
        "experts_per_layer": N_EXPERT,
        "blob_bytes": BLOB_BYTES,
        "layout": "nemochonk-exl3-nongated-v1",
    }

    mtp = meta.setdefault("mtp", {})
    mtp["experts_bytes"] = mtp_section.size
    mtp["experts_format"] = "nemochonk-exl3-nongated-v1"

    gaps = list(meta.get("skeleton_gaps") or [])
    note = "EXL3 routed experts use nemochonk-exl3-nongated-v1 type 166 and require the kernel/pack.cpp port before the engine can load them"
    if note not in gaps:
        gaps.append(note)
    meta["skeleton_gaps"] = gaps

    return (json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def exl3_store_weight_map_filenames(root: pathlib.Path) -> set[str]:
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    return set((idx.get("weight_map") or {}).values())


# ---------------------------------------------------------------------------
# Conversion driver
# ---------------------------------------------------------------------------


def copy_section(reader: BasaltReader, writer: BasaltWriter, name: str) -> PackSection:
    src = reader.section(name)
    with writer.start_section(name) as sec:
        digest = reader.copy_into(name, sec)
        out = sec.close()
    if digest != src.digest or out.digest != src.digest or out.size != src.size:
        raise ConvertError(f"{name}: copied section digest/size mismatch")
    return out


def convert(args: argparse.Namespace) -> dict:
    base_path = pathlib.Path(args.base)
    exl3_root = pathlib.Path(args.exl3)
    out_path = pathlib.Path(args.out)
    if out_path.exists() and not args.force:
        raise ConvertError(f"{out_path} exists (use --force to overwrite)")
    if not out_path.parent.is_dir():
        raise ConvertError(f"{out_path.parent} does not exist")
    if base_path.resolve() == out_path.resolve():
        raise ConvertError("output must not be the production input pack")
    # The workstation's D: is nearly full; the mission requires C:.  Refuse an accidental D: output.
    if out_path.drive.lower() == "d:":
        raise ConvertError("refusing to write the multi-GiB output pack on D:")
    free = shutil.disk_usage(out_path.parent).free
    if free < 46 * (1 << 30):
        raise ConvertError(f"{out_path.parent}: only {free / (1 << 30):.1f} GiB free; need at least 46 GiB")

    base = BasaltReader(base_path)
    store = Exl3Store(exl3_root)
    partial = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.partial")
    writer = None
    ok = False
    try:
        print(f"reading production pack: {base_path}", flush=True)
        meta = json.loads(base.read_section("meta"))
        if meta.get("arch") != "nemochonk":
            raise ConvertError(f"{base_path}: not a nemochonk pack")
        pattern = (meta.get("gguf_kv") or {}).get("nemochonk.layer_pattern")
        if not isinstance(pattern, str):
            raise ConvertError("production meta lacks nemochonk.layer_pattern")
        topo_moe = parse_hybrid_moe_blocks(pattern)
        base_version, base_rows, base_nexp, base_total = parse_layout_rows(base.read_section("experts.layout"))
        if base_version != 5 or base_nexp != N_EXPERT:
            raise ConvertError("production experts.layout is not the expected v5/512-expert table")
        base_labels = [r.label for r in base_rows]
        if base_labels != topo_moe:
            raise ConvertError(f"production experts layout labels {base_labels} != topology MoE blocks {topo_moe}")
        mtp_version, mtp_base_rows, mtp_nexp, _mtp_total = parse_layout_rows(base.read_section("mtp/experts.layout"))
        if mtp_version != 5 or mtp_nexp != N_EXPERT or [r.label for r in mtp_base_rows] != [0]:
            raise ConvertError("production mtp/experts.layout is not the expected v5 label-0 table")
        print(
            f"topology: {len(topo_moe)} trunk MoE layers + 1 MTP layer, {N_EXPERT} experts each",
            flush=True,
        )

        scan = validate_inventory(store, topo_moe)
        print(
            f"EXL3 inventory ok: {scan['matrix_count']} matrices, all fixed 3 bpw, "
            f"mul1 {MUL1_VALUE:#x} everywhere, {scan['contiguous_matrix_spans']} contiguous matrix spans "
            f"({scan['validation_seconds']:.1f} s)",
            flush=True,
        )
        if scan["contiguous_matrix_spans"] != scan["matrix_count"]:
            print("note: some matrices are not contiguous spans; slower per-tensor fallback will be used", flush=True)

        if args.dry_run:
            main_total = len(topo_moe) * N_EXPERT * BLOB_BYTES
            mtp_total = N_EXPERT * BLOB_BYTES
            copied = sum(base.section(n).size for n in base.names()
                         if n not in {"experts", "experts.layout", "mtp/experts", "mtp/experts.layout", "meta"})
            print("dry run ok:")
            print(f"  trunk experts {main_total} B ({main_total / (1 << 30):.6f} GiB)")
            print(f"  MTP experts   {mtp_total} B ({mtp_total / (1 << 30):.6f} GiB)")
            print(f"  copied mass   {copied} B ({copied / (1 << 30):.6f} GiB, excluding old meta)")
            return {"dry_run": True, "scan": scan, "main_experts_bytes": main_total, "mtp_experts_bytes": mtp_total}

        writer = BasaltWriter(partial)
        print(f"writing staged pack: {partial}", flush=True)
        generated: dict[str, PackSection] = {}
        copied: dict[str, PackSection] = {}
        main_rows_out: list[tuple[int, int]] | None = None
        mtp_rows_out: list[tuple[int, int]] | None = None
        main_sec = mtp_sec = None
        t_all = time.time()

        for name in base.names():
            if name == "experts":
                main_sec, main_rows_out, secs = write_expert_section(store, writer, name, 0, topo_moe)
                generated[name] = main_sec
                print(f"  {name}: generated in {secs:.1f} s", flush=True)
            elif name == "experts.layout":
                if main_rows_out is None or main_sec is None:
                    raise AssertionError("experts section did not precede experts.layout")
                data = layout_text(main_rows_out, main_sec.size)
                generated[name] = writer.add_bytes(name, data)
            elif name == "mtp/experts":
                mtp_sec, mtp_rows_out, secs = write_expert_section(store, writer, name, 1, [0])
                generated[name] = mtp_sec
                print(f"  {name}: generated in {secs:.1f} s", flush=True)
            elif name == "mtp/experts.layout":
                if mtp_rows_out is None or mtp_sec is None:
                    raise AssertionError("mtp/experts section did not precede its layout")
                data = layout_text(mtp_rows_out, mtp_sec.size)
                generated[name] = writer.add_bytes(name, data)
            elif name == "meta":
                if main_sec is None or mtp_sec is None or main_rows_out is None or mtp_rows_out is None:
                    raise AssertionError("meta encountered before generated expert sections")
                meta_bytes = build_updated_meta(
                    meta, base_path, exl3_root, base, main_rows_out, main_sec, mtp_rows_out, mtp_sec, scan
                )
                generated[name] = writer.add_bytes(name, meta_bytes)
                print(f"  meta: {len(meta_bytes)} bytes", flush=True)
            else:
                copied[name] = copy_section(base, writer, name)
                print(f"  {name}: copied {copied[name].size / (1 << 20):.1f} MiB byte-for-byte", flush=True)

        writer.close()
        writer = None
        os.replace(partial, out_path)
        ok = True
        elapsed = time.time() - t_all
        size = out_path.stat().st_size
        print(f"published {out_path}: {size / (1 << 30):.6f} GiB in {elapsed:.1f} s", flush=True)
        result = {
            "output": str(out_path),
            "bytes": size,
            "gib": size / (1 << 30),
            "elapsed_seconds": elapsed,
            "generated": {k: {"bytes": v.size, "sha256": v.digest.hex()} for k, v in generated.items()},
            "copied": {k: {"bytes": v.size, "sha256": v.digest.hex()} for k, v in copied.items()},
            "scan": scan,
        }
        return result
    finally:
        if writer is not None:
            try:
                writer.f.close()
            except Exception:
                pass
        store.close()
        base.close()
        if not ok:
            partial.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_layout_variant(text: bytes, labels: list[int], section_bytes: int, what: str) -> list[LayoutRow]:
    """pack.cpp-like structural validation, specialized for fixed type-166 EXL3 blobs."""
    version, rows, n_expert, total = parse_layout_rows(text)
    if version != 5:
        raise ConvertError(f"{what}: layout version {version}, expected v5-shaped table")
    if n_expert != N_EXPERT:
        raise ConvertError(f"{what}: n_expert {n_expert}, expected {N_EXPERT}")
    if total != section_bytes:
        raise ConvertError(f"{what}: header total {total}, section size {section_bytes}")
    if len(rows) != len(labels):
        raise ConvertError(f"{what}: {len(rows)} rows, expected {len(labels)}")
    want_labels = set(labels)
    seen = set()
    prev_end = 0
    for row in rows:
        if row.label not in want_labels:
            raise ConvertError(f"{what}: layer label {row.label} is not a MoE layer")
        if row.label in seen:
            raise ConvertError(f"{what}: duplicate layer {row.label}")
        seen.add(row.label)
        if row.gu_type != EXL3_TYPE or row.d_type != EXL3_TYPE:
            raise ConvertError(f"{what}: layer {row.label} types {row.gu_type}/{row.d_type}, expected {EXL3_TYPE}/{EXL3_TYPE}")
        if row.blob_bytes != BLOB_BYTES:
            raise ConvertError(f"{what}: layer {row.label} blob {row.blob_bytes}, expected {BLOB_BYTES}")
        if row.offset != prev_end:
            raise ConvertError(f"{what}: layer {row.label} offset {row.offset}, expected contiguous {prev_end}")
        end = row.offset + row.blob_bytes * N_EXPERT
        if end > section_bytes:
            raise ConvertError(f"{what}: layer {row.label} runs past section end")
        prev_end = end
    if seen != want_labels:
        raise ConvertError(f"{what}: missing layers {sorted(want_labels - seen)}")
    if prev_end != section_bytes:
        raise ConvertError(f"{what}: layers end at {prev_end}, section size is {section_bytes}")
    return rows


DESC_FIELD_NAMES = [
    "version", "descriptor_bytes", "blob_bytes", "alignment", "w1_type", "w2_type", "w1_k2", "w2_k2",
    "n_latent", "n_ff", "n_expert", "layer_label", "expert_index", "section_kind", "flags",
    "w1_trellis_off", "w2_trellis_off", "vector_tail_off", "w1_suh_off", "w1_svh_off", "w2_suh_off",
    "w2_svh_off", "w1_mul1_off", "w2_mul1_off", "descriptor_off", "w1_mul1_value", "w2_mul1_value",
    "crc32",
]


def unpack_descriptor(raw: bytes) -> dict:
    if len(raw) != DESCRIPTOR_BYTES:
        raise ConvertError(f"descriptor is {len(raw)} bytes, expected {DESCRIPTOR_BYTES}")
    vals = list(DESC_STRUCT.unpack(raw))
    magic = vals[0]
    nums = vals[1:]
    if magic != DESC_MAGIC:
        raise ConvertError(f"descriptor magic {magic!r}, expected {DESC_MAGIC!r}")
    got_crc = nums[-1]
    want_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    if got_crc != want_crc:
        raise ConvertError(f"descriptor crc {got_crc:#x}, expected {want_crc:#x}")
    return dict(zip(DESC_FIELD_NAMES, nums))


def validate_descriptors(pack: BasaltReader, section_name: str, rows: list[LayoutRow], kind: int) -> int:
    sec = pack.section(section_name)
    count = 0
    fixed_expectations = {
        "version": 1,
        "descriptor_bytes": DESCRIPTOR_BYTES,
        "blob_bytes": BLOB_BYTES,
        "alignment": 256,
        "w1_type": EXL3_TYPE,
        "w2_type": EXL3_TYPE,
        "w1_k2": K2,
        "w2_k2": K2,
        "n_latent": N_LATENT,
        "n_ff": N_FF,
        "n_expert": N_EXPERT,
        "section_kind": kind,
        "flags": DESC_FLAG_OUTPUT_MAJOR,
        "w1_trellis_off": W1_TRELLIS_OFF,
        "w2_trellis_off": W2_TRELLIS_OFF,
        "vector_tail_off": VECTOR_TAIL_OFF,
        "w1_suh_off": W1_SUH_OFF,
        "w1_svh_off": W1_SVH_OFF,
        "w2_suh_off": W2_SUH_OFF,
        "w2_svh_off": W2_SVH_OFF,
        "w1_mul1_off": W1_MUL1_OFF,
        "w2_mul1_off": W2_MUL1_OFF,
        "descriptor_off": DESCRIPTOR_OFF,
        "w1_mul1_value": MUL1_VALUE,
        "w2_mul1_value": MUL1_VALUE,
    }
    for row in rows:
        for e in range(N_EXPERT):
            blob_rel = row.offset + e * BLOB_BYTES
            blob_abs = sec.offset + blob_rel
            if blob_abs % 256:
                raise ConvertError(f"{section_name} layer {row.label} expert {e}: blob is not 256-byte aligned")
            raw = pack.read_at(blob_abs + DESCRIPTOR_OFF, DESCRIPTOR_BYTES)
            d = unpack_descriptor(raw)
            for key, want in fixed_expectations.items():
                if d[key] != want:
                    raise ConvertError(
                        f"{section_name} layer {row.label} expert {e}: descriptor {key} {d[key]}, expected {want}"
                    )
            if d["layer_label"] != row.label or d["expert_index"] != e:
                raise ConvertError(
                    f"{section_name}: descriptor at layer {row.label} expert {e} says "
                    f"layer {d['layer_label']} expert {d['expert_index']}"
                )
            count += 1
    return count


def validate_section_table(pack: BasaltReader) -> dict:
    if pack.file_bytes != pack.actual_bytes:
        raise ConvertError(f"output filesystem size {pack.actual_bytes} != header file_bytes {pack.file_bytes}")
    rows = sorted(pack.sections.values(), key=lambda s: s.offset)
    pos = HEADER_BYTES
    out = []
    for s in rows:
        if s.offset % SECTION_ALIGN:
            raise ConvertError(f"section {s.name}: offset {s.offset} is not {SECTION_ALIGN}-byte aligned")
        if s.offset < pos:
            raise ConvertError(f"section {s.name}: overlaps the previous section")
        pos = s.offset + s.size
        out.append({"name": s.name, "offset": s.offset, "bytes": s.size, "sha256": s.digest.hex()})
    if pos != pack.file_bytes:
        raise ConvertError(f"last section ends at {pos}, header file size is {pack.file_bytes}")
    return {"sections": out, "file_bytes": pack.file_bytes}


def validate_dense_tensor_map(meta: dict, gguf_bytes: int) -> dict:
    """Minimal pack.cpp tensor-range/type contract for the unchanged dense `gguf` section."""
    tensors = meta.get("tensors")
    if not isinstance(tensors, dict) or not tensors:
        raise ConvertError("meta has no tensor map")
    def ends(name: str, suffix: str) -> bool:
        return name.endswith(suffix)
    def dense_quant_allowed(name: str) -> bool:
        return name == "output.weight" or any(ends(name, s) for s in (
            "attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
            "attention.wo_gate.weight", "attention.indexer.wq_b.weight", "shared_experts.w1.weight",
            "shared_experts.w2.weight", "ffn.ffn.w1.weight", "ffn.ffn.w2.weight",
            "routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
        ))
    checked = 0
    for name, t in tensors.items():
        if not isinstance(t, dict):
            raise ConvertError(f"tensor {name}: not an object")
        off = int(t.get("offset", -1))
        size = int(t.get("bytes", -1))
        ty = int(t.get("type_id", -1))
        if off < 0 or size < 0 or off > gguf_bytes or size > gguf_bytes - off:
            raise ConvertError(f"tensor {name}: range {off}+{size} outside gguf section of {gguf_bytes}")
        f32 = name.endswith(".qscale_weight") or (name.startswith("blk.") and name.endswith("router_biases"))
        want = 0 if f32 else 30
        if ty != want and not (want == 30 and dense_quant_allowed(name) and ty in (8, 14)):
            raise ConvertError(f"tensor {name}: type {ty}, expected {want} or an allowed dense quant type")
        checked += 1
    return {"tensor_count": checked, "gguf_bytes": gguf_bytes}


def pack_range_reader(pack: BasaltReader, section_name: str, row: LayoutRow, expert: int):
    sec = pack.section(section_name)
    base = sec.offset + row.offset + expert * BLOB_BYTES

    def read(rel: int, size: int) -> bytes:
        return pack.read_at(base + rel, size)

    return read


def compare_one_expert(
    pack: BasaltReader,
    store: Exl3Store,
    section_name: str,
    row: LayoutRow,
    expert: int,
    kind: int,
) -> dict:
    """Raw and full-dequantization bit-equality for one expert, one matrix at a time."""
    sys.path.insert(0, "D:/nemochonk-work/exl3-work")
    import exl3_dq  # noqa: PLC0415

    read = pack_range_reader(pack, section_name, row, expert)
    result = {"section": section_name, "layer": row.label, "expert": expert, "matrices": {}}
    for role in ("w1", "w2"):
        prefix = expert_prefix(kind, row.label if kind == 0 else 0, expert, role)
        if kind == 1:
            prefix = expert_prefix(kind, 0, expert, role)
        m = store.read_matrix(prefix)
        ri = ROLE_INFO[role]
        kt, nt = int(ri["kt"]), int(ri["nt"])

        pack_trellis = read(int(ri["trellis_off"]), TRELLIS_BYTES)
        packed = np.frombuffer(pack_trellis, dtype="<i2").reshape(nt, kt, TILE_WORDS)
        # Inverse of the blob's output-major tile transpose, restoring safetensors order.
        source_order = np.ascontiguousarray(packed.transpose(1, 0, 2))
        raw_trellis_equal = source_order.tobytes() == m.trellis.tobytes()
        if not raw_trellis_equal:
            raise ConvertError(f"{section_name} layer {row.label} expert {expert} {role}: trellis bytes differ")

        suh_off = int(ri["suh_off"])
        svh_off = int(ri["svh_off"])
        mul_off = int(ri["mul1_off"])
        pack_suh_b = read(suh_off, int(ri["suh_bytes"]))
        pack_svh_b = read(svh_off, int(ri["svh_bytes"]))
        pack_mul_b = read(mul_off, 4)
        if pack_suh_b != m.suh.tobytes() or pack_svh_b != m.svh.tobytes() or pack_mul_b != m.mul1.tobytes():
            raise ConvertError(f"{section_name} layer {row.label} expert {expert} {role}: vector/scalar bytes differ")

        src_arr = np.frombuffer(m.trellis, dtype="<i2").reshape(kt, nt, TILE_WORDS)
        src_suh = np.frombuffer(m.suh, dtype="<f2")
        src_svh = np.frombuffer(m.svh, dtype="<f2")
        pack_arr = source_order
        pack_suh = np.frombuffer(pack_suh_b, dtype="<f2")
        pack_svh = np.frombuffer(pack_svh_b, dtype="<f2")

        # Full original-basis dequantization through the independent reference implementation.
        # Inputs have already been shown byte-identical, so equality must be bitwise, not approximate.
        direct = exl3_dq.dequantize_exl3(
            src_arr, src_suh, src_svh, K_BPW, "mul1", np.float32, np.float64
        )
        from_pack = exl3_dq.dequantize_exl3(
            pack_arr, pack_suh, pack_svh, K_BPW, "mul1", np.float32, np.float64
        )
        dense_equal = bool(np.array_equal(direct.view(np.uint32), from_pack.view(np.uint32)))
        if not dense_equal:
            raise ConvertError(f"{section_name} layer {row.label} expert {expert} {role}: dequantized matrices differ")
        digest = hashlib.sha256(from_pack.tobytes()).hexdigest()
        result["matrices"][role] = {
            "raw_trellis_bitexact": bool(raw_trellis_equal),
            "vectors_scalars_bitexact": True,
            "dense_dequant_bitexact": dense_equal,
            "shape": list(direct.shape),
            "dequant_f32_sha256": digest,
            "sum_float64": float(from_pack.sum(dtype=np.float64)),
        }
        del direct, from_pack, packed, source_order, src_arr, pack_arr
        gc.collect()
    return result


def validate_pack(args: argparse.Namespace, conversion_result: dict | None = None) -> dict:
    out_path = pathlib.Path(args.out)
    base_path = pathlib.Path(args.base)
    exl3_root = pathlib.Path(args.exl3)
    pack = BasaltReader(out_path)
    base = BasaltReader(base_path)
    store = Exl3Store(exl3_root)
    try:
        print(f"validating {out_path}", flush=True)
        if pack.names() != base.names():
            raise ConvertError(f"output section names/order {pack.names()} != production {base.names()}")
        table = validate_section_table(pack)
        meta = json.loads(pack.read_section("meta"))
        if meta.get("arch") != "nemochonk":
            raise ConvertError("output meta is not arch=nemochonk")
        kv = meta.get("gguf_kv") or {}
        if kv.get("nemochonk.experts_format") != "nemochonk-exl3-nongated-v1":
            raise ConvertError("output meta lacks the EXL3 experts_format annotation")
        pattern = kv.get("nemochonk.layer_pattern")
        topo_moe = parse_hybrid_moe_blocks(pattern)

        rewritten = {"experts", "experts.layout", "mtp/experts", "mtp/experts.layout", "meta"}
        copied_checks = {}
        for name in base.names():
            if name in rewritten:
                continue
            bsec = base.section(name)
            osec = pack.section(name)
            if bsec.size != osec.size or bsec.digest != osec.digest:
                raise ConvertError(f"copied section {name}: output table digest/size differs from production")
            copied_checks[name] = {"bytes": osec.size, "sha256": osec.digest.hex(), "byte_for_byte": True}

        main_rows = validate_layout_variant(
            pack.read_section("experts.layout"), topo_moe, pack.section("experts").size, "experts"
        )
        mtp_rows = validate_layout_variant(
            pack.read_section("mtp/experts.layout"), [0], pack.section("mtp/experts").size, "mtp/experts"
        )
        dense = validate_dense_tensor_map(meta, pack.section("gguf").size)

        print("validating every expert blob descriptor", flush=True)
        n_main_desc = validate_descriptors(pack, "experts", main_rows, 0)
        n_mtp_desc = validate_descriptors(pack, "mtp/experts", mtp_rows, 1)

        spots = [("experts", main_rows[0], 0, 0)]
        last = main_rows[-1]
        spots.append(("experts", last, N_EXPERT - 1, 0))
        spots.append(("mtp/experts", mtp_rows[0], 317, 1))
        spot_results = []
        for section_name, row, expert, kind in spots:
            print(f"spot-checking {section_name} layer {row.label} expert {expert}", flush=True)
            spot_results.append(compare_one_expert(pack, store, section_name, row, expert, kind))

        result = {
            "ok": True,
            "output": str(out_path),
            "file": table,
            "section_names": pack.names(),
            "copied_sections": copied_checks,
            "layouts": {
                "experts": {
                    "rows": len(main_rows),
                    "labels": [r.label for r in main_rows],
                    "section_bytes": pack.section("experts").size,
                    "blob_bytes": BLOB_BYTES,
                    "type": EXL3_TYPE,
                    "contiguous": True,
                },
                "mtp/experts": {
                    "rows": len(mtp_rows),
                    "labels": [r.label for r in mtp_rows],
                    "section_bytes": pack.section("mtp/experts").size,
                    "blob_bytes": BLOB_BYTES,
                    "type": EXL3_TYPE,
                    "contiguous": True,
                },
            },
            "dense_tensor_map": dense,
            "descriptors": {"trunk_checked": n_main_desc, "mtp_checked": n_mtp_desc, "total": n_main_desc + n_mtp_desc},
            "spot_checks": spot_results,
        }
        if conversion_result:
            result["conversion"] = conversion_result
        report_json = pathlib.Path(args.validation_json)
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"validation passed; wrote {report_json}", flush=True)
        return result
    finally:
        store.close()
        base.close()
        pack.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def default_args() -> argparse.Namespace:
    return argparse.Namespace(
        base="D:/nemochonk-work/packs/nemochonk-q3k2k-q8d.basalt",
        exl3="D:/nemochonk-work/exl3-weights/sc_3.12bpw",
        out="C:/DiskHold/nemochonk-exl3/nemochonk-exl3-experts.basalt",
        validation_json="D:/nemochonk-work/exl3-work/convert/validation_results.json",
        force=False,
        dry_run=False,
        validate_only=False,
        skip_validation=False,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = default_args()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=d.base, help="production .basalt pack")
    ap.add_argument("--exl3", default=d.exl3, help="EXL3 safetensors directory")
    ap.add_argument("--out", default=d.out, help="output .basalt pack (must not be on D:)")
    ap.add_argument("--validation-json", default=d.validation_json)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs and print the section plan only")
    ap.add_argument("--validate-only", action="store_true", help="validate --out without converting")
    ap.add_argument("--skip-validation", action="store_true", help="not recommended; conversion without final validation")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        conversion_result = None
        if not args.validate_only:
            conversion_result = convert(args)
        if args.dry_run and not args.validate_only:
            return 0
        if not args.skip_validation or args.validate_only:
            validate_pack(args, conversion_result)
        return 0
    except ConvertError as e:
        print(f"convert_exl3_pack: error: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
