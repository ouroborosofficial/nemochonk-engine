"""Splice an upstream-mistral5-native EXL3 pack.

Base:  the upstream MXFP4 pack (upstream-native tokenizer, gguf dense tensors, dflash2, meta)
Experts: type-166 blobs from the fork's EXL3 pack, byte-verbatim (they are already in upstream's output-major
         tile order — see exl3-work/convert/BLOB-LAYOUT.md and CONVERSION-REPORT.md).

Section-shape adaptation: the fork stores trunk experts (28 layers) and MTP experts (1 layer) in two sections;
upstream expects one `experts` section of 29 layers, ordinals 0..28, the MTP block last. Both sources enumerate
experts in model order, so the payload is trunk bytes then MTP bytes, contiguous.

Usage: python splice_exl3_pack.py FORK_PACK UPSTREAM_BASE_PACK OUT_PACK
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, "D:/tools/src/basalt-upstream/tools")
import model_file as MF  # noqa: E402

BLOB_BYTES = 2379008
N_EXPERT = 512
LAYER_BYTES = BLOB_BYTES * N_EXPERT  # 1,218,052,096
TYPE_EXL3_K3 = 166

# sections taken from the upstream base pack, in write order (experts/experts.layout replaced)
BASE_SECTIONS_BEFORE = ["tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json", "tokenizer/vocab.json"]
BASE_SECTIONS_AFTER = ["gguf", "dflash2", "meta"]


def stream_range(f, offset: int, size: int, chunk: int = MF.COPY_CHUNK):
    f.seek(offset)
    left = size
    while left > 0:
        b = f.read(min(chunk, left))
        if not b:
            raise IOError("short read")
        yield b
        left -= len(b)


def layout_text(n_layers: int) -> bytes:
    total = n_layers * LAYER_BYTES
    lines = [f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {N_EXPERT}, total {total}; "
             f"exl3-mul1-3bpw k3 type 166, non-gated [w1 up | w2 down], spliced from nemochonk-exl3-nongated-v1)"]
    for layer in range(n_layers):
        lines.append(f"{layer} {TYPE_EXL3_K3} {TYPE_EXL3_K3} {layer * LAYER_BYTES} {BLOB_BYTES}")
    return ("\n".join(lines) + "\n").encode()


def main() -> None:
    fork_path, base_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    fork = MF.ModelFile(fork_path)
    base = MF.ModelFile(base_path)

    # structural verification before writing a byte
    fork_off, fork_bytes = fork.section("experts")
    mtp_off, mtp_bytes = fork.section("mtp/experts")
    n_trunk = fork_bytes // LAYER_BYTES
    n_mtp = mtp_bytes // LAYER_BYTES
    if fork_bytes % LAYER_BYTES or mtp_bytes % LAYER_BYTES:
        raise SystemExit("fork expert sections are not whole layers")
    print(f"fork: {n_trunk} trunk layers + {n_mtp} mtp layers = {n_trunk + n_mtp}")
    base_off, base_bytes = base.section("experts")
    base_layers = base_bytes // (3342336 * N_EXPERT)
    print(f"base: {base_layers} layers (mxfp4)")
    if base_layers != n_trunk + n_mtp:
        raise SystemExit(f"layer count mismatch: fork {n_trunk + n_mtp} vs base {base_layers}")

    t0 = time.time()
    w = MF.ModelWriter(out_path)
    for name in BASE_SECTIONS_BEFORE:
        off, nbytes = base.section(name)
        print(f"copy {name} ({nbytes} bytes)")
        w.add_file(name, base_path, off, nbytes)

    # the experts section: fork trunk payload then fork mtp payload, one continuous stream
    print(f"experts: streaming {(fork_bytes + mtp_bytes) / (1 << 30):.2f} GiB from fork pack")
    fp, fo, fb = fork.at("experts")
    mp, mo, mb = fork.at("mtp/experts")

    def expert_chunks():
        with open(fp, "rb") as fs:
            yield from stream_range(fs, fo, fb)
        with open(mp, "rb") as ms:
            yield from stream_range(ms, mo, mb)

    n = w.add_chunks("experts", expert_chunks())
    if n != fork_bytes + mtp_bytes:
        raise SystemExit("experts short write")
    w.add_bytes("experts.layout", layout_text(n_trunk + n_mtp))

    for name in BASE_SECTIONS_AFTER:
        off, nbytes = base.section(name)
        if name == "meta":
            meta = json.loads(mf_read(base, "meta"))
            meta["name"] = "Mistral-5-Nano-Preview EXL3 (spliced)"
            meta["quant_recipe"] = {
                "experts": "exl3-mul1-3bpw type 166 (turboderp sc_3.12bpw, byte-verbatim from fork pack)",
                "dense": "as upstream MXFP4 base",
                "splice_tool": "exl3-work/splice_exl3_pack.py",
            }
            data = json.dumps(meta).encode()
            print(f"copy meta (patched, {len(data)} bytes)")
            w.add_bytes("meta", data)
        else:
            print(f"copy {name} ({nbytes / (1 << 30):.2f} GiB)")
            w.add_file(name, base_path, off, nbytes)
    w.close()
    dt = time.time() - t0
    size = os.path.getsize(out_path)
    print(f"done: {out_path} = {size / (1 << 30):.2f} GiB in {dt:.0f}s")


def mf_read(m: MF.ModelFile, name: str) -> bytes:
    return m.read(name)


if __name__ == "__main__":
    main()
