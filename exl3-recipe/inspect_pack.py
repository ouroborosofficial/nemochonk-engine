"""Inspect a .basalt pack: section table, experts.layout lines, key metadata.

Usage: python inspect_pack.py PACK [--layout] [--meta] [--gguf-keys]
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, "D:/tools/src/basalt-upstream/tools")
import model_file as MF  # noqa: E402


def main() -> None:
    path = sys.argv[1]
    m = MF.ModelFile(path)
    print(f"== {path}")
    print(f"sections: {len(m.names())}")
    total = 0
    for name in m.names():
        off, nbytes = m.section(name)
        total += nbytes
        print(f"  {name:<28} off={off:>14,} bytes={nbytes:>14,} ({nbytes / (1 << 30):.3f} GiB)")
    print(f"  total section bytes: {total / (1 << 30):.3f} GiB")

    if "--layout" in sys.argv:
        for sec in ("experts.layout", "mtp/experts.layout"):
            try:
                text = m.read(sec).decode()
            except KeyError:
                print(f"-- no {sec}")
                continue
            print(f"-- {sec}:")
            lines = [ln for ln in text.splitlines() if ln.strip()]
            print(f"   {len(lines)} lines; head:")
            for ln in lines[:6]:
                print(f"   {ln}")
            if len(lines) > 8:
                print("   ...")
                for ln in lines[-2:]:
                    print(f"   {ln}")

    if "--meta" in sys.argv:
        try:
            meta = json.loads(m.read("meta"))
            print("-- meta keys:", sorted(meta.keys()))
            for k in sorted(meta.keys()):
                v = meta[k]
                s = json.dumps(v)
                if len(s) > 300:
                    s = s[:300] + "..."
                print(f"   {k}: {s}")
        except KeyError:
            print("-- no meta section")

    if "--gguf-keys" in sys.argv:
        # the gguf section carries the tensor index as its first json-ish blob per pack.cpp;
        # cheap scan: extract printable strings for arch/type keys in the first MiB
        off, nbytes = m.section("gguf")
        f, o, b = m.at("gguf")
        f.seek(o)
        head = f.read(1 << 20)
        import re
        for pat in (rb"general\.architecture[^\x00]{0,80}", rb"architecture[^\x00]{0,60}",
                    rb"n_expert[^\x00]{0,40}", rb"n_ff[^\x00]{0,40}"):
            for match in re.findall(pat, head)[:4]:
                print(f"   gguf-head: {match!r}")


if __name__ == "__main__":
    main()
