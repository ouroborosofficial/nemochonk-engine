"""Greedy-output parity: upstream EXL3 vs fork reference.

The spliced pack carries the fork's expert blobs byte-verbatim and both packs derive dense tensors from the
same checkpoint, so greedy generations should match closely (exactly, up to kernel-order float noise).
Metric: per-prompt token-prefix overlap and first-divergence position, plus a coherence eyeball print.
"""
import json, sys, urllib.request

def generate(base, model, prompt, max_tokens=220):
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": False,
    }).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    return out["choices"][0]["text"]

def prefix_overlap(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

def main():
    base, model, ref_path = sys.argv[1], sys.argv[2], sys.argv[3]
    refs = json.load(open(ref_path, encoding="utf-8"))
    score = []
    for row in refs:
        text = generate(base, model, row["prompt"])
        ref = row["text"]
        ov = prefix_overlap(text, ref)
        frac = ov / max(1, min(len(text), len(ref)))
        score.append((row["tag"], ov, frac, text, ref))
        print(f"{row['tag']}: char-prefix-overlap {ov}/{min(len(text), len(ref))} ({frac:.0%})")
        if frac < 0.5:
            print("  upstream:", repr(text[:160]))
            print("  fork    :", repr(ref[:160]))
    ok = sum(1 for _, _, f, _, _ in score if f > 0.5)
    print(f"\n{ok}/{len(score)} prompts with >50% prefix overlap")
    # save upstream outputs for inspection
    with open(ref_path.replace("fork-reference", "upstream-output"), "w", encoding="utf-8") as f:
        json.dump([{ "tag": t, "text": x } for t, _, _, x, _ in score], f, indent=1)

if __name__ == "__main__":
    main()
