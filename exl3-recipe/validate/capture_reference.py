"""Capture greedy reference generations from a running server for cross-engine parity checks."""
import json, sys, urllib.request

PROMPTS = [
    ("explain", "Explain how a transformer neural network works, in technical detail, in about three paragraphs."),
    ("code", "Write a Python function that merges two sorted lists into one sorted list, with a docstring and type hints."),
    ("reason", "A train leaves city A at 60 km/h toward city B, 240 km away. At the same time, a train leaves B at 100 km/h toward A. When and where do they meet? Show the calculation."),
    ("french", "Raconte-moi une courte histoire sur un chat qui decouvre la neige pour la premiere fois."),
    ("json", 'Extract the structured data from this text as JSON: "Maria Silva, age 34, works as a marine biologist in Lisbon since 2015." Output only the JSON object.'),
]

def generate(base, model, prompt, max_tokens=220):
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": False,
    }).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    ch = out["choices"][0]
    return {"text": ch["text"], "finish": ch.get("finish_reason"), "usage": out.get("usage", {})}

def main():
    base, model, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = []
    for tag, prompt in PROMPTS:
        r = generate(base, model, prompt)
        rows.append({"tag": tag, "prompt": prompt, **r})
        print(f"{tag}: {len(r['text'])} chars, finish={r['finish']}, usage={r['usage']}")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print("wrote", out_path)

if __name__ == "__main__":
    main()
