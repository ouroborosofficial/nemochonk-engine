"""End-to-end KL quality gate for NemoChonk expert quantization.

Simulates quantized experts inside the validated fp32 torch oracle by monkeypatching
MoeStep.expert: every (w1, w2) pair is replaced by the quantize->dequantize roundtrip
read back from NCQ1 layer packs.  Compares teacher-forced logits and greedy generation
against the untouched reference oracle.

  python D:\nemochonk-work\tools\quant_eval.py --pack-dir D:\nemochonk-work\opt\qexperts\full-q2g128-gptq

Memory discipline: dequantized expert copies are cached only within the block that uses
them (cache cleared on each block_exit trace event).  Reference/quant logits can be
cached to npz so repeat pack comparisons skip the reference recompute.
"""
import sys, os, json, time, argparse
sys.path.insert(0, r'D:\nemochonk-work\tools')
sys.path.insert(0, r'D:\nemochonk-work\torch_ref')
import numpy as np
import torch

import fullmodel
import measure_expert_popularity as pop
from layers import MoeStep
from quant_experts import ExpertPackReader

OPT = r'D:\nemochonk-work\opt'


def load_packs(pack_dir):
    """map checkpoint sublayer -> ExpertPackReader for every .ncq in the dir."""
    packs = {}
    for fn in sorted(os.listdir(pack_dir)):
        if not fn.endswith('.ncq'):
            continue
        r = ExpertPackReader(os.path.join(pack_dir, fn))
        packs[r.checkpoint_sublayer] = r
    return packs


class QuantSim:
    """Monkeypatch controller: MoeStep.expert returns NCQ1 roundtripped fp32 tensors."""

    def __init__(self, packs):
        self.packs = packs
        self.cache = {}          # (sublayer, expert) -> (w1, w2) fp32 torch
        self.orig = MoeStep.expert
        self.hits = 0
        self.misses = 0
        self.substitutions = 0

    def _expert(self, moestep, e):
        w1, w2 = self.orig(moestep, e)
        try:
            sublayer = int(moestep.p.split('.')[1])
        except Exception:
            return w1, w2
        pack = self.packs.get(sublayer)
        if pack is None or not pack.has_expert(int(e)):
            self.misses += 1
            return w1, w2
        key = (sublayer, int(e))
        if key not in self.cache:
            qw1, qw2 = pack.expert(int(e))
            rw1 = torch.from_numpy(qw1.dequant().astype(np.float32))
            rw2 = torch.from_numpy(qw2.dequant().astype(np.float32))
            self.cache[key] = (rw1, rw2)
            self.substitutions += 1
        self.hits += 1
        return self.cache[key]

    def __enter__(self):
        sim = self
        def patched(moestep, e):
            return sim._expert(moestep, e)
        MoeStep.expert = patched
        return self

    def __exit__(self, *a):
        MoeStep.expert = self.orig
        return False

    def clear_block_cache(self):
        self.cache.clear()


def make_clearing_trace(sim):
    def trace(event, block, **tensors):
        if event == 'block_exit':
            sim.clear_block_cache()
    return trace


def metrics_for(ref, q):
    """ref, q: [T, V] fp32 numpy logits. per-position comparison stats."""
    rows = []
    for t in range(ref.shape[0]):
        r = torch.from_numpy(ref[t]).double()
        x = torch.from_numpy(q[t]).double()
        lp_r = torch.log_softmax(r, dim=-1)
        lp_q = torch.log_softmax(x, dim=-1)
        p_r = lp_r.exp()
        kl_rq = float((p_r * (lp_r - lp_q)).sum())
        kl_qr = float((lp_q.exp() * (lp_q - lp_r)).sum())
        cos = float(torch.nn.functional.cosine_similarity(r, x, dim=0))
        rtop = torch.topk(r, 5).indices.tolist()
        qtop = torch.topk(x, 5).indices.tolist()
        srt = torch.sort(r, descending=True).values
        rows.append({
            'pos': int(t),
            'kl_ref_quant': kl_rq,
            'kl_quant_ref': kl_qr,
            'cosine': cos,
            'top1_match': bool(rtop[0] == qtop[0]),
            'top5_overlap': len(set(rtop) & set(qtop)),
            'max_abs_shift': float((r - x).abs().max()),
            'ref_margin_top12': float(srt[0] - srt[1]),
        })
    return rows


def greedy_extend(ids, n_new, sim=None):
    """Greedy generation by iterative re-prefill. Returns list of generated ids."""
    ids = list(ids)
    gen = []
    for _ in range(n_new):
        trace = make_clearing_trace(sim) if sim is not None else None
        if sim is not None:
            with sim:
                lg = fullmodel.forward(ids, trace=trace)
        else:
            lg = fullmodel.forward(ids)
        nxt = int(torch.argmax(lg[-1]).item())
        gen.append(nxt)
        ids.append(nxt)
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack-dir', default=r'D:\nemochonk-work\opt\qexperts\full-q2g128-gptq')
    ap.add_argument('--positions', type=int, default=16)
    ap.add_argument('--gen', type=int, default=6)
    ap.add_argument('--out', default=os.path.join(OPT, 'quant-eval-report.json'))
    ap.add_argument('--ref-cache', default=os.path.join(OPT, 'quant-eval-ref-cache.npz'))
    ap.add_argument('--prompt-idx', type=int, default=0)
    args = ap.parse_args()

    rows, err = pop.encode_prompts(args.positions)
    seq = rows[args.prompt_idx]
    ids = seq['ids'][:args.positions]
    print(f"prompt '{seq['name']}': {len(ids)} positions", flush=True)

    packs = load_packs(args.pack_dir)
    print(f'packs loaded for {len(packs)} sublayers: {sorted(packs)[:6]}...', flush=True)
    if not packs:
        print('FATAL: no packs found', flush=True)
        return 1

    report = {'pack_dir': args.pack_dir, 'positions': len(ids), 'prompt': seq['name']}

    # ---- reference arm (cacheable)
    if os.path.exists(args.ref_cache):
        z = np.load(args.ref_cache)
        if z['n'].item() == len(ids) and int(z['first_id'].item()) == ids[0]:
            ref_logits = z['logits']
            ref_gen = z['gen'].tolist()
            print('reference arm: loaded from cache', flush=True)
        else:
            os.remove(args.ref_cache)
            ref_logits = None
    else:
        ref_logits = None
    if ref_logits is None:
        t0 = time.perf_counter()
        lg = fullmodel.forward(ids)
        ref_logits = lg.numpy().astype(np.float32)
        print(f'reference forward: {time.perf_counter()-t0:.1f}s', flush=True)
        t0 = time.perf_counter()
        ref_gen = greedy_extend(ids, args.gen) if args.gen else []
        print(f'reference greedy {args.gen}: {time.perf_counter()-t0:.1f}s -> {ref_gen}', flush=True)
        np.savez(args.ref_cache, logits=ref_logits, gen=np.array(ref_gen), n=len(ids), first_id=ids[0])

    # ---- quantized arm
    sim = QuantSim(packs)
    t0 = time.perf_counter()
    with sim:
        lgq = fullmodel.forward(ids, trace=make_clearing_trace(sim))
    q_logits = lgq.numpy().astype(np.float32)
    print(f'quant forward: {time.perf_counter()-t0:.1f}s, substitutions {sim.substitutions}, '
          f'expert calls {sim.hits} hit-pack / {sim.misses} no-pack', flush=True)
    if args.gen:
        sim2 = QuantSim(packs)
        t0 = time.perf_counter()
        q_gen = greedy_extend(ids, args.gen, sim=sim2)
        print(f'quant greedy {args.gen}: {time.perf_counter()-t0:.1f}s -> {q_gen}', flush=True)
    else:
        q_gen = []

    rows_out = metrics_for(ref_logits, q_logits)
    kl = [r['kl_ref_quant'] for r in rows_out]
    cos = [r['cosine'] for r in rows_out]
    top1 = [r['top1_match'] for r in rows_out]
    t5 = [r['top5_overlap'] for r in rows_out]
    margins = [r['ref_margin_top12'] for r in rows_out]
    diverge = None
    for i, (a, b) in enumerate(zip(ref_gen, q_gen)):
        if a != b:
            diverge = i
            break
    report.update({
        'per_position': rows_out,
        'summary': {
            'kl_mean': float(np.mean(kl)), 'kl_max': float(np.max(kl)),
            'cosine_min': float(np.min(cos)), 'cosine_mean': float(np.mean(cos)),
            'top1_match_frac': float(np.mean(top1)),
            'top5_overlap_mean': float(np.mean(t5)),
            'ref_margin_mean': float(np.mean(margins)),
            'ref_margin_min': float(np.min(margins)),
        },
        'greedy': {'ref': ref_gen, 'quant': q_gen, 'first_divergence': diverge,
                   'identical': ref_gen == q_gen},
    })
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=1)
    s = report['summary']
    print(f"\n== VERDICT ==")
    print(f"KL(ref||quant) mean {s['kl_mean']:.4f} max {s['kl_max']:.4f} nats")
    print(f"cosine min {s['cosine_min']:.6f} mean {s['cosine_mean']:.6f}")
    print(f"top1 match {s['top1_match_frac']*100:.0f}%  top5 overlap {s['top5_overlap_mean']:.1f}/5")
    print(f"greedy identical: {ref_gen == q_gen}  first divergence: {diverge}")
    print(f"ref margins: mean {s['ref_margin_mean']:.2f} min {s['ref_margin_min']:.2f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
