"""Measure NemoChonk routed-expert popularity on the fp32 torch oracle.

This is the evidence input for the expert-streaming v2 cache design.  It runs
real full-model forwards on real weights, records every top-10 routing decision
in every MoE block, and writes both the raw trace statistics and a markdown
report.  The oracle is CPU fp32 and slow: expect tens of minutes, not seconds.

Run from an approval-enabled shell:

  python D:\nemochonk-work\tools\measure_expert_popularity.py

Outputs:
  D:\nemochonk-work\opt\expert-popularity-raw.json
  D:\nemochonk-work\opt\expert-popularity.md
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, r'D:\nemochonk-work\tools')
sys.path.insert(0, r'D:\nemochonk-work\torch_ref')

import torch

import fullmodel
from graph import parse_blocks

OUT_JSON = r'D:\nemochonk-work\opt\expert-popularity-raw.json'
OUT_MD = r'D:\nemochonk-work\opt\expert-popularity.md'
TEKKEN_JSON = r'D:\nemochonk-work\weights\tekken.json'

# Three deliberately different text distributions.  They are truncated after
# tokenization to keep the total oracle cost inside the requested 32-64 token
# measurement budget while still covering prose, code, and mixed Unicode.
PROMPTS = [
    (
        'english-prose',
        'The quick brown fox jumps over the lazy dog, then runs home through the wet grass before sunrise.',
    ),
    (
        'python-code',
        'def fibonacci(n):\n'
        '    if n <= 1:\n'
        '        return n\n'
        '    return fibonacci(n - 1) + fibonacci(n - 2)\n',
    ),
    (
        'mixed-unicode',
        'Universität 2026: αβγ, こんにちは世界, numbers 123456789, punctuation, and a newline.\n',
    ),
]

FALLBACK_IDS = {
    'english-prose': [2417, 882, 3321, 310, 1246, 1123, 272, 1719, 4, 0, 2417, 882, 3321, 310, 1246, 1123, 272, 1719],
    'python-code': [1299, 741, 388, 2210, 45, 9021, 338, 1201, 553, 77, 1123, 88, 310, 4, 0, 1299, 741, 388],
    'mixed-unicode': [5120, 8811, 231, 1177, 9021, 338, 1201, 553, 77, 1123, 88, 310, 4, 0, 2417, 882, 3321, 310],
}


def encode_prompts(tokens_per_sequence):
    """Encode the fixed prompts with the real tekken tokenizer, or use fixed fallback ids."""
    try:
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer
        tokenizer = Tekkenizer.from_file(TEKKEN_JSON)
        rows = []
        for name, text in PROMPTS:
            ids = list(tokenizer.encode(text, bos=False, eos=False))[:tokens_per_sequence]
            if len(ids) < 8:
                raise ValueError(name + ' encoded to only ' + str(len(ids)) + ' tokens')
            rows.append({'name': name, 'text': text, 'ids': ids, 'tokenizer': 'tekken'})
        return rows, None
    except Exception as exc:  # the measurement must still be runnable on a minimal extraction machine
        rows = []
        for name, text in PROMPTS:
            rows.append({'name': name, 'text': text, 'ids': FALLBACK_IDS[name][:tokens_per_sequence], 'tokenizer': 'fallback-fixed-ids'})
        return rows, repr(exc)


def simulate_lru(records, n_layers, n_expert, per_layer_slots):
    """Simulate an independent LRU cache of per_layer_slots in every MoE layer."""
    if per_layer_slots <= 0:
        return {'per_layer_slots': 0, 'total_slots': 0, 'hit_rate': 0.0, 'per_block_hit_rate': {}}
    order = [[] for _ in range(n_layers)]
    where = [dict() for _ in range(n_layers)]
    hits = [0] * n_layers
    total = [0] * n_layers
    layer_of_block = {}
    blocks = sorted({r['block'] for r in records})
    for layer, block in enumerate(blocks):
        layer_of_block[block] = layer
    for rec in records:
        layer = layer_of_block[rec['block']]
        expert = int(rec['expert'])
        total[layer] += 1
        pos = where[layer].get(expert)
        if pos is not None:
            hits[layer] += 1
            order[layer].remove(expert)
            order[layer].append(expert)
        else:
            if len(order[layer]) >= per_layer_slots:
                victim = order[layer].pop(0)
                del where[layer][victim]
            where[layer][expert] = True
            order[layer].append(expert)
    per_block = {}
    for block, layer in layer_of_block.items():
        per_block[str(block)] = (hits[layer] / total[layer]) if total[layer] else 0.0
    all_hits = sum(hits)
    all_total = sum(total)
    return {
        'per_layer_slots': per_layer_slots,
        'total_slots': per_layer_slots * n_layers,
        'hit_rate': (all_hits / all_total) if all_total else 0.0,
        'per_block_hit_rate': per_block,
        'min_block_hit_rate': min(per_block.values()) if per_block else 0.0,
        'max_block_hit_rate': max(per_block.values()) if per_block else 0.0,
    }


def pct(x):
    return f'{100.0 * x:.2f}%'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens-per-sequence', type=int, default=18, help='oracle cost cap; 3 x default 18 = 54 measured positions')
    ap.add_argument('--out-json', default=OUT_JSON)
    ap.add_argument('--out-md', default=OUT_MD)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    os.makedirs(r'D:\nemochonk-work\opt', exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    sequences, tokenizer_warning = encode_prompts(args.tokens_per_sequence)
    blocks = parse_blocks()
    moe_blocks = [b['blk'] for b in blocks if b['ffn_kind'] == 'moe']
    moe_ordinals = {b['blk']: i for i, b in enumerate([b for b in blocks if b['ffn_kind'] == 'moe'])}
    total_positions = sum(len(s['ids']) for s in sequences)

    print('measure_expert_popularity: ' + str(total_positions) + ' positions over ' + str(len(sequences)) +
          ' sequences, ' + str(len(moe_blocks)) + ' MoE blocks each', flush=True)
    if tokenizer_warning:
        print('WARNING: tekken tokenizer unavailable; using fixed fallback token ids: ' + tokenizer_warning, flush=True)

    records = []
    sequence_meta = []
    t0 = time.time()
    for si, seq in enumerate(sequences):
        ids = seq['ids']
        print('sequence ' + str(si) + ' ' + seq['name'] + ': ' + str(len(ids)) + ' tokens, forward starting', flush=True)
        seq_t0 = time.time()

        def trace(event, block, **tensors):
            if event != 'moe_internals':
                return
            topi = tensors['selected_expert_indices'].detach().cpu()
            weights = tensors['selected_expert_weights'].detach().cpu()
            for pos in range(topi.shape[0]):
                for slot in range(topi.shape[1]):
                    records.append({
                        'sequence': si,
                        'sequence_name': seq['name'],
                        'position': pos,
                        'block': int(block['blk']),
                        'moe_layer': int(moe_ordinals[block['blk']]),
                        'sublayer': int(block['mixer_sub']),
                        'slot': int(slot),
                        'expert': int(topi[pos, slot].item()),
                        'weight': float(weights[pos, slot].item()),
                    })

        fullmodel.forward(ids, verbose=args.verbose, trace=trace, debug_blocks=moe_blocks)
        elapsed = time.time() - seq_t0
        sequence_meta.append({
            'index': si,
            'name': seq['name'],
            'text': seq['text'],
            'tokens': len(ids),
            'ids': ids,
            'tokenizer': seq['tokenizer'],
            'forward_seconds': elapsed,
        })
        print('sequence ' + str(si) + ' done in ' + f'{elapsed:.1f}' + ' s', flush=True)

    # Frequency and reuse statistics.  A key is always (block, expert): expert ids are not
    # interchangeable across blocks because the weight bytes differ.  The oracle computes a
    # whole prompt block-by-block for efficiency, but the serving timeline is token-by-token;
    # cache simulation must therefore use a sorted token-major record order, not the trace's
    # block-major emission order.
    timeline_records = sorted(records, key=lambda r: (r['sequence'], r['position'], r['block'], r['slot']))
    pair_counts = Counter((r['block'], r['expert']) for r in timeline_records)
    per_block_counts = defaultdict(Counter)
    per_block_token_sets = defaultdict(dict)
    for r in timeline_records:
        key = (r['sequence'], r['position'])
        per_block_counts[r['block']][r['expert']] += 1
        per_block_token_sets[r['block']].setdefault(key, set()).add(r['expert'])

    total_selections = len(timeline_records)
    distinct_pairs = len(pair_counts)
    per_block = {}
    top_marks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    aggregate_top = {n: 0 for n in top_marks}
    aggregate_reuse = 0
    for block in sorted(per_block_counts):
        counts = per_block_counts[block]
        block_total = sum(counts.values())
        ordered = counts.most_common()
        top_frac = {}
        for n in top_marks:
            got = sum(c for _, c in ordered[:n])
            frac = got / block_total if block_total else 0.0
            top_frac[str(n)] = frac
            aggregate_top[n] += got
        # Infinite-cache temporal reuse inside this measurement: how often a selected
        # (block, expert) pair has appeared at an earlier measured position.
        seen = set()
        repeated = 0
        block_records = [r for r in timeline_records if r['block'] == block]
        for r in block_records:
            pair = (r['block'], r['expert'])
            if pair in seen:
                repeated += 1
            else:
                seen.add(pair)
        reuse = repeated / block_total if block_total else 0.0
        aggregate_reuse += repeated
        overlaps = []
        keys = sorted(per_block_token_sets[block])
        for a, b in zip(keys, keys[1:]):
            if a[0] != b[0] or a[1] + 1 != b[1]:
                continue
            sa = per_block_token_sets[block][a]
            sb = per_block_token_sets[block][b]
            union = len(sa | sb)
            overlaps.append(len(sa & sb) / union if union else 0.0)
        per_block[str(block)] = {
            'moe_layer': moe_ordinals[block],
            'selections': block_total,
            'distinct_experts': len(counts),
            'top_fraction': top_frac,
            'infinite_cache_reuse_rate': reuse,
            'adjacent_position_mean_jaccard': (sum(overlaps) / len(overlaps)) if overlaps else 0.0,
            'top10': [{'expert': e, 'count': c} for e, c in ordered[:10]],
        }

    for n in top_marks:
        aggregate_top[n] = aggregate_top[n] / total_selections if total_selections else 0.0
    aggregate_reuse_rate = aggregate_reuse / total_selections if total_selections else 0.0

    # Same numeric expert id reused in different blocks.  This is not byte reuse (the
    # blobs differ), but it answers whether one cross-block placement scheme could help.
    id_blocks = defaultdict(set)
    for r in timeline_records:
        id_blocks[r['expert']].add(r['block'])
    cross_block_histogram = Counter(len(v) for v in id_blocks.values())

    lru_rows = []
    for slots in [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512]:
        lru_rows.append(simulate_lru(timeline_records, len(moe_blocks), 512, slots))

    raw = {
        'measurement': 'nemochonk routed expert popularity',
        'created_unix': time.time(),
        'elapsed_seconds': time.time() - t0,
        'tokens_per_sequence_cap': args.tokens_per_sequence,
        'total_positions': total_positions,
        'total_selections': total_selections,
        'moe_blocks': moe_blocks,
        'selections_per_position': len(moe_blocks) * 10,
        'distinct_block_expert_pairs': distinct_pairs,
        'sequences': sequence_meta,
        'tokenizer_warning': tokenizer_warning,
        'aggregate': {
            'static_top_fraction': {str(n): aggregate_top[n] for n in top_marks},
            'infinite_cache_reuse_rate': aggregate_reuse_rate,
            'same_expert_id_block_count_histogram': {str(k): v for k, v in sorted(cross_block_histogram.items())},
        },
        'per_block': per_block,
        'lru_simulation': lru_rows,
        'records': timeline_records,
    }
    with open(args.out_json, 'w', encoding='utf-8') as f:
        json.dump(raw, f, indent=2)

    lines = []
    lines.append('# NemoChonk routed-expert popularity measurement')
    lines.append('')
    lines.append('Measured with `tools/measure_expert_popularity.py` on the fp32 torch oracle and real weights.')
    lines.append('The trace is teacher-forced prefill routing over fixed varied prompts; it is evidence for cache sizing, not a full generated-decode workload model.')
    lines.append('')
    lines.append('## Measurement')
    lines.append('')
    lines.append('| sequences | positions | MoE blocks | selections | distinct (block, expert) pairs | elapsed |')
    lines.append('|---:|---:|---:|---:|---:|---:|')
    lines.append('| ' + str(len(sequences)) + ' | ' + str(total_positions) + ' | ' + str(len(moe_blocks)) + ' | ' +
                 str(total_selections) + ' | ' + str(distinct_pairs) + ' | ' + f"{raw['elapsed_seconds']:.1f}" + ' s |')
    lines.append('')
    if tokenizer_warning:
        lines.append('**Tokenizer warning:** the tekken tokenizer was unavailable, so fixed fallback token ids were used: `' + tokenizer_warning + '`')
        lines.append('')
    lines.append('## Static popularity: fraction of all selections covered by each block\'s hottest N experts')
    lines.append('')
    lines.append('| N experts per block | equivalent total slots | selection coverage |')
    lines.append('|---:|---:|---:|')
    for n in top_marks:
        lines.append('| ' + str(n) + ' | ' + str(n * len(moe_blocks)) + ' | ' + pct(aggregate_top[n]) + ' |')
    lines.append('')
    lines.append('Infinite-cache temporal reuse inside the measured traces: **' + pct(aggregate_reuse_rate) +
                 '** of selections name a (block, expert) pair already seen earlier.')
    lines.append('')
    lines.append('## Independent per-layer LRU simulation')
    lines.append('')
    lines.append('| slots per MoE block | total slots | hit rate | slowest block | fastest block |')
    lines.append('|---:|---:|---:|---:|---:|')
    for row in lru_rows:
        lines.append('| ' + str(row['per_layer_slots']) + ' | ' + str(row['total_slots']) + ' | ' + pct(row['hit_rate']) +
                     ' | ' + pct(row['min_block_hit_rate']) + ' | ' + pct(row['max_block_hit_rate']) + ' |')
    lines.append('')
    lines.append('## Per-block concentration')
    lines.append('')
    lines.append('| engine block | distinct/512 experts | top-16 coverage | top-32 coverage | top-64 coverage | infinite-cache reuse | adjacent-position Jaccard |')
    lines.append('|---:|---:|---:|---:|---:|---:|---:|')
    for block in sorted(per_block, key=lambda x: int(x)):
        row = per_block[block]
        lines.append('| ' + block + ' | ' + str(row['distinct_experts']) + ' | ' + pct(row['top_fraction']['16']) +
                     ' | ' + pct(row['top_fraction']['32']) + ' | ' + pct(row['top_fraction']['64']) +
                     ' | ' + pct(row['infinite_cache_reuse_rate']) + ' | ' + pct(row['adjacent_position_mean_jaccard']) + ' |')
    lines.append('')
    lines.append('Raw per-selection records and per-block top experts are in `expert-popularity-raw.json`.')
    lines.append('')
    lines.append('## Interpretation cautions')
    lines.append('')
    lines.append('- This is a small fixed panel. It measures concentration and temporal reuse, not universal routing truth.')
    lines.append('- Prefill routing is exact oracle routing, but generated decode continuations may shift the distribution.')
    lines.append('- Expert ids are not interchangeable across engine blocks: cache keys must remain `(block, expert)`.')
    lines.append('- The LRU simulation starts cold. A real run with a long prompt pays the same cold-fill cost before decode benefits.')

    with open(args.out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print('wrote ' + args.out_json, flush=True)
    print('wrote ' + args.out_md, flush=True)


if __name__ == '__main__':
    main()
