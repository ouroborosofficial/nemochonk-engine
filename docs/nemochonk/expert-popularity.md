# NemoChonk routed-expert popularity measurement

Measured with `tools/measure_expert_popularity.py` on the fp32 torch oracle and real weights.
The trace is teacher-forced prefill routing over fixed varied prompts; it is evidence for cache sizing, not a full generated-decode workload model.

## Measurement

| sequences | positions | MoE blocks | selections | distinct (block, expert) pairs | elapsed |
|---:|---:|---:|---:|---:|---:|
| 3 | 54 | 28 | 15120 | 5073 | 54.1 s |

## Static popularity: fraction of all selections covered by each block's hottest N experts

| N experts per block | equivalent total slots | selection coverage |
|---:|---:|---:|
| 1 | 28 | 4.19% |
| 2 | 56 | 7.32% |
| 4 | 112 | 12.58% |
| 8 | 224 | 21.02% |
| 16 | 448 | 33.19% |
| 32 | 896 | 49.46% |
| 64 | 1792 | 69.60% |
| 128 | 3584 | 89.71% |
| 256 | 7168 | 99.50% |
| 512 | 14336 | 100.00% |

Infinite-cache temporal reuse inside the measured traces: **66.45%** of selections name a (block, expert) pair already seen earlier.

## Independent per-layer LRU simulation

| slots per MoE block | total slots | hit rate | slowest block | fastest block |
|---:|---:|---:|---:|---:|
| 4 | 112 | 1.32% | 0.19% | 2.96% |
| 8 | 224 | 9.87% | 2.22% | 15.00% |
| 16 | 448 | 36.38% | 7.41% | 57.78% |
| 24 | 672 | 43.70% | 9.81% | 66.85% |
| 32 | 896 | 48.56% | 12.78% | 68.70% |
| 48 | 1344 | 53.51% | 18.33% | 70.93% |
| 64 | 1792 | 57.58% | 25.93% | 76.30% |
| 96 | 2688 | 62.04% | 34.44% | 78.33% |
| 128 | 3584 | 64.18% | 38.52% | 79.26% |
| 192 | 5376 | 65.96% | 42.59% | 79.26% |
| 256 | 7168 | 66.44% | 46.67% | 79.26% |
| 512 | 14336 | 66.45% | 47.04% | 79.26% |

## Per-block concentration

| engine block | distinct/512 experts | top-16 coverage | top-32 coverage | top-64 coverage | infinite-cache reuse | adjacent-position Jaccard |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 285 | 15.19% | 26.48% | 44.26% | 47.22% | 4.76% |
| 4 | 286 | 18.15% | 29.26% | 46.11% | 47.04% | 3.66% |
| 5 | 257 | 25.00% | 35.37% | 52.96% | 52.41% | 8.62% |
| 7 | 238 | 20.19% | 33.70% | 53.33% | 55.93% | 10.95% |
| 8 | 271 | 18.52% | 29.63% | 47.41% | 49.81% | 6.75% |
| 9 | 244 | 20.74% | 33.89% | 52.22% | 54.81% | 10.98% |
| 10 | 187 | 32.22% | 46.30% | 66.67% | 65.37% | 22.79% |
| 12 | 160 | 36.85% | 53.52% | 74.44% | 70.37% | 26.66% |
| 13 | 203 | 25.56% | 42.04% | 64.07% | 62.41% | 18.63% |
| 14 | 146 | 35.93% | 55.74% | 78.52% | 72.96% | 26.43% |
| 15 | 144 | 36.30% | 54.26% | 76.11% | 73.33% | 26.42% |
| 17 | 115 | 45.56% | 65.93% | 86.67% | 78.70% | 34.75% |
| 18 | 136 | 47.59% | 62.96% | 81.85% | 74.81% | 28.99% |
| 19 | 144 | 39.44% | 57.41% | 77.96% | 73.33% | 30.19% |
| 20 | 136 | 49.26% | 66.85% | 83.15% | 74.81% | 31.68% |
| 22 | 112 | 50.37% | 68.70% | 88.15% | 79.26% | 38.64% |
| 23 | 165 | 33.33% | 52.78% | 73.89% | 69.44% | 25.53% |
| 24 | 141 | 37.59% | 57.22% | 79.44% | 73.89% | 31.31% |
| 25 | 179 | 36.67% | 52.41% | 71.85% | 66.85% | 22.86% |
| 27 | 190 | 32.78% | 48.33% | 67.22% | 64.81% | 23.81% |
| 28 | 182 | 32.96% | 49.63% | 69.26% | 66.30% | 20.58% |
| 29 | 135 | 38.15% | 59.44% | 81.30% | 75.00% | 37.05% |
| 30 | 164 | 36.85% | 53.89% | 75.74% | 69.63% | 29.97% |
| 32 | 163 | 37.96% | 54.63% | 74.63% | 69.81% | 29.22% |
| 33 | 164 | 35.93% | 53.52% | 74.26% | 69.63% | 29.45% |
| 34 | 155 | 32.96% | 52.78% | 75.37% | 71.30% | 27.20% |
| 36 | 177 | 32.59% | 47.78% | 68.70% | 67.22% | 26.18% |
| 37 | 194 | 24.63% | 40.37% | 63.33% | 64.07% | 21.00% |

Raw per-selection records and per-block top experts are in `expert-popularity-raw.json`.

## Interpretation cautions

- This is a small fixed panel. It measures concentration and temporal reuse, not universal routing truth.
- Prefill routing is exact oracle routing, but generated decode continuations may shift the distribution.
- Expert ids are not interchangeable across engine blocks: cache keys must remain `(block, expert)`.
- The LRU simulation starts cold. A real run with a long prompt pays the same cold-fill cost before decode benefits.
