# Retrieval lab results

Queries judged: 87 (answerable: 87, no relevant chunk in any pool: 0). Relevance: gpt-6.1-sol grades 0/1/2 on a pooled set, blind to variant/source/tier.

## Quality on answerable queries (top 6)

| Variant | Precision@6 | Strict P@6 (grade 2) | nDCG@6 | MRR | Hit@6 (any grade 2) | avg chunks returned | Tier-1 chunks that were irrelevant | Latency (s) |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.703 | 0.476 | 0.609 | 0.857 | 0.897 | 5.9 | 1.15 of 3.43 | 0.81 |
| dense | 0.824 | 0.603 | 0.769 | 0.952 | 0.908 | 6.0 | 0.49 of 1.92 | 0.36 |
| bm25 | 0.690 | 0.412 | 0.559 | 0.809 | 0.793 | 6.0 | 0.68 of 1.80 | 0.41 |
| hybrid | 0.785 | 0.540 | 0.702 | 0.918 | 0.897 | 6.0 | 0.47 of 1.77 | 0.43 |
| rerank_dense | 0.941 | 0.799 | 0.961 | 1.000 | 0.931 | 6.0 | 0.20 of 2.08 | 5.20 |
| rerank_hybrid | 0.941 | 0.787 | 0.955 | 0.989 | 0.943 | 6.0 | 0.20 of 1.98 | 5.19 |
| rerank_tiered | 0.920 | 0.870 | 0.812 | 0.920 | 0.908 | 4.6 | 0.00 of 1.72 | 5.19 |

## Paired difference vs baseline (answerable queries; mean [95% bootstrap CI])

| Variant | d Precision@6 | d nDCG@6 | d MRR | d Hit@6 |
|---|---|---|---|---|
| dense | +0.121 [+0.080, +0.167] * | +0.160 [+0.115, +0.212] * | +0.095 [+0.045, +0.153] * | +0.011 [-0.034, +0.069] |
| bm25 | -0.013 [-0.086, +0.061] | -0.050 [-0.124, +0.030] | -0.048 [-0.124, +0.032] | -0.103 [-0.184, -0.034] * |
| hybrid | +0.082 [+0.029, +0.140] * | +0.093 [+0.039, +0.156] * | +0.061 [+0.002, +0.125] * | +0.000 [-0.057, +0.057] |
| rerank_dense | +0.238 [+0.193, +0.287] * | +0.352 [+0.303, +0.408] * | +0.143 [+0.087, +0.207] * | +0.034 [+0.000, +0.080] |
| rerank_hybrid | +0.238 [+0.190, +0.289] * | +0.346 [+0.295, +0.404] * | +0.131 [+0.078, +0.195] * | +0.046 [+0.011, +0.092] * |
| rerank_tiered | +0.216 [+0.157, +0.280] * | +0.203 [+0.140, +0.269] * | +0.062 [-0.004, +0.133] | +0.011 [-0.034, +0.069] |

(* = interval excludes zero)

## By query group (nDCG@6 / Precision@6)

| Variant | A: eval questions | B: 48 audit topics | C: natural questions |
|---|---|---|---|
| baseline | 0.588 / 0.688 (n=16) | 0.614 / 0.719 (n=51) | 0.612 / 0.675 (n=20) |
| dense | 0.717 / 0.760 (n=16) | 0.804 / 0.863 (n=51) | 0.722 / 0.775 (n=20) |
| bm25 | 0.458 / 0.573 (n=16) | 0.651 / 0.775 (n=51) | 0.404 / 0.567 (n=20) |
| hybrid | 0.659 / 0.740 (n=16) | 0.758 / 0.837 (n=51) | 0.594 / 0.692 (n=20) |
| rerank_dense | 0.986 / 0.875 (n=16) | 0.953 / 0.958 (n=51) | 0.959 / 0.950 (n=20) |
| rerank_hybrid | 0.959 / 0.854 (n=16) | 0.963 / 0.961 (n=51) | 0.932 / 0.958 (n=20) |
| rerank_tiered | 0.768 / 0.875 (n=16) | 0.835 / 0.941 (n=51) | 0.788 / 0.900 (n=20) |

## Queries with no relevant chunk in any pool (abstention): irrelevant chunks returned on average

| Variant |  | mean |
|---|---|
| baseline |  | 0.0 |
| dense |  | 0.0 |
| bm25 |  | 0.0 |
| hybrid |  | 0.0 |
| rerank_dense |  | 0.0 |
| rerank_hybrid |  | 0.0 |
| rerank_tiered |  | 0.0 |

## Per-query wins/losses vs baseline on nDCG@6

| Variant | better | worse | tied |
|---|---|---|---|
| dense | 59 | 11 | 17 |
| bm25 | 42 | 43 | 2 |
| hybrid | 56 | 28 | 3 |
| rerank_dense | 84 | 0 | 3 |
| rerank_hybrid | 83 | 0 | 4 |
| rerank_tiered | 70 | 11 | 6 |
