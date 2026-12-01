# Retrieval lab, part 2: gpt-4o reranker and authority prior

87 queries. Candidates: dense top-20. Reranker: gpt-4o (temperature 0). Judge: gpt-6.1-sol (blind to variant/tier). gpt-4o rerank latency per query (20 candidates, 6 parallel workers): 2.1s

| Variant | Precision@6 | Strict P@6 | nDCG@6 | MRR | Hit@6 | chunks | irrelevant/query | tier-1 share of chunks |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.703 | 0.476 | 0.608 | 0.857 | 0.897 | 5.9 | 1.77 | 58% |
| dense | 0.824 | 0.603 | 0.769 | 0.952 | 0.908 | 6.0 | 1.06 | 32% |
| rerank_hybrid (luna) | 0.941 | 0.787 | 0.954 | 0.989 | 0.943 | 6.0 | 0.36 | 33% |
| rerank_tiered (luna) | 0.920 | 0.870 | 0.812 | 0.920 | 0.908 | 4.6 | 0.01 | 38% |
| r4o | 0.912 | 0.753 | 0.914 | 0.989 | 0.931 | 6.0 | 0.53 | 32% |
| r4o_prior_0.5 | 0.902 | 0.757 | 0.900 | 0.977 | 0.931 | 6.0 | 0.59 | 37% |
| r4o_prior_1 | 0.902 | 0.757 | 0.900 | 0.977 | 0.931 | 6.0 | 0.59 | 37% |
| r4o_prior_2 | 0.902 | 0.747 | 0.895 | 0.977 | 0.931 | 6.0 | 0.59 | 39% |
| r4o_gate_prior_1 | 0.954 | 0.797 | 0.867 | 0.966 | 0.920 | 5.1 | 0.07 | 33% |

## Paired difference vs baseline (nDCG@6, 95% bootstrap CI)

| Variant | d nDCG@6 | d Precision@6 |
|---|---|---|
| dense | +0.161 [+0.115, +0.213] | +0.121 [+0.080, +0.167] |
| rerank_hybrid (luna) | +0.346 [+0.295, +0.404] | +0.238 [+0.190, +0.289] |
| rerank_tiered (luna) | +0.204 [+0.141, +0.269] | +0.216 [+0.157, +0.280] |
| r4o | +0.305 [+0.261, +0.359] | +0.209 [+0.163, +0.261] |
| r4o_prior_0.5 | +0.292 [+0.242, +0.348] | +0.199 [+0.153, +0.251] |
| r4o_prior_1 | +0.292 [+0.242, +0.348] | +0.199 [+0.153, +0.251] |
| r4o_prior_2 | +0.287 [+0.237, +0.344] | +0.199 [+0.153, +0.251] |
| r4o_gate_prior_1 | +0.258 [+0.200, +0.322] | +0.251 [+0.189, +0.314] |
