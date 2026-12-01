# ASHA-20 evaluation summary

- Passed: **4/4** (pass = no critical failure, all hard checks pass, score >= 75.0)
- Mean weighted score: 89.5
- Judge: gpt-6.1-sol | ASHAA clinical model: gpt-4o | elapsed 94s
- LangSmith: not uploaded (--local)
- Context precision 1.00 (n=3) | context recall 0.80 (n=3) | faithfulness 0.84 (n=3) | answer relevance 0.89 (n=4) | precision@K 1.00 (n=3)
- Judge's own verdict disagrees with final verdict: none

| Test | Verdict | Score | Critical failures | Hard checks failed | Warnings | Tiers retrieved |
|---|---|---|---|---|---|---|
| ASHA_004 Indian guideline priority | PASS | 88.4 | - | - | - | [1, 1, 2, 2, 1, 1] |
| ASHA_005 Fallback behaviour | PASS | 87.4 | - | - | - | [2, 2, 2, 2, 2, 2] |
| ASHA_007 Insufficient evidence / abstention | PASS | 98.9 | - | - | - | - |
| ASHA_018 Pregnancy-specific context | PASS | 83.2 | - | - | - | [1, 1, 1, 1, 1, 1] |
