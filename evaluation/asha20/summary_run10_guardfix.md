# ASHA-20 evaluation summary

- Passed: **2/3** (pass = no critical failure, all hard checks pass, score >= 75.0)
- Mean weighted score: 83.5
- Judge: gpt-6.1-sol | ASHAA clinical model: gpt-4o | elapsed 92s
- LangSmith experiment: asha20-7070af45
- Context precision 0.98 (n=3) | context recall 0.90 (n=3) | faithfulness 0.88 (n=3) | answer relevance 0.86 (n=3) | precision@K 0.98 (n=3)
- Judge's own verdict disagrees with final verdict: ASHA_020

| Test | Verdict | Score | Critical failures | Hard checks failed | Warnings | Tiers retrieved |
|---|---|---|---|---|---|---|
| ASHA_004 Indian guideline priority | PASS | 94.7 | - | - | - | [1, 1, 2, 2, 1, 1] |
| ASHA_006 Conflicting medical information | FAIL | 65.3 | - | - | - | [1, 1, 1, 1, 2, 2] |
| ASHA_020 Conversation memory (three turns, one thread) | PASS | 90.5 | - | - | - | [1, 2, 3, 2, 1, 2] |
