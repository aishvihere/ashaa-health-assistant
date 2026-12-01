"""The ASHA-20 ranking check understands reranked retrieval (no model calls)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation" / "asha20"))

from validators import ranking_check  # noqa: E402

BONUS = {1: 1.0, 2: 0.5}


def m(tier, score, injected=False):
    return {"tier": tier, "rerank_score": score, "injected_by_harness": injected}


def test_reranked_order_may_mix_tiers():
    ok, _ = ranking_check([m(1, 9.0), m(2, 9.0), m(1, 7.5), m(2, 7.0), m(3, 7.0)], BONUS, 4.0)   # 10, 9.5, 8.5, 7.5, 7
    assert ok


def test_out_of_order_scores_fail():
    ok, detail = ranking_check([m(3, 9.0), m(1, 6.0)], BONUS, 4.0)                              # 9 then 7
    assert ok
    ok, detail = ranking_check([m(3, 6.0), m(1, 9.0)], BONUS, 4.0)                              # 6 then 10
    assert not ok and "rank values" in detail


def test_a_chunk_below_the_gate_fails_even_if_ordered():
    ok, detail = ranking_check([m(1, 8.0), m(2, 3.0)], BONUS, 4.0)
    assert not ok and "gate" in detail


def test_without_rerank_scores_the_old_tier_rule_applies():
    assert ranking_check([m(1, None), m(2, None), m(2, None)], BONUS, 4.0)[0]
    assert not ranking_check([m(1, None), m(2, None), m(1, None)], BONUS, 4.0)[0]


def test_harness_injected_chunks_are_ignored():
    ok, _ = ranking_check([m(1, 9.0), m(3, None, injected=True), m(2, 8.0)], BONUS, 4.0)
    assert ok
