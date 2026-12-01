"""Each retrieved passage tells the model what kind of source it is (no model calls)."""
from src.generation.prompts import ORIGIN_LABELS, SYSTEM_PROMPT, build_messages, format_context
from src.retrieval.retriever import SearchResult


def result(source_id, text="some text"):
    return SearchResult(score=0.6, source_id=source_id, doc_id="d", author="A", site="S", title="T", date="2024",
                        url="http://x", heading=None, text=text)


def test_blocks_carry_an_origin_line_per_tier():
    ctx = format_context([result("icmr"), result("who"), result("medlineplus")])
    assert ctx.count("Origin:") == 3
    assert f"Origin: {ORIGIN_LABELS[1]}" in ctx and f"Origin: {ORIGIN_LABELS[2]}" in ctx and f"Origin: {ORIGIN_LABELS[3]}" in ctx
    assert ctx.index(ORIGIN_LABELS[1]) < ctx.index(ORIGIN_LABELS[2]) < ctx.index(ORIGIN_LABELS[3])    # kept in rank order


def test_unknown_source_is_labelled_other():
    assert "Origin: other source" in format_context([result("not_a_source")])


def test_no_results_still_says_no_info_and_system_prompt_has_the_conflict_rule():
    assert "No relevant info found" in build_messages("q", [])[1].content
    assert "DIFFERENT numbers" in SYSTEM_PROMPT and "never present international guidance as Indian guidance" in SYSTEM_PROMPT
