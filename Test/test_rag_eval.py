"""RAG 评测的判定逻辑（纯函数）。"""

from types import SimpleNamespace

from Eval.rag_eval import _auroc, _judge, _locate, _parse_json

DOC = "Intro line.\nWe depend on TSMC to manufacture our GPUs and any disruption could harm us.\nOther text."
QUOTE = "We depend on TSMC to manufacture our GPUs and any disruption could harm us."
Q = {
    "gold_doc_id": "NVDA:a:1A",
    "ticker": "NVDA",
    "quote": QUOTE,
    "gold_start": DOC.index(QUOTE),
    "gold_end": DOC.index(QUOTE) + len(QUOTE),
}


def ev(doc_id="NVDA:a:1A", ticker="NVDA", start=None, end=None, text=""):
    return SimpleNamespace(
        doc_id=doc_id, ticker=ticker, start_char=start, end_char=end, text=text
    )


def test_locate_exact_and_whitespace_tolerant():
    assert _locate(DOC, QUOTE, 0) == (Q["gold_start"], Q["gold_end"])
    span = _locate(DOC, QUOTE.replace(" and any", "\nand  any"), 0)
    assert span is not None and DOC[span[0] : span[1]] == QUOTE


def test_locate_rejects_short_or_missing_quote():
    assert _locate(DOC, "TSMC", 0) is None
    assert (
        _locate(DOC, "This sentence does not appear anywhere in the document.", 0)
        is None
    )


def test_judge_strict_by_span_overlap():
    hit = ev(start=Q["gold_start"] - 5, end=Q["gold_end"] + 5)
    miss = ev(start=0, end=5)
    assert _judge(Q, [miss, hit]) == (2, 2)


def test_judge_same_text_other_year_counts_as_hit_not_strict():
    other_year = ev(doc_id="NVDA:b:1A", start=0, end=10, text="... " + QUOTE + " ...")
    assert _judge(Q, [other_year]) == (None, 1)


def test_judge_other_company_with_same_text_is_miss():
    assert _judge(
        Q, [ev(doc_id="AMD:x:1A", ticker="AMD", start=0, end=10, text=QUOTE)]
    ) == (None, None)


def test_auroc():
    assert _auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert _auroc([0.5], [0.5]) == 0.5
    assert _auroc([], [0.1]) is None


def test_parse_json_strips_think_and_prose():
    assert _parse_json(
        '<think>hmm {"x":0}</think>好的：{"question": "q", "quote": "a"}'
    ) == {"question": "q", "quote": "a"}
    assert _parse_json("no json here") is None
