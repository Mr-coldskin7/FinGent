"""SEC 10-K 文本清洗与章节抽取（纯函数，不联网）。

覆盖真实 10-K 里遇到过的坑：目录、正文交叉引用、MSFT 首字母 <span> 拆断标题、
页眉页脚、7A 与 8 同时存在、inline XBRL 隐藏头部、\\xa0。
"""

import pytest

pytest.importorskip("bs4")

from RAG.sec_corpus import extract_section, extract_sections, html_to_text  # noqa: E402

FILLER = " ".join(["word"] * 400)  # 超过 MIN_SECTION_WORDS


def _doc(*blocks: str) -> str:
    return "\n".join(blocks)


# ── html_to_text ─────────────────────────────────────────────────────


def test_inline_spans_do_not_split_heading():
    # MSFT 标题："ITEM 1A. RIS" + <span>K FACTORS</span>
    html = "<div><span>ITEM 1A. RIS</span><span style='font-size:8pt'>K FACTORS</span></div>"
    assert html_to_text(html) == "ITEM 1A. RISK FACTORS"


def test_inline_tags_inside_sentence_are_joined():
    html = "<p>Our <b>data center</b> revenue <a href='#'>grew</a> strongly.</p>"
    assert html_to_text(html) == "Our data center revenue grew strongly."


def test_block_elements_become_lines_and_nbsp_normalized():
    html = "<p>Item&nbsp;1A.&nbsp;Risk Factors</p><p>First paragraph.</p>"
    assert html_to_text(html).splitlines() == [
        "Item 1A. Risk Factors",
        "First paragraph.",
    ]


def test_hidden_xbrl_header_and_scripts_removed():
    html = (
        "<div style='display:none'><ix:header>dei:EntityName NVIDIA</ix:header></div>"
        "<script>var x=1;</script><p>Visible.</p>"
    )
    assert html_to_text(html) == "Visible."


@pytest.mark.parametrize(
    "noise",
    [
        "Table of Contents",
        "42",
        "PART I",
        "Item 1A",
        "Item 2, 3, 4",
        "Apple Inc. | 2025 Form 10-K | 17",
    ],
)
def test_page_headers_and_footers_dropped(noise):
    html = f"<p>Real text.</p><p>{noise}</p><p>More text.</p>"
    assert html_to_text(html).splitlines() == ["Real text.", "More text."]


def test_table_cells_separated():
    html = "<table><tr><td>Revenue</td><td>$130,497</td></tr></table>"
    assert html_to_text(html) == "Revenue $130,497"


# ── extract_section ──────────────────────────────────────────────────

TOC = _doc(
    "Item 1. Business 4",
    "Item 1A. Risk Factors 12",
    "Item 1B. Unresolved Staff Comments 30",
    "Item 7. Management's Discussion and Analysis of Financial Condition 35",
    "Item 7A. Quantitative and Qualitative Disclosures About Market Risk 50",
    "Item 8. Financial Statements and Supplementary Data 51",
)


def test_skips_table_of_contents_and_returns_body():
    text = _doc(
        TOC,
        "Item 1A. Risk Factors",
        "RISK-BODY " + FILLER,
        "Item 1B. Unresolved Staff Comments",
        "None.",
    )
    body = extract_section(text, "1A")
    assert body is not None and body.startswith("RISK-BODY")
    assert "Unresolved" not in body and "Item 1A" not in body


def test_cross_reference_line_does_not_move_start_earlier():
    # Item 1 正文里有一行独立的交叉引用（带引号）→ 不能被当成 1A 的开始
    text = _doc(
        TOC,
        "Item 1. Business",
        "BUSINESS-BODY " + FILLER,
        '"Item 1A. Risk Factors"',
        "more business " + FILLER,
        "Item 1A. Risk Factors",
        "RISK-BODY " + FILLER,
        "Item 1B. Unresolved Staff Comments",
    )
    body = extract_section(text, "1A")
    assert body is not None and body.startswith("RISK-BODY")
    assert "BUSINESS-BODY" not in body


def test_item7_stops_at_7a_not_8():
    text = _doc(
        TOC,
        "Item 7. Management\u2019s Discussion and Analysis of Financial Condition and Results of Operations",
        "MDA-BODY " + FILLER,
        "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
        "MARKET-RISK " + FILLER,
        "Item 8. Financial Statements and Supplementary Data",
    )
    body = extract_section(text, "7")
    assert body is not None and body.startswith("MDA-BODY")
    assert "MARKET-RISK" not in body


def test_uppercase_headings_msft_style():
    text = _doc(
        TOC,
        "ITEM 1A. RISK FACTORS",
        "RISK-BODY " + FILLER,
        "ITEM 1B. UNRESOLVED STAFF COMMENTS",
    )
    body = extract_section(text, "1A")
    assert body is not None and body.startswith("RISK-BODY")


def test_heading_split_across_two_lines():
    text = _doc(
        TOC,
        "Item 1A.",
        "Risk Factors",
        "RISK-BODY " + FILLER,
        "Item 1B.",
        "Unresolved Staff Comments",
    )
    body = extract_section(text, "1A")
    assert body is not None and "RISK-BODY" in body


def test_item1a_ends_at_1c_when_1b_absent():
    text = _doc(
        "Item 1A. Risk Factors",
        "RISK-BODY " + FILLER,
        "Item 1C. Cybersecurity",
        "CYBER " + FILLER,
    )
    body = extract_section(text, "1A")
    assert body is not None and "CYBER" not in body


def test_too_short_section_returns_none():
    text = _doc(
        "Item 1A. Risk Factors",
        "only a few words",
        "Item 1B. Unresolved Staff Comments",
    )
    assert extract_section(text, "1A") is None


def test_extract_sections_returns_only_found():
    text = _doc(
        TOC,
        "Item 1A. Risk Factors",
        "RISK-BODY " + FILLER,
        "Item 1B. Unresolved Staff Comments",
    )
    assert set(extract_sections(text)) == {"1A"}
