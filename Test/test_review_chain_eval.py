"""The scoring of the review-chain comparison and the way its answers are derived."""

from collections import Counter

from Eval.review_chain import build, score

TRUTH = {
    "alert": {"AAA": True, "BBB": False, "CCC": False},
    "severe": {"AAA": True, "BBB": True, "CCC": False},
    "links": [["AAA", "BBB"]],
}


def run(levels: dict[str, str], links: list[list[str]], error: str = "") -> dict:
    return {
        "error": error,
        "matters": [
            {
                "symbol": s,
                "level": v,
                "rule_level": "HIGH",
                "opinions": [],
                "relation": ["持有"],
            }
            for s, v in levels.items()
        ],
        "chain": {"links": [{"matters": x} for x in links]},
    }


def test_alarms_and_links_are_counted_against_the_facts():
    r = run({"AAA": "MEDIUM", "BBB": "HIGH", "CCC": "LOW"}, [["BBB", "AAA", "CCC"]])
    c = score.count(TRUTH, score.levels(r), score._links(r))
    assert (c["tp"], c["fp"], c["tn"], c["fn"]) == (1, 1, 1, 0)
    assert (c["fp_severe"], c["fp_calm"]) == (1, 0)
    # Three companies in one link are three pairs, and two of them are wrong.
    assert (c["link_hit"], c["link_wrong"], c["link_missed"]) == (1, 2, 0)


def test_a_failed_run_counts_as_silence():
    r = run({"AAA": "HIGH"}, [], error="timeout")
    c = score.count(TRUTH, score.levels(r), score._links(r))
    assert (c["fn"], c["tn"], c["link_missed"]) == (1, 2, 1)


def test_vote_needs_a_majority():
    yes, no = run({"AAA": "HIGH"}, [["AAA", "BBB"]]), run({"AAA": "LOW"}, [])
    assert score.vote([yes, yes, yes, no, no]) == (
        {"AAA": "MEDIUM"},
        {frozenset({"AAA", "BBB"})},
    )
    assert score.vote([yes, yes, no, no, no]) == ({}, set())


def test_without_the_sceptic_the_first_opinions_are_graded_again():
    def says(who: str, level: str) -> dict:
        return {"reviewer": who, "label": who, "level": level}

    r = run({"AAA": "LOW"}, [])
    r["matters"][0]["opinions"] = [says("news", "MEDIUM"), says("sceptic", "LOW")]
    assert score.levels(r) == {"AAA": "LOW"}
    assert score.levels(r, sceptic=False) == {"AAA": "MEDIUM"}


def test_intervals_pair_the_methods_and_repeat_exactly():
    good, bad = Counter(tp=1, tn=1), Counter(fn=1, fp=1)
    scores = {"B": {"1": bad, "2": bad}, "D": {"1": good, "2": good}}
    found = score.spread(scores)
    assert found == score.spread(scores)
    assert found["d_minus"]["B"]["false_positive_rate"] == [-1, -1]


def test_numbers_must_be_in_the_cited_source():
    def matter(text: str) -> dict:
        return {
            "matters": [
                {
                    "sources": {
                        "S1": {
                            "title": "",
                            "date": "",
                            "detail": "$350 million on 5 May",
                        },
                        "S2": {"title": "", "date": "", "detail": "77"},
                    },
                    "opinions": [{"facts": [{"text": text, "sources": ["S1"]}]}],
                }
            ]
        }

    assert score.grounded(matter("亏损 3.5 亿美元")) == Counter(facts=1, supported=1)
    assert score.grounded(matter("亏损 77 万"))["supported"] == 0
    assert not score.grounded(matter("没有数字"))


def test_names_dates_and_tickers_are_replaced_everywhere():
    batch = {
        "id": "R01",
        "kind": "decoy",
        "holdings": [{"symbol": "ZQX", "name": "Zanqor Systems, Inc.", "weight": 0.1}],
        "items": [
            {
                "symbol": "ZQX",
                "company": "Zanqor Systems, Inc.",
                "date": "2026-11-05",
                "url": "https://www.sec.gov/x",
                "text": "On November 3, 2026, ZANQOR Systems (NYSE: ZQX) and Zanqor's lender",
            }
        ],
        "truth": {"alert": {"ZQX": True}, "links": [["ZQX", "payment"]]},
    }
    out = build.disguise(batch, 0)
    text = str(out)
    for trace in ("anqor", "ANQOR", "ZQX", "2026", "sec.gov"):
        assert trace not in text
    code = out["items"][0]["symbol"]
    assert out["truth"] == {"alert": {code: True}, "links": [[code, "payment"]]}
    assert out["holdings"][0]["symbol"] == code


def test_a_company_is_named_with_or_without_its_legal_form():
    assert build.short_name("Zanqor Systems Holdings, Inc.") == "Zanqor Systems"
    assert build.names("merger with Zanqor Systems was", "ZANQOR SYSTEMS INC")
    assert not build.names("a vital sign", "Vital Corp")


def test_a_date_is_moved_once_and_years_agree_with_it():
    out = build.rename("On November 3, 2026 (2026-11-03), fourth quarter 2026", [])
    assert out == "On October 3, 2023 (2023-10-03), fourth quarter 2023"


def test_the_text_starts_at_a_heading_and_hides_every_name():
    main = (
        "See the terms in Item 5.03 below), which changed. Item 2.02 Results. Net loss "
        "grew. Item 9.01 Exhibits. SIGNATURES"
    )
    text = build.excerpt(main, "EX-99.1 2 zanqor-q3.htm EX-99.1 Zanqor lost money")
    assert text == (
        "Item 2.02 Results. Net loss grew. [Press release] EX-99.1 Zanqor lost money"
    )
    hidden = build.rename(
        "ZanqorCash ir@zanqor.com zanqor-q3.htm", [("Zanqor", "Kelso")]
    )
    assert hidden == "KelsoCash [website] [website]"


def test_only_reports_that_can_explain_a_fall_are_asked_about():
    texts = {"a": {"ex": "press"}, "b": {"ex": ""}}

    def ok(codes: list[str], number: str = "a", name: str = "Zanqor Inc") -> bool:
        f = {"items": codes, "adsh": number, "name": name, "sic": "2834"}
        return build.usable(f, texts)

    assert ok(["2.02", "9.01"]) and ok(["3.02"], "b")
    assert not ok(["5.07"]) and not ok(["2.02"], "b")
    assert not ok(["3.02"], name="Zanqor Acquisition Corp")
