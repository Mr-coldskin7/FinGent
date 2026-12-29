"""财报 RAG 的后端接入：评测报告只读接口 + 引用结果透传到前端协议（不依赖 LLM / 索引）。"""

import json

import pytest
from fastapi.testclient import TestClient

import api_server


@pytest.fixture
def client(tmp_path, monkeypatch):
    root = tmp_path / "rag"
    retrieval = root / "reports" / "20261018_111641"
    answer = root / "answer_reports" / "20261018_120000"
    retrieval.mkdir(parents=True)
    answer.mkdir(parents=True)
    (retrieval / "report.json").write_text(
        json.dumps({"created_at": "2026-10-18T11:16:41", "configs": {}})
    )
    (answer / "report.json").write_text(
        json.dumps({"created_at": "2026-10-18T12:00:00", "summary": {}})
    )
    monkeypatch.setattr(
        api_server,
        "_RAG_REPORT_DIRS",
        {"retrieval": root / "reports", "answer": root / "answer_reports"},
    )
    return TestClient(api_server.app, client=("127.0.0.1", 50000))


def test_list_rag_reports_newest_first(client):
    body = client.get("/api/v1/eval/rag-reports").json()
    assert body["retrieval"][0]["report_id"] == "20261018_111641"
    assert body["answer"][0]["kind"] == "answer"


def test_get_rag_report_returns_full_json(client):
    body = client.get("/api/v1/eval/rag-reports/answer/20261018_120000").json()
    assert body["report"]["created_at"] == "2026-10-18T12:00:00"


@pytest.mark.parametrize(
    "path,status",
    [
        ("/api/v1/eval/rag-reports/answer/not-a-date", 400),  # 非法 id 格式
        ("/api/v1/eval/rag-reports/answer/20261018_999999", 404),  # 不存在
        ("/api/v1/eval/rag-reports/unknown/20261018_120000", 404),  # 未知类型
    ],
)
def test_rag_report_rejects_bad_input(client, path, status):
    assert client.get(path).status_code == status


def test_path_traversal_never_reads_outside_report_dir(client):
    # 编码后的 "/" 在路由层就不匹配，返回 404；关键是绝不能 200
    assert (
        client.get("/api/v1/eval/rag-reports/answer/..%2F..%2Fsecret").status_code
        != 200
    )


def test_chat_response_exposes_single_agent_citations():
    from api_server import _build_chat_response

    cit = {
        "valid": ["E1"],
        "invalid": [],
        "retrieved": ["E1"],
        "cited": ["E1"],
        "valid_rate": 1.0,
        "evidence": {},
    }
    resp = _build_chat_response(
        {
            "result": "x",
            "agent_results": {
                "morefit": {"vote": "BUY", "citations": cit},
                "technical-nerd": {"vote": "HOLD"},
            },
        },
        "t1",
    )
    assert resp["citations"] == {"morefit": cit}


def test_chat_response_without_citations_has_no_key():
    from api_server import _build_chat_response

    resp = _build_chat_response(
        {"result": "x", "agent_results": {"technical-nerd": {"vote": "HOLD"}}}, "t1"
    )
    assert "citations" not in resp


def test_chat_response_sends_single_agent_vote_as_data():
    from api_server import _build_chat_response

    vote = {
        "symbol": "NVDA",
        "vote": "HOLD",
        "target_position_pct": 0.15,
        "confidence": 0.62,
        "reason": "震荡",
    }
    result = {
        "result": "x",
        "agent_name": "technical-nerd",
        "agent_results": {"technical-nerd": {**vote, "raw_output": "..."}},
    }
    assert _build_chat_response(result, "t1")["decision"] == vote

    result["agent_results"]["technical-nerd"]["error"] = True
    assert "decision" not in _build_chat_response(result, "t1")
