"""Tests for the LangGraph-based reflection loop in FDASafetyLensAgent.

Validates:
1. The agent actually uses self.graph.invoke() (not the manual chain).
2. When openFDA returns 0 results, the graph routes to query_rewrite,
   re-builds the query, and re-fetches.
3. The MAX_FETCH_ATTEMPTS bound is respected (no infinite loop).
4. Successful retry is reflected in the final timeline as warning(0)+success.
"""

from __future__ import annotations

from urllib.parse import urlparse

from app.agent.graph import FDASafetyLensAgent
from app.services.report_writer import DRUG_NOTICE, RECALL_NOTICE


class FakeResponse:
    status_code = 200
    text = "{}"

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


# Real-looking drug-event payload used after retry succeeds.
NONEMPTY_DRUG_EVENT = {
    "meta": {"results": {"total": 2}},
    "results": [
        {
            "safetyreportid": "R1",
            "receivedate": "20240115",
            "serious": "1",
            "patient": {
                "reaction": [{"reactionmeddrapt": "HEADACHE"}],
                "drug": [{"medicinalproduct": "IBUPROFEN", "openfda": {"generic_name": ["IBUPROFEN"]}}],
            },
        },
        {
            "safetyreportid": "R2",
            "receivedate": "20240220",
            "serious": "2",
            "patient": {
                "reaction": [{"reactionmeddrapt": "NAUSEA"}],
                "drug": [{"medicinalproduct": "IBUPROFEN"}],
            },
        },
    ],
}

EMPTY_DRUG_EVENT = {"meta": {"results": {"total": 0}}, "results": []}


class FakeAgentLLM:
    """Minimal LLM stub that satisfies the graph's three LLM-driven steps."""

    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, prompt):
        text = str(prompt).lower()

        class Response:
            def __init__(self, content):
                self.content = content

        if "classify this fda public safety query" in text:
            return Response('{"mode":"drug","confidence":0.98,"reasons":["LLM classified drug event"]}')
        if "build one openfda api search query" in text:
            return Response(
                '{"endpoint":"/drug/event.json","search":"patient.drug.medicinalproduct:ibuprofen","mode":"drug","label":"ibuprofen"}'
            )
        return Response(
            "# 公共安全数据简报\n"
            "## 数据局限性\n- 基于 openFDA 公开数据。\n"
            "## 安全提示\n"
            f"{DRUG_NOTICE}\n{RECALL_NOTICE}"
        )


def _make_stateful_openfda(zero_count: int = 1):
    """Mock openFDA that returns 0 results for the first `zero_count` /drug/event.json
    search calls, then real data thereafter. count endpoints always return data.
    """
    state = {"search_calls": 0}

    def _get(url, params=None, timeout=20):
        params = params or {}
        path = urlparse(url).path
        if "count" in params:
            return FakeResponse({"meta": {"results": {"total": 1}}, "results": [{"term": "HEADACHE", "count": 1}]})
        if path == "/drug/event.json":
            state["search_calls"] += 1
            if state["search_calls"] <= zero_count:
                return FakeResponse(EMPTY_DRUG_EVENT)
            return FakeResponse(NONEMPTY_DRUG_EVENT)
        return FakeResponse({"meta": {"results": {"total": 0}}, "results": []})

    return _get, state


def test_reflection_recovers_from_zero_results(monkeypatch, tmp_path):
    """First call returns 0 → reflection rewrites query → second call succeeds."""
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    fake_get, mock_state = _make_stateful_openfda(zero_count=1)
    monkeypatch.setattr("app.services.openfda.requests.get", fake_get)
    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", FakeAgentLLM)
    monkeypatch.setattr("app.services.news_search.NewsSearchTool.search", lambda *a, **k: ([], None, None))
    monkeypatch.setattr("app.services.web_search.DuckDuckGoSearchTool.search", lambda *a, **k: [])
    monkeypatch.setattr("app.services.pubmed.PubMedSearchTool.search", lambda *a, **k: [])

    agent = FDASafetyLensAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts")
    result = agent.run({
        "query": "ibuprofen",
        "mode": "drug",
        "device_submode": "auto",
        "limit": 30,
        "language": "zh-CN",
        "target_persona": "clinical_hcp",
        "report_language": "zh-CN",
    })

    # Sanity: returned a real Pydantic SafetyBriefResult, not an error dict.
    if isinstance(result, dict):
        raise AssertionError(f"got error result: {result}")
    # The mock should have been called at least twice on /drug/event.json (initial + retry).
    assert mock_state["search_calls"] >= 2, f"expected reflection to trigger retry; saw {mock_state['search_calls']} search calls"

    timeline = result.timeline
    steps = [t.step for t in timeline]
    assert "QueryRewriteAgent" in steps, "reflection node did not run"

    rewrite_events = [t for t in timeline if t.step == "QueryRewriteAgent"]
    assert any(e.status == "success" for e in rewrite_events), "rewrite never reported success"

    fetch_events = [t for t in timeline if t.step == "调用 openFDA API"]
    assert any(e.status == "warning" for e in fetch_events), "missing warning event for zero-result fetch"
    assert any(e.status == "success" for e in fetch_events), "missing success event after retry"

    # Final result has data from the retry payload.
    assert result.query_summary.returned_records == 2


def test_reflection_bounded_by_max_attempts(monkeypatch, tmp_path):
    """If openFDA always returns 0, agent must NOT loop forever; finishes gracefully."""
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    fake_get, mock_state = _make_stateful_openfda(zero_count=999)  # always zero
    monkeypatch.setattr("app.services.openfda.requests.get", fake_get)
    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", FakeAgentLLM)
    monkeypatch.setattr("app.services.news_search.NewsSearchTool.search", lambda *a, **k: ([], None, None))
    monkeypatch.setattr("app.services.web_search.DuckDuckGoSearchTool.search", lambda *a, **k: [])
    monkeypatch.setattr("app.services.pubmed.PubMedSearchTool.search", lambda *a, **k: [])

    agent = FDASafetyLensAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts")
    result = agent.run({
        "query": "ibuprofen",
        "mode": "drug",
        "device_submode": "auto",
        "limit": 30,
        "language": "zh-CN",
        "target_persona": "clinical_hcp",
        "report_language": "zh-CN",
    })

    # Must terminate. Should have called openFDA at most MAX_FETCH_ATTEMPTS times.
    assert mock_state["search_calls"] <= agent.MAX_FETCH_ATTEMPTS, (
        f"expected <= {agent.MAX_FETCH_ATTEMPTS} fetch attempts, got {mock_state['search_calls']}"
    )
    # And it must equal MAX (we used up all reflections).
    assert mock_state["search_calls"] == agent.MAX_FETCH_ATTEMPTS

    # Result should still finalize without raising.
    if isinstance(result, dict):
        raise AssertionError(f"got error result: {result}")
    assert result.query_summary.returned_records == 0


def test_happy_path_still_works(monkeypatch, tmp_path):
    """Sanity: when openFDA returns data on first try, no reflection event appears."""
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    fake_get, mock_state = _make_stateful_openfda(zero_count=0)
    monkeypatch.setattr("app.services.openfda.requests.get", fake_get)
    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", FakeAgentLLM)
    monkeypatch.setattr("app.services.news_search.NewsSearchTool.search", lambda *a, **k: ([], None, None))
    monkeypatch.setattr("app.services.web_search.DuckDuckGoSearchTool.search", lambda *a, **k: [])
    monkeypatch.setattr("app.services.pubmed.PubMedSearchTool.search", lambda *a, **k: [])

    agent = FDASafetyLensAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts")
    result = agent.run({
        "query": "ibuprofen",
        "mode": "drug",
        "device_submode": "auto",
        "limit": 30,
        "language": "zh-CN",
        "target_persona": "clinical_hcp",
        "report_language": "zh-CN",
    })

    assert mock_state["search_calls"] == 1, "happy path should call fetch exactly once"
    timeline = result.timeline if not isinstance(result, dict) else result["timeline"]
    steps = [t.step if hasattr(t, "step") else t["step"] for t in timeline]
    assert "QueryRewriteAgent" not in steps, "reflection should NOT trigger on happy path"
