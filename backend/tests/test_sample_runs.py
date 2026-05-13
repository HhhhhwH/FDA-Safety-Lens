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


def fake_openfda_get(url, params=None, timeout=20):
    params = params or {}
    if "count" in params:
        return FakeResponse({"meta": {"results": {"total": 2}}, "results": [{"term": "Mock", "count": 2}]})
    path = urlparse(url).path
    if path == "/drug/event.json":
        return FakeResponse(
            {
                "meta": {"results": {"total": 2}},
                "results": [
                    {
                        "safetyreportid": "D1",
                        "receivedate": "20240115",
                        "serious": "1",
                        "patient": {
                            "patientsex": "2",
                            "patientonsetage": "45",
                            "reaction": [{"reactionmeddrapt": "HEADACHE"}, {"reactionmeddrapt": "NAUSEA"}],
                            "drug": [
                                {
                                    "medicinalproduct": "IBUPROFEN",
                                    "openfda": {"generic_name": ["IBUPROFEN"], "brand_name": ["ADVIL"]},
                                }
                            ],
                        },
                    },
                    {
                        "safetyreportid": "D2",
                        "receivedate": "20240220",
                        "serious": "2",
                        "patient": {
                            "reaction": [{"reactionmeddrapt": "HEADACHE"}],
                            "drug": [{"medicinalproduct": "IBUPROFEN"}],
                        },
                    },
                ],
            }
        )
    if path == "/food/enforcement.json":
        return FakeResponse(
            {
                "meta": {"results": {"total": 2}},
                "results": [
                    {
                        "recall_number": "F-1",
                        "report_date": "20240110",
                        "recalling_firm": "Mock Foods",
                        "product_description": "Peanut butter",
                        "reason_for_recall": "Potential salmonella contamination",
                        "classification": "Class I",
                        "status": "Ongoing",
                        "state": "CA",
                        "country": "United States",
                    },
                    {
                        "recall_number": "F-2",
                        "report_date": "20240212",
                        "recalling_firm": "Mock Foods",
                        "product_description": "Peanut butter spread",
                        "reason_for_recall": "Undeclared allergen",
                        "classification": "Class II",
                        "status": "Completed",
                    },
                ],
            }
        )
    if path == "/device/event.json":
        return FakeResponse(
            {
                "meta": {"results": {"total": 2}},
                "results": [
                    {
                        "mdr_report_key": "M1",
                        "date_received": "20240122",
                        "event_type": "Injury",
                        "device": [
                            {
                                "generic_name": "Insulin pump",
                                "manufacturer_d_name": "Mock Devices",
                                "device_report_product_code": "LZG",
                            }
                        ],
                        "mdr_text": [{"text": "Pump alarm and delivery interruption reported."}],
                    },
                    {
                        "mdr_report_key": "M2",
                        "date_received": "20240223",
                        "event_type": "Malfunction",
                        "device": [{"generic_name": "Insulin pump", "manufacturer_d_name": "Mock Devices"}],
                    },
                ],
            }
        )
    if path == "/device/enforcement.json":
        return FakeResponse(
            {
                "meta": {"results": {"total": 1}},
                "results": [
                    {
                        "recall_number": "Z-1",
                        "report_date": "20240301",
                        "recalling_firm": "Mock Cardiac",
                        "product_description": "Pacemaker",
                        "reason_for_recall": "Software configuration issue",
                        "classification": "Class II",
                        "status": "Ongoing",
                    }
                ],
            }
        )
    return FakeResponse({"meta": {"results": {"total": 0}}, "results": []})


class FakeAgentLLM:
    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, prompt):
        text = str(prompt).lower()

        class Response:
            def __init__(self, content):
                self.content = content

        if "classify this fda public safety query" in text:
            if "peanut butter" in text:
                return Response('{"mode":"food","confidence":0.98,"reasons":["LLM classified food recall"]}')
            if "insulin pump" in text:
                return Response('{"mode":"device_event","confidence":0.98,"reasons":["LLM classified device event"]}')
            if "pacemaker" in text:
                return Response('{"mode":"device_recall","confidence":0.98,"reasons":["LLM classified device recall"]}')
            return Response('{"mode":"drug","confidence":0.98,"reasons":["LLM classified drug event"]}')
        if "build one openfda api search query" in text:
            if '"mode": "food"' in text:
                return Response('{"endpoint":"/food/enforcement.json","search":"product_description:\\"peanut butter\\"","mode":"food","label":"peanut butter"}')
            if '"mode": "device_event"' in text:
                return Response('{"endpoint":"/device/event.json","search":"device.generic_name:\\"insulin pump\\"","mode":"device_event","label":"insulin pump"}')
            if '"mode": "device_recall"' in text:
                return Response('{"endpoint":"/device/enforcement.json","search":"product_description:pacemaker","mode":"device_recall","label":"pacemaker"}')
            return Response('{"endpoint":"/drug/event.json","search":"patient.drug.medicinalproduct:ibuprofen","mode":"drug","label":"ibuprofen"}')
        return Response(
            "# 公共安全数据简报\n"
            "## 数据局限性\n"
            "- 基于 openFDA 公开数据。\n"
            "## 安全提示\n"
            f"{DRUG_NOTICE}\n{RECALL_NOTICE}"
        )


def test_sample_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setattr("app.services.openfda.requests.get", fake_openfda_get)
    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", FakeAgentLLM)
    agent = FDASafetyLensAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts")
    samples = [
        ("drug", "ibuprofen adverse events"),
        ("food", "peanut butter recall"),
        ("device_event", "insulin pump device events"),
        ("device_recall", "pacemaker recall"),
    ]
    for expected_mode, query in samples:
        result = agent.run(
            {
                "query": query,
                "mode": "auto",
                "device_submode": "auto",
                "limit": 5,
                "date_start": None,
                "date_end": None,
                "language": "zh-CN",
            }
        )
        assert not isinstance(result, dict)
        assert result.query_summary.mode == expected_mode
        assert result.query_summary.returned_records >= 1
        assert len(result.charts) == 3
        assert result.safety_notice
        assert "数据局限性" in result.report_markdown


def test_standard_brief_falls_back_without_llm(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("app.services.openfda.requests.get", fake_openfda_get)
    monkeypatch.setattr("app.services.news_search.NewsSearchTool.search", lambda *a, **k: ([], None, None))
    monkeypatch.setattr("app.services.web_search.DuckDuckGoSearchTool.search", lambda *a, **k: [])
    monkeypatch.setattr("app.services.pubmed.PubMedSearchTool.search", lambda *a, **k: [])

    agent = FDASafetyLensAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts")
    result = agent.run(
        {
            "query": "氯雷他定",
            "mode": "auto",
            "device_submode": "auto",
            "limit": 5,
            "date_start": None,
            "date_end": None,
            "language": "zh-CN",
            "target_persona": "clinical_hcp",
            "report_language": "zh-CN",
        }
    )
    assert not isinstance(result, dict)
    assert result.query_summary.mode == "drug"
    assert result.query_summary.returned_records >= 1
    assert "loratadine" in result.query_summary.search_query.lower()
    assert "数据局限性" in result.report_markdown
    assert "非医疗建议提示" in result.report_markdown


def test_report_writer_append_required_sections_uses_non_medical_heading(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from app.services.report_writer import ReportWriterAgent, DRUG_NOTICE

    writer = ReportWriterAgent()
    repaired = writer._append_required_sections(
        "# 中文报告\n\n## 数据局限性\n已有局限。\n",
        DRUG_NOTICE,
        aggregate=False,
        report_language="zh-CN",
    )
    assert "## 非医疗建议提示" in repaired
