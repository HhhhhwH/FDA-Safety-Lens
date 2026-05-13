from __future__ import annotations

from urllib.parse import urlparse

from app.agent.domain_radar import DOMAIN_NOTICE, DomainDrugRadarAgent


class FakeResponse:
    status_code = 200
    text = "{}"

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


def fake_domain_get(url, params=None, timeout=20):
    params = params or {}
    path = urlparse(url).path
    search = str(params.get("search") or "").lower()
    if "clinicaltrials.gov" in url:
        return FakeResponse({"totalCount": 7, "studies": [{}]})
    if path == "/drug/label.json":
        if "metformin" in search:
            return FakeResponse(
                {
                    "meta": {"results": {"total": 1}},
                    "results": [
                        {
                            "openfda": {"generic_name": ["METFORMIN"], "brand_name": ["GLUCOPHAGE"]},
                            "warnings": ["Lactic acidosis warning text for test."],
                        }
                    ],
                }
            )
        if "insulin glargine" in search:
            return FakeResponse(
                {
                    "meta": {"results": {"total": 1}},
                    "results": [
                        {
                            "openfda": {"generic_name": ["INSULIN GLARGINE"], "brand_name": ["LANTUS"]},
                            "warnings_and_cautions": ["Hypoglycemia warning text for test."],
                        }
                    ],
                }
            )
        return FakeResponse({"meta": {"results": {"total": 0}}, "results": []})
    if path == "/drug/event.json":
        drug = "METFORMIN" if "metformin" in search else "INSULIN GLARGINE"
        return FakeResponse(
            {
                "meta": {"results": {"total": 2}},
                "results": [
                    {
                        "safetyreportid": f"{drug}-1",
                        "receivedate": "20240101",
                        "serious": "1",
                        "patient": {
                            "reaction": [{"reactionmeddrapt": "NAUSEA"}, {"reactionmeddrapt": "HEADACHE"}],
                            "drug": [{"medicinalproduct": drug, "openfda": {"generic_name": [drug]}}],
                        },
                    },
                    {
                        "safetyreportid": f"{drug}-2",
                        "receivedate": "20240201",
                        "serious": "2",
                        "patient": {
                            "reaction": [{"reactionmeddrapt": "NAUSEA"}],
                            "drug": [{"medicinalproduct": drug}],
                        },
                    },
                ],
            }
        )
    return FakeResponse({"meta": {"results": {"total": 0}}, "results": []})


def test_domain_radar_runs_seeded_multi_drug_workflow(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("app.services.openfda.requests.get", fake_domain_get)

    result = DomainDrugRadarAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts").run(
        {
            "query": "糖尿病用药",
            "candidate_limit": 2,
            "limit_per_drug": 5,
            "top_n": 5,
            "include_clinical_trials": True,
            "language": "zh-CN",
        }
    )

    assert result.parsed_intent.domain
    assert len(result.candidates) == 2
    assert len([item for item in result.resolutions if item.valid]) == 2
    assert len(result.drug_metrics) == 2
    assert result.drug_metrics[0].returned_records == 2
    assert result.evidence_table[0]["top_reactions"]
    assert len(result.charts) >= 2
    assert DOMAIN_NOTICE in result.safety_notice
    assert "不提供医疗诊断" in result.report_markdown
    assert any(event.step == "DomainReportWriterAgent" for event in result.timeline)
