import pandas as pd

from app.services.analyzer import AnalyzerTool


def test_drug_analyzer_counts_reactions_and_serious():
    df = pd.DataFrame(
        [
            {"serious": "1", "year": "2024", "reactions": ["HEADACHE", "NAUSEA"], "medicinal_products": ["IBUPROFEN"]},
            {"serious": "2", "year": "2024", "reactions": ["HEADACHE"], "medicinal_products": ["IBUPROFEN"]},
        ]
    )
    result = AnalyzerTool().drug(df, {"meta": {"results": {"total": 20}}})
    assert result["total_records"] == 2
    assert result["total_matches"] == 20
    assert result["serious_count"] == 1
    assert result["top_reactions"][0] == {"label": "HEADACHE", "count": 2}

