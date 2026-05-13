"""Tests for deterministic FactChecker."""

from __future__ import annotations

from app.services.fact_checker import FactChecker, _extract_numbers_with_context, _flatten_numbers


def test_supported_numbers_pass():
    facts = {
        "drug_metrics": [{"drug": "metformin", "total_matches": 433199, "returned_records": 15}],
    }
    report = "Metformin 在 openFDA 上有 433199 条不良事件报告，本次返回 15 条样本。"
    result = FactChecker().check(report, facts)
    assert result.support_rate == 1.0
    assert result.issues == []
    assert result.n_numbers_extracted == 2


def test_unsupported_number_flagged():
    facts = {"drug_metrics": [{"total_matches": 100}]}
    report = "本次共发现 999999 条记录。"  # 999999 is fabricated
    result = FactChecker().check(report, facts)
    assert any(i.value == 999999 for i in result.issues)
    assert result.support_rate < 1.0


def test_relative_tolerance_for_decimals():
    facts = {"signals": [{"prr": 84.9114}]}
    report = "PRR=84.91 表示信号强度。"  # rounded version of 84.9114
    result = FactChecker().check(report, facts)
    # 84.91 should match 84.9114 within 1% tolerance
    assert all(i.value != 84.91 for i in result.issues), f"unexpected issues: {[i.raw_text for i in result.issues]}"


def test_comma_separated_thousands():
    facts = {"total_matches": 433199}
    report = "Metformin: 433,199 条。"
    result = FactChecker().check(report, facts)
    assert result.support_rate == 1.0


def test_small_integers_ignored():
    """Integers < 5 are often noise (list counters); should not be checked."""
    facts = {"total_matches": 100}
    report = "第 1 章和第 2 章。"
    result = FactChecker().check(report, facts)
    assert result.n_numbers_extracted == 0


def test_severity_classification():
    facts: dict = {}
    report = "总数 50000，PRR 25，发生率 2.5。"
    result = FactChecker().check(report, facts)
    severities = {round(i.value): i.severity for i in result.issues}
    assert severities[50000] == "high"
    assert severities[25] == "medium"


def test_empty_report():
    result = FactChecker().check("", {"facts": [1, 2, 3]})
    assert result.issues == []
    assert result.n_numbers_extracted == 0


def test_flatten_collects_numbers_from_nested_structures():
    fact_pool: set[float] = set()
    _flatten_numbers({"a": [1.5, {"b": 99}], "c": "see record 200"}, fact_pool)
    assert 1.5 in fact_pool
    assert 99.0 in fact_pool
    assert 200.0 in fact_pool


def test_extract_numbers_skips_paths_and_codes():
    """Numbers inside paths like /v3/api or 0276a7d4 hex codes should not match."""
    text = "见 /api/v3/runs/0276a7d4 中的 1500 条记录"
    extracted = _extract_numbers_with_context(text)
    values = [v for v, _, _ in extracted]
    # 1500 should be present; v3 and the hex run_id should not
    assert 1500.0 in values
    assert 3.0 not in values
    assert 0.0 not in values


def test_to_dict_serializable():
    result = FactChecker().check("foo 999 bar", {})
    d = result.to_dict()
    assert "issues" in d
    assert "support_rate" in d
    assert isinstance(d["issues"], list)
