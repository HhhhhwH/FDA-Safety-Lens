"""Tests for PRR/ROR/IC disproportionality signal detection.

Reference test cases use the canonical Evans 2001 worked example and a few
hand-computed values to lock in the math.
"""

from __future__ import annotations

import math

import pytest

from app.services.signal_detector import compute_signal, detect_drug_signals


def test_evans_2001_canonical_example():
    """Evans, Waller & Davis 2001 worked example.

    Drug A reports of headache: a=29, b=200-29=171
    Background reports of headache: c=1640-29=1611, total bg reports=15000, d=15000-1611=13389
    """
    sig = compute_signal(a=29, b=171, c=1611, d=13389, drug="DrugA", reaction="headache")
    # PRR = (29/200) / (1611/15000) = 0.145 / 0.1074 ≈ 1.35
    assert sig.prr == pytest.approx(1.35, abs=0.05)
    assert sig.ror is not None
    # ROR = (29*13389) / (171*1611) ≈ 1.41
    assert sig.ror == pytest.approx(1.41, abs=0.05)
    assert sig.prr_lower is not None and sig.prr_upper is not None
    assert sig.prr_lower < sig.prr < sig.prr_upper
    assert sig.is_signal is False  # PRR<2, doesn't pass EMA threshold


def test_strong_signal_passes_thresholds():
    """A clear disproportionate signal: 100/200 vs 50/100000."""
    sig = compute_signal(a=100, b=100, c=50, d=99950, drug="X", reaction="seizure")
    # PRR = 0.5 / (50/100000) = 0.5 / 0.0005 = 1000
    assert sig.prr is not None and sig.prr > 100
    assert sig.is_signal is True
    assert "EMA" in sig.signal_criteria
    assert "Lareb" in sig.signal_criteria


def test_zero_cell_continuity_correction():
    """When a=0, the function must not divide by zero."""
    sig = compute_signal(a=0, b=10, c=5, d=1000, drug="X", reaction="rare")
    # All metrics should be finite (or None) — never NaN
    for field in ("prr", "ror", "ic", "prr_lower", "prr_upper", "ror_lower", "ror_upper"):
        val = getattr(sig, field)
        assert val is None or math.isfinite(val), f"{field}={val} is not finite"
    assert sig.is_signal is False  # a=0 fails N>=3


def test_min_a_threshold():
    """Reactions with a < min_a should be filtered out."""
    drug_counts = {"common": 10, "rare1": 2, "rare2": 1}
    bg_counts = {"common": 100, "rare1": 50, "rare2": 30}
    out = detect_drug_signals(
        drug="X",
        drug_reaction_counts=drug_counts,
        drug_total_reports=20,
        background_reaction_counts=bg_counts,
        background_total_reports=100000,
        min_a=3,
    )
    assert {r.reaction for r in out} == {"common"}


def test_results_sorted_by_strength():
    """Output must be sorted strongest signal first."""
    drug_counts = {"weak": 5, "strong": 50}
    bg_counts = {"weak": 1000, "strong": 100}
    out = detect_drug_signals(
        drug="X",
        drug_reaction_counts=drug_counts,
        drug_total_reports=200,
        background_reaction_counts=bg_counts,
        background_total_reports=200000,
        min_a=3,
    )
    assert len(out) == 2
    assert out[0].reaction == "strong"
    assert (out[0].prr or 0) > (out[1].prr or 0)


def test_ic_meaningful_when_a_large():
    """IC should be positive when reaction is over-represented in target drug."""
    sig = compute_signal(a=80, b=120, c=20, d=99780, drug="X", reaction="rash")
    assert sig.ic is not None
    assert sig.ic > 0  # over-representation
    assert sig.ic_lower is not None
    assert sig.ic_lower < sig.ic


def test_serializable():
    sig = compute_signal(a=5, b=10, c=10, d=1000, drug="X", reaction="r")
    d = sig.to_dict()
    assert d["drug"] == "X"
    assert d["a"] == 5
    assert "is_signal" in d
