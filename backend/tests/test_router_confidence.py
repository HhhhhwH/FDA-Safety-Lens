"""Tests for QueryRouterAgent's tolerance of non-numeric LLM confidences."""

from __future__ import annotations

import pytest

from app.services.router import QueryRouterAgent


@pytest.fixture
def router():
    return QueryRouterAgent()


def test_numeric_confidence_passthrough(router):
    assert router._coerce_confidence(0.85) == pytest.approx(0.85)
    assert router._coerce_confidence(1) == pytest.approx(1.0)
    assert router._coerce_confidence(0) == pytest.approx(0.0)


def test_qualitative_words_mapped(router):
    assert router._coerce_confidence("high") == pytest.approx(0.9)
    assert router._coerce_confidence("Medium") == pytest.approx(0.6)
    assert router._coerce_confidence("low") == pytest.approx(0.3)
    assert router._coerce_confidence("HIGH") == pytest.approx(0.9)


def test_chinese_words_mapped(router):
    assert router._coerce_confidence("高") == pytest.approx(0.9)
    assert router._coerce_confidence("中") == pytest.approx(0.6)
    assert router._coerce_confidence("低") == pytest.approx(0.3)


def test_string_numbers(router):
    assert router._coerce_confidence("0.75") == pytest.approx(0.75)
    assert router._coerce_confidence(" 0.5 ") == pytest.approx(0.5)


def test_percentage_strings(router):
    """Some LLMs emit '85' or '85%' meaning 0.85; clamp into [0, 1]."""
    assert router._coerce_confidence("85") == pytest.approx(0.85)
    assert router._coerce_confidence("85%") == pytest.approx(0.85)


def test_unparseable_falls_back_to_default(router):
    assert router._coerce_confidence("totally unsure") == 0.5
    assert router._coerce_confidence(None) == 0.5
    assert router._coerce_confidence([]) == 0.5


def test_heuristic_route_handles_simple_drug_query(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    router = QueryRouterAgent()
    mode, confidence, reasons = router.route("氯雷他定")
    assert mode == "drug"
    assert confidence > 0.5
    assert reasons


def test_heuristic_route_handles_food_recall(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    router = QueryRouterAgent()
    mode, confidence, reasons = router.route("peanut butter recall")
    assert mode == "food"
    assert confidence > 0.5
    assert reasons


def test_heuristic_route_handles_device_event(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    router = QueryRouterAgent()
    mode, confidence, reasons = router.route("insulin pump device events")
    assert mode == "device_event"
    assert confidence > 0.5
    assert reasons
