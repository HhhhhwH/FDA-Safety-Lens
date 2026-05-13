from __future__ import annotations

import json
import os
import re

from app.services.llm_errors import humanize_llm_error
from app.services.llm_client import create_chat_openai


class QueryRouterAgent:
    _DEVICE_HINTS = {
        "device", "pump", "pacemaker", "implant", "catheter", "sensor",
        "stent", "defibrillator", "ventilator", "infusion set",
    }
    _FOOD_RECALL_HINTS = {
        "food", "butter", "salmonella", "allergen", "contamination", "recall",
    }
    _DRUG_HINTS = {
        "drug", "adverse", "side effect", "side effects", "warning", "warnings",
        "safety", "loratadine", "metformin", "aspirin", "amoxicillin", "ibuprofen",
        "acetaminophen", "semaglutide", "tirzepatide", "ozempic", "lipitor",
    }
    _NON_ASCII_ALIAS_HINTS = {
        "氯雷他定": "drug",
        "二甲双胍": "drug",
        "阿司匹林": "drug",
        "阿莫西林": "drug",
        "布洛芬": "drug",
        "对乙酰氨基酚": "drug",
        "司美格鲁肽": "drug",
        "替尔泊肽": "drug",
        "花生酱": "food",
        "胰岛素泵": "device_event",
    }

    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))

    def route(self, query: str, requested_mode: str = "auto", device_submode: str = "auto") -> tuple[str, float, list[str]]:
        if requested_mode == "drug":
            return "drug", 1.0, ["User selected Drug"]
        if requested_mode == "food":
            return "food", 1.0, ["User selected Food"]
        if requested_mode == "device_event":
            return "device_event", 1.0, ["User selected Device Event"]
        if requested_mode == "device_recall":
            return "device_recall", 1.0, ["User selected Device Recall"]
        if requested_mode == "device":
            if device_submode == "recall":
                return "device_recall", 1.0, ["User selected Device recall"]
            if device_submode == "event":
                return "device_event", 1.0, ["User selected Device event"]

        heuristic = self._heuristic_route(query)
        if not self.has_llm:
            if heuristic is not None:
                return heuristic
            raise RuntimeError("未配置 OPENAI_API_KEY，且规则路由无法可靠识别查询类型。")
        try:
            mode, confidence, reasons = self._llm_route(query)
            if mode != "ambiguous":
                return mode, confidence, reasons
        except Exception:
            pass
        if heuristic is not None:
            return heuristic
        if not self.has_llm:
            raise RuntimeError("未配置 OPENAI_API_KEY，且规则路由无法可靠识别查询类型。")
        return self._llm_route(query)

    # Some LLMs occasionally emit qualitative confidences ("high"/"medium"/"low")
    # despite numeric prompts; we tolerate them rather than failing the run.
    _CONFIDENCE_WORD_MAP = {
        "high": 0.9, "medium": 0.6, "med": 0.6, "moderate": 0.6,
        "low": 0.3, "very low": 0.15, "very high": 0.95,
        "确定": 0.9, "高": 0.9, "中": 0.6, "低": 0.3,
    }

    def _coerce_confidence(self, raw) -> float:
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, str):
            s = raw.strip().lower().rstrip("%").strip()
            if s in self._CONFIDENCE_WORD_MAP:
                return self._CONFIDENCE_WORD_MAP[s]
            try:
                value = float(s)
                # If LLM returned a percentage like "85", normalise to 0-1.
                return value / 100 if value > 1 else value
            except ValueError:
                return 0.5
        return 0.5

    def _llm_route(self, query: str) -> tuple[str, float, list[str]]:
        llm = create_chat_openai(temperature=0, timeout=25)
        prompt = (
            "Classify this FDA public safety query into exactly one JSON object with keys "
            "mode, confidence, reasons. "
            "mode must be one of drug, food, device_event, device_recall, ambiguous. "
            "confidence must be a number between 0.0 and 1.0 (NOT 'high'/'medium'/'low'). "
            "reasons is an array of short strings. "
            "Do not answer the query. Query: "
            f"{query!r}"
        )
        try:
            content = llm.invoke(prompt).content
            data = json.loads(str(content))
            mode = data.get("mode", "ambiguous")
            if mode not in {"drug", "food", "device_event", "device_recall", "ambiguous"}:
                mode = "ambiguous"
            confidence = self._coerce_confidence(data.get("confidence", 0.5))
            reasons = data.get("reasons") or ["LLM route"]
            return mode, confidence, list(map(str, reasons))
        except Exception as exc:
            raise RuntimeError(humanize_llm_error(exc)) from exc

    def _heuristic_route(self, query: str) -> tuple[str, float, list[str]] | None:
        text = (query or "").strip()
        if not text:
            return None
        lower = text.lower()
        compact = re.sub(r"\s+", " ", lower)
        for alias, mode in self._NON_ASCII_ALIAS_HINTS.items():
            if alias in text:
                reason = f"规则路由命中中文别名：{alias}"
                return mode, 0.88, [reason]
        if any(token in compact for token in self._DEVICE_HINTS):
            mode = "device_recall" if "recall" in compact else "device_event"
            return mode, 0.86, ["规则路由命中器械关键词"]
        if "recall" in compact and any(token in compact for token in self._FOOD_RECALL_HINTS):
            return "food", 0.9, ["规则路由命中食品召回关键词"]
        if any(token in compact for token in self._DRUG_HINTS):
            return "drug", 0.78, ["规则路由命中药品安全关键词"]
        if any(ch.isalpha() for ch in compact) and "recall" not in compact:
            return "drug", 0.55, ["规则路由默认回落到单对象药品查询"]
        return None
