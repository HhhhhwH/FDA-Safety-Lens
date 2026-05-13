from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from app.services.json_utils import parse_llm_json
from app.services.llm_errors import humanize_llm_error
from app.services.llm_client import create_chat_openai


@dataclass(frozen=True)
class BuiltQuery:
    endpoint: str
    search: str
    mode: str
    label: str


class QueryBuildingError(RuntimeError):
    pass


class QueryBuilderTool:
    _ALIAS_TO_GENERIC = {
        "氯雷他定": "loratadine",
        "二甲双胍": "metformin",
        "阿司匹林": "aspirin",
        "阿莫西林": "amoxicillin",
        "布洛芬": "ibuprofen",
        "对乙酰氨基酚": "acetaminophen",
        "司美格鲁肽": "semaglutide",
        "替尔泊肽": "tirzepatide",
        "花生酱": "peanut butter",
        "胰岛素泵": "insulin pump",
        "peanut butter": "peanut butter",
        "insulin pump": "insulin pump",
    }
    _BRAND_TO_GENERIC = {
        "ozempic": "semaglutide",
        "lipitor": "atorvastatin",
        "advil": "ibuprofen",
        "tylenol": "acetaminophen",
    }
    _FILLER_PATTERN = re.compile(
        r"\b(adverse events?|side effects?|warnings?|warning|safety|report|brief|analyze|analysis|"
        r"compare|queries?|query|recalls?|device events?|medical device|食品|查询|报告|召回|不良事件|比较)\b",
        flags=re.I,
    )

    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))

    def build(self, user_input: str, mode: str, date_start: str | None = None, date_end: str | None = None) -> BuiltQuery:
        if not self.has_llm:
            return self._fallback_build(user_input, mode, date_start, date_end)
        try:
            data = self._llm_build(user_input, mode, date_start, date_end)
            return self._validate(data, mode)
        except QueryBuildingError:
            raise
        except Exception as exc:
            try:
                return self._fallback_build(user_input, mode, date_start, date_end)
            except QueryBuildingError:
                raise QueryBuildingError(humanize_llm_error(exc)) from exc

    def _llm_build(self, user_input: str, mode: str, date_start: str | None, date_end: str | None) -> dict[str, Any]:
        llm = create_chat_openai(temperature=0, timeout=40)
        system = (
            "You build one openFDA API search query for FDA Safety Lens. "
            "Return strict JSON only with keys endpoint, search, mode, label. "
            "Use only these endpoint/mode pairs: "
            "drug -> /drug/event.json; food -> /food/enforcement.json; "
            "device_event -> /device/event.json; device_recall -> /device/enforcement.json. "
            "The search value must be an openFDA search expression only, without URL, limit, skip, or count. "
            "Use exact quoted phrases for multi-word product names. "
            "**Language: openFDA only indexes English generic / brand names. If the user query contains "
            "non-ASCII characters (e.g. Chinese 氯雷他定 or 阿司匹林), you MUST translate the drug / food / "
            "device name to its standard English INN / USAN / common name (loratadine, aspirin, etc.) before "
            "putting it into the `search` field. The search value must be ASCII only — do NOT embed Chinese "
            "characters, even quoted, because openFDA rejects them with HTTP 400.** "
            "If date_start/date_end is provided, include the appropriate date field range in search: "
            "drug receivedate, food report_date, device_event date_received, device_recall report_date. "
            "Do not invent endpoints outside the allowed list."
        )
        user = {
            "query": user_input,
            "mode": mode,
            "date_start": date_start,
            "date_end": date_end,
        }
        content = str(llm.invoke([("system", system), ("human", json.dumps(user, ensure_ascii=False))]).content)
        return self._parse_json(content)

    def _parse_json(self, content: str) -> dict[str, Any]:
        data = parse_llm_json(content)
        if not isinstance(data, dict):
            raise QueryBuildingError("LLM 查询构造结果不是 JSON object。")
        return data

    def _validate(self, data: dict[str, Any], expected_mode: str) -> BuiltQuery:
        allowed = {
            "drug": "/drug/event.json",
            "food": "/food/enforcement.json",
            "device_event": "/device/event.json",
            "device_recall": "/device/enforcement.json",
        }
        if expected_mode not in allowed:
            raise QueryBuildingError(f"Unsupported query mode: {expected_mode}")
        # Trust the router's mode/endpoint over any disagreement from the LLM —
        # QueryBuilder's job is to build the *search expression*, not to re-classify.
        # The LLM occasionally invents modes like "exact" when uncertain about a
        # foreign-language drug name; we override silently rather than fail.
        mode = expected_mode
        endpoint = allowed[expected_mode]
        search = str(data.get("search") or "").strip()
        label = str(data.get("label") or "").strip()
        if not search or search.startswith("http") or "limit=" in search or "skip=" in search:
            raise QueryBuildingError("LLM 查询 search 字段无效。")
        return BuiltQuery(endpoint=endpoint, search=search, mode=mode, label=label or search)

    def _fallback_build(self, user_input: str, mode: str, date_start: str | None, date_end: str | None) -> BuiltQuery:
        allowed = {
            "drug": "/drug/event.json",
            "food": "/food/enforcement.json",
            "device_event": "/device/event.json",
            "device_recall": "/device/enforcement.json",
        }
        if mode not in allowed:
            raise QueryBuildingError(f"Unsupported query mode: {mode}")
        label, search = self._fallback_search(user_input, mode)
        date_clause = self._date_clause(mode, date_start, date_end)
        if date_clause:
            search = f"{search}+AND+{date_clause}"
        return BuiltQuery(endpoint=allowed[mode], search=search, mode=mode, label=label)

    def _fallback_search(self, user_input: str, mode: str) -> tuple[str, str]:
        raw = (user_input or "").strip()
        raw_lower = raw.lower()
        normalized = raw
        for alias, replacement in self._ALIAS_TO_GENERIC.items():
            if alias in normalized or alias.lower() in raw_lower:
                normalized = replacement
                raw_lower = replacement.lower()
                break
        compact = self._FILLER_PATTERN.sub(" ", normalized)
        compact = re.sub(r"[^0-9A-Za-z +_-]", " ", compact)
        compact = re.sub(r"\s+", " ", compact).strip()

        if mode == "drug":
            for brand, generic in self._BRAND_TO_GENERIC.items():
                if brand in raw_lower:
                    label = brand
                    search = (
                        f'(patient.drug.openfda.brand_name:"{brand}"'
                        f'+OR+patient.drug.openfda.generic_name:"{generic}")'
                    )
                    return label, search
            term = compact or raw_lower
            term = term.split()[0] if term and " " in term else term
            if not term:
                raise QueryBuildingError("规则查询构造失败：无法提取药品关键词。")
            return term, f'patient.drug.openfda.generic_name:"{term}"'

        if mode == "food":
            term = compact or raw_lower or "food recall"
            if "peanut butter" in raw_lower or "peanut butter" in compact:
                term = "peanut butter"
            return term, f'product_description:"{term}"'

        if mode == "device_event":
            term = compact or raw_lower
            if "insulin pump" in raw_lower or "insulin pump" in compact:
                term = "insulin pump"
            if not term:
                raise QueryBuildingError("规则查询构造失败：无法提取器械关键词。")
            return term, f'device.generic_name:"{term}"'

        term = compact or raw_lower
        if not term:
            raise QueryBuildingError("规则查询构造失败：无法提取器械召回关键词。")
        return term, f'product_description:"{term}"'

    def _date_clause(self, mode: str, date_start: str | None, date_end: str | None) -> str:
        if not date_start and not date_end:
            return ""
        field = {
            "drug": "receivedate",
            "food": "report_date",
            "device_event": "date_received",
            "device_recall": "report_date",
        }.get(mode)
        if not field:
            return ""
        start = date_start or "19000101"
        end = date_end or "29991231"
        return f"{field}:[{start}+TO+{end}]"
