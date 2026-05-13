from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from app.services.cleaner import is_low_value_reaction


def _total_matches(data: dict[str, Any]) -> int | None:
    return (((data.get("meta") or {}).get("results") or {}).get("total"))


def _top_from_list_column(df: pd.DataFrame, column: str, n: int = 10) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    if column not in df:
        return []
    for values in df[column].dropna():
        if isinstance(values, list):
            terms = [str(v) for v in values if v]
            if column == "reactions":
                terms = [term for term in terms if not is_low_value_reaction(term)]
            counter.update(terms)
        elif values:
            term = str(values)
            if column != "reactions" or not is_low_value_reaction(term):
                counter.update([term])
    return [{"label": k, "count": v} for k, v in counter.most_common(n)]


def _value_counts(df: pd.DataFrame, column: str, n: int = 10) -> list[dict[str, Any]]:
    if df.empty or column not in df:
        return []
    series = df[column].dropna().astype(str)
    return [{"label": str(k), "count": int(v)} for k, v in series.value_counts().head(n).items()]


def _by_year(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty or "year" not in df:
        return []
    series = df["year"].dropna().astype(str)
    return [{"year": str(k), "count": int(v)} for k, v in series.value_counts().sort_index().items()]


class AnalyzerTool:
    def drug(self, df: pd.DataFrame, raw: dict[str, Any]) -> dict[str, Any]:
        serious = df["serious"].astype(str) if not df.empty and "serious" in df else pd.Series(dtype=str)
        return {
            "total_records": int(len(df)),
            "total_matches": _total_matches(raw),
            "top_reactions": _top_from_list_column(df, "reactions", 10),
            "serious_count": int((serious == "1").sum()),
            "non_serious_count": int((serious == "2").sum()),
            "unknown_serious_count": int((~serious.isin(["1", "2"])).sum()) if len(serious) else 0,
            "reports_by_year": _by_year(df),
            "top_products": _top_from_list_column(df, "medicinal_products", 10),
        }

    def food(self, df: pd.DataFrame, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "total_records": int(len(df)),
            "total_matches": _total_matches(raw),
            "classification_distribution": _value_counts(df, "classification"),
            "top_recall_reasons": _value_counts(df, "reason_for_recall"),
            "top_firms": _value_counts(df, "recalling_firm"),
            "recalls_by_year": _by_year(df),
            "status_distribution": _value_counts(df, "status"),
        }

    def device_event(self, df: pd.DataFrame, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "total_records": int(len(df)),
            "total_matches": _total_matches(raw),
            "event_type_distribution": _value_counts(df, "event_type"),
            "top_manufacturers": _value_counts(df, "manufacturer"),
            "reports_by_year": _by_year(df),
            "top_device_names": _value_counts(df, "generic_name"),
        }

    def device_recall(self, df: pd.DataFrame, raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "total_records": int(len(df)),
            "total_matches": _total_matches(raw),
            "classification_distribution": _value_counts(df, "classification"),
            "top_recall_reasons": _value_counts(df, "reason_for_recall"),
            "top_firms": _value_counts(df, "recalling_firm"),
            "recalls_by_year": _by_year(df),
            "status_distribution": _value_counts(df, "status"),
        }
