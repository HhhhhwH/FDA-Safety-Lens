from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd


LOW_VALUE_REACTION_TERMS = {
    "unevaluable event",
    "no adverse event",
    "product quality issue",
    "product use issue",
    "product dose omission issue",
    "product availability issue",
    "inappropriate schedule of product administration",
    "off label use",
    "drug ineffective",
    "therapeutic product effect incomplete",
    "wrong technique in product usage process",
    "medication error",
    "device use issue",
}


def _year(value: Any) -> str | None:
    text = str(value or "")
    return text[:4] if len(text) >= 4 and text[:4].isdigit() else None


def _flatten(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        if isinstance(value, list):
            out.extend(map(str, value))
        elif value:
            out.append(str(value))
    return out


def is_low_value_reaction(term: str) -> bool:
    text = " ".join(str(term or "").lower().split())
    return text in LOW_VALUE_REACTION_TERMS


def filter_reaction_terms(terms: Iterable[str]) -> list[str]:
    return [term for term in terms if term and not is_low_value_reaction(term)]


class DataCleanerTool:
    def drug_events(self, data: dict[str, Any]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for item in data.get("results", []):
            patient = item.get("patient", {}) or {}
            drugs = patient.get("drug", []) or []
            reactions = patient.get("reaction", []) or []
            generic_names = _flatten((d.get("openfda", {}).get("generic_name", []) for d in drugs if isinstance(d, dict)))
            brand_names = _flatten((d.get("openfda", {}).get("brand_name", []) for d in drugs if isinstance(d, dict)))
            rows.append(
                {
                    "safetyreportid": item.get("safetyreportid"),
                    "receivedate": item.get("receivedate"),
                    "year": _year(item.get("receivedate")),
                    "serious": item.get("serious"),
                    "sex": patient.get("patientsex"),
                    "age": patient.get("patientonsetage"),
                    "medicinal_products": [d.get("medicinalproduct") for d in drugs if isinstance(d, dict) and d.get("medicinalproduct")],
                    "generic_names": generic_names,
                    "brand_names": brand_names,
                    "reactions": [r.get("reactionmeddrapt") for r in reactions if isinstance(r, dict) and r.get("reactionmeddrapt")],
                }
            )
        return pd.DataFrame(rows)

    def food_recalls(self, data: dict[str, Any]) -> pd.DataFrame:
        rows = []
        for item in data.get("results", []):
            rows.append(
                {
                    "recall_number": item.get("recall_number"),
                    "report_date": item.get("report_date"),
                    "year": _year(item.get("report_date")),
                    "recalling_firm": item.get("recalling_firm"),
                    "product_description": item.get("product_description"),
                    "reason_for_recall": item.get("reason_for_recall"),
                    "classification": item.get("classification"),
                    "status": item.get("status"),
                    "state": item.get("state"),
                    "country": item.get("country"),
                }
            )
        return pd.DataFrame(rows)

    def device_events(self, data: dict[str, Any]) -> pd.DataFrame:
        rows = []
        for item in data.get("results", []):
            devices = item.get("device", []) or []
            first_device = devices[0] if devices and isinstance(devices[0], dict) else {}
            texts = item.get("mdr_text", []) or []
            text_summary = " ".join(t.get("text", "") for t in texts[:2] if isinstance(t, dict))[:600]
            rows.append(
                {
                    "mdr_report_key": item.get("mdr_report_key"),
                    "date_received": item.get("date_received"),
                    "year": _year(item.get("date_received")),
                    "event_type": item.get("event_type"),
                    "manufacturer": first_device.get("manufacturer_d_name"),
                    "generic_name": first_device.get("generic_name"),
                    "product_code": first_device.get("device_report_product_code"),
                    "text_summary": text_summary,
                }
            )
        return pd.DataFrame(rows)

    def device_recalls(self, data: dict[str, Any]) -> pd.DataFrame:
        rows = []
        for item in data.get("results", []):
            rows.append(
                {
                    "recall_number": item.get("recall_number"),
                    "report_date": item.get("report_date"),
                    "year": _year(item.get("report_date")),
                    "recalling_firm": item.get("recalling_firm"),
                    "product_description": item.get("product_description"),
                    "reason_for_recall": item.get("reason_for_recall"),
                    "classification": item.get("classification"),
                    "status": item.get("status"),
                    "state": item.get("state"),
                    "country": item.get("country"),
                }
            )
        return pd.DataFrame(rows)
