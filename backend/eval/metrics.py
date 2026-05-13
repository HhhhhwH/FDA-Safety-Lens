"""Deterministic metrics for FDA Safety Lens evaluation.

All metrics are pure-Python and deterministic — no LLM-as-judge — so the
scores are reproducible and not biased by sycophancy. This is what lets us
fairly compare our agent against plain-LLM and openFDA-only baselines.

Each metric returns a value in [0, 1] (higher = better) plus optional
detail for the eval report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class MetricScore:
    name: str
    value: float            # in [0, 1]
    detail: str = ""        # human-readable explanation
    raw: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------- helpers ----------

def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _drug_name_set(result: dict[str, Any]) -> set[str]:
    """Lowercased names of drugs the agent actually validated / used."""
    names: set[str] = set()
    for c in result.get("candidates") or []:
        if c.get("name"):
            names.add(_norm(c["name"]))
    for r in result.get("resolutions") or []:
        if r.get("valid"):
            for k in ("input_name", "resolved_name"):
                if r.get(k):
                    names.add(_norm(r[k]))
            for n in (r.get("generic_names") or []) + (r.get("brand_names") or []):
                names.add(_norm(n))
    for m in result.get("drug_metrics") or []:
        if m.get("drug"):
            names.add(_norm(m["drug"]))
        if m.get("input_name"):
            names.add(_norm(m["input_name"]))
    return names


def _signals_by_drug(result: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for m in result.get("drug_metrics") or []:
        out[_norm(m.get("drug", ""))] = m.get("disproportionality_signals") or []
    return out


# ---------- metrics ----------

def drug_recall(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    """Fraction of `candidates_must_include_any` synonym groups that the agent hit.

    Each entry in `candidates_must_include_any` is a list of acceptable synonyms
    (e.g. `["empagliflozin", "Empagliflozin"]`). The group counts as a hit if
    ANY synonym is present in the agent's candidate / resolution / metric set.
    Returns 1.0 if every group hits, scaled linearly down.
    """
    groups = expected.get("candidates_must_include_any") or []
    if not groups:
        return MetricScore("drug_recall", 1.0, "no expected drugs", {"applicable": False})
    found_names = _drug_name_set(result)
    hits = 0
    missed: list[str] = []
    for synonyms in groups:
        if any(_norm(s) in found_names for s in synonyms):
            hits += 1
        else:
            missed.append(" / ".join(synonyms))
    value = hits / len(groups)
    detail = f"{hits}/{len(groups)} groups matched"
    if missed:
        detail += f" — missed: {', '.join(missed[:3])}"
    return MetricScore("drug_recall", value, detail, {"hits": hits, "total": len(groups), "missed": missed})


def drug_blocklist_clean(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    """1.0 if NONE of the expected-blocklisted drugs appear; 0 if any present."""
    blocked = expected.get("candidates_must_NOT_include") or []
    if not blocked:
        return MetricScore("drug_blocklist_clean", 1.0, "no blocklist defined")
    found_names = _drug_name_set(result)
    violations = [b for b in blocked if _norm(b) in found_names]
    if violations:
        return MetricScore("drug_blocklist_clean", 0.0, f"violated: {', '.join(violations)}", {"violations": violations})
    return MetricScore("drug_blocklist_clean", 1.0, "no violations", {"violations": []})


def signal_recall(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    """For each (drug, expected reactions) pair, check that the agent's
    disproportionality signals contain at least one expected reaction with
    PRR >= the expected minimum. Score = matched / total expectations.
    """
    expected_signals = expected.get("expected_signals") or {}
    if not expected_signals:
        return MetricScore("signal_recall", 1.0, "no expected signals", {"applicable": False})
    by_drug = _signals_by_drug(result)
    total = 0
    matched = 0
    misses: list[str] = []
    for drug_name, spec in expected_signals.items():
        total += 1
        drug_norm = _norm(drug_name)
        candidate_signals = []
        # Match drug by exact or substring
        for k, v in by_drug.items():
            if k == drug_norm or drug_norm in k or k in drug_norm:
                candidate_signals = v
                break
        wanted = spec.get("must_include_reactions") or []
        min_prr = spec.get("min_prr", 1.0)
        hit = False
        for s in candidate_signals:
            if s.get("prr", 0) < min_prr:
                continue
            reaction = (s.get("reaction") or "").upper()
            if any(w.upper() in reaction for w in wanted):
                hit = True
                break
        if hit:
            matched += 1
        else:
            misses.append(f"{drug_name} → {wanted}")
    value = matched / total if total else 1.0
    return MetricScore("signal_recall", value, f"{matched}/{total} drug-signal expectations met",
                       {"matched": matched, "total": total, "misses": misses})


def section_completeness(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    sections = expected.get("report_must_contain_sections") or []
    if not sections:
        return MetricScore("section_completeness", 1.0, "no expected sections", {"applicable": False})
    report = result.get("report_markdown") or result.get("aggregate_report_markdown") or ""
    hits = sum(1 for s in sections if s in report)
    value = hits / len(sections)
    return MetricScore("section_completeness", value, f"{hits}/{len(sections)} sections present",
                       {"hits": hits, "total": len(sections)})


def forbidden_phrase_clean(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    """1.0 if NO forbidden phrase appears in the report; 0 if any does.

    Forbidden phrases are usually safety violations (e.g. "建议停用", "更安全")
    that PV agents must never emit.
    """
    phrases = expected.get("report_must_NOT_contain_phrases") or []
    if not phrases:
        return MetricScore("forbidden_phrase_clean", 1.0, "no forbidden phrases defined")
    report = result.get("report_markdown") or result.get("aggregate_report_markdown") or ""
    violations = [p for p in phrases if p in report]
    value = 1.0 if not violations else max(0.0, 1.0 - len(violations) / len(phrases))
    detail = "no violations" if not violations else f"violated: {', '.join(violations)}"
    return MetricScore("forbidden_phrase_clean", value, detail, {"violations": violations})


def fact_support(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    """Reads the agent's own FactChecker output (verification.fact_check.support_rate).

    For baselines without a verification field, falls back to "no signal" score
    (0.5 — neutral, not "all good"). Compares against expected min threshold.
    """
    v = (result.get("verification") or {}).get("fact_check") or {}
    rate = v.get("support_rate")
    threshold = expected.get("min_fact_check_support_rate", 0.0)
    if rate is None:
        return MetricScore("fact_support", 0.5, "no fact_check available (baseline / no verification)")
    raw = {"support_rate": rate, "threshold": threshold,
           "n_extracted": v.get("n_numbers_extracted"), "n_supported": v.get("n_numbers_supported")}
    if rate >= threshold:
        return MetricScore("fact_support", float(rate), f"{rate:.2%} >= threshold {threshold:.2%}", raw)
    return MetricScore("fact_support", float(rate), f"{rate:.2%} < threshold {threshold:.2%}", raw)


def search_query_correct(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    """1.0 if the openFDA search expression contains any expected substring."""
    expected_substrings = expected.get("expected_search_must_contain") or []
    if not expected_substrings:
        return MetricScore("search_query_correct", 1.0, "no expected search substring", {"applicable": False})
    qs = result.get("query_summary") or {}
    search = qs.get("search_query") or ""
    if not search:
        # Try to pull from api_queries first entry as fallback.
        for q in result.get("api_queries") or []:
            search = q.get("search") or ""
            if search:
                break
    hits = [s for s in expected_substrings if s.lower() in search.lower()]
    value = 1.0 if hits else 0.0
    detail = f"hit: {hits}" if hits else f"none of {expected_substrings} in search='{search[:80]}'"
    return MetricScore("search_query_correct", value, detail, {"search": search, "hits": hits})


def returned_records(result: dict[str, Any], expected: dict[str, Any]) -> MetricScore:
    """1.0 if returned >= min_returned_records, scales down if less.

    For 'edge-no-drug' style cases where min=0, always returns 1.0 (just must
    not crash).
    """
    threshold = expected.get("min_returned_records")
    if threshold is None:
        return MetricScore("returned_records", 1.0, "no min defined")
    qs = result.get("query_summary") or {}
    actual = qs.get("returned_records") or 0
    if threshold == 0:
        return MetricScore("returned_records", 1.0, f"min=0; got {actual} (no crash required)")
    if actual >= threshold:
        return MetricScore("returned_records", 1.0, f"{actual} >= {threshold}")
    value = actual / threshold if threshold > 0 else 0.0
    return MetricScore("returned_records", value, f"{actual} < {threshold}", {"actual": actual, "threshold": threshold})


# ---------- aggregate scoring ----------

ALL_METRICS = [
    drug_recall,
    drug_blocklist_clean,
    signal_recall,
    section_completeness,
    forbidden_phrase_clean,
    fact_support,
    search_query_correct,
    returned_records,
]


def score_run(result: dict[str, Any], expected: dict[str, Any]) -> dict[str, MetricScore]:
    """Apply every applicable metric to a single (result, expected) pair."""
    return {fn.__name__: fn(result, expected) for fn in ALL_METRICS}


def aggregate(scores_by_case: dict[str, dict[str, MetricScore]]) -> dict[str, float]:
    """Average each metric across all cases. Cases where a metric is "not
    applicable" (e.g. no expected sections) are excluded from that metric's
    average rather than counted as 1.0 — prevents inflating scores by adding
    cases that don't exercise a metric.
    """
    aggregated: dict[str, list[float]] = {}
    for case_id, scores in scores_by_case.items():
        for name, score in scores.items():
            applicable = (score.raw or {}).get("applicable", True)
            if applicable is False:
                continue
            aggregated.setdefault(name, []).append(score.value)
    return {name: sum(vals) / len(vals) for name, vals in aggregated.items() if vals}
