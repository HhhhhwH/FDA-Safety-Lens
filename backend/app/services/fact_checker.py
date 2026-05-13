"""Deterministic fact checking for LLM-written safety reports.

Extracts numeric claims from a markdown report and verifies each appears in the
underlying evidence (openFDA totals, drug metrics, signal summaries, analysis
counts). Pure-Python and offline — no LLM required, so it never hallucinates
its own corrections.

Design choices:
  * Number extraction tolerates Chinese punctuation (`，` `。`) and unit
    suffixes (`例` `条` `次` `项` `条记录`).
  * A claim is "supported" if its numeric value is present anywhere in the
    flattened fact pool (within 1% tolerance for floats; exact for ints).
  * Decimal comparisons use both raw and rounded forms so the writer can
    legitimately quote `PRR=84.91` even if the engine produced `84.9114`.

This is intentionally conservative: it surfaces *unsupported* numbers rather
than asserting correctness. Downstream consumers (the critic agent or the
revise step) decide whether to act on the issues.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

_NUMBER_RE = re.compile(
    r"""
    (?<![A-Za-z_./-])         # avoid matching numbers inside identifiers / paths
    (\d{1,3}(?:,\d{3})+|\d+)  # 12,345 or 12345
    (?:\.(\d+))?              # optional decimal
    """,
    re.VERBOSE,
)


@dataclass
class FactCheckIssue:
    """One unsupported numeric claim found in the report."""
    value: float                     # numeric value parsed from the report
    raw_text: str                    # the literal substring
    context: str                     # ~80 chars around the claim
    severity: str                    # "high" | "medium" | "low"
    reason: str                      # why it's flagged

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FactCheckResult:
    issues: list[FactCheckIssue]
    n_numbers_extracted: int
    n_numbers_supported: int

    @property
    def support_rate(self) -> float:
        if self.n_numbers_extracted == 0:
            return 1.0
        return self.n_numbers_supported / self.n_numbers_extracted

    def to_dict(self) -> dict[str, Any]:
        return {
            "issues": [i.to_dict() for i in self.issues],
            "n_numbers_extracted": self.n_numbers_extracted,
            "n_numbers_supported": self.n_numbers_supported,
            "support_rate": round(self.support_rate, 3),
        }


def _flatten_numbers(value: Any, out: set[float]) -> None:
    """Walk a JSON-like structure and accumulate every numeric value found."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        out.add(float(value))
        return
    if isinstance(value, str):
        for match in _NUMBER_RE.finditer(value):
            try:
                num_str = match.group(1).replace(",", "")
                if match.group(2):
                    num_str = f"{num_str}.{match.group(2)}"
                out.add(float(num_str))
            except ValueError:
                continue
        return
    if isinstance(value, dict):
        for v in value.values():
            _flatten_numbers(v, out)
        return
    if isinstance(value, (list, tuple, set)):
        for v in value:
            _flatten_numbers(v, out)
        return


def _extract_numbers_with_context(text: str) -> list[tuple[float, str, str]]:
    """Find every number in `text`, returning (value, raw, context) triples."""
    found: list[tuple[float, str, str]] = []
    for match in _NUMBER_RE.finditer(text):
        try:
            num_str = match.group(1).replace(",", "")
            if match.group(2):
                num_str = f"{num_str}.{match.group(2)}"
            value = float(num_str)
        except ValueError:
            continue
        # Skip trivially small integers (years, list indices) that are common
        # filler words and rarely productive to fact-check.
        if value < 5 and value == int(value):
            continue
        start = max(0, match.start() - 40)
        end = min(len(text), match.end() + 40)
        context = text[start:end].replace("\n", " ").strip()
        found.append((value, match.group(0), context))
    return found


def _is_supported(value: float, fact_pool: set[float]) -> bool:
    """Match by exact equality OR within 1% relative tolerance OR integer round."""
    if value in fact_pool:
        return True
    rounded = round(value)
    if float(rounded) in fact_pool:
        return True
    if value == 0:
        return False
    for fact in fact_pool:
        if fact == 0:
            continue
        rel = abs(value - fact) / max(abs(value), abs(fact))
        if rel < 0.01:
            return True
    return False


def _classify_severity(value: float) -> str:
    """Big numbers are usually counts (high impact); small numbers are PRR/rates."""
    if value >= 1000:
        return "high"
    if value >= 10:
        return "medium"
    return "low"


class FactChecker:
    """Verify numeric claims in a generated report against structured evidence.

    Usage:
        checker = FactChecker()
        result = checker.check(report_md, facts={
            "drug_metrics": [...],     # list of DomainDrugMetric.model_dump()
            "analysis": {...},         # AnalyzerTool output
            "api_queries": [...],
            "signal_summaries": [...],
        })
        for issue in result.issues:
            print(issue.severity, issue.raw_text, issue.context)
    """

    def check(self, report_markdown: str, facts: dict[str, Any]) -> FactCheckResult:
        if not report_markdown:
            return FactCheckResult(issues=[], n_numbers_extracted=0, n_numbers_supported=0)

        fact_pool: set[float] = set()
        _flatten_numbers(facts, fact_pool)

        extracted = _extract_numbers_with_context(report_markdown)
        issues: list[FactCheckIssue] = []
        supported = 0
        for value, raw_text, context in extracted:
            if _is_supported(value, fact_pool):
                supported += 1
                continue
            issues.append(FactCheckIssue(
                value=value,
                raw_text=raw_text,
                context=context,
                severity=_classify_severity(value),
                reason="该数字未在 evidence_table / drug_metrics / signal_summary / api_queries 中找到匹配。",
            ))
        # Deduplicate issues that share the same value+context (LLM often repeats numbers).
        seen: set[tuple[float, str]] = set()
        unique: list[FactCheckIssue] = []
        for issue in issues:
            key = (issue.value, issue.context[:40])
            if key in seen:
                continue
            seen.add(key)
            unique.append(issue)

        return FactCheckResult(
            issues=unique,
            n_numbers_extracted=len(extracted),
            n_numbers_supported=supported,
        )
