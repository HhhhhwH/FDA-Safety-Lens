"""Three baselines for FDA Safety Lens evaluation.

  1. our_agent: full agent pipeline via the running FastAPI service
  2. plain_llm: independent OpenAI-compatible LLM (no openFDA, no agent),
     answering the query in one shot — represents "ChatGPT-style" baseline
  3. openfda_only: hits openFDA directly with a generic-name search and
     returns the raw payload as the report — represents "data dump" baseline

Each baseline returns a result shape compatible with `metrics.score_run`,
so the same metric set can score all three uniformly.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import requests


@dataclass
class BaselineResult:
    case_id: str
    method: str
    elapsed_seconds: float
    result: dict[str, Any]      # shaped like SafetyBriefResult / DomainRadarResult
    error: str | None = None


# ---------- baseline 1: our agent (real /api/runs) ----------

class OurAgentBaseline:
    name = "our_agent"

    def __init__(self, base: str = "http://127.0.0.1:8011") -> None:
        self.base = base

    def _post(self, endpoint: str, payload: dict[str, Any], timeout: int) -> requests.Response:
        url = f"{self.base}{endpoint}"
        host = (urlparse(self.base).hostname or "").lower()
        if host in {"127.0.0.1", "localhost"}:
            session = requests.Session()
            session.trust_env = False
            return session.post(url, json=payload, timeout=timeout)
        return requests.post(url, json=payload, timeout=timeout)

    def run(self, case: dict[str, Any]) -> BaselineResult:
        workflow = case.get("workflow", "standard")
        if workflow == "domain":
            endpoint = "/api/domain-radar"
            payload = {
                "query": case["query"],
                "candidate_limit": case.get("candidate_limit", 3),
                "limit_per_drug": 15,
                "top_n": 6,
                "include_clinical_trials": True,
                "language": "zh-CN",
                "target_persona": "clinical_hcp",
                "report_language": "zh-CN",
            }
        else:
            endpoint = "/api/runs"
            payload = {
                "query": case["query"],
                "mode": case.get("mode", "auto"),
                "limit": case.get("limit", 30),
                "language": "zh-CN",
                "target_persona": "clinical_hcp",
                "report_language": "zh-CN",
            }
        t0 = time.time()
        try:
            resp = self._post(endpoint, payload, timeout=480)
            elapsed = time.time() - t0
            if resp.status_code >= 400:
                return BaselineResult(case["id"], self.name, elapsed, {}, f"HTTP {resp.status_code}: {resp.text[:200]}")
            return BaselineResult(case["id"], self.name, elapsed, resp.json())
        except Exception as exc:
            return BaselineResult(case["id"], self.name, time.time() - t0, {}, f"{type(exc).__name__}: {exc}")


# ---------- baseline 2: plain LLM (independent API) ----------

class PlainLLMBaseline:
    """No openFDA, no agent — just the LLM answering the query directly.

    Reads EVAL_BASELINE_API_KEY / EVAL_BASELINE_BASE_URL / EVAL_BASELINE_MODEL.
    Skipped (returns error result) if not configured, so eval can still run
    against `our_agent` + `openfda_only` alone.
    """
    name = "plain_llm"

    SYSTEM = (
        "You are a medical safety information assistant. The user is asking about FDA / openFDA / "
        "pharmacovigilance signals. Produce a Chinese-language report covering: candidate drugs, "
        "known adverse reactions, label warnings, signal interpretation, and limitations. "
        "End with a section titled '数据局限性' and another titled '非医疗建议提示'. "
        "Do NOT recommend specific therapies. Output Markdown."
    )

    def __init__(self) -> None:
        self.api_key = os.getenv("EVAL_BASELINE_API_KEY", "").strip()
        self.base_url = os.getenv("EVAL_BASELINE_BASE_URL", "").strip()
        self.model = os.getenv("EVAL_BASELINE_MODEL", "").strip()

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def run(self, case: dict[str, Any]) -> BaselineResult:
        if not self.configured:
            return BaselineResult(case["id"], self.name, 0.0, {},
                                  "EVAL_BASELINE_API_KEY / BASE_URL / MODEL not all set")
        prompt = (
            f"用户问题：{case['query']}\n\n"
            f"请生成一份关于 FDA 公开安全数据的综述报告。"
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        t0 = time.time()
        try:
            resp = requests.post(f"{self.base_url.rstrip('/')}/chat/completions",
                                 headers=headers, json=body, timeout=120)
            elapsed = time.time() - t0
            if resp.status_code >= 400:
                return BaselineResult(case["id"], self.name, elapsed, {},
                                      f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            shaped = {
                "report_markdown": content,
                "candidates": [],
                "drug_metrics": [],
                "query_summary": {"user_query": case["query"], "search_query": "", "returned_records": 0},
                "api_queries": [],
                "verification": {},  # no fact-checker for plain LLM
            }
            return BaselineResult(case["id"], self.name, elapsed, shaped)
        except Exception as exc:
            return BaselineResult(case["id"], self.name, time.time() - t0, {}, f"{type(exc).__name__}: {exc}")


# ---------- baseline 3: openFDA-only ----------

class OpenFDADumpBaseline:
    """Hits openFDA directly with a single search using the query as-is, then
    formats the raw response as a minimal markdown summary. Represents the
    "I have data but no AI" floor.
    """
    name = "openfda_only"

    BASE = "https://api.fda.gov"

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENFDA_API_KEY", "").strip() or None

    def run(self, case: dict[str, Any]) -> BaselineResult:
        # The openFDA endpoint is unconditionally drug/event for simplicity —
        # this is a deliberately weak baseline: no LLM, no smart routing.
        endpoint = "/drug/event.json"
        # Try to extract an English token; if all-Chinese, the search will return 0
        # and that's the point — this baseline can't translate.
        query = case["query"]
        first_token = "".join(ch if (ch.isascii() and (ch.isalnum() or ch in "+-")) else " "
                              for ch in query).split()
        token = first_token[0] if first_token else query
        search = f'patient.drug.openfda.generic_name:"{token}"'
        params = {"search": search, "limit": 30}
        if self.api_key:
            params["api_key"] = self.api_key
        t0 = time.time()
        try:
            resp = requests.get(f"{self.BASE}{endpoint}", params=params, timeout=30)
            elapsed = time.time() - t0
            if resp.status_code >= 400:
                shaped = {
                    "report_markdown": f"# openFDA dump\n\nopenFDA returned HTTP {resp.status_code} for query `{token}`.",
                    "candidates": [],
                    "drug_metrics": [],
                    "query_summary": {"user_query": query, "search_query": search, "returned_records": 0},
                    "api_queries": [{"search": search, "endpoint": endpoint}],
                }
                return BaselineResult(case["id"], self.name, elapsed, shaped)
            data = resp.json()
            results = data.get("results") or []
            total = (data.get("meta", {}).get("results", {}) or {}).get("total")
            md = (
                f"# openFDA Raw Dump\n\n"
                f"查询：`{token}`\n\n"
                f"返回 {len(results)} 条记录，总匹配 {total}。\n\n"
                f"前 5 条 reaction 概览：\n\n"
            )
            for r in results[:5]:
                rxs = [x.get("reactionmeddrapt", "") for x in (r.get("patient", {}).get("reaction") or [])]
                md += f"- safetyreportid {r.get('safetyreportid','?')}: {', '.join(rxs[:3])}\n"
            shaped = {
                "report_markdown": md,
                "candidates": [],
                "drug_metrics": [],
                "query_summary": {"user_query": query, "search_query": search,
                                  "returned_records": len(results), "total_matches": total},
                "api_queries": [{"search": search, "endpoint": endpoint}],
            }
            return BaselineResult(case["id"], self.name, elapsed, shaped)
        except Exception as exc:
            return BaselineResult(case["id"], self.name, time.time() - t0, {}, f"{type(exc).__name__}: {exc}")


def all_baselines() -> list:
    return [OurAgentBaseline(), PlainLLMBaseline(), OpenFDADumpBaseline()]
