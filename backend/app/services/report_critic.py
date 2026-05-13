"""LLM-driven critic for safety reports.

The critic reads the writer's draft + a structured evidence summary, and
returns a list of issues. Each issue points at a specific section / sentence
and proposes a concrete fix. This is the second leg of the multi-agent
verification chain (writer → critic + fact_checker → revise).

The critic is intentionally narrow:
  * It does NOT regenerate the report (that's the writer's job on revise).
  * It does NOT validate numbers (that's the fact_checker's job — deterministic).
  * It DOES check: unsupported claims, over-strong language ("causes" vs
    "associated with"), missing safety notice, missing limitations, mode/persona
    mismatch (e.g. the report ranks drugs by safety when it shouldn't).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

from app.services.json_utils import parse_llm_json
from app.services.llm_client import create_chat_openai


@dataclass
class CritiqueIssue:
    severity: str       # "must-fix" | "should-fix" | "nice-to-have"
    category: str       # e.g. "unsupported-claim", "overclaim", "missing-section"
    section: str        # which markdown section / heading the issue lives in
    excerpt: str        # short literal quote from the report
    issue: str          # what's wrong, in plain language
    suggested_fix: str  # actionable revision instruction

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CritiqueResult:
    issues: list[CritiqueIssue]
    overall_score: int    # 1-10 self-reported by the critic
    summary: str          # short LLM commentary
    used_llm: bool

    @property
    def must_fix_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "must-fix")

    def to_dict(self) -> dict[str, Any]:
        return {
            "issues": [i.to_dict() for i in self.issues],
            "overall_score": self.overall_score,
            "summary": self.summary,
            "used_llm": self.used_llm,
            "must_fix_count": self.must_fix_count,
        }


_CRITIC_SYSTEM_PROMPT = (
    "你是 FDA Safety Lens 的 ReportCritic。读取一份已生成的中文 / 双语公共安全数据报告以及它依赖的结构化证据。"
    "你不重写报告，只输出 issues 列表，逐条指出报告里哪里可以更可靠、更克制、更符合 PV 安全边界。\n\n"
    "重点检查项：\n"
    "  1) **unsupported-claim** —— 报告里出现的具体主张 / 数字 / 反应词，证据中是否能找到支撑。\n"
    "  2) **overclaim** —— 是否使用因果性语言（'引发' / 'causes' / 'leads to'），应改为关联性（'与...相关报告' / 'associated with'）。\n"
    "  3) **missing-section** —— 必备章节缺失：数据局限性、非医疗建议提示、来源可信度。\n"
    "  4) **safety-violation** —— 是否进行药物安全性排名 / 推荐 / 个体化用药建议，PV 安全边界要求都不允许。\n"
    "  5) **persona-mismatch** —— 报告角度是否符合目标受众（clinical_hcp / pv_expert / investor）。\n\n"
    "严格输出 JSON：{\"overall_score\": 1-10, \"summary\": \"...\", "
    "\"issues\": [{\"severity\": \"must-fix|should-fix|nice-to-have\", "
    "\"category\": \"unsupported-claim|overclaim|missing-section|safety-violation|persona-mismatch\", "
    "\"section\": \"...\", \"excerpt\": \"...\", \"issue\": \"...\", \"suggested_fix\": \"...\"}]}。"
    "如果报告完全没有问题，issues 数组返回空，overall_score 给 9-10。"
    "must-fix 只用于会让报告失去可信度或违反安全边界的问题；浮于表面的措辞偏好属于 nice-to-have。"
)


class ReportCritic:
    """Stateless critic. Returns degraded-but-valid result when LLM unavailable."""

    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))

    def critique(
        self,
        report_markdown: str,
        evidence_summary: dict[str, Any],
        target_persona: str = "clinical_hcp",
    ) -> CritiqueResult:
        if not self.has_llm or not report_markdown:
            return self._fallback(report_markdown, target_persona)
        try:
            return self._llm_critique(report_markdown, evidence_summary, target_persona)
        except Exception as exc:
            return CritiqueResult(
                issues=[],
                overall_score=7,
                summary=f"LLM 评审失败，跳过：{type(exc).__name__}: {exc}",
                used_llm=False,
            )

    def _llm_critique(
        self,
        report_markdown: str,
        evidence_summary: dict[str, Any],
        target_persona: str,
    ) -> CritiqueResult:
        llm = create_chat_openai(temperature=0, timeout=50)
        # Truncate the report and evidence to keep within Kimi's context budget.
        report_excerpt = report_markdown[:6000]
        compact_evidence = _compact_evidence(evidence_summary, max_items=8)
        payload = {
            "target_persona": target_persona,
            "report_markdown": report_excerpt,
            "evidence_summary": compact_evidence,
        }
        raw = str(llm.invoke([
            ("system", _CRITIC_SYSTEM_PROMPT),
            ("human", json.dumps(payload, ensure_ascii=False)),
        ]).content)
        data = parse_llm_json(raw)
        if not isinstance(data, dict):
            raise ValueError("ReportCritic LLM 返回非 dict JSON")
        issues_raw = data.get("issues") or []
        issues: list[CritiqueIssue] = []
        for item in issues_raw:
            if not isinstance(item, dict):
                continue
            issues.append(CritiqueIssue(
                severity=str(item.get("severity") or "should-fix"),
                category=str(item.get("category") or "unsupported-claim"),
                section=str(item.get("section") or ""),
                excerpt=str(item.get("excerpt") or "")[:240],
                issue=str(item.get("issue") or ""),
                suggested_fix=str(item.get("suggested_fix") or ""),
            ))
        return CritiqueResult(
            issues=issues,
            overall_score=int(data.get("overall_score") or 7),
            summary=str(data.get("summary") or ""),
            used_llm=True,
        )

    def _fallback(self, report_markdown: str, target_persona: str) -> CritiqueResult:
        """Without LLM, do a minimal structural check.

        Catches the two failure modes that matter most: missing limitations
        section and missing non-medical-advice notice. These are the policy-
        critical sections; anything else needs LLM judgment.
        """
        issues: list[CritiqueIssue] = []
        text = report_markdown or ""
        if "数据局限性" not in text and "Data Limitations" not in text:
            issues.append(CritiqueIssue(
                severity="must-fix",
                category="missing-section",
                section="(报告末尾)",
                excerpt="",
                issue="报告缺少数据局限性章节。",
                suggested_fix="在报告末尾追加 ## 数据局限性，列出 openFDA 的报告偏差、漏报、术语不一致等。",
            ))
        if "不提供医疗" not in text and "non-medical" not in text.lower():
            issues.append(CritiqueIssue(
                severity="must-fix",
                category="missing-section",
                section="(报告末尾)",
                excerpt="",
                issue="报告缺少非医疗建议提示。",
                suggested_fix="追加 ## 非医疗建议提示，明示不诊断、不推荐用药。",
            ))
        return CritiqueResult(
            issues=issues,
            overall_score=8 if not issues else 5,
            summary="LLM 不可用，仅做了结构性必备章节检查。",
            used_llm=False,
        )


def _compact_evidence(evidence: dict[str, Any], max_items: int) -> dict[str, Any]:
    """Trim large lists to prevent token explosion in critic prompt."""
    out: dict[str, Any] = {}
    for key, value in evidence.items():
        if isinstance(value, list):
            out[key] = value[:max_items]
        else:
            out[key] = value
    return out
