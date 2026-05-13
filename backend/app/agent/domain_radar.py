from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

from app.agent.graph import EventLog
from app.models import (
    ApiQuery,
    ChartArtifact,
    DomainDrugMetric,
    DomainParsedIntent,
    DomainRadarResult,
    DrugCandidate,
    DrugResolution,
    NewsArticle,
    PubMedArticle,
    TimelineEvent,
    WebSearchResult,
)
from app.services.cleaner import DataCleanerTool, filter_reaction_terms, is_low_value_reaction
from app.services.evidence_synthesizer import EvidenceSynthesizer
from app.services.llm_client import create_chat_openai
from app.services.llm_errors import humanize_llm_error
from app.services.news_search import NewsSearchError, NewsSearchTool
from app.services.openfda import OpenFDAError, OpenFDATool
from app.services.pubmed import PubMedSearchError, PubMedSearchTool
from app.services.fact_checker import FactChecker
from app.services.report_critic import ReportCritic
from app.services.report_polisher import ReportPolisher
from app.services.signal_detector import detect_drug_signals
from app.services.report_writer import LANGUAGE_INSTRUCTIONS, PERSONA_LABELS, PERSONA_REPORT_INSTRUCTIONS, SOURCE_RELIABILITY
from app.services.web_search import DuckDuckGoSearchTool, WebSearchError


DOMAIN_NOTICE = (
    "本报告仅用于解释 openFDA、ClinicalTrials.gov 等官方公开数据，不提供医疗诊断、治疗建议或个体化用药建议。"
    "不得据此判断哪个药更安全或更适合任何个人；不良事件报告不能解释为因果关系或真实发生率。"
)

logger = logging.getLogger(__name__)

DOMAIN_LIMITATIONS = [
    "openFDA 不良事件报告来自自发报告和监管公开数据，可能存在漏报、重复报告、报告偏差、字段缺失和术语不一致。",
    "返回记录数受候选药物名称、openFDA 字段、日期范围、limit、API 可用性和数据更新节奏影响，不能横向解释为风险大小。",
    "不同药物的使用人数、适应证、上市时间、报告习惯和媒体关注度不同，本报告不做安全性排名或适用性判断。",
    "药品标签摘要来自公开标签字段的截取与压缩，不替代完整 FDA/DailyMed 标签阅读。",
    "ClinicalTrials.gov 登记数量只表示公开登记匹配情况，不代表疗效、安全性结论或研究质量。",
    "非 FDA 新闻检索来自 GDELT 新闻索引，仅作为背景线索；媒体报道可能存在选择偏差、重复报道和事实更新滞后，不替代官方监管数据。",
    "Disproportionality 指标（PRR / ROR / IC）只反映该反应在该药报告中的相对频次是否高于全 FAERS 背景，不能解释为因果或真实发生率；阈值（PRR≥2、ROR-LL95>1、IC-LL025>0、a≥3）仅用于自动化筛选，需经 PV 专家结合标签、临床研究和病例叙述复核。",
]


def _event(step: str, status: str, detail: str, artifact: str | None = None) -> TimelineEvent:
    return TimelineEvent(step=step, status=status, detail=detail, artifact=artifact)


from app.services.json_utils import parse_llm_json as _parse_json  # noqa: E402


def _quote(value: str) -> str:
    escaped = value.replace('"', '\\"')
    return f'"{escaped}"'


def _total(raw: dict[str, Any]) -> int | None:
    return (((raw.get("meta") or {}).get("results") or {}).get("total"))


def _top_reactions(rows: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    for row in rows:
        counter.update(filter_reaction_terms(row.get("reactions") or []))
    return [{"label": label, "count": count} for label, count in counter.most_common(top_n)]


def _serious_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(str(row.get("serious") or "unknown") for row in rows)
    return {
        "serious": int(counter.get("1", 0)),
        "non_serious": int(counter.get("2", 0)),
        "unknown": int(sum(v for k, v in counter.items() if k not in {"1", "2"})),
    }


class DomainParserAgent:
    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))
        self.last_warning: str | None = None

    def parse(self, user_input: str, candidate_limit: int, include_trials: bool, seed: dict[str, Any]) -> DomainParsedIntent:
        self.last_warning = None
        if self.has_llm:
            try:
                return self._llm_parse(user_input, candidate_limit, include_trials)
            except Exception as exc:
                self.last_warning = f"LLM 领域解析失败，回落到 domain_drug_seed.json：{type(exc).__name__}: {exc}"
                logger.warning("DomainParserAgent LLM fallback: %s", exc, exc_info=True)
        return self._seed_parse(user_input, candidate_limit, include_trials, seed)

    def _llm_parse(self, user_input: str, candidate_limit: int, include_trials: bool) -> DomainParsedIntent:
        llm = create_chat_openai(temperature=0, timeout=20)
        system = (
            "你是 FDA Safety Lens 的 DomainParserAgent。解析用户输入的疾病领域、用药场景或药物类别。"
            "只能输出严格 JSON：domain, input_type, analysis_focus, candidate_count, include_clinical_trials。"
            "analysis_focus 是中文字符串数组，例如 不良事件报告数、reported reactions、serious 字段、标签 warnings。"
            "不得输出诊疗建议。"
        )
        payload = {
            "user_input": user_input,
            "candidate_limit": candidate_limit,
            "include_clinical_trials": include_trials,
        }
        data = _parse_json(str(llm.invoke([("system", system), ("human", json.dumps(payload, ensure_ascii=False))]).content))
        return DomainParsedIntent(
            domain=str(data.get("domain") or user_input).strip(),
            input_type=str(data.get("input_type") or "领域/药物类别").strip(),
            analysis_focus=[str(x) for x in (data.get("analysis_focus") or [])][:6]
            or ["公开不良事件报告", "reported reactions", "serious 字段分布", "标签 warning 摘要"],
            candidate_count=min(max(int(data.get("candidate_count") or candidate_limit), 2), 10),
            include_clinical_trials=bool(data.get("include_clinical_trials", include_trials)),
        )

    def _seed_parse(self, user_input: str, candidate_limit: int, include_trials: bool, seed: dict[str, Any]) -> DomainParsedIntent:
        text = user_input.lower()
        domain = user_input.strip()
        input_type = "领域/药物类别"
        for key, item in seed.items():
            aliases = [str(x).lower() for x in item.get("aliases", [])]
            if key in text or any(alias and alias in text for alias in aliases):
                domain = str(item.get("label") or key)
                break
        return DomainParsedIntent(
            domain=domain,
            input_type=input_type,
            analysis_focus=["公开不良事件报告", "reported reactions Top N", "serious 字段分布", "标签 warning 摘要"],
            candidate_count=candidate_limit,
            include_clinical_trials=include_trials,
        )


class DrugCandidateAgent:
    def __init__(self, seed_path: Path) -> None:
        self.seed_path = seed_path
        self.seed = json.loads(seed_path.read_text(encoding="utf-8"))
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))
        self.last_warning: str | None = None

    def candidates(self, user_input: str, parsed: DomainParsedIntent) -> list[DrugCandidate]:
        self.last_warning = None
        candidates: list[DrugCandidate] = []
        if self.has_llm:
            try:
                candidates.extend(self._llm_candidates(user_input, parsed))
            except Exception as exc:
                self.last_warning = f"LLM 候选药物生成失败，仅使用 seed 候选：{type(exc).__name__}: {exc}"
                logger.warning("DrugCandidateAgent LLM fallback: %s", exc, exc_info=True)
        candidates.extend(self._seed_candidates(user_input, parsed))
        seen: set[str] = set()
        unique: list[DrugCandidate] = []
        for item in candidates:
            key = item.name.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(item)
            if len(unique) >= parsed.candidate_count:
                break
        return unique

    _CANDIDATE_HARD_CONSTRAINTS = (
        "硬约束：\n"
        "1) 只输出 FDA 已批准、且能在 openFDA drug/label 端点找到记录的药物；"
        "如果你不确定，宁可少输出，不要输出 Gliclazide / Vildagliptin / Linagliptin / Voglibose / Pioglitazone(IN) "
        "这类美国未上市或未广泛商业化的药物。\n"
        "2) name 字段必须是具体活性成分的 USAN/INN generic name（例如 metformin, semaglutide, insulin glargine, insulin lispro, "
        "empagliflozin, sitagliptin），不要用类别词（例如 Insulin, Sulfonylurea, GLP-1 agonist, SGLT2 inhibitor, NSAID 都禁止）。\n"
        "3) 候选之间应代表不同的药物类别 / 作用机制，避免选两个同机制药物。\n"
        "4) 不得判断哪个药更安全或更适合用户。"
    )
    _CANDIDATE_OUTPUT_SHAPE = (
        "只输出严格 JSON：{\"candidates\":[{\"name\":\"generic name\",\"reason\":\"...\"}]}。"
    )

    def _request_llm_candidates(
        self,
        user_input: str,
        parsed: DomainParsedIntent,
        *,
        is_reflection: bool,
        extra_payload: dict[str, Any] | None = None,
        source_label: str = "LLM",
    ) -> list[DrugCandidate]:
        """Single LLM call for both first-pass and reflection candidate generation."""
        llm = create_chat_openai(temperature=0, timeout=20)
        if is_reflection:
            system = (
                "你是 FDA Safety Lens 的 DrugCandidateAgent 反思版。前一次生成的候选药物在 openFDA drug/label 上"
                "校验通过率过低，需要补充新候选。约束与首次生成相同（见下方）；并且必须避开 `exclude_names` "
                "列出的所有名称（包括校验失败的 `failed_names`）。\n\n"
                f"{self._CANDIDATE_HARD_CONSTRAINTS}\n{self._CANDIDATE_OUTPUT_SHAPE}"
            )
        else:
            system = (
                "你是 FDA Safety Lens 的 DrugCandidateAgent。根据疾病领域、用药场景或药物类别，生成常见候选药物通用名。"
                f"{self._CANDIDATE_OUTPUT_SHAPE}\n{self._CANDIDATE_HARD_CONSTRAINTS}"
            )
        payload: dict[str, Any] = {"user_input": user_input, "parsed_intent": parsed.model_dump()}
        if extra_payload:
            payload.update(extra_payload)
        data = _parse_json(str(llm.invoke([("system", system), ("human", json.dumps(payload, ensure_ascii=False))]).content))
        out: list[DrugCandidate] = []
        for item in data.get("candidates", []):
            if isinstance(item, dict) and item.get("name"):
                out.append(DrugCandidate(name=str(item["name"]).strip(), source=source_label, reason=str(item.get("reason") or "")))
        return out

    def _llm_candidates(self, user_input: str, parsed: DomainParsedIntent) -> list[DrugCandidate]:
        return self._request_llm_candidates(user_input, parsed, is_reflection=False, source_label="LLM")

    def expand_candidates(
        self,
        user_input: str,
        parsed: DomainParsedIntent,
        exclude_names: list[str],
        failed_names: list[str],
    ) -> list[DrugCandidate]:
        """Reflection: produce additional candidates after low validation rate.

        Always merges seed-derived alternatives; if LLM is available, also asks
        the LLM for a fresh set explicitly excluding the names that already
        failed openFDA drug/label validation.
        """
        existing_lower = {n.strip().lower() for n in exclude_names}
        out: list[DrugCandidate] = []
        if self.has_llm:
            try:
                out.extend(self._request_llm_candidates(
                    user_input, parsed,
                    is_reflection=True,
                    extra_payload={"exclude_names": exclude_names, "failed_names": failed_names},
                    source_label="LLM-reflection",
                ))
            except Exception:
                pass  # Reflection is best-effort; fall through to seed.
        for c in self._seed_candidates(user_input, parsed):
            if c.name.strip().lower() not in existing_lower and not any(o.name.strip().lower() == c.name.strip().lower() for o in out):
                out.append(c)
        return out[: max(2, parsed.candidate_count)]

    def _seed_candidates(self, user_input: str, parsed: DomainParsedIntent) -> list[DrugCandidate]:
        text = f"{user_input} {parsed.domain}".lower()
        matched: list[DrugCandidate] = []
        for key, item in self.seed.items():
            aliases = [str(x).lower() for x in item.get("aliases", [])]
            if key in text or any(alias and alias in text for alias in aliases):
                matched.extend(DrugCandidate(name=drug, source="domain_drug_seed.json", reason=f"匹配领域 {key}") for drug in item.get("drugs", []))
        if matched:
            return matched
        return [
            DrugCandidate(name=drug, source="domain_drug_seed.json", reason="默认公共演示候选")
            for drug in self.seed["pain"]["drugs"]
        ]


class DrugResolverTool:
    def __init__(self, openfda: OpenFDATool) -> None:
        self.openfda = openfda

    def resolve(self, candidate: DrugCandidate, run_id: str) -> tuple[DrugResolution, ApiQuery | None, str | None, dict[str, Any] | None]:
        name = candidate.name.strip()
        searches = [
            f"openfda.generic_name:{_quote(name)}",
            f"openfda.brand_name:{_quote(name)}",
            f"openfda.substance_name:{_quote(name)}",
        ]
        last_query: ApiQuery | None = None
        last_file: str | None = None
        for idx, search in enumerate(searches, start=1):
            try:
                raw, api_query, raw_file = self.openfda.search("/drug/label.json", search, 1, run_id, f"label_resolve_{_safe_label(name)}_{idx}")
            except OpenFDAError as exc:
                return (
                    DrugResolution(input_name=name, valid=False, reason=str(exc)),
                    last_query,
                    last_file,
                    None,
                )
            last_query = api_query
            last_file = raw_file
            results = raw.get("results") or []
            if results:
                label = results[0]
                openfda = label.get("openfda") or {}
                generic_names = _string_list(openfda.get("generic_name"))
                brand_names = _string_list(openfda.get("brand_name"))
                resolved = _best_resolved_name(name, generic_names, brand_names)
                generic_names = _prioritize_name(resolved, generic_names)
                summary = _label_warning_summary(label)
                return (
                    DrugResolution(
                        input_name=name,
                        valid=True,
                        resolved_name=resolved,
                        generic_names=generic_names,
                        brand_names=brand_names[:8],
                        label_warning_summary=summary,
                        reason="openFDA drug/label 返回公开标签记录",
                    ),
                    api_query,
                    raw_file,
                    raw,
                )
        return (
            DrugResolution(input_name=name, valid=False, reason="openFDA drug/label 未找到可校验标签记录"),
            last_query,
            last_file,
            None,
        )


class MultiDrugOpenFDATool:
    def __init__(self, openfda: OpenFDATool) -> None:
        self.openfda = openfda

    def fetch_events(self, resolution: DrugResolution, run_id: str, limit: int) -> tuple[dict[str, Any], ApiQuery, str]:
        names = resolution.generic_names or ([resolution.resolved_name] if resolution.resolved_name else [resolution.input_name])
        primary = names[0]
        search = f"patient.drug.openfda.generic_name:{_quote(primary)}"
        raw, api_query, raw_file = self.openfda.search("/drug/event.json", search, limit, run_id, f"event_{_safe_label(primary)}")
        if _total(raw) == 0:
            fallback = f"patient.drug.medicinalproduct:{_quote(primary.upper())}"
            raw, api_query, raw_file = self.openfda.search("/drug/event.json", fallback, limit, run_id, f"event_{_safe_label(primary)}_fallback")
        return raw, api_query, raw_file

    def fetch_drug_reaction_counts(self, drug_search: str, run_id: str, label: str) -> tuple[dict[str, int], int | None, ApiQuery, str]:
        """openFDA aggregated count of reactions for one drug.

        Returns ({reaction_pt: count, ...}, total_reports_for_drug, api_query, raw_file).
        """
        raw, api_query, raw_file = self.openfda.count(
            "/drug/event.json",
            drug_search,
            "patient.reaction.reactionmeddrapt.exact",
            run_id,
            label,
        )
        counts: dict[str, int] = {}
        for item in raw.get("results") or []:
            term = item.get("term")
            if isinstance(term, str):
                counts[term] = int(item.get("count", 0))
        total = sum(counts.values()) or None
        return counts, total, api_query, raw_file

    def fetch_global_reaction_counts(self, run_id: str) -> tuple[dict[str, int], int, ApiQuery, str]:
        """openFDA global aggregated count of reactions across ALL drugs.

        Used as the background pool denominator for PRR/ROR/IC computation.
        Cached at runtime by the caller (one call per Domain Radar run).

        Note: openFDA's count endpoint allows limit<=500 without an API key;
        limit=1000 triggers HTTP 403 API_KEY_MISSING. 500 reaction terms cover
        the long tail well enough for PV signal detection.
        """
        raw, api_query, raw_file = self.openfda.request(
            "/drug/event.json",
            {"count": "patient.reaction.reactionmeddrapt.exact", "limit": 500},
            run_id,
            "global_reaction_counts",
        )
        counts: dict[str, int] = {}
        for item in raw.get("results") or []:
            term = item.get("term")
            if isinstance(term, str):
                counts[term] = int(item.get("count", 0))
        total = sum(counts.values())
        return counts, total, api_query, raw_file


class ClinicalTrialsTool:
    BASE = "https://clinicaltrials.gov"

    def __init__(self, raw_root: str | Path) -> None:
        self.raw_root = Path(raw_root)

    def count(self, drug: str, run_id: str) -> tuple[int | None, ApiQuery, str | None]:
        params = {"query.term": drug, "pageSize": 1, "format": "json", "countTotal": "true"}
        url = f"{self.BASE}/api/v2/studies"
        display_url = f"{url}?{urlencode(params)}"
        api_query = ApiQuery(
            endpoint="/clinicaltrials/v2/studies",
            search=drug,
            limit=1,
            count="totalCount",
            skip=None,
            used_api_key=False,
            url=display_url,
        )
        try:
            response = requests.get(url, params=params, timeout=15)
            if response.status_code >= 400:
                logger.warning("ClinicalTrials non-200 for %s: status=%s", drug, response.status_code)
                return None, api_query, None
            raw = response.json()
        except Exception as exc:
            logger.warning("ClinicalTrials request failed for %s: %s", drug, exc)
            return None, api_query, None
        count = raw.get("totalCount")
        if count is None:
            count = len(raw.get("studies") or [])
        raw_file = self._save_raw(run_id, f"clinical_trials_{_safe_label(drug)}", raw)
        return int(count), api_query, raw_file

    def _save_raw(self, run_id: str, label: str, data: dict[str, Any]) -> str:
        out_dir = self.raw_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = hashlib.sha1(label.encode("utf-8")).hexdigest()[:8]
        target = out_dir / f"{label}_{suffix}.json"
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(target)


class DomainVisualizationTool:
    def __init__(self, chart_root: str | Path) -> None:
        self.chart_root = Path(chart_root)

    def create(self, run_id: str, analysis: dict[str, Any], top_n: int) -> list[ChartArtifact]:
        out_dir = self.chart_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        charts = [
            self._record_counts(out_dir, run_id, analysis),
            self._reaction_heatmap(out_dir, run_id, analysis, top_n),
            self._label_table(out_dir, run_id, analysis),
        ]
        return [chart for chart in charts if chart is not None]

    def _record_counts(self, out_dir: Path, run_id: str, analysis: dict[str, Any]) -> ChartArtifact:
        drugs = analysis.get("drugs") or []
        labels = [d["drug"] for d in drugs]
        counts = [d.get("returned_records") or 0 for d in drugs]
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.bar(labels, counts, color="#176B87")
        ax.set_ylabel("Returned openFDA event records")
        ax.set_title("Records Returned by Candidate Drug")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.22)
        fig.tight_layout()
        filename = "domain_record_counts.png"
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        return ChartArtifact(title="多药物返回记录数", kind="bar", filename=filename, url=f"/api/artifacts/{run_id}/{filename}")

    def _reaction_heatmap(self, out_dir: Path, run_id: str, analysis: dict[str, Any], top_n: int) -> ChartArtifact | None:
        drugs = analysis.get("drugs") or []
        reaction_labels: list[str] = []
        for item in analysis.get("aggregate_top_reactions") or []:
            reaction_labels.append(str(item["label"]))
        reaction_labels = reaction_labels[:top_n]
        if not drugs or not reaction_labels:
            return None
        matrix: list[list[int]] = []
        for drug in drugs:
            counts = {r["label"]: r["count"] for r in drug.get("top_reactions") or []}
            matrix.append([int(counts.get(label, 0)) for label in reaction_labels])
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu")
        ax.set_yticks(range(len(drugs)), [d["drug"] for d in drugs])
        ax.set_xticks(range(len(reaction_labels)), [label[:26] for label in reaction_labels], rotation=35, ha="right")
        ax.set_title("Reported Reaction Heatmap")
        fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
        fig.tight_layout()
        filename = "domain_reaction_heatmap.png"
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        return ChartArtifact(title="Reported reaction 热力图", kind="heatmap", filename=filename, url=f"/api/artifacts/{run_id}/{filename}")

    def _label_table(self, out_dir: Path, run_id: str, analysis: dict[str, Any]) -> ChartArtifact:
        drugs = analysis.get("drugs") or []
        fig, ax = plt.subplots(figsize=(9.5, max(2.8, 0.62 * len(drugs) + 1.2)))
        ax.axis("off")
        rows = [[d["drug"][:24], str(d.get("returned_records") or 0), (d.get("label_warning_summary") or "N/A")[:92]] for d in drugs]
        table = ax.table(cellText=rows, colLabels=["Drug", "Records", "Label warning summary"], loc="center", cellLoc="left")
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1, 1.35)
        ax.set_title("Label Warning Summary Table", pad=12)
        fig.tight_layout()
        filename = "domain_label_summary.png"
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)
        return ChartArtifact(title="标签 warning 摘要表", kind="table", filename=filename, url=f"/api/artifacts/{run_id}/{filename}")


class DomainReportWriterAgent:
    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))
        self.last_warning: str | None = None

    def write(
        self,
        user_query: str,
        parsed: DomainParsedIntent,
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any] | None = None,
        target_persona: str = "clinical_hcp",
        report_language: str = "zh-CN",
    ) -> str:
        self.last_warning = None
        if self.has_llm:
            try:
                text = self._llm_report(
                    user_query,
                    parsed,
                    analysis,
                    evidence_table,
                    external_context or {},
                    target_persona,
                    report_language,
                )
                return self._ensure_notice(text, report_language)
            except Exception as exc:
                self.last_warning = f"LLM 报告生成失败，回落到确定性模板：{type(exc).__name__}: {exc}"
                logger.warning("DomainReportWriterAgent LLM fallback: %s", exc, exc_info=True)
        return self._deterministic_report(user_query, parsed, analysis, evidence_table, report_language=report_language)

    def revise(
        self,
        previous_report: str,
        critique_issues: list[dict[str, Any]],
        fact_issues: list[dict[str, Any]],
        user_query: str,
        parsed: DomainParsedIntent,
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any] | None = None,
        target_persona: str = "clinical_hcp",
        report_language: str = "zh-CN",
    ) -> str:
        """Re-write the report once, addressing critic + fact-check findings.

        Returns the revised markdown. Falls back to `previous_report` if LLM
        unavailable or revise call fails — reflection is best-effort, never
        worse than the first draft.
        """
        if not self.has_llm or not (critique_issues or fact_issues):
            return previous_report
        try:
            return self._ensure_notice(
                self._llm_revise(
                    previous_report=previous_report,
                    critique_issues=critique_issues,
                    fact_issues=fact_issues,
                    user_query=user_query,
                    parsed=parsed,
                    analysis=analysis,
                    evidence_table=evidence_table,
                    external_context=external_context or {},
                    target_persona=target_persona,
                    report_language=report_language,
                ),
                report_language,
            )
        except Exception as exc:
            self.last_warning = f"Writer 改写失败，保留原报告：{type(exc).__name__}: {exc}"
            logger.warning("DomainReportWriterAgent revise fallback: %s", exc, exc_info=True)
            return previous_report

    def _llm_revise(
        self,
        previous_report: str,
        critique_issues: list[dict[str, Any]],
        fact_issues: list[dict[str, Any]],
        user_query: str,
        parsed: DomainParsedIntent,
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any],
        target_persona: str,
        report_language: str,
    ) -> str:
        llm = create_chat_openai(temperature=0.1, timeout=40)
        system = (
            "你是 FDA Safety Lens 的 ReportWriter 改写版。前一稿已被 ReportCritic 和 FactChecker 审查并指出若干问题，"
            "你需要**最小修改**地解决这些问题，保持原报告的结构和大段叙述风格不变。\n\n"
            "改写规则：\n"
            "  1) 优先解决 must-fix 问题；should-fix / nice-to-have 视余力处理。\n"
            "  2) FactChecker 标记的未支撑数字必须删除或改为 evidence 中真实存在的值。\n"
            "  3) 不要无理由扩写或裁剪正文；尽量保留原文措辞。\n"
            "  4) 仍然不得诊断 / 推荐用药 / 排名安全性 / 解释为因果。\n"
            "  5) 输出整篇修订后的报告 markdown，不要只输出 diff。\n"
        )
        payload = {
            "previous_report_markdown": previous_report,
            "critic_issues": critique_issues[:12],
            "fact_check_issues": fact_issues[:12],
            "user_query": user_query,
            "parsed_intent": parsed.model_dump(),
            "structured_statistics": analysis,
            "evidence_table": evidence_table[:12],
            "external_context": external_context,
            "target_persona": target_persona,
            "report_language": report_language,
        }
        return str(llm.invoke([
            ("system", system),
            ("human", json.dumps(payload, ensure_ascii=False)),
        ]).content)

    def _llm_report(
        self,
        user_query: str,
        parsed: DomainParsedIntent,
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any],
        target_persona: str,
        report_language: str,
    ) -> str:
        llm = create_chat_openai(temperature=0.2, timeout=40)
        system = (
            "你是一名医学安全调研报告作者，需要把 FDA Safety Lens 的领域药物 investigation package 写成一篇面向医学人员的调研报告，而不是后台简报、数据清单或证据表复述。"
            + PERSONA_REPORT_INSTRUCTIONS.get(target_persona, PERSONA_REPORT_INSTRUCTIONS["clinical_hcp"])
            + LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"])
            + "报告定位要更宽：无论用户举的是糖尿病还是其他领域，都要先说明该疾病/用药场景/药物类别是什么，常见治疗或使用场景是什么，本次候选药物各自是什么类型、通常处在怎样的医学语境中，以及为什么需要安全性监测；然后再进入本次 openFDA、ClinicalTrials.gov、PubMed、网页和新闻证据。"
            "报告应具备医学综述论文的行文：摘要、引言/问题背景、疾病或用药场景概述、候选药物介绍、资料与方法、结果、讨论、局限性、结论/非医疗建议提示；标题可以自然命名，不要僵硬套模板。"
            "正文必须是文章式段落。主要发现、结果、来源可信度、人工复核建议、局限性和医学解释必须写成连贯段落，禁止写成逐条数据清单，禁止逐条复述 evidence_table，禁止使用 bullet 或编号清单。"
            "背景和药物介绍可以使用通用医学知识进行概括，例如疾病定义、药物类别、常见用药场景和监测重点，但必须保持基础、审慎、非个体化；不得提供剂量、停药/换药、治疗选择排序或个人建议。"
            "结果部分必须围绕资料包里的具体内容展开，但不能只是堆积结果。必须先总结分析后的模式和含义：例如哪些结果提示人工复核优先级，哪些只是报告量差异，哪些来源能相互补充，哪些资料缺口限制了解读；然后再把候选药物校验、每个药物的总匹配数和返回记录数、top reactions（高频报告反应）、serious 字段分布、标签警告摘要、ClinicalTrials.gov 数量，以及 PubMed/Web/News 的具体标题或摘要线索作为论据写入段落。"
            "每段结果都要回答“这对使用者意味着什么”，不能只回答“查到了什么”。"
            "讨论部分要像论文讨论：综合不同药物之间的模式、解释这些模式在药物警戒中的意义、区分监管公开数据与文献/新闻背景的证据强弱，并说明哪些结论不能由这些数据推出。Source Reliability（来源可信度）要融入方法或讨论中，而不是孤立列成定义清单。"
            "写作目标是让读者读到一篇完整调研报告：先理解疾病/用药领域和候选药物，再理解数据来源和调查结果，最后形成审慎的人工复核方向。不要输出项目符号堆叠。"
            "涉及本次调查结果的判断必须锚定资料包里的数字或具体内容；通用疾病和药物背景必须清楚写成背景，不得伪装成本次检索发现。资料缺失时要说明缺口及其对解读的影响。中文版本以中文为主；必要英文术语后加中文解释。"
            "**图表引用约束**：本报告会以"
            "（一）Volcano plot（PRR vs 报告频次散点图，右上角=高频且高 PRR 的危险信号）；"
            "（二）Reaction Heatmap（药物 × 反应矩阵热图，颜色深浅代表报告条数）；"
            "（三）Forest plot（Top SDR 信号 PRR + 95% CI 误差棒）；"
            "（四）Sankey 流向图（候选药 → serious / non-serious / unknown 严重性流量）"
            "四张交互图表呈现给读者。在结果与讨论部分提到具体 PRR / 反应词 / 严重比例时，请用类似"
            "「在 Volcano plot 中位于 ...」「Forest plot 上 ... 的 95% CI ...」「Sankey 显示 ...」"
            "的方式自然引用图表，让读者把数字和视觉对应起来。报告末尾应有一段简要总结这四张图共同反映的关键模式，但不要单独列一个 bullet 清单。"
            "不得判断哪个药更安全或更适合个人；不得提供诊断、治疗、停药/换药/剂量建议；不得把报告数解释为因果关系或真实发生率。"
        )
        payload = {
            "task": "Write one unified, evidence-grounded bilingual report from this investigation package.",
            "user_query": user_query,
            "parsed_intent": parsed.model_dump(),
            "structured_statistics": analysis,
            "evidence_table": evidence_table[:18],
            "external_context": external_context,
            "source_reliability": SOURCE_RELIABILITY,
            "target_persona": target_persona,
            "persona_label": PERSONA_LABELS.get(target_persona, PERSONA_LABELS["clinical_hcp"]),
            "report_language": report_language,
            "required_notice": DOMAIN_NOTICE,
            "required_limitations": DOMAIN_LIMITATIONS,
            "writing_contract": {
                "genre": "broad investigative medical review report",
                "style": "continuous prose",
                "minimum_chinese_body_paragraphs": 8,
                "minimum_english_body_paragraphs": 6,
                "background_scope": {
                    "disease_or_domain": "Explain what the disease/domain/use scenario is and why it matters.",
                    "drug_context": "Explain what each candidate drug is at a high level, including class or typical clinical context when known.",
                    "safety_surveillance": "Explain why public safety monitoring is relevant before presenting retrieved data.",
                },
                "analysis_scope": {
                    "pattern_first": "State the synthesized pattern or implication before citing individual data points.",
                    "meaning_for_user": "Explain what the finding means for review priority, evidence strength, or information gaps.",
                    "source_relationship": "Explain whether regulatory records, labels, trial counts, literature, web, and news support or limit each other.",
                },
                "forbidden": "bullet-list findings, one bullet per drug, source-reliability glossary, evidence-table repetition",
                "allowed_bullets": "Do not use bullets in the final report. Recommendations and limitations must be prose paragraphs.",
            },
        }
        text = str(llm.invoke([("system", system), ("human", json.dumps(payload, ensure_ascii=False))]).content).strip()
        if self._looks_like_outline(text):
            text = self._rewrite_as_article(llm, text, payload, report_language)
        return text

    def _deterministic_report(
        self,
        user_query: str,
        parsed: DomainParsedIntent,
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        report_language: str = "zh-CN",
    ) -> str:
        drugs = analysis.get("drugs") or []
        totals = [item.get("total_matches") for item in drugs if item.get("total_matches") is not None]
        max_total = max(totals) if totals else None
        most_reported = next((item for item in drugs if item.get("total_matches") == max_total), None) if max_total is not None else None
        names = "、".join(item.get("drug", "未知药物") for item in drugs) or "未返回有效候选药物"
        total_records = sum(int(item.get("returned_records") or 0) for item in drugs)
        total_matches_text = "、".join(
            f"{item.get('drug')} {item.get('total_matches') if item.get('total_matches') is not None else '未提供'}"
            for item in drugs[:8]
        )
        reaction_text = "；".join(
            f"{row.get('drug')} 的高频报告反应包括 {self._zh_reactions(row.get('top_reactions') or '')}"
            for row in evidence_table[:5]
        ) or "本次未返回可展示的高频报告反应。"
        serious_text = "；".join(
            f"{item.get('drug')}：严重 {((item.get('serious_distribution') or {}).get('serious', 0))}、非严重 {((item.get('serious_distribution') or {}).get('non_serious', 0))}、未知 {((item.get('serious_distribution') or {}).get('unknown', 0))}"
            for item in drugs[:6]
        ) or "本次未返回可展示的 serious 字段分布。"
        warning_text = " ".join(
            f"{item.get('drug')} 的标签摘要显示，{self._zh_warning_summary(item.get('label_warning_summary') or '')}"
            for item in drugs[:5]
        )
        trials_text = "；".join(
            f"{row.get('drug')} {row.get('clinical_trials_count') if row.get('clinical_trials_count') is not None else '未提供'} 条"
            for row in evidence_table[:8]
        ) or "未提供 ClinicalTrials.gov 登记数量。"
        domain_context = self._broad_domain_context(user_query, parsed)
        drug_context = self._drug_context_sentence(drugs)
        zh_lines = [
            "# 中文综述报告",
            "## 摘要",
            f"本调研报告围绕“{user_query}”展开，定位不是单纯列出公开数据库命中结果，而是先建立医学背景，再解释公开安全数据。报告覆盖 {len(drugs)} 个经 openFDA 标签校验的候选药物：{names}。本次 openFDA 药品不良事件接口合计返回 {total_records} 条样本记录；各药物总匹配数依次为 {total_matches_text or '未提供'}。这些数字构成本报告的主要材料基础，但它们描述的是公开报告匹配量和本次取样结果，而不是真实发生率、因果关系或治疗选择依据。",
            "## 背景与问题定义",
            f"用户关注的领域被解析为“{self._zh_domain(parsed.domain)}”，分析重点包括 {self._zh_focus(parsed.analysis_focus)}。{domain_context} 在药物警戒语境下，这类问题适合先进行公开数据库扫描：它能够帮助医学人员识别哪些 reported reactions（报告反应）、标签警告和临床试验登记背景需要进一步复核，但不能替代病例层面的医学判断，也不能直接用于比较不同药物的个体风险。",
            "## 候选药物与使用场景概述",
            drug_context,
            "## 数据来源与方法",
            "本次检索首先使用 openFDA drug/label 对候选药物名称进行校验，并从标签资料中抽取 warning、warnings and precautions 等字段作为标签背景；随后使用 openFDA drug/event 检索每个候选药物的公开不良事件报告样本，并汇总 returned records（返回记录数）、total matches（总匹配数）、top reactions（高频报告反应）和 serious（严重性字段）分布。ClinicalTrials.gov 仅用于统计相关临床试验登记数量，PubMed、DuckDuckGo 和新闻检索则作为医学文献与公开背景线索。就来源可信度而言，openFDA 和 ClinicalTrials.gov 属于官方公开数据，适合追溯记录和登记事实；PubMed 可提供医学研究背景，但单篇摘要不能代表临床共识；网页和新闻结果覆盖面较广，却依赖具体网站质量，必须人工复核。LLM 在此只承担组织和综合资料的角色，不是事实来源。",
            "## 结果",
        ]
        if most_reported:
            zh_lines.append(f"本次结果的首要解读不是“哪一个药物更危险”，而是公开报告量和复核入口存在差异。在当前检索表达式下，{most_reported['drug']} 的 openFDA 总匹配数最高，为 {most_reported.get('total_matches')}，提示它在公开报告系统中有更多可追溯材料，适合作为后续人工复核的优先入口之一。但这个判断只关乎资料复核优先级，不构成风险排序，因为 openFDA 不良事件报告受到报告意愿、重复报告、适应证使用规模、上市时间和字段完整性的共同影响。")
        zh_lines.append(f"从报告内容综合看，高频 reported reactions（报告反应）和 serious（严重性字段）应被一起解读，而不是分别作为孤立数字。{reaction_text}；同时 serious 字段分布显示：{serious_text}。对于使用者而言，这组结果的意义在于帮助确定下一步人工审阅重点：优先回看这些高频反应对应的原始病例叙述、合并用药、基础疾病和时间关系，判断它们是否只是报告系统中的重复背景，还是需要进一步进入药物警戒讨论的主题。")
        zh_lines.append("## 标签、临床试验与外部背景")
        zh_lines.append((warning_text or "本次未抽取到可展示的标签警告摘要。") + f" ClinicalTrials.gov 登记数量方面，本次可展示结果为：{trials_text}。这些登记数量说明相关研究活动或登记线索存在，但不反映疗效、安全性结论或研究质量。")
        zh_lines.append("## 医学解读与证据强弱")
        zh_lines.append("综合来看，本报告的证据强度需要分层理解。openFDA 标签和不良事件记录具有较强的可追溯性，因此适合药物警戒初筛；不过不良事件报告本质上是报告系统中的观察性线索，缺少稳定分母，也可能存在漏报、重复、报告偏倚和字段缺失。ClinicalTrials.gov 提供的是登记事实，可帮助判断某个主题是否有临床研究活动，但登记数量不能替代研究结果。PubMed、公开网页和新闻线索若存在，应作为解释机制、监管背景或舆情背景的补充材料，而不是作为单独结论来源。")
        zh_lines.append("## 人工复核建议")
        zh_lines.append("人工复核应从 API Trace 和原始证据文件开始，先核对药品名称解析、检索字段、重复报告和缺失字段。对于高频 reported reactions（报告反应），建议进一步回看原始病例叙述、严重性字段、合并用药和基础疾病背景；标签警告摘要也应与完整标签原文、PubMed 文献类型和最新监管沟通分开解读，避免把不同等级来源混为同一证据层级。若本报告用于医学会议或内部药物警戒汇报，最终文本仍应由医学或药物警戒人员完成审阅和术语标准化。")
        zh_lines.append("## 数据局限性")
        zh_lines.append("本报告的数据局限性来自多个层面。" + " ".join(DOMAIN_LIMITATIONS) + " 因此，本报告只能作为公开数据调研和人工复核入口，不能作为因果判断、真实发生率估计或个体用药决策依据。")
        zh_lines.append("## 非医疗建议提示")
        zh_lines.append(DOMAIN_NOTICE)

        en_lines = [
            "# English Review Report",
            "## Abstract",
            f"This investigative review addresses {user_query} as a broad medical-safety topic rather than as a narrow data dump. It first frames the clinical or use context and then interprets public safety data for {len(drugs)} openFDA label-validated candidate drugs: {names}. The openFDA drug/event queries returned {total_records} sample records in total, while total matches by drug were: {total_matches_text or 'not provided'}. These figures describe public reporting volume under the current queries; they do not represent incidence, causality, or a comparative safety ranking.",
            "## Background and Question",
            f"The user question was parsed as {parsed.domain}, with emphasis on {', '.join(parsed.analysis_focus)}. {self._english_domain_context(user_query, parsed)} In a pharmacovigilance workflow, this type of public-data scan is useful for identifying which reported reactions, label warnings, and trial-registration contexts deserve manual review, but it cannot replace case-level medical assessment.",
            "## Candidate Drugs and Use Context",
            self._english_drug_context_sentence(drugs),
            "## Data Sources and Methods",
            "Candidate drugs were validated with openFDA drug/label, and warning-related label fields were extracted where available. Public adverse-event samples were then retrieved from openFDA drug/event and summarized by returned records, total matches, top reported reactions, and seriousness fields. ClinicalTrials.gov was used only for trial-registration counts, while PubMed, DuckDuckGo, and news retrieval provided background context. Source reliability was interpreted in layers: openFDA and ClinicalTrials.gov are official public data sources for traceable records and registrations; PubMed provides medical-literature context but abstracts do not equal consensus; web and news results are useful for discovery but require site-level review. The language model is not a factual source and only organizes the supplied evidence.",
            "## Results",
        ]
        if most_reported:
            en_lines.append(f"The main interpretation of the results is not that one candidate is safer or more dangerous, but that public reporting volume creates different review priorities. In this run, {most_reported['drug']} had the highest openFDA total match count, with {most_reported.get('total_matches')} matches, making it a reasonable entry point for manual pharmacovigilance review. That interpretation concerns evidence triage only, because spontaneous and regulatory reports are shaped by reporting behavior, duplicate submissions, exposure patterns, product age, and missing fields.")
        en_lines.append(f"The reaction and seriousness summaries should be interpreted together rather than as isolated counts. {reaction_text} Seriousness fields were distributed as follows: {serious_text}. For the user, the practical meaning is that these findings help prioritize review of original report narratives, concomitant therapies, underlying conditions, and temporal context before deciding whether a topic deserves deeper pharmacovigilance discussion.")
        en_lines.append("## Label and Trial Context")
        en_lines.append((warning_text or "No displayable label warning summary was extracted in this run.") + f" ClinicalTrials.gov registration counts were: {trials_text}. These counts indicate registration context only and do not establish efficacy, safety, or study quality.")
        en_lines.append("## Medical Interpretation and Strength of Evidence")
        en_lines.append("The evidence should be interpreted in layers: openFDA label and adverse-event records are traceable regulatory public data suitable for pharmacovigilance triage; ClinicalTrials.gov provides registration context only; PubMed and web/news results are background sources. Frequent reported reactions identify topics for medical review but do not establish causality, individual risk, or incidence.")
        en_lines.append("## Manual Review Recommendations")
        en_lines.append("Manual review should start with the API Trace and raw evidence files to confirm drug-name resolution, query fields, duplicates, and missing data. Frequent reported reactions should be reviewed against original case context, seriousness fields, concomitant therapy, and underlying conditions where available. Label warnings, PubMed article types, and public web or news context should be interpreted as separate evidence layers, and any medical-affairs or pharmacovigilance-facing use should receive final human medical review and terminology normalization.")
        en_lines.append("## Data Limitations")
        en_lines.append("The limitations are substantial. openFDA adverse-event reports come from spontaneous and regulatory public data and may contain underreporting, duplicate reports, reporting bias, missing fields, and inconsistent terms. Returned record counts depend on candidate drug names, openFDA fields, date ranges, limits, API availability, and data update timing, so they must not be interpreted as comparative risk. ClinicalTrials.gov counts represent public registration matches only and do not establish efficacy, safety, or study quality, while non-FDA news search is only background context and does not replace official regulatory data.")
        en_lines.append("## Non-medical Advice Notice")
        en_lines.append(
            "This report only explains public data from openFDA, ClinicalTrials.gov, and related public sources. It does not provide diagnosis, treatment advice, individualized medication advice, causality conclusions, or incidence estimates."
        )
        if report_language == "en-US":
            return "\n".join(en_lines)
        if report_language == "bilingual":
            return "\n".join(zh_lines + [""] + en_lines)
        return "\n".join(zh_lines)

    def _zh_domain(self, value: str) -> str:
        mapping = {
            "diabetes": "糖尿病用药",
            "pain": "止痛药",
            "weight loss": "减肥药",
            "hypertension": "降压药",
            "allergy": "抗过敏药",
        }
        return mapping.get(value.strip().lower(), value)

    def _broad_domain_context(self, user_query: str, parsed: DomainParsedIntent) -> str:
        text = f"{user_query} {parsed.domain}".lower()
        if "diabetes" in text or "糖尿病" in text:
            return (
                "糖尿病是一组以慢性高血糖为核心特征的代谢性疾病，临床管理通常涉及生活方式干预、血糖监测、并发症风险评估以及不同机制降糖药物的长期使用。"
                "由于糖尿病患者常合并肾功能、心血管风险、体重变化、感染风险或多药联用等问题，药物安全性监测不仅关注血糖控制相关事件，也关注胃肠道反应、低血糖、乳酸性酸中毒、泌尿生殖系统感染、胰腺相关事件、肾功能相关警示和标签禁忌等更宽泛的背景。"
            )
        if "pain" in text or "止痛" in text or "疼痛" in text:
            return "疼痛管理涉及急性疼痛、慢性疼痛、炎症性疼痛和术后疼痛等多种场景，常见药物类别包括非甾体抗炎药、对乙酰氨基酚、局部制剂以及在特定场景下使用的其他镇痛药。安全监测通常关注胃肠道、肾功能、肝功能、心血管、出血风险以及合并用药背景。"
        if "hypertension" in text or "高血压" in text or "降压" in text:
            return "高血压是常见慢性心血管风险因素，药物管理通常涉及长期治疗、合并症评估和多药联用。安全监测需要关注电解质、肾功能、血压过低、心率变化、咳嗽、水肿以及不同降压药类别的标签警示。"
        if "device" in text or "器械" in text:
            return "医疗器械安全问题通常与具体使用场景、操作者、患者条件、软件或硬件失效、召回范围和上市后事件报告有关。公开数据调研需要把事件报告、召回记录和厂商/型号信息放在同一监管背景下理解。"
        return "该问题涉及特定医学或产品安全场景，调研报告需要先理解对象本身、常见使用或暴露方式、潜在风险类型和监管监测逻辑，再解释公开数据库中的具体信号。"

    def _english_domain_context(self, user_query: str, parsed: DomainParsedIntent) -> str:
        text = f"{user_query} {parsed.domain}".lower()
        if "diabetes" in text or "糖尿病" in text:
            return (
                "Diabetes is a group of metabolic disorders characterized by chronic hyperglycemia. Its management often involves lifestyle measures, glucose monitoring, complication-risk assessment, and long-term use of drugs with different mechanisms. "
                "Safety surveillance therefore needs to look beyond glucose lowering alone and consider gastrointestinal events, hypoglycemia, lactic acidosis, genitourinary infections, pancreatic events, renal warnings, contraindications, and polypharmacy contexts."
            )
        if "pain" in text or "止痛" in text or "疼痛" in text:
            return "Pain management spans acute, chronic, inflammatory, and postoperative settings. Common medication contexts include NSAIDs, acetaminophen, topical products, and other analgesics in selected settings, with safety monitoring often focused on gastrointestinal, renal, hepatic, cardiovascular, bleeding, and concomitant-medication risks."
        if "hypertension" in text or "高血压" in text or "降压" in text:
            return "Hypertension is a common chronic cardiovascular risk factor. Drug management is usually long term and often involves comorbidity assessment or combination therapy, so safety surveillance commonly considers electrolytes, renal function, hypotension, heart-rate changes, cough, edema, and class-specific label warnings."
        if "device" in text or "器械" in text:
            return "Medical-device safety questions depend on use setting, operator factors, patient conditions, software or hardware failures, recall scope, and postmarket event reports. Public-data review should interpret event reports, recalls, manufacturer information, and model details within the same regulatory context."
        return "This question involves a specific medical or product-safety context. A useful review should first explain the object, its common use or exposure scenario, the plausible safety concerns, and the regulatory-monitoring logic before interpreting database signals."

    def _drug_context_sentence(self, drugs: list[dict[str, Any]]) -> str:
        if not drugs:
            return "本次没有可展开介绍的候选药物。"
        parts = []
        for item in drugs[:8]:
            name = str(item.get("drug") or "").lower()
            if "metformin" in name:
                parts.append("metformin（二甲双胍）通常被视为基础性口服降糖药之一，医学背景上常与胰岛素抵抗、胃肠道耐受性、肾功能评估和乳酸性酸中毒警示等主题相关")
            elif "sitagliptin" in name:
                parts.append("sitagliptin 属于 DPP-4 抑制剂类降糖药，通常放在肠促胰素通路和口服降糖联合治疗的背景中理解，安全复核时常关注胰腺相关事件、过敏反应和标签警示")
            elif "empagliflozin" in name:
                parts.append("empagliflozin 属于 SGLT2 抑制剂，常见医学背景包括经尿糖排泄降低血糖、心肾代谢获益研究语境，以及泌尿生殖系统感染、酮症酸中毒和容量状态相关安全关注")
            elif "liraglutide" in name or "semaglutide" in name:
                parts.append(f"{item.get('drug')} 属于 GLP-1 受体激动剂相关药物，常见语境包括血糖管理、体重变化、胃肠道反应以及胰腺、胆囊和标签警示等安全复核主题")
            elif item.get("drug"):
                parts.append(f"{item.get('drug')} 是本次经 openFDA 标签校验的候选药物，需要结合其适应证、药理类别、标签警告和上市后报告背景理解")
        return "本次候选药物不应只被看作数据库关键词，而应放回具体用药语境中理解。" + "；".join(parts) + "。这些介绍属于一般医学背景，不构成具体用药选择、剂量或治疗路径建议。"

    def _english_drug_context_sentence(self, drugs: list[dict[str, Any]]) -> str:
        if not drugs:
            return "No candidate drug was available for broader contextual discussion."
        parts = []
        for item in drugs[:8]:
            name = str(item.get("drug") or "").lower()
            if "metformin" in name:
                parts.append("metformin is commonly discussed as a foundational oral glucose-lowering drug, with safety context around gastrointestinal tolerability, renal assessment, and lactic-acidosis warnings")
            elif "sitagliptin" in name:
                parts.append("sitagliptin is a DPP-4 inhibitor and is usually interpreted within incretin-pathway and oral combination-therapy contexts, with review attention to pancreatic events, hypersensitivity, and label warnings")
            elif "empagliflozin" in name:
                parts.append("empagliflozin is an SGLT2 inhibitor, commonly discussed in glucose-lowering and cardio-renal-metabolic contexts, with safety attention to genitourinary infections, ketoacidosis, and volume status")
            elif "liraglutide" in name or "semaglutide" in name:
                parts.append(f"{item.get('drug')} is related to the GLP-1 receptor agonist class, often discussed in glucose management, weight change, gastrointestinal tolerability, pancreatic, gallbladder, and label-warning contexts")
            elif item.get("drug"):
                parts.append(f"{item.get('drug')} is an openFDA label-validated candidate drug that should be interpreted through its indication, pharmacologic class, label warnings, and postmarket-reporting context")
        return "The candidate drugs should not be treated as database keywords alone. " + "; ".join(parts) + ". This is general medical background and does not provide individualized treatment selection, dosing, or therapy-pathway advice."

    def _zh_focus(self, items: list[str]) -> str:
        mapping = {
            "reported reactions": "报告反应（reported reactions）",
            "reported reactions top n": "高频报告反应 Top N",
            "serious 字段分布": "严重性字段分布（serious）",
            "标签 warning 摘要": "标签警告摘要（label warnings）",
            "标签 warnings": "标签警告摘要（label warnings）",
        }
        out = []
        for item in items:
            key = item.strip().lower()
            out.append(mapping.get(key, item.replace("warning", "警告").replace("warnings", "警告")))
        return "、".join(out)

    def _zh_warning_summary(self, text: str) -> str:
        if not text:
            return "未抽取到可展示的标签警告字段。"
        field, _, raw = text.partition(":")
        field_label = {
            "boxed_warning": "黑框警告",
            "warnings": "警告",
            "warnings_and_cautions": "警告与注意事项",
            "precautions": "注意事项",
            "drug_interactions": "药物相互作用",
        }.get(field.strip(), "标签警告")
        clean = re.sub(r"\s+", " ", raw or text).strip()
        themes = []
        lower = clean.lower()
        if "lactic acidosis" in lower:
            themes.append("乳酸性酸中毒风险")
        if "hypoglycemia" in lower:
            themes.append("低血糖风险")
        if "hyperglycemia" in lower:
            themes.append("高血糖风险")
        if "thyroid c-cell tumors" in lower or "medullary thyroid carcinoma" in lower:
            themes.append("甲状腺 C 细胞肿瘤相关警告")
        if "renal" in lower:
            themes.append("肾功能相关风险")
        if "hepatic" in lower:
            themes.append("肝功能相关风险")
        if "contraindicated" in lower:
            themes.append("存在禁忌证提示")
        theme_text = "；".join(themes) if themes else "标签中包含需要关注的警告或注意事项"
        return f"{field_label}：{theme_text}。该摘要来自 openFDA 标签字段，需在正式医学或监管场景中核对完整标签原文。"

    def _zh_reactions(self, text: str) -> str:
        if not text:
            return "未返回高频报告反应。"
        mapping = {
            "Gait disturbance": "步态异常",
            "Feeling abnormal": "感觉异常",
            "Unevaluable event": "无法评价事件",
            "Fatigue": "疲乏",
            "Dry eye": "眼干",
            "Pain": "疼痛",
            "Thrombocytopenia": "血小板减少",
            "Petechiae": "瘀点",
            "Blood glucose increased": "血糖升高",
            "Weight decreased": "体重下降",
            "Asthma": "哮喘",
            "Dyspnoea": "呼吸困难",
            "Blood pressure increased": "血压升高",
            "Nausea": "恶心",
            "Vomiting": "呕吐",
            "Arthralgia": "关节痛",
            "Diarrhoea": "腹泻",
            "Abdominal pain": "腹痛",
            "Pancreatic carcinoma": "胰腺癌",
            "Osteomyelitis": "骨髓炎",
            "Pancreatitis acute": "急性胰腺炎",
            "Death": "死亡",
        }
        parts = []
        for chunk in text.split(";"):
            item = chunk.strip()
            if not item:
                continue
            label = item.rsplit("(", 1)[0].strip()
            if is_low_value_reaction(label):
                continue
            count = f"({item.rsplit('(', 1)[1]}" if "(" in item else ""
            zh = mapping.get(label)
            parts.append(f"{zh}（{label}）{count}" if zh else item)
        return "；".join(parts) or "未返回具有临床解释价值的高频报告反应。"

    def _looks_like_outline(self, text: str) -> bool:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return False
        bullet_lines = [line for line in lines if line.startswith(("- ", "* ")) or (len(line) > 2 and line[0].isdigit() and line[1] in {".", "、", ")"} and line[2] == " ")]
        content_lines = [line for line in lines if not line.startswith("#")]
        if bullet_lines:
            return True
        if len(bullet_lines) >= 12:
            return True
        if content_lines and len(bullet_lines) / max(len(content_lines), 1) > 0.32:
            return True
        for index, line in enumerate(lines):
            lower = line.lower()
            if any(head in lower for head in ["主要发现", "关键发现", "main findings", "key findings", "results"]):
                window = lines[index + 1 : index + 10]
                if sum(1 for item in window if item.startswith(("- ", "* "))) >= 3:
                    return True
        return False

    def _rewrite_as_article(self, llm: Any, text: str, evidence_package: dict[str, Any], report_language: str = "zh-CN") -> str:
        prompt = {
            "task": "把下面这个清单式领域药物安全报告重写成文章式医学安全调研报告。",
            "current_report": text,
            "evidence_package": evidence_package,
            "report_language": report_language,
            "hard_rules": [
                "保留已有事实、数字、来源名称和限制，不新增事实。",
                LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"]),
                "主要发现、结果、来源可信度和讨论必须写成连贯段落，并且先总结分析，再引用具体数据作为证据。",
                "不能停留在数据复述，要解释这些结果对使用者的复核重点、证据强弱和信息缺口意味着什么。",
                "不要一条药物写一条 bullet，不要逐条复述 evidence_table。",
                "人工复核建议和数据局限性也必须写成段落，不能用 bullet。",
                "输出 Markdown，但 Markdown 标题下面必须是段落。",
            ],
        }
        return str(
            llm.invoke(
                [
                    (
                        "system",
                        "你是医学调研报告编辑。你的工作是把清单式报告改写为完整文章，不改变事实。"
                        + LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"]),
                    ),
                    ("human", json.dumps(prompt, ensure_ascii=False)),
                ]
            ).content
        ).strip()

    def _ensure_notice(self, text: str, report_language: str = "zh-CN") -> str:
        required_terms = ["数据局限", "不提供医疗", "因果", "真实发生率"]
        if "source reliability" not in text.lower() and "来源可信度" not in text:
            text = (
                f"{text.rstrip()}\n\n## Source Reliability（来源可信度）\n"
                "本报告将来源可信度作为解释框架的一部分，而不是把所有线索视为同等证据。openFDA 属于官方监管公开数据，适合追溯不良事件、召回或标签记录，但 FAERS/MAUDE 等报告不能证明因果关系，也不能代表真实发生率。ClinicalTrials.gov 同样是官方登记来源，适合说明研究登记背景，但登记数量不能代表疗效、安全性结论或研究质量。PubMed 可提供医学文献背景，尤其适合补充机制和既有研究线索，但单篇文献或摘要不能替代全文审读和临床共识。DuckDuckGo 与新闻检索覆盖面较广，可帮助发现非 FDA 背景线索，不过可信度取决于具体网站和报道质量，必须人工复核。LLM 只用于规划和组织材料，不是事实来源。"
                + (
                    "\n\n## Source Reliability\n"
                    "This report treats source reliability as part of the interpretation rather than as a flat list of evidence. openFDA is an official regulatory public-data source and is useful for traceable adverse-event, recall, and label records, but spontaneous and regulatory reports do not prove causality or estimate incidence. ClinicalTrials.gov is authoritative for trial-registration facts, yet registration counts do not establish efficacy, safety, or study quality. PubMed provides medical-literature context, but individual abstracts cannot replace full-text appraisal or clinical consensus. DuckDuckGo and news retrieval broaden the background search, but their reliability depends on the specific website or outlet and requires manual review. The LLM is not a factual source; it only structures and synthesizes the supplied materials."
                    if report_language == "bilingual"
                    else ""
                )
            )
        if all(term in text for term in required_terms):
            if report_language == "zh-CN" or "# English Report" in text or "## Data Limitations" in text:
                return text
        suffix = (
            f"{text.rstrip()}\n\n## 数据局限性\n"
            + " ".join(DOMAIN_LIMITATIONS)
            + f"\n\n## 非医疗建议提示\n{DOMAIN_NOTICE}"
        )
        if report_language in {"en-US", "bilingual"}:
            suffix += (
                "\n\n# English Report\n## Data Limitations\nPublic safety data may contain underreporting, duplicates, reporting bias, missing fields, and inconsistent terminology.\n"
                "## Non-medical Advice Notice\nThis report does not provide diagnosis, treatment advice, individualized medication advice, causality conclusions, or incidence estimates."
            )
        return suffix

    def _source_reliability_lines(self, chinese: bool) -> list[str]:
        if chinese:
            return [
                f"- {item['source']}：{item['level']} 用途：{item['use']} 局限：{item['limits']}"
                for item in SOURCE_RELIABILITY
            ]
        return [
            f"- {item['source']}: {item['level']} Use: {item['use']} Limitation: {item['limits']}"
            for item in SOURCE_RELIABILITY
        ]


class DomainDrugRadarAgent:
    def __init__(self, raw_root: str | Path = "evidence/raw", chart_root: str | Path = "outputs/charts") -> None:
        self.raw_root = Path(raw_root)
        self.parser = DomainParserAgent()
        self.candidate_agent = DrugCandidateAgent(Path(__file__).resolve().parents[1] / "services" / "domain_drug_seed.json")
        self.openfda = OpenFDATool(raw_root=raw_root)
        self.resolver = DrugResolverTool(self.openfda)
        self.multi_openfda = MultiDrugOpenFDATool(self.openfda)
        self.trials = ClinicalTrialsTool(raw_root)
        self.news = NewsSearchTool(raw_root)
        self.web_search = DuckDuckGoSearchTool()
        self.pubmed = PubMedSearchTool()
        self.cleaner = DataCleanerTool()
        self.visualizer = DomainVisualizationTool(chart_root)
        self.writer = DomainReportWriterAgent()
        self.fact_checker = FactChecker()
        self.critic = ReportCritic()
        self.polisher = ReportPolisher()
        self.synthesizer = EvidenceSynthesizer()

    def run(self, request: dict[str, Any], on_event: Callable[[TimelineEvent], None] | None = None) -> DomainRadarResult:
        run_id = uuid.uuid4().hex[:12]
        timeline: list[TimelineEvent] = EventLog(on_event)
        api_queries: list[ApiQuery] = []
        raw_files: list[str] = []
        agents = [
            "DomainParserAgent",
            "DrugCandidateAgent",
            "DrugResolverTool",
            "CandidateReflectionAgent",
            "MultiDrugOpenFDATool",
            "ClinicalTrialsTool",
            "SignalDetectorTool",
            "NewsSearchTool",
            "DuckDuckGoSearchTool",
            "PubMedSearchTool",
            "MultiDrugAnalyzer",
            "VisualizationTool",
            "DomainReportWriterAgent",
            "FactChecker",
            "ReportCritic",
            "WriterReviseAgent",
        ]

        query = request["query"]
        timeline.append(_event("DomainParserAgent", "running", "解析疾病领域、用药场景、药物类别和分析重点。"))
        parsed = self.parser.parse(
            query,
            request.get("candidate_limit", 5),
            request.get("include_clinical_trials", True),
            self.candidate_agent.seed,
        )
        if self.parser.last_warning:
            timeline.append(_event("DomainParserAgent", "warning", self.parser.last_warning))
        timeline.append(_event("DomainParserAgent", "success", f"领域：{parsed.domain}；分析重点：{', '.join(parsed.analysis_focus)}。"))

        timeline.append(_event("DrugCandidateAgent", "running", "生成候选药物清单，并合并本地 domain_drug_seed.json。"))
        candidates = self.candidate_agent.candidates(query, parsed)
        if self.candidate_agent.last_warning:
            timeline.append(_event("DrugCandidateAgent", "warning", self.candidate_agent.last_warning))
        timeline.append(_event("DrugCandidateAgent", "success", f"生成 {len(candidates)} 个候选药物：{', '.join(c.name for c in candidates)}。"))

        timeline.append(_event("DrugResolverTool", "running", "使用 openFDA drug/label 校验候选药物，并抽取 generic/brand name。"))
        resolutions: list[DrugResolution] = []
        label_raw_by_name: dict[str, dict[str, Any]] = {}
        label_query_by_name: dict[str, str] = {}

        def _resolve_batch(batch: list[DrugCandidate]) -> None:
            for candidate in batch:
                if any(r.input_name == candidate.name for r in resolutions):
                    continue  # already attempted in a previous round
                resolution, api_query, raw_file, label_raw = self.resolver.resolve(candidate, run_id)
                resolutions.append(resolution)
                if api_query:
                    api_queries.append(api_query)
                    label_query_by_name[resolution.input_name] = api_query.search
                if raw_file:
                    raw_files.append(raw_file)
                if label_raw and resolution.resolved_name:
                    label_raw_by_name[resolution.input_name] = label_raw

        _resolve_batch(candidates)
        valid = [item for item in resolutions if item.valid]

        # ----- Reflection: candidate expansion when validation rate is low -----
        # If less than 50% of candidates were validated by openFDA drug/label,
        # ask the candidate agent for a fresh batch (max 1 expansion round).
        validation_rate = len(valid) / len(resolutions) if resolutions else 0.0
        if validation_rate < 0.5 and len(resolutions) >= 2:
            timeline.append(_event(
                "CandidateReflectionAgent",
                "running",
                f"候选药物校验通过率仅 {len(valid)}/{len(resolutions)} ({validation_rate:.0%})，触发反思扩候选。",
            ))
            # Tell the candidate agent which names already failed so it picks differently.
            failed_names = [r.input_name for r in resolutions if not r.valid]
            try:
                expanded = self.candidate_agent.expand_candidates(
                    query, parsed, exclude_names=[c.name for c in candidates], failed_names=failed_names,
                )
            except Exception as exc:
                expanded = []
                timeline.append(_event(
                    "CandidateReflectionAgent",
                    "warning",
                    f"扩候选失败：{type(exc).__name__}: {exc}",
                ))
            if expanded:
                timeline.append(_event(
                    "CandidateReflectionAgent",
                    "success",
                    f"补充 {len(expanded)} 个新候选：{', '.join(c.name for c in expanded)}。",
                ))
                candidates = candidates + expanded
                _resolve_batch(expanded)
                valid = [item for item in resolutions if item.valid]
                timeline.append(_event(
                    "DrugResolverTool",
                    "success",
                    f"扩展后校验通过 {len(valid)} / {len(resolutions)} 个候选药物。",
                ))
            else:
                timeline.append(_event(
                    "CandidateReflectionAgent",
                    "warning",
                    "未能产生新候选，跳过扩候选。",
                ))
        else:
            timeline.append(_event("DrugResolverTool", "success" if valid else "error", f"校验通过 {len(valid)} / {len(resolutions)} 个候选药物。"))

        if not valid:
            raise RuntimeError("openFDA drug/label 未能校验任何候选药物，无法生成领域雷达报告。")

        metrics: list[DomainDrugMetric] = []
        timeline.append(_event("MultiDrugOpenFDATool", "running", "对每个已校验药物调用 openFDA drug/event 查询公开不良事件报告。"))
        for resolution in valid:
            raw, event_query, raw_file = self.multi_openfda.fetch_events(resolution, run_id, request.get("limit_per_drug", 50))
            api_queries.append(event_query)
            raw_files.append(raw_file)
            rows = self.cleaner.drug_events(raw).to_dict(orient="records")
            trials_count: int | None = None
            if parsed.include_clinical_trials:
                timeline.append(_event("ClinicalTrialsTool", "running", f"查询 ClinicalTrials.gov 中 {resolution.resolved_name or resolution.input_name} 的登记数。"))
                trials_count, trials_query, trials_file = self.trials.count(resolution.resolved_name or resolution.input_name, run_id)
                api_queries.append(trials_query)
                if trials_file:
                    raw_files.append(trials_file)
                if trials_count is None:
                    timeline.append(_event("ClinicalTrialsTool", "warning", f"{resolution.resolved_name or resolution.input_name} 临床试验登记数查询失败或无返回。"))
                else:
                    timeline.append(_event("ClinicalTrialsTool", "success", f"{resolution.resolved_name or resolution.input_name}: 临床试验登记 {trials_count} 项。", trials_file))
            metric = DomainDrugMetric(
                drug=resolution.resolved_name or resolution.input_name,
                input_name=resolution.input_name,
                returned_records=len(raw.get("results") or []),
                total_matches=_total(raw),
                top_reactions=_top_reactions(rows, request.get("top_n", 8)),
                serious_distribution=_serious_distribution(rows),
                label_warning_summary=resolution.label_warning_summary,
                clinical_trials_count=trials_count,
                event_query=event_query.search,
                label_query=label_query_by_name.get(resolution.input_name, ""),
            )
            metrics.append(metric)
            timeline.append(
                _event(
                    "MultiDrugOpenFDATool",
                    "success",
                    f"{metric.drug}: event 返回 {metric.returned_records} 条；总匹配数 {metric.total_matches}。",
                )
            )

        timeline.append(_event("MultiDrugAnalyzer", "running", "汇总多药物返回记录数、reported reactions、serious 字段和标签摘要。"))
        analysis = self._analysis(metrics)
        evidence_table = self._evidence_table(metrics)
        timeline.append(_event("MultiDrugAnalyzer", "success", f"完成 {len(metrics)} 个药物的多维统计。"))

        self._run_signal_detection(metrics, run_id, timeline, api_queries, raw_files)

        charts = self.visualizer.create(run_id, analysis, request.get("top_n", 8))
        for chart in charts:
            timeline.append(_event("VisualizationTool", "success", f"{chart.title}: {chart.filename}", chart.filename))

        news_articles: list[NewsArticle] = []
        timeline.append(_event("NewsSearchTool", "running", "检索非 fda.gov 新闻来源，补充领域背景线索。"))
        news_query = self._news_query(query, metrics)
        try:
            news_articles, news_query_detail, news_file = self.news.search(news_query, run_id, limit=10)
            api_queries.append(news_query_detail)
            raw_files.append(news_file)
            timeline.append(_event("NewsSearchTool", "success", f"返回 {len(news_articles)} 条非 fda.gov 新闻线索。", news_file))
        except NewsSearchError as exc:
            timeline.append(_event("NewsSearchTool", "warning", str(exc)))

        web_results: list[WebSearchResult] = []
        pubmed_articles: list[PubMedArticle] = []
        external_query = self._external_context_query(query, metrics)
        pubmed_query = self._pubmed_context_query(query, metrics)
        timeline.append(_event("DuckDuckGoSearchTool", "running", "检索非 fda.gov 公开网页线索，用于补充综述背景。"))
        try:
            web_results = self.web_search.search(external_query, limit=8)
            timeline.append(_event("DuckDuckGoSearchTool", "success", f"返回 {len(web_results)} 条公开网页线索。"))
        except WebSearchError as exc:
            timeline.append(_event("DuckDuckGoSearchTool", "warning", str(exc)))

        timeline.append(_event("PubMedSearchTool", "running", "检索 PubMed 文献摘要，用于补充医学文献背景。"))
        try:
            pubmed_articles = self.pubmed.search(pubmed_query, limit=6)
            timeline.append(_event("PubMedSearchTool", "success", f"返回 {len(pubmed_articles)} 篇 PubMed 文献线索。"))
        except PubMedSearchError as exc:
            timeline.append(_event("PubMedSearchTool", "warning", str(exc)))

        timeline.append(_event("DomainReportWriterAgent", "running", "将 openFDA、标签、临床试验、新闻、网页和 PubMed 资料统一写成中英双语综述。"))
        try:
            report = self.writer.write(
                query,
                parsed,
                analysis,
                evidence_table,
                external_context={
                    "news_articles": [item.model_dump() for item in news_articles[:10]],
                    "web_results": [item.model_dump() for item in web_results[:8]],
                    "pubmed_articles": [item.model_dump() for item in pubmed_articles[:8]],
                    "api_queries": [item.model_dump() for item in api_queries[:14]],
                    "raw_evidence_files": raw_files[:14],
                },
                target_persona=request.get("target_persona", "clinical_hcp"),
                report_language=request.get("report_language", "zh-CN"),
            )
        except Exception as exc:
            raise RuntimeError(humanize_llm_error(exc)) from exc
        if self.writer.last_warning:
            timeline.append(_event("DomainReportWriterAgent", "warning", self.writer.last_warning))
        timeline.append(_event("DomainReportWriterAgent", "success", "报告已基于本次调查资料统一撰写，并包含来源可信度、局限性和非医疗建议提示。"))

        # ----- Multi-agent verification: FactChecker + ReportCritic + (optional) revise -----
        verification_facts = {
            "drug_metrics": [m.model_dump() for m in metrics],
            "analysis": analysis,
            "evidence_table": evidence_table,
            "api_queries": [q.model_dump() for q in api_queries],
        }
        timeline.append(_event("FactChecker", "running", "扫描报告中的数字声明，逐条比对 drug_metrics / signal_summary / api_queries 等证据。"))
        fact_result = self.fact_checker.check(report, verification_facts)
        fact_status = "warning" if fact_result.issues else "success"
        timeline.append(_event(
            "FactChecker", fact_status,
            f"提取 {fact_result.n_numbers_extracted} 个数字，{fact_result.n_numbers_supported} 有支持，"
            f"标记 {len(fact_result.issues)} 条未支撑（支持率 {fact_result.support_rate:.0%}）。",
        ))

        evidence_summary_for_critic = {
            "drug_metrics_brief": [
                {
                    "drug": m.drug,
                    "returned_records": m.returned_records,
                    "total_matches": m.total_matches,
                    "top_reactions": m.top_reactions[:5],
                    "label_warning_summary": (m.label_warning_summary or "")[:280],
                    "signal_summary": m.signal_summary,
                }
                for m in metrics
            ],
            "evidence_table_first_rows": evidence_table[:8],
            "external_context_keys": list((external_keys := {
                "news_count": len(news_articles),
                "web_count": len(web_results),
                "pubmed_count": len(pubmed_articles),
            }).keys()),
            "external_counts": external_keys,
        }
        timeline.append(_event("ReportCritic", "running", "调用 LLM 评审报告：检查无证据声称、过强表述、必备章节、安全边界。"))
        critique = self.critic.critique(
            report,
            evidence_summary_for_critic,
            target_persona=request.get("target_persona", "clinical_hcp"),
        )
        critic_status = "warning" if critique.must_fix_count else "success"
        timeline.append(_event(
            "ReportCritic", critic_status,
            f"评审打分 {critique.overall_score}/10，标记 {len(critique.issues)} 条 issue（其中 {critique.must_fix_count} must-fix）。"
            + (f" 摘要：{critique.summary[:120]}" if critique.summary else ""),
        ))

        # Trigger one revise pass if critic raised must-fix or fact-checker found high-severity issues.
        high_severity_facts = [i for i in fact_result.issues if i.severity == "high"]
        if critique.must_fix_count > 0 or high_severity_facts:
            timeline.append(_event(
                "WriterReviseAgent", "running",
                f"基于 critic must-fix={critique.must_fix_count} + 高严重 fact-issue={len(high_severity_facts)}，进入 1 轮改写。",
            ))
            revised = self.writer.revise(
                previous_report=report,
                critique_issues=[i.to_dict() for i in critique.issues],
                fact_issues=[i.to_dict() for i in fact_result.issues],
                user_query=query,
                parsed=parsed,
                analysis=analysis,
                evidence_table=evidence_table,
                external_context={
                    "news_articles": [item.model_dump() for item in news_articles[:8]],
                    "web_results": [item.model_dump() for item in web_results[:8]],
                    "pubmed_articles": [item.model_dump() for item in pubmed_articles[:8]],
                },
                target_persona=request.get("target_persona", "clinical_hcp"),
                report_language=request.get("report_language", "zh-CN"),
            )
            if revised and revised != report:
                timeline.append(_event("WriterReviseAgent", "success", f"改写完成，新报告长度 {len(revised)} 字符。"))
                report = revised
                # Re-run fact-checker on the revised report so the timeline reflects final state.
                fact_result = self.fact_checker.check(report, verification_facts)
                timeline.append(_event(
                    "FactChecker", "success" if not fact_result.issues else "warning",
                    f"改写后复核：{fact_result.n_numbers_supported}/{fact_result.n_numbers_extracted} 数字有支持。",
                ))
            else:
                timeline.append(_event("WriterReviseAgent", "warning", "改写未变更报告（LLM 不可用或回落到原稿）。"))
        else:
            timeline.append(_event("WriterReviseAgent", "success", "未触发改写（critic 无 must-fix 且 fact-checker 无高严重问题）。"))

        verification_payload = {
            "fact_check": fact_result.to_dict(),
            "critique": critique.to_dict(),
        }

        customer_insights = self.synthesizer.for_domain(
            query,
            metrics,
            news_articles,
            web_results,
            pubmed_articles,
            request.get("target_persona", "clinical_hcp"),
        )
        report = self.synthesizer.prepend_report_section(report, customer_insights)
        timeline.append(_event("ReportPolisher", "running", "将第一轮事实草稿二次改写为更易读的客户报告。"))
        report, polish_error = self.polisher.polish(
            report,
            customer_insights,
            target_persona=request.get("target_persona", "clinical_hcp"),
            report_language=request.get("report_language", "zh-CN"),
        )
        if polish_error:
            timeline.append(_event("ReportPolisher", "warning", f"润色失败，保留事实草稿：{polish_error}"))
        else:
            timeline.append(_event("ReportPolisher", "success", "已完成客户可读报告润色。"))

        return DomainRadarResult(
            run_id=run_id,
            user_query=query,
            parsed_intent=parsed,
            agents=agents,
            candidates=candidates,
            resolutions=resolutions,
            drug_metrics=metrics,
            api_queries=api_queries,
            timeline=timeline,
            charts=charts,
            evidence_table=evidence_table,
            limitations=DOMAIN_LIMITATIONS,
            safety_notice=DOMAIN_NOTICE,
            report_markdown=report,
            analysis=analysis,
            raw_evidence_files=raw_files,
            customer_insights=customer_insights,
            verification=verification_payload,
            news_articles=news_articles,
            web_results=web_results,
            pubmed_articles=pubmed_articles,
        )

    def _run_signal_detection(
        self,
        metrics: list[DomainDrugMetric],
        run_id: str,
        timeline: list[TimelineEvent],
        api_queries: list[ApiQuery],
        raw_files: list[str],
    ) -> None:
        """Compute PRR / ROR / IC disproportionality for each drug.

        Mutates the metrics in-place (`disproportionality_signals` and
        `signal_summary`) and appends openFDA API artefacts + timeline events
        to the run-scoped accumulators. Failures degrade gracefully — the run
        continues without signals.
        """
        timeline.append(_event(
            "SignalDetectorTool",
            "running",
            "调用 openFDA count 端点获取每药全反应频次和全局背景频次，计算 PRR / ROR / IC + 95% CI，应用 EMA / Lareb / WHO-UMC 信号阈值。",
        ))
        try:
            global_counts, global_total, global_q, global_file = self.multi_openfda.fetch_global_reaction_counts(run_id)
        except OpenFDAError as exc:
            timeline.append(_event("SignalDetectorTool", "warning", f"信号检测部分失败，报告将不包含 PRR/ROR/IC：{exc}"))
            return
        except Exception as exc:
            timeline.append(_event("SignalDetectorTool", "warning", f"信号检测异常，报告将不包含 PRR/ROR/IC：{type(exc).__name__}: {exc}"))
            return

        api_queries.append(global_q)
        raw_files.append(global_file)
        timeline.append(_event(
            "SignalDetectorTool",
            "success",
            f"全局背景频次拉取完成：{len(global_counts)} 个反应词，累计 {global_total} 条报告记录。",
            global_file,
        ))
        for metric in metrics:
            self._signal_for_metric(
                metric, run_id, timeline, api_queries, raw_files,
                global_counts=global_counts, global_total=global_total,
            )

    def _signal_for_metric(
        self,
        metric: DomainDrugMetric,
        run_id: str,
        timeline: list[TimelineEvent],
        api_queries: list[ApiQuery],
        raw_files: list[str],
        *,
        global_counts: dict[str, int],
        global_total: int,
    ) -> None:
        if not metric.event_query:
            return
        try:
            drug_counts, drug_total, drug_q, drug_file = self.multi_openfda.fetch_drug_reaction_counts(
                metric.event_query, run_id, f"reaction_count_{_safe_label(metric.drug)}"
            )
        except OpenFDAError as exc:
            timeline.append(_event(
                "SignalDetectorTool", "warning",
                f"{metric.drug}: openFDA 反应频次查询失败：{exc}",
            ))
            return

        api_queries.append(drug_q)
        raw_files.append(drug_file)
        if not drug_counts or not drug_total:
            timeline.append(_event(
                "SignalDetectorTool", "warning",
                f"{metric.drug}: openFDA 返回的反应频次为空，跳过 disproportionality 计算。",
            ))
            return

        signals = detect_drug_signals(
            drug=metric.drug,
            drug_reaction_counts=drug_counts,
            drug_total_reports=drug_total,
            background_reaction_counts=global_counts,
            background_total_reports=global_total,
            min_a=3,
        )
        metric.disproportionality_signals = [s.to_dict() for s in signals[:30]]
        hit = [s for s in signals if s.is_signal]
        metric.signal_summary = {
            "n_reactions_evaluated": len(signals),
            "n_signals": len(hit),
            "top_signal_reaction": hit[0].reaction if hit else None,
            "top_signal_prr": hit[0].prr if hit else None,
            "top_signal_ic": hit[0].ic if hit else None,
            "drug_total_reports_used": drug_total,
            "background_total_reports_used": global_total,
        }
        top_str = "；".join(
            f"{s.reaction}(PRR={s.prr:.2f}, IC={s.ic:.2f})"
            for s in hit[:3]
            if s.prr is not None and s.ic is not None
        )
        timeline.append(_event(
            "SignalDetectorTool", "success",
            f"{metric.drug}: 评估 {len(signals)} 个反应，触发 {len(hit)} 条 SDR 信号。{('Top: ' + top_str) if top_str else ''}",
            drug_file,
        ))

    def _analysis(self, metrics: list[DomainDrugMetric]) -> dict[str, Any]:
        aggregate_counter: Counter[str] = Counter()
        for metric in metrics:
            for item in metric.top_reactions:
                aggregate_counter[str(item["label"])] += int(item["count"])
        return {
            "drugs": [metric.model_dump() for metric in metrics],
            "aggregate_top_reactions": [{"label": k, "count": v} for k, v in aggregate_counter.most_common(15)],
            "notice": DOMAIN_NOTICE,
        }

    def _evidence_table(self, metrics: list[DomainDrugMetric]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for metric in metrics:
            serious = metric.serious_distribution
            rows.append(
                {
                    "drug": metric.drug,
                    "input_name": metric.input_name,
                    "returned_records": metric.returned_records,
                    "total_matches": metric.total_matches,
                    "top_reactions": self.writer._zh_reactions("; ".join(f"{x['label']} ({x['count']})" for x in metric.top_reactions[:5])),
                    "serious_distribution": f"严重报告={serious.get('serious', 0)}，非严重报告={serious.get('non_serious', 0)}，未知={serious.get('unknown', 0)}",
                    "label_warning_summary": self.writer._zh_warning_summary(metric.label_warning_summary),
                    "clinical_trials_count": metric.clinical_trials_count,
                }
            )
        return rows

    def _news_query(self, query: str, metrics: list[DomainDrugMetric]) -> str:
        drugs = " ".join(metric.drug for metric in metrics[:3])
        return f"{self._english_context_query(query)} {drugs} safety adverse events recall"

    def _external_context_query(self, query: str, metrics: list[DomainDrugMetric]) -> str:
        drugs = " ".join(metric.drug for metric in metrics[:3])
        return f"{self._english_context_query(query)} {drugs} safety adverse events warnings"

    def _pubmed_context_query(self, query: str, metrics: list[DomainDrugMetric]) -> str:
        context = self._english_context_query(query)
        if context != query:
            return f"{context} safety adverse events pharmacovigilance"
        drugs = " OR ".join(metric.drug for metric in metrics[:3])
        return f"({drugs}) safety adverse events" if drugs else f"{context} safety adverse events"

    def _english_context_query(self, query: str) -> str:
        text = query.lower()
        if "糖尿病" in text or "diabetes" in text or "降糖" in text or "血糖" in text:
            return "diabetes medications"
        if "止痛" in text or "疼痛" in text or "pain" in text:
            return "pain medications"
        if "减肥" in text or "weight" in text or "obesity" in text:
            return "weight loss medications"
        if "高血压" in text or "降压" in text or "hypertension" in text:
            return "hypertension medications"
        if "过敏" in text or "allergy" in text:
            return "allergy medications"
        cleaned = re.sub(r"[\u4e00-\u9fff]+", " ", query)
        cleaned = " ".join(cleaned.split())
        return cleaned or "medication safety"

    def _append_news_section(self, report: str, articles: list[NewsArticle]) -> str:
        lines = ["", "## 非 FDA 新闻背景线索"]
        if not articles:
            lines.append("本次未检索到可展示的非 fda.gov 新闻线索。因此，监管外背景信息不足，报告不应把新闻缺失解释为不存在公共关注，而应继续以 openFDA、ClinicalTrials.gov、PubMed 或其他已返回材料为主。")
        else:
            refs = []
            for item in articles[:8]:
                meta = "；".join(part for part in [item.domain, item.published_at] if part)
                suffix = f"（{meta}）" if meta else ""
                refs.append(f"[{item.title}]({item.url}){suffix}")
            lines.append(f"本次新闻检索返回 {len(articles)} 条非 fda.gov 背景线索，其中可优先复核的报道包括：" + "；".join(refs) + "。这些报道只适合帮助理解公共讨论和监管外背景，不参与安全性排名、因果关系或个体用药判断。")
        return f"{report.rstrip()}\n" + "\n".join(lines)

    def _append_external_context_section(
        self,
        report: str,
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
    ) -> str:
        lines = ["", "## 公开网页与 PubMed 文献线索综述"]
        if not web_results and not pubmed_articles:
            lines.append("本次未检索到可展示的 DuckDuckGo 网页线索或 PubMed 文献线索，因此外部背景证据不足。报告中的判断应更多回到 openFDA 原始证据、ClinicalTrials.gov 登记事实和可追溯查询记录。")
        if web_results:
            refs = []
            for item in web_results[:8]:
                snippet = f"：{item.snippet[:180]}" if item.snippet else ""
                refs.append(f"[{item.title}]({item.url})（{item.domain}）{snippet}")
            lines.append("DuckDuckGo 公开网页检索提供了监管外背景线索，包括" + "；".join(refs) + "。这些页面适合发现进一步复核方向，但可信度取决于具体网站。")
        if pubmed_articles:
            refs = []
            for item in pubmed_articles[:6]:
                meta = "，".join(part for part in [item.journal, item.published_year, f"PMID {item.pmid}"] if part)
                abstract = f"：{item.abstract[:220]}" if item.abstract else ""
                refs.append(f"[{item.title}]({item.url})（{meta}）{abstract}")
            lines.append("PubMed 文献检索提供了医学背景线索，包括" + "；".join(refs) + "。这些文献需要结合全文和研究设计审读，不能替代 openFDA 原始证据，也不能单独支持诊断、用药建议、发生率或因果结论。")
        return f"{report.rstrip()}\n" + "\n".join(lines)


def _safe_label(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower())[:48] or "drug"


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value if x]
    if value:
        return [str(value)]
    return []


def _best_resolved_name(input_name: str, generic_names: list[str], brand_names: list[str]) -> str:
    lowered = input_name.lower()
    for value in generic_names + brand_names:
        if value.lower() == lowered:
            return value
    for value in generic_names:
        if lowered in value.lower():
            return input_name
    return (generic_names or brand_names or [input_name])[0]


def _prioritize_name(name: str, values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in [name, *values]:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(value)
    return ordered


def _label_warning_summary(label: dict[str, Any]) -> str:
    fields = [
        "boxed_warning",
        "warnings",
        "warnings_and_cautions",
        "precautions",
        "drug_interactions",
    ]
    parts: list[str] = []
    for field in fields:
        values = _string_list(label.get(field))
        if values:
            text = re.sub(r"\s+", " ", values[0]).strip()
            parts.append(f"{field}: {text}")
        if len(" ".join(parts)) > 520:
            break
    summary = " ".join(parts)
    return summary[:680] if summary else "openFDA label 未提供可抽取的 warning/precaution 摘要字段。"
