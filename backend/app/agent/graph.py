from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from app.config import load_env
from app.models import ApiQuery, ChartArtifact, NewsArticle, PubMedArticle, QuerySummary, SafetyBriefResult, TimelineEvent, WebSearchResult
from app.services.analyzer import AnalyzerTool
from app.services.cleaner import DataCleanerTool
from app.services.evidence_synthesizer import EvidenceSynthesizer
from app.services.openfda import OpenFDAError, OpenFDATool
from app.services.news_search import NewsSearchError, NewsSearchTool
from app.services.query_builder import BuiltQuery, QueryBuilderTool
from app.services.fact_checker import FactChecker
from app.services.report_critic import ReportCritic
from app.services.report_polisher import ReportPolisher
from app.services.report_writer import ReportWriterAgent
from app.services.router import QueryRouterAgent
from app.services.pubmed import PubMedSearchError, PubMedSearchTool
from app.services.web_search import DuckDuckGoSearchTool, WebSearchError
from app.services.visualizer import VisualizationTool


class LensState(TypedDict, total=False):
    request: dict[str, Any]
    run_id: str
    mode: str
    route_confidence: float
    route_reasons: list[str]
    built_query: BuiltQuery
    raw: dict[str, Any]
    df: pd.DataFrame
    analysis: dict[str, Any]
    charts: list[ChartArtifact]
    report_markdown: str
    findings: list[str]
    limitations: list[str]
    safety_notice: str
    news_articles: list[NewsArticle]
    web_results: list[WebSearchResult]
    pubmed_articles: list[PubMedArticle]
    customer_insights: dict[str, Any]
    api_queries: list[ApiQuery]
    raw_files: list[str]
    timeline: list[TimelineEvent]
    result: SafetyBriefResult | dict[str, Any]
    # Reflection state — used by the LangGraph reflection loop on `fetch`
    fetch_attempt: int
    rewrite_history: list[str]
    fatal_error: str
    # Multi-agent verification state
    fact_check: dict[str, Any]
    critique: dict[str, Any]
    revised: bool


def _event(step: str, status: str, detail: str, artifact: str | None = None) -> TimelineEvent:
    return TimelineEvent(step=step, status=status, detail=detail, artifact=artifact)


class EventLog(list[TimelineEvent]):
    def __init__(self, on_event: Callable[[TimelineEvent], None] | None = None) -> None:
        super().__init__()
        self.on_event = on_event

    def append(self, event: TimelineEvent) -> None:
        super().append(event)
        if self.on_event:
            self.on_event(event)


def _total(raw: dict[str, Any]) -> int | None:
    return (((raw.get("meta") or {}).get("results") or {}).get("total"))


def _evidence(mode: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    rows: list[dict[str, Any]] = []
    for _, row in df.head(25).iterrows():
        if mode == "drug":
            rows.append(
                {
                    "record_id": row.get("safetyreportid"),
                    "date": row.get("receivedate"),
                    "product": ", ".join(row.get("medicinal_products") or row.get("generic_names") or row.get("brand_names") or []),
                    "detail": ", ".join(row.get("reactions") or [])[:240],
                    "category": "serious" if str(row.get("serious")) == "1" else "non-serious/unknown",
                }
            )
        elif mode in {"food", "device_recall"}:
            rows.append(
                {
                    "record_id": row.get("recall_number"),
                    "date": row.get("report_date"),
                    "product": row.get("product_description"),
                    "detail": row.get("reason_for_recall"),
                    "category": row.get("classification"),
                }
            )
        else:
            rows.append(
                {
                    "record_id": row.get("mdr_report_key"),
                    "date": row.get("date_received"),
                    "product": row.get("generic_name"),
                    "detail": row.get("text_summary") or row.get("event_type"),
                    "category": row.get("event_type"),
                }
            )
    return rows


class FDASafetyLensAgent:
    def __init__(self, raw_root: str | Path = "evidence/raw", chart_root: str | Path = "outputs/charts") -> None:
        load_env()
        self.router = QueryRouterAgent()
        self.builder = QueryBuilderTool()
        self.openfda = OpenFDATool(raw_root=raw_root)
        self.news = NewsSearchTool(raw_root=raw_root)
        self.web_search = DuckDuckGoSearchTool()
        self.pubmed = PubMedSearchTool()
        self.cleaner = DataCleanerTool()
        self.analyzer = AnalyzerTool()
        self.visualizer = VisualizationTool(chart_root=chart_root)
        self.writer = ReportWriterAgent()
        self.fact_checker = FactChecker()
        self.critic = ReportCritic()
        self.polisher = ReportPolisher()
        self.synthesizer = EvidenceSynthesizer()
        self.graph = self._build_graph()

    MAX_FETCH_ATTEMPTS = 3  # initial + up to 2 reflection rewrites

    def run(self, request: dict[str, Any], on_event: Callable[[TimelineEvent], None] | None = None) -> SafetyBriefResult | dict[str, Any]:
        run_id = uuid.uuid4().hex[:12]
        state: LensState = {
            "request": request,
            "run_id": run_id,
            "api_queries": [],
            "raw_files": [],
            "timeline": EventLog(on_event),
            "fetch_attempt": 0,
            "rewrite_history": [],
        }
        try:
            # LangGraph drives the entire flow. Reflection (query rewrite on
            # zero results) is encoded as a conditional edge after `fetch`.
            final_state = self.graph.invoke(state, config={"recursion_limit": 30})
        except Exception as exc:
            state["timeline"].append(_event("AgentRuntime", "error", str(exc)))
            state["result"] = {
                "run_id": run_id,
                "mode": "error",
                "timeline": [e.model_dump() for e in state["timeline"]],
                "message": str(exc),
            }
            final_state = state
        return final_state["result"]

    def _build_graph(self):
        graph = StateGraph(LensState)
        graph.add_node("route", self._route)
        graph.add_node("build_query", self._build_query)
        graph.add_node("fetch", self._fetch)
        graph.add_node("query_rewrite", self._query_rewrite)
        graph.add_node("clean", self._clean)
        graph.add_node("analyze", self._analyze)
        graph.add_node("visualize", self._visualize)
        graph.add_node("fetch_news", self._fetch_news)
        graph.add_node("fetch_web_and_pubmed", self._fetch_web_and_pubmed)
        graph.add_node("write_report", self._write_report)
        graph.add_node("finalize", self._finalize)
        graph.set_entry_point("route")
        graph.add_conditional_edges("route", self._after_route, {"ambiguous": "finalize", "ok": "build_query"})
        graph.add_edge("build_query", "fetch")
        # Reflection loop: zero-result openFDA → rewrite → re-fetch (max 2 retries)
        graph.add_conditional_edges("fetch", self._after_fetch, {
            "rewrite": "query_rewrite",
            "proceed": "clean",
        })
        graph.add_edge("query_rewrite", "fetch")
        graph.add_edge("clean", "analyze")
        graph.add_edge("analyze", "visualize")
        graph.add_edge("visualize", "fetch_news")
        graph.add_edge("fetch_news", "fetch_web_and_pubmed")
        graph.add_edge("fetch_web_and_pubmed", "write_report")
        # Multi-agent verification: writer → fact_check + critic → maybe revise → finalize
        graph.add_node("fact_check", self._fact_check)
        graph.add_node("critic", self._critic)
        graph.add_node("revise_report", self._revise_report)
        graph.add_edge("write_report", "fact_check")
        graph.add_edge("fact_check", "critic")
        graph.add_conditional_edges("critic", self._after_critic, {
            "revise": "revise_report",
            "proceed": "finalize",
        })
        graph.add_edge("revise_report", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    # ---- reflection: decide whether to rewrite the query or proceed ----

    def _after_fetch(self, state: LensState) -> str:
        raw = state.get("raw") or {}
        returned = len(raw.get("results") or [])
        attempt = state.get("fetch_attempt", 1)
        if returned == 0 and attempt < self.MAX_FETCH_ATTEMPTS:
            return "rewrite"
        return "proceed"

    def _query_rewrite(self, state: LensState) -> LensState:
        """LLM-driven query rewrite when openFDA returns zero results.

        Uses the same prompt-builder LLM but asks for a relaxed/normalized
        search expression. If LLM is unavailable or fails, falls back to a
        deterministic pattern (drop date filters, swap brand→generic, etc.).
        """
        req = state["request"]
        built = state.get("built_query")
        history = state.get("rewrite_history") or []
        history.append(built.search if built else req.get("query", ""))
        state["rewrite_history"] = history

        new_query, strategy = self._rewrite_search_query(req["query"], state["mode"], history)
        if not new_query or new_query == req["query"]:
            state["timeline"].append(_event(
                "QueryRewriteAgent", "warning",
                f"无法生成新的检索表达式（策略：{strategy}），将以空结果继续。",
            ))
            return state

        # Replace the user's effective query for the next build_query call.
        state["request"] = {**req, "query": new_query}
        state["timeline"].append(_event(
            "QueryRewriteAgent", "success",
            f"openFDA 返回 0 条记录，第 {state.get('fetch_attempt', 1)} 次反思：改写查询 [{strategy}] → {new_query}",
        ))
        # Force build_query to re-run on next fetch; reset built_query stash.
        state["built_query"] = None  # type: ignore[assignment]
        # Re-invoke build_query inline so the new search is ready for fetch.
        return self._build_query(state)

    def _rewrite_search_query(self, original: str, mode: str, history: list[str]) -> tuple[str, str]:
        """Deterministic rewrites first; LLM as enhancement when available.

        Strategy ladder (try in order, skip if already in history):
            1. Strip non-ASCII and punctuation, keep alphanumeric stems.
            2. Take only the first token (likely the active drug name).
            3. Append broader synonyms (mode-specific).
        """
        cleaned = " ".join(part for part in original.replace("​", "").split() if part)
        candidates: list[tuple[str, str]] = []
        ascii_only = "".join(ch if (ch.isascii() and (ch.isalnum() or ch.isspace() or ch in "+-")) else " " for ch in cleaned).strip()
        ascii_only = " ".join(ascii_only.split())
        if ascii_only and ascii_only != original:
            candidates.append((ascii_only, "ascii-normalize"))
        first_token = ascii_only.split()[0] if ascii_only else ""
        if first_token and first_token != original:
            candidates.append((first_token, "first-token"))
        synonym_map = {
            "drug": "adverse events",
            "food": "recall",
            "device_event": "device malfunction",
            "device_recall": "device recall",
        }
        broaden = f"{first_token or original} {synonym_map.get(mode, 'safety')}".strip()
        if broaden and broaden not in history:
            candidates.append((broaden, "broaden-with-synonym"))
        for new_query, strategy in candidates:
            if new_query and new_query not in history:
                return new_query, strategy
        return "", "no-rewrite-available"

    def _route(self, state: LensState) -> LensState:
        req = state["request"]
        mode, confidence, reasons = self.router.route(req["query"], req.get("mode", "auto"), req.get("device_submode", "auto"))
        state["mode"] = mode
        state["route_confidence"] = confidence
        state["route_reasons"] = reasons
        if mode == "ambiguous":
            state["timeline"].append(_event("识别查询类型", "warning", "分类不确定：需要用户选择药品、食品、器械事件或器械召回。"))
        else:
            state["timeline"].append(_event("识别查询类型", "success", f"识别为 {mode}；理由：{'; '.join(reasons)}"))
        return state

    def _after_route(self, state: LensState) -> str:
        return "ambiguous" if state.get("mode") == "ambiguous" else "ok"

    def _build_query(self, state: LensState) -> LensState:
        req = state["request"]
        try:
            built = self.builder.build(req["query"], state["mode"], req.get("date_start"), req.get("date_end"))
        except Exception as exc:
            state["timeline"].append(_event("构造 openFDA 查询", "error", str(exc)))
            raise
        state["built_query"] = built
        state["timeline"].append(_event("构造 openFDA 查询", "success", f"{built.endpoint}?search={built.search}&limit={req['limit']}"))
        return state

    def _fetch(self, state: LensState) -> LensState:
        state["fetch_attempt"] = state.get("fetch_attempt", 0) + 1
        req = state["request"]
        built = state["built_query"]
        attempt = state["fetch_attempt"]
        attempt_label = f"#{attempt}" if attempt > 1 else ""
        try:
            raw, api_query, raw_file = self.openfda.search(
                built.endpoint, built.search, req["limit"], state["run_id"], f"{built.mode}_search{('_retry' + str(attempt)) if attempt > 1 else ''}"
            )
            state["api_queries"].append(api_query)
            state["raw_files"].append(raw_file)
        except OpenFDAError as exc:
            # On retryable errors (bad search syntax, foreign chars, etc.) we want the
            # reflection loop to kick in instead of killing the whole run. Synthesise
            # an empty result so _after_fetch routes to query_rewrite.
            if attempt < self.MAX_FETCH_ATTEMPTS:
                state["timeline"].append(_event(
                    "调用 openFDA API", "warning",
                    f"openFDA 报错{attempt_label}：{exc}。Agent 将自动改写 query 重试。",
                ))
                state["raw"] = {"meta": {"results": {"total": 0}}, "results": []}
                return state
            state["timeline"].append(_event("调用 openFDA API", "error", str(exc)))
            raise
        state["raw"] = raw
        returned = len(raw.get("results", []) or [])
        total = _total(raw)
        if returned == 0 and attempt < self.MAX_FETCH_ATTEMPTS:
            state["timeline"].append(_event(
                "调用 openFDA API", "warning",
                f"openFDA 返回 0 条记录{attempt_label}，agent 将自动改写 query 重试。", raw_file,
            ))
        else:
            state["timeline"].append(_event(
                "调用 openFDA API", "success",
                f"返回 {returned} 条记录{attempt_label}；总匹配数：{total}", raw_file,
            ))
        # Only run aggregate counts on the first successful path; skip during reflection.
        if returned > 0:
            self._fetch_counts(state)
        return state

    def _fetch_counts(self, state: LensState) -> None:
        mode = state["mode"]
        built = state["built_query"]
        fields = {
            "drug": ["patient.reaction.reactionmeddrapt.exact"],
            "food": ["classification.exact", "reason_for_recall.exact"],
            "device_event": ["event_type.exact", "device.manufacturer_d_name.exact"],
            "device_recall": ["classification.exact", "reason_for_recall.exact"],
        }.get(mode, [])
        for field in fields:
            try:
                _, api_query, raw_file = self.openfda.count(built.endpoint, built.search, field, state["run_id"], f"{mode}_count_{field.split('.')[0]}")
                state["api_queries"].append(api_query)
                state["raw_files"].append(raw_file)
            except OpenFDAError:
                state["timeline"].append(_event("聚合统计查询", "warning", f"字段 {field} 的 count 查询失败。"))

    def _clean(self, state: LensState) -> LensState:
        mode = state["mode"]
        raw = state["raw"]
        if mode == "drug":
            df = self.cleaner.drug_events(raw)
        elif mode == "food":
            df = self.cleaner.food_recalls(raw)
        elif mode == "device_event":
            df = self.cleaner.device_events(raw)
        else:
            df = self.cleaner.device_recalls(raw)
        state["df"] = df
        state["timeline"].append(_event("解析 JSON", "success", f"抽取 {len(df)} 行标准化记录。"))
        return state

    def _analyze(self, state: LensState) -> LensState:
        mode = state["mode"]
        if mode == "drug":
            analysis = self.analyzer.drug(state["df"], state["raw"])
        elif mode == "food":
            analysis = self.analyzer.food(state["df"], state["raw"])
        elif mode == "device_event":
            analysis = self.analyzer.device_event(state["df"], state["raw"])
        else:
            analysis = self.analyzer.device_recall(state["df"], state["raw"])
        state["analysis"] = analysis
        state["timeline"].append(_event("生成统计结果", "success", f"已计算字段：{', '.join(analysis.keys())}"))
        return state

    def _visualize(self, state: LensState) -> LensState:
        charts = self.visualizer.create(state["run_id"], state["mode"], state["analysis"])
        state["charts"] = charts
        for chart in charts:
            state["timeline"].append(_event("生成图表", "success", f"{chart.title}: {chart.filename}", chart.filename))
        return state

    def _write_report(self, state: LensState) -> LensState:
        evidence = _evidence(state["mode"], state["df"])
        summary = self._summary(state, evidence)
        try:
            report, findings, limitations, notice = self.writer.write(
                state["mode"],
                summary.model_dump(),
                state["analysis"],
                evidence,
                external_context=self._report_context(state),
                target_persona=state["request"].get("target_persona", "clinical_hcp"),
                report_language=state["request"].get("report_language", "zh-CN"),
            )
        except Exception as exc:
            state["timeline"].append(_event("生成 Safety Brief", "error", str(exc)))
            raise
        state["report_markdown"] = report
        state["findings"] = findings
        state["limitations"] = limitations
        state["safety_notice"] = notice
        state["timeline"].append(_event("生成 Safety Brief", "success", "已生成包含安全提示和数据局限性的中文简报。"))
        return state

    def _fetch_news(self, state: LensState) -> LensState:
        req = state["request"]
        query = f"{req['query']} safety adverse events recall"
        state["timeline"].append(_event("检索非 FDA 新闻", "running", "调用 GDELT 新闻索引检索非 fda.gov 来源，作为背景材料。"))
        try:
            articles, api_query, raw_file = self.news.search(query, state["run_id"], limit=8)
        except NewsSearchError as exc:
            state["news_articles"] = []
            state["timeline"].append(_event("检索非 FDA 新闻", "warning", str(exc)))
            return state
        state["news_articles"] = articles
        if api_query is not None:
            state["api_queries"].append(api_query)
        if raw_file is not None:
            state["raw_files"].append(raw_file)
        state["timeline"].append(_event("检索非 FDA 新闻", "success", f"返回 {len(articles)} 条非 fda.gov 新闻线索。", raw_file))
        return state

    def _fetch_web_and_pubmed(self, state: LensState) -> LensState:
        req = state["request"]
        query = f"{req['query']} safety adverse events warnings"
        state["timeline"].append(_event("DuckDuckGoSearchTool", "running", "检索公开网页线索，过滤 fda.gov，仅作为背景证据。"))
        try:
            web_results = self.web_search.search(query, limit=6)
            state["web_results"] = web_results
            state["timeline"].append(_event("DuckDuckGoSearchTool", "success", f"返回 {len(web_results)} 条公开网页线索。"))
        except WebSearchError as exc:
            state["web_results"] = []
            state["timeline"].append(_event("DuckDuckGoSearchTool", "warning", str(exc)))

        state["timeline"].append(_event("PubMedSearchTool", "running", "检索 PubMed 文献摘要作为医学文献背景。"))
        try:
            pubmed_articles = self.pubmed.search(query, limit=6)
            state["pubmed_articles"] = pubmed_articles
            state["timeline"].append(_event("PubMedSearchTool", "success", f"返回 {len(pubmed_articles)} 篇 PubMed 文献线索。"))
        except PubMedSearchError as exc:
            state["pubmed_articles"] = []
            state["timeline"].append(_event("PubMedSearchTool", "warning", str(exc)))

        return state

    # ---- Multi-agent verification nodes ----

    def _fact_check(self, state: LensState) -> LensState:
        report = state.get("report_markdown") or ""
        evidence = _evidence(state["mode"], state.get("df"))
        facts = {
            "analysis": state.get("analysis", {}),
            "evidence_table": evidence,
            "api_queries": [q.model_dump() for q in state.get("api_queries") or []],
        }
        state["timeline"].append(_event(
            "FactChecker", "running",
            "扫描报告中的数字声明，逐条比对 analysis / evidence_table / api_queries 等证据。",
        ))
        result = self.fact_checker.check(report, facts)
        state["fact_check"] = result.to_dict()
        status = "warning" if result.issues else "success"
        state["timeline"].append(_event(
            "FactChecker", status,
            f"提取 {result.n_numbers_extracted} 个数字，{result.n_numbers_supported} 有支持，"
            f"标记 {len(result.issues)} 条未支撑（支持率 {result.support_rate:.0%}）。",
        ))
        return state

    def _critic(self, state: LensState) -> LensState:
        report = state.get("report_markdown") or ""
        evidence_summary = {
            "mode": state["mode"],
            "analysis_brief": {k: v for k, v in (state.get("analysis") or {}).items() if k != "raw"},
            "evidence_first_rows": _evidence(state["mode"], state.get("df"))[:8],
        }
        state["timeline"].append(_event(
            "ReportCritic", "running",
            "调用 LLM 评审报告：检查无证据声称、过强表述、必备章节、安全边界。",
        ))
        critique = self.critic.critique(
            report,
            evidence_summary,
            target_persona=state["request"].get("target_persona", "clinical_hcp"),
        )
        state["critique"] = critique.to_dict()
        status = "warning" if critique.must_fix_count else "success"
        state["timeline"].append(_event(
            "ReportCritic", status,
            f"评审打分 {critique.overall_score}/10，标记 {len(critique.issues)} 条 issue（其中 {critique.must_fix_count} must-fix）。",
        ))
        return state

    def _after_critic(self, state: LensState) -> str:
        critique = state.get("critique") or {}
        fact_check = state.get("fact_check") or {}
        already_revised = state.get("revised", False)
        if already_revised:
            return "proceed"
        must_fix = int(critique.get("must_fix_count") or 0)
        high_severity_facts = sum(
            1 for issue in (fact_check.get("issues") or []) if issue.get("severity") == "high"
        )
        if must_fix > 0 or high_severity_facts > 0:
            return "revise"
        return "proceed"

    def _revise_report(self, state: LensState) -> LensState:
        critique = state.get("critique") or {}
        fact_check = state.get("fact_check") or {}
        critique_issues = critique.get("issues") or []
        fact_issues = fact_check.get("issues") or []
        state["timeline"].append(_event(
            "WriterReviseAgent", "running",
            f"基于 critic must-fix={critique.get('must_fix_count', 0)} + 高严重 fact-issue="
            f"{sum(1 for i in fact_issues if i.get('severity') == 'high')}，进入 1 轮改写。",
        ))
        evidence = _evidence(state["mode"], state.get("df"))
        summary = self._summary(state, evidence)
        previous = state.get("report_markdown") or ""
        revised = self.writer.revise(
            previous_report=previous,
            critique_issues=critique_issues,
            fact_issues=fact_issues,
            mode=state["mode"],
            query_summary=summary.model_dump(),
            analysis=state.get("analysis", {}),
            evidence_table=evidence,
            external_context=self._report_context(state),
            target_persona=state["request"].get("target_persona", "clinical_hcp"),
            report_language=state["request"].get("report_language", "zh-CN"),
        )
        if revised and revised != previous:
            state["report_markdown"] = revised
            state["revised"] = True
            state["timeline"].append(_event("WriterReviseAgent", "success", f"改写完成，新报告长度 {len(revised)} 字符。"))
            # Re-check the revised report so the timeline reflects final state.
            facts = {
                "analysis": state.get("analysis", {}),
                "evidence_table": evidence,
                "api_queries": [q.model_dump() for q in state.get("api_queries") or []],
            }
            recheck = self.fact_checker.check(revised, facts)
            state["fact_check"] = recheck.to_dict()
            state["timeline"].append(_event(
                "FactChecker", "success" if not recheck.issues else "warning",
                f"改写后复核：{recheck.n_numbers_supported}/{recheck.n_numbers_extracted} 数字有支持。",
            ))
        else:
            state["timeline"].append(_event("WriterReviseAgent", "warning", "改写未变更报告（LLM 不可用或回落到原稿）。"))
        return state

    def _report_context(self, state: LensState) -> dict[str, Any]:
        return {
            "news_articles": [item.model_dump() for item in state.get("news_articles", [])[:8]],
            "web_results": [item.model_dump() for item in state.get("web_results", [])[:8]],
            "pubmed_articles": [item.model_dump() for item in state.get("pubmed_articles", [])[:8]],
            "api_queries": [item.model_dump() for item in state.get("api_queries", [])[:10]],
            "raw_evidence_files": state.get("raw_files", [])[:12],
        }

    def _append_news_section(self, report: str, articles: list[NewsArticle]) -> str:
        lines = ["", "## 非 FDA 新闻背景线索"]
        if not articles:
            lines.append("本次未检索到可展示的非 fda.gov 新闻线索。因此，报告对监管外背景的讨论主要依赖 openFDA、PubMed 或其他已返回材料，不能把新闻缺失解释为不存在公共关注。")
        else:
            refs = []
            for item in articles[:6]:
                meta = "；".join(part for part in [item.domain, item.published_at] if part)
                suffix = f"（{meta}）" if meta else ""
                refs.append(f"[{item.title}]({item.url}){suffix}")
            lines.append(f"本次新闻检索返回 {len(articles)} 条非 fda.gov 背景线索，其中可优先复核的报道包括：" + "；".join(refs) + "。这些新闻可帮助理解公共讨论和监管外背景，但不能参与不良事件发生率、因果关系或个体风险判断。")
        return f"{report.rstrip()}\n" + "\n".join(lines)

    def _append_external_context_section(self, report: str, web_results: list[WebSearchResult], pubmed_articles: list[PubMedArticle]) -> str:
        lines = ["", "## 公开网页与 PubMed 文献线索综述"]
        if not web_results and not pubmed_articles:
            lines.append("本次未检索到可展示的 DuckDuckGo 网页线索或 PubMed 文献线索，因此外部背景证据不足。报告中的判断应更多回到 openFDA 原始证据和可追溯查询记录。")
        if web_results:
            refs = []
            for item in web_results[:6]:
                snippet = f"：{item.snippet[:180]}" if item.snippet else ""
                refs.append(f"[{item.title}]({item.url})（{item.domain}）{snippet}")
            lines.append("DuckDuckGo 公开网页检索提供了监管外背景线索，包括" + "；".join(refs) + "。这些页面适合用于发现进一步复核方向，但可信度取决于具体网站。")
        if pubmed_articles:
            refs = []
            for item in pubmed_articles[:6]:
                meta = "，".join(part for part in [item.journal, item.published_year, f"PMID {item.pmid}"] if part)
                abstract = f"：{item.abstract[:220]}" if item.abstract else ""
                refs.append(f"[{item.title}]({item.url})（{meta}）{abstract}")
            lines.append("PubMed 文献检索提供了医学背景线索，包括" + "；".join(refs) + "。这些文献需要结合全文和研究设计审读，不能替代 openFDA 原始证据，也不能单独支持诊断、用药建议或因果结论。")
        return f"{report.rstrip()}\n" + "\n".join(lines)

    def _summary(self, state: LensState, evidence: list[dict[str, Any]]) -> QuerySummary:
        req = state["request"]
        built = state.get("built_query")
        raw = state.get("raw", {})
        returned_records = len(raw.get("results", []) or [])
        return QuerySummary(
            user_query=req["query"],
            mode=state["mode"],
            endpoint=built.endpoint if built else "",
            search_query=built.search if built else "",
            limit=req["limit"],
            returned_records=returned_records,
            total_matches=_total(raw),
            used_api_key=self.openfda.has_key,
        )

    def _finalize(self, state: LensState) -> LensState:
        if state.get("mode") == "ambiguous":
            state["result"] = {
                "run_id": state["run_id"],
                "mode": "ambiguous",
                "timeline": [e.model_dump() for e in state["timeline"]],
                "candidates": ["药品不良事件简报", "食品召回雷达", "医疗器械事件简报", "医疗器械召回简报"],
                "message": "无法可靠判断查询对象属于药品、食品还是医疗器械。请选择查询类型后重试。",
            }
            return state
        evidence = _evidence(state["mode"], state["df"])
        summary = self._summary(state, evidence)
        customer_insights = self.synthesizer.for_standard(
            summary.user_query,
            summary.mode,
            evidence,
            state.get("findings", []),
            state.get("news_articles", []),
            state.get("web_results", []),
            state.get("pubmed_articles", []),
            state["request"].get("target_persona", "clinical_hcp"),
        )
        state["customer_insights"] = customer_insights
        state["report_markdown"] = self.synthesizer.prepend_report_section(state["report_markdown"], customer_insights)
        polished, polish_error = self.polisher.polish(
            state["report_markdown"],
            customer_insights,
            target_persona=state["request"].get("target_persona", "clinical_hcp"),
            report_language=state["request"].get("report_language", "zh-CN"),
        )
        state["report_markdown"] = polished
        if polish_error:
            state["timeline"].append(_event("二次润色报告", "warning", f"润色失败，保留事实草稿：{polish_error}"))
        else:
            state["timeline"].append(_event("二次润色报告", "success", "已将事实草稿改写为更易读的客户报告。"))
        state["result"] = SafetyBriefResult(
            run_id=state["run_id"],
            query_summary=summary,
            api_queries=state["api_queries"],
            timeline=state["timeline"],
            key_findings=state["findings"],
            charts=state["charts"],
            evidence_table=evidence,
            limitations=state["limitations"],
            safety_notice=state["safety_notice"],
            report_markdown=state["report_markdown"],
            analysis=state["analysis"],
            raw_evidence_files=state["raw_files"],
            customer_insights=customer_insights,
            verification={
                "fact_check": state.get("fact_check") or {},
                "critique": state.get("critique") or {},
                "revised": state.get("revised", False),
            },
            news_articles=state.get("news_articles", []),
            web_results=state.get("web_results", []),
            pubmed_articles=state.get("pubmed_articles", []),
        )
        return state
