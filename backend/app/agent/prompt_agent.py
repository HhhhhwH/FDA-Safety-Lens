from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable

from app.config import load_env
from app.agent.graph import EventLog, FDASafetyLensAgent
from app.models import (
    ApiQuery,
    ChartArtifact,
    NewsArticle,
    PromptRunResult,
    PromptTask,
    PubMedArticle,
    TimelineEvent,
    WebSearchResult,
)
from app.services.evidence_synthesizer import EvidenceSynthesizer
from app.services.prompt_planner import PromptPlannerAgent, PromptPlanningError
from app.services.report_polisher import ReportPolisher
from app.services.report_writer import ReportWriterAgent


def _event(step: str, status: str, detail: str, artifact: str | None = None) -> TimelineEvent:
    return TimelineEvent(step=step, status=status, detail=detail, artifact=artifact)


class FDAPromptAgent:
    def __init__(self, raw_root: str | Path = "evidence/raw", chart_root: str | Path = "outputs/charts") -> None:
        load_env()
        self.planner = PromptPlannerAgent()
        self.child_agent = FDASafetyLensAgent(raw_root=raw_root, chart_root=chart_root)
        self.writer = ReportWriterAgent()
        self.polisher = ReportPolisher()
        self.synthesizer = EvidenceSynthesizer()

    def run(self, request: dict[str, Any], on_event: Callable[[TimelineEvent], None] | None = None) -> PromptRunResult:
        run_id = uuid.uuid4().hex[:12]
        timeline: list[TimelineEvent] = EventLog(on_event)
        timeline.append(_event("收到自然语言 Prompt", "running", "开始解析用户意图、查询对象和需要调用的 openFDA 工具。"))
        prompt = request["prompt"]
        try:
            tasks = self.planner.plan(prompt, request.get("limit", 100), request.get("max_tasks", 5))
        except PromptPlanningError as exc:
            timeline.append(_event("解析 Prompt", "error", str(exc)))
            raise
        timeline.append(_event("解析 Prompt", "success", f"LLM 解析出 {len(tasks)} 个查询任务。"))

        child_results: list[dict[str, Any]] = []
        failed_tasks: list[dict[str, Any]] = []
        api_queries: list[ApiQuery] = []
        charts: list[ChartArtifact] = []
        news_articles: list[NewsArticle] = []
        web_results: list[WebSearchResult] = []
        pubmed_articles: list[PubMedArticle] = []

        for index, task in enumerate(tasks, start=1):
            timeline.append(_event("执行子任务", "running", f"任务 {index}：{self._mode_label(task.mode)}，关键词：{task.query}。"))
            payload = {
                "query": task.query,
                "mode": self._run_mode(task.mode),
                "device_submode": self._device_submode(task.mode),
                "limit": task.limit,
                "date_start": task.date_start,
                "date_end": task.date_end,
                "language": request.get("language", "zh-CN"),
                "target_persona": request.get("target_persona", "clinical_hcp"),
                "report_language": request.get("report_language", "zh-CN"),
            }
            try:
                child_events_streamed = on_event is not None

                def emit_child(child_event: TimelineEvent) -> None:
                    timeline.append(
                        _event(
                            f"任务 {index} / {child_event.step}",
                            child_event.status,
                            child_event.detail,
                            child_event.artifact,
                        )
                    )

                result = self.child_agent.run(payload, on_event=emit_child if child_events_streamed else None)
                data = result if isinstance(result, dict) else result.model_dump()
                if data.get("mode") in {"ambiguous", "error"}:
                    child_timeline = data.get("timeline") or []
                    failed_tasks.append(
                        {
                            "task": task.model_dump(),
                            "error": data.get("message", "任务执行失败"),
                            "timeline": child_timeline,
                        }
                    )
                    if not child_events_streamed:
                        for child_event in child_timeline:
                            timeline.append(
                                _event(
                                    f"任务 {index} / {child_event.get('step', '子步骤')}",
                                    child_event.get("status", "warning"),
                                    child_event.get("detail", ""),
                                    child_event.get("artifact"),
                                )
                            )
                    status = "warning" if data.get("mode") == "ambiguous" else "error"
                    timeline.append(_event("执行子任务", status, f"任务 {index} 未完成：{data.get('message', '任务执行失败')}"))
                    continue
                child_results.append(data)
                news_articles.extend(NewsArticle(**item) for item in data.get("news_articles", []) if isinstance(item, dict))
                web_results.extend(WebSearchResult(**item) for item in data.get("web_results", []) if isinstance(item, dict))
                pubmed_articles.extend(PubMedArticle(**item) for item in data.get("pubmed_articles", []) if isinstance(item, dict))
                api_queries.extend(result.api_queries if not isinstance(result, dict) else [])
                charts.extend(result.charts if not isinstance(result, dict) else [])
                if not child_events_streamed:
                    for child_event in data.get("timeline") or []:
                        timeline.append(
                            _event(
                                f"任务 {index} / {child_event.get('step', '子步骤')}",
                                child_event.get("status", "success"),
                                child_event.get("detail", ""),
                                child_event.get("artifact"),
                            )
                        )
                summary = data.get("query_summary", {})
                timeline.append(
                    _event(
                        "完成子任务",
                        "success",
                        f"任务 {index} 返回 {summary.get('returned_records')} 条记录，总匹配数 {summary.get('total_matches')}。",
                    )
                )
            except Exception as exc:
                failed_tasks.append({"task": task.model_dump(), "error": str(exc)})
                timeline.append(_event("执行子任务", "error", f"任务 {index} 失败：{exc}"))

        if not child_results:
            timeline.append(_event("生成综合报告", "error", "所有子任务均未成功完成，无法生成综合报告。"))
            raise PromptRunError(
                "所有子任务均未成功完成，无法生成综合报告。",
                run_id=run_id,
                prompt=prompt,
                parsed_tasks=tasks,
                failed_tasks=failed_tasks,
                timeline=timeline,
            )
        report, findings, limitations, notice = self.writer.write_aggregate(
            prompt,
            [t.model_dump() for t in tasks],
            child_results,
            failed_tasks,
            external_context={
                "news_articles": [item.model_dump() for item in news_articles[:10]],
                "web_results": [item.model_dump() for item in web_results[:10]],
                "pubmed_articles": [item.model_dump() for item in pubmed_articles[:10]],
            },
            target_persona=request.get("target_persona", "clinical_hcp"),
            report_language=request.get("report_language", "zh-CN"),
        )
        customer_insights = self.synthesizer.for_prompt(
            prompt,
            child_results,
            failed_tasks,
            news_articles,
            web_results,
            pubmed_articles,
            request.get("target_persona", "clinical_hcp"),
        )
        report = self.synthesizer.prepend_report_section(report, customer_insights)
        timeline.append(_event("二次润色报告", "running", "将综合事实草稿改写为更易读的客户报告。"))
        report, polish_error = self.polisher.polish(
            report,
            customer_insights,
            target_persona=request.get("target_persona", "clinical_hcp"),
            report_language=request.get("report_language", "zh-CN"),
        )
        if polish_error:
            timeline.append(_event("二次润色报告", "warning", f"润色失败，保留事实草稿：{polish_error}"))
        else:
            timeline.append(_event("二次润色报告", "success", "已完成客户可读报告润色。"))
        timeline.append(_event("生成综合报告", "success", "已根据成功任务、证据表、新闻、DuckDuckGo 与 PubMed 线索生成综述报告。"))

        return PromptRunResult(
            run_id=run_id,
            prompt=prompt,
            parsed_tasks=tasks,
            child_results=child_results,
            failed_tasks=failed_tasks,
            timeline=timeline,
            combined_key_findings=findings,
            aggregate_report_markdown=report,
            api_queries=api_queries,
            charts=charts,
            limitations=limitations,
            safety_notice=notice,
            customer_insights=customer_insights,
            news_articles=news_articles,
            web_results=web_results,
            pubmed_articles=pubmed_articles,
        )

    def _run_mode(self, mode: str) -> str:
        return "device" if mode in {"device_event", "device_recall"} else mode

    def _device_submode(self, mode: str) -> str:
        if mode == "device_event":
            return "event"
        if mode == "device_recall":
            return "recall"
        return "auto"

    def _mode_label(self, mode: str) -> str:
        return {
            "drug": "药品不良事件",
            "food": "食品召回",
            "device_event": "医疗器械事件",
            "device_recall": "医疗器械召回",
        }.get(mode, mode)

    def _append_news_section(self, report: str, articles: list[NewsArticle]) -> str:
        if not articles:
            return report
        seen: set[str] = set()
        unique: list[NewsArticle] = []
        for item in articles:
            key = item.url.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
            if len(unique) >= 12:
                break
        lines = ["", "## 非 FDA 新闻背景线索"]
        refs = []
        for item in unique:
            meta = "；".join(part for part in [item.domain, item.published_at] if part)
            suffix = f"（{meta}）" if meta else ""
            refs.append(f"[{item.title}]({item.url}){suffix}")
        lines.append(f"本次新闻检索返回 {len(unique)} 条去重后的非 FDA 背景线索，其中可优先复核的报道包括：" + "；".join(refs) + "。这些新闻只适合补充公共背景和人工复核线索，不替代 openFDA、ClinicalTrials.gov 或其他官方数据源。")
        return f"{report.rstrip()}\n" + "\n".join(lines)

    def _append_external_context_section(
        self,
        report: str,
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
    ) -> str:
        if not web_results and not pubmed_articles:
            return report
        seen_web: set[str] = set()
        unique_web: list[WebSearchResult] = []
        for item in web_results:
            key = item.url.lower()
            if key in seen_web:
                continue
            seen_web.add(key)
            unique_web.append(item)
            if len(unique_web) >= 12:
                break

        seen_pmids: set[str] = set()
        unique_pubmed: list[PubMedArticle] = []
        for item in pubmed_articles:
            if item.pmid in seen_pmids:
                continue
            seen_pmids.add(item.pmid)
            unique_pubmed.append(item)
            if len(unique_pubmed) >= 10:
                break

        lines = ["", "## 公开网页与 PubMed 文献线索综述"]
        if unique_web:
            refs = []
            for item in unique_web:
                snippet = f"：{item.snippet[:180]}" if item.snippet else ""
                refs.append(f"[{item.title}]({item.url})（{item.domain}）{snippet}")
            lines.append("DuckDuckGo 公开网页检索提供了监管外背景线索，包括" + "；".join(refs) + "。这些页面适合发现进一步复核方向，但可信度取决于具体网站。")
        if unique_pubmed:
            refs = []
            for item in unique_pubmed:
                meta = "，".join(part for part in [item.journal, item.published_year, f"PMID {item.pmid}"] if part)
                abstract = f"：{item.abstract[:220]}" if item.abstract else ""
                refs.append(f"[{item.title}]({item.url})（{meta}）{abstract}")
            lines.append("PubMed 文献检索提供了医学背景线索，包括" + "；".join(refs) + "。这些文献需要结合全文和研究设计审读，不替代 openFDA/ClinicalTrials.gov 原始数据，也不支持因果关系或个体用药判断。")
        return f"{report.rstrip()}\n" + "\n".join(lines)


class PromptRunError(PromptPlanningError):
    def __init__(
        self,
        message: str,
        *,
        run_id: str,
        prompt: str,
        parsed_tasks: list[PromptTask],
        failed_tasks: list[dict[str, Any]],
        timeline: list[TimelineEvent],
    ) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.prompt = prompt
        self.parsed_tasks = parsed_tasks
        self.failed_tasks = failed_tasks
        self.timeline = timeline

    def payload(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "prompt": self.prompt,
            "parsed_tasks": [task.model_dump() for task in self.parsed_tasks],
            "failed_tasks": self.failed_tasks,
            "timeline": [event.model_dump() for event in self.timeline],
            "message": str(self),
        }
