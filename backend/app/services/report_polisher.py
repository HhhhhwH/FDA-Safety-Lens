from __future__ import annotations

import os
from typing import Any

from app.services.llm_client import create_chat_openai
from app.services.llm_errors import humanize_llm_error
from app.services.report_writer import LANGUAGE_INSTRUCTIONS, PERSONA_LABELS


class ReportPolisher:
    """Second-pass editor that turns evidence drafts into human-readable reports."""

    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))

    def polish(
        self,
        draft_report: str,
        customer_insights: dict[str, Any],
        *,
        target_persona: str = "clinical_hcp",
        report_language: str = "zh-CN",
    ) -> tuple[str, str | None]:
        if not self.has_llm or not draft_report.strip():
            return draft_report, None
        try:
            llm = create_chat_openai(temperature=0.15, timeout=55)
            payload = {
                "target_persona": target_persona,
                "persona_label": PERSONA_LABELS.get(target_persona, PERSONA_LABELS["clinical_hcp"]),
                "report_language": report_language,
                "customer_insights": customer_insights,
                "draft_report": draft_report[:22000],
                "rules": [
                    "只使用 draft_report 和 customer_insights 中已有事实、数字、来源，不新增事实。",
                    "把机器草稿改写成客户能读懂的正式报告，先给结论，再给依据。",
                    "删除重复免责声明，只保留一个数据局限性段落和一个非医疗建议/安全提示段落。",
                    "不要复述 API 字段名、JSON 字段名或后台流程词；必要术语要解释成人话。",
                    "标签警告必须总结为医学中文/英文表达，不复制截断英文标签原文。",
                    "过滤或淡化 Unevaluable event、No adverse event、Product quality issue 等低价值行政术语。",
                    "每段聚焦一个重点，避免长句堆砌；优先使用短段落。",
                    "**保留所有图表引用**：原稿里若提到 'Volcano plot' / 'Heatmap' / 'Forest plot' / 'Sankey'，必须保留这些引用并保持其上下文（前端会自动把它们渲染成可点击跳转）；如果原稿没有图表引用而结果中确实有 disproportionality 信号、严重性分布或反应频次数据，请在适当位置补一句类似「该信号在 Forest plot 上 PRR 排序靠前」。",
                    "在结尾增加一段简短的「图表导航」段落，列出本次分析提供的 4 张交互图（Volcano / Heatmap / Forest / Sankey）并简要说明每张图的看点，引导读者切到 Dashboard 查看。",
                    "不得提供诊断、处方、停药、换药、剂量建议、因果断言、发生率断言或风险排名。",
                ],
            }
            system = (
                "你是一名专业医学内容编辑，负责把机器生成的公开安全数据草稿改写为人类可读的客户报告。"
                + LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"])
                + "不要写成 API 数据说明书，不要写成字段清单，不要机械重复来源可信度。"
                + self._persona_instruction(target_persona)
                + "输出 Markdown。保留事实和数字，但要重组语言、删掉冗余、提升可读性。"
            )
            text = str(llm.invoke([("system", system), ("human", repr(payload))]).content).strip()
            if not text:
                return draft_report, "ReportPolisher returned empty text"
            return text, None
        except Exception as exc:
            return draft_report, humanize_llm_error(exc)

    def _persona_instruction(self, target_persona: str) -> str:
        if target_persona == "pv_expert":
            return (
                "读者是药企药物警戒/研发团队。报告要像信号侦测简报，强调可追溯证据、serious 字段、标签预期性、后续病例级复核和 API Trace 审计价值。"
            )
        if target_persona == "investor":
            return (
                "读者是医疗投资人/市场分析师。报告要像监管与市场风险雷达，强调标签警告、召回/监管关注、新闻/网页舆情和后续监控入口，少用生僻医学机制。"
            )
        return (
            "读者是临床医生或临床药师。报告要像临床安全速递，强调黑框警告、严重报告、高危反应主题和人工复核重点，语言精炼。"
        )
