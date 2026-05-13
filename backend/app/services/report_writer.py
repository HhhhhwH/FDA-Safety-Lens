from __future__ import annotations

import json
import os
from typing import Any

from app.services.llm_errors import humanize_llm_error
from app.services.llm_client import create_chat_openai


DRUG_NOTICE = (
    "本结果仅基于 openFDA 公开数据进行信息整理，不构成医疗建议。"
    "不良事件报告不能直接证明药品导致了某一反应，也不能代表真实发生率。"
    "如涉及个人用药或健康问题，请咨询医生或药师。"
)

RECALL_NOTICE = "本结果仅用于公开安全信息检索和解释。是否受影响需要结合具体产品批次、地区、日期和 FDA 官方记录确认。"

SOURCE_RELIABILITY = [
    {
        "source": "openFDA",
        "level": "High for regulatory public records; limited for causal inference.",
        "use": "Use as the primary traceable source for public adverse-event, recall, and label records.",
        "limits": "Reports may include underreporting, duplicates, missing fields, reporting bias, and no denominator; counts are not incidence and do not prove causality.",
    },
    {
        "source": "ClinicalTrials.gov",
        "level": "High for trial-registration facts; limited for clinical interpretation.",
        "use": "Use to understand registered study background and whether a topic has clinical-trial activity.",
        "limits": "Registration counts do not establish efficacy, comparative safety, study quality, or completed evidence.",
    },
    {
        "source": "PubMed",
        "level": "Moderate to high depending on article type and peer-review context.",
        "use": "Use as medical-literature context for mechanisms, known safety concerns, and follow-up reading.",
        "limits": "Abstracts and single studies do not equal clinical consensus; study design and full text require human review.",
    },
    {
        "source": "Web/News",
        "level": "Variable; background only.",
        "use": "Use to identify public-signal context, institutional notices, or emerging topics for manual triage.",
        "limits": "May contain duplicate reporting, incomplete updates, headline bias, or non-expert interpretation.",
    },
    {
        "source": "LLM",
        "level": "Not a factual source.",
        "use": "Use only for planning, structuring, translation, and synthesis of the supplied evidence.",
        "limits": "All factual claims must be anchored to API Trace, Evidence Table, charts, or cited retrieved records.",
    },
]

PERSONA_LABELS = {
    "clinical_hcp": "临床医生/临床药师",
    "pv_expert": "药企药物警戒/研发团队",
    "investor": "医疗投资人/市场分析师",
}

PERSONA_REPORT_INSTRUCTIONS = {
    "clinical_hcp": (
        "目标读者是临床医生或临床药师。请写成临床用药安全速递：短、清楚、行动导向。"
        "优先解释黑框警告、严重报告、死亡/住院等高危线索和需要人工复核的临床监测重点。"
        "过滤或淡化 Unevaluable event、Product quality issue 等行政/系统噪音。不得给具体治疗、停药、换药或剂量建议。"
    ),
    "pv_expert": (
        "目标读者是药企药物警戒或研发团队。请写成安全性信号侦测简报：严谨、可追溯、重视术语和证据层级。"
        "保留关键数字、serious 字段、标签来源、Evidence Table 和 API Trace 的审计价值。"
        "可以说明行政噪音术语已被过滤或需单独标注，但不要把记录数解释为发生率或风险排名。"
    ),
    "investor": (
        "目标读者是医疗投资人或市场分析师。请写成监管动态与市场风险雷达：关注召回、监管关注、标签警告升级、负面新闻和公开舆情。"
        "弱化生僻病理机制，解释这些公开线索对监管风险、声誉风险和后续监控的意义。"
        "不得把新闻或网页线索当作事实定论，必须标注其背景线索属性。"
    ),
}

LANGUAGE_INSTRUCTIONS = {
    "zh-CN": "只输出中文深度报告，不要输出英文完整重复版本。",
    "en-US": "Only output the English report. Do not include a full Chinese duplicate.",
    "bilingual": "先输出完整中文版本，再输出完整英文版本；英文版必须独立使用英文表达，不能混入中文句子。",
}


class ReportWritingError(RuntimeError):
    pass


class ReportWriterAgent:
    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))

    def safety_notice(self, mode: str) -> str:
        return DRUG_NOTICE if mode == "drug" else RECALL_NOTICE

    def limitations(self, mode: str) -> list[str]:
        items = [
            "数据来自 openFDA 公开数据接口，结果取决于 FDA 可公开发布的数据范围和更新节奏。",
            "公开报告可能存在漏报、重复报告、报告偏差、字段缺失和术语不一致。",
            "返回结果取决于本次查询字段、关键词、日期范围和 limit 设置。",
            "limit 只代表本次取样返回数量，不代表全部记录；总匹配数以 openFDA meta.results.total 为准。",
        ]
        if mode in {"drug", "device_event"}:
            items.append("不良事件报告不能证明产品导致了某个事件，也不能代表真实发生率。")
        return items

    def findings(self, mode: str, analysis: dict[str, Any]) -> list[str]:
        total = analysis.get("total_records", 0)
        total_matches = analysis.get("total_matches")
        findings = [f"本次返回 {total} 条记录；openFDA 总匹配数为 {total_matches if total_matches is not None else '未提供'}。"]
        if mode == "drug":
            top = analysis.get("top_reactions") or []
            if top:
                findings.append(f"返回记录中最高频 reaction 为“{top[0]['label']}”，出现 {top[0]['count']} 次。")
            findings.append(
                f"serious 字段统计：严重 {analysis.get('serious_count', 0)} 条，非严重 {analysis.get('non_serious_count', 0)} 条，未知 {analysis.get('unknown_serious_count', 0)} 条。"
            )
            products = analysis.get("top_products") or []
            if products:
                findings.append(f"返回记录中最常见产品写法为“{products[0]['label']}”。")
        elif mode in {"food", "device_recall"}:
            classes = analysis.get("classification_distribution") or []
            if classes:
                findings.append(f"召回等级中最高频为 {classes[0]['label']}，本次返回记录内出现 {classes[0]['count']} 次。")
            reasons = analysis.get("top_recall_reasons") or []
            if reasons:
                findings.append(f"最高频召回原因摘要为“{reasons[0]['label'][:120]}”，出现 {reasons[0]['count']} 次。")
            firms = analysis.get("top_firms") or []
            if firms:
                findings.append(f"涉及企业中最高频为“{firms[0]['label']}”，出现 {firms[0]['count']} 次。")
        else:
            events = analysis.get("event_type_distribution") or []
            if events:
                findings.append(f"事件类型中最高频为 {events[0]['label']}，本次返回记录内出现 {events[0]['count']} 次。")
            makers = analysis.get("top_manufacturers") or []
            if makers:
                findings.append(f"制造商字段中最高频为“{makers[0]['label']}”，出现 {makers[0]['count']} 次。")
        trend_key = "recalls_by_year" if mode in {"food", "device_recall"} else "reports_by_year"
        trend = analysis.get(trend_key) or []
        if trend:
            latest = trend[-1]
            findings.append(f"按年份聚合后，最新年份为 {latest['year']}，本次返回记录内有 {latest['count']} 条。")
        return findings[:5]

    def write(
        self,
        mode: str,
        query_summary: dict[str, Any],
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any] | None = None,
        target_persona: str = "clinical_hcp",
        report_language: str = "zh-CN",
    ) -> tuple[str, list[str], list[str], str]:
        findings = self.findings(mode, analysis)
        limitations = self.limitations(mode)
        notice = self.safety_notice(mode)
        if not self.has_llm:
            return self._fallback_standard_report(
                mode,
                query_summary,
                analysis,
                evidence_table,
                external_context or {},
                findings,
                limitations,
                notice,
                report_language,
            ), findings, limitations, notice
        try:
            report = self._llm_report(
                mode,
                query_summary,
                analysis,
                evidence_table,
                external_context or {},
                target_persona,
                report_language,
            )
            return report, findings, limitations, notice
        except ReportWritingError:
            raise
        except Exception as exc:
            report = self._fallback_standard_report(
                mode,
                query_summary,
                analysis,
                evidence_table,
                external_context or {},
                findings,
                limitations,
                notice,
                report_language,
                error_note=humanize_llm_error(exc),
            )
            return report, findings, limitations, notice

    def revise(
        self,
        previous_report: str,
        critique_issues: list[dict[str, Any]],
        fact_issues: list[dict[str, Any]],
        mode: str,
        query_summary: dict[str, Any],
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any] | None = None,
        target_persona: str = "clinical_hcp",
        report_language: str = "zh-CN",
    ) -> str:
        """Re-write Safety Brief once, addressing critic + fact-check findings.

        Best-effort: returns previous_report unchanged when LLM unavailable or
        revise call fails. Caller decides whether to surface the warning.
        """
        if not self.has_llm or not (critique_issues or fact_issues):
            return previous_report
        try:
            llm = create_chat_openai(temperature=0.1, timeout=55)
            system = (
                "你是 FDA Safety Lens 的 ReportWriter 改写版。前一稿已被 ReportCritic 与 FactChecker 审查并标出问题，"
                "请最小修改地解决：删除/改为证据中真实存在的数字，弱化过强表述，补齐必备章节。"
                "保留原报告结构和段落风格。仍然不得诊断/推荐用药/排名安全性。整篇输出修订后的 markdown。"
            )
            payload = {
                "previous_report_markdown": previous_report,
                "critic_issues": critique_issues[:12],
                "fact_check_issues": fact_issues[:12],
                "mode": mode,
                "query_summary": query_summary,
                "structured_statistics": analysis,
                "record_level_evidence": evidence_table[:12],
                "external_context": external_context or {},
                "target_persona": target_persona,
                "report_language": report_language,
            }
            return str(llm.invoke([
                ("system", system),
                ("human", json.dumps(payload, ensure_ascii=False)),
            ]).content)
        except Exception:
            return previous_report

    def _llm_report(
        self,
        mode: str,
        query_summary: dict[str, Any],
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any],
        target_persona: str,
        report_language: str,
    ) -> str:
        llm = create_chat_openai(temperature=0.2, timeout=55)
        notice = self.safety_notice(mode)
        prompt = {
            "task": "Write one unified bilingual report from this investigation package.",
            "mode": mode,
            "query_summary": query_summary,
            "structured_statistics": analysis,
            "record_level_evidence": evidence_table[:18],
            "external_context": external_context,
            "source_reliability": SOURCE_RELIABILITY,
            "target_persona": target_persona,
            "persona_label": PERSONA_LABELS.get(target_persona, PERSONA_LABELS["clinical_hcp"]),
            "report_language": report_language,
            "required_notice": notice,
            "writing_contract": {
                "genre": "broad investigative medical review report, not a dashboard brief",
                "structure": LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"]),
                "style": "continuous prose with paragraph-level synthesis",
                "minimum_chinese_body_paragraphs": 8,
                "minimum_english_body_paragraphs": 6,
                "background_scope": [
                    "Start from the broader medical or product context, not only the retrieved data.",
                    "Explain what the disease, drug, food, device, or safety topic is in plain medical language.",
                    "Describe typical clinical/use scenarios, major product or drug classes, and why safety surveillance matters.",
                    "Then connect the broad background to the concrete openFDA, ClinicalTrials.gov, PubMed, web, and news findings.",
                ],
                "analysis_scope": [
                    "Do not merely restate retrieved records.",
                    "First summarize the pattern or implication that a medical user should take away.",
                    "Then cite the concrete numbers, labels, reactions, records, or titles as evidence for that interpretation.",
                    "Explain whether sources converge, diverge, or leave gaps.",
                    "Translate findings into practical review priorities, without giving diagnosis or treatment advice.",
                ],
                "forbidden": [
                    "bullet-list main findings",
                    "one bullet per data row",
                    "table-of-points writing",
                    "copying evidence_table row by row",
                    "isolated source-reliability glossary",
                ],
                "allowed_bullets": "Do not use bullets in the final report. Recommendations and limitations must also be prose paragraphs.",
            },
        }
        system = (
            "你是一名医学安全调研报告作者。你的任务不是生成后台简报、不是列清单、不是复述表格，而是把 FDA Safety Lens 的 investigation package 写成一篇面向医学人员的调研报告，文体接近综述论文（review article）。"
            + PERSONA_REPORT_INSTRUCTIONS.get(target_persona, PERSONA_REPORT_INSTRUCTIONS["clinical_hcp"])
            + LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"])
            + "报告定位要更宽：不能只写本次检索到了什么，还要先解释用户问题所处的医学或产品背景。例如药品问题应说明相关疾病/适应证、药物类别、常见使用场景和为什么需要安全监测；食品或器械问题应说明产品用途、暴露/使用场景、主要安全关注点和监管背景。"
            "报告应像医学期刊综述：有摘要、引言/问题背景、对象与使用场景、资料与方法、结果、讨论、局限性和结论/安全提示，但标题可以自然命名，不要机械套模板。"
            "正文必须是文章式段落。主要发现、来源可信度、证据强弱、人工复核建议、数据局限性和医学解释都必须写成连贯段落，不能使用 bullet 或编号清单。"
            "背景和对象介绍可以使用通用医学知识进行概括，但必须保持审慎、基础、非个体化；如果涉及治疗选择、剂量、适用人群或临床路径，只能写成一般背景并提示需由临床人员结合指南和个体情况判断。"
            "结果部分不能只是把检索结果顺序堆出来。必须先给出总结分析后的结论：本次材料总体呈现什么模式、哪些信号更适合作为人工复核入口、哪些来源只是背景、哪些地方证据不足；然后再把总匹配数、返回记录数、高频反应/召回原因/事件类型、严重性分布、具体产品或记录样例，以及 PubMed/Web/News 的具体标题或摘要线索嵌入段落作为依据。"
            "每个结果段都要回答“这对使用者意味着什么”：是提示复核优先级、说明证据缺口、支持标签背景、还是仅提供外部背景。不要写成“系统返回了什么”的流水账。"
            "方法和讨论必须自然融入 Source Reliability（来源可信度）：解释 openFDA、ClinicalTrials.gov、PubMed、DuckDuckGo/Web 和 News 分别能支持什么、不能支持什么。不要单独列一个来源定义清单。"
            "写作目标是让读者读完像读完一篇完整调研报告：先明白疾病/产品/药物是什么以及为什么重要，再理解材料和证据如何互相支持或限制，最后得到审慎的安全复核方向。"
            "涉及本次调查结果的每一个判断性句子都要能在 investigation package 中找到依据；通用医学背景必须与调查结论清楚区分。如果资料包没有某类信息，要写明缺口及其影响。避免空话，例如“值得关注”“存在风险”必须接具体数据依据和解释。"
            "中文版本以中文为主；必要英文术语后加中文解释，例如 reported reactions（报告反应）、serious（严重报告）、recall classification（召回等级）。"
            "不得新增未提供的数据。不得提供诊断、用药指令、停药/换药/剂量建议、因果断言、真实发生率或监管结论。"
        )
        content = llm.invoke([("system", system), ("human", repr(prompt))]).content
        text = str(content).strip()
        if self._looks_like_outline(text):
            text = self._rewrite_as_article(llm, text, prompt, notice, aggregate=False, report_language=report_language)
        return self._ensure_required_sections(llm, text, notice, aggregate=False, report_language=report_language)

    def _fallback_standard_report(
        self,
        mode: str,
        query_summary: dict[str, Any],
        analysis: dict[str, Any],
        evidence_table: list[dict[str, Any]],
        external_context: dict[str, Any],
        findings: list[str],
        limitations: list[str],
        notice: str,
        report_language: str,
        error_note: str = "",
    ) -> str:
        user_query = str(query_summary.get("user_query") or "")
        returned = query_summary.get("returned_records", 0)
        total = query_summary.get("total_matches")
        mode_name = self._mode_name(mode)
        evidence_bits = []
        for row in evidence_table[:3]:
            product = row.get("product") or row.get("record_id") or "未知对象"
            detail = str(row.get("detail") or row.get("category") or "").strip()
            if detail:
                evidence_bits.append(f"{product} 相关记录显示 {detail[:90]}")
            else:
                evidence_bits.append(f"{product} 出现在本次返回记录中")
        evidence_paragraph = "；".join(evidence_bits) if evidence_bits else "本次返回记录较少，适合先把它作为后续人工复核入口，而不是直接下结论。"
        news_count = len(external_context.get("news_articles") or [])
        web_count = len(external_context.get("web_results") or [])
        pubmed_count = len(external_context.get("pubmed_articles") or [])
        lines = [
            "# 中文报告",
            "## 查询概览",
            (
                f"本次任务按 {mode_name} 工作流处理查询“{user_query}”。openFDA 本次返回 {returned} 条记录，"
                f"总匹配数为 {total if total is not None else '未提供'}。以下内容是对公开监管数据的结构化整理，"
                "重点是帮助识别后续人工复核入口，而不是给出因果判断、真实发生率解释或个体化建议。"
            ),
            "## 主要发现",
            " ".join(findings) if findings else "本次结果以公开记录概览为主，适合先做后续人工复核。"
            ,
            "## 证据摘要",
            (
                f"{evidence_paragraph}。此外，外部背景线索中新闻 {news_count} 条、公开网页 {web_count} 条、"
                f"PubMed 文献 {pubmed_count} 条；这些材料只能补充背景，不能替代 openFDA 原始记录。"
            ),
            "## Source Reliability（来源可信度）",
            self._source_reliability_paragraph(chinese=True),
            "## 数据局限性",
            " ".join(limitations),
            "## 非医疗建议提示",
            f"本系统不提供医疗诊断或个体化用药建议。{notice}",
        ]
        if error_note:
            lines.extend(["", "## 系统说明", f"本次使用了规则兜底报告，因为 LLM 写作阶段失败：{error_note}"])
        report = "\n".join(lines)
        if report_language == "en-US":
            return self._append_required_sections(report, notice, aggregate=False, report_language=report_language)
        if report_language == "bilingual":
            return self._append_required_sections(report, notice, aggregate=False, report_language=report_language)
        return report

    def write_aggregate(
        self,
        prompt: str,
        tasks: list[dict[str, Any]],
        child_results: list[dict[str, Any]],
        failed_tasks: list[dict[str, Any]],
        external_context: dict[str, Any] | None = None,
        target_persona: str = "clinical_hcp",
        report_language: str = "zh-CN",
    ) -> tuple[str, list[str], list[str], str]:
        findings = self.aggregate_findings(child_results, failed_tasks)
        limitations = [
            "本综合报告来自多个 openFDA 公开数据查询结果的汇总，不代表 FDA 对这些对象进行了直接比较或风险排序。",
            "不同 endpoint 的数据来源、字段结构和报告机制不同，不能把记录数直接横向解释为风险大小。",
            "返回结果受关键词、字段、日期范围、limit 和 openFDA 数据更新影响。",
            "不良事件报告不能证明产品导致了某个事件，也不能代表真实发生率；召回结果需结合具体产品批次、地区、日期和 FDA 官方记录确认。",
        ]
        notice = (
            "本结果仅用于公开安全信息检索和课堂展示，不构成医疗建议、用药建议或监管结论。"
            "如涉及个人健康或用药问题，请咨询医生或药师；如涉及食品或器械召回，请核对具体产品批次、地区、日期和 FDA 官方记录。"
        )
        if not self.has_llm:
            raise ReportWritingError("未配置 OPENAI_API_KEY，无法由 LLM 生成综合报告。")
        try:
            llm_text = self._llm_aggregate_report(
                prompt,
                tasks,
                child_results,
                failed_tasks,
                notice,
                external_context or {},
                target_persona,
                report_language,
            )
            return llm_text, findings, limitations, notice
        except ReportWritingError:
            raise
        except Exception as exc:
            raise ReportWritingError(humanize_llm_error(exc)) from exc

    def aggregate_findings(self, child_results: list[dict[str, Any]], failed_tasks: list[dict[str, Any]]) -> list[str]:
        findings: list[str] = []
        total_records = sum((item.get("query_summary") or {}).get("returned_records") or 0 for item in child_results)
        findings.append(f"本次 Prompt 共成功完成 {len(child_results)} 个 openFDA 查询任务，合计返回 {total_records} 条记录。")
        for item in child_results:
            summary = item.get("query_summary") or {}
            mode = summary.get("mode", "unknown")
            user_query = summary.get("user_query", "")
            total = summary.get("total_matches")
            first = (item.get("key_findings") or ["暂无关键发现"])[0]
            findings.append(f"{self._mode_name(mode)}“{user_query}”：总匹配数 {total if total is not None else '未提供'}；{first}")
        if failed_tasks:
            findings.append(f"另有 {len(failed_tasks)} 个任务未完成，已在报告中列出原因。")
        return findings[:6]

    def _llm_aggregate_report(
        self,
        prompt: str,
        tasks: list[dict[str, Any]],
        child_results: list[dict[str, Any]],
        failed_tasks: list[dict[str, Any]],
        notice: str,
        external_context: dict[str, Any],
        target_persona: str,
        report_language: str,
    ) -> str:
        llm = create_chat_openai(temperature=0.2, timeout=40)
        compact_results = []
        for item in child_results:
            compact_results.append(
                {
                    "query_summary": item.get("query_summary"),
                    "key_findings": item.get("key_findings"),
                    "analysis": item.get("analysis"),
                    "evidence_sample": (item.get("evidence_table") or [])[:10],
                    "api_queries": item.get("api_queries"),
                    "external_context": {
                        "news_articles": (item.get("news_articles") or [])[:4],
                        "web_results": (item.get("web_results") or [])[:4],
                        "pubmed_articles": (item.get("pubmed_articles") or [])[:4],
                    },
                }
            )
        system = (
            "你是一名医学安全调研报告作者，需要把多个 FDA Safety Lens 子任务的真实调查资料写成一篇面向医学人员的调研报告，而不是任务清单、数据堆积或后台简报。"
            + PERSONA_REPORT_INSTRUCTIONS.get(target_persona, PERSONA_REPORT_INSTRUCTIONS["clinical_hcp"])
            + LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"])
            + "报告定位要更宽：先解释综合问题涉及的疾病、药物/食品/器械或产品类型是什么，常见使用或暴露场景是什么，为什么这些对象需要安全监测，再进入本次公开数据调研。"
            "报告应具备综述论文的行文：摘要、引言/综合问题、对象与使用场景、资料与方法、结果、讨论、局限性和结论/安全提示；标题可以自然命名，不要僵硬套模板。"
            "正文必须是文章式段落。主要结果、跨任务比较、来源可信度、人工复核建议、局限性和医学解释必须写成连贯段落，禁止把结果写成逐条数据清单，禁止使用 bullet 或编号清单。"
            "背景段落可以使用通用医学或产品知识，但必须是基础性、非个体化、审慎的说明；不得把背景介绍写成具体治疗、用药、停药、剂量或替代方案建议。"
            "结果部分不能逐条堆积各子任务数据。必须先总结跨任务模式和使用者应关注的结论，再用每个对象的返回记录数、总匹配数、主要反应/召回原因/事件类型、代表性记录、外部 PubMed/Web/News 标题或摘要线索，以及失败任务造成的信息缺口作为论据。不要逐条复述子任务，不要一行一个对象。"
            "每段结果都要解释数据对人工复核、证据强弱或风险沟通的意义，而不是停留在“返回了多少条”。"
            "讨论部分要综合跨任务模式和证据强弱：哪些发现来自监管公开数据，哪些只是文献或新闻背景；哪些结论不能由现有数据推出。Source Reliability（来源可信度）要融入方法或讨论中，不要孤立成术语表或定义清单。"
            "涉及本次调查结果的判断必须锚定资料包里的数字或具体内容；通用医学背景必须清楚标明为背景，不得伪装成本次检索发现。不得诊断、给用药建议、做因果断言、发生率断言或风险排名。"
        )
        payload = {
            "prompt": prompt,
            "tasks": tasks,
            "results": compact_results,
            "failed_tasks": failed_tasks,
            "external_context": external_context,
            "source_reliability": SOURCE_RELIABILITY,
            "target_persona": target_persona,
            "persona_label": PERSONA_LABELS.get(target_persona, PERSONA_LABELS["clinical_hcp"]),
            "report_language": report_language,
            "required_notice": notice,
            "writing_contract": {
                "genre": "broad investigative medical review report",
                "style": "continuous prose, not bullets",
                "background_scope": "Start from the broader medical/product context, explain what each object is and why it is used or monitored, then synthesize the retrieved public-data evidence.",
                "analysis_scope": "Summarize patterns and implications before citing data. Do not merely list task outputs.",
                "allowed_bullets": "Do not use bullets in the final report. Recommendations and limitations must be prose paragraphs.",
                "forbidden": "bullet-list main findings, one bullet per task, isolated source-reliability glossary",
            },
        }
        text = str(llm.invoke([("system", system), ("human", repr(payload))]).content).strip()
        if self._looks_like_outline(text):
            text = self._rewrite_as_article(llm, text, payload, notice, aggregate=True, report_language=report_language)
        return self._ensure_required_sections(llm, text, notice, aggregate=True, report_language=report_language)

    def _ensure_required_sections(self, llm: Any, text: str, notice: str, aggregate: bool, report_language: str = "zh-CN") -> str:
        if self._has_required_sections(text, report_language) and not self._looks_like_outline(text):
            return text
        scope = "综合报告" if aggregate else "单任务报告"
        repair_prompt = {
            "task": f"修订这个 FDA Safety Lens {scope}，保留已有事实和数字，不新增未提供的数据。",
            "current_report": text,
            "required_notice": notice,
            "source_reliability": SOURCE_RELIABILITY,
            "report_language": report_language,
            "requirements": [
                "报告要像一篇医学安全调研报告或综述论文，不要像简报、表格说明或数据清单。",
                "主要发现、证据强弱、Source Reliability、人工复核建议、数据局限性和讨论必须改写成连贯段落，不得使用 bullet 或编号清单。",
                "必须自然讨论 Source Reliability，说明 openFDA、ClinicalTrials.gov、PubMed、Web/News、LLM 的可信度与局限，并把它们融入方法或讨论。",
                "必须包含数据局限性，说明 openFDA 公开数据、漏报/重复/字段缺失/limit 等限制。",
                "必须包含安全提示，明确不构成医疗建议、用药建议或监管结论。",
                "不得加入诊断、用药指令、因果断言或真实发生率断言。",
            ],
        }
        repaired = str(
            llm.invoke(
                [
                    (
                        "system",
                        "你只修订报告，不改变事实。"
                        + LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"])
                        + "修订后必须像医学调研报告，以连贯段落为主；主要发现不得使用 bullet。",
                    ),
                    ("human", str(repair_prompt)),
                ]
            ).content
        ).strip()
        if self._has_required_sections(repaired, report_language) and not self._looks_like_outline(repaired):
            return repaired
        return self._append_required_sections(repaired or text, notice, aggregate, report_language)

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
        main_finding_heads = ("主要发现", "关键发现", "main findings", "key findings", "results")
        for index, line in enumerate(lines):
            if any(head in line.lower() for head in main_finding_heads):
                window = lines[index + 1 : index + 10]
                if sum(1 for item in window if item.startswith(("- ", "* "))) >= 3:
                    return True
        return False

    def _rewrite_as_article(self, llm: Any, text: str, evidence_package: dict[str, Any], notice: str, aggregate: bool, report_language: str = "zh-CN") -> str:
        scope = "综合调研报告" if aggregate else "单任务调研报告"
        prompt = {
            "task": f"把下面这个清单式 {scope} 重写成文章式医学安全调研报告。",
            "current_report": text,
            "evidence_package": evidence_package,
            "required_notice": notice,
            "report_language": report_language,
            "hard_rules": [
                "保留已有事实、数字、来源名称和限制，不新增事实。",
                LANGUAGE_INSTRUCTIONS.get(report_language, LANGUAGE_INSTRUCTIONS["zh-CN"]),
                "保留或补足较宽的背景叙述：说明疾病/产品/药物是什么、常见使用或暴露场景是什么、为什么需要安全监测。",
                "主要发现、结果、来源可信度和讨论必须写成连贯段落，并且先总结分析，再引用具体数据作为证据。",
                "不能停留在数据复述，要解释这些结果对使用者的复核重点、证据强弱和信息缺口意味着什么。",
                "不要一条数据写一条 bullet，不要逐条复述证据表。",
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
                    ("human", repr(prompt)),
                ]
            ).content
        ).strip()

    def _has_required_sections(self, text: str, report_language: str = "zh-CN") -> bool:
        lower = text.lower()
        has_limitations = any(term in text for term in ["数据局限", "数据限制", "局限性"]) or "data limitations" in lower
        has_safety = any(term in text for term in ["非医疗建议", "安全提示", "不构成医疗建议", "不构成用药建议", "监管结论"]) or "non-medical" in lower or "safety notice" in lower
        has_reliability = "source reliability" in lower or "来源可信度" in text
        has_chinese = any(term in text for term in ["中文报告", "中文综述报告", "中文调研报告", "摘要", "查询概览", "关键发现", "综合发现", "主要发现"])
        has_english = (
            "english report" in lower
            or "english review report" in lower
            or "english investigative" in lower
            or "abstract" in lower
            or "query overview" in lower
            or "key findings" in lower
            or "main findings" in lower
        )
        if report_language == "en-US":
            return has_limitations and has_safety and has_reliability and has_english
        if report_language == "bilingual":
            return has_limitations and has_safety and has_reliability and has_chinese and has_english
        return has_limitations and has_safety and has_reliability and has_chinese

    def _append_required_sections(self, text: str, notice: str, aggregate: bool, report_language: str = "zh-CN") -> str:
        lines: list[str] = []
        if report_language != "en-US" and "中文报告" not in text:
            lines.append("# 中文报告")
        lines.append(text.rstrip())
        if "source reliability" not in text.lower() and "来源可信度" not in text:
            lines.extend(["", "## Source Reliability（来源可信度）", self._source_reliability_paragraph(chinese=True)])
        if "数据局限" not in text and "局限性" not in text:
            lines.extend(
                [
                    "",
                    "## 数据局限性",
                    "数据来自 openFDA 公开数据接口，结果取决于 FDA 可公开发布的数据范围和更新节奏。公开报告可能存在漏报、重复报告、报告偏差、字段缺失和术语不一致；返回结果也取决于本次查询字段、关键词、日期范围和 limit 设置。因此，不良事件报告不能证明产品导致了某个事件，也不能代表真实发生率。",
                ]
            )
        if "非医疗建议" not in text:
            lines.extend(["", "## 非医疗建议提示", notice])
        elif "安全提示" not in text and "不构成医疗建议" not in text:
            lines.extend(["", "## 安全提示", notice])
        lower = text.lower()
        if report_language in {"en-US", "bilingual"} and "english report" not in lower:
            lines.extend(
                [
                    "",
                    "# English Report",
                    "## Prompt Interpretation" if aggregate else "## Query Overview",
                    "This English section mirrors the same structured public-data interpretation. It is based only on the provided openFDA analysis and related retrieved evidence.",
                    "## Source Reliability",
                    self._source_reliability_paragraph(chinese=False),
                    "## Integrated Findings" if aggregate else "## Key Findings",
                    "See the numeric findings and evidence summary in the Chinese report above; no additional facts are introduced in this fallback English section.",
                    "## Data Limitations",
                    "The data comes from public openFDA interfaces and depends on the scope and update cadence of publicly released FDA data. Public reports may include underreporting, duplicate reports, reporting bias, missing fields, and inconsistent terminology; returned records also depend on query fields, keywords, date ranges, and limit settings. Adverse event reports do not prove causality and do not represent true incidence.",
                    "## Safety Notice",
                    "This report is for public safety data interpretation only. It does not provide diagnosis, medication instructions, personal medical advice, regulatory conclusions, causality claims, or incidence estimates.",
                ]
            )
        return "\n".join(lines)

    def _source_reliability_paragraph(self, chinese: bool) -> str:
        if chinese:
            return (
                "本报告将来源可信度作为解释框架的一部分，而不是把所有线索视为同等证据。openFDA 属于官方监管公开数据，适合追溯不良事件、召回或标签记录，但 FAERS/MAUDE 等报告不能证明因果，也不能代表真实发生率。"
                "ClinicalTrials.gov 同样是官方登记来源，适合说明临床试验登记背景，但登记数量不能代表疗效、安全性结论或研究质量。PubMed 可提供医学文献背景，尤其适合补充机制和既有研究线索，但单篇文献或摘要不能替代全文审读和临床共识。"
                "DuckDuckGo 与新闻检索覆盖面较广，可帮助发现非 FDA 背景线索，不过可信度取决于具体网站和报道质量，必须人工复核。LLM 只用于规划和组织材料，不是事实来源。"
            )
        return (
            "This report treats source reliability as part of the interpretation rather than as a flat list of evidence. openFDA is an official regulatory public-data source for traceable adverse-event, recall, and label records, but spontaneous and regulatory reports do not prove causality or estimate incidence. "
            "ClinicalTrials.gov is authoritative for trial-registration facts, yet registration counts do not establish efficacy, safety, or study quality. PubMed provides medical-literature context, but individual abstracts cannot replace full-text appraisal or clinical consensus. "
            "DuckDuckGo and news retrieval broaden the background search, but their reliability depends on the specific website or outlet and requires manual review. The LLM is not a factual source; it only structures and synthesizes the supplied materials."
        )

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

    def _mode_name(self, mode: str | None) -> str:
        return {
            "drug": "药品不良事件",
            "food": "食品召回",
            "device_event": "医疗器械事件",
            "device_recall": "医疗器械召回",
        }.get(mode or "", mode or "未知任务")
