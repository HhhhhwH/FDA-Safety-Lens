from __future__ import annotations

from typing import Any

from app.models import DomainDrugMetric, NewsArticle, PubMedArticle, WebSearchResult


class EvidenceSynthesizer:
    """Turn retrieved evidence into customer-facing safety intelligence."""

    def for_domain(
        self,
        query: str,
        metrics: list[DomainDrugMetric],
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
        target_persona: str = "clinical_hcp",
    ) -> dict[str, Any]:
        if target_persona == "pv_expert":
            return self._for_domain_pv(query, metrics, news_articles, web_results, pubmed_articles)
        if target_persona == "investor":
            return self._for_domain_investor(query, metrics, news_articles, web_results, pubmed_articles)
        return self._for_domain_clinical(query, metrics, news_articles, web_results, pubmed_articles)

    def _for_domain_clinical(
        self,
        query: str,
        metrics: list[DomainDrugMetric],
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
    ) -> dict[str, Any]:
        total_records = sum(metric.returned_records for metric in metrics)
        reviewed_drugs = ", ".join(metric.drug for metric in metrics[:5])
        executive_brief = (
            f"临床视角下，本次围绕“{query}”筛查 {len(metrics)} 个候选药物，目标是快速定位需要医生或药师复核的标签警告、严重报告和高危反应主题。"
            f"系统返回 {total_records} 条 openFDA 样本记录，覆盖：{reviewed_drugs}。这些结果不能指导个体用药，只能作为门诊、病房或药学复核的线索入口。"
        )
        signal_cards = []
        matrix_rows = []
        for metric in metrics[:8]:
            serious = metric.serious_distribution
            evidence_strength = self._domain_strength(metric, bool(pubmed_articles), bool(web_results or news_articles))
            top_terms = [str(item.get("label")) for item in metric.top_reactions[:3] if item.get("label")]
            concern = "、".join(top_terms) if top_terms else "标签警告与严重报告分布"
            signal_cards.append(
                {
                    "title": f"{metric.drug}：临床复核重点",
                    "concern": concern,
                    "evidence_strength": evidence_strength,
                    "source_trace": self._source_trace(metric, news_articles, web_results, pubmed_articles),
                    "why_it_matters": f"样本中 serious 字段为严重的记录数为 {serious.get('serious', 0)}，适合优先核对标签警告和原始病例上下文。",
                    "recommended_action": "先查看完整标签警告，再复核严重病例叙述、合并用药和基础疾病；不得据此直接调整个体治疗。",
                }
            )
            matrix_rows.append(
                {
                    "signal": f"{metric.drug} / {concern}",
                    "openFDA": f"样本 {metric.returned_records}，总匹配 {metric.total_matches if metric.total_matches is not None else 'N/A'}",
                    "Label": "有标签警告摘要" if metric.label_warning_summary else "未抽取",
                    "ClinicalTrials.gov": metric.clinical_trials_count if metric.clinical_trials_count is not None else "N/A",
                    "PubMed": len(pubmed_articles),
                    "Web/News": len(web_results) + len(news_articles),
                    "Interpretation": evidence_strength,
                }
            )

        next_steps = [
            "优先阅读药品完整标签，尤其是黑框警告、禁忌证、警告与注意事项。",
            "只把高频反应作为复核入口，结合病例叙述、合并用药、基础疾病和时间关系解释。",
            "忽略或淡化行政/系统噪音术语，不把 openFDA 报告量解释为发生率。",
            "需要对个体患者做判断时，必须回到临床指南、病历资料和医生/药师评估。",
        ]
        return {
            "persona": "clinical_hcp",
            "title": "临床用药安全速递",
            "executive_brief": executive_brief,
            "signal_cards": signal_cards,
            "evidence_matrix": matrix_rows,
            "next_steps": next_steps,
            "customer_value": "用于临床医生和药师快速定位需要人工复核的公开安全线索。",
        }

    def _for_domain_pv(
        self,
        query: str,
        metrics: list[DomainDrugMetric],
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
    ) -> dict[str, Any]:
        total_records = sum(metric.returned_records for metric in metrics)
        total_matches = sum(metric.total_matches or 0 for metric in metrics)
        executive_brief = (
            f"PV 视角下，本次“{query}”扫描覆盖 {len(metrics)} 个经标签校验的候选药物，openFDA 样本记录 {total_records} 条，总匹配数约 {total_matches or '未提供'}。"
            "输出重点是可追溯的信号侦测入口：严重性分布、标签警告、高频 MedDRA 术语、ClinicalTrials.gov 登记背景和外部文献/舆情线索。"
        )
        cards = []
        rows = []
        for metric in metrics[:8]:
            terms = ", ".join(str(item.get("label")) for item in metric.top_reactions[:5] if item.get("label")) or "无可展示 PT"
            cards.append(
                {
                    "title": f"{metric.drug}：PV 信号初筛",
                    "concern": terms,
                    "evidence_strength": self._domain_strength(metric, bool(pubmed_articles), bool(web_results or news_articles)),
                    "source_trace": self._source_trace(metric, news_articles, web_results, pubmed_articles),
                    "why_it_matters": "适合与企业内部安全数据库、既有标签和历史 PSUR/PBRER 主题进行比对。",
                    "recommended_action": "复核原始 FAERS/openFDA 记录、去重、病例完整性和既有标签预期性；必要时设计 PRR/ROR 等正式信号分析。",
                }
            )
            rows.append(
                {
                    "signal": f"{metric.drug} / {terms}",
                    "openFDA": f"样本 {metric.returned_records}，总匹配 {metric.total_matches if metric.total_matches is not None else 'N/A'}",
                    "Label": "有标签警告摘要" if metric.label_warning_summary else "未抽取",
                    "ClinicalTrials.gov": metric.clinical_trials_count if metric.clinical_trials_count is not None else "N/A",
                    "PubMed": len(pubmed_articles),
                    "Web/News": len(web_results) + len(news_articles),
                    "Interpretation": "PV triage",
                }
            )
        return {
            "persona": "pv_expert",
            "title": "药物警戒信号侦测简报",
            "executive_brief": executive_brief,
            "signal_cards": cards,
            "evidence_matrix": rows,
            "next_steps": [
                "对高频术语做病例级去重和完整性复核。",
                "与标签已知风险和内部安全数据库比对，区分 expected 与 unexpected 线索。",
                "保留 API Trace 和原始证据文件，便于审计和复现。",
                "如需正式信号判断，后续再引入 PRR/ROR 和背景集设计。",
            ],
            "customer_value": "用于药企 PV/R&D 团队进行公开数据初筛、审计追溯和后续信号分析任务分派。",
        }

    def _for_domain_investor(
        self,
        query: str,
        metrics: list[DomainDrugMetric],
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
    ) -> dict[str, Any]:
        public_context = len(news_articles) + len(web_results)
        executive_brief = (
            f"市场与投资视角下，本次“{query}”扫描用于识别公开监管和声誉风险线索。"
            f"系统覆盖 {len(metrics)} 个候选药物，并补充 {public_context} 条公开网页/新闻线索和 {len(pubmed_articles)} 条 PubMed 背景。"
            "这些结果不构成投资建议，只用于后续监管风险和舆情监控。"
        )
        cards = []
        for metric in metrics[:6]:
            cards.append(
                {
                    "title": f"{metric.drug}：监管/市场关注入口",
                    "concern": "标签警告、公开报告量、外部新闻与网页线索",
                    "evidence_strength": self._domain_strength(metric, bool(pubmed_articles), bool(web_results or news_articles)),
                    "source_trace": self._source_trace(metric, news_articles, web_results, pubmed_articles),
                    "why_it_matters": "可能影响监管沟通、市场叙事、声誉风险和后续监控关键词设置。",
                    "recommended_action": "重点跟踪召回、FDA 安全沟通、标签变更、诉讼/负面新闻和公司公告；新闻线索必须人工核验。",
                }
            )
        return {
            "persona": "investor",
            "title": "监管动态与市场风险雷达",
            "executive_brief": executive_brief,
            "signal_cards": cards,
            "evidence_matrix": [
                {
                    "signal": f"{metric.drug} / market-risk watch",
                    "openFDA": f"总匹配 {metric.total_matches if metric.total_matches is not None else 'N/A'}",
                    "Label": "有标签警告摘要" if metric.label_warning_summary else "未抽取",
                    "ClinicalTrials.gov": metric.clinical_trials_count if metric.clinical_trials_count is not None else "N/A",
                    "PubMed": len(pubmed_articles),
                    "Web/News": public_context,
                    "Interpretation": "监管与舆情监控入口",
                }
                for metric in metrics[:8]
            ],
            "next_steps": [
                "优先监控 FDA 召回、标签变更、安全沟通和企业公告。",
                "将药物名、品牌名、严重不良反应和诉讼/召回关键词加入 Watchlist。",
                "对 DuckDuckGo 和新闻来源做可信度分级，避免把媒体报道当作事实结论。",
            ],
            "customer_value": "用于投资和市场分析场景下的监管风险、声誉风险和公开舆情初筛。",
        }

    def for_standard(
        self,
        query: str,
        mode: str,
        evidence_table: list[dict[str, Any]],
        findings: list[str],
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
        target_persona: str = "clinical_hcp",
    ) -> dict[str, Any]:
        persona_title = {
            "clinical_hcp": "临床用药安全速递",
            "pv_expert": "药物警戒信号侦测简报",
            "investor": "监管动态与市场风险雷达",
        }.get(target_persona, "临床用药安全速递")
        executive_brief = (
            f"{persona_title}：本次围绕“{query}”生成 {mode} 安全简报，重点不是给出医疗结论，"
            f"而是把公开监管数据与外部背景线索整理成可复核的情报入口。"
            f"系统返回 {len(evidence_table)} 条结构化证据，并补充 {len(web_results)} 条网页线索、"
            f"{len(pubmed_articles)} 篇 PubMed 线索和 {len(news_articles)} 条新闻线索。"
        )
        signal_cards = []
        for index, row in enumerate(evidence_table[:6], start=1):
            signal_cards.append(
                {
                    "title": f"关注点 {index}：{row.get('product') or row.get('record_id') or '公开记录'}",
                    "concern": row.get("detail") or row.get("category") or "公开记录需要人工复核",
                    "evidence_strength": "Medium" if row.get("record_id") else "Low",
                    "source_trace": ["openFDA", *self._external_source_names(news_articles, web_results, pubmed_articles)],
                    "why_it_matters": "该记录可作为人工复核入口，帮助定位产品、日期、分类和原始描述。",
                    "recommended_action": "打开 API Trace 或原始证据文件，核对字段含义、重复报告和上下文。",
                }
            )
        if not signal_cards:
            signal_cards.append(
                {
                    "title": "未形成明确公开信号",
                    "concern": "当前返回记录不足以形成可展示信号。",
                    "evidence_strength": "Low",
                    "source_trace": self._external_source_names(news_articles, web_results, pubmed_articles),
                    "why_it_matters": "低返回量也需要记录，避免把无结果误读为无风险。",
                    "recommended_action": "调整关键词、同义词、日期范围或查询类型后重试。",
                }
            )
        matrix_rows = [
            {
                "signal": card["title"],
                "openFDA": "有" if evidence_table else "无",
                "PubMed": len(pubmed_articles),
                "Web/News": len(web_results) + len(news_articles),
                "Interpretation": card["evidence_strength"],
            }
            for card in signal_cards
        ]
        next_steps = [
            "先复核 Evidence Table 中的原始记录，再决定是否扩大关键词或日期范围。",
            "把外部网页和新闻作为背景线索，单独标注来源可信度。",
            "如果要汇报给客户，优先引用 openFDA 原始字段和可点击链接，避免引用 LLM 作为事实来源。",
        ]
        if findings:
            next_steps.insert(0, f"优先解释系统发现：{findings[0]}")
        return {
            "persona": target_persona,
            "title": persona_title,
            "executive_brief": executive_brief,
            "signal_cards": signal_cards,
            "evidence_matrix": matrix_rows,
            "next_steps": next_steps,
            "customer_value": "用于单产品/单主题的快速安全简报和人工复核入口。",
        }

    def for_prompt(
        self,
        prompt: str,
        child_results: list[dict[str, Any]],
        failed_tasks: list[dict[str, Any]],
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
        target_persona: str = "clinical_hcp",
    ) -> dict[str, Any]:
        persona_title = {
            "clinical_hcp": "临床多任务安全速递",
            "pv_expert": "PV 多任务信号简报",
            "investor": "监管与市场多主题雷达",
        }.get(target_persona, "临床多任务安全速递")
        succeeded = len(child_results)
        failed = len(failed_tasks)
        executive_brief = (
            f"{persona_title}：系统将自然语言问题拆解为 {succeeded + failed} 个子任务，其中 {succeeded} 个成功、{failed} 个失败。"
            f"该结果适合做跨主题安全情报汇总：先看成功子任务的共同关注点，再对失败任务调整关键词或数据源。"
        )
        signal_cards = []
        for index, child in enumerate(child_results[:6], start=1):
            summary = child.get("query_summary") or {}
            signal_cards.append(
                {
                    "title": f"子任务 {index}：{summary.get('user_query') or child.get('user_query') or '查询任务'}",
                    "concern": "；".join(child.get("key_findings") or [])[:260] or "已生成结构化证据与报告，可进入人工复核。",
                    "evidence_strength": "Medium" if (child.get("evidence_table") or child.get("query_summary")) else "Low",
                    "source_trace": ["openFDA", *self._external_source_names(news_articles, web_results, pubmed_articles)],
                    "why_it_matters": "多任务 Prompt 可以覆盖多个对象或风险问题，适合课程展示和客户简报。",
                    "recommended_action": "比较各子任务 Evidence Table 和报告结论，提炼共同主题与差异点。",
                }
            )
        matrix_rows = [
            {
                "signal": card["title"],
                "openFDA": "有",
                "PubMed": len(pubmed_articles),
                "Web/News": len(web_results) + len(news_articles),
                "Interpretation": card["evidence_strength"],
            }
            for card in signal_cards
        ]
        next_steps = [
            "将成功子任务按主题分组，输出共同安全关注点和差异化关注点。",
            "对失败子任务保留失败原因，作为下一轮 Prompt 优化依据。",
            "把外部来源用于补充背景，不和 openFDA 记录混合解释为因果或发生率。",
        ]
        return {
            "persona": target_persona,
            "title": persona_title,
            "executive_brief": executive_brief,
            "signal_cards": signal_cards,
            "evidence_matrix": matrix_rows,
            "next_steps": next_steps,
            "customer_value": "用于复杂问题拆解、跨来源证据汇总和客户汇报草稿生成。",
        }

    def prepend_report_section(self, report: str, insights: dict[str, Any]) -> str:
        if not insights:
            return report
        title = insights.get("title") or "客户视角报告"
        persona = insights.get("persona") or "clinical_hcp"
        persona_note = {
            "clinical_hcp": "本报告按临床医生/药师视角组织，优先呈现标签警告、严重报告、高危反应主题和需要人工复核的临床监测重点。它不提供诊断、处方、停药、换药或剂量建议。",
            "pv_expert": "本报告按药企药物警戒/研发视角组织，优先呈现可追溯信号初筛、serious 字段、标签证据、API Trace 和后续病例级复核任务。它不把报告数解释为发生率或风险排序。",
            "investor": "本报告按医疗投资人/市场分析师视角组织，优先呈现监管关注、标签警告、召回/新闻/公开网页线索和后续市场风险监控入口。它不构成投资建议，也不把媒体线索当作事实定论。",
        }.get(persona, "")
        executive = insights.get("executive_brief") or insights.get("customer_value") or ""
        prefix = f"# {title}\n\n{persona_note}\n\n{executive}".strip()
        return f"{prefix}\n\n{report.lstrip()}"

    def _domain_strength(self, metric: DomainDrugMetric, has_pubmed: bool, has_public_context: bool) -> str:
        score = 0
        if metric.returned_records >= 20:
            score += 1
        if metric.total_matches and metric.total_matches >= 1000:
            score += 1
        if metric.label_warning_summary:
            score += 1
        if has_pubmed:
            score += 1
        if has_public_context:
            score += 1
        if score >= 4:
            return "High"
        if score >= 2:
            return "Medium"
        return "Low"

    def _source_trace(
        self,
        metric: DomainDrugMetric,
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
    ) -> list[str]:
        sources = ["openFDA drug/event"]
        if metric.label_warning_summary:
            sources.append("openFDA drug/label")
        if metric.clinical_trials_count is not None:
            sources.append("ClinicalTrials.gov")
        sources.extend(self._external_source_names(news_articles, web_results, pubmed_articles))
        return sources

    def _external_source_names(
        self,
        news_articles: list[NewsArticle],
        web_results: list[WebSearchResult],
        pubmed_articles: list[PubMedArticle],
    ) -> list[str]:
        sources = []
        if pubmed_articles:
            sources.append("PubMed")
        if web_results:
            sources.append("DuckDuckGo")
        if news_articles:
            sources.append("News")
        return sources
