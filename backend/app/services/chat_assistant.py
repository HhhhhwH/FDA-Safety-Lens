from __future__ import annotations

import json
import os
from typing import Any

from app.models import ChatResponse
from app.services.json_utils import parse_llm_json
from app.services.llm_client import create_chat_openai
from app.services.llm_errors import humanize_llm_error


class ChatAssistantError(RuntimeError):
    pass


class SafetyLensChatAssistant:
    def __init__(self) -> None:
        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))

    def reply(self, payload: dict[str, Any]) -> ChatResponse:
        message = str(payload.get("message") or "").strip()
        if not message:
            raise ChatAssistantError("消息不能为空。")
        if not self.has_llm:
            return self._fallback(message)
        try:
            data = self._llm_reply(payload)
            return self._validate(data, message)
        except Exception as exc:
            fallback = self._fallback(message)
            fallback.reply = f"{fallback.reply}\n\nLLM 对话暂时不可用：{humanize_llm_error(exc)}"
            return fallback

    def _llm_reply(self, payload: dict[str, Any]) -> dict[str, Any]:
        llm = create_chat_openai(temperature=0.2, timeout=25)
        system = (
            "你是 FDA Safety Lens 的对话式公共安全数据分析助手。"
            "你的职责是把用户自然语言转成可执行的公共安全数据 Agent 任务，并解释当前报告。"
            "可用工作流：domain=领域药物雷达；standard=单对象 Safety Brief；prompt=多对象/比较综合分析。"
            "数据源：openFDA、ClinicalTrials.gov、GDELT/Google News RSS 非 FDA 新闻线索。"
            "安全边界：不得提供诊断、治疗建议、停药/换药/剂量建议；不得把 FAERS/MAUDE 报告解释为发生率或因果关系；"
            "新闻仅作背景线索，不替代官方监管数据。"
            "如果用户提到疾病领域、药物类别或场景，例如糖尿病药物、减肥药、止痛药，推荐 domain。"
            "如果用户提到具体药物、食品或器械，推荐 standard。"
            "如果用户提出多个对象、比较、组合简报，推荐 prompt。"
            "如果用户意图已经足够执行，run_ready 必须为 true；不要要求用户再手动填写关键词或点击运行。"
            "只有当查询对象、领域或分析范围无法判断时，run_ready 才为 false，并在 reply 中追问一个具体澄清问题。"
            "必须输出严格 JSON，字段：reply, recommended_workflow, suggested_query, run_ready, rationale。"
            "reply 用简洁中文，说明理解、推荐工作流、将使用的查询词，并说明系统将自动执行。"
        )
        compact = {
            "user_message": payload.get("message"),
            "history": payload.get("history", [])[-8:],
            "current_query": payload.get("current_query", ""),
            "current_workflow": payload.get("current_workflow", "domain"),
            "result_context": self._compact_context(payload.get("result_context") or {}),
        }
        content = str(llm.invoke([("system", system), ("human", json.dumps(compact, ensure_ascii=False))]).content)
        return self._parse_json(content)

    def _compact_context(self, context: dict[str, Any]) -> dict[str, Any]:
        return {
            "has_result": bool(context),
            "run_id": context.get("run_id"),
            "mode": context.get("mode") or ("domain" if context.get("parsed_intent") else ""),
            "query_summary": context.get("query_summary"),
            "parsed_intent": context.get("parsed_intent"),
            "charts": [item.get("title") for item in context.get("charts", [])[:6] if isinstance(item, dict)],
            "news_count": len(context.get("news_articles") or []),
            "api_query_count": len(context.get("api_queries") or []),
            "report_excerpt": str(context.get("report_markdown") or context.get("aggregate_report_markdown") or "")[:2200],
        }

    def _parse_json(self, content: str) -> dict[str, Any]:
        data = parse_llm_json(content)
        if not isinstance(data, dict):
            raise ChatAssistantError("对话模型返回格式无效。")
        return data

    def _validate(self, data: dict[str, Any], message: str) -> ChatResponse:
        workflow = str(data.get("recommended_workflow") or "").strip()
        if workflow not in {"domain", "standard", "prompt"}:
            workflow = self._guess_workflow(message)
        query = str(data.get("suggested_query") or "").strip() or self._suggest_query(message, workflow)
        reply = str(data.get("reply") or "").strip()
        if not reply:
            reply = self._fallback(message).reply
        return ChatResponse(
            reply=reply,
            recommended_workflow=workflow,  # type: ignore[arg-type]
            suggested_query=query,
            run_ready=bool(data.get("run_ready", bool(query))),
            rationale=str(data.get("rationale") or ""),
        )

    def _fallback(self, message: str) -> ChatResponse:
        workflow = self._guess_workflow(message)
        query = self._suggest_query(message, workflow)
        labels = {"domain": "Domain Radar", "standard": "Standard Brief", "prompt": "Prompt 多任务分析"}
        reply = (
            f"我理解你想分析：{message}\n\n"
            f"推荐使用 {labels[workflow]}。\n"
            f"建议查询词：{query}\n\n"
            "我会自动执行任务，并基于 openFDA、ClinicalTrials.gov 和非 FDA 新闻线索生成可追溯报告。"
            "注意：结果只解释公开数据，不提供诊断、用药或因果判断。"
        )
        return ChatResponse(reply=reply, recommended_workflow=workflow, suggested_query=query, run_ready=True, rationale="本地规则推荐")

    def _guess_workflow(self, message: str) -> str:
        text = message.lower()
        if any(term in text for term in ["比较", "多个", "同时", "以及", "and", " vs ", "对比"]):
            return "prompt"
        if any(term in text for term in ["用药", "药物", "药类", "疾病", "糖尿病", "减肥", "止痛", "降压", "抗过敏"]):
            return "domain"
        return "standard"

    def _suggest_query(self, message: str, workflow: str) -> str:
        text = message.strip()
        if "糖尿病" in text:
            return "糖尿病用药"
        if "减肥" in text:
            return "减肥药"
        if "止痛" in text:
            return "止痛药"
        if "降压" in text:
            return "降压药"
        if workflow == "prompt":
            return text
        return text[:240]
