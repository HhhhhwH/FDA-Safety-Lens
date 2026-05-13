from __future__ import annotations

import re
from typing import Any

from app.models import PromptTask
from app.services.json_utils import parse_llm_json
from app.services.llm_errors import humanize_llm_error
from app.services.llm_client import create_chat_openai


class PromptPlanningError(RuntimeError):
    pass


class PromptPlannerAgent:
    def __init__(self) -> None:
        import os

        self.has_llm = bool(os.getenv("OPENAI_API_KEY"))

    def plan(self, prompt: str, default_limit: int = 100, max_tasks: int = 5) -> list[PromptTask]:
        if not self.has_llm:
            raise PromptPlanningError("未配置 OPENAI_API_KEY，无法由 LLM 解析 Prompt。")
        llm = create_chat_openai(temperature=0, timeout=20)
        system = (
            "你是 FDA Safety Lens 的查询规划器。你只能把用户请求解析为 openFDA 公共数据查询任务，"
            "不能提供医疗建议。输出严格 JSON，格式为 {\"tasks\": [...]}。"
            "每个 task 必须包含 mode, query, date_start, date_end, limit, reason, focus。"
            "mode 只能是 drug, food, device_event, device_recall。"
            "query 只写产品/药品/食品/器械关键词，不要包含 analyze/report/recall/adverse events 等指令词。"
            "如果用户使用中文产品名，请尽量翻译成 openFDA 更容易命中的英文关键词，例如 布洛芬 -> ibuprofen，花生酱 -> peanut butter。"
            "date_start/date_end 使用 YYYYMMDD 或 null。"
            f"最多输出 {max_tasks} 个任务。"
        )
        user = (
            f"默认 limit={default_limit}。请解析这个中文或英文 Prompt：\n{prompt}\n\n"
            "如果无法判断类别，仍只输出你有把握的任务；完全无法判断时输出空 tasks。"
        )
        try:
            content = llm.invoke([("system", system), ("human", user)]).content
            data = self._parse_json(str(content))
            tasks = data.get("tasks", [])
        except Exception as exc:
            raise PromptPlanningError(humanize_llm_error(exc)) from exc
        parsed: list[PromptTask] = []
        for raw in tasks[:max_tasks]:
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            item["limit"] = int(item.get("limit") or default_limit)
            item["limit"] = min(max(item["limit"], 1), 500)
            item["query"] = self._clean_query(str(item.get("query") or ""))
            if not item["query"]:
                continue
            try:
                parsed.append(PromptTask(**item))
            except Exception:
                continue
        if not parsed:
            raise PromptPlanningError("LLM 未能从 Prompt 中解析出可执行的 openFDA 查询任务。")
        return parsed

    def _parse_json(self, content: str) -> dict[str, Any]:
        return parse_llm_json(content)

    def _clean_query(self, value: str) -> str:
        value = re.sub(r"\b(adverse events?|side effects?|recalls?|report|brief|analyze|compare|查询|报告|召回|不良事件|比较)\b", " ", value, flags=re.I)
        value = re.sub(r"\s+", " ", value).strip(" ，,。.;；")
        return value
