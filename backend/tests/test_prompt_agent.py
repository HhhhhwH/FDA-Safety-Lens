from app.agent.prompt_agent import FDAPromptAgent, PromptRunError
from app.models import PromptTask
from app.services.prompt_planner import PromptPlannerAgent, PromptPlanningError
from test_sample_runs import fake_openfda_get


class FakeReportLLM:
    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, *args, **kwargs):
        text = str(args)

        class Response:
            def __init__(self, content):
                self.content = content

        if "build one openFDA API search query" in text:
            if '"mode": "food"' in text:
                return Response('{"endpoint":"/food/enforcement.json","search":"product_description:\\"peanut butter\\"","mode":"food","label":"peanut butter"}')
            if '"mode": "device_event"' in text:
                return Response('{"endpoint":"/device/event.json","search":"device.generic_name:\\"insulin pump\\"","mode":"device_event","label":"insulin pump"}')
            return Response('{"endpoint":"/drug/event.json","search":"patient.drug.medicinalproduct:ibuprofen","mode":"drug","label":"ibuprofen"}')

        return Response(
            "# 综合公共安全数据简报\n"
            "## 数据局限性\n"
            "- 基于 openFDA 公开数据。\n"
            "## 安全提示\n"
            "本结果仅基于 openFDA 公开数据进行信息整理，不构成医疗建议。"
            "不良事件报告不能直接证明药品导致了某一反应，也不能代表真实发生率。"
            "如涉及个人用药或健康问题，请咨询医生或药师。"
            "本结果仅用于公开安全信息检索和解释。是否受影响需要结合具体产品批次、地区、日期和 FDA 官方记录确认。"
            "本结果仅用于公开安全信息检索和课堂展示，不构成医疗建议、用药建议或监管结论。"
            "如涉及个人健康或用药问题，请咨询医生或药师；如涉及食品或器械召回，请核对具体产品批次、地区、日期和 FDA 官方记录。"
        )


def test_prompt_agent_runs_multiple_tasks(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    monkeypatch.setattr("app.services.openfda.requests.get", fake_openfda_get)
    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", FakeReportLLM)

    def fake_plan(self, prompt, default_limit=100, max_tasks=5):
        return [
            PromptTask(mode="drug", query="ibuprofen", limit=5, reason="药品不良事件", focus="高频 reaction"),
            PromptTask(mode="food", query="peanut butter", limit=5, reason="食品召回", focus="召回原因"),
            PromptTask(mode="device_event", query="insulin pump", limit=5, reason="器械事件", focus="事件类型"),
        ]

    monkeypatch.setattr("app.services.prompt_planner.PromptPlannerAgent.plan", fake_plan)
    streamed_events = []
    result = FDAPromptAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts").run(
        {"prompt": "请综合分析 ibuprofen、peanut butter 和 insulin pump。", "limit": 5, "max_tasks": 5, "language": "zh-CN"},
        on_event=streamed_events.append,
    )

    assert streamed_events
    assert streamed_events[0].step == "收到自然语言 Prompt"
    assert any(event.step.startswith("任务 1 /") for event in streamed_events)
    assert len(result.parsed_tasks) == 3
    assert len(result.child_results) == 3
    assert not result.failed_tasks
    assert len(result.api_queries) >= 3
    assert len(result.charts) == 9
    assert "综合公共安全数据简报" in result.aggregate_report_markdown
    assert "不构成医疗建议" in result.safety_notice


def test_prompt_planner_fails_when_llm_connection_fails(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

    class BrokenLLM:
        def __init__(self, *args, **kwargs):
            pass

        def invoke(self, *args, **kwargs):
            raise RuntimeError("Connection error.")

    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", BrokenLLM)
    planner = PromptPlannerAgent()
    try:
        planner.plan(
            "请生成 ibuprofen 不良事件、peanut butter 食品召回、insulin pump 器械事件的公开安全数据简报。",
            default_limit=25,
            max_tasks=5,
        )
    except PromptPlanningError as exc:
        assert "LLM 连接失败" in str(exc)
    else:
        raise AssertionError("LLM 连接失败时不应改用本地启发式解析")


def test_prompt_agent_all_failed_exposes_timeline(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

    class BrokenQueryLLM:
        """Returns an unparseable search field to trigger QueryBuildingError."""

        def __init__(self, *args, **kwargs):
            pass

        def invoke(self, *args, **kwargs):
            class Response:
                content = '{"endpoint":"/drug/event.json","search":"https://bad.example/path","mode":"food","label":"ibuprofen"}'

            return Response()

    def fake_plan(self, prompt, default_limit=100, max_tasks=5):
        return [PromptTask(mode="food", query="ibuprofen", limit=5, reason="test", focus="test")]

    monkeypatch.setattr("app.services.prompt_planner.PromptPlannerAgent.plan", fake_plan)
    monkeypatch.setattr("app.services.llm_client.ChatOpenAI", BrokenQueryLLM)
    agent = FDAPromptAgent(raw_root=tmp_path / "raw", chart_root=tmp_path / "charts")

    try:
        agent.run({"prompt": "test", "limit": 5, "max_tasks": 1, "language": "zh-CN"})
    except PromptRunError as exc:
        payload = exc.payload()
    else:
        raise AssertionError("全部子任务失败时应抛出带 payload 的 PromptRunError")

    assert payload["parsed_tasks"][0]["query"] == "ibuprofen"
    assert payload["failed_tasks"]
    assert any("任务 1 / 构造 openFDA 查询" in item["step"] for item in payload["timeline"])
    assert payload["timeline"][-1]["step"] == "生成综合报告"
