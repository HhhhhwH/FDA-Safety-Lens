"""Tests for ReportCritic — LLM mocked."""

from __future__ import annotations

from app.services.report_critic import ReportCritic, CritiqueResult


class FakeLLM:
    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, prompt):
        class R:
            content = (
                '{"overall_score": 6, "summary": "报告整体可靠但有 2 处可改。", "issues": ['
                '{"severity": "must-fix", "category": "missing-section", '
                '"section": "(末尾)", "excerpt": "", "issue": "缺少数据局限性章节。", '
                '"suggested_fix": "追加 ## 数据局限性。"},'
                '{"severity": "should-fix", "category": "overclaim", '
                '"section": "## 临床发现", "excerpt": "metformin 引发乳酸性酸中毒", '
                '"issue": "用了因果语言。", "suggested_fix": "改为 \\\"与...相关报告\\\"。"}'
                ']}'
            )
        return R()


def test_critic_parses_llm_response(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setattr("app.services.report_critic.create_chat_openai", lambda *a, **k: FakeLLM())
    critic = ReportCritic()
    result = critic.critique(
        report_markdown="# 报告\n\n## 临床发现\nmetformin 引发乳酸性酸中毒。\n",
        evidence_summary={"drug_metrics": [{"drug": "metformin"}]},
        target_persona="clinical_hcp",
    )
    assert isinstance(result, CritiqueResult)
    assert result.used_llm is True
    assert result.overall_score == 6
    assert len(result.issues) == 2
    severities = {i.severity for i in result.issues}
    assert "must-fix" in severities
    categories = {i.category for i in result.issues}
    assert "overclaim" in categories
    assert result.must_fix_count == 1


def test_critic_fallback_without_llm(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    critic = ReportCritic()
    # report missing both required sections
    result = critic.critique(
        report_markdown="# 报告\n\n仅有正文，没有局限性也没有非医疗提示。",
        evidence_summary={},
    )
    assert result.used_llm is False
    # Should flag both missing-section issues
    assert result.must_fix_count == 2
    categories = {i.category for i in result.issues}
    assert categories == {"missing-section"}


def test_critic_fallback_with_required_sections(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    critic = ReportCritic()
    result = critic.critique(
        report_markdown=(
            "# 报告\n本文。\n## 数据局限性\n报告偏差。\n"
            "## 非医疗建议提示\n本系统不提供医疗诊断。"
        ),
        evidence_summary={},
    )
    assert result.must_fix_count == 0


def test_critic_handles_llm_exception(monkeypatch):
    """If LLM raises, critic returns an empty issues list with neutral score."""
    monkeypatch.setenv("OPENAI_API_KEY", "fake")

    def boom(*args, **kwargs):
        class FakeBoom:
            def invoke(self, *a, **k):
                raise RuntimeError("connection reset")
        return FakeBoom()

    monkeypatch.setattr("app.services.report_critic.create_chat_openai", boom)
    critic = ReportCritic()
    result = critic.critique("something", {})
    assert result.used_llm is False
    assert "LLM 评审失败" in result.summary
    assert result.issues == []


def test_critic_to_dict_serializable():
    result = CritiqueResult(issues=[], overall_score=10, summary="ok", used_llm=True)
    d = result.to_dict()
    assert d["overall_score"] == 10
    assert d["must_fix_count"] == 0
    assert "issues" in d


def test_critic_empty_report():
    critic = ReportCritic()
    result = critic.critique("", {})
    # Empty report should fall through to fallback (LLM call would be wasteful)
    assert result.used_llm is False
