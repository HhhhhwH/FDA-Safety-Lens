from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


RunMode = Literal["auto", "drug", "food", "device", "device_event", "device_recall", "ambiguous"]
TargetPersona = Literal["clinical_hcp", "pv_expert", "investor"]
ReportLanguage = Literal["zh-CN", "en-US", "bilingual"]


class RunRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=240)
    mode: RunMode = "auto"
    device_submode: Literal["auto", "event", "recall"] = "auto"
    limit: int = Field(100, ge=1, le=500)
    date_start: str | None = Field(default=None, pattern=r"^\d{8}$")
    date_end: str | None = Field(default=None, pattern=r"^\d{8}$")
    language: Literal["zh-CN"] = "zh-CN"
    target_persona: TargetPersona = "clinical_hcp"
    report_language: ReportLanguage = "zh-CN"


class PromptRunRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1200)
    limit: int = Field(100, ge=1, le=500)
    max_tasks: int = Field(5, ge=1, le=5)
    language: Literal["zh-CN"] = "zh-CN"
    target_persona: TargetPersona = "clinical_hcp"
    report_language: ReportLanguage = "zh-CN"


class DomainRadarRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=240)
    candidate_limit: int = Field(5, ge=2, le=10)
    limit_per_drug: int = Field(50, ge=1, le=200)
    top_n: int = Field(8, ge=3, le=15)
    include_clinical_trials: bool = True
    language: Literal["zh-CN"] = "zh-CN"
    target_persona: TargetPersona = "clinical_hcp"
    report_language: ReportLanguage = "zh-CN"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1200)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
    current_query: str = ""
    current_workflow: Literal["domain", "standard", "prompt"] = "domain"
    result_context: dict[str, Any] = Field(default_factory=dict)
    language: Literal["zh-CN"] = "zh-CN"
    target_persona: TargetPersona = "clinical_hcp"


class ChatResponse(BaseModel):
    reply: str
    recommended_workflow: Literal["domain", "standard", "prompt"] = "domain"
    suggested_query: str = ""
    run_ready: bool = False
    rationale: str = ""


class PromptTask(BaseModel):
    mode: Literal["drug", "food", "device_event", "device_recall"]
    query: str = Field(..., min_length=1, max_length=240)
    date_start: str | None = Field(default=None, pattern=r"^\d{8}$")
    date_end: str | None = Field(default=None, pattern=r"^\d{8}$")
    limit: int = Field(100, ge=1, le=500)
    reason: str = ""
    focus: str = ""


class TimelineEvent(BaseModel):
    step: str
    status: Literal["pending", "running", "success", "warning", "error"]
    detail: str
    artifact: str | None = None


class ApiQuery(BaseModel):
    endpoint: str
    search: str
    limit: int | None = None
    count: str | None = None
    skip: int | None = None
    used_api_key: bool
    url: str


class QuerySummary(BaseModel):
    user_query: str
    mode: str
    endpoint: str
    search_query: str
    limit: int
    returned_records: int
    total_matches: int | None = None
    used_api_key: bool


class ChartArtifact(BaseModel):
    title: str
    kind: str
    filename: str
    url: str


class NewsArticle(BaseModel):
    title: str
    url: str
    source: str = ""
    domain: str = ""
    published_at: str = ""
    language: str = ""


class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    domain: str = ""
    source: str = "DuckDuckGo"


class PubMedArticle(BaseModel):
    pmid: str
    title: str
    journal: str = ""
    published_year: str = ""
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    url: str = ""


class SafetyBriefResult(BaseModel):
    run_id: str
    query_summary: QuerySummary
    api_queries: list[ApiQuery]
    timeline: list[TimelineEvent]
    key_findings: list[str]
    charts: list[ChartArtifact]
    evidence_table: list[dict[str, Any]]
    limitations: list[str]
    safety_notice: str
    report_markdown: str
    analysis: dict[str, Any]
    raw_evidence_files: list[str]
    customer_insights: dict[str, Any] = Field(default_factory=dict)
    verification: dict[str, Any] = Field(default_factory=dict)
    news_articles: list[NewsArticle] = Field(default_factory=list)
    web_results: list[WebSearchResult] = Field(default_factory=list)
    pubmed_articles: list[PubMedArticle] = Field(default_factory=list)


class PromptRunResult(BaseModel):
    run_id: str
    prompt: str
    parsed_tasks: list[PromptTask]
    child_results: list[dict[str, Any]]
    failed_tasks: list[dict[str, Any]]
    timeline: list[TimelineEvent]
    combined_key_findings: list[str]
    aggregate_report_markdown: str
    api_queries: list[ApiQuery]
    charts: list[ChartArtifact]
    limitations: list[str]
    safety_notice: str
    customer_insights: dict[str, Any] = Field(default_factory=dict)
    news_articles: list[NewsArticle] = Field(default_factory=list)
    web_results: list[WebSearchResult] = Field(default_factory=list)
    pubmed_articles: list[PubMedArticle] = Field(default_factory=list)


class DomainParsedIntent(BaseModel):
    domain: str
    input_type: str
    analysis_focus: list[str] = Field(default_factory=list)
    candidate_count: int
    include_clinical_trials: bool


class DrugCandidate(BaseModel):
    name: str
    source: str
    reason: str = ""


class DrugResolution(BaseModel):
    input_name: str
    valid: bool
    resolved_name: str | None = None
    generic_names: list[str] = Field(default_factory=list)
    brand_names: list[str] = Field(default_factory=list)
    label_warning_summary: str = ""
    source: str = "openFDA drug/label"
    reason: str = ""


class DomainDrugMetric(BaseModel):
    drug: str
    input_name: str
    returned_records: int
    total_matches: int | None = None
    top_reactions: list[dict[str, Any]] = Field(default_factory=list)
    serious_distribution: dict[str, int] = Field(default_factory=dict)
    label_warning_summary: str = ""
    clinical_trials_count: int | None = None
    event_query: str = ""
    label_query: str = ""
    disproportionality_signals: list[dict[str, Any]] = Field(default_factory=list)
    signal_summary: dict[str, Any] = Field(default_factory=dict)


class DomainRadarResult(BaseModel):
    run_id: str
    user_query: str
    parsed_intent: DomainParsedIntent
    agents: list[str]
    candidates: list[DrugCandidate]
    resolutions: list[DrugResolution]
    drug_metrics: list[DomainDrugMetric]
    api_queries: list[ApiQuery]
    timeline: list[TimelineEvent]
    charts: list[ChartArtifact]
    evidence_table: list[dict[str, Any]]
    limitations: list[str]
    safety_notice: str
    report_markdown: str
    analysis: dict[str, Any]
    raw_evidence_files: list[str]
    customer_insights: dict[str, Any] = Field(default_factory=dict)
    verification: dict[str, Any] = Field(default_factory=dict)
    news_articles: list[NewsArticle] = Field(default_factory=list)
    web_results: list[WebSearchResult] = Field(default_factory=list)
    pubmed_articles: list[PubMedArticle] = Field(default_factory=list)


class AmbiguousResult(BaseModel):
    run_id: str
    mode: Literal["ambiguous"] = "ambiguous"
    timeline: list[TimelineEvent]
    candidates: list[str]
    message: str
