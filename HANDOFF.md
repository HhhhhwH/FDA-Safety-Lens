# FDA Safety Lens 项目交接文档

本文档用于项目交接、课程答辩、独立部署和二次开发。当前项目路径为：

```bash
/mnt/disk1/hjj/FDA-Safety-Lens
```

## 1. 项目定位

FDA Safety Lens 是一个面向药品、食品、医疗器械公共安全情报的多源 Agent 系统。它不是单纯的数据查询工具，而是把官方监管数据、临床试验登记、医学文献、公开网页和新闻线索整合起来，输出可追溯、可复核、可汇报的安全情报简报。

推荐产品表述：

> FDA Safety Lens 是一个面向药品安全与监管情报的 Agent，自动整合官方数据库、医学文献和公开舆情，生成可追溯的安全监测简报。

当前核心价值：

- 帮用户把自然语言问题拆成可执行检索任务。
- 自动调用 openFDA、ClinicalTrials.gov、PubMed、DuckDuckGo、News 等来源。
- 生成图表、Evidence Table、API Trace 和中英文报告。
- 在报告前增加客户可用的 `Customer Intelligence`：管理摘要、信号卡、证据矩阵、下一步建议。
- 明确区分事实来源和 LLM 生成内容，避免把不良事件报告误读为因果关系或真实发生率。

重要安全边界：

- 本系统只解释公开数据，不提供医疗诊断、治疗建议或个体化用药建议。
- 不得用报告判断哪个药更安全或更适合任何个人。
- openFDA/FAERS/MAUDE 等不良事件报告不能解释为因果关系或真实发生率。
- 新闻、DuckDuckGo、PubMed 只作为背景线索和人工复核入口。
- LLM 不是事实来源，只负责规划、组织和报告生成。

## 2. 当前能力

### 2.1 单对象 Safety Brief

支持用户查询单个对象或关键词：

- 药品不良事件：openFDA `/drug/event.json`
- 食品召回：openFDA `/food/enforcement.json`
- 医疗器械事件：openFDA `/device/event.json`
- 医疗器械召回：openFDA `/device/enforcement.json`

输出包括：

- Safety Brief 报告
- 图表
- Evidence Table
- API Trace
- 非 FDA 新闻线索
- DuckDuckGo 公开网页线索
- PubMed 文献线索
- Customer Intelligence

### 2.2 Prompt 多任务 Agent

用户输入自然语言 prompt，系统通过 LLM 拆成多个任务，然后逐个执行。

示例：

```text
请综合分析 ibuprofen 药品不良事件、peanut butter 食品召回、insulin pump 器械事件。
```

输出包括：

- parsed tasks
- child results
- failed tasks
- 综合报告
- 多任务级 Customer Intelligence

### 2.3 Domain Drug Radar

用户不需要输入具体药名，可以输入疾病领域、用药场景或药物类别。

示例：

- 糖尿病用药
- 止痛药
- 减肥药
- 降压药
- 抗过敏药

系统流程：

1. 解析领域。
2. 生成候选药物。
3. 使用 openFDA drug/label 校验药物名称。
4. 批量查询 openFDA drug/event。
5. 可选查询 ClinicalTrials.gov 登记数量。
6. 检索非 FDA 新闻、DuckDuckGo 公开网页、PubMed 文献。
7. 生成图表、证据表、综述报告和客户情报摘要。

### 2.4 Agent Chat

前端右侧有对话窗口，用于帮助用户把模糊需求变成可执行查询。

主要用途：

- 理解用户想查什么。
- 推荐工作流：Domain Radar、Standard Brief、Prompt。
- 建议查询词。
- 一键填入检索框。
- 提醒公开数据边界。

### 2.5 Customer Intelligence

这是当前项目最重要的产品化增强。

它把“数据、图表、链接”进一步加工成客户有用的信息：

- `Executive Brief`：管理层摘要。
- `Signal Cards`：安全关注点卡片。
- `Evidence Matrix`：证据矩阵，横向对比 openFDA、Label、ClinicalTrials.gov、PubMed、Web/News。
- `Next Steps`：建议下一步人工复核动作。

实现文件：

```text
backend/app/services/evidence_synthesizer.py
```

该模块是确定性规则，不依赖 LLM。因此即使 LLM 超时，也能稳定输出客户情报层。

当前已支持三种报告视角：

- `clinical_hcp`：临床医生/药师版，强调黑框警告、严重报告、高危反应和临床复核重点。
- `pv_expert`：药企药物警戒/研发版，强调可追溯信号初筛、serious 字段、标签和 API Trace。
- `investor`：医疗投资/市场版，强调召回、监管关注、标签警告、新闻/网页舆情和市场风险入口。

当前已支持三种报告语言：

- `zh-CN`：默认中文深度报告。
- `en-US`：仅英文报告。
- `bilingual`：中文在前，英文在后。

系统还加入了低价值行政术语过滤，例如 `Unevaluable event`、`No adverse event`、`Product quality issue` 等，不再把它们作为核心临床 Top reaction 展示；标签警告会被提炼为风险摘要，不再直接截断英文原文塞入正文。

报告现在采用 two-pass 生成：

1. `Evidence Draft`：原 Agent 汇总可追溯事实、数字、证据表、来源上下文、图表和局限性。
2. `Human Report`：`backend/app/services/report_polisher.py` 将事实草稿和客户视角提示词再次发送给 LLM，改写为更适合人阅读的报告。

如果二次润色超时或失败，系统会在行动链中给出 warning，并保留第一轮事实草稿，不会让整个分析失败。

## 3. 技术栈

后端：

- Python 3.12 当前环境
- FastAPI
- Uvicorn
- Pydantic v2
- requests
- pandas
- matplotlib
- langgraph
- langchain-openai
- ddgs
- pytest

前端：

- 当前主要使用 `backend/app/static/index.html`
- 原生 HTML/CSS/JavaScript
- 由 FastAPI 直接服务

说明：

- 项目中仍保留 `frontend/` 目录，但当前实际运行的主界面是 `backend/app/static/index.html`。
- `backend/app/main.py` 当前服务静态页面和 API。

## 4. 数据源与来源可信度

当前已接入来源：

| 来源 | 是否已接入 | 用途 | 可信度说明 |
|---|---:|---|---|
| openFDA | 是 | 药品不良事件、标签、食品召回、器械事件/召回 | 官方监管公开数据，可信度高；但不良事件报告不能证明因果，也不能代表真实发生率 |
| ClinicalTrials.gov | 是 | 临床试验登记数量 | 官方登记数据，可信度高；登记数量不代表疗效、安全性结论或研究质量 |
| PubMed | 是 | 医学文献背景 | 适合补充研究线索；单篇文献不能代表临床共识，摘要不能替代全文审读 |
| DuckDuckGo | 是 | 公开网页检索 | 覆盖面广；可信度取决于具体网站，需要人工复核 |
| News | 是 | 非 FDA 新闻背景线索 | 只作背景参考；可能存在重复报道、选择性报道和标题偏差 |
| LLM | 是 | 任务规划、对话、报告生成 | 不是事实来源；必须受 API Trace、Evidence Table 和原始数据约束 |

外部检索相关文件：

```text
backend/app/services/news_search.py
backend/app/services/web_search.py
backend/app/services/pubmed.py
```

Domain Radar 对中文领域问题做了外部检索归一化：例如 `糖尿病用药` 会转换为 `diabetes medications` 这类英文背景词，再组合少量候选药物进行 PubMed、DuckDuckGo 和新闻检索。这样可以避免“中文领域词 + 多个英文药名 + safety/adverse events”过窄导致外部检索全为 0。

相关实现位于：

```text
backend/app/agent/domain_radar.py
```

重点方法：

- `_english_context_query`
- `_news_query`
- `_external_context_query`
- `_pubmed_context_query`

## 5. 目录结构

```text
FDA-Safety-Lens/
├── README.md
├── HANDOFF.md
├── .env
├── .agent-env/
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── models.py
│   │   ├── config.py
│   │   ├── agent/
│   │   │   ├── graph.py
│   │   │   ├── prompt_agent.py
│   │   │   └── domain_radar.py
│   │   ├── services/
│   │   │   ├── openfda.py
│   │   │   ├── cleaner.py
│   │   │   ├── analyzer.py
│   │   │   ├── visualizer.py
│   │   │   ├── report_writer.py
│   │   │   ├── report_polisher.py
│   │   │   ├── router.py
│   │   │   ├── query_builder.py
│   │   │   ├── prompt_planner.py
│   │   │   ├── chat_assistant.py
│   │   │   ├── news_search.py
│   │   │   ├── web_search.py
│   │   │   ├── pubmed.py
│   │   │   ├── evidence_synthesizer.py
│   │   │   ├── llm_client.py
│   │   │   ├── llm_errors.py
│   │   │   └── domain_drug_seed.json
│   │   └── static/
│   │       └── index.html
│   └── tests/
├── evidence/
│   └── raw/
└── outputs/
    └── charts/
```

关键文件说明：

- `backend/app/main.py`：FastAPI 入口，注册 API、流式接口、静态前端。
- `backend/app/models.py`：所有请求/响应 Pydantic 模型。
- `backend/app/agent/graph.py`：标准单任务 Safety Brief Agent。
- `backend/app/agent/prompt_agent.py`：多任务 Prompt Agent。
- `backend/app/agent/domain_radar.py`：领域药物雷达核心实现。
- `backend/app/services/evidence_synthesizer.py`：客户情报层，生成 Executive Brief、Signal Cards、Evidence Matrix、Next Steps。
- `backend/app/services/report_polisher.py`：二次报告润色层，把事实草稿改写成人更容易阅读的客户报告；失败时保留事实草稿。
- `backend/app/static/index.html`：当前主前端。
- `evidence/raw/<run_id>/`：每次运行保存的原始 API JSON。
- `outputs/charts/<run_id>/`：每次运行生成的图表文件。

## 6. 环境变量

项目根目录 `.env` 示例：

```bash
OPENFDA_API_KEY=
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.siliconflow.cn/v1
OPENAI_MODEL=deepseek-ai/DeepSeek-V4-Flash
OPENAI_VERIFY_SSL=true

NCBI_API_KEY=
NCBI_EMAIL=
```

说明：

- `OPENFDA_API_KEY` 可选。未配置时仍可调用 openFDA，但更容易限流或超时。
- `OPENAI_API_KEY` 用于 LLM 路由、Prompt 拆解、报告生成、对话。
- `OPENAI_BASE_URL` 可指向 OpenAI-compatible 服务，例如硅基流动。
- `OPENAI_MODEL` 当前可使用 `deepseek-ai/DeepSeek-V4-Flash`。
- `OPENAI_VERIFY_SSL=false` 只建议用于可信私有网关证书不匹配的场景。
- `NCBI_API_KEY` 可选，用于 PubMed/NCBI E-utilities 更高频率访问。
- `NCBI_EMAIL` 可选，建议填写联系邮箱，符合 NCBI 使用规范。

注意不要把真实 API key 写入提交记录或公开文档。

## 7. 本地运行

当前已配置本地 Python 环境：

```bash
/mnt/disk1/hjj/FDA-Safety-Lens/.agent-env
```

当前确认存在并使用的是 `.agent-env/`。如果看到 `.agent-envv/` 这类相似名字，它不是当前运行链路需要的环境；不要直接删除，先确认是否是同伴本地临时创建的目录。

启动后端：

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

访问：

```text
http://127.0.0.1:8000/
```

WSL 场景下也可以用 WSL IP 访问，例如：

```text
http://172.x.x.x:8000/
```

WSL IP 会变化，可用下面命令查看：

```bash
hostname -I
```

健康检查：

```bash
curl http://127.0.0.1:8000/api/health
```

如果 8000 被占用：

```bash
ss -ltnp | grep 8000
kill <pid>
```

然后重新启动后端。

## 8. API 说明

### 8.1 健康检查

```http
GET /api/health
```

返回字段：

- `ok`
- `chart_root`
- `raw_root`
- `openfda_api_key`
- `llm_enabled`
- `domain_radar`

### 8.2 标准单任务 Safety Brief

同步接口：

```http
POST /api/runs
```

流式接口：

```http
POST /api/runs/stream
```

请求示例：

```json
{
  "query": "ibuprofen adverse events",
  "mode": "auto",
  "device_submode": "auto",
  "limit": 100,
  "date_start": null,
  "date_end": null,
  "language": "zh-CN",
  "target_persona": "clinical_hcp",
  "report_language": "zh-CN"
}
```

`target_persona` 可选：`clinical_hcp`、`pv_expert`、`investor`。

`report_language` 可选：`zh-CN`、`en-US`、`bilingual`。

核心返回字段：

- `run_id`
- `query_summary`
- `api_queries`
- `timeline`
- `key_findings`
- `charts`
- `evidence_table`
- `limitations`
- `safety_notice`
- `report_markdown`
- `analysis`
- `raw_evidence_files`
- `news_articles`
- `web_results`
- `pubmed_articles`
- `customer_insights`

### 8.3 Prompt 多任务综合简报

同步接口：

```http
POST /api/prompt-runs
```

流式接口：

```http
POST /api/prompt-runs/stream
```

请求示例：

```json
{
  "prompt": "请综合分析 ibuprofen 药品不良事件、peanut butter 食品召回、insulin pump 器械事件。",
  "limit": 100,
  "max_tasks": 5,
  "language": "zh-CN",
  "target_persona": "clinical_hcp",
  "report_language": "zh-CN"
}
```

核心返回字段：

- `run_id`
- `prompt`
- `parsed_tasks`
- `child_results`
- `failed_tasks`
- `timeline`
- `combined_key_findings`
- `aggregate_report_markdown`
- `api_queries`
- `charts`
- `limitations`
- `safety_notice`
- `news_articles`
- `web_results`
- `pubmed_articles`
- `customer_insights`

### 8.4 Domain Drug Radar

同步接口：

```http
POST /api/domain-radar
```

流式接口：

```http
POST /api/domain-radar/stream
```

请求示例：

```json
{
  "query": "糖尿病用药",
  "candidate_limit": 5,
  "limit_per_drug": 25,
  "top_n": 8,
  "include_clinical_trials": true,
  "language": "zh-CN",
  "target_persona": "clinical_hcp",
  "report_language": "zh-CN"
}
```

核心返回字段：

- `run_id`
- `user_query`
- `parsed_intent`
- `agents`
- `candidates`
- `resolutions`
- `drug_metrics`
- `api_queries`
- `timeline`
- `charts`
- `evidence_table`
- `limitations`
- `safety_notice`
- `report_markdown`
- `analysis`
- `raw_evidence_files`
- `news_articles`
- `web_results`
- `pubmed_articles`
- `customer_insights`

### 8.5 Agent Chat

```http
POST /api/chat
```

用途：

- 根据用户自然语言推荐工作流。
- 给出建议查询词。
- 给前端一键填入查询框。
- 在有结果上下文时辅助解释。

### 8.6 图表和原始证据文件

```http
GET /api/artifacts/{run_id}/{filename}
```

用于读取：

- `outputs/charts/<run_id>/<filename>`
- `evidence/raw/<run_id>/<filename>`

## 9. 流式接口协议

三个主要流式接口都返回 NDJSON：

- `/api/runs/stream`
- `/api/prompt-runs/stream`
- `/api/domain-radar/stream`

每一行是一个 JSON 对象。

Timeline 事件：

```json
{
  "type": "timeline",
  "event": {
    "step": "PubMedSearchTool",
    "status": "running",
    "detail": "检索 PubMed 文献摘要作为医学文献背景。",
    "artifact": null
  }
}
```

最终结果：

```json
{
  "type": "final",
  "result": {}
}
```

错误：

```json
{
  "type": "error",
  "detail": "错误信息",
  "result": {}
}
```

前端会逐行读取流式响应，将每个 `timeline` 事件追加到行动链中，不再覆盖旧事件。

## 10. 当前 Agent 链路

### 10.1 标准单任务链路

核心文件：

```text
backend/app/agent/graph.py
```

大致顺序：

1. `QueryRouterAgent`
2. `QueryBuilderTool`
3. `OpenFDATool`
4. `DataCleanerTool`
5. `AnalyzerTool`
6. `VisualizationTool`
7. `ReportWriterAgent`
8. `NewsSearchTool`
9. `DuckDuckGoSearchTool`
10. `PubMedSearchTool`
11. `EvidenceSynthesizer`
12. `ReportPolisher`

### 10.2 Domain Drug Radar 链路

核心文件：

```text
backend/app/agent/domain_radar.py
```

大致顺序：

1. `DomainParserAgent`
2. `DrugCandidateAgent`
3. `DrugResolverTool`
4. `MultiDrugOpenFDATool`
5. `ClinicalTrialsTool`
6. `MultiDrugAnalyzer`
7. `DomainVisualizationTool`
8. `DomainReportWriterAgent`
9. `NewsSearchTool`
10. `DuckDuckGoSearchTool`
11. `PubMedSearchTool`
12. `EvidenceSynthesizer`
13. `ReportPolisher`

### 10.3 Prompt 多任务链路

核心文件：

```text
backend/app/agent/prompt_agent.py
```

大致顺序：

1. `PromptPlannerAgent`
2. 多个 `FDASafetyLensAgent` 子任务
3. `ReportWriterAgent.write_aggregate`
4. 聚合 News/Web/PubMed 结果
5. `EvidenceSynthesizer.for_prompt`
6. `ReportPolisher`

## 11. 前端说明

当前主前端：

```text
backend/app/static/index.html
```

主要区域：

- 顶部标题：FDA Safety Lens。
- 左侧：检索任务配置。
- 左下：Agent 行动链，支持滚动查看完整工具调用过程。
- 右侧：Agent Chat。
- 下方：
  - Summary metrics
  - Customer Intelligence
  - 中英双语报告
  - Visual Insights，图表可点击放大
  - Evidence Table
  - API Trace
  - Source Reliability

前端支持：

- Domain Radar
- Standard Brief
- Prompt 多任务
- Chat 推荐查询词
- Markdown 导出
- 打印/PDF
- 图表点击放大

## 12. Customer Intelligence 结构

后端返回字段：

```json
{
  "customer_insights": {
    "executive_brief": "...",
    "signal_cards": [],
    "evidence_matrix": [],
    "next_steps": [],
    "customer_value": "..."
  }
}
```

### 12.1 Executive Brief

面向客户或管理层的一段摘要。

目的：

- 先说明这次检索有什么用。
- 避免用户一上来面对 API 数字和英文标签。

### 12.2 Signal Cards

每个信号卡包含：

- `title`
- `concern`
- `evidence_strength`
- `source_trace`
- `why_it_matters`
- `recommended_action`

注意：

- 这里的 signal 是“公开数据关注点”，不是医学因果结论。

### 12.3 Evidence Matrix

用于把不同来源放在一张表里横向对照：

- openFDA
- Label
- ClinicalTrials.gov
- PubMed
- Web/News
- Interpretation

### 12.4 Next Steps

输出下一步建议，例如：

- 人工复核标签原文。
- 查看 Evidence Table 原始记录。
- 阅读 PubMed 相关文献。
- 将药物或反应术语加入 Watchlist。
- 对新闻来源做可信度分级。

## 13. 本地候选药物种子

文件：

```text
backend/app/services/domain_drug_seed.json
```

当前包含：

- `diabetes`
- `pain`
- `weight_loss`
- `hypertension`
- `allergy`

结构示例：

```json
{
  "diabetes": {
    "aliases": ["糖尿病", "diabetes", "降糖", "血糖", "2型糖尿病"],
    "drugs": ["metformin", "insulin glargine", "semaglutide"]
  }
}
```

添加新领域时：

1. 新增一个 key，例如 `asthma`。
2. `aliases` 写中文和英文触发词。
3. `drugs` 写英文通用名，尽量选择 openFDA label 能命中的名称。
4. 运行 `/api/domain-radar/stream` 验证。

## 14. 数据与输出文件

每次运行会生成一个 `run_id`。

原始 API 响应保存到：

```text
evidence/raw/<run_id>/
```

图表保存到：

```text
outputs/charts/<run_id>/
```

用途：

- 审计 API 调用结果。
- 复查报告证据。
- 前端图表加载。

注意：

- 输出文件会持续增长。
- 不建议把大量运行产物提交到 Git。
- 部署到服务器时建议定期清理旧 run。

## 15. 测试

后端测试：

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m pytest
```

当前通过情况：

```text
9 passed
```

测试覆盖重点：

- `test_analyzer.py`：统计逻辑。
- `test_query_builder.py`：查询构造输出校验。
- `test_sample_runs.py`：标准 drug/food/device 样例链路。
- `test_prompt_agent.py`：Prompt 多任务 Agent。
- `test_domain_radar.py`：Domain Drug Radar 多药物链路。
- `test_news_search.py`：新闻检索逻辑。

测试中 mock 了 openFDA、LLM 或外部请求，避免依赖真实网络。

## 16. 常见问题

### 16.1 openFDA request timed out

含义：

- openFDA 官方接口请求超时。
- 可能是网络、代理、openFDA 响应慢、查询过宽或未配置 API key。

处理：

- 配置 `OPENFDA_API_KEY`。
- 降低 `candidate_limit` 或 `limit_per_drug`。
- 稍后重试。
- 检查代理是否影响本地或外部网络。

### 16.2 openFDA 429 限流

处理：

- 配置 `OPENFDA_API_KEY`。
- 降低请求量。
- 稍后重试。

### 16.3 LLM 调用失败或超时

检查：

- `OPENAI_API_KEY` 是否配置。
- `OPENAI_BASE_URL` 是否正确。
- `OPENAI_MODEL` 是否为服务商支持的模型名。
- 代理/梯子是否影响访问。
- `OPENAI_VERIFY_SSL` 是否需要调整。

说明：

- LLM 失败时，部分报告生成或 Chat 会降级。
- Customer Intelligence 是确定性模块，不依赖 LLM。
- 如果行动链显示 `ReportPolisher` 超时，表示第二轮报告润色没有在限定时间内返回；这不是规则限制，通常是模型响应慢、网络或代理问题。系统会保留第一轮事实草稿，保证结果仍可追溯。

### 16.4 DuckDuckGo 或 PubMed 检索失败

可能原因：

- 网络不可访问。
- DuckDuckGo 临时限制。
- NCBI E-utilities 请求超时。
- 查询词过窄，特别是中文领域词和多个英文药名混在一起时，PubMed/GDELT 更容易返回 0。
- 浏览器打开的是“最近分析”的旧缓存结果，而不是重新运行后的结果。

处理：

- 稍后重试。
- 为 PubMed 配置 `NCBI_EMAIL` 和可选 `NCBI_API_KEY`。
- 对 Domain Radar，当前代码会把 `糖尿病用药` 等中文领域词归一化为英文背景查询，再调用 PubMed、DuckDuckGo 和 News；如果仍为 0，优先重新运行一次，不要只看旧缓存。
- 即使失败，主流程仍会继续，行动链中会显示 warning。

### 16.5 浏览器一直转圈

常见原因：

- 只开了前端，没有开后端。
- 8000 端口被旧进程占用。
- 梯子/代理把本地地址也代理了。

处理：

- 后端命令：

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- 浏览器访问：

```text
http://127.0.0.1:8000/
```

- 如果使用代理工具，把以下地址加入直连/绕过：

```text
localhost
127.*
10.*
172.16.* 到 172.31.*
192.168.*
<local>
```

### 16.6 前端不是最新界面

当前主界面由后端静态文件服务，修改后需要重启后端并硬刷新浏览器。

## 17. 二次开发建议

### 17.1 优先增强方向

当前数据源已经足够，下一步更应增强“如何把信息变成客户价值”：

- Watchlist 监控。
- 报告导出 Markdown/PDF。
- Evidence Matrix 更精细的来源权重。
- Source Reliability 自动打分。
- 客户角色模板，例如药企 PV、监管事务、研究人员、医院药学。
- 把 Signal Cards 支持人工确认、忽略、加入监控。

### 17.2 新增数据源原则

新增独立 Tool，不要把逻辑塞进 Agent 主流程。

例如新增 DailyMed：

1. 新建 `backend/app/services/dailymed.py`。
2. 定义 `DailyMedTool`。
3. 在相关 Agent 中注入并调用。
4. 在 `models.py` 中扩展返回字段。
5. 在 `EvidenceSynthesizer` 中加入融合逻辑。
6. 在前端添加对应展示。
7. 补测试。

### 17.3 改进 Drug Resolver

当前 resolver 主要使用 openFDA drug/label 校验。可改进：

- 增加 DailyMed SPL 查询。
- 增加 RxNorm 名称标准化。
- 对复方药做拆分和标注。
- 保存多个候选标签供用户选择。

注意：

- Resolver 只负责名称校验和公开标签证据提取。
- 不要做医疗推荐。

### 17.4 报告导出

当前前端已有：

- Markdown 导出。
- 打印/PDF。

后续可新增：

```http
GET /api/runs/{run_id}/report.md
GET /api/runs/{run_id}/bundle.zip
```

### 17.5 清理任务

生产部署建议：

- 定期清理 `evidence/raw` 和 `outputs/charts`。
- 或保存到对象存储。
- 或增加数据库记录 run metadata。

### 17.6 权限和审计

如果部署到公网，建议：

- 加登录或 API key。
- 限制单用户请求频率。
- 记录请求日志。
- 保护 `.env` 和 API key。

## 18. 安全合规要求

开发或改 prompt 时必须遵守：

- 不提供诊断。
- 不提供治疗方案。
- 不提供个体化用药建议。
- 不建议开始、停止、替换、增减药物。
- 不对药物安全性做排名。
- 不把 FAERS/openFDA 不良事件报告解释为因果关系。
- 不把返回记录数解释为真实发生率。
- 每份报告必须包含数据局限性和非医疗建议提示。

相关文件：

```text
backend/app/agent/domain_radar.py
backend/app/services/report_writer.py
backend/app/services/evidence_synthesizer.py
```

关键常量：

- `DOMAIN_NOTICE`
- `DOMAIN_LIMITATIONS`
- `DRUG_NOTICE`
- `RECALL_NOTICE`

## 19. 当前已验证命令

语法检查：

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m py_compile app/models.py app/services/cleaner.py app/services/analyzer.py app/services/evidence_synthesizer.py app/services/report_writer.py app/services/report_polisher.py app/agent/graph.py app/agent/domain_radar.py app/agent/prompt_agent.py
```

后端测试：

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m pytest
```

结果：

```text
9 passed
```

启动后端：

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

访问：

```text
http://127.0.0.1:8000/
```

## 20. 快速交接检查清单

交给下一位同学前，建议确认：

- `.env` 已配置或已说明如何配置。
- `../.agent-env/bin/python -m pytest` 通过。
- `http://127.0.0.1:8000/api/health` 返回 200。
- 打开 `http://127.0.0.1:8000/` 能看到新版单页 UI。
- Domain Radar 用“糖尿病用药”能跑出候选药物、图表、Evidence Table、报告和 Customer Intelligence。
- 行动链能逐条显示工具调用过程，并可滚动查看。
- 图表可以点击放大。
- 报告中包含数据局限性和非医疗建议提示。
- Customer Intelligence 中有 Executive Brief、Signal Cards、Evidence Matrix 和 Next Steps。
