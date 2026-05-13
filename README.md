# FDA Safety Lens

FDA Safety Lens is a multi-source public safety intelligence Agent for drugs, foods, and medical devices. It combines openFDA, ClinicalTrials.gov, PubMed, DuckDuckGo, and non-FDA news signals, then produces traceable evidence tables, charts, customer-facing signal cards, evidence matrices, and bilingual review reports.

This is not a medical diagnosis tool and does not provide individualized health or medication advice.

## Data Sources

- openFDA: regulatory public safety data.
- ClinicalTrials.gov: clinical trial registration background.
- PubMed: biomedical literature leads.
- DuckDuckGo: public web search leads through `ddgs`.
- News: non-FDA news background leads.
- LLM: planning, chat, and report writing only; it is not a factual source.

For Domain Radar, Chinese domain queries such as `糖尿病用药` are normalized into broader English search phrases before calling PubMed, DuckDuckGo, and news retrieval. This avoids overly narrow mixed Chinese/English queries that often return zero external results.

## Install

Create or activate a Python environment, then install backend dependencies:

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
pip install -r requirements.txt
```

Current key dependencies are listed in `backend/requirements.txt`, including:

- `fastapi`
- `uvicorn[standard]`
- `requests`
- `pandas`
- `matplotlib`
- `pydantic`
- `langgraph`
- `langchain-openai`
- `socksio`
- `pytest`
- `ddgs`

The project reads `.env` by itself, so `python-dotenv` is not required.

## Run Locally

Using the prepared local environment:

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The useful Python virtual environment is `.agent-env/`. A similarly named `.agent-envv/` directory is not part of the current project state.

Then open:

```text
http://127.0.0.1:8000/
```

The active frontend is served by FastAPI from `backend/app/static/index.html`. The repository may still contain a separate `frontend/` directory, but the current local demo does not require a Node/Vite server.

If using WSL, check the WSL IP with:

```bash
hostname -I
```

Then open `http://<WSL-IP>:8000/` from Windows if needed.

## Environment

Create `/mnt/disk1/hjj/FDA-Safety-Lens/.env`:

```bash
OPENFDA_API_KEY=
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.siliconflow.cn/v1
OPENAI_MODEL=deepseek-ai/DeepSeek-V4-Flash
OPENAI_VERIFY_SSL=true

NCBI_API_KEY=
NCBI_EMAIL=
```

Notes:

- `OPENFDA_API_KEY` is optional but recommended to reduce openFDA rate-limit issues.
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` configure the OpenAI-compatible LLM provider.
- `NCBI_API_KEY` and `NCBI_EMAIL` are optional for PubMed / NCBI E-utilities.
- Set `OPENAI_VERIFY_SSL=false` only for a trusted private HTTPS gateway with certificate mismatch.

## Main Workflows

- Domain Radar: query a disease area or drug class, such as `糖尿病用药`.
- Standard Brief: query one drug, food, or medical device topic.
- Prompt Agent: split a complex prompt into multiple safety-data tasks.
- Agent Chat: clarify user intent and fill the search form.

## Customer Intelligence

Each run can produce a customer-facing layer before the detailed report:

- Executive Brief
- Signal Cards
- Evidence Matrix
- Next Steps

Implementation:

```text
backend/app/services/evidence_synthesizer.py
```

The report can now be generated from different customer perspectives:

- `clinical_hcp`: clinical safety digest for physicians and pharmacists.
- `pv_expert`: pharmacovigilance / R&D signal triage brief.
- `investor`: regulatory and market-risk radar for healthcare investors.

The request payload also supports `report_language`:

- `zh-CN`: Chinese deep report, default.
- `en-US`: English report only.
- `bilingual`: Chinese report first, English report second.

The backend filters low-value administrative reaction terms such as `Unevaluable event` from top clinical reaction summaries, and label warnings are summarized instead of being copied as truncated English text.

Reports use a two-pass generation flow:

1. Evidence draft: the existing agents compile traceable facts, numbers, source context, charts, and limitations.
2. Human-readable report: `backend/app/services/report_polisher.py` sends the draft plus persona instructions to the LLM for a second-pass rewrite.

If the second pass fails or times out, the system keeps the evidence draft instead of failing the run.

If the action chain shows `ReportPolisher` timeout, it means the LLM provider did not return in time. It is not a rules restriction. The run is still valid, but the displayed report falls back to the first-pass evidence draft.

## External Search Notes

PubMed, DuckDuckGo, and News results can be zero for three different reasons:

- The query is too narrow or mixes Chinese terms with many drug names.
- The external service times out or temporarily blocks requests.
- The current page is showing a cached result from "Recent Analyses" generated before the query-normalization fix.

For a fresh check, rerun Domain Radar instead of opening an older cached analysis. PubMed works better with `NCBI_EMAIL` and optionally `NCBI_API_KEY` configured in `.env`.

## Test

```bash
cd /mnt/disk1/hjj/FDA-Safety-Lens/backend
../.agent-env/bin/python -m pytest
```

Current expected result:

```text
9 passed
```

## Safety Boundaries

- Does not diagnose disease.
- Does not recommend starting, stopping, changing, increasing, or reducing medication.
- Does not treat adverse event counts as incidence.
- Does not infer causality from FAERS or MAUDE reports.
- Does not rank drugs by safety.
- Every report should include data limitations and a non-medical advice notice.
