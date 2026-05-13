from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import load_env
from app.agent.domain_radar import DomainDrugRadarAgent
from app.agent.graph import FDASafetyLensAgent
from app.agent.prompt_agent import FDAPromptAgent, PromptRunError
from app.models import ChatRequest, DomainRadarRequest, PromptRunRequest, RunRequest
from app.services.chat_assistant import ChatAssistantError, SafetyLensChatAssistant
from app.services.prompt_planner import PromptPlanningError

load_env()

ROOT = Path(__file__).resolve().parents[2]
CHART_ROOT = ROOT / "outputs" / "charts"
RAW_ROOT = ROOT / "evidence" / "raw"
STATIC_ROOT = Path(__file__).resolve().parent / "static"
FRONTEND_DIST_ROOT = ROOT / "frontend" / "dist"
FRONTEND_ASSETS_ROOT = FRONTEND_DIST_ROOT / "assets"

app = FastAPI(title="FDA Safety Lens API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = FDASafetyLensAgent(raw_root=RAW_ROOT, chart_root=CHART_ROOT)
prompt_agent = FDAPromptAgent(raw_root=RAW_ROOT, chart_root=CHART_ROOT)
domain_radar_agent = DomainDrugRadarAgent(raw_root=RAW_ROOT, chart_root=CHART_ROOT)
chat_assistant = SafetyLensChatAssistant()

app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")
if FRONTEND_ASSETS_ROOT.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_ASSETS_ROOT), name="frontend-assets")


@app.get("/")
def index():
    return FileResponse(STATIC_ROOT / "index.html")


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "ok": True,
        "chart_root": str(CHART_ROOT),
        "raw_root": str(RAW_ROOT),
        "llm_enabled": agent.writer.has_llm,
        "domain_radar": True,
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    try:
        return chat_assistant.reply(req.model_dump())
    except ChatAssistantError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/prompt-runs")
def prompt_run(req: PromptRunRequest):
    try:
        return prompt_agent.run(req.model_dump())
    except PromptRunError as exc:
        raise HTTPException(status_code=422, detail=exc.payload()) from exc
    except PromptPlanningError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/prompt-runs/stream")
def prompt_run_stream(req: PromptRunRequest):
    return _stream_agent_run(lambda on_event: prompt_agent.run(req.model_dump(), on_event=on_event))


@app.post("/api/domain-radar")
def domain_radar(req: DomainRadarRequest):
    try:
        return domain_radar_agent.run(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/domain-radar/stream")
def domain_radar_stream(req: DomainRadarRequest):
    return _stream_agent_run(lambda on_event: domain_radar_agent.run(req.model_dump(), on_event=on_event))


def _stream_agent_run(run_callable: Callable[[Callable[[Any], None]], Any]):
    def emit():
        events: queue.Queue[dict[str, Any]] = queue.Queue()

        def on_event(event):
            events.put({"type": "timeline", "event": event.model_dump()})

        def worker():
            try:
                result = run_callable(on_event)
                payload = result if isinstance(result, dict) else result.model_dump()
                events.put({"type": "final", "result": payload})
            except PromptRunError as exc:
                events.put({"type": "error", "detail": str(exc), "result": exc.payload()})
            except Exception as exc:
                events.put({"type": "error", "detail": str(exc)})
            finally:
                events.put({"type": "done"})

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = events.get()
            if item["type"] == "done":
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(emit(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/runs")
def run(req: RunRequest):
    try:
        result = agent.run(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return result


@app.post("/api/runs/stream")
def run_stream(req: RunRequest):
    return _stream_agent_run(lambda on_event: agent.run(req.model_dump(), on_event=on_event))


@app.get("/api/artifacts/{run_id}/{filename}")
def artifact(run_id: str, filename: str):
    safe_run = "".join(ch for ch in run_id if ch.isalnum() or ch in "-_")
    safe_name = Path(filename).name
    chart = CHART_ROOT / safe_run / safe_name
    raw = RAW_ROOT / safe_run / safe_name
    if chart.exists():
        return FileResponse(chart)
    if raw.exists():
        return FileResponse(raw, media_type="application/json")
    raise HTTPException(status_code=404, detail="Artifact not found")
