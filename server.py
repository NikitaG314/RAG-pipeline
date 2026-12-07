"""FastAPI server: JSON API for chat, evaluation and metrics, plus the static web UI."""

import threading
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from evaluation.framework import EvalReport, compare_reports, list_reports, run_evaluation
from rag.answer import answer_question_with_trace
from rag.observability import METRICS, TRACES, configure_logging

load_dotenv(override=True)
configure_logging()

WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Insurellm RAG")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Message] = Field(default_factory=list, max_length=50)


class EvalRequest(BaseModel):
    mode: Literal["retrieval", "answer", "full"] = "retrieval"
    limit: int | None = Field(default=None, ge=1)
    tag: str = Field(default="", max_length=60)


# shortcut: one eval job per process in memory, move to a task queue if several users run evals.
_job = {"running": False, "done": 0, "total": 0, "report": None, "error": None}
_job_lock = threading.Lock()


@app.post("/api/chat")
def chat(req: ChatRequest):
    history = [m.model_dump() for m in req.history]
    answer, chunks, trace = answer_question_with_trace(req.message, history)
    return {
        "answer": answer,
        "sources": [{"source": c.metadata.get("source", ""), "content": c.page_content} for c in chunks],
        "trace": trace.model_dump(),
    }


@app.get("/api/metrics")
def metrics():
    return {"metrics": METRICS.snapshot(), "traces": [t.model_dump() for t in TRACES.recent(20)]}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus():
    return METRICS.to_prometheus()


def _run_job(req: EvalRequest):
    def progress(done, total, _case):
        _job.update(done=done, total=total)

    try:
        report = run_evaluation(mode=req.mode, limit=req.limit, tag=req.tag, progress_callback=progress)
        _job["report"] = report.model_dump(exclude={"cases"})
    except Exception as e:
        _job["error"] = f"{type(e).__name__}: {e}"
    finally:
        _job["running"] = False


@app.post("/api/evals", status_code=202)
def start_eval(req: EvalRequest):
    with _job_lock:
        if _job["running"]:
            raise HTTPException(409, "An evaluation is already running")
        _job.update(running=True, done=0, total=0, report=None, error=None)
    threading.Thread(target=_run_job, args=(req,), daemon=True).start()
    return _job


@app.get("/api/evals/job")
def eval_job():
    return _job


def _report_path(name: str) -> Path:
    # Only names from the run directory are accepted, never arbitrary paths.
    for path in list_reports():
        if path.name == name:
            return path
    raise HTTPException(404, f"Unknown report: {name}")


@app.get("/api/evals")
def saved_runs():
    runs = []
    for path in list_reports():
        report = EvalReport.load(path)
        runs.append({"name": path.name, "tag": report.tag, "created_at": report.created_at,
                     "config": report.config, "summary": report.summary})
    return runs


@app.get("/api/evals/{name}")
def saved_run(name: str):
    return EvalReport.load(_report_path(name))


@app.get("/api/compare")
def compare(baseline: str, candidate: str):
    return compare_reports(EvalReport.load(_report_path(baseline)), EvalReport.load(_report_path(candidate)))


# Mounted last so /api routes take precedence.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
