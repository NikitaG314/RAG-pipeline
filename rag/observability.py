"""Lightweight observability: structured traces, stage spans, token/cost tracking, and metrics."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import math
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# Approximate per-1M token USD pricing used as fallback when LiteLLM response_cost is absent.
# Keys are matched by substring against lowercase model names.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-5.4-nano": (0.10, 0.40),
    "gpt-5.4-mini": (0.40, 1.60),
    "gpt-5.4": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "deepseek-v4.1-flash-1017": (0.036, 0.50),
    "glm-5.3-flash": (0.0356, 0.0815),
    "text-embedding-3-large": (0.13, 0.0),
    "text-embedding-3-small": (0.02, 0.0),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.cost_usd += other.cost_usd


class Span(BaseModel):
    span_id: str
    parent_id: str | None = None
    name: str
    started_at: str
    duration_ms: float = 0.0
    status: str = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None


class Trace(BaseModel):
    trace_id: str
    name: str
    started_at: str
    duration_ms: float = 0.0
    status: str = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)
    spans: list[Span] = Field(default_factory=list)
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None

    def stage_latencies_ms(self) -> dict[str, float]:
        """Sum duration_ms per span name."""
        totals: dict[str, float] = defaultdict(float)
        for span in self.spans:
            totals[span.name] += span.duration_ms
        return {name: round(ms, 2) for name, ms in totals.items()}


_ACTIVE_TRACE: contextvars.ContextVar[Trace | None] = contextvars.ContextVar(
    "rag_active_trace", default=None
)
_ACTIVE_SPAN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "rag_active_span_id", default=None
)


def resolve_completion_kwargs(model: str) -> dict[str, Any]:
    """Resolve LiteLLM completion kwargs for standard and Klio OpenAI-compatible models."""
    if model.startswith("klio/"):
        return {
            "model": f"openai/{model.removeprefix('klio/')}",
            "api_base": os.getenv("KLIO_API_BASE", "https://api.klio.tech/v1"),
            "api_key": os.getenv("KLIO_API_KEY") or os.getenv("KLIO_TOKEN"),
        }
    return {"model": model}


def estimate_cost(model: str | None, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from model name and token counts."""
    if not model or (prompt_tokens == 0 and completion_tokens == 0):
        return 0.0
    lower = model.lower()
    for key, (in_rate, out_rate) in MODEL_PRICING_PER_1M.items():
        if key in lower:
            return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return 0.0


def extract_usage(response: Any, model: str | None = None) -> TokenUsage:
    """Safely extract token usage and cost from LiteLLM, OpenAI, dict, or mock responses."""
    if response is None:
        return TokenUsage()

    usage_obj = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    if usage_obj is not None:
        if isinstance(usage_obj, dict):
            prompt_tokens = int(usage_obj.get("prompt_tokens") or 0)
            completion_tokens = int(usage_obj.get("completion_tokens") or 0)
            total_tokens = int(usage_obj.get("total_tokens") or (prompt_tokens + completion_tokens))
        else:
            prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
            total_tokens = int(
                getattr(usage_obj, "total_tokens", 0) or (prompt_tokens + completion_tokens)
            )

    cost_usd = 0.0
    hidden = getattr(response, "_hidden_params", None)
    if isinstance(hidden, dict) and hidden.get("response_cost") is not None:
        try:
            cost_usd = float(hidden["response_cost"])
        except (TypeError, ValueError):
            cost_usd = 0.0
    elif isinstance(response, dict) and response.get("response_cost") is not None:
        try:
            cost_usd = float(response["response_cost"])
        except (TypeError, ValueError):
            cost_usd = 0.0

    if cost_usd == 0.0 and (prompt_tokens or completion_tokens):
        resolved_model = model or (
            response.get("model") if isinstance(response, dict) else getattr(response, "model", None)
        )
        cost_usd = estimate_cost(resolved_model, prompt_tokens, completion_tokens)

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
    )


def record_span_usage(response: Any, model: str | None = None) -> TokenUsage:
    """Attach extracted usage to the current active span (if any) and return it."""
    usage = extract_usage(response, model=model)
    trace = _ACTIVE_TRACE.get()
    span_id = _ACTIVE_SPAN_ID.get()
    if trace is not None and span_id is not None:
        for span in reversed(trace.spans):
            if span.span_id == span_id:
                span.usage.add(usage)
                break
    return usage


def set_span_attribute(key: str, value: Any) -> None:
    """Attach an attribute to the current active span (if any)."""
    trace = _ACTIVE_TRACE.get()
    span_id = _ACTIVE_SPAN_ID.get()
    if trace is not None and span_id is not None:
        for span in reversed(trace.spans):
            if span.span_id == span_id:
                span.attributes[key] = value
                break


def set_span_status(status: str, error: str | None = None) -> None:
    """Update status/error on the current active span (if any)."""
    trace = _ACTIVE_TRACE.get()
    span_id = _ACTIVE_SPAN_ID.get()
    if trace is not None and span_id is not None:
        for span in reversed(trace.spans):
            if span.span_id == span_id:
                span.status = status
                if error is not None:
                    span.error = error
                break


class MetricsRegistry:
    """Thread-safe in-memory operational metrics for the RAG pipeline."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._total_queries = 0
            self._error_count = 0
            self._rerank_fallback_count = 0
            self._empty_retrieval_count = 0
            self._latencies_ms: list[float] = []
            self._stage_latencies_ms: dict[str, list[float]] = defaultdict(list)
            self._prompt_tokens = 0
            self._completion_tokens = 0
            self._total_tokens = 0
            self._total_cost_usd = 0.0
            self._ingest_runs = 0
            self._ingest_documents = 0
            self._ingest_chunks = 0

    def record_trace(self, trace: Trace) -> None:
        with self._lock:
            if trace.name == "rag.ingest":
                self._ingest_runs += 1
                self._ingest_documents += int(trace.attributes.get("document_count", 0))
                self._ingest_chunks += int(trace.attributes.get("chunk_count", 0))
                self._prompt_tokens += trace.total_usage.prompt_tokens
                self._completion_tokens += trace.total_usage.completion_tokens
                self._total_tokens += trace.total_usage.total_tokens
                self._total_cost_usd += trace.total_usage.cost_usd
                return

            self._total_queries += 1
            if trace.status == "error":
                self._error_count += 1
            self._latencies_ms.append(trace.duration_ms)

            for span in trace.spans:
                self._stage_latencies_ms[span.name].append(span.duration_ms)
                if span.name == "rag.rerank" and span.status == "fallback":
                    self._rerank_fallback_count += 1
                if span.name == "rag.fetch_context" and span.attributes.get("empty_retrieval"):
                    self._empty_retrieval_count += 1

            self._prompt_tokens += trace.total_usage.prompt_tokens
            self._completion_tokens += trace.total_usage.completion_tokens
            self._total_tokens += trace.total_usage.total_tokens
            self._total_cost_usd += trace.total_usage.cost_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            sorted_lat = sorted(self._latencies_ms)
            stages = {}
            for name, vals in self._stage_latencies_ms.items():
                s = sorted(vals)
                stages[name] = {
                    "count": len(s),
                    "mean_ms": round(sum(s) / len(s), 2) if s else 0.0,
                    "p50_ms": round(_percentile(s, 50), 2),
                    "p95_ms": round(_percentile(s, 95), 2),
                }
            return {
                "total_queries": self._total_queries,
                "error_count": self._error_count,
                "error_rate": (
                    round(self._error_count / self._total_queries, 4)
                    if self._total_queries
                    else 0.0
                ),
                "rerank_fallback_count": self._rerank_fallback_count,
                "empty_retrieval_count": self._empty_retrieval_count,
                "latency_mean_ms": (
                    round(sum(sorted_lat) / len(sorted_lat), 2) if sorted_lat else 0.0
                ),
                "latency_p50_ms": round(_percentile(sorted_lat, 50), 2),
                "latency_p95_ms": round(_percentile(sorted_lat, 95), 2),
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_tokens": self._total_tokens,
                "total_cost_usd": round(self._total_cost_usd, 6),
                "stages": stages,
                "ingest_runs": self._ingest_runs,
                "ingest_documents": self._ingest_documents,
                "ingest_chunks": self._ingest_chunks,
            }

    def to_prometheus(self) -> str:
        """Render current metrics in Prometheus text exposition format."""
        snap = self.snapshot()
        lines = [
            "# HELP rag_queries_total Total number of RAG queries executed.",
            "# TYPE rag_queries_total counter",
            f"rag_queries_total {snap['total_queries']}",
            "# HELP rag_errors_total Total number of failed RAG queries.",
            "# TYPE rag_errors_total counter",
            f"rag_errors_total {snap['error_count']}",
            "# HELP rag_rerank_fallbacks_total Total number of reranker fallbacks.",
            "# TYPE rag_rerank_fallbacks_total counter",
            f"rag_rerank_fallbacks_total {snap['rerank_fallback_count']}",
            "# HELP rag_empty_retrievals_total Total queries returning zero chunks.",
            "# TYPE rag_empty_retrievals_total counter",
            f"rag_empty_retrievals_total {snap['empty_retrieval_count']}",
            "# HELP rag_tokens_total Cumulative tokens consumed.",
            "# TYPE rag_tokens_total counter",
            f'rag_tokens_total{{type="prompt"}} {snap["prompt_tokens"]}',
            f'rag_tokens_total{{type="completion"}} {snap["completion_tokens"]}',
            "# HELP rag_cost_usd_total Cumulative estimated LLM/embedding cost in USD.",
            "# TYPE rag_cost_usd_total counter",
            f"rag_cost_usd_total {snap['total_cost_usd']:.6f}",
            "# HELP rag_latency_ms Query latency percentiles in milliseconds.",
            "# TYPE rag_latency_ms gauge",
            f'rag_latency_ms{{quantile="0.5"}} {snap["latency_p50_ms"]}',
            f'rag_latency_ms{{quantile="0.95"}} {snap["latency_p95_ms"]}',
        ]
        for stage, stats in snap["stages"].items():
            lines.append(f'rag_stage_latency_p50_ms{{stage="{stage}"}} {stats["p50_ms"]}')
            lines.append(f'rag_stage_latency_p95_ms{{stage="{stage}"}} {stats["p95_ms"]}')
        return "\n".join(lines) + "\n"


class TraceStore:
    """In-memory ring buffer of traces with optional JSONL persistence."""

    def __init__(self, maxlen: int = 200) -> None:
        self._lock = threading.Lock()
        self._traces: deque[Trace] = deque(maxlen=maxlen)

    def add(self, trace: Trace) -> None:
        with self._lock:
            self._traces.append(trace)
        trace_file = os.getenv("RAG_TRACE_FILE", "").strip()
        if trace_file:
            path = Path(trace_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(trace.model_dump_json() + "\n")

    def latest(self) -> Trace | None:
        with self._lock:
            return self._traces[-1] if self._traces else None

    def recent(self, limit: int = 20) -> list[Trace]:
        with self._lock:
            items = list(self._traces)
        return list(reversed(items[-limit:]))

    def clear(self) -> None:
        with self._lock:
            self._traces.clear()


METRICS = MetricsRegistry()
TRACES = TraceStore()
_logger = logging.getLogger("rag.observability")


def get_last_trace() -> Trace | None:
    return TRACES.latest()


def get_active_trace() -> Trace | None:
    return _ACTIVE_TRACE.get()


@contextlib.contextmanager
def start_trace(name: str, **attributes: Any):
    """Start a root trace, track duration/usage, record metrics & store on exit."""
    existing = _ACTIVE_TRACE.get()
    if existing is not None:
        with trace_span(name, **attributes):
            yield existing
        return

    trace = Trace(
        trace_id=uuid.uuid4().hex[:16],
        name=name,
        started_at=_utc_now_iso(),
        attributes=dict(attributes),
    )
    token = _ACTIVE_TRACE.set(trace)
    t0 = time.perf_counter()
    try:
        yield trace
    except Exception as exc:
        trace.status = "error"
        trace.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        trace.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total = TokenUsage()
        for span in trace.spans:
            total.add(span.usage)
        trace.total_usage = total
        _ACTIVE_TRACE.reset(token)
        TRACES.add(trace)
        METRICS.record_trace(trace)
        _logger.info(
            "trace=%s name=%s status=%s duration_ms=%.2f tokens=%d cost_usd=%.6f",
            trace.trace_id,
            trace.name,
            trace.status,
            trace.duration_ms,
            trace.total_usage.total_tokens,
            trace.total_usage.cost_usd,
        )


@contextlib.contextmanager
def trace_span(name: str, **attributes: Any):
    """Record a child span inside the active trace (no-op if no active trace)."""
    trace = _ACTIVE_TRACE.get()
    if trace is None:
        yield None
        return

    parent_id = _ACTIVE_SPAN_ID.get()
    span = Span(
        span_id=uuid.uuid4().hex[:12],
        parent_id=parent_id,
        name=name,
        started_at=_utc_now_iso(),
        attributes=dict(attributes),
    )
    trace.spans.append(span)
    span_token = _ACTIVE_SPAN_ID.set(span.span_id)
    t0 = time.perf_counter()
    try:
        yield span
    except Exception as exc:
        span.status = "error"
        span.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        span.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _ACTIVE_SPAN_ID.reset(span_token)


class JsonLogFormatter(logging.Formatter):
    """Emit structured JSON log records including active trace/span context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace = _ACTIVE_TRACE.get()
        if trace is not None:
            payload["trace_id"] = trace.trace_id
        span_id = _ACTIVE_SPAN_ID.get()
        if span_id is not None:
            payload["span_id"] = span_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(
    level: int | str = logging.INFO,
    fmt: str | None = None,
    litellm_debug: bool | None = None,
) -> None:
    """Configure root logging with either plain text or structured JSON formatting."""
    chosen = (fmt or os.getenv("RAG_LOG_FORMAT", "text")).lower()
    handler = logging.StreamHandler()
    if chosen == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    debug_enabled = (
        litellm_debug
        if litellm_debug is not None
        else os.getenv("LITELLM_DEBUG", "0") == "1"
    )
    if debug_enabled:
        import litellm

        litellm.turn_on_debug()
