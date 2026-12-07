import json
import logging
from types import SimpleNamespace

import pytest

from rag import answer as ans
from rag import observability as obs


@pytest.fixture(autouse=True)
def clean_observability(monkeypatch):
    obs.METRICS.reset()
    obs.TRACES.clear()
    monkeypatch.delenv("RAG_TRACE_FILE", raising=False)
    yield
    obs.METRICS.reset()
    obs.TRACES.clear()


def test_extract_usage_handles_litellm_and_missing_usage():
    resp = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        _hidden_params={"response_cost": 0.0012},
    )
    usage = obs.extract_usage(resp, model="openai/gpt-5.4-mini")
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50
    assert usage.total_tokens == 150
    assert usage.cost_usd == pytest.approx(0.0012)

    empty = obs.extract_usage(SimpleNamespace(choices=[]), model="openai/gpt-5.4-mini")
    assert empty.total_tokens == 0
    assert empty.cost_usd == 0.0


def test_extract_usage_falls_back_to_pricing_table():
    resp = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000)
    )
    usage = obs.extract_usage(resp, model="text-embedding-3-large")
    assert usage.cost_usd == pytest.approx(0.13)


def test_nested_traces_record_spans_metrics_and_jsonl_file(tmp_path, monkeypatch):
    trace_file = tmp_path / "traces.jsonl"
    monkeypatch.setenv("RAG_TRACE_FILE", str(trace_file))

    with obs.start_trace("rag.answer", model="openai/gpt-5.4-mini") as trace:
        with obs.trace_span("rag.rewrite_query"):
            obs.record_span_usage(
                SimpleNamespace(usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25)),
                model="openai/gpt-5.4-mini",
            )
        with obs.trace_span("rag.fetch_context"):
            obs.set_span_attribute("empty_retrieval", True)
        with obs.trace_span("rag.rerank"):
            obs.set_span_status("fallback")

    assert trace.status == "ok"
    assert trace.total_usage.total_tokens == 25
    assert len(trace.spans) == 3
    assert trace.spans[1].parent_id is None
    assert obs.get_last_trace().trace_id == trace.trace_id

    snap = obs.METRICS.snapshot()
    assert snap["total_queries"] == 1
    assert snap["rerank_fallback_count"] == 1
    assert snap["empty_retrieval_count"] == 1
    assert snap["total_tokens"] == 25
    assert "rag_queries_total 1" in obs.METRICS.to_prometheus()

    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["trace_id"] == trace.trace_id


def test_answer_question_with_trace_captures_all_stages(monkeypatch):
    def fake_embed(model, input):
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2])],
            usage=SimpleNamespace(prompt_tokens=10, total_tokens=10),
        )

    def fake_query(query_embeddings, n_results):
        return {
            "documents": [["chunk one", "chunk two"]],
            "metadatas": [[{"source": "kb/a.md"}, {"source": "kb/b.md"}]],
        }

    def fake_completion(**kwargs):
        messages = kwargs["messages"]
        if kwargs.get("response_format") is ans.RankOrder:
            content = '{"order": [2, 1]}'
        elif "KnowledgeBase" in messages[0]["content"] or "conversation" in messages[0]["content"]:
            content = "rewritten query"
        else:
            content = "grounded answer"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20, total_tokens=70),
        )

    monkeypatch.setattr(ans, "HYBRID", False)
    monkeypatch.setattr(ans, "openai", SimpleNamespace(embeddings=SimpleNamespace(create=fake_embed)))
    monkeypatch.setattr(ans, "collection", SimpleNamespace(query=fake_query))
    monkeypatch.setattr(ans, "completion", fake_completion)

    answer_text, chunks, trace = ans.answer_question_with_trace("Who founded Insurellm?")
    assert answer_text == "grounded answer"
    assert len(chunks) == 2
    span_names = [s.name for s in trace.spans]
    assert "rag.fetch_context" in span_names
    assert "rag.rewrite_query" in span_names
    assert "rag.vector_search" in span_names
    assert "rag.rerank" in span_names
    assert "rag.generate" in span_names
    assert trace.total_usage.total_tokens > 0


def test_json_log_formatter_includes_trace_context():
    formatter = obs.JsonLogFormatter()
    with obs.start_trace("rag.answer") as trace:
        with obs.trace_span("rag.generate") as span:
            record = logging.LogRecord(
                name="test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="hello %s",
                args=("world",),
                exc_info=None,
            )
            formatted = json.loads(formatter.format(record))
            assert formatted["trace_id"] == trace.trace_id
            assert formatted["span_id"] == span.span_id
            assert formatted["message"] == "hello world"


def test_resolve_completion_kwargs_for_klio(monkeypatch):
    monkeypatch.setenv("KLIO_API_KEY", "klio-test-key")
    kwargs = obs.resolve_completion_kwargs("klio/zai-org/GLM-5.3-Flash")
    assert kwargs["model"] == "openai/zai-org/GLM-5.3-Flash"
    assert kwargs["api_base"] == "https://api.klio.tech/v1"
    assert kwargs["api_key"] == "klio-test-key"

    assert obs.resolve_completion_kwargs("openai/gpt-5.4-mini") == {"model": "openai/gpt-5.4-mini"}


def test_configure_logging_enables_litellm_debug(monkeypatch):
    import litellm

    called = []
    monkeypatch.setattr(litellm, "turn_on_debug", lambda: called.append(True))
    obs.configure_logging(litellm_debug=True)
    assert called == [True]
