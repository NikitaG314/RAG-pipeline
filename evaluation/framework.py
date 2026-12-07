"""Evaluation framework: experiment tracking, telemetry aggregation, run comparison, and regression gates."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from evaluation import eval as ev
from evaluation.test import TestQuestion, load_tests
from rag import answer as ans
from rag.observability import Trace, _percentile, start_trace

EVAL_RUNS_DIR = Path(__file__).resolve().parent.parent / "eval_runs"


def _git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return out.strip() or None
    except Exception:
        return None


def _avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


class EvalConfig(BaseModel):
    model: str
    embedding_model: str
    judge_model: str
    hybrid: bool
    retrieval_k: int
    final_k: int
    eval_k: int = 10
    mode: str = "retrieval"
    categories: list[str] = Field(default_factory=list)
    limit: int | None = None
    git_commit: str | None = None

    @classmethod
    def from_runtime(
        cls,
        *,
        mode: str,
        eval_k: int = 10,
        categories: list[str] | None = None,
        limit: int | None = None,
        model: str | None = None,
        judge_model: str | None = None,
    ) -> EvalConfig:
        return cls(
            model=model or ans.MODEL,
            embedding_model=ans.embedding_model,
            judge_model=judge_model or model or ev.MODEL,
            hybrid=ans.HYBRID,
            retrieval_k=ans.RETRIEVAL_K,
            final_k=ans.FINAL_K,
            eval_k=eval_k,
            mode=mode,
            categories=categories or [],
            limit=limit,
            git_commit=_git_commit(),
        )


class CaseTelemetry(BaseModel):
    trace_id: str | None = None
    latency_ms: float = 0.0
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    rerank_fallback: bool = False
    retrieved_count: int = 0
    retrieved_sources: list[str] = Field(default_factory=list)


class CaseResult(BaseModel):
    index: int
    question: str
    category: str
    keywords: list[str]
    reference_answer: str
    generated_answer: str | None = None
    retrieval: ev.RetrievalEval | None = None
    answer: ev.AnswerEval | None = None
    answer_keyword_coverage: float | None = None
    telemetry: CaseTelemetry = Field(default_factory=CaseTelemetry)
    error: str | None = None


class CategorySummary(BaseModel):
    category: str
    count: int
    avg_mrr: float | None = None
    avg_ndcg: float | None = None
    avg_keyword_coverage: float | None = None
    avg_hit_rate: float | None = None
    avg_precision_at_k: float | None = None
    avg_recall_at_k: float | None = None
    avg_accuracy: float | None = None
    avg_completeness: float | None = None
    avg_relevance: float | None = None
    avg_faithfulness: float | None = None
    avg_answer_keyword_coverage: float | None = None
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    total_cost_usd: float = 0.0


class EvalSummary(BaseModel):
    total_cases: int
    error_count: int = 0
    avg_mrr: float | None = None
    avg_ndcg: float | None = None
    avg_keyword_coverage: float | None = None
    avg_hit_rate: float | None = None
    avg_precision_at_k: float | None = None
    avg_recall_at_k: float | None = None
    avg_accuracy: float | None = None
    avg_completeness: float | None = None
    avg_relevance: float | None = None
    avg_faithfulness: float | None = None
    avg_answer_keyword_coverage: float | None = None
    latency_mean_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    rerank_fallback_rate: float = 0.0
    by_category: dict[str, CategorySummary] = Field(default_factory=dict)


class EvalReport(BaseModel):
    run_id: str
    tag: str = ""
    created_at: str
    config: EvalConfig
    summary: EvalSummary
    cases: list[CaseResult]

    def save(self, directory: Path = EVAL_RUNS_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.tag).strip("_")
        suffix = f"_{safe_tag}" if safe_tag else ""
        path = directory / f"{stamp}_{self.run_id}{suffix}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str) -> EvalReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def lowest_scoring(self, metric: str = "mrr", n: int = 10) -> list[CaseResult]:
        """Return the n lowest-scoring cases for the given metric."""

        def key_fn(case: CaseResult) -> float:
            if metric in {"mrr", "ndcg", "keyword_coverage", "hit_rate", "precision_at_k", "recall_at_k"}:
                return getattr(case.retrieval, metric) if case.retrieval else float("inf")
            if metric in {"accuracy", "completeness", "relevance", "faithfulness"}:
                return getattr(case.answer, metric) if case.answer else float("inf")
            if metric == "latency_ms":
                return -case.telemetry.latency_ms
            return 0.0

        return sorted(self.cases, key=key_fn)[:n]


def _telemetry_from_trace(trace: Trace, retrieved_docs: list | None = None) -> CaseTelemetry:
    rerank_fallback = any(
        span.name == "rag.fetch_context" and span.attributes.get("rerank_fallback")
        for span in trace.spans
    )
    sources: list[str] = []
    if retrieved_docs is not None:
        sources = sorted(
            {str((getattr(doc, "metadata", {}) or {}).get("source", "")) for doc in retrieved_docs}
            - {""}
        )
        retrieved_count = len(retrieved_docs)
    else:
        fetch_spans = [s for s in trace.spans if s.name == "rag.fetch_context"]
        if fetch_spans:
            sources = list(fetch_spans[-1].attributes.get("sources") or [])
            retrieved_count = int(fetch_spans[-1].attributes.get("final_count") or 0)
        else:
            retrieved_count = 0

    return CaseTelemetry(
        trace_id=trace.trace_id,
        latency_ms=trace.duration_ms,
        stage_latencies_ms=trace.stage_latencies_ms(),
        prompt_tokens=trace.total_usage.prompt_tokens,
        completion_tokens=trace.total_usage.completion_tokens,
        total_tokens=trace.total_usage.total_tokens,
        cost_usd=round(trace.total_usage.cost_usd, 6),
        rerank_fallback=rerank_fallback,
        retrieved_count=retrieved_count,
        retrieved_sources=sources,
    )


def _summarize_group(cases: list[CaseResult]) -> dict[str, Any]:
    retrievals = [c.retrieval for c in cases if c.retrieval is not None]
    answers = [c.answer for c in cases if c.answer is not None]
    ans_kw = [c.answer_keyword_coverage for c in cases if c.answer_keyword_coverage is not None]
    latencies = sorted(c.telemetry.latency_ms for c in cases)
    total_cost = round(sum(c.telemetry.cost_usd for c in cases), 6)

    return {
        "avg_mrr": _avg([r.mrr for r in retrievals]),
        "avg_ndcg": _avg([r.ndcg for r in retrievals]),
        "avg_keyword_coverage": _avg([r.keyword_coverage for r in retrievals]),
        "avg_hit_rate": _avg([r.hit_rate for r in retrievals]),
        "avg_precision_at_k": _avg([r.precision_at_k for r in retrievals]),
        "avg_recall_at_k": _avg([r.recall_at_k for r in retrievals]),
        "avg_accuracy": _avg([a.accuracy for a in answers]),
        "avg_completeness": _avg([a.completeness for a in answers]),
        "avg_relevance": _avg([a.relevance for a in answers]),
        "avg_faithfulness": _avg([a.faithfulness for a in answers]),
        "avg_answer_keyword_coverage": _avg(ans_kw),
        "latency_mean_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "latency_p50_ms": round(_percentile(latencies, 50), 2),
        "latency_p95_ms": round(_percentile(latencies, 95), 2),
        "total_cost_usd": total_cost,
    }


def summarize_cases(cases: list[CaseResult]) -> EvalSummary:
    """Aggregate case-level evaluation results and operational telemetry."""
    overall = _summarize_group(cases)
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for case in cases:
        grouped[case.category].append(case)

    by_category = {}
    for cat, cat_cases in sorted(grouped.items()):
        stats = _summarize_group(cat_cases)
        by_category[cat] = CategorySummary(category=cat, count=len(cat_cases), **stats)

    fallbacks = sum(1 for c in cases if c.telemetry.rerank_fallback)
    return EvalSummary(
        total_cases=len(cases),
        error_count=sum(1 for c in cases if c.error is not None),
        total_tokens=sum(c.telemetry.total_tokens for c in cases),
        rerank_fallback_rate=round(fallbacks / len(cases), 4) if cases else 0.0,
        by_category=by_category,
        **overall,
    )


def _run_single_case(
    index: int,
    test: TestQuestion,
    mode: str,
    k: int,
    model: str | None = None,
    judge_model: str | None = None,
) -> CaseResult:
    retrieval_eval: ev.RetrievalEval | None = None
    answer_eval: ev.AnswerEval | None = None
    generated_answer: str | None = None
    retrieved_docs: list | None = None
    answer_kw_cov: float | None = None
    error: str | None = None

    with start_trace("eval.case", mode=mode, category=test.category, index=index) as trace:
        try:
            if mode == "retrieval":
                retrieval_eval = (
                    ev.evaluate_retrieval(test, k=k)
                    if model is None
                    else ev.evaluate_retrieval(test, k=k, model=model)
                )
            elif mode == "answer":
                answer_eval, generated_answer, retrieved_docs = (
                    ev.evaluate_answer(test)
                    if model is None and judge_model is None
                    else ev.evaluate_answer(test, model=model, judge_model=judge_model)
                )
                answer_kw_cov = round(
                    ev.calculate_answer_keyword_coverage(test.keywords, generated_answer), 2
                )
            elif mode == "full":
                answer_eval, generated_answer, retrieved_docs = (
                    ev.evaluate_answer(test)
                    if model is None and judge_model is None
                    else ev.evaluate_answer(test, model=model, judge_model=judge_model)
                )
                retrieval_eval = ev.score_retrieval(test, retrieved_docs, k=k)
                answer_kw_cov = round(
                    ev.calculate_answer_keyword_coverage(test.keywords, generated_answer), 2
                )
            else:
                raise ValueError(f"Unsupported eval mode: {mode!r}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    telemetry = _telemetry_from_trace(trace, retrieved_docs=retrieved_docs)
    return CaseResult(
        index=index,
        question=test.question,
        category=test.category,
        keywords=test.keywords,
        reference_answer=test.reference_answer,
        generated_answer=generated_answer,
        retrieval=retrieval_eval,
        answer=answer_eval,
        answer_keyword_coverage=answer_kw_cov,
        telemetry=telemetry,
        error=error,
    )


def run_evaluation(
    *,
    mode: str = "retrieval",
    tests: list[TestQuestion] | None = None,
    categories: list[str] | None = None,
    limit: int | None = None,
    k: int = 10,
    concurrency: int = 1,
    tag: str = "",
    model: str | None = None,
    judge_model: str | None = None,
    save_report: bool = True,
    save_dir: Path = EVAL_RUNS_DIR,
    progress_callback: Callable[[int, int, CaseResult], None] | None = None,
) -> EvalReport:
    """Execute an evaluation run, aggregate metrics/telemetry, and optionally persist the report."""
    dataset = list(load_tests() if tests is None else tests)
    if categories:
        allowed = {c.lower() for c in categories}
        dataset = [t for t in dataset if t.category.lower() in allowed]
    if limit is not None:
        dataset = dataset[:limit]

    total = len(dataset)
    results: list[CaseResult | None] = [None] * total

    if concurrency <= 1 or total <= 1:
        for idx, test in enumerate(dataset):
            res = _run_single_case(idx, test, mode, k, model=model, judge_model=judge_model)
            results[idx] = res
            if progress_callback:
                progress_callback(idx + 1, total, res)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            future_map = {
                pool.submit(_run_single_case, idx, test, mode, k, model, judge_model): idx
                for idx, test in enumerate(dataset)
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                res = future.result()
                results[idx] = res
                completed += 1
                if progress_callback:
                    progress_callback(completed, total, res)

    final_cases = [r for r in results if r is not None]
    report = EvalReport(
        run_id=uuid.uuid4().hex[:10],
        tag=tag,
        created_at=datetime.now(timezone.utc).isoformat(),
        config=EvalConfig.from_runtime(
            mode=mode,
            eval_k=k,
            categories=categories,
            limit=limit,
            model=model,
            judge_model=judge_model,
        ),
        summary=summarize_cases(final_cases),
        cases=final_cases,
    )
    if save_report:
        report.save(directory=save_dir)
    return report


def list_reports(directory: Path = EVAL_RUNS_DIR) -> list[Path]:
    """List saved EvalReport files sorted newest first."""
    if not directory.exists():
        return []
    return sorted(directory.glob("*.json"), reverse=True)


def compare_reports(baseline: EvalReport, candidate: EvalReport) -> dict[str, Any]:
    """Compute metric deltas between baseline and candidate evaluation reports."""
    metric_fields = [
        "avg_mrr",
        "avg_ndcg",
        "avg_keyword_coverage",
        "avg_hit_rate",
        "avg_precision_at_k",
        "avg_recall_at_k",
        "avg_accuracy",
        "avg_completeness",
        "avg_relevance",
        "avg_faithfulness",
        "avg_answer_keyword_coverage",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "total_tokens",
        "total_cost_usd",
        "rerank_fallback_rate",
        "error_count",
    ]
    deltas: dict[str, dict[str, Any]] = {}
    for field in metric_fields:
        b_val = getattr(baseline.summary, field)
        c_val = getattr(candidate.summary, field)
        if b_val is None and c_val is None:
            continue
        delta = (c_val - b_val) if (b_val is not None and c_val is not None) else None
        deltas[field] = {
            "baseline": b_val,
            "candidate": c_val,
            "delta": round(delta, 6) if isinstance(delta, float) else delta,
        }

    all_cats = sorted(
        set(baseline.summary.by_category) | set(candidate.summary.by_category)
    )
    category_deltas: dict[str, dict[str, Any]] = {}
    for cat in all_cats:
        b_cat = baseline.summary.by_category.get(cat)
        c_cat = candidate.summary.by_category.get(cat)
        category_deltas[cat] = {}
        for metric in ("avg_mrr", "avg_ndcg", "avg_hit_rate", "avg_accuracy", "avg_faithfulness"):
            bv = getattr(b_cat, metric) if b_cat else None
            cv = getattr(c_cat, metric) if c_cat else None
            if bv is not None or cv is not None:
                category_deltas[cat][metric] = {
                    "baseline": bv,
                    "candidate": cv,
                    "delta": round(cv - bv, 4) if (bv is not None and cv is not None) else None,
                }

    return {
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "baseline_tag": baseline.tag,
        "candidate_tag": candidate.tag,
        "metrics": deltas,
        "by_category": category_deltas,
    }


def check_thresholds(
    report: EvalReport,
    thresholds: dict[str, float] | None = None,
    *,
    baseline: EvalReport | None = None,
    max_regression: dict[str, float] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Validate an EvalReport against absolute quality/latency thresholds and baseline regressions."""
    checks: list[dict[str, Any]] = []
    thresholds = thresholds or {}
    max_regression = max_regression or {}

    summary = report.summary
    min_map = {
        "min_mrr": ("avg_mrr", summary.avg_mrr),
        "min_ndcg": ("avg_ndcg", summary.avg_ndcg),
        "min_hit_rate": ("avg_hit_rate", summary.avg_hit_rate),
        "min_keyword_coverage": ("avg_keyword_coverage", summary.avg_keyword_coverage),
        "min_precision_at_k": ("avg_precision_at_k", summary.avg_precision_at_k),
        "min_accuracy": ("avg_accuracy", summary.avg_accuracy),
        "min_completeness": ("avg_completeness", summary.avg_completeness),
        "min_relevance": ("avg_relevance", summary.avg_relevance),
        "min_faithfulness": ("avg_faithfulness", summary.avg_faithfulness),
    }
    for gate, (metric_name, actual) in min_map.items():
        if gate in thresholds:
            target = thresholds[gate]
            passed = actual is not None and actual >= target
            checks.append(
                {
                    "gate": gate,
                    "metric": metric_name,
                    "actual": actual,
                    "target": f">= {target}",
                    "passed": passed,
                }
            )

    max_map = {
        "max_p95_latency_ms": ("latency_p95_ms", summary.latency_p95_ms),
        "max_error_count": ("error_count", float(summary.error_count)),
        "max_cost_usd": ("total_cost_usd", summary.total_cost_usd),
    }
    for gate, (metric_name, actual) in max_map.items():
        if gate in thresholds:
            target = thresholds[gate]
            passed = actual <= target
            checks.append(
                {
                    "gate": gate,
                    "metric": metric_name,
                    "actual": actual,
                    "target": f"<= {target}",
                    "passed": passed,
                }
            )

    if baseline is not None:
        for metric_name, allowed_drop in max_regression.items():
            b_val = getattr(baseline.summary, metric_name, None)
            c_val = getattr(summary, metric_name, None)
            if b_val is None or c_val is None:
                checks.append(
                    {
                        "gate": f"max_regression_{metric_name}",
                        "metric": metric_name,
                        "actual": c_val,
                        "target": f"drop <= {allowed_drop} from {b_val}",
                        "passed": False,
                    }
                )
            else:
                drop = b_val - c_val
                checks.append(
                    {
                        "gate": f"max_regression_{metric_name}",
                        "metric": metric_name,
                        "actual": round(c_val, 4),
                        "target": f"drop <= {allowed_drop} from {round(b_val, 4)}",
                        "passed": drop <= allowed_drop,
                    }
                )

    return all(c["passed"] for c in checks), checks


def _format_summary(report: EvalReport) -> str:
    s = report.summary
    lines = [
        f"Run ID: {report.run_id} | Tag: {report.tag or '-'} | Mode: {report.config.mode} | Hybrid: {report.config.hybrid}",
        f"Cases: {s.total_cases} | Errors: {s.error_count} | Rerank Fallback Rate: {s.rerank_fallback_rate:.1%}",
    ]
    if s.avg_mrr is not None:
        lines.append(
            f"Retrieval -> MRR: {s.avg_mrr:.4f} | nDCG@10: {s.avg_ndcg:.4f} | "
            f"HitRate: {s.avg_hit_rate:.2%} | Precision@10: {s.avg_precision_at_k:.4f} | "
            f"Coverage: {s.avg_keyword_coverage:.1f}%"
        )
    if s.avg_accuracy is not None:
        lines.append(
            f"Answer    -> Accuracy: {s.avg_accuracy:.2f}/5 | Completeness: {s.avg_completeness:.2f}/5 | "
            f"Relevance: {s.avg_relevance:.2f}/5 | Faithfulness: {s.avg_faithfulness:.2f}/5"
        )
    lines.append(
        f"Telemetry -> Latency p50: {s.latency_p50_ms:.1f}ms | p95: {s.latency_p95_ms:.1f}ms | "
        f"Tokens: {s.total_tokens} | Cost: ${s.total_cost_usd:.4f}"
    )
    return "\n".join(lines)


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG Evaluation & Observability CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run evaluation suite and save report")
    run_p.add_argument("--mode", choices=["retrieval", "answer", "full"], default="retrieval")
    run_p.add_argument("--limit", type=int, default=None)
    run_p.add_argument("--category", action="append", dest="categories")
    run_p.add_argument("--k", type=int, default=10)
    run_p.add_argument("--concurrency", type=int, default=1)
    run_p.add_argument("--tag", default="")
    run_p.add_argument("--model", default=None)
    run_p.add_argument("--judge-model", default=None)
    run_p.add_argument("--hybrid", choices=["0", "1"], default=None)
    run_p.add_argument("--no-save", action="store_true")
    run_p.add_argument("--min-mrr", type=float, default=None)
    run_p.add_argument("--min-hit-rate", type=float, default=None)
    run_p.add_argument("--min-accuracy", type=float, default=None)
    run_p.add_argument("--min-faithfulness", type=float, default=None)
    run_p.add_argument("--max-p95-ms", type=float, default=None)

    cmp_p = sub.add_parser("compare", help="Compare two saved evaluation reports")
    cmp_p.add_argument("baseline", type=Path)
    cmp_p.add_argument("candidate", type=Path)

    sub.add_parser("list", help="List saved evaluation reports")

    args = parser.parse_args(argv)

    if args.command == "run":
        if args.hybrid is not None:
            os.environ["RAG_HYBRID"] = args.hybrid
            ans.HYBRID = args.hybrid == "1"

        report = run_evaluation(
            mode=args.mode,
            categories=args.categories,
            limit=args.limit,
            k=args.k,
            concurrency=args.concurrency,
            tag=args.tag,
            model=args.model,
            judge_model=args.judge_model,
            save_report=False,
        )
        if not args.no_save:
            saved = report.save()
            print(f"Saved report: {saved}")
        print(_format_summary(report))

        thresholds: dict[str, float] = {}
        if args.min_mrr is not None:
            thresholds["min_mrr"] = args.min_mrr
        if args.min_hit_rate is not None:
            thresholds["min_hit_rate"] = args.min_hit_rate
        if args.min_accuracy is not None:
            thresholds["min_accuracy"] = args.min_accuracy
        if args.min_faithfulness is not None:
            thresholds["min_faithfulness"] = args.min_faithfulness
        if args.max_p95_ms is not None:
            thresholds["max_p95_latency_ms"] = args.max_p95_ms

        if thresholds:
            passed, checks = check_thresholds(report, thresholds)
            for c in checks:
                mark = "PASS" if c["passed"] else "FAIL"
                print(f"[{mark}] {c['gate']}: actual={c['actual']} target={c['target']}")
            return 0 if passed else 1
        return 0

    if args.command == "compare":
        base = EvalReport.load(args.baseline)
        cand = EvalReport.load(args.candidate)
        diff = compare_reports(base, cand)
        print(f"Comparing baseline={base.run_id} ({base.tag}) -> candidate={cand.run_id} ({cand.tag})")
        for metric, vals in diff["metrics"].items():
            print(f"  {metric:28s}: {vals['baseline']} -> {vals['candidate']} (delta={vals['delta']})")
        return 0

    if args.command == "list":
        paths = list_reports()
        if not paths:
            print("No saved evaluation reports found.")
        for p in paths:
            print(p)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(_cli())
