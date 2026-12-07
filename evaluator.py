import gradio as gr
import pandas as pd
from dotenv import load_dotenv

from evaluation.framework import (
    EvalReport,
    compare_reports,
    list_reports,
    run_evaluation,
)
from pro_implementation.observability import METRICS, TRACES

load_dotenv(override=True)

# Color coding thresholds - Retrieval
MRR_GREEN = 0.9
MRR_AMBER = 0.75
NDCG_GREEN = 0.9
NDCG_AMBER = 0.75
COVERAGE_GREEN = 90.0
COVERAGE_AMBER = 75.0
HIT_RATE_GREEN = 0.9
HIT_RATE_AMBER = 0.75
PRECISION_GREEN = 0.5
PRECISION_AMBER = 0.3

# Color coding thresholds - Answer (1-5 scale)
ANSWER_GREEN = 4.5
ANSWER_AMBER = 4.0


def get_color(value: float, metric_type: str) -> str:
    """Get color based on metric value and type."""
    if metric_type == "mrr":
        if value >= MRR_GREEN:
            return "green"
        elif value >= MRR_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "ndcg":
        if value >= NDCG_GREEN:
            return "green"
        elif value >= NDCG_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "coverage":
        if value >= COVERAGE_GREEN:
            return "green"
        elif value >= COVERAGE_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "hit_rate":
        if value >= HIT_RATE_GREEN:
            return "green"
        elif value >= HIT_RATE_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type == "precision":
        if value >= PRECISION_GREEN:
            return "green"
        elif value >= PRECISION_AMBER:
            return "orange"
        else:
            return "red"
    elif metric_type in ["accuracy", "completeness", "relevance", "faithfulness"]:
        if value >= ANSWER_GREEN:
            return "green"
        elif value >= ANSWER_AMBER:
            return "orange"
        else:
            return "red"
    return "black"


def format_metric_html(
    label: str,
    value: float,
    metric_type: str,
    is_percentage: bool = False,
    score_format: bool = False,
) -> str:
    """Format a metric with color coding."""
    color = get_color(value, metric_type)
    if is_percentage:
        value_str = f"{value:.1f}%"
    elif score_format:
        value_str = f"{value:.2f}/5"
    else:
        value_str = f"{value:.4f}"
    return f"""
    <div style="margin: 10px 0; padding: 15px; background-color: #f5f5f5; border-radius: 8px; border-left: 5px solid {color};">
        <div style="font-size: 14px; color: #666; margin-bottom: 5px;">{label}</div>
        <div style="font-size: 28px; font-weight: bold; color: {color};">{value_str}</div>
    </div>
    """


def _telemetry_banner(report: EvalReport, saved_path: str) -> str:
    s = report.summary
    return (
        f"<div style='margin-top: 12px; padding: 10px; background-color: #eef4ff; border-radius: 5px; border: 1px solid #c6d9ff; font-size: 13px;'>"
        f"<strong>Telemetry:</strong> p50 <code>{s.latency_p50_ms:.1f}ms</code> · "
        f"p95 <code>{s.latency_p95_ms:.1f}ms</code> · "
        f"Tokens <code>{s.total_tokens:,}</code> · "
        f"Est. Cost <code>${s.total_cost_usd:.4f}</code> · "
        f"Rerank Fallbacks <code>{s.rerank_fallback_rate:.1%}</code><br/>"
        f"<strong>Saved Run:</strong> <code>{saved_path}</code>"
        f"</div>"
    )


def run_retrieval_evaluation(tag: str = "", limit: int | None = None, progress=gr.Progress()):
    """Run retrieval evaluation, save report, and return summary HTML, chart DF, and failure inspector DF."""

    def on_progress(done, total, _res):
        progress(done / total, desc=f"Evaluating retrieval {done}/{total}...")

    report = run_evaluation(
        mode="retrieval",
        limit=int(limit) if limit else None,
        tag=tag or "dashboard-retrieval",
        save_report=False,
        progress_callback=on_progress,
    )
    saved_path = str(report.save())
    s = report.summary

    final_html = f"""
    <div style="padding: 0;">
        {format_metric_html("Mean Reciprocal Rank (MRR)", s.avg_mrr or 0.0, "mrr")}
        {format_metric_html("Normalized DCG (nDCG@10)", s.avg_ndcg or 0.0, "ndcg")}
        {format_metric_html("Hit Rate@10", (s.avg_hit_rate or 0.0) * 100.0, "hit_rate", is_percentage=True)}
        {format_metric_html("Precision@10", s.avg_precision_at_k or 0.0, "precision")}
        {format_metric_html("Keyword Coverage (Recall@10)", s.avg_keyword_coverage or 0.0, "coverage", is_percentage=True)}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ Evaluation Complete: {s.total_cases} tests (Errors: {s.error_count})</span>
        </div>
        {_telemetry_banner(report, saved_path)}
    </div>
    """

    category_data = [
        {"Category": cat, "Average MRR": stats.avg_mrr or 0.0}
        for cat, stats in s.by_category.items()
    ]
    chart_df = pd.DataFrame(category_data)

    worst_rows = [
        {
            "Category": c.category,
            "Question": c.question,
            "MRR": round(c.retrieval.mrr, 4) if c.retrieval else 0.0,
            "nDCG": round(c.retrieval.ndcg, 4) if c.retrieval else 0.0,
            "Coverage (%)": round(c.retrieval.keyword_coverage, 1) if c.retrieval else 0.0,
            "Latency (ms)": round(c.telemetry.latency_ms, 1),
        }
        for c in report.lowest_scoring(metric="mrr", n=10)
    ]
    worst_df = pd.DataFrame(worst_rows)
    return final_html, chart_df, worst_df


def run_answer_evaluation(tag: str = "", limit: int | None = None, progress=gr.Progress()):
    """Run full answer + retrieval evaluation, save report, and return summary HTML, chart DF, and failure DF."""

    def on_progress(done, total, _res):
        progress(done / total, desc=f"Evaluating answer {done}/{total}...")

    report = run_evaluation(
        mode="full",
        limit=int(limit) if limit else None,
        tag=tag or "dashboard-full",
        save_report=False,
        progress_callback=on_progress,
    )
    saved_path = str(report.save())
    s = report.summary

    final_html = f"""
    <div style="padding: 0;">
        {format_metric_html("Accuracy", s.avg_accuracy or 0.0, "accuracy", score_format=True)}
        {format_metric_html("Completeness", s.avg_completeness or 0.0, "completeness", score_format=True)}
        {format_metric_html("Relevance", s.avg_relevance or 0.0, "relevance", score_format=True)}
        {format_metric_html("Faithfulness (Groundedness)", s.avg_faithfulness or 0.0, "faithfulness", score_format=True)}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ Evaluation Complete: {s.total_cases} tests (Errors: {s.error_count})</span>
        </div>
        {_telemetry_banner(report, saved_path)}
    </div>
    """

    category_data = [
        {"Category": cat, "Average Accuracy": stats.avg_accuracy or 0.0}
        for cat, stats in s.by_category.items()
    ]
    chart_df = pd.DataFrame(category_data)

    worst_rows = [
        {
            "Category": c.category,
            "Question": c.question,
            "Accuracy": c.answer.accuracy if c.answer else 0.0,
            "Faithfulness": c.answer.faithfulness if c.answer else 0.0,
            "MRR": round(c.retrieval.mrr, 4) if c.retrieval else 0.0,
            "Feedback": c.answer.feedback if c.answer else (c.error or ""),
        }
        for c in report.lowest_scoring(metric="accuracy", n=10)
    ]
    worst_df = pd.DataFrame(worst_rows)
    return final_html, chart_df, worst_df


def refresh_saved_runs():
    paths = [str(p) for p in list_reports()]
    return gr.Dropdown(choices=paths, value=paths[0] if paths else None), gr.Dropdown(
        choices=paths, value=paths[1] if len(paths) > 1 else (paths[0] if paths else None)
    )


def compare_saved_runs(baseline_path: str | None, candidate_path: str | None):
    if not baseline_path or not candidate_path:
        return "Select both a baseline and a candidate report.", pd.DataFrame()
    base = EvalReport.load(baseline_path)
    cand = EvalReport.load(candidate_path)
    diff = compare_reports(base, cand)
    rows = [
        {
            "Metric": name,
            "Baseline": vals["baseline"],
            "Candidate": vals["candidate"],
            "Delta": vals["delta"],
        }
        for name, vals in diff["metrics"].items()
    ]
    header = (
        f"**Baseline:** `{base.run_id}` (`{base.tag}`, hybrid={base.config.hybrid}) -> "
        f"**Candidate:** `{cand.run_id}` (`{cand.tag}`, hybrid={cand.config.hybrid})"
    )
    return header, pd.DataFrame(rows)


def refresh_observability():
    snap = METRICS.snapshot()
    traces = TRACES.recent(limit=20)
    trace_rows = [
        {
            "Trace ID": t.trace_id,
            "Name": t.name,
            "Status": t.status,
            "Duration (ms)": t.duration_ms,
            "Tokens": t.total_usage.total_tokens,
            "Cost ($)": round(t.total_usage.cost_usd, 6),
        }
        for t in traces
    ]
    summary_md = (
        f"**Queries:** {snap['total_queries']} | **Errors:** {snap['error_count']} | "
        f"**Rerank Fallbacks:** {snap['rerank_fallback_count']} | "
        f"**Empty Retrievals:** {snap['empty_retrieval_count']}\n\n"
        f"**Latency:** mean `{snap['latency_mean_ms']:.1f}ms`, "
        f"p50 `{snap['latency_p50_ms']:.1f}ms`, p95 `{snap['latency_p95_ms']:.1f}ms`\n\n"
        f"**Total Tokens:** `{snap['total_tokens']:,}` | **Est. Cost:** `${snap['total_cost_usd']:.5f}`"
    )
    return summary_md, pd.DataFrame(trace_rows), METRICS.to_prometheus()


def main():
    """Launch the Gradio evaluation and observability dashboard."""
    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="RAG Evaluation & Observability Dashboard") as app:
        gr.Markdown("# 📊 RAG Evaluation & Observability Dashboard")
        gr.Markdown("Evaluate retrieval, groundedness, latency, cost, and compare experiment runs")

        with gr.Tab("Evaluations"):
            with gr.Row():
                eval_tag = gr.Textbox(label="Run Tag (optional)", placeholder="e.g. hybrid-on")
                eval_limit = gr.Number(label="Question Limit (0 = all)", value=0, precision=0)

            gr.Markdown("## 🔍 Retrieval Evaluation")
            retrieval_button = gr.Button("Run Retrieval Evaluation", variant="primary", size="lg")
            with gr.Row():
                with gr.Column(scale=1):
                    retrieval_metrics = gr.HTML(
                        "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run Retrieval Evaluation' to start</div>"
                    )
                with gr.Column(scale=1):
                    retrieval_chart = gr.BarPlot(
                        x="Category",
                        y="Average MRR",
                        title="Average MRR by Category",
                        y_lim=[0, 1],
                        height=400,
                    )
            retrieval_failures = gr.Dataframe(label="Lowest-Scoring Retrieval Cases", interactive=False)

            gr.Markdown("## 💬 Full Answer & Faithfulness Evaluation")
            answer_button = gr.Button("Run Full Answer Evaluation", variant="primary", size="lg")
            with gr.Row():
                with gr.Column(scale=1):
                    answer_metrics = gr.HTML(
                        "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run Full Answer Evaluation' to start</div>"
                    )
                with gr.Column(scale=1):
                    answer_chart = gr.BarPlot(
                        x="Category",
                        y="Average Accuracy",
                        title="Average Accuracy by Category",
                        y_lim=[1, 5],
                        height=400,
                    )
            answer_failures = gr.Dataframe(label="Lowest-Scoring Answer Cases", interactive=False)

            retrieval_button.click(
                fn=run_retrieval_evaluation,
                inputs=[eval_tag, eval_limit],
                outputs=[retrieval_metrics, retrieval_chart, retrieval_failures],
            )
            answer_button.click(
                fn=run_answer_evaluation,
                inputs=[eval_tag, eval_limit],
                outputs=[answer_metrics, answer_chart, answer_failures],
            )

        with gr.Tab("Compare Runs"):
            saved_paths = [str(p) for p in list_reports()]
            with gr.Row():
                baseline_dd = gr.Dropdown(
                    choices=saved_paths,
                    value=saved_paths[1] if len(saved_paths) > 1 else (saved_paths[0] if saved_paths else None),
                    label="Baseline Report",
                )
                candidate_dd = gr.Dropdown(
                    choices=saved_paths,
                    value=saved_paths[0] if saved_paths else None,
                    label="Candidate Report",
                )
            with gr.Row():
                refresh_runs_btn = gr.Button("Refresh Saved Runs")
                compare_btn = gr.Button("Compare", variant="primary")
            compare_header = gr.Markdown()
            compare_table = gr.Dataframe(interactive=False)

            refresh_runs_btn.click(fn=refresh_saved_runs, outputs=[baseline_dd, candidate_dd])
            compare_btn.click(
                fn=compare_saved_runs,
                inputs=[baseline_dd, candidate_dd],
                outputs=[compare_header, compare_table],
            )

        with gr.Tab("Observability & Metrics"):
            refresh_obs_btn = gr.Button("Refresh Live Metrics & Traces", variant="primary")
            obs_summary = gr.Markdown()
            obs_traces = gr.Dataframe(label="Recent Traces", interactive=False)
            obs_prom = gr.Code(label="Prometheus Metrics (/metrics format)", language=None)
            refresh_obs_btn.click(
                fn=refresh_observability,
                outputs=[obs_summary, obs_traces, obs_prom],
            )

    app.launch(inbrowser=True, theme=theme)


if __name__ == "__main__":
    main()
