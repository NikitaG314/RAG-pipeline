from types import SimpleNamespace

import pytest

from evaluation import eval as ev
from evaluation import framework as fw
from evaluation import test as test_models
from pro_implementation import observability as obs


def docs(*texts):
    return [SimpleNamespace(page_content=t, metadata={"source": f"kb/{i}.md"}) for i, t in enumerate(texts)]


SAMPLE_TESTS = [
    test_models.TestQuestion(
        question="What is Carllm?",
        keywords=["Carllm", "auto"],
        reference_answer="Carllm is an auto insurance product.",
        category="direct_fact",
    ),
    test_models.TestQuestion(
        question="Who founded Insurellm?",
        keywords=["Avery", "2015"],
        reference_answer="Avery founded Insurellm in 2015.",
        category="temporal",
    ),
]


def test_retrieval_hit_rate_precision_and_recall():
    retrieved = docs("Carllm auto info", "unrelated noise", "another Carllm chunk")
    assert ev.calculate_hit_rate(["Carllm", "missing"], retrieved, k=10) == 1.0
    assert ev.calculate_hit_rate(["missing"], retrieved, k=10) == 0.0
    assert ev.calculate_precision_at_k(["Carllm", "auto"], retrieved, k=10) == pytest.approx(2 / 3)
    assert ev.calculate_answer_keyword_coverage(["Carllm", "auto"], "Carllm is great") == pytest.approx(50.0)


def test_score_retrieval_populates_all_fields():
    retrieved = docs("Carllm auto", "noise")
    res = ev.score_retrieval(SAMPLE_TESTS[0], retrieved, k=10)
    assert res.hit_rate == 1.0
    assert res.recall_at_k == 1.0
    assert res.precision_at_k == pytest.approx(0.5)
    assert res.keyword_coverage == pytest.approx(100.0)


def test_run_evaluation_full_mode_saves_and_compares(tmp_path, monkeypatch):
    obs.METRICS.reset()
    obs.TRACES.clear()

    def fake_answer(question, history=None):
        if "Carllm" in question:
            return "Carllm is an auto product.", docs("Carllm auto info")
        return "Founded in 2015 by Avery.", docs("Founded in 2015 by Avery")

    def fake_completion(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"feedback": "ok", "accuracy": 4.5, "completeness": 4.0, "relevance": 5.0, "faithfulness": 4.5}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=20, total_tokens=50),
        )

    monkeypatch.setattr(ev, "answer_question", fake_answer)
    monkeypatch.setattr(ev, "completion", fake_completion)

    baseline = fw.run_evaluation(
        mode="full",
        tests=SAMPLE_TESTS,
        concurrency=2,
        tag="baseline",
        save_dir=tmp_path,
    )
    assert baseline.summary.total_cases == 2
    assert baseline.summary.error_count == 0
    assert baseline.summary.avg_mrr == pytest.approx(1.0)
    assert baseline.summary.avg_hit_rate == pytest.approx(1.0)
    assert baseline.summary.avg_accuracy == pytest.approx(4.5)
    assert baseline.summary.avg_faithfulness == pytest.approx(4.5)
    assert baseline.summary.total_tokens == 100
    assert set(baseline.summary.by_category.keys()) == {"direct_fact", "temporal"}

    saved_files = fw.list_reports(directory=tmp_path)
    assert len(saved_files) == 1
    reloaded = fw.EvalReport.load(saved_files[0])
    assert reloaded.run_id == baseline.run_id

    # Create a weaker candidate to verify compare_reports & regression gate
    candidate = reloaded.model_copy(deep=True)
    candidate.run_id = "cand123"
    candidate.summary.avg_mrr = 0.6

    diff = fw.compare_reports(baseline, candidate)
    assert diff["metrics"]["avg_mrr"]["delta"] == pytest.approx(-0.4)

    passed, checks = fw.check_thresholds(
        candidate,
        thresholds={"min_mrr": 0.8},
        baseline=baseline,
        max_regression={"avg_mrr": 0.05},
    )
    assert not passed
    assert all(not c["passed"] for c in checks)


def test_lowest_scoring_orders_worst_cases_first():
    cases = [
        fw.CaseResult(
            index=0,
            question="good",
            category="direct_fact",
            keywords=["a"],
            reference_answer="a",
            retrieval=ev.RetrievalEval(
                mrr=1.0, ndcg=1.0, keywords_found=1, total_keywords=1, keyword_coverage=100.0
            ),
        ),
        fw.CaseResult(
            index=1,
            question="bad",
            category="temporal",
            keywords=["b"],
            reference_answer="b",
            retrieval=ev.RetrievalEval(
                mrr=0.2, ndcg=0.2, keywords_found=1, total_keywords=1, keyword_coverage=100.0
            ),
        ),
    ]
    report = fw.EvalReport(
        run_id="r1",
        created_at="2026-01-01T00:00:00Z",
        config=fw.EvalConfig.from_runtime(mode="retrieval"),
        summary=fw.summarize_cases(cases),
        cases=cases,
    )
    worst = report.lowest_scoring(metric="mrr", n=1)
    assert worst[0].question == "bad"


def test_framework_cli_compare_and_metrics(tmp_path, capsys):
    cases = [
        fw.CaseResult(
            index=0,
            question="q",
            category="direct_fact",
            keywords=["a"],
            reference_answer="a",
            retrieval=ev.RetrievalEval(
                mrr=0.8, ndcg=0.8, keywords_found=1, total_keywords=1, keyword_coverage=100.0
            ),
        )
    ]
    r1 = fw.EvalReport(
        run_id="r1",
        tag="base",
        created_at="2026-01-01T00:00:00Z",
        config=fw.EvalConfig.from_runtime(mode="retrieval"),
        summary=fw.summarize_cases(cases),
        cases=cases,
    )
    p1 = r1.save(directory=tmp_path)
    p2 = r1.save(directory=tmp_path)

    assert fw._cli(["compare", str(p1), str(p2)]) == 0
    assert fw._cli(["metrics"]) == 0
    out = capsys.readouterr().out
    assert "Comparing baseline=" in out
    assert "rag_queries_total" in out
