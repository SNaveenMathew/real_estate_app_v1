"""The holistic suite must cover every case without becoming a second golden set."""

from __future__ import annotations

import json

import run_eval
from eval.golden_set import GOLDEN_SET
from eval.holistic_set import (
    HOLISTIC_BY_ID,
    HOLISTIC_SET,
    LIVE_DATA_CASES,
    get_case,
    suite_summary,
    validate_holistic_suite,
)
from eval.scoring import ScoreResult


def test_every_golden_example_has_exactly_one_typed_case():
    problems = validate_holistic_suite()

    assert problems == []
    assert len(HOLISTIC_SET) == len(GOLDEN_SET)
    assert set(HOLISTIC_BY_ID) == {example.id for example in GOLDEN_SET}


def test_suite_contains_ground_truth_judge_clarification_and_path_checks():
    summary = suite_summary()

    assert summary["executable_cases"] >= 101
    assert summary["live_data_cases"] == len(LIVE_DATA_CASES) == 10
    assert summary["evaluators"]["exact"] > 0
    assert summary["evaluators"]["llm_judge"] > 0
    assert summary["evaluators"]["clarification"] >= 1
    assert summary["path_checked"] >= 15
    assert summary["guardrail_cases"] >= 5
    assert summary["multi_turn_cases"] >= 5
    assert summary["house_cases"] >= 14
    assert summary["tiers"] == {
        "fixture": len(HOLISTIC_SET),
        "live_sql_ground_truth": 10,
    }


def test_saved_home_feature_has_general_and_house_coverage():
    general = get_case("favorite_house_count")
    house = get_case("house_favorite_status")

    tags = next(example.tags for example in GOLDEN_SET if example.id == general.example_id)
    assert general.evaluator == "exact"
    assert "favorites" in tags
    assert general.path is not None
    assert house.evaluator == "llm_judge"
    assert "house_scope" in house.behaviors
    assert "saved_home" in house.behaviors
    assert house.path is not None


def test_report_exposes_holistic_mix_and_trace_path_metrics(tmp_path, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "eval_reports_dir", tmp_path)
    examples = GOLDEN_SET[:1]
    trace_metrics = {
        "trace_available": True,
        "span_count": 9,
        "llm_calls": 3,
        "tool_calls": 1,
        "sql_attempts": 1,
        "sql_retries": 0,
        "sql_validation_failures": 0,
        "error_spans": 0,
        "path_efficiency": 1.0,
    }
    path = {"verdict": "PASS", "reason": "route matched", "failures": [], "efficiency": 1.0}
    results = [
        (
            examples[0],
            ScoreResult(
                examples[0].id,
                "PASS",
                "assert_equal",
                "ok",
                extra={
                    "evaluator": "exact",
                    "capability": "redfin",
                    "behaviors": ["answer_quality", "path_checked"],
                    "trace_metrics": trace_metrics,
                    "path": path,
                },
            ),
        )
    ]
    meta = {
        "command": "run_eval.py --ids cities_with_houses",
        "ids": [examples[0].id],
        "count": 1,
        "golden_set_size": len(GOLDEN_SET),
        "complete_coverage": False,
        "judge_model": "judge",
        "agent_model": "agent",
        "holistic_suite": suite_summary(),
        "mock": False,
    }

    run_eval._write_report(results, mock=False, meta=meta)

    payload = json.loads(next(tmp_path.glob("report-*.json")).read_text(encoding="utf-8"))
    assert payload["holistic_suite"]["executable_cases"] == len(GOLDEN_SET)
    assert payload["trace_metrics"]["traces_available"] == 1
    assert payload["path_metrics"]["path_passed"] == 1
    assert payload["results"][0]["evaluator"] == "exact"
    assert payload["results"][0]["trace_metrics"]["tool_calls"] == 1
    assert payload["results"][0]["path"]["verdict"] == "PASS"

    markdown = next(tmp_path.glob("report-*.md")).read_text(encoding="utf-8")
    assert "## Holistic coverage" in markdown
    assert "## Trace and path metrics" in markdown
    assert "**path checks:** 1 passed" in markdown


def test_manifest_uses_fresh_offline_analysis_when_judging_old_generations(tmp_path):
    example = GOLDEN_SET[0]
    generation = {
        "id": example.id,
        "agent": example.agent,
        "answer_type": example.answer_type,
        "trace_file": None,
        "token_usage": {},
    }
    result = ScoreResult(
        example.id,
        "PASS",
        "assert_equal",
        "ok",
        extra={
            "trace_metrics": {"trace_available": True, "tool_calls": 1, "sql_attempts": 1},
            "path": {"verdict": "PASS", "failures": [], "efficiency": 1.0},
            "evaluator": "exact",
            "capability": "redfin",
            "behaviors": ["answer_quality"],
        },
    )

    path = run_eval._write_manifest(
        tmp_path,
        {"run_id": "judge-old", "phase": "judge", "timestamp": "now"},
        [generation],
        [(example, result)],
    )

    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["trace_metrics_totals"]["traces_available"] == 1
    assert manifest["path_metrics"]["path_passed"] == 1
    assert manifest["entries"][example.id]["path"]["verdict"] == "PASS"


def test_offline_judge_phase_reanalyzes_saved_trace(tmp_path):
    from eval.golden_set import get_example
    from eval.tests.test_trace_metrics import build_simple_trace

    example = get_example("cities_with_houses")
    trace_path = tmp_path / "cities_with_houses.json"
    trace_path.write_text(json.dumps(build_simple_trace()), encoding="utf-8")
    generation = {
        "id": example.id,
        "reply": "Austin, Denver, Miami, Pittsburgh",
        "trace_file": str(trace_path),
        "latency_s": 1.0,
        "token_usage": {},
    }

    result = run_eval.score_generation(example, generation, judge=None)

    assert result.verdict == "PASS"
    assert result.extra["trace_metrics"]["trace_available"] is True
    assert result.extra["trace_metrics"]["tool_calls"] == 1
    assert result.extra["path"]["verdict"] == "PASS"
    assert result.extra["evaluator"] == "exact"
