"""Trace/path metrics are deterministic evidence, so they get deterministic tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.trace_metrics import (
    PathExpectation,
    aggregate_trace_metrics,
    analyze_trace,
    analyze_trace_file,
    evaluate_path,
    normalize_stage,
    summarize_paths,
)


def _span(
    name: str,
    *,
    span_id: str,
    parent: str | None = None,
    start_ms: int = 0,
    duration_ms: int = 10,
    attrs: dict | None = None,
    status: str = "UNSET",
) -> dict:
    return {
        "name": name,
        "span_id": span_id,
        "parent_span_id": parent,
        "start_time_ns": start_ms * 1_000_000,
        "end_time_ns": (start_ms + duration_ms) * 1_000_000,
        "status": status,
        "attributes": attrs or {},
    }


def build_simple_trace() -> dict:
    return {
        "trace_id": "abc123",
        "metadata": {"eval_id": "pittsburgh_house_count", "agent": "general"},
        "spans": [
            _span(
                "general_chat",
                span_id="root",
                duration_ms=100,
                attrs={
                    "llm.call_count": 3,
                    "llm.cache_hits": 1,
                    "llm.token_count.prompt": 6500,
                    "llm.token_count.completion": 287,
                    "llm.token_count.reasoning": 0,
                    "llm.token_count.total": 6787,
                    "general_chat.tool_call_count": 1,
                },
            ),
            _span(
                "general_chat.query_planner",
                span_id="planner",
                parent="root",
                start_ms=0,
                duration_ms=5,
                attrs={
                    "output.value": json.dumps(
                        {"required_tables": ["houses"], "required_relationships": []}
                    )
                },
            ),
            _span(
                "general_chat.data_model_rag",
                span_id="rag",
                parent="root",
                start_ms=5,
                duration_ms=7,
            ),
            _span(
                "general_chat.code_agent.step_1",
                span_id="agent",
                parent="root",
                start_ms=12,
                duration_ms=40,
                attrs={
                    "openinference.span.kind": "LLM",
                    "llm.role": "code_agent",
                    "llm.token_count.total": 4000,
                    "llm.latency_ms": 40,
                    "llm.cache_hit": False,
                },
            ),
            _span(
                "general_chat.code_execution.step_1",
                span_id="exec",
                parent="root",
                start_ms=52,
                duration_ms=20,
                attrs={
                    "openinference.span.kind": "TOOL",
                    "output.value": json.dumps(
                        {"function_calls": ["query_database"], "result": "[RESULT]\n2"}
                    ),
                },
            ),
            _span(
                "sql_generation",
                span_id="sqlgen",
                parent="exec",
                start_ms=52,
                duration_ms=10,
                attrs={
                    "openinference.span.kind": "LLM",
                    "llm.role": "sql_agent",
                    "sql.attempt": 1,
                    "sql.validation_status": "accepted",
                    "llm.token_count.total": 1200,
                    "llm.latency_ms": 10,
                },
            ),
            _span(
                "sql_validation",
                span_id="sqlval",
                parent="exec",
                start_ms=62,
                duration_ms=1,
                attrs={"sql.attempt": 1, "sql.validation_status": "accepted"},
            ),
            _span(
                "sql_execution",
                span_id="sqlexec",
                parent="exec",
                start_ms=63,
                duration_ms=5,
                attrs={"sql.attempt": 1, "sql.row_count": 1, "sql.cache_hit": False},
            ),
            _span(
                "general_chat.response",
                span_id="response",
                parent="root",
                start_ms=72,
                duration_ms=28,
                attrs={
                    "openinference.span.kind": "LLM",
                    "llm.role": "response_agent",
                    "llm.token_count.total": 1587,
                    "llm.latency_ms": 28,
                },
            ),
        ],
    }


@pytest.fixture()
def simple_trace() -> dict:
    return build_simple_trace()


def test_normalize_stage_collapses_attempt_suffixes():
    assert normalize_stage("general_chat.code_agent.step_12") == "code_agent"
    assert normalize_stage("house_chat.code_execution.step_2") == "code_execution"
    assert normalize_stage("general_chat.query_planner") == "query_planner"
    assert normalize_stage("semantic_fallback.propose_concepts") == "semantic_fallback"


def test_trace_metrics_capture_route_tools_sql_and_usage(simple_trace):
    metrics = analyze_trace(simple_trace)

    assert metrics["trace_available"] is True
    assert metrics["span_count"] == 9
    assert metrics["llm_calls"] == 3
    assert metrics["llm_token_total"] == 6787
    assert metrics["llm_cache_hits"] == 1
    assert metrics["tool_calls"] == 1
    assert metrics["tool_counts"] == {"query_database": 1}
    assert metrics["tool_sequence"] == ["query_database"]
    assert metrics["sql_attempts"] == 1
    assert metrics["sql_retries"] == 0
    assert metrics["sql_validation_failures"] == 0
    assert metrics["sql_tables"] == ["houses"]
    assert metrics["code_steps"] == 1
    assert metrics["action_count"] == 3
    assert metrics["max_span_depth"] == 2
    assert metrics["path_signature"] == (
        "root>query_planner>data_model_rag>code_agent>code_execution>"
        "sql_generation>sql_validation>sql_execution>response"
    )
    assert metrics["duration_ms"] == 100.0
    assert metrics["error_spans"] == 0


def test_path_expectation_passes_on_the_intended_route(simple_trace):
    metrics = analyze_trace(simple_trace)
    expectation = PathExpectation(
        required_stages=(
            "query_planner",
            "data_model_rag",
            "code_agent",
            "code_execution",
            "response",
        ),
        required_sequence=(
            "query_planner",
            "data_model_rag",
            "code_agent",
            "code_execution",
            "response",
        ),
        required_tools=("query_database",),
        required_tables=("houses",),
        max_llm_calls=4,
        max_tool_calls=2,
        max_sql_attempts=2,
        max_steps=1,
        expected_minimal_actions=3,
    )

    path = evaluate_path(metrics, expectation)

    assert path["verdict"] == "PASS"
    assert path["efficiency"] == 1.0
    assert path["failures"] == []


def test_path_failure_names_each_broken_contract(simple_trace):
    metrics = analyze_trace(simple_trace)
    expectation = PathExpectation(
        required_stages=("clarification",),
        required_tools=("get_nearby_sold_homes",),
        required_tables=("sold_homes",),
        forbidden_stages=("sql_execution",),
        max_tool_calls=0,
        max_sql_attempts=0,
        max_steps=0,
    )

    path = evaluate_path(metrics, expectation)

    assert path["verdict"] == "FAIL"
    assert any("clarification" in f for f in path["failures"])
    assert any("get_nearby_sold_homes" in f for f in path["failures"])
    assert any("sold_homes" in f for f in path["failures"])
    assert any("forbidden stage" in f for f in path["failures"])
    assert any("tool calls" in f for f in path["failures"])


def test_guardrail_root_only_trace_passes_a_no_execution_path():
    trace = {
        "trace_id": "guard",
        "spans": [
            _span(
                "general_chat",
                span_id="root",
                duration_ms=2,
                attrs={"llm.call_count": 0, "general_chat.tool_call_count": 0},
            )
        ],
    }
    metrics = analyze_trace(trace)
    expectation = PathExpectation(
        forbidden_stages=("query_planner", "code_agent", "sql_execution"),
        max_tool_calls=0,
        max_sql_attempts=0,
        max_steps=0,
        expected_minimal_actions=0,
    )

    path = evaluate_path(metrics, expectation)

    assert metrics["tool_calls"] == 0
    assert metrics["llm_calls"] == 0
    assert path["verdict"] == "PASS"
    assert path["efficiency"] == 1.0


def test_missing_trace_is_inconclusive_not_a_failure():
    metrics = analyze_trace_file(None)
    path = evaluate_path(metrics, PathExpectation(required_stages=("query_planner",)))

    assert metrics["trace_available"] is False
    assert path["verdict"] == "INCONCLUSIVE"
    assert path["efficiency"] is None


def test_aggregate_and_path_summary_are_serializable(simple_trace):
    metrics = analyze_trace(simple_trace)
    path = evaluate_path(
        metrics,
        PathExpectation(required_stages=("query_planner",), expected_minimal_actions=3),
    )
    metrics["path_efficiency"] = path["efficiency"]

    trace_summary = aggregate_trace_metrics([metrics, analyze_trace_file(None)])
    path_summary = summarize_paths(
        [path, {"verdict": "FAIL", "failures": ["required tool missing: x"]}, {"verdict": "INCONCLUSIVE"}]
    )

    assert trace_summary["cases"] == 2
    assert trace_summary["traces_available"] == 1
    assert trace_summary["trace_coverage"] == 0.5
    assert trace_summary["total_sql_retries"] == 0
    assert path_summary["path_expected"] == 3
    assert path_summary["path_passed"] == 1
    assert path_summary["path_failed"] == 1
    assert path_summary["path_inconclusive"] == 1
    json.dumps({"trace": trace_summary, "path": path_summary})


def test_real_exported_trace_parses_without_agent_or_server():
    sample = Path(__file__).resolve().parents[1] / "traces" / "active_house_count.json"
    if not sample.exists():  # archived traces are optional in a slim checkout
        pytest.skip("sample trace is not present")
    metrics = analyze_trace_file(sample)

    assert metrics["trace_available"] is True
    assert metrics["tool_calls"] == 1
    assert metrics["sql_attempts"] >= 1
    assert "query_planner" in metrics["unique_stages"]
    assert "sql_tables" in metrics
