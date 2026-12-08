"""Trace-level and path/trajectory metrics for eval runs.

The answer verdict says whether a reply was right.  These metrics say *how the
agent got there*: which stages ran, which tools and tables it touched, how many
SQL attempts and retries it needed, where an error span appeared, and whether
the route matches a declared ideal path.

The input is the JSON written by ``observability.export_trace``.  Nothing here
needs a model server or the live database, so the same analysis can be re-run
offline from a saved trace (``run_eval.py --phase judge`` does exactly that).

Path expectations are deliberately separate from correctness.  A correct answer
can take a wasteful route, and a failed answer can still follow the intended
route; the report keeps both so one cannot hide the other.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class PathExpectation:
    """The route a case should take, expressed as observable trace facts.

    Only checks that are meaningful across models and backends belong here.
    In particular, this does not require a particular SQL string, wording, or
    an exact span count: the contract is stages, tools, tables and bounded
    effort, not a golden transcript.
    """

    required_stages: tuple[str, ...] = ()
    required_sequence: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    required_tables: tuple[str, ...] = ()
    forbidden_stages: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    max_llm_calls: int | None = None
    max_tool_calls: int | None = None
    max_sql_attempts: int | None = None
    max_steps: int | None = None
    max_span_count: int | None = None
    #: Planning steps + tool calls + SQL attempts in the ideal route.  Used only
    #: for path_efficiency, never as a pass/fail threshold.
    expected_minimal_actions: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: Stage names are normalized from the OpenTelemetry span names.  Keeping the
#: vocabulary closed makes path expectations readable and independent of the
#: span suffix (``general_chat.code_agent.step_2`` -> ``code_agent``).
_STAGE_ORDER: tuple[tuple[str, str], ...] = (
    ("general_chat.query_planner", "query_planner"),
    ("house_chat.query_planner", "query_planner"),
    ("general_chat.data_model_rag", "data_model_rag"),
    ("house_chat.data_model_rag", "data_model_rag"),
    ("general_chat.clarification", "clarification"),
    ("house_chat.clarification", "clarification"),
    ("general_chat.response", "response"),
    ("house_chat.response", "response"),
    ("sql_generation", "sql_generation"),
    ("sql_validation", "sql_validation"),
    ("sql_execution", "sql_execution"),
    ("derived_measures", "derived_measures"),
    ("semantic_fallback", "semantic_fallback"),
)

_STEP_RE = re.compile(r"(?:code_agent|code_execution)\.step_(\d+)")
_ROOT_NAMES = {"general_chat", "house_chat"}


def normalize_stage(span_name: str) -> str:
    """Map a span name onto the small path vocabulary used by expectations."""
    name = str(span_name or "")
    if name in _ROOT_NAMES:
        return "root"
    if ".code_agent.step_" in name:
        return "code_agent"
    if ".code_execution.step_" in name:
        return "code_execution"
    for marker, stage in _STAGE_ORDER:
        if marker in name:
            return stage
    cleaned = re.sub(r"\.step_\d+$", "", name)
    return cleaned.rsplit(".", 1)[-1] or "unknown"


def _as_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text[0] not in "{[":
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _span_attrs(span: dict) -> dict:
    attrs = span.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _span_duration_ms(span: dict) -> float:
    start_raw = span.get("start_time_ns")
    end_raw = span.get("end_time_ns")
    if start_raw is None or end_raw is None:
        return 0.0
    start = _int(start_raw, 0)
    end = _int(end_raw, 0)
    if end >= start:
        return round((end - start) / 1_000_000, 3)
    return 0.0


def _status_is_error(span: dict) -> bool:
    status = span.get("status")
    if isinstance(status, dict):
        status = status.get("status_code") or status.get("code")
    code = str(status or "").upper()
    return code.endswith("ERROR") or "STATUS_CODE_ERROR" in code


def _span_kind(attrs: dict) -> str:
    return str(attrs.get("openinference.span.kind") or "").upper()


def _function_calls(span: dict, attrs: dict) -> list[str]:
    payload = _as_json(attrs.get("output.value"))
    if isinstance(payload, dict):
        calls = payload.get("function_calls")
        if isinstance(calls, list):
            return [str(c) for c in calls if c]
    calls = attrs.get("function_calls")
    return [str(c) for c in calls] if isinstance(calls, list) else []


def _tables_from_plan_text(text: str) -> list[str]:
    match = re.search(r"(?m)^required_tables:\s*(.+)$", text or "")
    if not match:
        return []
    raw = match.group(1).strip()
    if not raw or raw.lower() in {"none", "[]"}:
        return []
    return [part.strip().strip("'\"") for part in raw.split(",") if part.strip()]


def _tables_from_attrs(attrs: dict) -> list[str]:
    found: list[str] = []
    payload = _as_json(attrs.get("output.value"))
    if isinstance(payload, dict):
        tables = payload.get("required_tables")
        if isinstance(tables, list):
            found.extend(str(t) for t in tables if t)
    found.extend(_tables_from_plan_text(str(attrs.get("sql.plan") or "")))
    return found


def _empty_metrics(error: str | None = None) -> dict[str, Any]:
    return {
        "trace_available": False,
        "trace_error": error,
        "trace_id": None,
        "eval_id": None,
        "agent": None,
        "span_count": 0,
        "root_span": None,
        "duration_ms": 0.0,
        "span_duration_sum_ms": 0.0,
        "max_span_depth": 0,
        "span_kinds": {},
        "stage_sequence": [],
        "path_signature": "",
        "unique_stages": [],
        "phase_latency_ms": {},
        "llm_calls": 0,
        "llm_token_total": 0,
        "llm_token_prompt": 0,
        "llm_token_completion": 0,
        "llm_token_reasoning": 0,
        "llm_cache_hits": 0,
        "llm_latency_ms": 0.0,
        "avg_llm_latency_ms": 0.0,
        "max_llm_latency_ms": 0.0,
        "estimated_cost_usd": 0.0,
        "tool_calls": 0,
        "tool_counts": {},
        "tool_sequence": [],
        "sql_attempts": 0,
        "sql_retries": 0,
        "sql_generation_calls": 0,
        "sql_execution_calls": 0,
        "sql_validation_failures": 0,
        "sql_validation_statuses": [],
        "sql_tables": [],
        "sql_row_count": 0,
        "code_steps": 0,
        "planner_calls": 0,
        "retrieval_calls": 0,
        "response_calls": 0,
        "clarification_calls": 0,
        "semantic_fallback_calls": 0,
        "error_spans": 0,
        "error_details": [],
        "error_rate": 0.0,
        "action_count": 0,
        "instrumented_work_ms": 0.0,
        "instrumented_share": 0.0,
        "path_efficiency": None,
    }


def analyze_trace(payload: Any) -> dict[str, Any]:
    """Compute trace-level metrics from an exported trace payload."""
    if isinstance(payload, list):
        spans = payload
        metadata: dict = {}
    elif isinstance(payload, dict):
        spans = payload.get("spans") or []
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    else:
        return _empty_metrics("trace payload is not an object")

    spans = [s for s in spans if isinstance(s, dict)]
    if not spans:
        metrics = _empty_metrics("trace contains no spans")
        metrics["trace_id"] = (payload or {}).get("trace_id") if isinstance(payload, dict) else None
        return metrics

    metrics = _empty_metrics()
    metrics["trace_available"] = True
    metrics["trace_id"] = payload.get("trace_id") if isinstance(payload, dict) else None
    metrics["eval_id"] = metadata.get("eval_id")
    metrics["agent"] = metadata.get("agent")
    metrics["span_count"] = len(spans)

    stage_sequence: list[str] = []
    stage_counts: Counter[str] = Counter()
    phase_latency: dict[str, float] = {}
    tool_sequence: list[str] = []
    tool_counts: Counter[str] = Counter()
    sql_tables: set[str] = set()
    validation_statuses: list[str] = []
    error_details: list[dict[str, str]] = []
    span_kinds: Counter[str] = Counter()
    code_steps = 0
    sql_attempts = 0
    sql_validation_failures = 0
    sql_row_count = 0
    span_duration_sum = 0.0
    llm_latency = 0.0
    llm_latencies: list[float] = []
    child_llm_calls = 0
    child_prompt = child_completion = child_reasoning = child_total = 0
    child_cache_hits = 0
    child_cost = 0.0
    root: dict | None = None

    for span in spans:
        attrs = _span_attrs(span)
        name = str(span.get("name") or "")
        stage = normalize_stage(name)
        kind = _span_kind(attrs)
        duration = _span_duration_ms(span)
        span_duration_sum += duration
        stage_sequence.append(stage)
        stage_counts[stage] += 1
        phase_latency[stage] = round(phase_latency.get(stage, 0.0) + duration, 3)
        if kind:
            span_kinds[kind] += 1

        if root is None and not span.get("parent_span_id"):
            root = span
        if stage == "root" and root is None:
            root = span

        step_match = _STEP_RE.search(name)
        if step_match:
            code_steps = max(code_steps, _int(step_match.group(1)))

        if stage == "code_execution":
            for tool in _function_calls(span, attrs):
                tool_sequence.append(tool)
                tool_counts[tool] += 1

        if stage in {"query_planner", "data_model_rag", "sql_generation", "sql_validation", "sql_execution"}:
            for table in _tables_from_attrs(attrs):
                sql_tables.add(table)

        if stage in {"sql_generation", "sql_execution"}:
            sql_attempts = max(sql_attempts, _int(attrs.get("sql.attempt"), 0))
        if stage == "sql_generation":
            status = str(attrs.get("sql.validation_status") or "").strip().lower()
            if status:
                validation_statuses.append(status)
        if stage == "sql_validation":
            status = str(attrs.get("sql.validation_status") or "").strip().lower()
            if status:
                validation_statuses.append(status)
            if status and status not in {"accepted", "valid", "ok", "passed"}:
                sql_validation_failures += 1
        if stage == "sql_execution":
            sql_row_count += _int(attrs.get("sql.row_count"), 0)

        if kind == "LLM" or attrs.get("llm.role"):
            child_llm_calls += 1
            child_prompt += _int(attrs.get("llm.token_count.prompt"), 0)
            child_completion += _int(attrs.get("llm.token_count.completion"), 0)
            child_reasoning += _int(attrs.get("llm.token_count.reasoning"), 0)
            child_total += _int(attrs.get("llm.token_count.total"), 0)
            if bool(attrs.get("llm.cache_hit")):
                child_cache_hits += 1
            latency = _float(attrs.get("llm.latency_ms"), -1.0)
            if latency < 0:
                usage_event = next(
                    (
                        e
                        for e in (span.get("events") or [])
                        if isinstance(e, dict) and e.get("name") == "llm.usage"
                    ),
                    None,
                )
                if isinstance(usage_event, dict):
                    latency = _float((usage_event.get("attributes") or {}).get("latency_ms"), 0.0)
            if latency < 0:
                latency = 0.0
            llm_latency += latency
            llm_latencies.append(latency)
            child_cost += _float(attrs.get("llm.estimated_cost_usd"), 0.0)

        if _status_is_error(span):
            status = span.get("status")
            if isinstance(status, dict):
                status = status.get("status_code") or status.get("code")
            error_details.append(
                {
                    "name": name,
                    "status": str(status or "ERROR"),
                    "description": str(span.get("status_description") or "")[:300],
                }
            )

    if root is None:
        root = spans[0]
    root_attrs = _span_attrs(root)
    root_duration = _span_duration_ms(root)

    # A root span carries the whole turn's usage, which is authoritative.  Fall
    # back to summing child LLM spans only when that attribute is absent.
    if "llm.call_count" in root_attrs:
        llm_calls = _int(root_attrs.get("llm.call_count"), 0)
    else:
        llm_calls = child_llm_calls
    if any(key in root_attrs for key in ("llm.token_count.total", "llm.token_count.prompt")):
        prompt_tokens = _int(root_attrs.get("llm.token_count.prompt"), 0)
        completion_tokens = _int(root_attrs.get("llm.token_count.completion"), 0)
        reasoning_tokens = _int(root_attrs.get("llm.token_count.reasoning"), 0)
        total_tokens = _int(root_attrs.get("llm.token_count.total"), 0)
    else:
        prompt_tokens, completion_tokens, reasoning_tokens, total_tokens = (
            child_prompt,
            child_completion,
            child_reasoning,
            child_total,
        )
    cache_hits = (
        _int(root_attrs.get("llm.cache_hits"), 0)
        if "llm.cache_hits" in root_attrs
        else child_cache_hits
    )
    cost = (
        _float(root_attrs.get("llm.estimated_cost_usd"), 0.0)
        if "llm.estimated_cost_usd" in root_attrs
        else child_cost
    )

    if not tool_sequence:
        root_tool_count = _int(
            root_attrs.get("general_chat.tool_call_count", root_attrs.get("house_chat.tool_call_count", 0)),
            0,
        )
        if root_tool_count:
            tool_sequence = ["unknown"] * root_tool_count
            tool_counts["unknown"] = root_tool_count

    if sql_attempts == 0:
        sql_attempts = max(
            stage_counts.get("sql_generation", 0),
            stage_counts.get("sql_execution", 0),
        )

    # Parent depth is a small, trustworthy structural metric; cap recursion so
    # a malformed export cannot hang analysis.
    parent_by_id = {str(s.get("span_id")): str(s.get("parent_span_id") or "") for s in spans}

    def depth(span_id: str, seen: frozenset[str] = frozenset()) -> int:
        if not span_id or span_id in seen or len(seen) > 64:
            return 0
        parent = parent_by_id.get(span_id, "")
        return 1 + depth(parent, seen | {span_id}) if parent else 0

    max_depth = max((depth(str(s.get("span_id"))) for s in spans), default=0)
    work_ms = round(
        llm_latency
        + phase_latency.get("sql_execution", 0.0)
        + phase_latency.get("query_planner", 0.0)
        + phase_latency.get("data_model_rag", 0.0),
        3,
    )
    action_count = code_steps + sum(tool_counts.values()) + sql_attempts

    metrics.update(
        {
            "root_span": str(root.get("name") or "") or None,
            "duration_ms": root_duration,
            "span_duration_sum_ms": round(span_duration_sum, 3),
            "max_span_depth": max_depth,
            "span_kinds": dict(sorted(span_kinds.items())),
            "stage_sequence": stage_sequence,
            "path_signature": ">".join(stage_sequence),
            "unique_stages": sorted(stage_counts),
            "phase_latency_ms": dict(sorted(phase_latency.items())),
            "llm_calls": llm_calls,
            "llm_token_total": total_tokens,
            "llm_token_prompt": prompt_tokens,
            "llm_token_completion": completion_tokens,
            "llm_token_reasoning": reasoning_tokens,
            "llm_cache_hits": cache_hits,
            "llm_latency_ms": round(llm_latency, 3),
            "avg_llm_latency_ms": round(llm_latency / len(llm_latencies), 3) if llm_latencies else 0.0,
            "max_llm_latency_ms": round(max(llm_latencies), 3) if llm_latencies else 0.0,
            "estimated_cost_usd": round(cost, 6),
            "tool_calls": sum(tool_counts.values()),
            "tool_counts": dict(sorted(tool_counts.items())),
            "tool_sequence": tool_sequence,
            "sql_attempts": sql_attempts,
            "sql_retries": max(0, sql_attempts - 1),
            "sql_generation_calls": stage_counts.get("sql_generation", 0),
            "sql_execution_calls": stage_counts.get("sql_execution", 0),
            "sql_validation_failures": sql_validation_failures,
            "sql_validation_statuses": validation_statuses,
            "sql_tables": sorted(sql_tables),
            "sql_row_count": sql_row_count,
            "code_steps": code_steps,
            "planner_calls": stage_counts.get("query_planner", 0),
            "retrieval_calls": stage_counts.get("data_model_rag", 0),
            "response_calls": stage_counts.get("response", 0),
            "clarification_calls": stage_counts.get("clarification", 0),
            "semantic_fallback_calls": stage_counts.get("semantic_fallback", 0),
            "error_spans": len(error_details),
            "error_details": error_details[:10],
            "error_rate": round(len(error_details) / len(spans), 4),
            "action_count": action_count,
            "instrumented_work_ms": work_ms,
            "instrumented_share": round(min(1.0, work_ms / root_duration), 4) if root_duration else 0.0,
        }
    )
    return metrics


def analyze_trace_file(trace_file: str | Path | None) -> dict[str, Any]:
    """Load and analyze one exported trace.  A missing/unreadable file is data, not an exception."""
    if not trace_file:
        return _empty_metrics("no trace file was captured")
    path = Path(trace_file)
    if not path.exists():
        return _empty_metrics(f"trace file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # a broken export must not take down a whole evaluation
        return _empty_metrics(f"could not read trace file: {exc}")
    return analyze_trace(payload)


def _is_subsequence(required: Iterable[str], observed: Iterable[str]) -> bool:
    wanted = iter(required)
    target = next(wanted, None)
    if target is None:
        return True
    for item in observed:
        if item == target:
            target = next(wanted, None)
            if target is None:
                return True
    return False


def evaluate_path(metrics: dict[str, Any], expectation: PathExpectation | None) -> dict[str, Any]:
    """Check observable trace facts against a declared expected route."""
    if expectation is None:
        return {
            "verdict": "NOT_CHECKED",
            "reason": "no path expectation declared for this case",
            "failures": [],
            "expectation": None,
            "efficiency": None,
        }
    if not metrics.get("trace_available"):
        return {
            "verdict": "INCONCLUSIVE",
            "reason": str(metrics.get("trace_error") or "no trace spans available"),
            "failures": [],
            "expectation": expectation.to_dict(),
            "efficiency": None,
        }

    failures: list[str] = []
    present_stages = set(metrics.get("unique_stages") or [])
    present_tools = set(metrics.get("tool_counts") or {})
    present_tables = set(metrics.get("sql_tables") or [])

    for stage in expectation.required_stages:
        if stage not in present_stages:
            failures.append(f"required stage missing: {stage}")
    for tool in expectation.required_tools:
        if tool not in present_tools:
            failures.append(f"required tool missing: {tool}")
    for table in expectation.required_tables:
        if table not in present_tables:
            failures.append(f"required table missing: {table}")
    for stage in expectation.forbidden_stages:
        if stage in present_stages:
            failures.append(f"forbidden stage present: {stage}")
    for tool in expectation.forbidden_tools:
        if tool in present_tools:
            failures.append(f"forbidden tool present: {tool}")
    if expectation.required_sequence and not _is_subsequence(
        expectation.required_sequence, metrics.get("stage_sequence") or []
    ):
        failures.append("stage sequence does not contain: " + " > ".join(expectation.required_sequence))

    bounds = (
        ("llm_calls", expectation.max_llm_calls, "LLM calls"),
        ("tool_calls", expectation.max_tool_calls, "tool calls"),
        ("sql_attempts", expectation.max_sql_attempts, "SQL attempts"),
        ("code_steps", expectation.max_steps, "planning steps"),
        ("span_count", expectation.max_span_count, "spans"),
    )
    for key, limit, label in bounds:
        if limit is not None and _int(metrics.get(key), 0) > limit:
            failures.append(f"{label} {metrics.get(key)} exceeded max {limit}")

    observed_actions = _int(metrics.get("action_count"), 0)
    efficiency = None
    if expectation.expected_minimal_actions is not None:
        if observed_actions <= 0:
            efficiency = 1.0 if expectation.expected_minimal_actions == 0 else 0.0
        else:
            efficiency = round(min(1.0, expectation.expected_minimal_actions / observed_actions), 4)

    verdict = "FAIL" if failures else "PASS"
    reason = (
        "; ".join(failures[:6])
        if failures
        else f"route matched {len(expectation.required_stages)} required stage(s), "
        f"{len(expectation.required_tools)} tool(s), {len(expectation.required_tables)} table(s)"
    )
    return {
        "verdict": verdict,
        "reason": reason,
        "failures": failures,
        "expectation": expectation.to_dict(),
        "efficiency": efficiency,
    }


def _avg(values: list[float | int]) -> float:
    return round(sum(v for v in values if v is not None) / len(values), 3) if values else 0.0


def aggregate_trace_metrics(items: Iterable[dict[str, Any] | None]) -> dict[str, Any]:
    """Turn per-case metrics into run-level averages and totals."""
    metrics = [m for m in items if isinstance(m, dict)]
    available = [m for m in metrics if m.get("trace_available")]
    return {
        "cases": len(metrics),
        "traces_available": len(available),
        "trace_coverage": round(len(available) / len(metrics), 4) if metrics else 0.0,
        "span_count_total": sum(_int(m.get("span_count"), 0) for m in available),
        "avg_span_count": _avg([_int(m.get("span_count"), 0) for m in available]),
        "avg_duration_ms": _avg([_float(m.get("duration_ms"), 0.0) for m in available]),
        "avg_llm_calls": _avg([_int(m.get("llm_calls"), 0) for m in available]),
        "avg_tool_calls": _avg([_int(m.get("tool_calls"), 0) for m in available]),
        "avg_sql_attempts": _avg([_int(m.get("sql_attempts"), 0) for m in available]),
        "avg_planning_steps": _avg([_int(m.get("code_steps"), 0) for m in available]),
        "total_sql_retries": sum(_int(m.get("sql_retries"), 0) for m in available),
        "total_sql_validation_failures": sum(_int(m.get("sql_validation_failures"), 0) for m in available),
        "total_error_spans": sum(_int(m.get("error_spans"), 0) for m in available),
        "total_llm_tokens": sum(_int(m.get("llm_token_total"), 0) for m in available),
        "total_estimated_cost_usd": round(
            sum(_float(m.get("estimated_cost_usd"), 0.0) for m in available), 6
        ),
        "avg_path_efficiency": _avg(
            [_float(m.get("path_efficiency"), 0.0) for m in available if m.get("path_efficiency") is not None]
        ),
    }


def summarize_paths(paths: Iterable[dict[str, Any] | None]) -> dict[str, Any]:
    """Count path verdicts separately from answer verdicts."""
    items = [p for p in paths if isinstance(p, dict)]
    checked = [p for p in items if p.get("verdict") in {"PASS", "FAIL"}]
    inconclusive = [p for p in items if p.get("verdict") == "INCONCLUSIVE"]
    failures = [
        failure
        for p in checked
        if p.get("verdict") == "FAIL"
        for failure in (p.get("failures") or [])
    ]
    return {
        "path_expected": len(checked) + len(inconclusive),
        "path_checked": len(checked),
        "path_passed": sum(1 for p in checked if p.get("verdict") == "PASS"),
        "path_failed": sum(1 for p in checked if p.get("verdict") == "FAIL"),
        "path_inconclusive": len(inconclusive),
        "path_pass_rate": round(
            sum(1 for p in checked if p.get("verdict") == "PASS") / len(checked), 4
        )
        if checked
        else 0.0,
        "failure_kinds": dict(sorted(Counter(failures).items())),
    }
