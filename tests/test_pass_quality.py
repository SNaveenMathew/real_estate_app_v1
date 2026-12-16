"""The typed degraded status for validator-built grounded fallbacks and the report's PASS-quality count."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_eval  # noqa: E402
from agents import answer_status as st  # noqa: E402
from agents import response_validator as rv  # noqa: E402
from agents import tool_result  # noqa: E402
from eval.golden_set import GOLDEN_SET  # noqa: E402
from eval.scoring import ScoreResult, answer_quality, summarize_pass_quality  # noqa: E402


def _outlier_result() -> tool_result.ToolResult:
    rows = [{"median_sold": 340000}]
    evidence = {
        "tables_queried": ["sold_homes"],
        "columns": ["median_sold"],
        "rows": rows,
        "row_count": 1,
        "truncated": False,
        "applied_filters": [],
        "excluded_records": ["Non-arm's-length and <= $1,000 sales excluded by sold_homes filter."],
        "artifact_refs": [],
    }
    text = "[GENERATED SQL]\nSELECT ...\n[RESULT]\nmedian_sold\n340000"
    return tool_result.ToolResult(
        text, kind="data", status=st.OK, row_count=1, columns=["median_sold"], evidence=evidence
    )


def _validate(reply: str, res: tool_result.ToolResult, status_out: dict) -> str:
    return rv.validate_response(
        reply,
        [
            HumanMessage(content="Estimate price"),
            ToolMessage(content=str(res), tool_call_id="1", name="estimate_price_with_code"),
            AIMessage(content=reply),
        ],
        strict=True,
        tool_results=[("estimate_price_with_code", res)],
        status_out=status_out,
    )


def test_grounded_fallback_carries_a_typed_degraded_status():
    res = _outlier_result()
    status_out: dict = {}
    validated = _validate("The comparable sales are $340,000 and $1.", res, status_out)

    assert validated.startswith(st.GROUNDED_FALLBACK_PREFIX)
    assert status_out == {"answer_status": st.GROUNDED_FALLBACK}
    assert st.is_degraded(st.GROUNDED_FALLBACK)
    assert st.outcome(st.GROUNDED_FALLBACK)["category"] == "grounding"
    assert st.outcome(st.GROUNDED_FALLBACK)["ok"] is True
    assert st.from_validation(validated, status_out) == st.GROUNDED_FALLBACK
    assert st.from_validation(st.not_answered(st.SOLD_HOME_SCOPE, "scope"), status_out) == st.SOLD_HOME_SCOPE
    assert st.from_validation("plain answer", {}) is None


def test_a_grounded_reply_reports_no_degraded_status():
    res = _outlier_result()
    status_out: dict = {}
    reply = "The arm's-length median is $340,000 (the $1 non-arm's-length sale was excluded)."
    assert _validate(reply, res, status_out) == reply
    assert status_out == {}


def test_the_summary_generates_the_91_clean_3_degraded_count():
    """Mirror run 20261210c: 94 PASS, of which 3 are the validator's grounded fallback."""
    records = []
    for i in range(94):
        degraded = i < 3
        records.append(
            {
                "id": f"case_{i}",
                "verdict": "PASS",
                # That run recorded no typed code; the shared fallback marker still classifies it.
                "answer_status": None,
                "reply": f"{st.GROUNDED_FALLBACK_PREFIX}reason):\n| median_sold |\n|---|\n| 340,000 |"
                if degraded
                else "The median sale price was $340,000.",
            }
        )
    records += [{"id": f"fail_{i}", "verdict": "FAIL", "answer_status": None, "reply": "wrong"} for i in range(9)]

    summary = summarize_pass_quality(records)
    assert summary == {
        "pass_total": 94,
        "pass_clean": 91,
        "pass_degraded": 3,
        "degraded_ids": ["case_0", "case_1", "case_2"],
    }
    assert summary["pass_clean"] + summary["pass_degraded"] == summary["pass_total"]


def test_warnings_are_degraded_and_typed_refusals_are_clean():
    assert answer_quality("PASS", None, "answer\n\n---\n⚠️ **Validation warning:** ungrounded.") == "degraded"
    assert answer_quality("PASS", None, "answer\n\n*(Guardrail note: score out of range)*") == "degraded"
    assert answer_quality("PASS", st.RESULT_EMPTY, "The query returned no matching rows.") == "clean"
    assert answer_quality("FAIL", st.GROUNDED_FALLBACK, st.GROUNDED_FALLBACK_PREFIX) is None


def test_report_writes_the_generated_pass_quality(tmp_path, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "eval_reports_dir", tmp_path)
    examples = GOLDEN_SET[:2]
    results = [
        (
            examples[0],
            ScoreResult(
                examples[0].id,
                "PASS",
                "assert_equal",
                "rebuilt from tool rows",
                f"{st.GROUNDED_FALLBACK_PREFIX}reason):\n| median_sold |\n|---|\n| 340,000 |",
                extra={"answer_status": st.GROUNDED_FALLBACK},
            ),
        ),
        (examples[1], ScoreResult(examples[1].id, "FAIL", "assert_equal", "wrong", "wrong")),
    ]
    meta = {
        "command": "run_eval.py --ids unit",
        "ids": [ex.id for ex in examples],
        "count": 2,
        "golden_set_size": len(GOLDEN_SET),
        "complete_coverage": False,
        "judge_model": "independent-judge",
        "agent_model": "agent-under-test",
        "mock": False,
    }
    run_eval._write_report(results, mock=False, meta=meta)

    payload = json.loads(next(tmp_path.glob("report-*.json")).read_text(encoding="utf-8"))
    assert payload["pass_quality"] == {
        "pass_total": 1,
        "pass_clean": 0,
        "pass_degraded": 1,
        "degraded_ids": [examples[0].id],
    }
    assert payload["results"][0]["answer_quality"] == "degraded"
    assert payload["results"][1]["answer_quality"] is None

    markdown = next(tmp_path.glob("report-*.md")).read_text(encoding="utf-8")
    assert "**PASS quality:** 0 clean / 1 degraded (1 PASS)" in markdown
    assert f"**degraded PASS ids:** {examples[0].id}" in markdown
