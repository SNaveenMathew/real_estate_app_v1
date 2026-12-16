"""The pass^k report builder refuses mismatched or incomplete judged runs and reports stable metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import run_eval
from config import settings
from eval.golden_set import GOLDEN_SET, get_example
from eval.scoring import ScoreResult
from scripts import passk_report


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_run(
    root: Path,
    run_id: str,
    examples,
    *,
    fixture_content: str = "content-sha",
    report_content: str | None = None,
    manifest_content: str | None = None,
) -> None:
    run_dir = root / run_id
    traces = run_dir / "traces"
    traces.mkdir(parents=True)
    results = []
    for example in examples:
        trace = traces / f"{example.id}.json"
        trace.write_text(json.dumps({"span_count": 2}), encoding="utf-8")
        results.append(
            {
                "id": example.id,
                "verdict": "PASS",
                "method": "assert_equal",
                "reason": "ok",
                "reply": "answer",
                "artifacts": [],
                "trace_file": str(trace),
                "trace_sha256": _sha(trace),
            }
        )
    report = {
        "phase": "judge",
        "complete_coverage": True,
        "fixture_content_sha256": fixture_content if report_content is None else report_content,
        "judge_independent": True,
        "agent_model": "agent-model",
        "judge_model": "judge-model",
        "judge_samples": 2,
        "git_sha": "deadbeef",
        "worktree_sha256": "worktree-sha",
        "fixture_sha256": "byte-sha",
        "results": results,
    }
    manifest = {
        "fixture_content_sha256": fixture_content if manifest_content is None else manifest_content,
        "agent_model": "agent-model",
        "judge_model": "judge-model",
        "timestamp": "20261214-000000",
    }
    lines = [json.dumps({"id": example.id}) for example in examples]
    (run_dir / "generations.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_build_passk_report_from_complete_judged_runs(tmp_path, monkeypatch):
    examples = list(GOLDEN_SET[:2])
    monkeypatch.setattr(passk_report, "GOLDEN_SET", examples)
    runs = tmp_path / "runs"
    monkeypatch.setattr(settings, "eval_runs_dir", runs)
    _write_run(runs, "run-a", examples)
    _write_run(runs, "run-b", examples)

    result = passk_report.build(["run-a", "run-b"])

    assert result["scope"]["cases"] == 2
    assert result["scope"]["fixture_content_sha256"] == "content-sha"
    assert result["summary"]["pass_all_k"] == 2
    assert result["summary"]["failed_all"] == []
    assert [run["traces"] for run in result["runs"]] == [2, 2]
    markdown = passk_report.render_md(result)
    assert "Fixture content SHA-256: `content-sha`" in markdown
    assert "pass^2: 2/2" in markdown


def test_build_refuses_runs_with_different_fixture_content(tmp_path, monkeypatch):
    examples = list(GOLDEN_SET[:1])
    monkeypatch.setattr(passk_report, "GOLDEN_SET", examples)
    runs = tmp_path / "runs"
    monkeypatch.setattr(settings, "eval_runs_dir", runs)
    _write_run(runs, "run-a", examples)
    _write_run(runs, "run-b", examples, fixture_content="other-content")

    with pytest.raises(SystemExit, match="fixture_content_sha256"):
        passk_report.build(["run-a", "run-b"])


def test_missing_fixture_fingerprint_does_not_name_a_scratch_script(tmp_path, monkeypatch):
    examples = list(GOLDEN_SET[:1])
    monkeypatch.setattr(passk_report, "GOLDEN_SET", examples)
    runs = tmp_path / "runs"
    monkeypatch.setattr(settings, "eval_runs_dir", runs)
    _write_run(runs, "run-a", examples, report_content="")

    with pytest.raises(SystemExit) as excinfo:
        passk_report.build(["run-a", "run-b"])

    message = str(excinfo.value)
    assert "fixture_content_sha256" in message and "temp_data" not in message


def test_report_and_manifest_fingerprint_must_agree(tmp_path, monkeypatch):
    examples = list(GOLDEN_SET[:1])
    monkeypatch.setattr(passk_report, "GOLDEN_SET", examples)
    runs = tmp_path / "runs"
    monkeypatch.setattr(settings, "eval_runs_dir", runs)
    _write_run(runs, "run-a", examples, manifest_content="different-content")

    with pytest.raises(SystemExit, match="report and manifest"):
        passk_report.build(["run-a", "run-b"])


def test_multi_trial_tags_count_strict_pass_all_k():
    example = get_example("tradeoff_pittsburgh_vs_miami")
    records = {
        example.id: [
            ScoreResult(example.id, "PASS", "assert_equal", "ok", "reply"),
            ScoreResult(example.id, "FAIL", "assert_equal", "no", "reply"),
        ]
    }
    rows = run_eval._multi_trial_tags([example], records)
    assert set(rows) == set(example.tags)
    for row in rows.values():
        assert row == {"cases": 1, "pass_all_k": 0, "pass_at_1": 1, "trial_passes": 1, "trial_total": 2}
