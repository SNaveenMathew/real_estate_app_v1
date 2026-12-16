#!/usr/bin/env python3
"""Build a pass^k report from complete, judged evaluation runs.

The runner stores every run under ``eval/runs/<run-id>`` with its generations, report and per-case traces.
This script only reads those artifacts. It refuses a set of runs that did not use the same commit, worktree,
fixture and agent/judge models, or that is missing a result or a trace, so a stability number can never be
built from mismatched runs.

Usage:
    python scripts/passk_report.py --run-id RUN_A --run-id RUN_B --run-id RUN_C
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from eval.golden_set import GOLDEN_SET, GoldenExample  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _load_run(run_id: str, run_dir: Path) -> dict:
    report_path = run_dir / "report.json"
    manifest_path = run_dir / "manifest.json"
    generations_path = run_dir / "generations.jsonl"
    for path in (report_path, manifest_path, generations_path):
        if not path.exists():
            raise SystemExit(f"{run_id}: missing {path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    generations = [json.loads(line) for line in generations_path.read_text(encoding="utf-8").splitlines() if line]

    expected = [example.id for example in GOLDEN_SET]
    if report.get("phase") != "judge":
        raise SystemExit(f"{run_id}: phase is {report.get('phase')!r}, not 'judge'")
    if not report.get("complete_coverage"):
        raise SystemExit(f"{run_id}: partial run")
    if not report.get("fixture_content_sha256"):
        raise SystemExit(
            f"{run_id}: report has no fixture_content_sha256; rerun with a current run_eval.py so the fixture "
            "fingerprint is recorded"
        )
    if manifest.get("fixture_content_sha256") != report.get("fixture_content_sha256"):
        raise SystemExit(f"{run_id}: report and manifest record different fixture_content_sha256")
    results = {row["id"]: row for row in report.get("results") or []}
    if len(results) != len(report.get("results") or []):
        raise SystemExit(f"{run_id}: duplicate result ids")
    if set(results) != set(expected):
        raise SystemExit(f"{run_id}: result ids do not match the golden set")
    if len(generations) != len(expected):
        raise SystemExit(f"{run_id}: expected {len(expected)} generations, got {len(generations)}")
    if not report.get("judge_independent") or report.get("judge_model") == report.get("agent_model"):
        raise SystemExit(f"{run_id}: the judge is not recorded as independent")

    trace_rows = []
    missing, sha_mismatch = [], []
    for case_id in expected:
        row = results[case_id]
        trace_file = row.get("trace_file")
        if not trace_file or not Path(trace_file).exists():
            missing.append(case_id)
            continue
        path = Path(trace_file)
        digest = _sha256(path)
        if row.get("trace_sha256") and digest != row["trace_sha256"]:
            sha_mismatch.append(case_id)
        try:
            trace_payload = json.loads(path.read_text(encoding="utf-8"))
            spans = int(trace_payload.get("span_count") or 0)
        except Exception:  # best-effort: an unreadable trace counts as zero spans
            spans = 0
        trace_rows.append({"id": case_id, "sha256": digest, "spans": spans})
    if missing or sha_mismatch:
        raise SystemExit(f"{run_id}: trace check failed; missing={missing[:5]} sha_mismatch={sha_mismatch[:5]}")

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "report": report,
        "manifest": manifest,
        "results": results,
        "trace_rows": trace_rows,
        "hashes": {
            "report.json": _sha256(report_path),
            "manifest.json": _sha256(manifest_path),
            "generations.jsonl": _sha256(generations_path),
        },
    }


def _summarize_tag(tag: str, ids: list[str], by_case: dict) -> dict:
    trials = [verdict for case_id in ids for verdict in by_case[case_id]["verdicts"]]
    return {
        "tag": tag,
        "cases": len(ids),
        "pass_all_k": sum(1 for case_id in ids if by_case[case_id]["pass_all_k"]),
        "pass_at_k": sum(1 for case_id in ids if by_case[case_id]["pass_at_k"]),
        "trial_passes": sum(1 for verdict in trials if verdict == "PASS"),
        "trial_total": len(trials),
    }


def _rate(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "n/a"


def build(run_ids: list[str]) -> dict:
    expected: list[GoldenExample] = list(GOLDEN_SET)
    runs = [_load_run(run_id, settings.eval_runs_dir / run_id) for run_id in run_ids]
    if len(runs) < 2:
        raise SystemExit("at least two runs are required for a pass^k report")

    identity_keys = ("git_sha", "worktree_sha256", "fixture_content_sha256", "agent_model", "judge_model")
    for key in identity_keys:
        values = {run["report"].get(key) for run in runs}
        if len(values) != 1:
            raise SystemExit(f"runs disagree on {key}: {sorted(map(str, values))}")

    k = len(runs)
    by_case: dict[str, dict] = {}
    for example in expected:
        rows = [run["results"][example.id] for run in runs]
        verdicts = [row["verdict"] for row in rows]
        reply_hashes = [hashlib.sha256((row.get("reply") or "").encode()).hexdigest() for row in rows]
        artifact_hashes = [_canonical(row.get("artifacts") or []) for row in rows]
        by_case[example.id] = {
            "id": example.id,
            "tags": list(example.tags),
            "verdicts": verdicts,
            "passes": sum(1 for verdict in verdicts if verdict == "PASS"),
            "pass_all_k": all(verdict == "PASS" for verdict in verdicts),
            "pass_at_k": any(verdict == "PASS" for verdict in verdicts),
            "replies_identical": len(set(reply_hashes)) == 1,
            "artifacts_identical": len(set(artifact_hashes)) == 1,
            "reply_sha256": reply_hashes,
            "reasons": [row.get("reason") for row in rows],
        }

    cases = [by_case[example.id] for example in expected]
    mixed = [case for case in cases if 0 < case["passes"] < k]
    judge_mixed_identical = [
        case["id"]
        for case in mixed
        if case["replies_identical"]
        and any(str(run["results"][case["id"]].get("method", "")).startswith("llm_judge") for run in runs)
    ]
    failed_all = [case["id"] for case in cases if case["passes"] == 0]

    tags = sorted({tag for example in expected for tag in example.tags})
    tag_rows = [_summarize_tag(tag, [ex.id for ex in expected if tag in ex.tags], by_case) for tag in tags]

    per_run = []
    for run in runs:
        counts = Counter(row["verdict"] for row in run["results"].values())
        per_run.append(
            {
                "run_id": run["run_id"],
                "timestamp": run["manifest"].get("timestamp"),
                "pass": counts.get("PASS", 0),
                "fail": counts.get("FAIL", 0),
                "error": counts.get("ERROR", 0),
                "inconclusive": counts.get("INCONCLUSIVE", 0),
                "traces": len(run["trace_rows"]),
                "zero_span_traces": sum(1 for row in run["trace_rows"] if row["spans"] == 0),
                "hashes": run["hashes"],
            }
        )

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "definition": {
            "k": k,
            "pass_all_k": "a case passes only when every run passes it (strict pass^k)",
            "pass_at_k": "a case passes when at least one run passes it",
            "tag_reduction": "share of cases carrying the tag that pass every run; tags overlap",
        },
        "scope": {
            "cases": len(expected),
            "trials": len(expected) * k,
            "git_sha": runs[0]["report"].get("git_sha"),
            "worktree_sha256": runs[0]["report"].get("worktree_sha256"),
            "fixture_sha256": runs[0]["report"].get("fixture_sha256"),
            "fixture_content_sha256": runs[0]["report"].get("fixture_content_sha256"),
            "agent_model": runs[0]["report"].get("agent_model"),
            "judge_model": runs[0]["report"].get("judge_model"),
            "judge_samples": runs[0]["report"].get("judge_samples"),
        },
        "summary": {
            "pass_all_k": sum(1 for case in cases if case["pass_all_k"]),
            "pass_at_k": sum(1 for case in cases if case["pass_at_k"]),
            "trial_passes": sum(case["passes"] for case in cases),
            "trial_total": len(expected) * k,
            "passes_distribution": {str(i): sum(1 for case in cases if case["passes"] == i) for i in range(k, -1, -1)},
            "mixed": len(mixed),
            "judge_flips_on_identical_replies": judge_mixed_identical,
            "failed_all": failed_all,
        },
        "runs": per_run,
        "tags": tag_rows,
        "cases": cases,
    }


def render_md(result: dict) -> str:
    s = result["summary"]
    scope = result["scope"]
    k = result["definition"]["k"]
    lines = [
        f"# {scope['cases']}-case evaluation — {k}-run pass^{k}",
        "",
        f"Generated: {result['generated_at']}",
        "",
        f"**pass^{k}: {s['pass_all_k']}/{scope['cases']} ({_rate(s['pass_all_k'], scope['cases'])})** · "
        f"pass@{k}: {s['pass_at_k']}/{scope['cases']} ({_rate(s['pass_at_k'], scope['cases'])}) · "
        f"trial pass rate: {s['trial_passes']}/{s['trial_total']} ({_rate(s['trial_passes'], s['trial_total'])})",
        "",
        f"- Commit: `{scope['git_sha']}` · worktree: `{(scope['worktree_sha256'] or 'unknown')[:16]}`",
        f"- Agent: `{scope['agent_model']}`",
        f"- Judge: `{scope['judge_model']}` (independent, {scope['judge_samples']} sample(s))",
        f"- Fixture content SHA-256: `{scope['fixture_content_sha256']}` (data tables only)",
        f"- Fixture file bytes at run A start: `{str(scope.get('fixture_sha256'))[:16]}…` (B and C skipped the rebuild; DuckDB rewrites the file, so byte hashes differ)",
        "",
        "`pass^k` is strict: a case counts only when every run passes it. `pass@k` counts a case when at "
        "least one run passes. Tag rates use the strict rule over every case that carries the tag; tags overlap.",
        "",
        "## Runs",
        "",
        "| Run | PASS | FAIL | ERROR | INCONCLUSIVE | Traces | Zero-span |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in result["runs"]:
        lines.append(
            f"| `{run['run_id']}` | {run['pass']} | {run['fail']} | {run['error']} | "
            f"{run['inconclusive']} | {run['traces']} | {run['zero_span_traces']} |"
        )
    lines += [
        "",
        f"## pass^{k} by tag",
        "",
        f"| Tag | Cases | pass^{k} | pass@{k} | Trial pass |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag in result["tags"]:
        lines.append(
            f"| `{tag['tag']}` | {tag['cases']} | {tag['pass_all_k']} "
            f"({_rate(tag['pass_all_k'], tag['cases'])}) | {tag['pass_at_k']} | "
            f"{tag['trial_passes']}/{tag['trial_total']} |"
        )
    lines += [
        "",
        "## Verdict stability",
        "",
        f"- {k}/{k} PASS: {s['passes_distribution'][str(k)]}",
        f"- mixed: {s['mixed']}",
        f"- 0/{k} PASS: {len(s['failed_all'])}",
        f"- judge flips on byte-identical replies: {len(s['judge_flips_on_identical_replies'])}",
    ]
    if s["judge_flips_on_identical_replies"]:
        lines.append(f"  - {', '.join(s['judge_flips_on_identical_replies'])}")
    lines += [
        "",
        f"## Per-case result",
        "",
        f"| Case | Tags | Verdicts | pass^{k} |",
        "|---|---|---|---|",
    ]
    for case in result["cases"]:
        lines.append(
            f"| `{case['id']}` | {', '.join(case['tags'])} | {' / '.join(case['verdicts'])} | "
            f"{'PASS' if case['pass_all_k'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- Agent calls use temperature 0.0: these runs measure run-to-run stability, not sampling variance.",
        "- One agent model and one quantisation; the numbers do not generalise to other models.",
        "- Local inference only: a $0.00 cost means no hosted rate is configured, not that inference was free.",
        "- Fixture identity is a content fingerprint over data tables, not the DuckDB file byte hash: the app keeps its "
        "prompt/SQL caches in the same file and DuckDB rewrites it on every checkpoint.",
        "- The free-text judge is a small local model. A flip on an unchanged reply is a judge limit, not an "
        "answer regression; such cases are listed above and stay open.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", required=True, help="a judged run id; repeat for each run")
    parser.add_argument("--out-prefix", default=None, help="output path prefix (default: eval/reports/passk-<ids>)")
    args = parser.parse_args()

    result = build(args.run_id)
    prefix = (
        Path(args.out_prefix) if args.out_prefix else settings.eval_reports_dir / ("passk-" + "-".join(args.run_id))
    )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_md(result), encoding="utf-8")
    s = result["summary"]
    k = result["definition"]["k"]
    print(
        f"pass^{k} {s['pass_all_k']}/{result['scope']['cases']} · pass@{k} {s['pass_at_k']} · "
        f"trials {s['trial_passes']}/{s['trial_total']} · mixed {s['mixed']}"
    )
    print(f"judge flips on identical replies: {s['judge_flips_on_identical_replies'] or 'none'}")
    print(f"wrote {json_path}\nwrote {md_path}")


if __name__ == "__main__":
    main()
