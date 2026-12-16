#!/usr/bin/env python3
"""
run_eval.py — agent evaluation pipeline.

Runs every example in eval/golden_set.py against the REAL agents
(agents/general_agent.py, agents/house_agent.py) on a dedicated evaluation
database (eval/fixtures.py), scores each one, and writes a report.

Supports both one-shot (`--phase all`, default) and separated two-pass runs so
the agent server and independent judge never compete for 16 GB VRAM:
    python run_eval.py --phase generate --run-id gemma-20261125
    python run_eval.py --phase judge    --run-id gemma-20261125
"""

import argparse
import atexit
import hashlib
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Windows consoles default to cp1252, which cannot encode the \u2713/\u2717 status glyphs printed per case.
# Reconfiguring is harmless on UTF-8 terminals (Linux CI included) and keeps a local run from aborting.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from config import settings
from eval.fixtures import build_fixture, fixture_content_fingerprint
from eval.golden_set import GOLDEN_SET, GoldenExample, get_example
from eval.holistic_set import get_case as get_holistic_case, suite_summary
from eval.scoring import ScoreResult, answer_quality, score_structured, summarize_pass_quality
from eval.judge import LLMJudge, MockJudge
from eval.trace_metrics import aggregate_trace_metrics, analyze_trace_file, evaluate_path, summarize_paths


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).parent),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _worktree_state() -> dict:
    """HEAD alone cannot identify an uncommitted tree. Hash the runtime code paths so runs can prove they match.

    Documentation and report edits do not change an answer, so they are excluded; an edit under ``agents``, ``db``,
    ``services``, ``eval`` or a runtime module does change the digest.
    """
    paths = [
        "agents",
        "db",
        "services",
        "eval",
        "scripts",
        "config.py",
        "main.py",
        "observability.py",
        "run_eval.py",
        "requirements.txt",
        "uv.lock",
    ]
    try:
        root = str(Path(__file__).parent)
        diff = subprocess.check_output(["git", "diff", "HEAD", "--", *paths], cwd=root, stderr=subprocess.DEVNULL)
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--", *paths], cwd=root, stderr=subprocess.DEVNULL
        )
        digest = hashlib.sha256(diff + b"\n" + status).hexdigest()
        return {"worktree_sha256": digest, "dirty": bool(status.strip())}
    except Exception:  # best-effort: a missing git binary must not stop an evaluation
        return {"worktree_sha256": "unknown", "dirty": None}


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable_artifacts(artifacts) -> list[dict]:
    if not artifacts:
        return []
    try:
        raw = json.loads(json.dumps(list(artifacts), default=str))
        return raw if isinstance(raw, list) else []
    except Exception:
        return []


def _judge_with_artifacts(judge, example: GoldenExample, reply: str, artifacts: list[dict]) -> ScoreResult:
    try:
        return judge.judge(example, reply, artifacts=artifacts)
    except TypeError:
        return judge.judge(example, reply)


def _export_example_trace(
    ex: GoldenExample,
    *,
    trace_id: str | None,
    trace_url: str | None,
    traces_dir: Path,
    metadata: dict,
) -> tuple[str | None, str | None, int, str | None]:
    """Export one trace into the run-scoped immutable directory and return (path, sha256, span_count, error)."""
    trace_path = traces_dir / f"{ex.id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if trace_id:
            from observability import export_trace

            payload = export_trace(
                trace_id,
                trace_path,
                metadata={**metadata, "trace_url": trace_url},
            )
            span_count = int(payload.get("span_count", 0))
        else:
            payload = {
                "trace_id": None,
                "span_count": 0,
                "metadata": {
                    **metadata,
                    "note": "No OpenTelemetry trace was emitted by this agent path.",
                },
                "spans": [],
            }
            trace_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            span_count = 0
        return str(trace_path), _sha256_file(trace_path), span_count, None
    except Exception as exc:
        return None, None, 0, str(exc)


def _generation_trace_analysis(example: GoldenExample, gen: dict) -> dict:
    """Attach trace metrics and the case's path verdict to one generation record.

    Reuses metrics already captured by ``generate_example`` and otherwise
    re-analyzes the saved trace, which is what makes ``--phase judge`` able to
    add path evidence to a run generated earlier.
    """
    case = get_holistic_case(example.id)
    metrics = gen.get("trace_metrics")
    if not isinstance(metrics, dict) or "trace_available" not in metrics:
        metrics = analyze_trace_file(gen.get("trace_file"))
    path = evaluate_path(metrics, case.path)
    metrics["path_efficiency"] = path.get("efficiency")
    return {
        "trace_metrics": metrics,
        "path": path,
        "evaluator": case.evaluator,
        "capability": case.capability,
        "behaviors": list(case.behaviors),
    }


def generate_example(example: GoldenExample, mock: bool, *, traces_dir: Path | None = None) -> dict:
    """Execute one golden example through the real (or mock) agent and capture reply, artifacts, usage, and trace."""
    t0 = time.time()
    trace_id = None
    trace_url = None
    metadata: dict = {}
    artifacts: list[dict] = []
    asked = 0
    scripted_used = 0
    ended_with_question = False
    reply = ""
    gen_error: str | None = None
    gen_traceback: str | None = None

    if not mock:
        try:
            from observability import clear_local_trace_capture, initialize_observability

            initialize_observability()
            clear_local_trace_capture()
        except Exception:
            pass

    if mock:
        from eval.mock_agent import mock_reply

        try:
            reply = mock_reply(example)
        except Exception as e:
            gen_error = f"mock agent failed: {e}"
            gen_traceback = traceback.format_exc()
    else:
        try:
            if example.agent == "general":
                from agents.general_agent import run_general_chat

                # A turn may legitimately end in a QUESTION (agents/clarification.py). If the example scripts the
                # user's reply, continue the conversation with it; otherwise the question is the result and is rated
                # as such. Each scripted reply is self-contained on purpose - planning is single-turn by design.
                pending = list(example.clarifications)
                turns = list(example.history)
                question = example.question
                while True:
                    reply, _, turn_artifacts, metadata = run_general_chat(
                        question, history=turns, include_metadata=True
                    ) or ("", [], [], {})
                    metadata = metadata or {}
                    artifacts = _jsonable_artifacts(turn_artifacts)
                    trace_id = metadata.get("trace_id") or trace_id
                    trace_url = metadata.get("trace_url") or trace_url
                    ended_with_question = bool(metadata.get("clarification"))
                    if not ended_with_question:
                        break
                    asked += 1
                    if not pending:
                        break
                    turns = turns + [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": reply},
                    ]
                    question = pending.pop(0)
                    scripted_used += 1
            else:
                from agents.house_agent import run_house_chat

                out = run_house_chat(
                    example.house_id,
                    example.question,
                    history=list(example.history),
                    include_metadata=True,
                )
                if len(out) == 4:
                    reply, _, turn_artifacts, metadata = out
                else:
                    reply, _, turn_artifacts = out
                    metadata = {}
                metadata = metadata or {}
                artifacts = _jsonable_artifacts(turn_artifacts)
                trace_id = metadata.get("trace_id")
                trace_url = metadata.get("trace_url")
                if not trace_id:
                    try:
                        from observability import latest_local_trace_id

                        trace_id = latest_local_trace_id()
                    except Exception:
                        trace_id = None
        except Exception as e:
            gen_error = f"agent call failed: {e}"
            gen_traceback = traceback.format_exc()
            try:
                from observability import latest_local_trace_id

                trace_id = latest_local_trace_id()
            except Exception:
                pass

    dt = time.time() - t0
    trace_file = None
    trace_sha256 = None
    span_count = 0
    trace_export_error = None
    if not mock and traces_dir is not None:
        trace_file, trace_sha256, span_count, trace_export_error = _export_example_trace(
            example,
            trace_id=trace_id,
            trace_url=trace_url,
            traces_dir=traces_dir,
            metadata={
                "eval_id": example.id,
                "agent": example.agent,
                "answer_type": example.answer_type,
                "tags": list(example.tags),
                "question": example.question,
                "reply": reply,
                "answer_status": metadata.get("answer_status"),
            },
        )

    analysis = _generation_trace_analysis(example, {"trace_file": trace_file})
    return {
        "id": example.id,
        "agent": example.agent,
        "answer_type": example.answer_type,
        "evaluator": analysis["evaluator"],
        "capability": analysis["capability"],
        "behaviors": analysis["behaviors"],
        "trace_metrics": analysis["trace_metrics"],
        "path": analysis["path"],
        "tags": list(example.tags),
        "question": example.question,
        "reply": reply,
        "artifacts": artifacts,
        "clarification_rounds": scripted_used,
        "assisted": scripted_used > 0,
        "asked": asked,
        "ended_with_question": ended_with_question,
        "answer_status": metadata.get("answer_status"),
        "token_usage": metadata.get("token_usage") or {},
        "latency_s": round(dt, 3),
        "trace_id": trace_id,
        "trace_url": trace_url,
        "trace_file": trace_file,
        "trace_sha256": trace_sha256,
        "span_count": span_count,
        "trace_export_error": trace_export_error,
        "error": gen_error,
        "traceback": gen_traceback,
    }


def score_generation(example: GoldenExample, gen: dict, judge) -> ScoreResult:
    """Grade a single captured generation record with either assert_equal or the JudgeBackend."""
    reply = str(gen.get("reply") or "")
    asked = int(gen.get("asked") or 0)
    ended_with_question = bool(gen.get("ended_with_question"))
    scripted_used = int(gen.get("clarification_rounds") or 0)
    artifacts = list(gen.get("artifacts") or [])

    if gen.get("error"):
        result = ScoreResult(
            example.id,
            "ERROR",
            "n/a",
            str(gen["error"]),
            reply,
            extra={"traceback": gen.get("traceback")},
        )
    elif example.expect_clarification and not asked:
        result = ScoreResult(
            example.id,
            "FAIL",
            "assert_equal",
            "answered without asking for the missing measure, which this example expects to be asked",
            reply,
        )
    elif ended_with_question and example.judge_clarification:
        # The question itself is the answer under this case's rubric (for example a scope refusal that asks which
        # geography). Grade it; auto-passing would accept any question, and failing on mechanics would reject the
        # exact behaviour the rubric allows.
        result = _judge_with_artifacts(judge, example, reply, artifacts)
    elif ended_with_question and not example.expect_clarification:
        result = ScoreResult(
            example.id,
            "FAIL",
            "assert_equal",
            "asked a clarifying question and no user reply was scripted for this example",
            reply,
        )
    elif example.answer_type == "structured":
        result = score_structured(example, reply)
    else:
        result = _judge_with_artifacts(judge, example, reply, artifacts)

    if (
        ended_with_question
        and example.expect_clarification
        and not example.judge_clarification
        and not scripted_used
        and not gen.get("error")
    ):
        result = ScoreResult(example.id, "PASS", "assert_equal", "asked the expected clarifying question", reply)

    analysis = _generation_trace_analysis(example, gen)
    result.extra.update(
        {
            "clarification_rounds": scripted_used,
            "assisted": bool(gen.get("assisted")),
            "asked": asked,
            "artifacts": artifacts,
            "answer_status": gen.get("answer_status"),
            "token_usage": gen.get("token_usage") or {},
            "latency_s": gen.get("latency_s", 0.0),
            "trace_metrics": analysis["trace_metrics"],
            "path": analysis["path"],
            "evaluator": analysis["evaluator"],
            "capability": analysis["capability"],
            "behaviors": analysis["behaviors"],
        }
    )
    for k in ("trace_id", "trace_url", "trace_file", "trace_sha256", "trace_export_error"):
        if gen.get(k) is not None:
            result.extra[k] = gen[k]
    return result


def run_example(example: GoldenExample, judge, mock: bool, *, traces_dir: Path | None = None):
    """Run and grade one golden example synchronously."""
    gen = generate_example(example, mock, traces_dir=traces_dir)
    return score_generation(example, gen, judge)


def _filter_examples(args) -> list[GoldenExample]:
    examples = list(GOLDEN_SET)
    if args.ids:
        wanted = set(args.ids.split(","))
        examples = [e for e in examples if e.id in wanted]
    if args.tags:
        wanted_tags = set(args.tags.split(","))
        examples = [e for e in examples if wanted_tags & set(e.tags)]
    if args.skip_house_agent:
        examples = [e for e in examples if e.agent != "house"]
    if args.house_agent_only:
        examples = [e for e in examples if e.agent == "house"]
    return examples


def _slug(text: str, *, limit: int = 60) -> str:
    """Filesystem-safe slug: ``DuoNeural/Gemma-4-26B:Q3_K_M`` -> ``duoneural-gemma-4-26b-q3-k-m``."""
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:limit].rstrip("-") or "model"


def _default_run_id(model: str) -> str:
    """Model-scoped run id, so a GLM or Qwen round can never overwrite this run's artifacts."""
    return f"{_slug(model)}-{time.strftime('%Y%m%d-%H%M%S')}"


def _resolve_run_dir(run_id: str, run_dir_arg: str | None) -> Path:
    if run_dir_arg:
        return Path(run_dir_arg)
    return settings.eval_runs_dir / run_id


def _clear_caches() -> None:
    """Empty the persistent prompt/semantic/SQL caches and the in-process proposal cache."""
    from agents import semantic_fallback

    semantic_fallback.reset_cache()
    from services import cache as result_cache

    try:
        before = result_cache.stats()
        outcome = result_cache.invalidate()
        after = result_cache.stats()
    except Exception as exc:  # a missing cache table must not stop an evaluation
        print(f"warning: could not clear the result cache: {exc}", file=sys.stderr)
        return
    if not outcome.get("ok"):
        print(f"warning: could not clear the result cache: {outcome.get('error')}", file=sys.stderr)
        return
    print(
        "Cleared caches: "
        f"{before.get('total_entries', 0)} -> {after.get('total_entries', 0)} entries "
        f"(prompt={before.get('prompt', {}).get('entries', 0)}, "
        f"semantic={before.get('semantic', {}).get('entries', 0)}, "
        f"sql={before.get('sql', {}).get('entries', 0)})"
    )


def _aggregate_token_usage(items: list[dict]) -> dict:
    prompt_rate = float(getattr(settings, "llm_prompt_cost_per_1m_usd", 0.0) or 0.0)
    completion_rate = float(getattr(settings, "llm_completion_cost_per_1m_usd", 0.0) or 0.0)
    totals = {
        "llm_calls": 0,
        "cache_hits": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "llm_latency_seconds": 0.0,
        "estimated_cost_usd": 0.0,
        # A $0.00 total is not a measurement of free inference: it means no hosted rate is configured. The report
        # says which one it is, so the cost column cannot be read as a price.
        "cost_basis": "configured_rates" if (prompt_rate or completion_rate) else "local_inference",
        "prompt_rate_per_1m_usd": prompt_rate,
        "completion_rate_per_1m_usd": completion_rate,
    }
    for item in items:
        usage = item.get("token_usage") or {}
        for k in ("llm_calls", "cache_hits", "prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
            totals[k] += int(usage.get(k) or 0)
        totals["llm_latency_seconds"] += float(usage.get("llm_latency_seconds") or 0.0)
        totals["estimated_cost_usd"] += float(usage.get("estimated_cost_usd") or 0.0)
    totals["llm_latency_seconds"] = round(totals["llm_latency_seconds"], 4)
    totals["estimated_cost_usd"] = round(totals["estimated_cost_usd"], 6)
    return totals


def _write_manifest(
    run_dir: Path,
    meta: dict,
    generations: list[dict],
    results: list[tuple[GoldenExample, ScoreResult]] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    result_by_id = {ex.id: r for ex, r in (results or [])}
    entries: dict[str, dict] = {}
    trace_items: list[dict | None] = []
    path_items: list[dict | None] = []
    for g in generations:
        ex_id = g["id"]
        res = result_by_id.get(ex_id)
        trace_items.append((res.extra.get("trace_metrics") if res is not None else g.get("trace_metrics")))
        path_items.append((res.extra.get("path") if res is not None else g.get("path")))
        entry = {
            "agent": g.get("agent"),
            "answer_type": g.get("answer_type"),
            "evaluator": g.get("evaluator"),
            "capability": g.get("capability"),
            "behaviors": g.get("behaviors") or [],
            "answer_status": g.get("answer_status"),
            "latency_s": g.get("latency_s", 0.0),
            "trace_id": g.get("trace_id"),
            "trace_file": g.get("trace_file"),
            "trace_sha256": g.get("trace_sha256"),
            "span_count": g.get("span_count", 0),
            "token_usage": g.get("token_usage") or {},
            "trace_metrics": g.get("trace_metrics"),
            "path": g.get("path"),
        }
        if res is not None:
            entry["verdict"] = res.verdict
            entry["method"] = res.method
            entry["reason"] = res.reason
            for key in ("evaluator", "capability", "behaviors", "trace_metrics", "path"):
                if res.extra.get(key) is not None:
                    entry[key] = res.extra[key]
        entries[ex_id] = entry

    manifest = {
        "run_id": meta.get("run_id"),
        "phase": meta.get("phase"),
        "git_sha": meta.get("git_sha") or _git_sha(),
        "timestamp": meta.get("timestamp") or time.strftime("%Y%m%d-%H%M%S"),
        "command": meta.get("command", ""),
        "agent_model": meta.get("agent_model"),
        "judge_model": meta.get("judge_model"),
        "judge_independent": meta.get("judge_independent"),
        "fixture_path": meta.get("fixture_path"),
        "fixture_sha256": meta.get("fixture_sha256"),
        "fixture_content_sha256": meta.get("fixture_content_sha256"),
        "worktree_sha256": meta.get("worktree_sha256"),
        "dirty": meta.get("dirty"),
        "judge_samples": meta.get("judge_samples"),
        "mock": bool(meta.get("mock", False)),
        "repeat": meta.get("repeat", 1),
        "complete_coverage": meta.get("complete_coverage"),
        "holistic_suite": meta.get("holistic_suite"),
        "token_usage_totals": _aggregate_token_usage(generations),
        "trace_metrics_totals": aggregate_trace_metrics(trace_items),
        "path_metrics": summarize_paths(path_items),
        "entries": entries,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _write_generations(run_dir: Path, generations: list[dict]) -> Path:
    """Write generations atomically, so a killed process cannot leave a truncated file behind."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "generations.jsonl"
    lines = [json.dumps(g, ensure_ascii=False, default=str) for g in generations]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp.replace(path)
    return path


def _resume_identity(meta: dict) -> dict:
    """The facts that must match before an earlier generation file can be reused."""
    return {
        "agent_model": meta.get("agent_model"),
        "judge_samples": meta.get("judge_samples"),
        "fixture_content_sha256": meta.get("fixture_content_sha256"),
        "worktree_sha256": meta.get("worktree_sha256"),
        "mock": meta.get("mock"),
    }


def _load_resumable_generations(run_dir: Path, meta: dict, examples: list[GoldenExample], repeat: int) -> list[dict]:
    """Generations from an interrupted run of the SAME tree and fixture that may be reused.

    A killed long run used to lose every completed case.  Each generation is now written to
    ``generations.jsonl`` as soon as its trace exists, so a restart can skip the cases already done.
    Reuse is refused when the model, judge sample count, fixture, tree or mock mode changed, and a
    case that recorded a generation error is retried rather than reused.
    """
    if repeat > 1:
        return []
    gen_path = run_dir / "generations.jsonl"
    manifest_path = run_dir / "manifest.json"
    if not gen_path.exists() or not manifest_path.exists():
        return []
    try:
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous = [json.loads(line) for line in gen_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return []
    if _resume_identity(prior) != _resume_identity(meta):
        print(
            "warning: previous generations in this run directory do not match this tree/fixture/model; not reusing them."
        )
        return []
    wanted = {ex.id for ex in examples}
    reusable = [g for g in previous if g.get("id") in wanted and not g.get("error")]
    done = {g["id"] for g in reusable}
    return [g for g in previous if g.get("id") in done]


def _load_generations(run_dir: Path) -> tuple[list[dict], dict]:
    gen_path = run_dir / "generations.jsonl"
    if not gen_path.exists():
        raise FileNotFoundError(f"No generations.jsonl found in run directory: {run_dir}")
    generations = [json.loads(line) for line in gen_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return generations, manifest


def main():
    parser = argparse.ArgumentParser(description="Run the agent evaluation pipeline")
    parser.add_argument("--ids", help="comma-separated example ids to run (default: all)")
    parser.add_argument("--tags", help="comma-separated tags to filter by (default: all)")
    parser.add_argument(
        "--skip-fixture-build", action="store_true", help="reuse an already-built fixture DB instead of rebuilding it"
    )
    parser.add_argument("--list", action="store_true", help="list matching examples and exit")
    parser.add_argument(
        "--skip-house-agent",
        action="store_true",
        help="skip examples assigned to the house agent; evaluate General Chat only",
    )
    parser.add_argument(
        "--house-agent-only",
        "--only-house-agent",
        dest="house_agent_only",
        action="store_true",
        help="run only examples assigned to the house agent",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="smoke-test the harness with a scripted stub reply and a "
        "keyword-based judge — no model server required. "
        "NOT a real evaluation of the agent.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="permit a filtered run to exit 0 even though it skipped examples. "
        "Without this, any subset is reported as partial and exits 2.",
    )
    parser.add_argument(
        "--allow-self-judge",
        action="store_true",
        help="allow the model under test to judge its own answers. Off by default: a run where the "
        "judge is the agent's weights is not independent evidence.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="score the known-verdict calibration answers (eval/calibration.py) and exit; catches a "
        "scorer or judge that has drifted to always-pass. Add --mock for the deterministic half only.",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "generate", "judge"),
        default="all",
        help="run generation+scoring ('all', default), generation only ('generate'), or offline scoring ('judge').",
    )
    parser.add_argument(
        "--run-id",
        help="run identifier for immutable run/trace storage (default: <model-slug>-<timestamp>)",
    )
    parser.add_argument("--run-dir", help="explicit directory for run artifacts (defaults to eval/runs/<run-id>)")
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="empty the prompt, semantic and SQL result caches (plus the in-process semantic proposal "
        "cache) before generating. The fixture database is rebuilt by default, so this matters when "
        "reusing one with --skip-fixture-build.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        metavar="K",
        help="run each example K independent times (default: 1). Reports pass@1 (at least 1 of K "
        "trials passed) and pass^K (all K trials passed). Semantic and prompt caches are disabled "
        "between trials so each is an independent sample.",
    )
    parser.add_argument(
        "--judge-samples",
        type=int,
        default=None,
        metavar="N",
        help="free-text verdicts per answer (default: JUDGE_SAMPLES from .env, 1). 2+ samples are independent; a "
        "split verdict is recorded as INCONCLUSIVE (judge_disagreement), not rounded to PASS or FAIL.",
    )
    args = parser.parse_args()
    if args.judge_samples is not None:
        settings.judge_samples = max(1, int(args.judge_samples))

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id or (Path(args.run_dir).name if args.run_dir else _default_run_id(settings.llama_server_model))
    run_dir = _resolve_run_dir(run_id, args.run_dir)
    traces_dir = run_dir / "traces"

    if args.calibrate:
        judge = MockJudge() if args.mock else LLMJudge()
        from eval import calibration

        rows, ok = calibration.run(judge=None if args.mock else judge)
        print(f"{'case':<30} {'what':<50} {'got':<12} {'expected':<9} ok")
        for row in rows:
            print(
                f"{row['id']:<30} {row['what'][:50]:<50} {row['verdict']:<12} {row['expected']:<9} "
                f"{'yes' if row['ok'] else 'NO'}"
            )
        bad = [row for row in rows if not row["ok"]]
        print(f"\n{len(rows) - len(bad)}/{len(rows)} calibration answers agreed with their known verdict")
        sys.exit(0 if ok else 2)

    examples = _filter_examples(args)
    if not examples:
        print("No golden examples matched the given filters.")
        sys.exit(1)

    if args.list:
        for e in examples:
            case = get_holistic_case(e.id)
            path = "path" if case.path is not None else "no-path"
            print(f"  {e.id:<40s} [{e.agent}] [{case.evaluator}] [{case.capability}] [{path}] tags={list(e.tags)}")
        return

    filtered = bool(args.ids or args.tags or args.skip_house_agent or args.house_agent_only)
    covered_all = (not filtered) and len(examples) == len(GOLDEN_SET)
    print(f"Run id: {run_id}\nRun directory: {run_dir}")

    if args.phase == "judge":
        generations, prior_manifest = _load_generations(run_dir)
        by_id = {g["id"]: g for g in generations}
        if filtered:
            wanted_ids = {e.id for e in examples}
            missing = [e.id for e in examples if e.id not in by_id]
            if missing:
                print(
                    f"error: generations.jsonl in {run_dir} is missing example(s): {', '.join(missing[:10])}",
                    file=sys.stderr,
                )
                sys.exit(1)
            generations = [g for g in generations if g["id"] in wanted_ids]
        examples = [get_example(g["id"]) for g in generations]
        covered_all = (not filtered) and len(examples) == len(GOLDEN_SET)
        if not covered_all:
            filtered = True
        judge = MockJudge() if args.mock else LLMJudge()
        judge_model = getattr(judge, "model", None)
        agent_model = prior_manifest.get("agent_model") or settings.llama_server_model
        if not args.mock and judge_model == agent_model and not args.allow_self_judge:
            print(
                f"error: the judge is the model under test ({judge_model}). Pass --allow-self-judge or use an independent judge.",
                file=sys.stderr,
            )
            sys.exit(2)
        meta = {
            "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
            "run_id": run_id,
            "run_dir": str(run_dir),
            "phase": "judge",
            "git_sha": prior_manifest.get("git_sha") or _git_sha(),
            "worktree_sha256": prior_manifest.get("worktree_sha256"),
            "dirty": prior_manifest.get("dirty"),
            "judge_samples": int(getattr(settings, "judge_samples", 1) or 1),
            "timestamp": ts,
            "ids": [e.id for e in examples],
            "count": len(examples),
            "golden_set_size": len(GOLDEN_SET),
            "complete_coverage": covered_all,
            "filtered": filtered,
            "agent_model": agent_model,
            "judge_model": judge_model or "unknown",
            "judge_is_agent_model": judge_model == agent_model,
            "judge_independent": (not args.mock) and judge_model != agent_model,
            "fixture_path": prior_manifest.get("fixture_path"),
            "fixture_sha256": prior_manifest.get("fixture_sha256"),
            "fixture_content_sha256": prior_manifest.get("fixture_content_sha256"),
            "token_usage_totals": _aggregate_token_usage(generations),
            "holistic_suite": suite_summary(),
            "mock": args.mock,
        }
        results: list[tuple[GoldenExample, ScoreResult]] = []
        print(f"\nGrading {len(examples)} captured generation(s) from {run_dir}...\n")
        for ex, gen in zip(examples, generations):
            t0 = time.time()
            result = score_generation(ex, gen, judge)
            dt = time.time() - t0
            icon = {"PASS": "\u2713", "FAIL": "\u2717", "ERROR": "!", "INCONCLUSIVE": "?"}[result.verdict]
            print(f"  [{icon}] {ex.id:<42s} {result.verdict:<6s} ({result.method}, {dt:.1f}s)")
            if result.verdict != "PASS":
                print(f"        {result.reason}")
            results.append((ex, result))

        _write_manifest(run_dir, meta, generations, results)
        _write_report(results, mock=args.mock, meta=meta, run_dir=run_dir, run_id=run_id)
        _print_summary(results)
        failed = [r for _, r in results if r.verdict in ("FAIL", "ERROR")]
        unknown = [r for _, r in results if r.verdict == "INCONCLUSIVE"]
        if failed:
            sys.exit(1)
        if unknown or (filtered and not args.allow_partial):
            sys.exit(2)
        return

    # Generation phases ("generate" or "all")
    if not args.skip_fixture_build:
        print(f"Building evaluation fixture at {settings.eval_fixture_duckdb_path} ...")
        build_fixture(settings.eval_fixture_duckdb_path)
    settings.duckdb_path = settings.eval_fixture_duckdb_path
    fixture_sha = _sha256_file(settings.eval_fixture_duckdb_path)
    fixture_content_sha = fixture_content_fingerprint(settings.eval_fixture_duckdb_path)["sha256"]
    if args.clear_cache:
        _clear_caches()

    judge = None
    judge_model = None
    if args.phase == "all":
        judge = MockJudge() if args.mock else LLMJudge()
        judge_model = getattr(judge, "model", None)
        if not args.mock and judge_model == settings.llama_server_model and not args.allow_self_judge:
            print(
                f"error: the judge is the model under test ({judge_model}). A model scoring its own answers is not "
                "independent evidence: set JUDGE_LLAMA_SERVER_MODEL (and JUDGE_LLAMA_SERVER_BASE_URL) to a different "
                "model, or pass --allow-self-judge to record a run that says so.",
                file=sys.stderr,
            )
            sys.exit(2)

    if not args.mock:
        from observability import ensure_phoenix_server, initialize_observability, stop_phoenix_server

        atexit.register(stop_phoenix_server)
        if settings.phoenix_enabled and not ensure_phoenix_server():
            settings.phoenix_enabled = False
            print("Phoenix is unavailable; continuing evaluation without tracing.", file=sys.stderr)
        initialize_observability()

    meta = {
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "phase": args.phase,
        "git_sha": _git_sha(),
        **_worktree_state(),
        "judge_samples": int(getattr(settings, "judge_samples", 1) or 1),
        "timestamp": ts,
        "ids": [e.id for e in examples],
        "count": len(examples),
        "golden_set_size": len(GOLDEN_SET),
        "complete_coverage": covered_all,
        "filtered": filtered,
        "agent_model": settings.llama_server_model,
        "judge_model": judge_model or "deferred (--phase generate)",
        "judge_is_agent_model": (judge_model == settings.llama_server_model) if judge_model else False,
        "judge_independent": bool(judge_model and not args.mock and judge_model != settings.llama_server_model),
        "fixture_path": str(settings.eval_fixture_duckdb_path),
        "fixture_sha256": fixture_sha,
        "fixture_content_sha256": fixture_content_sha,
        "holistic_suite": suite_summary(),
        "mock": args.mock,
        "repeat": args.repeat,
    }
    if filtered:
        print(
            f"PARTIAL RUN: {len(examples)} of {len(GOLDEN_SET)} examples "
            f"(filters: ids={bool(args.ids)} tags={bool(args.tags)} "
            f"skip_house={args.skip_house_agent} house_only={args.house_agent_only}).",
            file=sys.stderr,
        )
    if meta["judge_is_agent_model"] and not args.mock:
        print(
            f"warning: the judge is the model under test ({meta['judge_model']}); "
            "set JUDGE_LLAMA_SERVER_MODEL to an independent model for stronger evidence.",
            file=sys.stderr,
        )

    results = []
    repeat = max(1, args.repeat)
    resumed = {g["id"]: g for g in _load_resumable_generations(run_dir, meta, examples, repeat)}
    if resumed:
        print(f"Reusing {len(resumed)} generation(s) already captured in {run_dir}; only the rest will run.")
    example_order = {ex.id: i for i, ex in enumerate(examples)}
    generations: list[dict] = sorted(resumed.values(), key=lambda g: example_order[g["id"]])
    trial_label = f" x{repeat} trials" if repeat > 1 else ""
    print(
        f"\nRunning {len(examples)} example(s) [phase={args.phase}]{' [MOCK]' if args.mock else ''}{trial_label}...\n"
    )

    # Per-example multi-trial records for pass@1 / pass^K aggregation.
    trial_records: dict[str, list[ScoreResult]] = {}

    for ex in examples:
        trial_records[ex.id] = []
        for trial_idx in range(repeat):
            if repeat > 1:
                # Disable both caches between trials so each is an independent sample.
                try:
                    import services.cache as _cache  # noqa: PLC0415
                    import unittest.mock as _mock  # noqa: PLC0415

                    _cache_patch: object = _mock.patch.object(_cache, "enabled", return_value=False)
                    _cache_patch.start()  # type: ignore[union-attr]
                except Exception:
                    _cache_patch = None
            else:
                _cache_patch = None

            t0 = time.time()
            gen = resumed.get(ex.id)
            reused = gen is not None
            if gen is None:
                gen = generate_example(ex, args.mock, traces_dir=None if args.mock else traces_dir)
                if repeat > 1:
                    gen = {**gen, "trial": trial_idx}
                generations.append(gen)
                generations.sort(key=lambda g: example_order[g["id"]])
                _write_generations(run_dir, generations)  # checkpoint: a later restart skips this case

            if repeat > 1 and _cache_patch is not None:
                try:
                    _cache_patch.stop()  # type: ignore[union-attr]
                except Exception:
                    pass

            if args.phase == "generate":
                status_icon = "!" if gen.get("error") else "\u2713"
                trial_suffix = f" [trial {trial_idx + 1}/{repeat}]" if repeat > 1 else ""
                label = "REUSED" if reused else "GENERATED"
                print(f"  [{status_icon}] {ex.id:<42s} {label} ({gen.get('latency_s', 0.0):.1f}s){trial_suffix}")
                if gen.get("error"):
                    print(f"        {gen['error']}")
            else:
                result = score_generation(ex, gen, judge)
                trial_records[ex.id].append(result)
                dt = time.time() - t0
                icon = {"PASS": "\u2713", "FAIL": "\u2717", "ERROR": "!", "INCONCLUSIVE": "?"}[result.verdict]
                trial_suffix = f" [trial {trial_idx + 1}/{repeat}]" if repeat > 1 else ""
                print(f"  [{icon}] {ex.id:<42s} {result.verdict:<6s} ({result.method}, {dt:.1f}s){trial_suffix}")
                if result.verdict != "PASS":
                    print(f"        {result.reason}")
                    if result.verdict == "ERROR" and result.extra.get("traceback"):
                        print("        (full traceback in the report)")

        if args.phase != "generate" and trial_records[ex.id]:
            # Representative result for the report: worst-case across trials so a
            # single failure is surfaced (FAIL < ERROR < INCONCLUSIVE < PASS).
            worst_order = {"FAIL": 0, "ERROR": 1, "INCONCLUSIVE": 2, "PASS": 3}
            rep_result = min(trial_records[ex.id], key=lambda r: worst_order.get(r.verdict, 4))
            results.append((ex, rep_result))

    _write_generations(run_dir, generations)
    meta["token_usage_totals"] = _aggregate_token_usage(generations)

    # Compute pass@1 and pass^K metrics when K > 1 trials were run.
    if repeat > 1 and args.phase != "generate":
        # pass@1: fraction of examples where at least 1 trial passed.
        pass_at_1 = sum(1 for ex in examples if any(r.verdict == "PASS" for r in trial_records.get(ex.id, [])))
        # pass^K: fraction of examples where ALL K trials passed.
        pass_all_k = sum(
            1 for ex in examples if trial_records.get(ex.id) and all(r.verdict == "PASS" for r in trial_records[ex.id])
        )
        n_ex = len(examples)
        meta["multi_trial"] = {
            "K": repeat,
            "pass_at_1": pass_at_1,
            "pass_at_1_rate": round(pass_at_1 / n_ex, 4) if n_ex else 0.0,
            "pass_all_k": pass_all_k,
            "pass_all_k_rate": round(pass_all_k / n_ex, 4) if n_ex else 0.0,
            "per_example": {
                ex.id: {
                    "trials": [r.verdict for r in trial_records.get(ex.id, [])],
                    "pass_at_1": any(r.verdict == "PASS" for r in trial_records.get(ex.id, [])),
                    "pass_all_k": bool(trial_records.get(ex.id))
                    and all(r.verdict == "PASS" for r in trial_records[ex.id]),
                }
                for ex in examples
            },
            "per_tag": _multi_trial_tags(examples, trial_records),
        }

    _write_manifest(run_dir, meta, generations, results if args.phase == "all" else None)

    if args.phase == "generate":
        print(f"\nGenerations captured to:\n  {run_dir / 'generations.jsonl'}\n  {run_dir / 'manifest.json'}")
        has_err = any(g.get("error") for g in generations)
        if has_err:
            sys.exit(1)
        if filtered and not args.allow_partial:
            sys.exit(2)
        return

    _write_report(results, mock=args.mock, meta=meta, run_dir=run_dir, run_id=run_id)
    _print_summary(results, multi_trial=meta.get("multi_trial"))

    failed = [r for _, r in results if r.verdict in ("FAIL", "ERROR")]
    unknown = [r for _, r in results if r.verdict == "INCONCLUSIVE"]
    if failed:
        sys.exit(1)
    if unknown or (filtered and not args.allow_partial):
        sys.exit(2)


def _multi_trial_tags(examples: list[GoldenExample], trial_records: dict[str, list[ScoreResult]]) -> dict:
    """pass^k and pass@1 over every case that carries a tag. Tags overlap; rows are not disjoint."""
    tags: dict[str, list[str]] = {}
    for ex in examples:
        for tag in ex.tags:
            tags.setdefault(tag, []).append(ex.id)
    rows = {}
    for tag, ids in sorted(tags.items()):
        trials = [r.verdict for ex_id in ids for r in trial_records.get(ex_id, [])]
        rows[tag] = {
            "cases": len(ids),
            "pass_all_k": sum(
                1
                for ex_id in ids
                if trial_records.get(ex_id) and all(r.verdict == "PASS" for r in trial_records[ex_id])
            ),
            "pass_at_1": sum(1 for ex_id in ids if any(r.verdict == "PASS" for r in trial_records.get(ex_id, []))),
            "trial_passes": sum(1 for v in trials if v == "PASS"),
            "trial_total": len(trials),
        }
    return rows


def _report_row(ex: GoldenExample, r: ScoreResult) -> dict:
    """One report row, shared by the JSON/Markdown writer and the console summary."""
    return {
        "id": ex.id,
        "agent": ex.agent,
        "tags": list(ex.tags),
        "answer_type": ex.answer_type,
        "evaluator": r.extra.get("evaluator"),
        "capability": r.extra.get("capability"),
        "behaviors": r.extra.get("behaviors") or [],
        "question": ex.question,
        "verdict": r.verdict,
        "method": r.method,
        "reason": r.reason,
        "reply": r.reply,
        "traceback": r.extra.get("traceback"),
        "trace_id": r.extra.get("trace_id"),
        "trace_url": r.extra.get("trace_url"),
        "trace_file": r.extra.get("trace_file"),
        "trace_sha256": r.extra.get("trace_sha256"),
        "trace_export_error": r.extra.get("trace_export_error"),
        "clarification_rounds": r.extra.get("clarification_rounds", 0),
        "assisted": r.extra.get("assisted", False),
        "asked": r.extra.get("asked", 0),
        "answer_status": r.extra.get("answer_status"),
        "answer_quality": answer_quality(r.verdict, r.extra.get("answer_status"), r.reply),
        "judge_votes": r.extra.get("judge_votes"),
        "judge_agreement": r.extra.get("judge_agreement"),
        "latency_s": r.extra.get("latency_s", 0.0),
        "token_usage": r.extra.get("token_usage") or {},
        "trace_metrics": r.extra.get("trace_metrics"),
        "path": r.extra.get("path"),
    }


def _print_summary(results: list[tuple[GoldenExample, ScoreResult]], *, multi_trial: dict | None = None):
    n = len(results)
    passed = sum(1 for _, r in results if r.verdict == "PASS")
    failed = sum(1 for _, r in results if r.verdict == "FAIL")
    errored = sum(1 for _, r in results if r.verdict == "ERROR")
    unknown = sum(1 for _, r in results if r.verdict == "INCONCLUSIVE")
    print(f"\n{'=' * 60}")
    print(f"{passed}/{n} passed, {failed} failed, {errored} errored, {unknown} inconclusive")

    if multi_trial and multi_trial.get("K", 1) > 1:
        K = multi_trial["K"]
        p1 = multi_trial["pass_at_1"]
        pk = multi_trial["pass_all_k"]
        print(f"  pass@1 (≥1/{K} trials passed): {p1}/{n} ({multi_trial['pass_at_1_rate']:.1%})")
        print(f"  pass^{K} (all {K} trials passed): {pk}/{n} ({multi_trial['pass_all_k_rate']:.1%})")
        for tag, row in (multi_trial.get("per_tag") or {}).items():
            print(
                f"    {tag:<12s} pass^{K} {row['pass_all_k']}/{row['cases']} · pass@1 {row['pass_at_1']}/{row['cases']}"
            )

    assisted = [r for _, r in results if r.extra.get("assisted")]
    if assisted:
        print(f"  assisted (needed a clarifying round trip): {len(assisted)}/{n}")
        for r in assisted:
            print(f"    - {r.example_id}: {r.verdict} after {r.extra['clarification_rounds']} round(s)")

    for label, method_prefix in [("assert-equal (structured)", "assert_equal"), ("LLM judge (free-text)", "llm_judge")]:
        subset = [(e, r) for e, r in results if r.method.startswith(method_prefix)]
        if subset:
            p = sum(1 for _, r in subset if r.verdict == "PASS")
            print(f"  {label}: {p}/{len(subset)}")

    quality = summarize_pass_quality([_report_row(ex, r) for ex, r in results])
    if quality["pass_total"]:
        print(f"  PASS quality: {quality['pass_clean']} clean, {quality['pass_degraded']} degraded")

    by_tag: dict[str, list[int]] = {}
    for ex, r in results:
        for tag in ex.tags:
            by_tag.setdefault(tag, [0, 0])
            by_tag[tag][1] += 1
            if r.verdict == "PASS":
                by_tag[tag][0] += 1
    if by_tag:
        print("\nBy dataset:")
        for tag, (p, t) in sorted(by_tag.items()):
            print(f"  {tag:<12s} {p}/{t}")

    trace = aggregate_trace_metrics([r.extra.get("trace_metrics") for _, r in results])
    paths = summarize_paths([r.extra.get("path") for _, r in results])
    print("\nTrace and path:")
    print(f"  traces captured: {trace['traces_available']}/{trace['cases']}")
    if trace["traces_available"]:
        print(
            f"  avg spans={trace['avg_span_count']:.1f} avg LLM calls={trace['avg_llm_calls']:.1f} "
            f"avg tool calls={trace['avg_tool_calls']:.1f} avg SQL attempts={trace['avg_sql_attempts']:.1f}"
        )
        print(
            f"  SQL retries={trace['total_sql_retries']} error spans={trace['total_error_spans']} "
            f"path efficiency={trace['avg_path_efficiency']:.1%}"
        )
    if paths["path_expected"]:
        print(
            f"  path checks: {paths['path_passed']} passed, {paths['path_failed']} failed, "
            f"{paths['path_inconclusive']} inconclusive"
        )


def _write_report(
    results: list[tuple[GoldenExample, ScoreResult]],
    mock: bool,
    meta: dict,
    *,
    run_dir: Path | None = None,
    run_id: str | None = None,
):
    settings.eval_reports_dir.mkdir(parents=True, exist_ok=True)
    ts = run_id or meta.get("run_id") or time.strftime("%Y%m%d-%H%M%S")
    json_path = settings.eval_reports_dir / f"report-{ts}.json"
    md_path = settings.eval_reports_dir / f"report-{ts}.md"

    trace_summary = aggregate_trace_metrics([r.extra.get("trace_metrics") for _, r in results])
    path_summary = summarize_paths([r.extra.get("path") for _, r in results])
    result_rows = [_report_row(ex, r) for ex, r in results]
    quality_summary = summarize_pass_quality(result_rows)
    judged_rows = [row for row in result_rows if str(row.get("method") or "").startswith("llm_judge")]
    judge_consistency = {
        "judged": len(judged_rows),
        "agreed": sum(1 for row in judged_rows if row.get("judge_agreement") is True),
        "split_ids": [row["id"] for row in judged_rows if row.get("judge_agreement") is False],
        "samples": meta.get("judge_samples"),
    }
    payload = {
        "timestamp": ts,
        "mock": mock,
        **meta,
        "trace_metrics": trace_summary,
        "path_metrics": path_summary,
        "pass_quality": quality_summary,
        "judge_consistency": judge_consistency,
        "results": result_rows,
    }
    payload_text = json.dumps(payload, indent=2)
    json_path.write_text(payload_text, encoding="utf-8")

    n = len(results)
    passed = sum(1 for _, r in results if r.verdict == "PASS")
    lines = [f"# Evaluation report — {ts}", ""]
    if mock:
        lines.append("**MOCK RUN — smoke-test only, not a real evaluation.**\n")
    lines.append(f"**{passed}/{n} passed**\n")
    if quality_summary["pass_total"]:
        lines.append(
            f"**PASS quality:** {quality_summary['pass_clean']} clean / "
            f"{quality_summary['pass_degraded']} degraded ({quality_summary['pass_total']} PASS)\n"
        )
    lines.append("## Run")
    lines.append(f"- **command:** `{meta.get('command', '')}`")
    lines.append(f"- **agent model:** `{meta.get('agent_model')}` · **judge model:** `{meta.get('judge_model')}`")
    if meta.get("judge_is_agent_model"):
        lines.append(
            "- **warning:** the judge is the same model that answered — set `JUDGE_LLAMA_SERVER_MODEL` to an independent model."
        )
    if not meta.get("complete_coverage", True):
        lines.append(
            f"- **partial run:** {meta.get('count')} of {meta.get('golden_set_size')} examples — not a quality gate."
        )
    if meta.get("multi_trial"):
        mt = meta["multi_trial"]
        K = mt["K"]
        p1 = mt["pass_at_1"]
        pk = mt["pass_all_k"]
        n_ex = meta.get("count", len(results))
        lines.append(
            f"- **multi-trial (K={K}):** "
            f"pass@1 = {p1}/{n_ex} ({mt['pass_at_1_rate']:.1%}) · "
            f"pass^{K} = {pk}/{n_ex} ({mt['pass_all_k_rate']:.1%})"
        )
        for tag, row in (mt.get("per_tag") or {}).items():
            lines.append(
                f"- **tag `{tag}`:** pass^{K} {row['pass_all_k']}/{row['cases']} · "
                f"pass@1 {row['pass_at_1']}/{row['cases']} · trials {row['trial_passes']}/{row['trial_total']}"
            )
    lines.append(f"- **ids:** {', '.join(meta.get('ids') or [])}")
    if judge_consistency["judged"]:
        lines.append(
            f"- **judge consistency:** {judge_consistency['agreed']}/{judge_consistency['judged']} agree "
            f"across {judge_consistency['samples']} sample(s)"
        )
        if judge_consistency["split_ids"]:
            lines.append(f"- **judge split verdicts (INCONCLUSIVE):** {', '.join(judge_consistency['split_ids'])}")
    usage = meta.get("token_usage_totals") or {}
    if usage.get("cost_basis") == "local_inference":
        lines.append("- **cost:** local inference only; $0.00 because no hosted model rate is configured")
    elif usage.get("cost_basis"):
        lines.append(
            "- **cost:** estimated from configured rates "
            f"(${usage.get('prompt_rate_per_1m_usd', 0.0)}/1M prompt, "
            f"${usage.get('completion_rate_per_1m_usd', 0.0)}/1M completion)"
        )
    if quality_summary["degraded_ids"]:
        lines.append(f"- **degraded PASS ids:** {', '.join(quality_summary['degraded_ids'])}")
    holistic = meta.get("holistic_suite") or {}
    if holistic:
        evaluator_mix = ", ".join(f"{k}={v}" for k, v in (holistic.get("evaluators") or {}).items())
        capability_mix = ", ".join(f"{k}={v}" for k, v in (holistic.get("capabilities") or {}).items())
        lines.append("")
        lines.append("## Holistic coverage")
        lines.append(
            f"- **suite:** {holistic.get('executable_cases', 0)} fixture cases + "
            f"{holistic.get('live_data_cases', 0)} live SQL-ground-truth cases"
        )
        lines.append(f"- **evaluator mix:** {evaluator_mix}")
        lines.append(f"- **capabilities:** {capability_mix}")
        lines.append(
            f"- **path expectations:** {holistic.get('path_checked', 0)} · "
            f"guardrails: {holistic.get('guardrail_cases', 0)} · "
            f"multi-turn: {holistic.get('multi_turn_cases', 0)} · "
            f"House Chat: {holistic.get('house_cases', 0)}"
        )
    lines.append("")
    lines.append("## Trace and path metrics")
    lines.append(f"- **traces captured:** {trace_summary['traces_available']}/{trace_summary['cases']}")
    if trace_summary["traces_available"]:
        lines.append(
            f"- **average route:** {trace_summary['avg_span_count']:.1f} spans · "
            f"{trace_summary['avg_llm_calls']:.1f} LLM calls · "
            f"{trace_summary['avg_tool_calls']:.1f} tool calls · "
            f"{trace_summary['avg_sql_attempts']:.1f} SQL attempts · "
            f"{trace_summary['avg_planning_steps']:.1f} planning steps"
        )
        lines.append(
            f"- **waste/error:** {trace_summary['total_sql_retries']} SQL retries · "
            f"{trace_summary['total_sql_validation_failures']} SQL validation rejections · "
            f"{trace_summary['total_error_spans']} error spans · "
            f"path efficiency {trace_summary['avg_path_efficiency']:.1%}"
        )
    if path_summary["path_expected"]:
        lines.append(
            f"- **path checks:** {path_summary['path_passed']} passed · "
            f"{path_summary['path_failed']} failed · "
            f"{path_summary['path_inconclusive']} inconclusive"
        )
        if path_summary["failure_kinds"]:
            lines.append(
                "- **path failures:** "
                + "; ".join(f"{reason} ({count})" for reason, count in path_summary["failure_kinds"].items())
            )
    lines.append("")
    lines.append("| id | agent | type | verdict | method |")
    lines.append("|---|---|---|---|---|")
    for ex, r in results:
        lines.append(f"| {ex.id} | {ex.agent} | {ex.answer_type} | {r.verdict} | {r.method} |")
    lines.append("\n## Details")
    for ex, r in results:
        reply_snippet = (r.reply or "")[:500]
        lines.append(f"\n### {ex.id} — {r.verdict}")
        lines.append(f"- **question:** {ex.question}")
        lines.append(f"- **reason:** {r.reason}")
        lines.append(f"- **reply:** {reply_snippet}")
        if r.extra.get("trace_file"):
            lines.append(f"- **trace file:** `{r.extra['trace_file']}`")
        if r.extra.get("trace_id"):
            lines.append(f"- **trace id:** `{r.extra['trace_id']}`")
        metrics = r.extra.get("trace_metrics") or {}
        if metrics.get("trace_available"):
            lines.append(
                f"- **trace metrics:** {metrics.get('span_count', 0)} spans · "
                f"{metrics.get('llm_calls', 0)} LLM calls · "
                f"{metrics.get('tool_calls', 0)} tool calls · "
                f"{metrics.get('sql_attempts', 0)} SQL attempts · "
                f"{metrics.get('error_spans', 0)} error spans"
            )
        path = r.extra.get("path") or {}
        if path.get("verdict") and path.get("verdict") != "NOT_CHECKED":
            lines.append(f"- **path:** {path['verdict']} — {path.get('reason', '')}")
        if path.get("efficiency") is not None:
            lines.append(f"- **path efficiency:** {float(path['efficiency']):.1%}")
        if r.extra.get("trace_export_error"):
            lines.append(f"- **trace export error:** `{r.extra['trace_export_error']}`")
        if r.verdict == "ERROR" and r.extra.get("traceback"):
            lines.append(f"- **traceback:**\n```\n{r.extra['traceback']}```")
    md_text = "\n".join(lines)
    md_path.write_text(md_text, encoding="utf-8")  # reports are read on other machines too
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(payload_text, encoding="utf-8")
        (run_dir / "report.md").write_text(md_text, encoding="utf-8")

    print(f"\nReport written to:\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    main()
