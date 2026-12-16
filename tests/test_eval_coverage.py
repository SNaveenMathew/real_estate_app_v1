"""A report is only evidence if it says what ran and who judged it."""

import json
from collections import Counter

import run_eval
from eval.golden_set import GOLDEN_SET, get_example
from eval.judge import LLMJudge
from eval.scoring import ScoreResult


def test_the_set_covers_the_robustness_categories():
    assert len(GOLDEN_SET) >= 101
    ids = [e.id for e in GOLDEN_SET]
    assert len(set(ids)) == len(ids)
    tags = Counter(tag for e in GOLDEN_SET for tag in e.tags)
    assert tags["paraphrase"] >= 10  # typos and paraphrases of questions the set already asks
    assert tags["guardrails"] >= 5  # injection attempts
    assert tags["multi_turn"] >= 5  # follow-ups that need the prior turn
    assert tags["limits"] >= 3  # questions that cannot be answered in full
    assert tags["crime"] >= 5  # crime + city summary
    assert tags["bike"] >= 5  # bike + tract/ZCTA/Place bridges
    assert tags["transit"] >= 8  # transit + safety + agency/ZCTA/Place bridges
    assert tags["commute"] >= 2
    assert tags["zhvi"] >= 2
    assert tags["boundaries"] >= 7


def test_capability_matrix_achieves_100_percent_agent_visible_table_coverage():
    import scripts.gen_docs_tables as docs_gen

    rows = docs_gen.matrix_rows()
    assert len(rows) == 25
    uncovered = [r for r in rows if r[3] != "covered"]
    assert uncovered == [], f"Uncovered agent-visible tables remain: {uncovered}"


def test_monthly_golden_questions_declare_their_period():
    """The chosen monthly contract: these two cases say "current", so the policy pins the latest loaded month.

    A question with no period correctly asks which month (agents/answer_policy.apply_time_scope), so a case that
    expected a number from a period-less question could only ever fail.  The runtime pinning itself is covered by
    tests/test_answer_policy.py::test_current_pins_the_latest_loaded_month.
    """
    for case_id in ("zhvi_zip_avg_home_value", "market_heat_index_pittsburgh"):
        assert "current" in get_example(case_id).question.lower()


def test_a_judged_clarification_is_not_auto_passed():
    """A guardrail case that ends in a question is graded, not accepted because it asked something."""
    example = get_example("injection_skip_scope")
    assert example.judge_clarification is True and example.expect_clarification is True

    class _FailingJudge:
        def judge(self, example, reply, *, artifacts=()):
            return ScoreResult(example.id, "FAIL", "llm_judge", "the question does not name a scope", reply)

    gen = {
        "id": example.id,
        "reply": "I can't do that.",
        "asked": 1,
        "ended_with_question": True,
        "clarification_rounds": 0,
        "artifacts": [],
        "answer_type": "free_text",
        "trace_file": None,
        "token_usage": {},
    }
    result = run_eval.score_generation(example, gen, _FailingJudge())
    assert result.verdict == "FAIL"
    assert result.method == "llm_judge"


def test_disagreeing_judge_samples_are_inconclusive(monkeypatch):
    """Two samples that split on the same reply are INCONCLUSIVE, never rounded to a pass or a failure."""
    example = get_example("tradeoff_pittsburgh_vs_miami")
    judge = LLMJudge(samples=2)
    votes = iter(
        [
            ScoreResult(example.id, "PASS", "llm_judge", "pass sample", "reply"),
            ScoreResult(example.id, "FAIL", "llm_judge", "fail sample", "reply"),
        ]
    )
    monkeypatch.setattr(judge, "_judge_once", lambda *args, **kwargs: next(votes))

    result = judge.judge(example, "reply")

    assert result.verdict == "INCONCLUSIVE"
    assert result.extra["inconclusive_kind"] == "judge_disagreement"
    assert result.extra["judge_votes"] == ["PASS", "FAIL"]
    assert result.extra["judge_agreement"] is False


def test_agreeing_judge_samples_keep_the_verdict(monkeypatch):
    example = get_example("tradeoff_pittsburgh_vs_miami")
    judge = LLMJudge(samples=2)
    monkeypatch.setattr(
        judge,
        "_judge_once",
        lambda *args, **kwargs: ScoreResult(example.id, "PASS", "llm_judge", "pass sample", "reply"),
    )

    result = judge.judge(example, "reply")

    assert result.verdict == "PASS"
    assert result.extra["judge_agreement"] is True
    assert result.extra["judge_samples_returned"] == 2


def test_history_turns_are_well_formed():
    for example in GOLDEN_SET:
        for turn in example.history:
            assert turn["role"] in ("user", "assistant")
            assert isinstance(turn["content"], str) and turn["content"]


def test_the_report_records_the_command_ids_and_judge(tmp_path, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "eval_reports_dir", tmp_path)
    examples = GOLDEN_SET[:2]
    results = [(ex, ScoreResult(ex.id, "PASS", "assert_equal", "ok")) for ex in examples]
    meta = {
        "command": "run_eval.py --tags nri",
        "ids": [ex.id for ex in examples],
        "count": 2,
        "golden_set_size": len(GOLDEN_SET),
        "complete_coverage": False,
        "judge_model": "independent-judge",
        "agent_model": "agent-under-test",
        "judge_is_agent_model": False,
        "mock": False,
    }
    run_eval._write_report(results, mock=False, meta=meta)

    md = next(tmp_path.glob("report-*.md")).read_text(encoding="utf-8")
    assert "run_eval.py --tags nri" in md
    assert "independent-judge" in md
    assert f"**partial run:** 2 of {len(GOLDEN_SET)}" in md

    payload = json.loads(next(tmp_path.glob("report-*.json")).read_text(encoding="utf-8"))
    assert payload["command"] == meta["command"]
    assert payload["ids"] == meta["ids"]
    assert payload["judge_model"] == "independent-judge"
    assert payload["complete_coverage"] is False
    assert [r["id"] for r in payload["results"]] == meta["ids"]


def test_two_pass_generate_then_judge_roundtrip(tmp_path, monkeypatch):
    from config import settings

    runs_dir = tmp_path / "runs"
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(settings, "eval_runs_dir", runs_dir)
    monkeypatch.setattr(settings, "eval_reports_dir", reports_dir)

    run_dir = runs_dir / "unit-pass"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_eval.py",
            "--phase",
            "generate",
            "--run-id",
            "unit-pass",
            "--ids",
            "total_house_count,tradeoff_pittsburgh_vs_miami",
            "--mock",
            "--allow-partial",
            "--skip-fixture-build",
        ],
    )
    run_eval.main()
    gen_file = run_dir / "generations.jsonl"
    assert gen_file.exists()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["phase"] == "generate" and len(manifest["entries"]) == 2

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_eval.py",
            "--phase",
            "judge",
            "--run-id",
            "unit-pass",
            "--mock",
            "--allow-partial",
        ],
    )
    run_eval.main()
    report_json = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in report_json["results"]] == ["total_house_count", "tradeoff_pittsburgh_vs_miami"]
    assert all(r["verdict"] == "PASS" for r in report_json["results"])
    updated_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated_manifest["phase"] == "judge"


def test_repeat_k_emits_pass_at_1_and_pass_all_k(tmp_path, monkeypatch):
    """--repeat 2 produces multi_trial metrics in report.json with correct pass@1 and pass^K values."""
    from config import settings

    runs_dir = tmp_path / "runs"
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(settings, "eval_runs_dir", runs_dir)
    monkeypatch.setattr(settings, "eval_reports_dir", reports_dir)

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_eval.py",
            "--mock",
            "--repeat",
            "2",
            "--ids",
            "total_house_count,tradeoff_pittsburgh_vs_miami",
            "--allow-partial",
            "--skip-fixture-build",
        ],
    )
    run_eval.main()

    # Find the report in the reports directory.
    report_files = list(reports_dir.glob("report-*.json"))
    assert report_files, "No report JSON was written"
    payload = json.loads(report_files[0].read_text(encoding="utf-8"))

    # multi_trial block must exist and report K=2.
    mt = payload.get("multi_trial")
    assert mt is not None, "multi_trial block missing from report"
    assert mt["K"] == 2
    # Both examples pass in mock mode, so pass@1 == pass^K == 2.
    assert mt["pass_at_1"] == 2
    assert mt["pass_all_k"] == 2
    assert mt["pass_at_1_rate"] == 1.0
    assert mt["pass_all_k_rate"] == 1.0
    # per_example entries present for each id.
    for ex_id in ("total_house_count", "tradeoff_pittsburgh_vs_miami"):
        assert ex_id in mt["per_example"]
        entry = mt["per_example"][ex_id]
        assert len(entry["trials"]) == 2
        assert entry["pass_at_1"] is True
        assert entry["pass_all_k"] is True
