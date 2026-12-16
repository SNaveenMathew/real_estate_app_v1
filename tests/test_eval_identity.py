"""Run identity: fixture content fingerprint, resumable generations, worktree state, per-tag pass^k."""

from __future__ import annotations

import hashlib
import json

import duckdb

import run_eval
from eval import fixtures
from eval.golden_set import GOLDEN_SET


def test_fixture_content_fingerprint_ignores_caches_and_tracks_data(tmp_path):
    db = tmp_path / "fixture.duckdb"
    conn = duckdb.connect(str(db))
    try:
        conn.execute("CREATE TABLE houses (house_id VARCHAR, price INTEGER)")
        conn.execute("INSERT INTO houses VALUES ('h1', 100)")
        conn.execute("CREATE TABLE cache_prompt (key VARCHAR, value VARCHAR)")
        conn.execute("INSERT INTO cache_prompt VALUES ('a', 'one')")
    finally:
        conn.close()

    first = fixtures.fixture_content_fingerprint(db)
    assert [row["table"] for row in first["tables"]] == ["houses"]
    assert len(first["sha256"]) == 64

    conn = duckdb.connect(str(db))
    try:
        conn.execute("INSERT INTO cache_prompt VALUES ('b', 'two')")
    finally:
        conn.close()
    assert fixtures.fixture_content_fingerprint(db)["sha256"] == first["sha256"]

    conn = duckdb.connect(str(db))
    try:
        conn.execute("INSERT INTO houses VALUES ('h2', 200)")
    finally:
        conn.close()
    assert fixtures.fixture_content_fingerprint(db)["sha256"] != first["sha256"]


def test_resumable_generations_match_identity_and_skip_errors(tmp_path):
    examples = list(GOLDEN_SET[:2])
    meta = {
        "agent_model": "agent",
        "judge_samples": 2,
        "fixture_content_sha256": "fixture-content",
        "worktree_sha256": "tree",
        "mock": False,
    }
    run_eval._write_generations(
        tmp_path,
        [
            {"id": examples[0].id, "reply": "done"},
            {"id": examples[1].id, "error": "stopped"},
        ],
    )
    (tmp_path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")

    resumed = run_eval._load_resumable_generations(tmp_path, meta, examples, 1)
    assert [g["id"] for g in resumed] == [examples[0].id]
    assert run_eval._load_resumable_generations(tmp_path, {**meta, "worktree_sha256": "other"}, examples, 1) == []
    assert (
        run_eval._load_resumable_generations(tmp_path, {**meta, "fixture_content_sha256": "other"}, examples, 1) == []
    )


def test_worktree_state_hashes_diff_and_status(monkeypatch):
    def fake_check_output(cmd, **kwargs):
        return b"diff bytes" if "diff" in cmd else b" M agents/general_agent.py\n"

    monkeypatch.setattr(run_eval.subprocess, "check_output", fake_check_output)
    state = run_eval._worktree_state()
    expected = hashlib.sha256(b"diff bytes\n M agents/general_agent.py\n").hexdigest()
    assert state == {"worktree_sha256": expected, "dirty": True}


def test_manifest_records_fixture_content_hash(tmp_path):
    manifest_path = run_eval._write_manifest(
        tmp_path,
        {"run_id": "unit", "phase": "generate", "git_sha": "head", "fixture_content_sha256": "abc123"},
        [],
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["fixture_content_sha256"] == "abc123"
