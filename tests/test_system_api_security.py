"""Security regression tests for system routes and the owner token file."""

from __future__ import annotations

import os
import stat
import subprocess

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main
from api import auth, system
from config import settings


def _reset_token_cache(monkeypatch):
    monkeypatch.setattr(auth, "_cached_token", None)
    monkeypatch.setattr(auth, "_cached_key", None)


def test_metrics_requires_the_owner_token_even_when_bound_to_all_interfaces(monkeypatch):
    monkeypatch.setattr(settings, "app_host", "0.0.0.0")
    client = TestClient(main.app, client=("203.0.113.9", 50000))
    auth = {"Authorization": "Bearer test-owner-token"}

    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics/").status_code == 401

    for path in ("/metrics", "/metrics/"):
        allowed = client.get(path, headers=auth)
        assert allowed.status_code == 200
        assert allowed.content
        assert allowed.headers["content-type"].startswith("text/plain")
        assert allowed.headers["cache-control"] == "no-store"


def test_stats_requires_the_owner_token(monkeypatch):
    monkeypatch.setattr(system.store, "query", lambda sql: pd.DataFrame({"n": [1]}))
    monkeypatch.setattr(system.store, "wal_recovery_count", lambda: 0)
    monkeypatch.setattr(system.vs, "collection_count", lambda: 0)
    client = TestClient(main.app)

    assert client.get("/api/stats").status_code == 401

    allowed = client.get("/api/stats", headers={"Authorization": "Bearer test-owner-token"})
    assert allowed.status_code == 200
    assert allowed.json()["houses"] == 1
    assert allowed.headers["cache-control"] == "no-store"


def test_healthz_is_shared_and_does_not_need_a_token():
    response = TestClient(main.app).get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.skipif(os.name != "nt", reason="Windows ACL check")
def test_owner_token_file_acl_is_owner_only_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "owner_token", "")
    monkeypatch.setattr(settings, "duckdb_path", tmp_path / "db.duckdb")
    _reset_token_cache(monkeypatch)

    token = auth.owner_token()
    path = tmp_path / ".owner_token"
    assert token and path.read_text(encoding="utf-8") == token

    acl = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True).stdout.lower()
    assert os.environ["USERNAME"].lower() in acl
    assert "(i)" not in acl
    for broad_principal in ("everyone", "authenticated users", "builtin\\users"):
        assert broad_principal not in acl


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode check")
def test_owner_token_file_mode_is_private_on_posix(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "owner_token", "")
    monkeypatch.setattr(settings, "duckdb_path", tmp_path / "db.duckdb")
    _reset_token_cache(monkeypatch)

    token = auth.owner_token()
    path = tmp_path / ".owner_token"
    assert token and path.read_text(encoding="utf-8") == token
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_configured_owner_token_removes_a_stale_token_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "owner_token", "configured-token")
    monkeypatch.setattr(settings, "duckdb_path", tmp_path / "db.duckdb")
    _reset_token_cache(monkeypatch)
    path = tmp_path / ".owner_token"
    path.write_text("old-file-token", encoding="utf-8")

    assert auth.owner_token() == "configured-token"
    assert not path.exists()


def test_owner_token_is_not_persisted_when_the_acl_cannot_be_restricted(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "owner_token", "")
    monkeypatch.setattr(settings, "duckdb_path", tmp_path / "db.duckdb")
    _reset_token_cache(monkeypatch)

    def deny(path):
        raise OSError("permission denied")

    monkeypatch.setattr(auth, "_restrict_token_file", deny)

    token = auth.owner_token()
    assert token
    assert not (tmp_path / ".owner_token").exists()
