"""requirements.txt, pyproject.toml and uv.lock must pin the same dependencies."""

from __future__ import annotations

from scripts.check_dependency_sync import find_problems


def test_dependency_pins_and_lock_are_in_sync():
    assert find_problems(require_uv=False) == []


def test_a_changed_pin_is_reported(tmp_path, monkeypatch):
    import scripts.check_dependency_sync as check

    (tmp_path / "requirements.txt").write_text("duckdb==1.5.4\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "sample"\ndependencies = ["duckdb==1.5.3"]\n', encoding="utf-8"
    )
    (tmp_path / "uv.lock").write_text(
        'version = 1\n[[package]]\nname = "sample"\n[package.metadata]\n'
        'requires-dist = [{ name = "duckdb", specifier = "==1.5.3" }]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(check, "REQUIREMENTS", tmp_path / "requirements.txt")
    monkeypatch.setattr(check, "PYPROJECT", tmp_path / "pyproject.toml")
    monkeypatch.setattr(check, "LOCK", tmp_path / "uv.lock")

    problems = check.find_problems(require_uv=False)
    assert any("duckdb" in problem for problem in problems)
