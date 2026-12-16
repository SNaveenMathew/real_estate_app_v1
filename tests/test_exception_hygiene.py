"""The broad-handler gate: untagged handlers fail, tagged and narrow ones pass."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import check_exception_hygiene as gate  # noqa: E402


def _project(tmp_path: Path, body: str) -> Path:
    source = tmp_path / "services"
    source.mkdir()
    (source / "sample.py").write_text(body, encoding="utf-8")
    return tmp_path


def test_untagged_broad_handler_is_flagged(tmp_path):
    root = _project(
        tmp_path,
        "def load():\n    try:\n        work()\n    except Exception:\n        return 0\n",
    )

    findings = gate.scan(root, accepted=set())

    assert len(findings) == 1
    assert findings[0].key() == "services/sample.py::load#0"


def test_tagged_broad_handler_is_accepted(tmp_path):
    root = _project(
        tmp_path,
        "def load():\n    try:\n        work()\n    except Exception:  # best-effort: one source may fail\n        return 0\n",
    )

    assert gate.scan(root, accepted=set()) == []


def test_narrow_handler_needs_no_tag(tmp_path):
    root = _project(
        tmp_path,
        "def load():\n    try:\n        work()\n    except OSError:\n        return 0\n",
    )

    assert gate.scan(root, accepted=set()) == []


def test_baseline_entry_is_accepted(tmp_path):
    root = _project(
        tmp_path,
        "def load():\n    try:\n        work()\n    except Exception:\n        return 0\n",
    )

    assert gate.scan(root, accepted={"services/sample.py::load#0"}) == []


def test_repository_has_no_new_untagged_handlers():
    assert gate.scan(ROOT) == []


def test_update_refuses_to_grow_the_baseline(tmp_path):
    root = _project(
        tmp_path,
        "def load():\n    try:\n        work()\n    except Exception:\n        return 0\n",
    )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"accepted": []}), encoding="utf-8")

    with pytest.raises(SystemExit, match="refusing to grow"):
        gate.update_baseline(root, baseline)

    findings = gate.update_baseline(root, baseline, force=True)
    assert [finding.key() for finding in findings] == ["services/sample.py::load#0"]
    assert gate.load_baseline(baseline) == {"services/sample.py::load#0"}


def test_baseline_has_no_stale_entries():
    accepted = gate.load_baseline()
    current = {finding.key() for finding in gate.scan(ROOT, accepted=set())}

    assert not accepted - current, "fixed or tagged handlers still listed in the baseline - remove them"
