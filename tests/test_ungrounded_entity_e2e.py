"""End to end: a validator-produced ``ungrounded_entity`` reaches both agents' metadata.

The gate itself is unit-tested in ``test_response_validator.py``.  These two cases
cover the wiring after it: the real orchestration calls the real validator, and the
typed status must appear in ``metadata["answer_status"]`` and ``metadata["outcome"]``.
Only the model and the program execution are stubbed, so a regression in either
agent's status precedence fails here.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import census_fixture  # noqa: E402
from agents import answer_status as st  # noqa: E402


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    f = census_fixture.activate(tmp_path_factory.mktemp("ungrounded_e2e"))
    yield f
    census_fixture.deactivate(f)


# Plain text evidence (no structured rows), so the validator cannot rebuild a
# grounded table and must return the typed, sanitized non-answer.
EVIDENCE = (
    "[GENERATED SQL]\nSELECT address FROM sold_homes\n[RESULT]\naddress\n"
    "100 Main St\n101 Main St\n102 Main St\n103 Main St\n104 Main St"
)
FABRICATED_REPLY = "The addresses are 100 Main St, 101 Main St, 102 Main St, 103 Main St, 104 Main St and 105 Main St."


class _ReplyModel:
    """Stands in for the answer model: returns the fabrication once, never calls a tool."""

    def invoke(self, messages, **kwargs):
        return types.SimpleNamespace(content=FABRICATED_REPLY)


def test_general_agent_metadata_carries_ungrounded_entity(fx, monkeypatch):
    import agents.general_agent as ga
    import agents.tools as tools

    monkeypatch.setattr(
        ga,
        "_generate_program",
        lambda *args, **kwargs: "final_result = query_database(request='list every sold home with addresses')",
    )
    monkeypatch.setattr(ga, "_execute_program", lambda program: ("", [("query_database", EVIDENCE)]))
    monkeypatch.setattr(ga, "_get_response_agent", lambda: _ReplyModel())
    monkeypatch.setattr(tools.vs, "search_data_model", lambda *args, **kwargs: [])

    reply, _history, _artifacts, metadata = ga.run_general_chat(
        "List every sold home in the country, with addresses.", include_metadata=True
    )

    assert st.status_code(reply) == st.UNGROUNDED_ENTITY
    assert "105" not in reply
    assert metadata["answer_status"] == st.UNGROUNDED_ENTITY
    assert metadata["outcome"]["category"] == "grounding"
    assert metadata["outcome"]["retryable"] is False


def test_house_agent_metadata_carries_ungrounded_entity(fx, monkeypatch):
    import agents.house_agent as ha
    import db.duckdb_store as store

    monkeypatch.setattr(ha, "_generate_house_program", lambda **kwargs: "final_result = get_house_details()")
    monkeypatch.setattr(
        ha, "_execute_house_program", lambda program, functions: ("", [("get_house_details", EVIDENCE)])
    )
    monkeypatch.setattr(ha, "_get_house_response_agent", lambda: _ReplyModel())
    monkeypatch.setattr(store, "get_house", lambda house_id: {"house_id": house_id, "walk_score": 80})

    reply, _history, _artifacts, metadata = ha.run_house_chat("h1", "Tell me about this house.", include_metadata=True)

    assert st.status_code(reply) == st.UNGROUNDED_ENTITY
    assert "105" not in reply
    assert metadata["answer_status"] == st.UNGROUNDED_ENTITY
    assert metadata["outcome"]["category"] == "grounding"
    assert metadata["outcome"]["retryable"] is False
