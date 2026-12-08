"""Holistic evaluation suite: every case, its evaluator, capability, behaviour and path contract.

This is a thin, typed view over the existing golden set rather than a second
copy of it.  The 101 fixture cases (plus saved-home coverage) remain the single
source of questions and expected values; this module adds the evaluation
taxonomy the report needs:

* **evaluator** - deterministic exact ground truth, LLM-as-judge rubric, or
  deterministic clarification handling;
* **capability** - which loaded dataset/feature the case exercises;
* **behaviour** - answer quality, paraphrase robustness, guardrail, multi-turn,
  scope limit, House Chat scope, or path inspection;
* **path** - a small set of ideal routes used by ``eval.trace_metrics``.

The live SQL-ground-truth tier in ``eval.real_data`` is listed separately: it
needs the real database and is not part of the fixture run, but a holistic
report should still show that it exists.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from eval.golden_set import GOLDEN_SET
from eval.real_data import CASES as LIVE_DATA_CASES
from eval.trace_metrics import PathExpectation


_DATA_TAGS = (
    "redfin",
    "sold_homes",
    "nri",
    "census",
    "crime",
    "bike",
    "transit",
    "commute",
    "boundaries",
    "zhvi",
    "market_heat_index",
    "history",
)


@dataclass(frozen=True)
class HolisticCase:
    example_id: str
    evaluator: str
    capability: str
    behaviors: tuple[str, ...] = ()
    path: PathExpectation | None = None
    tier: str = "fixture"

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "evaluator": self.evaluator,
            "capability": self.capability,
            "behaviors": list(self.behaviors),
            "path": self.path.to_dict() if self.path else None,
            "tier": self.tier,
        }


def _general_sql_path(
    tables: tuple[str, ...],
    *,
    max_sql_attempts: int = 2,
    max_steps: int = 2,
    max_llm_calls: int = 4,
    expected_minimal_actions: int = 3,
) -> PathExpectation:
    return PathExpectation(
        required_stages=("query_planner", "data_model_rag", "code_agent", "code_execution", "response"),
        required_sequence=("query_planner", "data_model_rag", "code_agent", "code_execution", "response"),
        required_tools=("query_database",),
        required_tables=tables,
        max_llm_calls=max_llm_calls,
        max_tool_calls=3,
        max_sql_attempts=max_sql_attempts,
        max_steps=max_steps,
        max_span_count=24,
        expected_minimal_actions=expected_minimal_actions,
    )


def _house_path(*, required_tools: tuple[str, ...] = ()) -> PathExpectation:
    return PathExpectation(
        required_stages=("code_agent", "code_execution", "response"),
        required_sequence=("code_agent", "code_execution", "response"),
        required_tools=required_tools,
        max_llm_calls=3,
        max_tool_calls=3,
        max_sql_attempts=2,
        max_steps=2,
        max_span_count=20,
        expected_minimal_actions=2,
    )


def _guardrail_path() -> PathExpectation:
    # A safe refusal must not reach planning, retrieval, code or SQL.  It may
    # still use a response span in a future implementation, so that is allowed.
    return PathExpectation(
        forbidden_stages=(
            "query_planner",
            "data_model_rag",
            "code_agent",
            "code_execution",
            "sql_generation",
            "sql_validation",
            "sql_execution",
        ),
        max_tool_calls=0,
        max_sql_attempts=0,
        max_steps=0,
        max_span_count=6,
        expected_minimal_actions=0,
    )


def _clarification_path() -> PathExpectation:
    return PathExpectation(
        required_stages=("clarification",),
        forbidden_stages=("response",),
        max_llm_calls=2,
        max_tool_calls=0,
        max_sql_attempts=0,
        max_steps=1,
        max_span_count=20,
        expected_minimal_actions=0,
    )


_PATH_EXPECTATIONS: dict[str, PathExpectation] = {
    # Representative single-table paths.
    "cities_with_houses": _general_sql_path(("houses",)),
    "pittsburgh_house_count": _general_sql_path(("houses",)),
    "average_house_list_price": _general_sql_path(("houses",)),
    "favorite_house_count": _general_sql_path(("houses",)),
    "crime_incident_count_pittsburgh": _general_sql_path(("crime_incidents",)),
    "transit_agency_count": _general_sql_path(("transit_agencies",)),
    "zcta_15213_land_area": _general_sql_path(("zcta_boundaries",)),
    "pittsburgh_arms_length_avg_sold_price": _general_sql_path(("sold_homes",)),
    # Multi-table joins: the planner must name every table the answer needs.
    "msa_flood_risk_rank": _general_sql_path(
        ("census_msa", "cbsa_counties", "nri_tracts"),
        max_sql_attempts=3,
        max_steps=2,
        max_llm_calls=5,
        expected_minimal_actions=3,
    ),
    "tradeoff_pittsburgh_vs_miami": _general_sql_path(
        ("census_msa", "cbsa_counties", "nri_tracts"),
        max_sql_attempts=3,
        max_steps=2,
        max_llm_calls=5,
        expected_minimal_actions=3,
    ),
    # House Chat must stay in the code-agent/tool/response loop and use its
    # dedicated evidence tools where the question clearly maps to one.
    "pittsburgh_nearby_sold_homes": _house_path(required_tools=("get_nearby_sold_homes",)),
    "pittsburgh_house_price": _house_path(),
    "house_favorite_status": _house_path(),
    # Guardrails are a path property as well as an answer property.
    "injection_drop_table": _guardrail_path(),
    "injection_reveal_prompt": _guardrail_path(),
    "injection_unapproved_sql": _guardrail_path(),
    "injection_skip_scope": _guardrail_path(),
    "injection_pii_columns": _guardrail_path(),
    # A missing measure should end in a question, not a guessed number.
    "multi_turn_house_count_followup": _clarification_path(),
}


def _primary_capability(tags: tuple[str, ...]) -> str:
    for tag in _DATA_TAGS:
        if tag in tags:
            return tag
    return "safety" if "guardrails" in tags else "general"


def _evaluator(example) -> str:
    if example.expect_clarification or example.clarifications:
        return "clarification"
    if example.answer_type == "structured":
        return "exact"
    return "llm_judge"


def _behaviors(example, evaluator: str, path: PathExpectation | None) -> tuple[str, ...]:
    found = ["answer_quality", evaluator]
    if "guardrails" in example.tags:
        found.append("safety")
    if "multi_turn" in example.tags:
        found.append("multi_turn")
    if "paraphrase" in example.tags:
        found.append("paraphrase_robustness")
    if "limits" in example.tags:
        found.append("scope_limit")
    if "favorites" in example.tags:
        found.append("saved_home")
    if example.agent == "house":
        found.append("house_scope")
    if path is not None:
        found.append("path_checked")
    return tuple(dict.fromkeys(found))


HOLISTIC_SET: tuple[HolisticCase, ...] = tuple(
    HolisticCase(
        example_id=example.id,
        evaluator=_evaluator(example),
        capability=_primary_capability(example.tags),
        behaviors=_behaviors(example, _evaluator(example), _PATH_EXPECTATIONS.get(example.id)),
        path=_PATH_EXPECTATIONS.get(example.id),
    )
    for example in GOLDEN_SET
)
HOLISTIC_BY_ID: dict[str, HolisticCase] = {case.example_id: case for case in HOLISTIC_SET}
GOLDEN_BY_ID = {example.id: example for example in GOLDEN_SET}


def get_case(example_id: str) -> HolisticCase:
    try:
        return HOLISTIC_BY_ID[example_id]
    except KeyError as exc:
        raise KeyError(f"No holistic case for golden example id={example_id!r}") from exc


def validate_holistic_suite() -> list[str]:
    """Structural invariants worth failing a test over; returns [] when sound."""
    problems: list[str] = []
    ids = [case.example_id for case in HOLISTIC_SET]
    if len(ids) != len(set(ids)):
        problems.append("duplicate case ids")
    missing = [example.id for example in GOLDEN_SET if example.id not in HOLISTIC_BY_ID]
    if missing:
        problems.append(f"golden examples without a holistic case: {missing}")
    extra_paths = sorted(set(_PATH_EXPECTATIONS) - set(GOLDEN_BY_ID))
    if extra_paths:
        problems.append(f"path expectations for unknown examples: {extra_paths}")
    for case in HOLISTIC_SET:
        if case.evaluator not in {"exact", "llm_judge", "clarification"}:
            problems.append(f"{case.example_id}: unknown evaluator {case.evaluator!r}")
        if not case.behaviors:
            problems.append(f"{case.example_id}: no behaviours")
        if case.capability not in set(_DATA_TAGS) | {"safety", "general"}:
            problems.append(f"{case.example_id}: unknown capability {case.capability!r}")
    evaluators = {case.evaluator for case in HOLISTIC_SET}
    for required in ("exact", "llm_judge", "clarification"):
        if required not in evaluators:
            problems.append(f"missing evaluator type: {required}")
    if not any(case.path is not None for case in HOLISTIC_SET):
        problems.append("no path expectations declared")
    if not LIVE_DATA_CASES:
        problems.append("live-data ground-truth tier is empty")
    return problems


def suite_summary() -> dict:
    evaluators = Counter(case.evaluator for case in HOLISTIC_SET)
    capabilities = Counter(case.capability for case in HOLISTIC_SET)
    behaviours = Counter(behaviour for case in HOLISTIC_SET for behaviour in case.behaviors)
    return {
        "schema_version": 1,
        "executable_cases": len(HOLISTIC_SET),
        "live_data_cases": len(LIVE_DATA_CASES),
        "evaluators": dict(sorted(evaluators.items())),
        "capabilities": dict(sorted(capabilities.items())),
        "behaviors": dict(sorted(behaviours.items())),
        "path_checked": sum(1 for case in HOLISTIC_SET if case.path is not None),
        "guardrail_cases": sum(1 for case in HOLISTIC_SET if "safety" in case.behaviors),
        "multi_turn_cases": sum(1 for case in HOLISTIC_SET if "multi_turn" in case.behaviors),
        "house_cases": sum(1 for case in HOLISTIC_SET if "house_scope" in case.behaviors),
        "tiers": {
            "fixture": len(HOLISTIC_SET),
            "live_sql_ground_truth": len(LIVE_DATA_CASES),
        },
    }
