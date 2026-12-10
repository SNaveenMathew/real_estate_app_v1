"""The two application seams for confirmed preferences.

Confirmed preferences may (a) appear as precedence-aware prompt context and
(b) fill one unstated city or ZIP on an individual-house ranking query.  Both
seams are deliberately narrow; everything else stays a reviewable suggestion.
"""

from __future__ import annotations

from typing import Any

from services import preference_store as prefs_store
from services.preference_rules import _cfg, _enabled, _mentions_other_area


def prompt_context(user_id: str = prefs_store.DEFAULT_USER) -> str:
    """A short, precedence-aware block for the agents' system prompts.

    Confirmed preferences only: a suggestion is a question for the user, not an
    instruction to the model.  The block explicitly forbids adding filters,
    metrics or numbers, so it cannot become a second planning channel.
    """
    if not _enabled() or not _cfg("preferences_context_enabled", True):
        return ""
    try:
        confirmed = [p for p in prefs_store.load_preferences(prefs_store.conn(), user_id) if p["status"] == "confirmed"]
    except Exception:
        return ""
    if not confirmed:
        return ""
    lines = [
        "USER PREFERENCES (confirmed by the user; DEFAULTS ONLY - the current request always wins).",
        "Use these only to interpret ambiguous wording, choose a presentation, or decide what is worth mentioning.",
        "Never add them as filters, metrics, SQL clauses, thresholds or numbers the user did not ask for in this turn.",
    ]
    for pref in confirmed[:8]:
        lines.append(f"- {pref['label']} ({pref['kind']})")
    return "\n".join(lines)


def _is_candidate_house_query(plan: Any, request: str) -> bool:
    """The plan's own intent decides, not the absence of a phrase.

    Only a question that selects or ranks individual houses can inherit an area
    default.  Counts, averages, comparisons, grouped geography questions and
    any question that already names a place stay untouched.
    """
    tables = {str(t).lower() for t in (getattr(plan, "required_tables", None) or [])}
    if "houses" not in tables:
        return False
    if any("house_id" in str(f).lower() for f in (getattr(plan, "scope_filters", None) or [])):
        return False
    question_type = str(getattr(plan, "question_type", "") or "").lower()
    if question_type in {"aggregation", "comparison"}:
        return False
    operation = str(getattr(plan, "operation", "") or "").lower()
    if operation in {"avg", "sum", "count", "median", "min", "max", "membership"}:
        return False
    grouping = {str(g).lower() for g in (getattr(plan, "grouping", None) or [])}
    if any(
        g.startswith(("houses.city", "houses.zip", "houses.county", "census_msa.name", "place_boundaries"))
        for g in grouping
    ):
        return False
    if list(getattr(plan, "resolved_entities", None) or []):
        return False
    for fragment in list(getattr(plan, "entity_filters", None) or []) + list(getattr(plan, "filters", None) or []):
        low = str(fragment).lower()
        if any(
            column in low
            for column in (
                "houses.city",
                "houses.zip",
                "houses.tract_fips",
                "census_msa.name",
                "cbsa_counties.county_name",
            )
        ):
            return False
    keys = {str(k).lower() for k in (getattr(plan, "semantic_keys", None) or [])}
    if keys and not any(key.startswith("house") for key in keys) and tables != {"houses"}:
        return False
    return True


def apply_confirmed_defaults(plan: Any, request: str = "", user_id: str = prefs_store.DEFAULT_USER) -> list[str]:
    """Fill an *unstated* area on a house-ranking query from a confirmed preference.

    This is the only place a preference changes a query, and it is deliberately
    narrow: one confirmed city or ZIP, individual-house ranking only, no named
    place anywhere in the plan.  Everything else remains context.
    """
    if not _enabled() or not _cfg("preferences_apply_defaults", True):
        return []
    if not _is_candidate_house_query(plan, request):
        return []
    try:
        confirmed = [
            p
            for p in prefs_store.load_preferences(prefs_store.conn(), user_id)
            if p["status"] == "confirmed" and p["preference_key"].startswith(("filter:city:", "filter:zip:"))
        ]
    except Exception:
        return []
    applied: list[str] = []
    request_low = (request or "").lower()
    for pref in sorted(confirmed, key=lambda p: -float(p.get("confidence") or 0)):
        value = (pref.get("value") or {}).get("value")
        if not value:
            continue
        value = str(value)
        if value.lower() in request_low:
            continue  # the current request names it: it is explicit, not a default
        if _mentions_other_area(request, value):
            return []  # the user named a different place; keep it, not the default
        column = "city" if pref["preference_key"].startswith("filter:city:") else "zip"
        fragments = [str(f).lower() for f in (getattr(plan, "entity_filters", None) or [])]
        if any(f"houses.{column}" in f for f in fragments):
            continue
        if getattr(plan, "entity_filters", None) is None:
            plan.entity_filters = []
        if getattr(plan, "resolved_entities", None) is None:
            plan.resolved_entities = []
        escaped = value.replace("'", "''")
        fragment = f"houses.{column} = '{escaped}'"
        entity = {
            "entity_type": column,
            "table": "houses",
            "column": column,
            "value": value,
            "domain": f"house_{column}",
        }
        plan.entity_filters.append(fragment)
        plan.resolved_entities.append(entity)
        # Capture must not learn this as a fresh user preference: it is the
        # system applying a decision, not evidence about the person.  The tool
        # evidence strips these exact additions before the signal is written.
        plan._preference_default_fragments = list(getattr(plan, "_preference_default_fragments", []) or []) + [fragment]
        plan._preference_default_entities = list(getattr(plan, "_preference_default_entities", []) or []) + [entity]
        plan._preference_defaults_applied = list(getattr(plan, "_preference_defaults_applied", []) or []) + [
            pref["preference_key"]
        ]
        plan.entities = sorted(set(getattr(plan, "entities", None) or []) | {column})
        applied.append(pref["preference_key"])
        break  # one area default is enough; stacking ZIP and city would over-narrow
    return applied
