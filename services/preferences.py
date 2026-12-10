"""User-level preferences: the small public service.

Storage is ``preference_store``, capture is ``preference_capture``, analysis is
``preference_signals``, review is ``preference_review``, decisions are
``preference_decisions``, the two application seams are ``preference_defaults``
and the HTTP surface is ``api/preferences.py``.  This module only composes them
and keeps the public names that routes, agents, main.py and tests import.
"""

from __future__ import annotations

from services import preference_signals as signals
from services import preference_store as prefs_store
from services.preference_capture import (
    clear_work_fact,
    record_commute,
    record_event,
    record_favorite,
    record_house_view,
    record_layer_use,
    record_route,
    record_turn,
)
from services.preference_decisions import (
    confirm,
    delete_all,
    delete_fact,
    dismiss,
    reset,
    set_fact,
)
from services.preference_defaults import apply_confirmed_defaults, prompt_context
from services.preference_review import profile
from services.preference_rules import _as_dt, _cfg, _enabled, _now

DEFAULT_USER = prefs_store.DEFAULT_USER


def purge(days: int | None = None, *, user_id: str = DEFAULT_USER) -> int:
    window = int(days if days is not None else _cfg("preferences_signal_retention_days", 365) or 365)
    return prefs_store.purge_signals(prefs_store.conn(), window, user_id)


# ── rebuild ───────────────────────────────────────────────────────────────────


# ── rebuild ───────────────────────────────────────────────────────────────────


def rebuild(user_id: str = DEFAULT_USER) -> dict:
    """Recompute preferences from evidence.  Idempotent; never demotes a decision."""
    if not _enabled():
        return {"enabled": False, "signals": 0, "preferences": 0}
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    signal_rows = prefs_store.load_signals(conn, user_id=user_id)
    existing = {p["preference_key"]: p for p in prefs_store.load_preferences(conn, user_id)}

    candidates = signals.build_candidates(signal_rows, existing, conn, user_id)
    merged = signals.merge_decisions(candidates, existing)

    for pref in merged:
        prefs_store.upsert_preference(conn, pref, user_id)

    keep = {p["preference_key"] for p in merged}
    now = _now()
    for key, prev in existing.items():
        if key in keep:
            continue
        if prev["status"] == "confirmed":
            continue  # a user decision outlives the evidence that suggested it
        if (
            prev["status"] == "dismissed"
            and _as_dt(prev.get("suppressed_until"))
            and _as_dt(prev.get("suppressed_until")) > now
        ):
            continue
        prefs_store.delete_preference(conn, key, user_id)

    prefs = prefs_store.load_preferences(conn, user_id)
    return {
        "enabled": True,
        "signals": len(signal_rows),
        "preferences": len(prefs),
        "suggested": sum(1 for p in prefs if p["status"] == "suggested"),
        "confirmed": sum(1 for p in prefs if p["status"] == "confirmed"),
    }


__all__ = [
    "DEFAULT_USER",
    "apply_confirmed_defaults",
    "clear_work_fact",
    "confirm",
    "delete_all",
    "delete_fact",
    "dismiss",
    "profile",
    "prompt_context",
    "purge",
    "rebuild",
    "record_commute",
    "record_event",
    "record_favorite",
    "record_house_view",
    "record_layer_use",
    "record_route",
    "record_turn",
    "reset",
    "set_fact",
]
