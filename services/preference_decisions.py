"""Decision policy for the preference layer.

Confirm, dismiss, reset and the fact commands write the user's explicit choices.
They return the same review payload the panel reads and never rewrite evidence.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from services import preference_signals as signals
from services import preference_store as prefs_store
from services.preference_capture import record_event
from services.preference_review import profile
from services.preference_rules import _as_dt, _as_number, _cfg, _now, _pref_number

logger = logging.getLogger("services.preferences")
DEFAULT_USER = prefs_store.DEFAULT_USER


def _run_rebuild(user_id: str = DEFAULT_USER) -> dict:
    """Late import: the facade owns rebuild orchestration."""
    from services.preferences import rebuild

    return rebuild(user_id)


# ── review and read model ─────────────────────────────────────────────────────


def _rebuild_quietly(user_id: str = DEFAULT_USER) -> None:
    """Refresh derived suggestions without turning a saved decision into an HTTP error."""
    try:
        _run_rebuild(user_id)
    except Exception:
        logger.debug("preferences: rebuild after confirm failed", exc_info=True)


def _confirm_tolerance(conn, pref: dict, *, user_id: str) -> dict:
    """Accept a tolerance by widening the underlying budget/commute filter."""
    data = dict(pref.get("value") or {})
    criterion_key = str(data["criterion_key"])
    suggested = _as_number(data.get("suggested"))
    if suggested is None:
        raise KeyError(pref["preference_key"])
    target = prefs_store.get_preference(conn, criterion_key, user_id)
    current_limit = _pref_number(target)
    now = _now()

    # The stated limit moved above the old suggestion while the card was open.
    # There is nothing to widen; drop the stale card and let rebuild re-evaluate.
    if current_limit is not None and suggested <= current_limit:
        prefs_store.delete_preference(conn, pref["preference_key"], user_id)
        _rebuild_quietly(user_id)
        return profile(user_id)

    value = dict((target or {}).get("value") or {})
    metric = criterion_key.split(":", 1)[1]
    value["metric"] = metric
    value["median"] = suggested
    prior_max = _as_number(value.get("max"))
    value["max"] = max(prior_max, suggested) if prior_max is not None else suggested
    if _as_number(value.get("min")) is None:
        value["min"] = suggested
    if "value" in value and not isinstance(value.get("value"), dict):
        value["value"] = suggested
    samples = [n for n in (_as_number(v) for v in (value.get("samples") or [])) if n is not None]
    value["samples"] = sorted(set(samples) | {suggested})[-12:]
    label, _ = signals.label_for_filter(criterion_key, [suggested])

    if target:
        updated = {
            **target,
            "label": label,
            "value": value,
            "status": "confirmed",
            "source": "confirmed",
            "decided_at": now,
            "suppressed_until": None,
            "updated_at": now,
        }
    else:
        updated = {
            "preference_key": criterion_key,
            "kind": "filter",
            "label": label,
            "value": value,
            "status": "confirmed",
            "source": "confirmed",
            "confidence": float(pref.get("confidence") or 0),
            "occurrences": int(pref.get("occurrences") or 0),
            "sessions": 1,
            "days": int(pref.get("days") or 1),
            "first_seen_at": pref.get("first_seen_at"),
            "last_seen_at": pref.get("last_seen_at"),
            "decided_at": now,
            "suppressed_until": None,
            "updated_at": now,
            "evidence": list(pref.get("evidence") or []),
            "agents": ["shortlist"],
        }
    prefs_store.upsert_preference(conn, updated, user_id)
    prefs_store.delete_preference(conn, pref["preference_key"], user_id)
    record_event(
        "preference_confirmed",
        {
            "agent": "app",
            "preference_key": pref["preference_key"],
            "criterion_key": criterion_key,
            "value": value,
            "tolerance": True,
        },
        idempotency_key=f"confirm:{pref['preference_key']}:{now.isoformat()}",
        rebuild_after=False,
        user_id=user_id,
    )
    _rebuild_quietly(user_id)
    return profile(user_id)


def confirm(preference_key: str, value: Any = None, *, user_id: str = DEFAULT_USER) -> dict:
    """Confirm a suggestion; a confirmed preference is durable until reset or deletion."""
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    pref = prefs_store.get_preference(conn, preference_key, user_id)
    if not pref:
        raise KeyError(preference_key)
    if pref["kind"] == "tolerance":
        data = pref.get("value") or {}
        if (
            data.get("criterion_key") in ("filter:max_price", "filter:max_commute_drive")
            and _as_number(data.get("suggested")) is not None
        ):
            return _confirm_tolerance(conn, pref, user_id=user_id)
    current = dict(pref.get("value") or {})
    if value is not None:
        if isinstance(value, dict):
            current.update(value)
        elif pref["kind"] == "filter" and preference_key.startswith(("filter:city:", "filter:zip:")):
            current["value"] = str(value)
        else:
            current["value"] = value
    now = _now()
    updated = {
        **pref,
        "value": current,
        "status": "confirmed",
        "source": "confirmed",
        "decided_at": now,
        "suppressed_until": None,
        "updated_at": now,
    }
    prefs_store.upsert_preference(conn, updated, user_id)
    record_event(
        "preference_confirmed",
        {"agent": "app", "preference_key": preference_key, "criterion_key": preference_key, "value": current},
        idempotency_key=f"confirm:{preference_key}:{now.isoformat()}",
        rebuild_after=False,
        user_id=user_id,
    )
    # Confirming a budget or commute limit is the input a tolerance compares
    # against, so derive that suggestion immediately instead of waiting for the
    # next chat turn or a manual re-scan.
    if preference_key in ("filter:max_price", "filter:max_commute_drive"):
        _rebuild_quietly(user_id)
    return profile(user_id)


def dismiss(preference_key: str, days: int | None = None, *, user_id: str = DEFAULT_USER) -> dict:
    """Dismiss a suggestion for a cooling-off window (the evidence stays, the nagging stops)."""
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    pref = prefs_store.get_preference(conn, preference_key, user_id)
    if not pref:
        raise KeyError(preference_key)
    window = int(days if days is not None else _cfg("preferences_dismiss_days", 180) or 180)
    now = _now()
    updated = {
        **pref,
        "status": "dismissed",
        "source": pref.get("source") or "observed",
        "decided_at": now,
        "suppressed_until": now + timedelta(days=max(window, 0)),
        "updated_at": now,
    }
    prefs_store.upsert_preference(conn, updated, user_id)
    record_event(
        "preference_dismissed",
        {"agent": "app", "preference_key": preference_key, "criterion_key": preference_key, "days": window},
        idempotency_key=f"dismiss:{preference_key}:{now.isoformat()}",
        rebuild_after=False,
        user_id=user_id,
    )
    return profile(user_id)


def reset(preference_key: str | None = None, *, include_confirmed: bool = False, user_id: str = DEFAULT_USER) -> dict:
    """Undo a decision (or every decision) and let the evidence speak again."""
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    if preference_key:
        prefs_store.delete_preference(conn, preference_key, user_id)
        _run_rebuild(user_id)
    else:
        for pref in prefs_store.load_preferences(conn, user_id):
            if pref["status"] == "confirmed" and not include_confirmed:
                continue
            prefs_store.delete_preference(conn, pref["preference_key"], user_id)
        _run_rebuild(user_id)
    return profile(user_id)


def set_fact(fact_key: str, value: Any, *, source: str = "explicit", user_id: str = DEFAULT_USER) -> dict:
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    prefs_store.set_fact(conn, fact_key, value, source=source, user_id=user_id)
    return profile(user_id)


def delete_fact(fact_key: str, *, user_id: str = DEFAULT_USER) -> dict:
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    prefs_store.delete_fact(conn, fact_key, user_id)
    return profile(user_id)


def delete_all(*, include_confirmed: bool = True, user_id: str = DEFAULT_USER) -> dict:
    """Forget learned preferences, facts and evidence; explicit saved homes stay.

    The shortlist is re-derived from the favorites that remain, so the map's
    hearts and the Preferences panel cannot disagree after a forget.
    """
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    prefs_store.delete_all(conn, include_confirmed=include_confirmed, user_id=user_id)
    try:
        _run_rebuild(user_id)
    except Exception:
        logger.debug("preferences: rebuild after forget failed", exc_info=True)
    return profile(user_id)
