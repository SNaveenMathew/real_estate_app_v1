"""Turn and UI-event capture for the preference layer.

This module turns a typed turn or an explicit UI action into an idempotent
signal.  It never raises into the request and never decides a preference.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from agents import answer_status
from services import preference_signals as signals
from services import preference_store as prefs_store
from services.preference_rules import (
    _MAP_LAYER_SIGNALS,
    _capture_enabled,
    _cfg,
    _layer_slug,
    _now,
    _slug,
)

logger = logging.getLogger("services.preferences")
DEFAULT_USER = prefs_store.DEFAULT_USER


def _rebuild() -> dict:
    """Late import: the facade owns rebuild orchestration."""
    from services.preferences import rebuild

    return rebuild()


def _maybe_rebuild() -> None:
    if _cfg("preferences_rebuild_after_signal", True):
        try:
            _rebuild()
        except Exception:
            logger.debug("preferences: rebuild after signal failed", exc_info=True)


# ── capture ───────────────────────────────────────────────────────────────────


def record_turn(
    *,
    question: str,
    agent_key: str,
    session_id: str | None = None,
    turn_id: str | None = None,
    plan: Any = None,
    metadata: dict | None = None,
    user_id: str = DEFAULT_USER,
) -> dict | None:
    """Capture one chat turn as evidence.  Never raises into the turn."""
    if not _capture_enabled():
        return None
    meta = metadata or {}
    status = str(meta.get("answer_status") or "").strip().lower()
    # A refusal, an empty result or a failure is not evidence of interest.  A degraded success (the validator
    # rebuilt a correct answer from the rows) still is: the user received an answer about the filters they used.
    if status and status != answer_status.OK and not answer_status.is_degraded(status):
        return None
    try:
        facts = signals.facts_from_turn(question or "", agent_key, plan, meta)
        payload = facts.as_payload(question or "", agent_key)
        if not (
            payload["filter_keys"]
            or payload["theme_keys"]
            or payload["layer_keys"]
            or payload["semantic_keys"]
            or payload["house_tools"]
        ):
            return None
        session = session_id or f"day:{_now().date().isoformat()}"
        if turn_id:
            key = f"turn:{agent_key}:{turn_id}"
        else:
            digest = hashlib.sha1(
                f"{agent_key}|{session}|{(question or '')[:500]}|{','.join(payload['semantic_keys'])}".encode()
            ).hexdigest()[:16]
            key = f"turn:{agent_key}:{digest}"
        inserted = prefs_store.insert_signal(
            prefs_store.conn(),
            user_id=user_id,
            idempotency_key=key,
            kind="turn",
            payload=payload,
            session_id=session,
            agent_key=agent_key,
            turn_id=turn_id,
        )
        if inserted:
            _maybe_rebuild()
        return payload if inserted else None
    except Exception:
        logger.debug("preferences: turn capture failed", exc_info=True)
        return None


def record_event(
    kind: str,
    payload: dict,
    *,
    idempotency_key: str,
    session_id: str | None = None,
    turn_id: str | None = None,
    rebuild_after: bool = True,
    user_id: str = DEFAULT_USER,
) -> bool:
    """Capture a UI action (favorite, view, commute, route).  Never raises."""
    if not _capture_enabled():
        return False
    try:
        inserted = prefs_store.insert_signal(
            prefs_store.conn(),
            user_id=user_id,
            idempotency_key=idempotency_key,
            kind=kind,
            payload=payload,
            session_id=session_id,
            agent_key=kind,
            turn_id=turn_id,
        )
        if inserted and rebuild_after:
            _maybe_rebuild()
        return inserted
    except Exception:
        logger.debug("preferences: event capture failed (%s)", kind, exc_info=True)
        return False


def record_favorite(house_id: str, is_favorite: bool, *, user_id: str = DEFAULT_USER) -> bool:
    """Update the shortlist and append an auditable favorite signal."""
    try:
        conn = prefs_store.conn()
        if is_favorite:
            prefs_store.set_favorite(conn, house_id, user_id)
        else:
            prefs_store.remove_favorite(conn, house_id, user_id)
        # The shortlist is feature state and must keep tracking even while
        # capture is switched off; only the audit signal is optional.
        key = f"favorite:{house_id}:{int(bool(is_favorite))}:{_now().strftime('%Y%m%d%H%M%S%f')}"
        return record_event(
            "favorite_added" if is_favorite else "favorite_removed",
            {"is_favorite": bool(is_favorite), "snapshot": prefs_store.house_snapshot(house_id)},
            idempotency_key=key,
            user_id=user_id,
        )
    except Exception:
        logger.debug("preferences: favorite capture failed", exc_info=True)
        return False


def record_house_view(house_id: str, *, user_id: str = DEFAULT_USER) -> bool:
    """One view per house per day; a view is weak evidence, so it never rebuilds by itself."""
    return record_event(
        "house_viewed",
        {"house_id": house_id},
        idempotency_key=f"view:{house_id}:{_now().date().isoformat()}",
        rebuild_after=False,
        user_id=user_id,
    )


def record_commute(place: Any, *, user_id: str = DEFAULT_USER) -> bool:
    """The work anchor is a profile fact and the strongest explicit commute signal."""
    try:
        value = place.as_dict() if hasattr(place, "as_dict") else dict(place or {})
    except Exception:
        value = {}
    try:
        prefs_store.set_fact(prefs_store.conn(), "work_location", value, source="commute", user_id=user_id)
    except Exception:
        logger.debug("preferences: work fact failed", exc_info=True)
    key = f"commute:{value.get('lat')}:{value.get('lon')}"
    return record_event(
        "commute_set",
        {
            "agent": "app",
            "theme_keys": ["theme:commute"],
            "layer_keys": ["layer:commute"],
            "work_label": str(value.get("label") or "")[:200],
        },
        idempotency_key=key,
        user_id=user_id,
    )


def clear_work_fact(*, user_id: str = DEFAULT_USER) -> None:
    try:
        prefs_store.delete_fact(prefs_store.conn(), "work_location", user_id)
    except Exception:
        logger.debug("preferences: clearing work fact failed", exc_info=True)


def record_route(mode: str, *, start: str, end: str, city: str = "", user_id: str = DEFAULT_USER) -> bool:
    theme = "theme:transit" if mode == "transit" else "theme:bikeability"
    layer = "layer:transit" if mode == "transit" else "layer:bike"
    key = f"route:{mode}:{_slug(start)}:{_slug(end)}:{_now().date().isoformat()}"
    return record_event(
        "route_requested",
        {
            "agent": "app",
            "mode": mode,
            "start": str(start)[:200],
            "end": str(end)[:200],
            "city": str(city)[:120],
            "theme_keys": [theme],
            "layer_keys": [layer],
        },
        idempotency_key=key,
        user_id=user_id,
    )


def record_layer_use(
    layer_name: str,
    *,
    session_id: str | None = None,
    idempotency_key: str | None = None,
    user_id: str = DEFAULT_USER,
) -> bool:
    """One map layer turned on is one observation of the data the user wants.

    The base Houses layer is the map itself, not a data choice, so it is ignored.
    One observation per layer per day is enough: toggling a layer on and off
    repeatedly is not independent evidence.
    """
    name = _layer_slug(layer_name)
    if not name or name == "houses":
        return False
    theme, layer = _MAP_LAYER_SIGNALS.get(name, (None, name))
    return record_event(
        "map_layer_enabled",
        {
            "agent": "app",
            "layer": name,
            "theme_keys": [f"theme:{theme}"] if theme else [],
            "layer_keys": [f"layer:{layer}"],
        },
        idempotency_key=idempotency_key or f"layer:{name}:{_now().date().isoformat()}",
        session_id=session_id,
        user_id=user_id,
    )
