"""Review model for the user-preference layer.

Turns stored preferences into the JSON the Preferences panel reads: status
groups, evidence, confidence labels and the summary blocks.  It reads storage
and formats; it never decides or writes a preference.
"""

from __future__ import annotations

from datetime import date, datetime

from services import preference_store as prefs_store
from services.preference_rules import (
    _as_dt,
    _cfg,
    _confidence_label,
    _enabled,
    _human_age,
    _iso,
    _now,
)


def _public(pref: dict) -> dict:
    evidence = [
        {k: (_iso(v) if isinstance(v, (datetime, date)) else v) for k, v in item.items()}
        for item in pref.get("evidence") or []
        if isinstance(item, dict)
    ]
    kind = pref["kind"]
    if kind == "shortlist":
        why = f"Across {pref['occurrences']} saved homes you hearted."
    elif kind == "tolerance":
        why = str((pref.get("value") or {}).get("summary") or "A stated limit and your hearted homes disagree.")
    elif kind == "bundle":
        why = f"These appeared together in {pref['occurrences']} searches across {pref['sessions']} sessions."
    else:
        why = (
            f"Seen in {pref['occurrences']} searches across {pref['sessions']} sessions "
            f"({pref['days']} {'day' if pref['days'] == 1 else 'days'}); "
            f"last {_human_age(pref.get('last_seen_at')) or 'recently'}."
        )
    applies = None
    if (
        kind == "filter"
        and pref["status"] == "confirmed"
        and (pref["preference_key"].startswith("filter:city:") or pref["preference_key"].startswith("filter:zip:"))
    ):
        applies = "Fills an unstated area on new house-ranking questions."
    return {
        "key": pref["preference_key"],
        "kind": kind,
        "kind_label": {
            "filter": "Filter",
            "theme": "Theme",
            "layer": "Data layer",
            "shortlist": "Shortlist",
            "tolerance": "Tolerance",
            "bundle": "Combination",
        }.get(kind, "Preference"),
        "label": pref["label"],
        "value": pref.get("value") or {},
        "status": pref["status"],
        "source": pref.get("source"),
        "confidence": round(float(pref.get("confidence") or 0), 4),
        "confidence_label": _confidence_label(float(pref.get("confidence") or 0)),
        "occurrences": int(pref.get("occurrences") or 0),
        "sessions": int(pref.get("sessions") or 0),
        "days": int(pref.get("days") or 0),
        "first_seen_at": _iso(pref.get("first_seen_at")),
        "last_seen_at": _iso(pref.get("last_seen_at")),
        "decided_at": _iso(pref.get("decided_at")),
        "suppressed_until": _iso(pref.get("suppressed_until")),
        "why": why,
        "applies_to": applies,
        "evidence": evidence,
    }


def profile(user_id: str = prefs_store.DEFAULT_USER) -> dict:
    """The whole reviewable profile: facts, summary, and every preference by status."""
    conn = prefs_store.conn()
    prefs_store.ensure_tables(conn)
    prefs = prefs_store.load_preferences(conn, user_id)
    public = [_public(p) for p in prefs]
    confirmed = [p for p in public if p["status"] == "confirmed"]
    suggested = [p for p in public if p["status"] == "suggested"]
    now = _now()
    dismissed = [
        p
        for p in public
        if p["status"] == "dismissed"
        and (not p.get("suppressed_until") or (_as_dt(p["suppressed_until"]) or now) > now)
    ]
    facts = prefs_store.facts_view(conn, user_id)

    def top(kind: str, limit: int = 3) -> list[dict]:
        pool = confirmed + suggested
        return [p for p in pool if p["kind"] == kind][:limit]

    active = confirmed + suggested
    search_profile = next((p for p in active if p["key"] == "bundle:search_profile"), None)
    stats = prefs_store.signal_stats(conn, user_id)
    return {
        "user_id": user_id,
        "generated_at": _iso(_now()),
        "facts": facts,
        "work_location": facts.get("work_location", {}).get("value"),
        "summary": {
            "search_profile": search_profile["label"] if search_profile else None,
            "top_filters": top("filter"),
            "top_themes": top("theme"),
            "top_layers": top("layer"),
            "shortlist": top("shortlist"),
            "tolerances": top("tolerance"),
            "combinations": [p for p in active if p["kind"] == "bundle" and p["key"] != "bundle:search_profile"][:3],
        },
        "confirmed": confirmed,
        "suggested": suggested,
        "dismissed": dismissed,
        "stats": {
            "signals": stats["signals"],
            "sessions": stats["sessions"],
            "last_signal_at": _iso(stats["last_signal_at"]),
            "preferences": len(public),
        },
        "thresholds": {
            "occurrences": int(_cfg("preferences_min_occurrences", 3) or 3),
            "sessions": int(_cfg("preferences_min_sessions", 2) or 2),
        },
        "enabled": _enabled(),
    }
