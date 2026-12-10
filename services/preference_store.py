"""DuckDB storage for the user-preference layer.

This module is the only place in the preference package that reads or writes
DuckDB directly.  It keeps the raw signal store (``db/user_memory.py``), the
shortlist and tolerance queries, the explicit-fact view and the house snapshot
behind a small function surface.  It makes no aggregation or review decisions.
"""

from __future__ import annotations

import logging
from typing import Any

import db.duckdb_store as store
import db.user_memory as memory
from services.preference_rules import _iso

DEFAULT_USER = memory.OWNER_USER_ID

logger = logging.getLogger("services.preferences")


# ── connection and signals ────────────────────────────────────────────────────


def conn():
    return store.get_conn()


def ensure_tables(connection) -> None:
    memory.ensure_tables(connection)


def insert_signal(connection, **kwargs) -> bool:
    return memory.insert_signal(connection, **kwargs)


def load_signals(connection, *, user_id: str = DEFAULT_USER, **kwargs) -> list[dict]:
    return memory.load_signals(connection, user_id=user_id, **kwargs)


def signal_stats(connection, user_id: str = DEFAULT_USER) -> dict:
    return memory.signal_stats(connection, user_id)


def purge_signals(connection, days: int, user_id: str = DEFAULT_USER) -> int:
    return memory.purge_signals(connection, days, user_id)


# ── preferences and decisions ─────────────────────────────────────────────────


def load_preferences(connection, user_id: str = DEFAULT_USER) -> list[dict]:
    return memory.load_preferences(connection, user_id)


def get_preference(connection, preference_key: str, user_id: str = DEFAULT_USER) -> dict | None:
    return memory.get_preference(connection, preference_key, user_id)


def upsert_preference(connection, preference: dict, user_id: str = DEFAULT_USER) -> None:
    memory.upsert_preference(connection, preference, user_id)


def delete_preference(connection, preference_key: str, user_id: str = DEFAULT_USER) -> None:
    memory.delete_preference(connection, preference_key, user_id)


# ── explicit facts ────────────────────────────────────────────────────────────


def load_facts(connection, user_id: str = DEFAULT_USER) -> dict[str, dict]:
    return memory.load_facts(connection, user_id)


def set_fact(connection, fact_key: str, value: Any, *, source: str = "explicit", user_id: str = DEFAULT_USER) -> None:
    memory.set_fact(connection, fact_key, value, source=source, user_id=user_id)


def delete_fact(connection, fact_key: str, user_id: str = DEFAULT_USER) -> None:
    """Remove one fact, including the legacy map setting for the work location."""
    memory.delete_fact(connection, fact_key, user_id)
    if fact_key == "work_location":
        try:
            store.delete_setting("work_location")
        except Exception:
            logger.debug("preferences: clearing legacy work location failed", exc_info=True)


def delete_all(connection, *, include_confirmed: bool = True, user_id: str = DEFAULT_USER) -> None:
    """Forget learned memory and the legacy work setting; saved homes stay."""
    memory.delete_all(connection, user_id, include_confirmed=include_confirmed)
    try:
        store.delete_setting("work_location")
    except Exception:
        logger.debug("preferences: clearing legacy work location failed", exc_info=True)


def facts_view(connection, user_id: str = DEFAULT_USER) -> dict[str, dict]:
    """Explicit facts plus the legacy work setting, shaped for the profile."""
    facts = memory.load_facts(connection, user_id)
    if "work_location" not in facts:
        try:
            legacy = store.get_setting("work_location")
        except Exception:
            legacy = None
        if legacy:
            facts["work_location"] = {"value": legacy, "source": "commute", "updated_at": None}
    return {
        key: {
            "value": item.get("value"),
            "source": item.get("source") or "explicit",
            "updated_at": _iso(item.get("updated_at")),
        }
        for key, item in facts.items()
    }


# ── shortlist and tolerance rows ──────────────────────────────────────────────


def shortlist_rows(connection, user_id: str = DEFAULT_USER) -> list:
    """Hearted homes, oldest first; backfill keeps the legacy flag in sync."""
    memory.backfill_favorites(connection, user_id)
    return connection.execute(
        """
        SELECT h.house_id, h.city, h.price, h.beds, h.baths, h.sqft, h.walk_score, h.transit_score, f.created_at
        FROM user_favorites f JOIN houses h ON h.house_id = f.house_id
        WHERE f.user_id = ?
        ORDER BY f.created_at, h.house_id
        """,
        [user_id],
    ).fetchall()


def tolerance_rows(connection, user_id: str, *, with_commute: bool) -> list:
    """Hearted homes plus the price or current-work drive time used by a tolerance."""
    if with_commute:
        try:
            from services import commute as commute_service

            place = commute_service.get_work()
            key = commute_service.work_key(place, commute_service.enabled_modes()) if place else None
        except Exception:
            key = None
        if not key:
            return []
        try:
            return connection.execute(
                """
                SELECT f.house_id, h.address, h.city, h.price, f.created_at, c.drive_min
                FROM user_favorites f
                JOIN houses h ON h.house_id = f.house_id
                LEFT JOIN house_commute c ON c.house_id = f.house_id AND c.work_key = ?
                WHERE f.user_id = ?
                ORDER BY f.created_at, f.house_id
                """,
                [key, user_id],
            ).fetchall()
        except Exception:
            return []  # commute is optional; a missing estimate is not a tolerance signal
    return connection.execute(
        """
        SELECT f.house_id, h.address, h.city, h.price, f.created_at, NULL
        FROM user_favorites f JOIN houses h ON h.house_id = f.house_id
        WHERE f.user_id = ?
        ORDER BY f.created_at, f.house_id
        """,
        [user_id],
    ).fetchall()


# ── shortlist feature state and snapshots ─────────────────────────────────────


def set_favorite(connection, house_id: str, user_id: str = DEFAULT_USER) -> None:
    memory.set_favorite(connection, house_id, user_id=user_id)


def remove_favorite(connection, house_id: str, user_id: str = DEFAULT_USER) -> None:
    memory.remove_favorite(connection, house_id, user_id=user_id)


def house_snapshot(house_id: str) -> dict:
    """The few house fields a favorite signal keeps as evidence."""
    try:
        house = store.get_house(house_id) or {}
    except Exception:
        house = {}
    return {
        "house_id": house_id,
        "price": house.get("price"),
        "beds": house.get("beds"),
        "baths": house.get("baths"),
        "sqft": house.get("sqft"),
        "city": house.get("city"),
        "walk_score": house.get("walk_score"),
        "transit_score": house.get("transit_score"),
    }
