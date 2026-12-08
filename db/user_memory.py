"""Durable user memory: identity, raw signals and the learned preference layer.

Why this is a separate module
-----------------------------
Session memory (``services/session_memory.py``) is deliberately short-lived: 20
exchanges per scope and a 30-day purge.  It cannot answer "what does this person
usually look for", because it forgets and because a question is not a preference.
This module adds the durable half:

* ``users`` — the owner key.  v1 has one row, but every personal table is keyed
  by ``user_id`` so a second user is additive rather than a migration.
* ``user_signals`` — append-only evidence.  A turn stores the *typed plan* the
  deterministic planner already built (concepts, tables, filters, entities),
  never the question text.  UI actions store a small, event-specific payload.
* ``user_preferences`` — derived, reviewable statements about recurring
  behaviour.  Nothing here is applied until the user confirms it, and a
  confirmed preference is never demoted by a rebuild.
* ``user_favorites`` — the user's shortlist.  ``houses.is_favorite`` remains the
  UI's fast flag; this table is the per-user, attributable copy.
* ``user_profile_facts`` — the few slow, explicit facts (work location,
  household).  They transfer between searches; criteria do not.

The split matters: signals are evidence, preferences are conclusions.  The
engine (``services/preferences.py``) is the only writer of conclusions, and it
is deterministic so the same evidence always produces the same profile.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

OWNER_USER_ID = "owner"
OWNER_DISPLAY_NAME = "Owner"

PREFERENCE_STATUSES = ("suggested", "confirmed", "dismissed")

_DDL = [
    """CREATE TABLE IF NOT EXISTS users (
        user_id      VARCHAR PRIMARY KEY,
        display_name VARCHAR,
        created_at   TIMESTAMP NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS user_signals (
        user_id         VARCHAR,
        signal_id       VARCHAR,
        idempotency_key VARCHAR NOT NULL,
        session_id      VARCHAR,
        agent_key       VARCHAR,
        turn_id         VARCHAR,
        kind            VARCHAR NOT NULL,
        payload_json    VARCHAR NOT NULL DEFAULT '{}',
        ts              TIMESTAMP NOT NULL,
        PRIMARY KEY (user_id, signal_id)
    )""",
    """CREATE TABLE IF NOT EXISTS user_preferences (
        user_id          VARCHAR,
        preference_key   VARCHAR,
        kind             VARCHAR NOT NULL,
        label            VARCHAR NOT NULL,
        value_json       VARCHAR NOT NULL DEFAULT '{}',
        status           VARCHAR NOT NULL,
        source           VARCHAR NOT NULL DEFAULT 'observed',
        confidence       DOUBLE NOT NULL DEFAULT 0,
        occurrences      INTEGER NOT NULL DEFAULT 0,
        sessions         INTEGER NOT NULL DEFAULT 0,
        days             INTEGER NOT NULL DEFAULT 0,
        first_seen_at    TIMESTAMP,
        last_seen_at     TIMESTAMP,
        updated_at       TIMESTAMP,
        decided_at       TIMESTAMP,
        suppressed_until TIMESTAMP,
        evidence_json    VARCHAR NOT NULL DEFAULT '[]',
        PRIMARY KEY (user_id, preference_key)
    )""",
    """CREATE TABLE IF NOT EXISTS user_favorites (
        user_id    VARCHAR,
        house_id   VARCHAR,
        note       VARCHAR,
        created_at TIMESTAMP NOT NULL,
        PRIMARY KEY (user_id, house_id)
    )""",
    """CREATE TABLE IF NOT EXISTS user_profile_facts (
        user_id    VARCHAR,
        fact_key   VARCHAR,
        value_json VARCHAR NOT NULL,
        source     VARCHAR NOT NULL DEFAULT 'explicit',
        updated_at TIMESTAMP NOT NULL,
        PRIMARY KEY (user_id, fact_key)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_user_signals_ts ON user_signals (user_id, ts)",
    "CREATE INDEX IF NOT EXISTS idx_user_signals_kind ON user_signals (user_id, kind)",
    "CREATE INDEX IF NOT EXISTS idx_user_preferences_status ON user_preferences (user_id, status)",
]


def utcnow() -> datetime:
    """Naive UTC, matching the TIMESTAMP columns this module writes."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def ensure_tables(conn) -> None:
    """Create every personal table (idempotent), then make sure the owner exists."""
    for stmt in _DDL:
        conn.execute(stmt)
    ensure_owner(conn)


def ensure_owner(conn, user_id: str = OWNER_USER_ID) -> str:
    """The owner row exists; v1 returns a constant, but no query hardcodes it."""
    conn.execute(
        "INSERT INTO users (user_id, display_name, created_at) VALUES (?, ?, ?) "
        "ON CONFLICT (user_id) DO NOTHING",
        [user_id, OWNER_DISPLAY_NAME, utcnow()],
    )
    return user_id


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _loads(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def signal_id(user_id: str, idempotency_key: str) -> str:
    return hashlib.sha1(f"{user_id}\x00{idempotency_key}".encode()).hexdigest()[:24]


def insert_signal(
    conn,
    *,
    user_id: str,
    idempotency_key: str,
    kind: str,
    payload: dict,
    session_id: str | None = None,
    agent_key: str | None = None,
    turn_id: str | None = None,
    ts: datetime | None = None,
) -> bool:
    """Append one signal; a replayed idempotency key writes nothing and returns False."""
    ensure_owner(conn, user_id)
    sid = signal_id(user_id, idempotency_key)
    before = conn.execute(
        "SELECT COUNT(*) FROM user_signals WHERE user_id = ? AND signal_id = ?", [user_id, sid]
    ).fetchone()
    if before and int(before[0] or 0):
        return False
    conn.execute(
        "INSERT INTO user_signals "
        "(user_id, signal_id, idempotency_key, session_id, agent_key, turn_id, kind, payload_json, ts) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [user_id, sid, idempotency_key, session_id, agent_key, turn_id, kind, _json(payload), ts or utcnow()],
    )
    return True


def load_signals(
    conn,
    *,
    user_id: str = OWNER_USER_ID,
    since: datetime | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Signals oldest-first, optionally inside a window.  Payloads are decoded."""
    sql = (
        "SELECT signal_id, idempotency_key, session_id, agent_key, turn_id, kind, payload_json, ts "
        "FROM user_signals WHERE user_id = ?"
    )
    params: list[Any] = [user_id]
    if since is not None:
        sql += " AND ts >= ?"
        params.append(since)
    sql += " ORDER BY ts ASC, signal_id ASC"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()
    return [
        {
            "signal_id": row[0],
            "idempotency_key": row[1],
            "session_id": row[2],
            "agent_key": row[3],
            "turn_id": row[4],
            "kind": row[5],
            "payload": _loads(row[6], {}),
            "ts": row[7],
        }
        for row in rows
    ]


def count_signals(conn, user_id: str = OWNER_USER_ID) -> int:
    row = conn.execute("SELECT COUNT(*) FROM user_signals WHERE user_id = ?", [user_id]).fetchone()
    return int((row or (0,))[0] or 0)


def signal_stats(conn, user_id: str = OWNER_USER_ID) -> dict:
    """Cheap profile counters: one aggregate query, no payload decoding.

    A session is the explicit browser/session id when present, else the day the
    signal arrived — the same fallback ``services/preferences._session_of`` uses.
    """
    row = conn.execute(
        """
        SELECT COUNT(*),
               COUNT(DISTINCT COALESCE(session_id, strftime(ts, '%Y-%m-%d'))),
               MAX(ts)
        FROM user_signals WHERE user_id = ?
        """,
        [user_id],
    ).fetchone()
    return {
        "signals": int((row or (0,))[0] or 0),
        "sessions": int((row or (0, 0))[1] or 0),
        "last_signal_at": (row or (None, None, None))[2],
    }


def upsert_preference(conn, preference: dict, user_id: str = OWNER_USER_ID) -> None:
    """Write one derived preference.  The caller decides status and preserves decisions."""
    conn.execute(
        """
        INSERT OR REPLACE INTO user_preferences (
            user_id, preference_key, kind, label, value_json, status, source,
            confidence, occurrences, sessions, days, first_seen_at, last_seen_at,
            updated_at, decided_at, suppressed_until, evidence_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            user_id,
            preference["preference_key"],
            preference["kind"],
            preference["label"],
            _json(preference.get("value") or {}),
            preference["status"],
            preference.get("source") or "observed",
            float(preference.get("confidence") or 0.0),
            int(preference.get("occurrences") or 0),
            int(preference.get("sessions") or 0),
            int(preference.get("days") or 0),
            preference.get("first_seen_at"),
            preference.get("last_seen_at"),
            preference.get("updated_at") or utcnow(),
            preference.get("decided_at"),
            preference.get("suppressed_until"),
            _json(preference.get("evidence") or []),
        ],
    )


def load_preferences(conn, user_id: str = OWNER_USER_ID, status: str | None = None) -> list[dict]:
    sql = (
        "SELECT preference_key, kind, label, value_json, status, source, confidence, occurrences, "
        "sessions, days, first_seen_at, last_seen_at, updated_at, decided_at, suppressed_until, evidence_json "
        "FROM user_preferences WHERE user_id = ?"
    )
    params: list[Any] = [user_id]
    if status:
        sql += " AND status = ?"
        params.append(status)
    rows = conn.execute(sql, params).fetchall()
    out = [
        {
            "preference_key": row[0],
            "kind": row[1],
            "label": row[2],
            "value": _loads(row[3], {}),
            "status": row[4],
            "source": row[5],
            "confidence": float(row[6] or 0.0),
            "occurrences": int(row[7] or 0),
            "sessions": int(row[8] or 0),
            "days": int(row[9] or 0),
            "first_seen_at": row[10],
            "last_seen_at": row[11],
            "updated_at": row[12],
            "decided_at": row[13],
            "suppressed_until": row[14],
            "evidence": _loads(row[15], []),
        }
        for row in rows
    ]
    out.sort(key=lambda p: (-p["confidence"], -p["occurrences"], p["preference_key"]))
    return out


def get_preference(conn, preference_key: str, user_id: str = OWNER_USER_ID) -> dict | None:
    return next(
        (p for p in load_preferences(conn, user_id) if p["preference_key"] == preference_key),
        None,
    )


def delete_preference(conn, preference_key: str, user_id: str = OWNER_USER_ID) -> None:
    conn.execute(
        "DELETE FROM user_preferences WHERE user_id = ? AND preference_key = ?",
        [user_id, preference_key],
    )


def delete_preferences_except(conn, keep_keys: Iterable[str], user_id: str = OWNER_USER_ID) -> int:
    keep = set(keep_keys)
    removed = 0
    for pref in load_preferences(conn, user_id):
        if pref["preference_key"] in keep:
            continue
        if pref["status"] == "confirmed":
            continue
        conn.execute(
            "DELETE FROM user_preferences WHERE user_id = ? AND preference_key = ?",
            [user_id, pref["preference_key"]],
        )
        removed += 1
    return removed


def set_fact(conn, fact_key: str, value: Any, *, source: str = "explicit", user_id: str = OWNER_USER_ID) -> None:
    ensure_owner(conn, user_id)
    conn.execute(
        "INSERT OR REPLACE INTO user_profile_facts (user_id, fact_key, value_json, source, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        [user_id, fact_key, _json(value), source, utcnow()],
    )


def delete_fact(conn, fact_key: str, user_id: str = OWNER_USER_ID) -> None:
    conn.execute("DELETE FROM user_profile_facts WHERE user_id = ? AND fact_key = ?", [user_id, fact_key])


def load_facts(conn, user_id: str = OWNER_USER_ID) -> dict[str, dict]:
    rows = conn.execute(
        "SELECT fact_key, value_json, source, updated_at FROM user_profile_facts WHERE user_id = ? "
        "ORDER BY fact_key",
        [user_id],
    ).fetchall()
    return {
        row[0]: {"value": _loads(row[1], None), "source": row[2], "updated_at": row[3]}
        for row in rows
    }


def favorite_house_ids(conn, user_id: str = OWNER_USER_ID) -> list[str]:
    rows = conn.execute(
        "SELECT house_id FROM user_favorites WHERE user_id = ? ORDER BY created_at, house_id",
        [user_id],
    ).fetchall()
    return [row[0] for row in rows]


def set_favorite(conn, house_id: str, *, note: str = "", user_id: str = OWNER_USER_ID) -> None:
    ensure_owner(conn, user_id)
    conn.execute(
        "INSERT OR REPLACE INTO user_favorites (user_id, house_id, note, created_at) "
        "VALUES (?, ?, ?, COALESCE((SELECT created_at FROM user_favorites WHERE user_id = ? AND house_id = ?), ?))",
        [user_id, house_id, note, user_id, house_id, utcnow()],
    )


def remove_favorite(conn, house_id: str, user_id: str = OWNER_USER_ID) -> None:
    conn.execute("DELETE FROM user_favorites WHERE user_id = ? AND house_id = ?", [user_id, house_id])


def backfill_favorites(conn, user_id: str = OWNER_USER_ID, *, force: bool = False) -> int:
    """Copy the legacy global ``houses.is_favorite`` flag into the personal shortlist once.

    The app shipped with one global flag; a user who had already hearted houses
    should not have to heart them again for preferences to see a shortlist.  The
    copy is idempotent and never removes a user's own row.
    """
    ensure_owner(conn, user_id)
    marker = f"user_favorites_backfill_v1:{user_id}"
    if not force:
        try:
            if conn.execute("SELECT 1 FROM app_settings WHERE key = ?", [marker]).fetchone():
                return 0
        except Exception:
            pass  # app_settings is created with the schema; a missing table simply skips the marker
    before = conn.execute("SELECT COUNT(*) FROM user_favorites WHERE user_id = ?", [user_id]).fetchone()
    conn.execute(
        "INSERT INTO user_favorites (user_id, house_id, note, created_at) "
        "SELECT ?, house_id, '', ? FROM houses WHERE COALESCE(is_favorite, FALSE) "
        "ON CONFLICT (user_id, house_id) DO NOTHING",
        [user_id, utcnow()],
    )
    after = conn.execute("SELECT COUNT(*) FROM user_favorites WHERE user_id = ?", [user_id]).fetchone()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO app_settings (key, value_json) VALUES (?, ?)",
            [marker, '"done"'],
        )
    except Exception:
        pass
    return int((after or (0,))[0] or 0) - int((before or (0,))[0] or 0)


def purge_signals(conn, days: int = 365, user_id: str = OWNER_USER_ID) -> int:
    """Delete evidence older than the retention window; confirmed decisions stay."""
    if days <= 0:
        return 0
    cutoff = utcnow() - timedelta(days=days)
    before = conn.execute(
        "SELECT COUNT(*) FROM user_signals WHERE user_id = ? AND ts < ?", [user_id, cutoff]
    ).fetchone()
    conn.execute("DELETE FROM user_signals WHERE user_id = ? AND ts < ?", [user_id, cutoff])
    return int((before or (0,))[0] or 0)


def delete_all(conn, user_id: str = OWNER_USER_ID, *, include_confirmed: bool = True) -> None:
    """Forget learned personal data; saved homes are explicit and stay.

    ``user_favorites`` mirrors the map's hearts.  Deleting only the preference
    copy would make the Preferences panel disagree with the map, so the caller
    keeps the favorites and re-derives their shortlist.  The shared analytical
    tables and the catalog are untouched.
    """
    conn.execute("DELETE FROM user_signals WHERE user_id = ?", [user_id])
    conn.execute("DELETE FROM user_profile_facts WHERE user_id = ?", [user_id])
    if include_confirmed:
        conn.execute("DELETE FROM user_preferences WHERE user_id = ?", [user_id])
    else:
        conn.execute("DELETE FROM user_preferences WHERE user_id = ? AND status <> 'confirmed'", [user_id])
