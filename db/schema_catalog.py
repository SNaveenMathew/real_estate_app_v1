"""Unified data-model catalog: the single contract the planner, SQL agent and chats read.

There is ONE catalog.  Built-in sources (Redfin, NRI, Census, sold homes, crime, bike) and
datasets added later through the Data page are the same kind of object: rows in the
``catalog_*`` tables of the application's DuckDB database (see ``db/catalog_store.py``).
``db/catalog_seed.py`` only *seeds* the built-in rows on first run and refreshes them on
upgrade (unless you edited them); after that the store is the source of truth and this
module is a thin, in-memory view over it.  Adding a data source therefore never requires
editing this file.

The catalog is deliberately *not* a routing table.  It describes facts that are true of the
physical model: tables, fields, grain, aliases, operations, entity domains and join
relationships.  The planner composes these facts into a query plan; it does not contain
domain-specific question branches.

Compatibility
-------------
``TABLES``, ``RELATIONSHIPS``, ``SEMANTIC_GLOSSARY`` and ``ENTITY_DOMAINS`` are still
importable module attributes, but they are now *live containers*: they load lazily from the
store on first access, are refreshed **in place** by ``reload()`` (so anything that already
holds a reference keeps seeing current data), and reload automatically when the DuckDB
connection changes (e.g. the evaluation harness pointing at a fixture database).
"""

from __future__ import annotations

import json
import re
import threading
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator

import db.duckdb_store as store
from db import catalog_store
from db.catalog_model import (
    ColumnNote,
    TableMeta,
    Relationship,
    EntityDomain,
    _concept,
    _op,
    COUNT,
    AVG,
    SUM,
    MEDIAN,
    MIN,
    MAX,
    RANK_DESC,
    RANK_ASC,
)
from db.catalog_seed import NRI_HAZARD_COLUMNS  # fixed hazard-code -> label map (not per-source metadata)
from db import entity_lexicon, text_match
from db.common import quote_literal


DOMAIN_LABELS = {
    "housing": "Housing",
    "geography": "Geography",
    "risk": "Hazard risk",
    "sales": "Sales",
    "safety": "Crime and safety",
    "mobility": "Mobility",
    "environment": "Environment",
    "demographics": "Demographics",
    "other": "Other",
    "system": "System",
}


# ---------------------------------------------------------------------------
# Live registry (loaded from the catalog store)
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_STATE: dict[str, Any] = {"loaded": False, "generation": -1, "version": 0, "tx_depth": 0}
# Caches that memoise on catalog state subscribe here instead of being invalidated by hand at
# every call site: ``reload()`` is the one place that knows the registry changed.
_RELOAD_LISTENERS: list = []


def on_reload(callback) -> None:
    """Run ``callback`` after every successful ``reload()`` (idempotent by identity)."""
    with _LOCK:
        if callback not in _RELOAD_LISTENERS:
            _RELOAD_LISTENERS.append(callback)


_TABLES: dict[str, TableMeta] = {}
_RELATIONSHIPS: list[Relationship] = []
_GLOSSARY: dict[str, dict] = {}
_ENTITY_DOMAINS: list[EntityDomain] = []


def __getattr__(name: str):
    """PEP 562: keep the historical module attributes, backed by the live registry."""
    if name == "TABLES":
        _ensure()
        return _TABLES
    if name == "RELATIONSHIPS":
        _ensure()
        return _RELATIONSHIPS
    if name == "SEMANTIC_GLOSSARY":
        _ensure()
        return _GLOSSARY
    if name == "ENTITY_DOMAINS":
        _ensure()
        return _ENTITY_DOMAINS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _tables() -> dict[str, TableMeta]:
    _ensure()
    return _TABLES


def _relationships() -> list[Relationship]:
    _ensure()
    return _RELATIONSHIPS


def _glossary() -> dict[str, dict]:
    _ensure()
    return _GLOSSARY


def _entity_domains() -> list[EntityDomain]:
    _ensure()
    return _ENTITY_DOMAINS


def _ensure() -> None:
    # A closed connection means the database may be about to change (e.g. the evaluation harness closes it
    # and points settings.duckdb_path at a fixture DB), so reload through a fresh connection.
    if _STATE["loaded"] and store.is_connected() and _STATE["generation"] == store.connection_generation():
        return
    reload()


def _json(value: Any, default: Any) -> Any:
    if value is None or value == "":
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def reload() -> str:
    """Rebuild the in-memory registry from the catalog store, in place."""
    with _LOCK:
        conn = store.get_conn()
        data = catalog_store.load_all(conn)

        notes: dict[str, list[ColumnNote]] = {}
        for c in data["columns"]:
            notes.setdefault(c["table_name"], []).append(
                ColumnNote(
                    column=c["column_name"],
                    note=c.get("note") or "",
                    role=c.get("role") or "",
                    unit=c.get("unit") or "",
                    source_name=c.get("source_name") or "",
                )
            )

        tables: dict[str, TableMeta] = {}
        for r in data["tables"]:
            tables[r["name"]] = TableMeta(
                name=r["name"],
                description=r.get("description") or "",
                setup_hint=r.get("setup_hint") or "",
                filter_hint=r.get("filter_hint") or "",
                column_notes=tuple(notes.get(r["name"], ())),
                hidden_columns=tuple(_json(r.get("hidden_columns"), [])),
                agent_visible=bool(r.get("agent_visible")),
                grain=r.get("grain") or "",
                default_filter=r.get("default_filter") or "",
                domain=r.get("domain") or "other",
                origin=r.get("origin") or "builtin",
                dataset_id=r.get("dataset_id") or "",
                source_key=r.get("source_key") or "",
                source_citation=r.get("source_citation") or "",
                vintage=r.get("vintage") or "",
                as_of_date=r.get("as_of_date") or "",
                licence=r.get("licence") or "",
                freshness_sla_days=r.get("freshness_sla_days"),
            )

        rels = [
            Relationship(
                left_table=r["left_table"],
                left_expr=r["left_expr"],
                right_table=r["right_table"],
                right_expr=r["right_expr"],
                note=r.get("note") or "",
                cardinality=r.get("cardinality") or "",
                confidence=r.get("confidence") or "high",
                bridge=bool(r.get("bridge")),
                preferred=bool(r.get("preferred")),
                grain_effect=r.get("grain_effect") or "",
                transform=_json(r.get("transform_json"), {}),
                scope=_json(r.get("scope_json"), {}),
                origin=r.get("origin") or "builtin",
                dataset_id=r.get("dataset_id") or "",
            )
            for r in data["relationships"]
            if r["left_table"] in tables and r["right_table"] in tables
        ]

        glossary: dict[str, dict] = {}
        for r in data["concepts"]:
            item = _json(r.get("definition"), {})
            if not item or any(t not in tables for t in item.get("tables", [])):
                continue
            item.setdefault("origin", r.get("origin") or "builtin")
            item.setdefault("dataset_id", r.get("dataset_id") or "")
            glossary[r["key"]] = item

        domains = [
            EntityDomain(
                name=r["name"],
                table=r["table_name"],
                column=r["column_name"],
                entity_type=r["entity_type"],
                description=r.get("description") or "",
                display_column=r.get("display_column") or None,
                match_mode=r.get("match_mode") or "exact_or_prefix",
                preferred_for=tuple(_json(r.get("preferred_for"), [])),
                origin=r.get("origin") or "builtin",
                dataset_id=r.get("dataset_id") or "",
            )
            for r in data["entity_domains"]
            if r["table_name"] in tables
        ]

        _TABLES.clear()
        _TABLES.update(tables)
        _RELATIONSHIPS[:] = rels
        _GLOSSARY.clear()
        _GLOSSARY.update(glossary)
        _ENTITY_DOMAINS[:] = domains
        _STATE.update(loaded=True, generation=store.connection_generation(), version=int(data["version"]))
        for callback in list(_RELOAD_LISTENERS):
            try:
                callback()  # a stale cache must never make reload() fail
            except Exception:
                pass
        return f"{_STATE['generation']}:{_STATE['version']}"


def catalog_version() -> str:
    """Changes whenever the catalog changes (or the DB connection is replaced)."""
    _ensure()
    return f"{_STATE['generation']}:{_STATE['version']}"


# ---------------------------------------------------------------------------
# Unified mutation API (built-in and uploaded sources use the same calls)
# ---------------------------------------------------------------------------


@contextmanager
def catalog_transaction() -> Iterator[None]:
    """Group physical DDL and catalog writes into one atomic change.

    The registry reloads once, after the outermost transaction ends, so the chats never see
    a half-applied change.  Standalone ``register_*`` calls are each their own transaction.
    """
    conn = store.get_conn()
    with _LOCK:
        outermost = _STATE["tx_depth"] == 0
        _STATE["tx_depth"] += 1
        if outermost:
            conn.execute("BEGIN")
        try:
            yield
            if outermost:
                catalog_store.bump_version(conn)
                conn.execute("COMMIT")
        except BaseException:
            if outermost:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
            raise
        finally:
            _STATE["tx_depth"] -= 1
            if outermost:
                reload()


def _write(fn) -> None:
    with catalog_transaction():
        fn(store.get_conn())


def register_table(
    meta: TableMeta,
    *,
    columns: Iterable[dict] = (),
    origin: str = "upload",
    dataset_id: str = "",
    domain: str | None = None,
    user_modified: bool = False,
) -> None:
    cols = [dict(c) for c in columns]
    _write(
        lambda conn: catalog_store.upsert_table(
            conn, meta, columns=cols, origin=origin, dataset_id=dataset_id, domain=domain, user_modified=user_modified
        )
    )


def register_relationship(
    rel: Relationship,
    *,
    origin: str = "upload",
    dataset_id: str = "",
    evidence: dict | None = None,
    status: str = "approved",
) -> None:
    _write(
        lambda conn: catalog_store.upsert_relationship(
            conn, rel, origin=origin, dataset_id=dataset_id, evidence=evidence or {}, status=status
        )
    )


def revoke_relationship(rel_key: str, reason: str = "") -> bool:
    result: dict[str, bool] = {}

    def _do(conn):
        result["ok"] = catalog_store.set_relationship_status(conn, rel_key, "revoked", reason)

    _write(_do)
    return bool(result.get("ok"))


def register_concept(key: str, definition: dict, *, origin: str = "upload", dataset_id: str = "") -> None:
    _write(lambda conn: catalog_store.upsert_concept(conn, key, definition, origin=origin, dataset_id=dataset_id))


def register_entity_domain(domain: EntityDomain, *, origin: str = "upload", dataset_id: str = "") -> None:
    _write(lambda conn: catalog_store.upsert_entity_domain(conn, domain, origin=origin, dataset_id=dataset_id))


def retire_dataset_objects(dataset_id: str) -> dict:
    counts: dict[str, int] = {}

    def _do(conn):
        counts.update(catalog_store.retire_dataset(conn, dataset_id))

    _write(_do)
    return counts


def update_table_description(name: str, description: str) -> None:
    """Edit a table description; marks the row user-modified so a seed refresh never overwrites it."""
    _write(lambda conn: catalog_store.update_table_field(conn, name, "description", description))


# ---------------------------------------------------------------------------
# Join-expression helper (shared by the SQL compiler and the House Chat link plan)
# ---------------------------------------------------------------------------


def qualify_join_expr(table: str, expr: str) -> str:
    """Table-qualify every bare column reference in a relationship-key expr.

    Most catalog relationships key on a single bare column, where a plain
    f"{table}.{expr}" prefix is correct. A few key on a compound expression
    instead - e.g. "state_fips || county_fips" (concatenation) or
    "LEFT(tract_fips, 5)" (a function call) - and naively prefixing the whole string
    only qualifies the first token.  Qualify each bare identifier individually instead,
    leaving SQL function names (identifier immediately followed by '(') and
    already-qualified references untouched.
    """

    def _replace(match: re.Match) -> str:
        token = match.group(0)
        if expr[match.end() : match.end() + 1] == "(":
            return token  # function name, e.g. LEFT( - not a column
        return f"{table}.{token}"

    # Leave double-quoted identifiers alone: ``"city"`` is one identifier, and prefixing inside
    # the quotes would produce ``"houses.city"`` (a single, nonexistent column name).
    parts = re.split(r'("(?:[^"]|"")*")', expr)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<!\.)\b[A-Za-z_][A-Za-z0-9_]*\b", _replace, parts[i])
    return "".join(parts)


def relationship_scope_sql(rel: Relationship) -> list[str]:
    """Extra, already-qualified ON predicates that make ``rel`` true at its catalog grain.

    A key equality alone is not always the relationship the catalog means: the Zillow
    series are one row per region *per month* and hold several geography levels.  The
    scope keeps those relationships at the level/period the notes describe instead of
    multiplying every house by hundreds of monthly observations.
    """
    scope = getattr(rel, "scope", None) or {}
    return [str(x).strip() for x in scope.get("on", ()) if str(x).strip()]


# ---------------------------------------------------------------------------
# Views for the chats and the Data page
# ---------------------------------------------------------------------------


def _direct_links(table: str, limit: int = 3) -> str:
    out = []
    for r in _relationships():
        if table in (r.left_table, r.right_table):
            out.append(f"{r.left_table}.{r.left_expr} = {r.right_table}.{r.right_expr}")
    return "; ".join(out[:limit])


def added_datasets_briefing(limit: int = 12) -> str:
    """One compact block for the General Chat prompt describing user-added datasets (or '')."""
    rows = [m for m in _tables().values() if m.agent_visible and m.origin != "builtin"]
    if not rows:
        return ""
    lines = ["USER-ADDED DATASETS (approved on the Data page; query them like any other table):"]
    for m in sorted(rows, key=lambda x: x.name)[:limit]:
        links = _direct_links(m.name)
        lines.append(
            f"- {m.name}: {m.description} grain={m.grain or 'unspecified'}; "
            + (f"joins: {links}" if links else "no approved joins yet")
        )
    return "\n".join(lines)


def house_link_plan(table: str) -> dict | None:
    """SQL that returns the rows of ``table`` linked to ONE house via approved relationships.

    Built purely from the relationship graph (bridge tables allowed), so a dataset linked to
    houses directly, or only via ``nri_tracts``/``census_tracts``, is handled the same way.
    Returns ``{"sql": ..., "join_text": ...}`` (one ``?`` parameter: the house_id) or None.
    """
    tables = _tables()
    if "houses" not in tables or table not in tables or table == "houses":
        return None
    rels = relationship_path({"houses", table})
    if not rels:
        return None
    connected = {"houses"}
    joins: list[str] = []
    remaining = list(rels)
    progressed = True
    while remaining and progressed:
        progressed = False
        for rel in list(remaining):
            if rel.left_table in connected and rel.right_table not in connected:
                new = rel.right_table
            elif rel.right_table in connected and rel.left_table not in connected:
                new = rel.left_table
            else:
                continue
            on = (
                f"{qualify_join_expr(rel.left_table, rel.left_expr)} = "
                f"{qualify_join_expr(rel.right_table, rel.right_expr)}"
            )
            scope = relationship_scope_sql(rel)
            if scope:
                on += " AND " + " AND ".join(scope)
            joins.append(f"JOIN {new} ON {on}")
            connected.add(new)
            remaining.remove(rel)
            progressed = True
    if table not in connected:
        return None
    sql = f"SELECT {table}.* FROM houses " + " ".join(joins) + " WHERE houses.house_id = ? LIMIT 25"
    join_text = "; ".join(f"{r.left_table}.{r.left_expr} = {r.right_table}.{r.right_expr}" for r in rels)
    return {"sql": sql, "join_text": join_text}


def house_linked_datasets() -> list[dict]:
    """User-added, agent-visible tables that can be reached from a house via the join graph."""
    out = []
    for m in sorted(_tables().values(), key=lambda x: x.name):
        if not m.agent_visible or m.origin == "builtin" or m.name == "houses":
            continue
        plan = house_link_plan(m.name)
        if not plan:
            continue
        aliases: list[str] = []
        for item in _glossary().values():
            if m.name in item.get("tables", []) and item.get("aliases"):
                aliases.append(item["aliases"][0])
        out.append(
            {
                "name": m.name,
                "description": m.description,
                "grain": m.grain,
                "join": plan["join_text"],
                "measures": aliases[:4],
            }
        )
    return out


def _data_sources_for(table: str) -> list[str]:
    """Keys of built-in data sources (see services/data_sources.py) that feed this
    table, for the Data page's inspector to offer a "download latest + upload"
    control when the table is selected. Lazy import: data_sources builds its
    registry from live config at import time and isn't otherwise on the
    schema_catalog import path."""
    try:
        from services import data_sources

        return data_sources.sources_for_table(table)
    except Exception:
        return []


def describe_catalog() -> dict:
    """The unified catalog as plain JSON for the Data page's schema map."""
    _ensure()
    conn = store.get_conn()
    rel_meta = {r["rel_key"]: r for r in catalog_store.relationship_meta(conn)}
    counts: dict[str, int] = {}
    concepts = []
    for key, item in _GLOSSARY.items():
        for t in item.get("tables", []):
            counts[t] = counts.get(t, 0) + 1
        concepts.append(
            {
                "key": key,
                "tables": item.get("tables", []),
                "aliases": item.get("aliases", []),
                "description": item.get("description", ""),
                "origin": item.get("origin", "builtin"),
                "columns": item.get("columns", []),
            }
        )
    tables = []
    for name, m in _TABLES.items():
        notes = {n.column: n for n in m.column_notes}
        cols = []
        for cname, ctype in _live_columns(name):
            if cname in m.hidden_columns:
                continue
            n = notes.get(cname)
            cols.append(
                {
                    "name": cname,
                    "type": ctype,
                    "note": n.note if n else "",
                    "role": n.role if n else "",
                    "unit": n.unit if n else "",
                    "source_name": n.source_name if n else "",
                }
            )
        tables.append(
            {
                "name": name,
                "description": m.description,
                "grain": m.grain,
                "domain": m.domain or "other",
                "origin": m.origin,
                "dataset_id": m.dataset_id,
                "agent_visible": m.agent_visible,
                "rows": _row_count(name),
                "columns": cols,
                "concepts": counts.get(name, 0),
                "data_sources": _data_sources_for(name),
            }
        )
    rels = []
    for r in _RELATIONSHIPS:
        meta = rel_meta.get(r.key(), {})
        rels.append(
            {
                "key": r.key(),
                "left_table": r.left_table,
                "left_expr": r.left_expr,
                "right_table": r.right_table,
                "right_expr": r.right_expr,
                "cardinality": r.cardinality,
                "confidence": r.confidence,
                "bridge": r.bridge,
                "preferred": r.preferred,
                "note": r.note,
                "grain_effect": r.grain_effect,
                "transform": r.transform,
                "origin": r.origin,
                "dataset_id": r.dataset_id,
                "approved_at": str(meta.get("approved_at") or ""),
                "evidence": _json(meta.get("evidence"), {}),
            }
        )
    return {
        "version": catalog_version(),
        "domains": [{"key": k, "label": v} for k, v in DOMAIN_LABELS.items()],
        "tables": tables,
        "relationships": rels,
        "concepts": concepts,
        "entity_domains": [
            {
                "name": d.name,
                "table": d.table,
                "column": d.column,
                "entity_type": d.entity_type,
                "description": d.description,
                "origin": d.origin,
            }
            for d in _ENTITY_DOMAINS
        ],
    }


# ---------------------------------------------------------------------------
# Planner support (unchanged logic; reads the live registry)
# ---------------------------------------------------------------------------

REQUEST_INTENTS = [
    {"name": "comparison", "aliases": ["compare", "comparison", "versus", "vs", "tradeoff"]},
    {
        "name": "ranking",
        "aliases": ["rank", "ranking", "top", "highest", "lowest", "largest", "smallest", "best", "worst"],
    },
    {
        "name": "aggregation",
        "aliases": ["how many", "count", "number of", "average", "avg", "mean", "median", "total", "sum"],
    },
]


def _normalize(text: str) -> str:
    return text_match.normalize(text)


# Phrase matching is token-level and cached per request text (db/text_match.py), so the planner's cost no longer
# grows with the number of aliases or live entity values.  Semantics match the regex these replaced exactly.
def _alias_spans(text: str, alias: str):
    return text_match.phrase_spans(text, alias)


def _alias_matches(text: str, alias: str) -> bool:
    return text_match.has_phrase(text, alias)


# Concepts PROPOSED by the semantic fallback (agents/semantic_fallback.py) for the current request.  They are held in a
# ContextVar - set by code around one call, never by a model - and appear in ``semantic_matches`` exactly as if an alias
# had matched, so the planner, the entity resolver and the context builder all agree without any argument plumbing.
_FORCED_CONCEPTS: ContextVar = ContextVar("forced_concepts", default=())


@contextmanager
def forcing_concepts(keys):
    token = _FORCED_CONCEPTS.set(tuple(keys))
    try:
        yield
    finally:
        _FORCED_CONCEPTS.reset(token)


_PROTECTED_TYPO_WORDS = frozenset(
    """
    which where about under above other these those their there could would should being having every
    first order market metro metros dataset available using across between before after during inside
    outside through loaded saved recorded nearby recent cities states county tracts areas biggest
    cheapest priciest weather people living reside within miles square atlantis
    """.split()
)
_TYPO_VOCAB_CACHE: tuple[tuple[int, int, str, int], frozenset[str]] | None = None


def _typo_vocabulary() -> frozenset[str]:
    """Cached vocabulary of domain concept tokens (>=5 chars) + live entity place tokens."""
    global _TYPO_VOCAB_CACHE
    glossary = _glossary()
    domains = _entity_domains()
    sig = (len(glossary), len(domains), catalog_version(), int(store.connection_generation()))
    if _TYPO_VOCAB_CACHE is not None and _TYPO_VOCAB_CACHE[0] == sig:
        return _TYPO_VOCAB_CACHE[1]
    words: set[str] = set()
    for item in glossary.values():
        for alias in item.get("aliases", ()):
            words.update(w for w in _normalize(alias).split() if len(w) >= 5)
        for term_list in (item.get("required_terms", ()), item.get("excluded_terms", ())):
            for term in term_list:
                words.update(w for w in _normalize(term).split() if len(w) >= 5)
        for op in item.get("operations", ()):
            for alias in op.get("aliases", ()):
                words.update(w for w in _normalize(alias).split() if len(w) >= 5)
    # Include live entity words for city/MSA/county names (avoid multi-million/huge boundary scans).
    for d in domains:
        if d.match_mode == "exact" or d.table in {"zcta_boundaries", "place_boundaries"}:
            continue
        for val in _fetch_values(d.table, d.column, limit=1000):
            prefix = val.split(",", 1)[0]
            words.update(w for w in _normalize(prefix).split() if len(w) >= 5)
    vocab = frozenset(words)
    _TYPO_VOCAB_CACHE = (sig, vocab)
    return vocab


def normalize_query_typos(query: str) -> tuple[str, bool]:
    """Return ``(normalized_text, changed)`` with bounded single-edit typo recovery on unknown words."""
    vocab = _typo_vocabulary()
    return text_match.repair_typos(query, vocab, protected=_PROTECTED_TYPO_WORDS)


def semantic_matches(query: str) -> list[dict]:
    repaired_text, repaired = normalize_query_typos(query)
    text = repaired_text if repaired else _normalize(query)
    entity_query = repaired_text if repaired else query
    hits = []
    entity_checks: dict[tuple, bool] = {}  # one lookup per distinct requirement per call
    for key, item in _glossary().items():
        matches = []
        for alias in item.get("aliases", []):
            matches.extend((len(alias.split()), start, end, alias) for start, end, _ in _alias_spans(text, alias))
        if not matches:
            continue
        required_terms = item.get("required_terms", [])
        if required_terms and not all(_alias_matches(text, term) for term in required_terms):
            continue
        excluded_terms = item.get("excluded_terms", [])
        if any(_alias_matches(text, term) for term in excluded_terms):
            continue
        # ``requires_entity``: the concept only applies when the request names a live value of one of these entity
        # types (e.g. a metro area). Lets a concept use natural phrasing ("population of ...") without capturing
        # unrelated questions that merely contain the words. Evaluated only after an alias already matched.
        needs = item.get("requires_entity")
        if needs:
            needs_key = tuple(sorted(needs))
            if needs_key not in entity_checks:
                entity_checks[needs_key] = request_has_entity(entity_query, needs)
            if not entity_checks[needs_key]:
                continue
        specificity = max(m[0] for m in matches)
        hits.append((specificity, len(matches), key, item, [(m[1], m[2]) for m in matches]))
    hits.sort(key=lambda x: (-x[0], -x[1], x[2]))
    # Declared precedence. A concept may list ``overrides``: other concepts whose phrase sits inside one of
    # its own longer phrases (e.g. "walkability index" over "walkability"). It is honored only when EVERY
    # phrase the overridden concept matched lies inside a phrase the overriding concept matched, so a
    # question that also uses the shorter phrase on its own still selects both. Without this, adding a
    # dataset whose alias extends an existing alias would silently pull the old concept's tables and
    # null-policy filters into every question that uses the new phrase.
    spans_by_key = {h[2]: h[4] for h in hits}
    overridden = set()
    for h in hits:
        for other in h[3].get("overrides", []):
            if other in spans_by_key and all(
                any(s2 <= s1 and e1 <= e2 and (e2 - s2) > (e1 - s1) for s2, e2 in h[4])
                for s1, e1 in spans_by_key[other]
            ):
                overridden.add(other)
    hits = [h for h in hits if h[2] not in overridden]
    # Known-gap concepts (``"gap": True``) declare topics the data does NOT cover. They yield to any real concept
    # that matched overlapping words, so loading a dataset that covers the topic silences the gap on its own.
    real_spans = [span for h in hits if not h[3].get("gap") for span in h[4]]
    hits = [
        h
        for h in hits
        if not h[3].get("gap") or not any(s1 < e2 and s2 < e1 for s1, e1 in h[4] for s2, e2 in real_spans)
    ]
    # Suppress generic inventory if a more-specific sale/history concept is matched.
    specific_keys = {
        h[2]
        for h in hits
        if h[0] >= 2 or h[2] in {"sold_price", "arms_length_sale", "history", "nri_overall_risk", "nri_riverine_flood"}
    }
    out = []
    for spec, count, key, item, _spans in hits:
        if key == "house_inventory" and any(k in specific_keys for k in {"sold_price", "arms_length_sale", "history"}):
            continue
        row = dict(item)
        row["key"] = key
        row["match_score"] = spec * 10 + count
        out.append(row)
    forced = _FORCED_CONCEPTS.get()
    if forced:  # proposed by the semantic fallback: valid keys only, once each
        have = {r["key"] for r in out}
        glossary = _glossary()
        for key in forced:
            if key in glossary and key not in have:
                row = dict(glossary[key])
                row["key"] = key
                row["match_score"] = 0
                out.append(row)
                have.add(key)
    return out


def match_request_intents(query: str) -> list[dict]:
    t = _normalize(query)
    hits = []
    for item in REQUEST_INTENTS:
        score = max((len(a.split()) for a in item["aliases"] if _alias_matches(t, a)), default=0)
        if score:
            hits.append((score, item))
    hits.sort(key=lambda x: -x[0])
    return [i for _, i in hits]


def tables_mentioned_in_text(query: str) -> list[str]:
    t = _normalize(query)
    return [name for name in _tables() if _alias_matches(t, name.replace("_", " "))]


def list_table_names(agent_visible_only: bool = True) -> list[str]:
    return sorted(n for n, m in _tables().items() if not agent_visible_only or m.agent_visible)


def _live_columns(table_name: str):
    try:
        df = store.query(f"DESCRIBE {table_name}")
        return [(str(r[0]), str(r[1])) for r in df.itertuples(index=False, name=None)]
    except Exception:
        return []


def _row_count(table_name: str) -> int:
    try:
        df = store.query(f"SELECT COUNT(*) AS n FROM {table_name}")
        return int(df.iloc[0, 0]) if not df.empty else 0
    except Exception:
        return 0


def availability_report():
    counts = {t: _row_count(t) for t in list_table_names()}
    lines = ["Live data availability:"] + [f"- {t}: {n} rows" for t, n in counts.items()]
    return "\n".join(lines), counts


def _fetch_values(table: str, column: str, limit: int = 5000):
    # Boundary names/codes are high-cardinality but deliberately bounded: unlike a 12M-row
    # ZHVI label column, a national ZCTA or Place table is small enough to resolve an exact
    # ZIP or city-limit entity without truncating the value list at 5,000.
    if table in {"zcta_boundaries", "place_boundaries"}:
        limit = max(limit, 50_000)
    try:
        df = store.query(
            f"SELECT DISTINCT {column} AS value FROM {table} WHERE {column} IS NOT NULL LIMIT {int(limit)}"
        )
        return [str(v) for v in df["value"].tolist()]
    except Exception:
        return []


def _value_exists(table: str, column: str, value: str) -> bool:
    if not re.match(r"^[A-Za-z_]\w*$", table) or not re.match(r"^[A-Za-z_]\w*$", column):
        return False
    try:
        return not store.query(f"SELECT 1 FROM {table} WHERE {column} = ? LIMIT 1", [value]).empty
    except Exception:
        return False


# Match modes that compare request text with the live VALUES of a column.  "exact" domains (tract FIPS) are resolved
# only by the literal-number pass, so the value loop skips them entirely (no per-value work, no database fetch).
_VALUE_MATCH_MODES = ("exact_or_prefix", "prefix", "components")


def _literal_tract_entities(domains, query: str) -> list[dict]:
    """Tract FIPS are unambiguous 11-digit literals and are resolved first."""
    out = []
    for d in domains:
        if d.entity_type == "tract_fips":
            for fips in re.findall(r"\b\d{11}\b", query):
                # Do not rely on _fetch_values: it stops at 5,000 distinct values, so a valid
                # tract later in a national census table would be reported as unknown.
                if _value_exists(d.table, d.column, fips):
                    out.append(
                        {
                            "entity_type": d.entity_type,
                            "table": d.table,
                            "column": d.column,
                            "value": fips,
                            "domain": d.name,
                            "score": 100,
                        }
                    )
    return out


_PLACE_NAME_STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those there here
    how what when where which who why many much more most some any all each every
    no not other same such as at by for from in into of on onto over under with without
    within about after before during across inside outside between through to up down
    city town village borough township place limits boundary area zip zcta transit route routes
    """.split()
)


def _value_entities(d: EntityDomain, values, t: str, msa_context: bool) -> list[dict]:
    """``exact_or_prefix`` / ``prefix`` matching of normalized request text ``t`` against live values."""
    out = []
    for value in values:
        nv = _normalize(value)
        # Census Place names include ordinary English words ("Many" is a real place).
        # A grammatical word in a question is not a place reference; without this, a
        # "how many ... city limits" question anchors both Pittsburgh and Many.
        if d.name == "place_name" and nv in _PLACE_NAME_STOPWORDS:
            continue
        if d.match_mode == "exact_or_prefix":
            if _alias_matches(t, nv):
                out.append(
                    {
                        "entity_type": d.entity_type,
                        "table": d.table,
                        "column": d.column,
                        "value": value,
                        "domain": d.name,
                        "score": 80,
                    }
                )
        else:
            # Stored display value may be 'Pittsburgh, PA Metro Area'; a query token 'Pittsburgh' matches the leading label.
            raw_prefix = value.split(",", 1)[0].strip()
            prefix = _normalize(raw_prefix)
            if prefix and (_alias_matches(t, prefix) or _alias_matches(t, nv)):
                out.append(
                    {
                        "entity_type": d.entity_type,
                        "table": d.table,
                        "column": d.column,
                        "value": value,
                        "domain": d.name,
                        "score": 95 if msa_context else 55,
                    }
                )
    return out


def _component_entities(d: EntityDomain, values, query: str, with_phrase: bool = False) -> list[dict]:
    """``components`` matching (db/entity_lexicon.py): any city of a "City-City, ST" label, optionally state-qualified.

    A phrase that fits several labels is flagged ``ambiguous`` on every candidate rather than guessed.  The user's
    ``phrase`` is attached only when it is needed (ambiguity, guidance messages) so that the entities - and therefore
    the plan text shown to the SQL model - are identical to the ones ``prefix`` matching produced whenever the same
    places are recognized.
    """
    out = []
    for m in entity_lexicon.find(entity_lexicon.get_lexicon(d.name, values), query):
        for value in m.values:
            e = {
                "entity_type": d.entity_type,
                "table": d.table,
                "column": d.column,
                "value": value,
                "domain": d.name,
                "score": 95 if m.tier <= 1 else 90,
            }
            if with_phrase or m.ambiguous:
                e["phrase"] = m.display
            if m.ambiguous:
                e["ambiguous"] = True
                e["ambiguous_with"] = list(m.values)
            out.append(e)
    return out


def request_has_entity(query: str, entity_types) -> bool:
    """True when the request names a live value of any entity domain of the given type(s)."""
    wanted = set(entity_types)
    domains = [d for d in _entity_domains() if d.entity_type in wanted]
    if any(e["entity_type"] in wanted for e in _literal_tract_entities(domains, query)):
        return True
    t = _normalize(query)
    for d in domains:
        if d.match_mode not in _VALUE_MATCH_MODES:
            continue
        values = _fetch_values(d.table, d.column)
        if d.match_mode == "components":
            if entity_lexicon.find(entity_lexicon.get_lexicon(d.name, values), query):
                return True
        elif _value_entities(d, values, t, True):
            return True
    return False


def recognized_entities(query: str, entity_types=None) -> list[dict]:
    """Entities named in the request - for guidance messages on the failure path, never on the hot path."""
    t = _normalize(query)
    wanted = set(entity_types) if entity_types else None
    out, seen = [], set()
    for d in _entity_domains():
        if (wanted and d.entity_type not in wanted) or d.match_mode not in _VALUE_MATCH_MODES:
            continue
        values = _fetch_values(d.table, d.column)
        hits = (
            _component_entities(d, values, query, with_phrase=True)
            if d.match_mode == "components"
            else _value_entities(d, values, t, True)
        )
        for e in hits:
            k = (e["entity_type"], e["value"])
            if k not in seen:
                seen.add(k)
                out.append(e)
    return out


def resolve_request_entities(query: str, candidate_tables: set[str] | None = None) -> list[dict]:
    repaired_text, repaired = normalize_query_typos(query)
    t = repaired_text if repaired else _normalize(query)
    component_query = repaired_text if repaired else query
    domains = [d for d in _entity_domains() if not candidate_tables or d.table in candidate_tables]
    results = _literal_tract_entities(domains, query)
    # Prefer MSA domain when the request contains MSA/metro language or an MSA concept matched.
    msa_context = any(
        _alias_matches(t, a) for a in ["msa", "msas", "metro", "metro area", "metropolitan area", "metro areas"]
    )
    matched_concepts = semantic_matches(query)
    if any("MSA" in c.get("entity_types", []) for c in matched_concepts):
        msa_context = True
    # Entity types a matched concept is about.  A ``components`` domain of such a type gets the full place lexicon;
    # outside that context it behaves exactly like ``prefix`` so unrelated requests resolve as they always did.
    active_types = {et for c in matched_concepts for et in c.get("entity_types", [])}
    if msa_context:
        active_types.add("MSA")
    for d in domains:
        if d.match_mode not in _VALUE_MATCH_MODES:
            continue
        values = _fetch_values(d.table, d.column)
        if d.match_mode == "components" and d.entity_type in active_types:
            results.extend(_component_entities(d, values, component_query))
        else:
            results.extend(_value_entities(d, values, t, msa_context))
    # Keep the best domain for each normalized value/entity type.
    best = {}
    for e in results:
        k = (e["entity_type"], e["table"], _normalize(e["value"]))
        if k not in best or e["score"] > best[k]["score"]:
            best[k] = e
    return sorted(best.values(), key=lambda e: (-e["score"], e["entity_type"], e["value"]))


def _entity_predicate(entity: dict) -> str:
    return f"{entity['table']}.{entity['column']} = {quote_literal(entity['value'])}"


def _edge_allowed(rel: Relationship, pins: dict[str, set[str]] | None) -> bool:
    """Whether an edge may be used when a concept pins its table's join keys (the ``join`` knob).

    Strict on purpose: an edge touching a pinned table is usable only when the concept declared that key, so a
    table holding several geography levels (zhvi) can never be joined by another level's key.
    """
    if not pins or (rel.left_table not in pins and rel.right_table not in pins):
        return True
    allowed = pins.get(rel.left_table, set()) | pins.get(rel.right_table, set())
    return rel.join_key() in allowed


def concept_join_pins(concepts: list[dict]) -> dict[str, set[str]]:
    """The join keys each concept pins for its table, keyed by table (a concept with ``join=[]`` pins none)."""
    pins: dict[str, set[str]] = {}
    for c in concepts:
        if "join" not in c:
            continue
        for table in c.get("tables", ()):
            pins.setdefault(table, set()).update(str(k) for k in c.get("join") or ())
    return pins


def grain_connected_tables(tables: set[str], pins: dict[str, set[str]]) -> set[str]:
    """The tables that stay at a pinned grain: what is reachable from a concept's own table, nothing else.

    Tables also arrive from entity resolution, text mentions and scope, so the planner applies this to the final
    table set as well as at concept selection.
    """
    seeds = {t for t in tables if t in pins}
    if not seeds:
        return set(tables)
    adjacency: dict[str, set[str]] = {}
    for rel in relationship_path(tables, pins):
        adjacency.setdefault(rel.left_table, set()).add(rel.right_table)
        adjacency.setdefault(rel.right_table, set()).add(rel.left_table)
    seen, stack = set(seeds), list(seeds)
    while stack:
        for nxt in adjacency.get(stack.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def concepts_at_pinned_grain(concepts: list[dict], pins: dict[str, set[str]]) -> list[dict]:
    """Drop concepts that live entirely on tables a pinned grain excludes (see ``grain_connected_tables``)."""
    tables = {t for c in concepts for t in c.get("tables", ())}
    dropped = tables - grain_connected_tables(tables, pins)
    return [c for c in concepts if not set(c.get("tables", ())) <= dropped]


def relationship_path(required_tables: set[str], pins: dict[str, set[str]] | None = None) -> list[Relationship]:
    """Return the minimal high-quality relationship forest connecting required tables.

    Intermediate bridge tables are allowed; they come from the declarative
    RELATIONSHIPS graph and are never selected from user-language rules.
    """
    required = set(required_tables)
    if len(required) <= 1:
        return []

    graph = {}
    for rel in _relationships():
        if not _edge_allowed(rel, pins):
            continue
        weight = (0 if rel.confidence == "high" else 10) + (0 if rel.preferred else 5) + (0 if rel.bridge else 1)
        graph.setdefault(rel.left_table, []).append((rel.right_table, rel, weight))
        graph.setdefault(rel.right_table, []).append((rel.left_table, rel, weight))

    def shortest_to_connected(source, connected):
        import heapq

        heap = [(0, source, [])]
        seen = {source: 0}
        while heap:
            cost, node, path = heapq.heappop(heap)
            if node in connected:
                return path, cost
            for nxt, rel, weight in graph.get(node, []):
                nc = cost + weight
                if nc < seen.get(nxt, float("inf")):
                    seen[nxt] = nc
                    heapq.heappush(heap, (nc, nxt, path + [rel]))
        return None, float("inf")

    seed = sorted(required)[0]
    connected = {seed}
    chosen = []
    while not required.issubset(connected):
        candidates = []
        for source in sorted(required - connected):
            path, cost = shortest_to_connected(source, connected)
            if path:
                candidates.append((cost, source, path))
        if not candidates:
            break
        _, _, path = min(candidates, key=lambda x: (x[0], x[1]))
        for rel in path:
            chosen.append(rel)
            connected.add(rel.left_table)
            connected.add(rel.right_table)

    # Preserve order but remove duplicate relationship edges.
    out = []
    seen = set()
    for rel in chosen:
        k = rel.key()
        if k not in seen:
            seen.add(k)
            out.append(rel)
    return out


def expand_required_tables(tables: set[str], pins: dict[str, set[str]] | None = None) -> list[str]:
    # Connect the selected tables using the minimal relationship forest.
    path = relationship_path(tables, pins)
    out = set(tables)
    for rel in path:
        out.add(rel.left_table)
        out.add(rel.right_table)
    return sorted(out)


def relationships_for_tables(tables: set[str], pins: dict[str, set[str]] | None = None) -> list[Relationship]:
    return relationship_path(tables, pins)


def _concept_requires_rollup(concepts: list[dict], entity_tables: set[str]) -> bool:
    return bool(entity_tables) and any(c.get("rollup") for c in concepts)


def build_query_context(request: str, requirements: str = "", plan: str = "", focused: bool = False) -> str:
    concepts = semantic_matches(request)
    if focused and plan:
        selected = set()
        marker = re.search(r"semantic_keys:\s*([^\n]+)", plan)
        if marker:
            selected.update(x.strip() for x in marker.group(1).split(",") if x.strip() not in {"none", "null"})
        if selected:
            concepts = [c for c in concepts if c.get("key") in selected or c.get("key") == "msa_cbsa_membership"]
    pins = concept_join_pins(concepts)
    if pins:
        concepts = concepts_at_pinned_grain(concepts, pins)
    target_tables = {t for c in concepts for t in c.get("tables", [])}
    target_tables.update(tables_mentioned_in_text(request))
    resolved = resolve_request_entities(request, None)
    msa_entities = [e for e in resolved if e["entity_type"] == "MSA"]
    tract_entities = [e for e in resolved if e["entity_type"] == "tract_fips"]
    # Entity domain + semantic target determines the geography without hardcoded query branches.
    if msa_entities and _concept_requires_rollup(concepts, {e["table"] for e in msa_entities}):
        target_tables.add("census_msa")
        if any(c.get("rollup") for c in concepts):
            target_tables.add("cbsa_counties")
    if tract_entities:
        target_tables.add("census_tracts")
        if any(c.get("rollup") for c in concepts):
            target_tables.add("nri_tracts")
    target_tables = set(expand_required_tables(target_tables, pins))

    parts = ["TARGETED DATA MODEL"]
    for table in sorted(target_tables):
        meta = _tables()[table]
        live = _live_columns(table)
        cols = [c for c, _ in live if c not in meta.hidden_columns]
        parts.append(f"TABLE {table}: {meta.description}; grain={meta.grain}; columns={', '.join(cols)}")
        for note in meta.column_notes:
            if note.column in cols:
                parts.append(f"  {table}.{note.column}: {note.note}")
    rels = relationships_for_tables(target_tables, pins)
    if rels:
        parts.append("RELATIONSHIPS")
        parts.extend(f"- {r.render()}" for r in rels)
    if concepts:
        parts.append("SEMANTIC CONCEPTS")
        for c in concepts:
            parts.append(
                f"- {c['key']}: {c['description']}; columns={c['columns']}; operations={c['operations']}; filters={c['filters']}; grain={c['grain']}; entity_types={c['entity_types']}; rollup={c['rollup']}; rollup_spec={c.get('rollup_spec', {})}"
            )
    if resolved:
        parts.append("RESOLVED LIVE ENTITY VALUES")
        for e in resolved[:20]:
            parts.append(f"- {e['entity_type']}: {e['table']}.{e['column']} = {e['value']}")
    prov_lines = []
    for table in sorted(target_tables):
        meta = _tables().get(table)
        if meta and (meta.source_citation or meta.vintage or meta.licence):
            prov_lines.append(
                f"- {table}: source={meta.source_citation or 'unspecified'}; "
                f"vintage={meta.vintage or 'unspecified'}; licence={meta.licence or 'unspecified'}"
            )
    if prov_lines:
        parts.append("DATA PROVENANCE")
        parts.extend(prov_lines)
    return "\n".join(parts)


def table_provenance(table: str) -> dict[str, Any]:
    """Return canonical provenance metadata for ``table`` (plus last refresh timestamp when recorded)."""
    meta = _tables().get(table)
    if not meta:
        return {}
    out: dict[str, Any] = {
        "source_key": meta.source_key,
        "source_citation": meta.source_citation,
        "vintage": meta.vintage,
        "as_of_date": meta.as_of_date,
        "licence": meta.licence,
        "freshness_sla_days": meta.freshness_sla_days,
    }
    if meta.source_key:
        try:
            df = store.query(
                "SELECT last_loaded_at FROM data_source_log WHERE source_key = ? LIMIT 1",
                [meta.source_key],
            )
            if not df.empty and df.iloc[0]["last_loaded_at"] is not None:
                out["last_loaded_at"] = str(df.iloc[0]["last_loaded_at"])
        except Exception:
            pass
    return out


def render_schema_for_agent() -> str:
    lines = ["DATABASE MODEL"]
    for table in list_table_names():
        m = _tables()[table]
        cols = ", ".join(c for c, _ in _live_columns(table) if c not in m.hidden_columns)
        lines.append(f"TABLE {table}: {m.description}; grain={m.grain}; columns={cols}")
    lines.append("RELATIONSHIPS")
    lines.extend(f"- {r.render()}" for r in _relationships() if r.preferred)
    return "\n".join(lines)


def diagnose_empty_or_error(sql: str) -> str:
    refs = set(re.findall(r"\b(?:FROM|JOIN)\s+([A-Za-z_]\w*)", sql, re.I))
    empty = [t for t in refs if t in _tables() and _row_count(t) == 0]
    if empty:
        return "EMPTY TABLES: " + ", ".join(sorted(empty))
    rels = [r.render() for r in _relationships() if r.left_table in refs or r.right_table in refs]
    return "Potential relationship context:\n" + "\n".join(rels[:10]) if rels else ""
