"""Curated criterion vocabulary and its query-eligibility gate.

The twelve definitions match the plan's **5/4/3** eligibility split:

* **graph (5)** — ``max_price``, ``in_area``, ``min_sqft``,
  ``max_commute_drive`` and ``min_walk_score``.  These may compile a predicate
  or a ranking.
* **data-gated (4)** — ``min_beds``, ``min_baths``, ``max_age`` and
  ``max_hoa``.  Their columns are all-NULL (or, for HOA, the two-column
  ``has_hoa``/``hoa_fee`` gate is unmet), so they stay declared-only until a
  reviewed version bump.  Data arriving by itself never promotes them.
* **no-column (3)** — ``school_district``, ``property_type`` and
  ``min_lot_sqft``.  No usable column exists, so a version bump can never
  promote them.

A criterion is *query-eligible* only when its status is ``graph``.  The SQL
gate in :mod:`agents.tools` uses :func:`declared_only_columns_in` to reject a
statement that filters or ranks on a declared-only column, even when the SQL
model added it outside the structured plan.  Promotion is modelled as a new
seed tuple returned by :func:`promote_criterion`; it is deliberately not a
per-query fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re

GRAPH = "graph"
DATA_GATED = "data_gated"
NO_COLUMN = "no_column"

CRITERION_DEFS_DDL = """
    CREATE TABLE IF NOT EXISTS criterion_defs (
        criterion_key    VARCHAR PRIMARY KEY,
        label            VARCHAR NOT NULL,
        concept_keys     VARCHAR NOT NULL DEFAULT '[]',
        value_type       VARCHAR NOT NULL,
        direction        VARCHAR NOT NULL,
        domain           VARCHAR NOT NULL,
        hardness_ok      BOOLEAN NOT NULL,
        version          INTEGER NOT NULL,
        status           VARCHAR NOT NULL,
        column_name      VARCHAR,
        extra_columns    VARCHAR NOT NULL DEFAULT '[]',
        graph_version    INTEGER NOT NULL DEFAULT 1,
        requires_has_hoa BOOLEAN NOT NULL DEFAULT FALSE,
        note             VARCHAR
    )
"""

_GRAPH_KEYS = ("max_price", "in_area", "min_sqft", "max_commute_drive", "min_walk_score")
_DATA_GATED_KEYS = ("min_beds", "min_baths", "max_age", "max_hoa")
_NO_COLUMN_KEYS = ("school_district", "property_type", "min_lot_sqft")


@dataclass(frozen=True)
class CriterionDef:
    """One curated criterion definition.

    ``column`` is the measurable column in ``table.column`` form.  ``extra_columns``
    exists for the two special cases: ``in_area`` also accepts ZIP/tract membership,
    and ``max_hoa`` is gated by both ``has_hoa`` and ``hoa_fee``.
    """

    key: str
    label: str
    concept_keys: tuple[str, ...]
    value_type: str
    direction: str
    domain: str
    hardness_ok: bool
    version: int
    status: str
    column: str = ""
    extra_columns: tuple[str, ...] = ()
    graph_version: int = 1
    requires_has_hoa: bool = False
    note: str = ""

    @property
    def declared_only(self) -> bool:
        return self.status != GRAPH

    @property
    def promotable(self) -> bool:
        return self.status == DATA_GATED

    def columns(self) -> tuple[tuple[str, str], ...]:
        """Every ``(table, column)`` this criterion reads, in stable order."""
        out: list[tuple[str, str]] = []
        for ref in (self.column, *self.extra_columns):
            if not ref:
                continue
            if "." in ref:
                table, col = ref.split(".", 1)
            else:
                table, col = "houses", ref
            out.append((table, col))
        return tuple(out)


CRITERION_SEED: tuple[CriterionDef, ...] = (
    CriterionDef(
        "max_price",
        "Maximum price",
        ("house_list_price",),
        "money",
        "ceiling",
        "price",
        True,
        1,
        GRAPH,
        "houses.price",
    ),
    CriterionDef(
        "min_beds",
        "Minimum bedrooms",
        (),
        "number",
        "floor",
        "house",
        True,
        1,
        DATA_GATED,
        "houses.beds",
        graph_version=2,
    ),
    CriterionDef(
        "min_baths",
        "Minimum bathrooms",
        (),
        "number",
        "floor",
        "house",
        True,
        1,
        DATA_GATED,
        "houses.baths",
        graph_version=2,
    ),
    CriterionDef(
        "min_sqft",
        "Minimum square feet",
        ("house_sqft",),  # planned glossary key; the direct houses.sqft column is populated
        "area",
        "floor",
        "house",
        True,
        1,
        GRAPH,
        "houses.sqft",
    ),
    CriterionDef(
        "in_area",
        "In area",
        (),
        "entity_set",
        "membership",
        "area",
        True,
        1,
        GRAPH,
        "houses.city",
        extra_columns=("houses.zip", "houses.tract_fips"),
    ),
    CriterionDef(
        "max_commute_drive",
        "Maximum commute drive",
        ("house_commute_drive",),
        "minutes",
        "ceiling",
        "commute",
        True,
        1,
        GRAPH,
        "house_commute.drive_min",
    ),
    CriterionDef(
        "min_walk_score",
        "Minimum Walk Score",
        ("house_walk_score",),
        "index_0_100",
        "floor",
        "walkability",
        True,
        1,
        GRAPH,
        "houses.walk_score",
    ),
    CriterionDef(
        "max_age",
        "Maximum age",
        (),
        "years",
        "ceiling",
        "condition",
        True,
        1,
        DATA_GATED,
        "houses.year_built",
        graph_version=2,
        note="Age is derived from year_built; it is a proxy for condition, not a full condition measure.",
    ),
    CriterionDef(
        "max_hoa",
        "Maximum HOA",
        (),
        "money",
        "ceiling",
        "hoa",
        True,
        1,
        DATA_GATED,
        "houses.hoa_fee",
        extra_columns=("houses.has_hoa",),
        graph_version=2,
        requires_has_hoa=True,
        note="NULL hoa_fee means both no HOA and not stated; promotion needs the has_hoa gate.",
    ),
    CriterionDef(
        "school_district",
        "School district",
        (),
        "categorical",
        "membership",
        "school",
        True,
        1,
        NO_COLUMN,
    ),
    CriterionDef(
        "property_type",
        "Property type",
        (),
        "categorical",
        "membership",
        "property",
        True,
        1,
        NO_COLUMN,
    ),
    CriterionDef(
        "min_lot_sqft",
        "Minimum lot square feet",
        (),
        "area",
        "floor",
        "lot",
        True,
        1,
        NO_COLUMN,
    ),
)

CRITERIA_BY_KEY = {d.key: d for d in CRITERION_SEED}


class CriterionNotEligible(ValueError):
    """A declared-only criterion was asked to compile a predicate or ranking."""


def _defs(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None) -> tuple[CriterionDef, ...]:
    return CRITERION_SEED if defs is None else tuple(defs)


def _by_key(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> dict[str, CriterionDef]:
    return {d.key: d for d in _defs(defs)}


def get_criterion(key: str, defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> CriterionDef:
    """Return the definition for ``key``; raise ``KeyError`` when it is unknown."""
    return _by_key(defs)[key]


def graph_criteria(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> tuple[CriterionDef, ...]:
    return tuple(d for d in _defs(defs) if d.status == GRAPH)


def data_gated_criteria(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> tuple[CriterionDef, ...]:
    return tuple(d for d in _defs(defs) if d.status == DATA_GATED)


def no_column_criteria(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> tuple[CriterionDef, ...]:
    return tuple(d for d in _defs(defs) if d.status == NO_COLUMN)


def declared_only_criteria(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> tuple[CriterionDef, ...]:
    return tuple(d for d in _defs(defs) if d.declared_only)


def is_query_eligible(key: str, defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> bool:
    """True only for a graph criterion; declared-only never reaches SQL or ranking."""
    return get_criterion(key, defs).status == GRAPH


def seed_split(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> dict[str, int]:
    """The plan's 5/4/3 split (plus totals) for the current seed."""
    defs = _defs(defs)
    graph = sum(d.status == GRAPH for d in defs)
    data_gated = sum(d.status == DATA_GATED for d in defs)
    no_column = sum(d.status == NO_COLUMN for d in defs)
    return {
        "graph": graph,
        "data_gated": data_gated,
        "no_column": no_column,
        "declared_only": data_gated + no_column,
        "total": len(defs),
    }


def promote_criterion(
    key: str,
    *,
    version: int,
    data_available: bool,
    has_hoa_gate: bool = False,
    defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None,
) -> tuple[CriterionDef, ...]:
    """Return ``defs`` with ``key`` promoted after a reviewed version bump.

    Promotion requires **all** of:

    * the key is data-gated (no-column criteria never promote);
    * ``version`` is strictly greater than the definition's current version
      (data arrival alone is not a bump);
    * the criterion's data is available (``data_available=True``);
    * for ``max_hoa``, the separate ``has_hoa`` gate passes.

    The function is deliberately pure: the caller writes the returned seed or
    persists the approved change.  A failed gate returns the input unchanged, so
    a later data load cannot silently promote a criterion.
    """
    defs = _defs(defs)
    current = _by_key(defs)[key]
    if current.status != DATA_GATED:
        return defs
    if version <= current.version or not data_available:
        return defs
    if current.requires_has_hoa and not has_hoa_gate:
        return defs
    return tuple(replace(d, version=version, status=GRAPH) if d.key == key else d for d in defs)


def _number(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"criterion value must be numeric, got {value!r}")
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def predicate_for(
    key: str,
    value: object,
    defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None,
) -> str:
    """Compile the SQL predicate for an eligible criterion.

    ``CriterionNotEligible`` is raised for every declared-only key, including
    the four data-gated criteria by default.  ``max_age`` is derived from
    ``year_built``; ``max_hoa`` uses the reviewed ``has_hoa``/``hoa_fee`` pair.
    """
    current = get_criterion(key, defs)
    if current.status != GRAPH:
        raise CriterionNotEligible(
            f"criterion '{key}' is declared-only; it compiles no predicate until a reviewed version bump"
        )
    if key == "in_area":
        values = list(value) if isinstance(value, (list, tuple, set, frozenset)) else [value]
        if not values:
            raise ValueError("in_area needs at least one area value")
        return f"houses.city IN ({', '.join(repr(str(v)) for v in values)})"
    n = _number(value)
    if key == "max_price":
        return f"houses.price <= {n}"
    if key == "min_beds":
        return f"houses.beds >= {n}"
    if key == "min_baths":
        return f"houses.baths >= {n}"
    if key == "min_sqft":
        return f"houses.sqft >= {n}"
    if key == "max_commute_drive":
        return f"house_commute.drive_min <= {n}"
    if key == "min_walk_score":
        return f"houses.walk_score >= {n}"
    if key == "max_age":
        return f"houses.year_built >= EXTRACT(YEAR FROM CURRENT_DATE) - {n}"
    if key == "max_hoa":
        return f"(houses.has_hoa IS FALSE OR (houses.has_hoa IS TRUE AND houses.hoa_fee <= {n}))"
    raise KeyError(key)


def declared_only_columns(defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> tuple[str, ...]:
    """Every ``table.column`` that must not appear in a filter or ordering."""
    out = {
        f"{table}.{column}".lower()
        for criterion in declared_only_criteria(defs)
        for table, column in criterion.columns()
    }
    return tuple(sorted(out))


def declared_only_columns_in(
    columns: set[str] | list[str] | tuple[str, ...],
    defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None,
) -> tuple[str, ...]:
    """The subset of ``columns`` owned by declared-only criteria.

    Canonical ``table.column`` names are matched exactly.  An unqualified name
    (for example ``beds`` from DuckDB's resolver) matches the criterion's
    declared column as long as it is unambiguous in this vocabulary.
    """
    declared = set(declared_only_columns(defs))
    found: set[str] = set()
    for column in columns:
        low = str(column).lower()
        if low in declared:
            found.add(low)
            continue
        if "." not in low:
            matches = {name for name in declared if name.endswith("." + low)}
            if len(matches) == 1:
                found.update(matches)
    return tuple(sorted(found))


_FILTER_CLAUSE_RE = re.compile(
    r"\b(?:where|having|qualify)\b(.*?)(?=\bgroup\s+by\b|\border\s+by\b|\blimit\b|\bwhere\b|\bhaving\b|\bqualify\b|$)",
    re.I | re.S,
)
_ORDER_CLAUSE_RE = re.compile(r"\border\s+by\b(.*?)(?=\blimit\b|$)", re.I | re.S)


def declared_only_columns_in_sql(
    sql: str, defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None
) -> tuple[str, ...]:
    """Regex fallback for the SQL gate when the parse-tree inspector is unavailable.

    Only filter and ordering clauses are inspected: a plain ``SELECT beds`` is a
    display projection and remains legal.  The primary path uses
    ``sql_inspector.Inspection.filter_columns`` / ``order_columns`` because it
    understands aliases, CTEs and nested statements.
    """
    filter_text = " ".join(m.group(1) for m in _FILTER_CLAUSE_RE.finditer(sql or ""))
    order_text = " ".join(m.group(1) for m in _ORDER_CLAUSE_RE.finditer(sql or ""))
    found: set[str] = set()
    for ref in declared_only_columns(defs):
        table, column = ref.split(".", 1)
        pattern = rf"(?<![A-Za-z0-9_.])(?:{re.escape(table)}\s*\.\s*)?{re.escape(column)}\b"
        if re.search(pattern, filter_text, re.I) or re.search(pattern, order_text, re.I):
            found.add(ref)
    return tuple(sorted(found))


# -- persisted seed ---------------------------------------------------------------------------------------------
def ensure_tables(conn) -> None:
    """Create the curated ``criterion_defs`` table (idempotent)."""
    conn.execute(CRITERION_DEFS_DDL)


def sync_seed(conn, defs: tuple[CriterionDef, ...] | list[CriterionDef] | None = None) -> int:
    """Write newer curated definitions into ``criterion_defs``; return rows written.

    Existing rows at the same or a newer version are left alone.  That keeps a
    reviewed promotion made in the database from being reverted by an older code
    seed on the next startup, while a later code seed with a higher version can
    still advance it.  A reviewed promotion passes the tuple returned by
    :func:`promote_criterion`; version and status move together, so a later data
    load cannot promote a criterion on its own.
    """
    seed = _defs(defs)
    written = 0
    for d in seed:
        existing = conn.execute(
            "SELECT version FROM criterion_defs WHERE criterion_key = ?", [d.key]
        ).fetchone()
        if existing and d.version <= existing[0]:
            continue
        conn.execute(
            """
            INSERT OR REPLACE INTO criterion_defs (
                criterion_key, label, concept_keys, value_type, direction, domain,
                hardness_ok, version, status, column_name, extra_columns,
                graph_version, requires_has_hoa, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                d.key,
                d.label,
                json.dumps(list(d.concept_keys)),
                d.value_type,
                d.direction,
                d.domain,
                d.hardness_ok,
                d.version,
                d.status,
                d.column,
                json.dumps(list(d.extra_columns)),
                d.graph_version,
                d.requires_has_hoa,
                d.note,
            ],
        )
        written += 1
    return written


def active_seed(conn=None) -> tuple[CriterionDef, ...]:
    """The persisted definitions when available, else the curated code seed.

    The SQL gate calls this with the application connection so a reviewed
    ``criterion_defs`` version bump takes effect; tests and tools without a
    database still get the safe declared-only defaults.
    """
    if conn is not None:
        try:
            loaded = load_seed(conn)
        except Exception:
            loaded = ()
        if loaded:
            return loaded
    return CRITERION_SEED


def load_seed(conn) -> tuple[CriterionDef, ...]:
    """Read the persisted definitions back, preserving their stored status/version."""
    rows = conn.execute(
        """
        SELECT criterion_key, label, concept_keys, value_type, direction, domain,
               hardness_ok, version, status, column_name, extra_columns,
               graph_version, requires_has_hoa, note
        FROM criterion_defs
        ORDER BY criterion_key
        """
    ).fetchall()
    return tuple(
        CriterionDef(
            key=row[0],
            label=row[1],
            concept_keys=tuple(json.loads(row[2] or "[]")),
            value_type=row[3],
            direction=row[4],
            domain=row[5],
            hardness_ok=bool(row[6]),
            version=row[7],
            status=row[8],
            column=row[9] or "",
            extra_columns=tuple(json.loads(row[10] or "[]")),
            graph_version=row[11],
            requires_has_hoa=bool(row[12]),
            note=row[13] or "",
        )
        for row in rows
    )
