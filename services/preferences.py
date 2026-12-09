"""User-level preferences learned from behaviour, with review instead of inference.

The design in one paragraph
---------------------------
Every turn already produces a typed ``QueryPlan``: semantic concept keys, the
tables it touches, structured filters and resolved entities.  That object is a
machine-readable statement of *what the person looked for this turn*, so no
question text has to be parsed or sent to a model.  This module turns those
plans (from General Chat and House Chat alike), the user's shortlist and a few
explicit UI actions into **signals**, then aggregates the signals into
**suggestions**:

* ``filter:*`` — a recurring constraint ("price ceiling around $450,000",
  "city: Pittsburgh").
* ``theme:*`` — a recurring subject ("walkability", "crime & safety",
  "natural hazard risk").
* ``layer:*`` — a data layer the person keeps reaching for ("commute",
  "market & valuation", "census demographics").
* ``shortlist:*`` — a pattern across the homes they actually hearted.
* ``tolerance:*`` — the gap between a confirmed price ceiling or commute
  limit and the homes they actually hearted.
* ``bundle:*`` — a recurring *combination* of filters, themes and layers, plus
  one ``bundle:search_profile`` summary.  This is the part that answers "the
  combination of filters, data layers and themes", not just single counts.

Suggestions are never applied.  A preference becomes ``confirmed`` only when
the user confirms it, and a rebuild never demotes a decision.  Confirmed
preferences can (a) appear as precedence-aware context in the agents' prompts
and (b) fill an *unstated area* on a house-ranking query, exactly as the plan's
seam 2 allows.  Everything else is presented for review in the Preferences
panel.

Aggregation is deterministic and idempotent, so the same evidence always
produces the same profile; replaying a turn cannot inflate it (every signal has
an idempotency key), and evidence expiring cannot erase a user's decision.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Iterable

import db.duckdb_store as store
import db.user_memory as memory
from config import settings

logger = logging.getLogger(__name__)

DEFAULT_USER = memory.OWNER_USER_ID

# ── taxonomy ──────────────────────────────────────────────────────────────────

_MONEY = "money"
_NUMBER = "number"
_INDEX = "index"
_MINUTES = "minutes"
_AREA = "area"

#: A measurable column, the comparison it expresses, and the preference it feeds.
#: Only house-owned columns are accepted: a `zhvi.home_value` ceiling says
#: something about the market, not about the person's budget.
_NUMERIC_RULES: dict[str, dict[str, tuple[str, str, str]]] = {
    "houses.price": {
        "<=": ("max_price", "Price ceiling", _MONEY),
        "<": ("max_price", "Price ceiling", _MONEY),
        ">=": ("min_price", "Price floor", _MONEY),
        ">": ("min_price", "Price floor", _MONEY),
    },
    "houses.beds": {
        ">=": ("min_beds", "Bedrooms", _NUMBER),
        ">": ("min_beds", "Bedrooms", _NUMBER),
        "<=": ("max_beds", "Maximum bedrooms", _NUMBER),
        "<": ("max_beds", "Maximum bedrooms", _NUMBER),
    },
    "houses.baths": {
        ">=": ("min_baths", "Bathrooms", _NUMBER),
        ">": ("min_baths", "Bathrooms", _NUMBER),
        "<=": ("max_baths", "Maximum bathrooms", _NUMBER),
        "<": ("max_baths", "Maximum bathrooms", _NUMBER),
    },
    "houses.sqft": {
        ">=": ("min_sqft", "Living area", _AREA),
        ">": ("min_sqft", "Living area", _AREA),
        "<=": ("max_sqft", "Maximum living area", _AREA),
        "<": ("max_sqft", "Maximum living area", _AREA),
    },
    "houses.walk_score": {
        ">=": ("min_walk_score", "Walk Score", _INDEX),
        ">": ("min_walk_score", "Walk Score", _INDEX),
    },
    "houses.bike_score": {
        ">=": ("min_bike_score", "Bike Score", _INDEX),
        ">": ("min_bike_score", "Bike Score", _INDEX),
    },
    "houses.transit_score": {
        ">=": ("min_transit_score", "Transit Score", _INDEX),
        ">": ("min_transit_score", "Transit Score", _INDEX),
    },
    "houses.year_built": {
        ">=": ("min_year_built", "Year built", _NUMBER),
        ">": ("min_year_built", "Year built", _NUMBER),
    },
    "houses.hoa_fee": {
        "<=": ("max_hoa", "HOA", _MONEY),
        "<": ("max_hoa", "HOA", _MONEY),
    },
    "house_commute.drive_min": {
        "<=": ("max_commute_drive", "Commute", _MINUTES),
        "<": ("max_commute_drive", "Commute", _MINUTES),
    },
}

#: Columns a BETWEEN clause splits into a floor and a ceiling.
_BETWEEN_RULES: dict[str, tuple[str, str]] = {
    "houses.price": ("min_price", "max_price"),
    "houses.sqft": ("min_sqft", "max_sqft"),
    "houses.beds": ("min_beds", "max_beds"),
    "houses.baths": ("min_baths", "max_baths"),
}

_NUM = r"([0-9][0-9,]*(?:\.[0-9]+)?)"

#: Table → data layer.  A table can belong to exactly one layer; `houses`
#: itself is the inventory and is only used when nothing more specific matched.
_TABLE_LAYERS: dict[str, tuple[str, str]] = {
    "house_commute": ("commute", "Commute"),
    "crime_incidents": ("crime", "Crime & safety"),
    "nri_tracts": ("natural_hazard", "Natural hazard risk"),
    "zhvi": ("market", "Market & valuation"),
    "market_heat_index": ("market", "Market & valuation"),
    "sold_homes": ("market", "Market & valuation"),
    "census_tracts": ("demographics", "Census demographics"),
    "census_msa": ("demographics", "Census demographics"),
    "cbsa_counties": ("demographics", "Census demographics"),
    "transit_agencies": ("transit", "Transit"),
    "transit_ridership": ("transit", "Transit"),
    "transit_safety": ("transit", "Transit"),
    "transit_routes": ("transit", "Transit"),
    "transit_route_zctas": ("transit", "Transit"),
    "transit_route_places": ("transit", "Transit"),
    "transit_route_agencies": ("transit", "Transit"),
    "bike_routes": ("bike", "Bike network"),
    "bike_route_tracts": ("bike", "Bike network"),
    "bike_route_zctas": ("bike", "Bike network"),
    "bike_route_places": ("bike", "Bike network"),
    "zcta_boundaries": ("geography", "Geography & boundaries"),
    "place_boundaries": ("geography", "Geography & boundaries"),
}

_LAYER_LABELS: dict[str, str] = {
    "commute": "Commute",
    "walkability": "Walkability & scores",
    "crime": "Crime & safety",
    "natural_hazard": "Natural hazard risk",
    "market": "Market & valuation",
    "demographics": "Census demographics",
    "transit": "Transit",
    "bike": "Bike network",
    "geography": "Geography & boundaries",
    "inventory": "Saved-home inventory",
    "property_notes": "Property notes",
    "linked_data": "Linked datasets",
}

#: theme key, label, concept-key fragments, tables, keyword fallbacks.
_THEME_RULES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    ("walkability", "Walkability", ("walk", "pedestrian"), (), ("walk", "walkable", "walkability", "pedestrian")),
    (
        "commute",
        "Commute",
        ("commute", "drive_min", "transit_min"),
        ("house_commute",),
        ("commute", "drive to work", "traffic"),
    ),
    (
        "safety",
        "Crime & safety",
        ("crime", "safety", "violent"),
        ("crime_incidents",),
        ("crime", "safe", "safety", "unsafe"),
    ),
    (
        "natural_hazard",
        "Natural hazard risk",
        ("risk", "hazard", "flood", "wildfire", "earthquake", "hurricane"),
        ("nri_tracts",),
        ("flood", "hazard", "wildfire", "earthquake", "hurricane", "tornado", "risk"),
    ),
    (
        "market",
        "Market & valuation",
        ("price", "value", "zhvi", "market", "appreciation", "rent"),
        ("zhvi", "market_heat_index", "sold_homes"),
        ("market", "value", "price", "appreciation", "worth", "estimate", "comp"),
    ),
    ("schools", "Schools", ("school",), (), ("school", "schools", "district")),
    (
        "transit",
        "Transit access",
        ("transit", "bus", "rail", "subway"),
        ("transit_agencies", "transit_ridership", "transit_routes", "transit_route_zctas", "transit_route_places"),
        ("transit", "bus", "subway", "light rail", "train"),
    ),
    ("bikeability", "Bikeability", ("bike",), ("bike_routes",), ("bike", "biking", "cycling")),
    (
        "affordability",
        "Affordability",
        ("afford", "hoa", "tax"),
        (),
        ("affordable", "affordability", "hoa", "taxes", "tax"),
    ),
    (
        "size",
        "Space & layout",
        ("sqft", "beds", "baths", "lot"),
        (),
        ("square feet", "sqft", "bedroom", "bedrooms", "bathroom", "bathrooms", "lot size"),
    ),
    (
        "condition",
        "Condition & age",
        ("year_built", "age", "condition"),
        (),
        ("renovation", "renovated", "condition", "year built", "age", "fixer"),
    ),
    (
        "demographics",
        "Demographics",
        ("population", "demographic", "income", "density"),
        ("census_tracts", "census_msa"),
        ("population", "demographics", "income", "density"),
    ),
    ("property_notes", "Listing notes", (), (), ("description", "notes", "listing")),
    ("linked_data", "Linked datasets", (), (), ("linked data", "dataset")),
)

_THEME_LABELS: dict[str, str] = {key: label for key, label, *_ in _THEME_RULES}
_THEME_LABELS.update({"property_details": "Property details"})

_HOUSE_TOOL_THEMES: dict[str, str] = {
    "get_nri_risk_data": "natural_hazard",
    "get_commute_info": "commute",
    "estimate_price_with_code": "market",
    "get_nearby_sold_homes": "market",
    "search_house_documents": "property_notes",
    "get_linked_dataset_records": "linked_data",
    "get_house_details": "property_details",
    # General Chat tools that carry a topic rather than a database plan.
    "find_bike_route": "bikeability",
    "find_transit_route": "transit",
    "search_all_house_descriptions": "property_notes",
}

_HOUSE_TOOL_LAYERS: dict[str, str] = {
    "get_nri_risk_data": "natural_hazard",
    "get_commute_info": "commute",
    "estimate_price_with_code": "market",
    "get_nearby_sold_homes": "market",
    "search_house_documents": "property_notes",
    "get_linked_dataset_records": "linked_data",
    "find_bike_route": "bike",
    "find_transit_route": "transit",
    "search_all_house_descriptions": "property_notes",
}

#: Map layer names (services/map_layers.py) → (theme, data layer).  The map is
#: an explicit statement of which data the person wants to see; a toggle is
#: therefore evidence in its own right, not just a rendering preference.
_MAP_LAYER_SIGNALS: dict[str, tuple[str | None, str]] = {
    "walkability": ("walkability", "walkability"),
    "walk_scores": ("walkability", "walkability"),
    "crime": ("safety", "crime"),
    "crime_incidents": ("safety", "crime"),
    "nri": ("natural_hazard", "natural_hazard"),
    "nri_risk": ("natural_hazard", "natural_hazard"),
    "nri_tracts": ("natural_hazard", "natural_hazard"),
    "natural_hazard": ("natural_hazard", "natural_hazard"),
    "zhvi": ("market", "market"),
    "market": ("market", "market"),
    "market_heat": ("market", "market"),
    "market_heat_index": ("market", "market"),
    "sold_homes": ("market", "market"),
    "census": ("demographics", "demographics"),
    "census_tracts": ("demographics", "demographics"),
    "census_msa": ("demographics", "demographics"),
    "cbsa_counties": ("demographics", "demographics"),
    "demographics": ("demographics", "demographics"),
    "transit": ("transit", "transit"),
    "transit_routes": ("transit", "transit"),
    "transit_agencies": ("transit", "transit"),
    "transit_ridership": ("transit", "transit"),
    "transit_safety": ("transit", "transit"),
    "transit_route_zctas": ("transit", "transit"),
    "transit_route_places": ("transit", "transit"),
    "bike": ("bikeability", "bike"),
    "bike_routes": ("bikeability", "bike"),
    "bike_route_tracts": ("bikeability", "bike"),
    "bike_route_zctas": ("bikeability", "bike"),
    "bike_route_places": ("bikeability", "bike"),
    "commute": ("commute", "commute"),
    "house_commute": ("commute", "commute"),
    "property_notes": ("property_notes", "property_notes"),
    "linked_data": ("linked_data", "linked_data"),
    "place_boundaries": (None, "geography"),
    "zcta_boundaries": (None, "geography"),
}

_AREA_TYPES = {"city": "City", "zip": "ZIP", "county": "County", "msa": "Metro"}

#: Evidence thresholds by preference kind: (occurrences, distinct sessions).
_THRESHOLDS: dict[str, tuple[int, int]] = {
    "filter": (3, 2),
    "theme": (3, 2),
    "layer": (3, 2),
    "shortlist": (2, 1),
    "bundle": (4, 2),
}


# ── small helpers ─────────────────────────────────────────────────────────────


def _cfg(name: str, default):
    return getattr(settings, name, default)


def _enabled() -> bool:
    return bool(_cfg("preferences_enabled", True))


def _capture_enabled() -> bool:
    return _enabled() and bool(_cfg("preferences_capture_enabled", True))


def _conn():
    return store.get_conn()


def _slug(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower()).strip("-")
    return text or "unknown"


def _layer_slug(value: Any) -> str:
    """Layer keys use underscores (layer:natural_hazard), unlike entity slugs."""
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    return text or "unknown"


def _nice(value: Any) -> str:
    text = " ".join(str(value or "").split())
    return text.title() if text.isupper() else text


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(microsecond=0).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _as_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value).replace(tzinfo=None)
        except ValueError:
            return None
    return None


def _now() -> datetime:
    return memory.utcnow()


def _session_of(signal: dict) -> str:
    ts = _as_dt(signal.get("ts")) or _now()
    return str(signal.get("session_id") or f"day:{ts.date().isoformat()}")


_GENERIC_AREA_WORDS = {
    "the",
    "this",
    "that",
    "these",
    "those",
    "my",
    "our",
    "a",
    "an",
    "all",
    "any",
    "saved",
    "dataset",
    "data",
    "list",
    "area",
    "map",
    "city",
    "county",
    "metro",
    "neighborhood",
    "house",
    "houses",
    "home",
    "homes",
    "property",
    "properties",
    "result",
    "results",
    "search",
    "rankings",
    "ranking",
    "walk",
    "score",
    "price",
    "beds",
    "baths",
    "sqft",
    "size",
    "budget",
}


def _mentions_other_area(request: str, confirmed_value: str) -> bool:
    """A conservative guard for a place the planner did not resolve.

    The planner resolves known cities and ZIPs, so the dangerous case is an
    out-of-domain place (a neighborhood, a town with no inventory).  A 5-digit
    ZIP or a capitalised phrase after a locative preposition is enough to keep
    the user's explicit place and suppress a learned default.
    """
    text = str(request or "")
    confirmed = str(confirmed_value or "").strip().lower()
    zips = set(re.findall(r"\b\d{5}\b", text))
    if zips and all(zip_code != confirmed for zip_code in zips):
        return True
    pattern = r"\b(?:in|near|around|within|inside)\s+((?:[A-Z][\w.'-]*)(?:\s+(?:[A-Z][\w.'-]*)){0,3})"
    for match in re.finditer(pattern, text):
        phrase = match.group(1).strip()
        if phrase.split()[0].lower() in _GENERIC_AREA_WORDS:
            continue
        phrase_low = phrase.lower()
        if confirmed and (confirmed in phrase_low or phrase_low in confirmed):
            continue
        return True
    return False


def _human_age(value: Any) -> str:
    then = _as_dt(value)
    if not then:
        return ""
    days = max(0, (_now() - then).days)
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    if days < 30:
        return f"{days} days ago"
    months = days // 30
    return f"{months} month{'s' if months != 1 else ''} ago"


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _number(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}".rstrip("0").rstrip(".")


def _thresholds(kind: str) -> tuple[int, int]:
    base = (int(_cfg("preferences_min_occurrences", 3) or 3), int(_cfg("preferences_min_sessions", 2) or 2))
    if kind in ("filter", "theme", "layer"):
        return base  # configurable: the recurring-evidence thresholds
    if kind in _THRESHOLDS:
        return _THRESHOLDS[kind]  # shortlist and combination have their own shape
    return base


def _confidence(occurrences: int, sessions: int, last_seen: datetime | None, *, strong: bool = False) -> float:
    """Bounded confidence: volume, independence and recency, never a probability claim."""
    if occurrences <= 0:
        return 0.0
    base = 1.0 - math.exp(-occurrences / 2.5)
    session_factor = 1.0 - math.exp(-max(sessions, 0) / 2.0)
    recency = 0.5 ** (max(0.0, (_now() - (last_seen or _now())).total_seconds() / 86400.0) / 60.0)
    score = base * (0.60 + 0.25 * session_factor + 0.15 * recency)
    if strong:
        score = min(0.99, score + 0.12)
    return round(min(0.98, max(0.0, score)), 4)


def _confidence_label(value: float) -> str:
    if value >= 0.8:
        return "strong"
    if value >= 0.6:
        return "clear"
    if value >= 0.4:
        return "emerging"
    return "weak"


def _as_number(value: Any) -> float | None:
    """A finite number from JSON or DuckDB, never a bool and never NaN."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pref_number(pref: dict | None) -> float | None:
    """The number a numeric filter preference states: its median, or a scalar override."""
    value = (pref or {}).get("value") or {}
    for field_name in ("value", "median"):
        number = _as_number(value.get(field_name))
        if number is not None:
            return number
    return None


# ── plan → signal facts ───────────────────────────────────────────────────────


@dataclass
class SignalFacts:
    """The preference-relevant shape of one turn, with no question text."""

    semantic_keys: set[str] = field(default_factory=set)
    tables: set[str] = field(default_factory=set)
    filters: list[str] = field(default_factory=list)
    entity_filters: list[str] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    question_type: str = "analytical"
    operation: str | None = None
    scope: str = "general"
    house_tools: list[str] = field(default_factory=list)
    row_count: int | None = None

    def as_payload(self, question: str, agent_key: str) -> dict:
        filters = _extract_filter_keys(self.filters + self.entity_filters, self.entities)
        themes = _theme_keys(self.semantic_keys, self.tables, question, self.house_tools)
        layers = _layer_keys(self.tables, self.semantic_keys, self.house_tools)
        return {
            "agent": "house" if self.scope == "house" else "general",
            "agent_key": agent_key,
            "question_type": self.question_type,
            "operation": self.operation,
            "semantic_keys": sorted(self.semantic_keys),
            "tables": sorted(self.tables),
            "filter_keys": sorted(filters),
            "filter_values": {key: values for key, values in filters.items()},
            "theme_keys": sorted(f"theme:{theme}" for theme in themes),
            "layer_keys": sorted(f"layer:{layer}" for layer in layers),
            "house_tools": sorted(set(self.house_tools)),
            "row_count": self.row_count,
        }


def _plan_dict(plan: Any) -> dict:
    if plan is None:
        return {}
    if hasattr(plan, "to_dict"):
        try:
            return dict(plan.to_dict())
        except Exception:
            return {}
    return dict(plan) if isinstance(plan, dict) else {}


def _facts_from_turn(question: str, agent_key: str, plan: Any, metadata: dict | None) -> SignalFacts:
    """Merge the planned turn with the plans the tools actually executed."""
    meta = metadata or {}
    data = _plan_dict(plan) or _plan_dict(meta.get("plan"))
    facts = SignalFacts(
        semantic_keys={str(k) for k in data.get("semantic_keys") or [] if k},
        tables={str(t).lower() for t in data.get("required_tables") or [] if t},
        filters=[str(f) for f in data.get("filters") or [] if f],
        entity_filters=[str(f) for f in data.get("entity_filters") or [] if f],
        entities=[dict(e) for e in data.get("resolved_entities") or [] if isinstance(e, dict)],
        question_type=str(data.get("question_type") or "analytical"),
        operation=str(data.get("operation") or "") or None,
        scope="house" if agent_key.startswith("house:") else "general",
        house_tools=[str(n) for n in meta.get("tool_names") or [] if n],
    )

    for outcome in meta.get("tool_outcomes") or []:
        if not isinstance(outcome, dict):
            continue
        evidence = outcome.get("evidence") or {}
        facts.semantic_keys.update(str(k) for k in evidence.get("semantic_keys") or [] if k)
        facts.tables.update(str(t).lower() for t in evidence.get("tables_queried") or [] if t)
        facts.filters.extend(str(f) for f in evidence.get("filters") or [] if f)
        facts.entity_filters.extend(str(f) for f in evidence.get("entity_filters") or [] if f)
        facts.entities.extend(dict(e) for e in evidence.get("resolved_entities") or [] if isinstance(e, dict))
        if evidence.get("operation"):
            facts.operation = str(evidence["operation"])
        if evidence.get("question_type"):
            facts.question_type = str(evidence["question_type"])
        if facts.row_count is None and outcome.get("row_count") is not None:
            facts.row_count = int(outcome["row_count"])

    # A house turn may call a tool instead of ``query_database``; keep only the
    # house functions so a general tool name can never be read as a theme.
    if facts.scope == "house":
        facts.house_tools = [name for name in facts.house_tools if name in _HOUSE_TOOL_THEMES]

    # Last resort: plan the question deterministically.  This is the same planner
    # the turn used, so it adds no new interpretation; it only fills a missing
    # metadata field (e.g. a client that did not send a plan).
    if facts.scope == "general" and not facts.semantic_keys and not facts.tables and question.strip():
        try:
            from agents.query_planner import build_query_plan

            built = _plan_dict(build_query_plan(question))
            facts.semantic_keys.update(str(k) for k in built.get("semantic_keys") or [] if k)
            facts.tables.update(str(t).lower() for t in built.get("required_tables") or [] if t)
            facts.filters.extend(str(f) for f in built.get("filters") or [] if f)
            facts.entity_filters.extend(str(f) for f in built.get("entity_filters") or [] if f)
            facts.entities.extend(dict(e) for e in built.get("resolved_entities") or [] if isinstance(e, dict))
            facts.question_type = str(built.get("question_type") or facts.question_type)
            facts.operation = str(built.get("operation") or "") or facts.operation
        except Exception:
            logger.debug("preferences: plan fallback failed", exc_info=True)

    return facts


# ── filter extraction ─────────────────────────────────────────────────────────


def _extract_filter_keys(sql_fragments: Iterable[str], entities: Iterable[dict]) -> dict[str, list]:
    """Return ``{preference_key: [observed values]}`` for one turn.

    Only structural filter forms are read: a comparison, a BETWEEN or an IN on a
    house-owned column, plus the planner's already-resolved entities.  Plain
    projections and ``IS NOT NULL`` data-quality filters are not preferences.
    """
    text = " | ".join(str(f) for f in sql_fragments if f)
    out: dict[str, list] = {}

    def add(key: str, value: Any) -> None:
        out.setdefault(key, [])
        if value not in out[key]:
            out[key].append(value)

    for column, ops in _NUMERIC_RULES.items():
        for op, (key, _label, _unit) in ops.items():
            pattern = rf"(?<![A-Za-z0-9_.]){re.escape(column)}\s*{re.escape(op)}\s*{_NUM}"
            for match in re.finditer(pattern, text, re.I):
                try:
                    add(f"filter:{key}", float(match.group(1).replace(",", "")))
                except ValueError:
                    continue

    for column, (low_key, high_key) in _BETWEEN_RULES.items():
        pattern = rf"(?<![A-Za-z0-9_.]){re.escape(column)}\s+BETWEEN\s+{_NUM}\s+AND\s+{_NUM}"
        for match in re.finditer(pattern, text, re.I):
            try:
                add(f"filter:{low_key}", float(match.group(1).replace(",", "")))
                add(f"filter:{high_key}", float(match.group(2).replace(",", "")))
            except ValueError:
                continue

    for match in re.finditer(r"\bhouses\.(city|zip)\s+IN\s*\(([^)]*)\)", text, re.I):
        column = match.group(1).lower()
        for value in re.findall(r"'([^']*)'", match.group(2)):
            if value.strip():
                add(f"filter:{column}:{_slug(value)}", _nice(value))

    for match in re.finditer(r"\bhouses\.(city|zip)\s*=\s*'([^']*)'", text, re.I):
        column = match.group(1).lower()
        value = match.group(2).strip()
        if value:
            add(f"filter:{column}:{_slug(value)}", _nice(value))

    for entity in entities:
        if not isinstance(entity, dict):
            continue
        entity_type = str(entity.get("entity_type") or "").lower()
        if entity_type not in _AREA_TYPES:
            continue
        value = str(entity.get("value") or "").strip()
        if not value:
            continue
        add(f"filter:{entity_type}:{_slug(value)}", _nice(value))
    return out


# ── themes and layers ─────────────────────────────────────────────────────────


def _human_concept(key: str) -> str:
    overrides = {
        "zhvi": "Home values (ZHVI)",
        "nri_overall_risk": "Overall hazard risk",
        "house_walk_score": "Walk Score",
        "house_bike_score": "Bike Score",
        "house_transit_score": "Transit Score",
        "house_commute_drive": "Commute time",
        "house_list_price": "List price",
        "house_inventory": "Saved homes",
        "crime_incidents": "Crime incidents",
        "msa_population": "Metro population",
    }
    if key in overrides:
        return overrides[key]
    return " ".join(part.capitalize() for part in re.split(r"[_\s]+", key) if part)


def _theme_keys(
    semantic_keys: Iterable[str],
    tables: Iterable[str],
    question: str = "",
    house_tools: Iterable[str] = (),
) -> set[str]:
    """Theme keys from concepts, used tables, house tools and a keyword fallback."""
    keys = {str(k).lower() for k in semantic_keys if k}
    table_set = {str(t).lower() for t in tables if t}
    themes: set[str] = set()
    for rule_key, _label, concept_tokens, table_tokens, _words in _THEME_RULES:
        if any(token in key for key in keys for token in concept_tokens):
            themes.add(rule_key)
        elif any(table in table_set for table in table_tokens):
            themes.add(rule_key)
    for tool in house_tools:
        theme = _HOUSE_TOOL_THEMES.get(str(tool))
        if theme:
            themes.add(theme)

    # Unmapped concepts still become a theme, but not data-quality or count keys:
    # "which houses are missing a walk score" is not a preference.
    matched = {
        key
        for key in keys
        if not any(
            token in key for token in ("missing", "inventory", "count", "metadata", "unloaded", "schema", "membership")
        )
    }
    mapped = {
        key
        for key in matched
        if any(token in key for _k, _l, concept_tokens, _t, _w in _THEME_RULES for token in concept_tokens)
    }
    for key in sorted(matched - mapped)[:2]:
        themes.add(key)

    # Keyword fallback runs alongside the concept mapping: a question can name a
    # theme the catalog has no concept for (schools, renovations) while still
    # matching a generic concept (house_inventory).  The threshold, not the
    # extractor, decides whether one mention becomes a pattern.
    low = (question or "").lower()
    if low:
        for rule_key, _label, _concept_tokens, _table_tokens, words in _THEME_RULES:
            if any(re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", low) for word in words):
                themes.add(rule_key)
    return themes


def _layer_keys(
    tables: Iterable[str],
    semantic_keys: Iterable[str],
    house_tools: Iterable[str] = (),
) -> set[str]:
    table_set = {str(t).lower() for t in tables if t}
    keys = {str(k).lower() for k in semantic_keys if k}
    layers: set[str] = set()
    for table in table_set:
        if table in _TABLE_LAYERS:
            layers.add(_TABLE_LAYERS[table][0])
    if any("walk" in key or "bike_score" in key or "transit_score" in key for key in keys):
        layers.add("walkability")
    if any("commute" in key for key in keys):
        layers.add("commute")
    for tool in house_tools:
        layer = _HOUSE_TOOL_LAYERS.get(str(tool))
        if layer:
            layers.add(layer)
    if not layers and "houses" in table_set:
        layers.add("inventory")
    return layers


# ── aggregation ───────────────────────────────────────────────────────────────


@dataclass
class _Agg:
    key: str
    kind: str
    occurrences: int = 0
    sessions: set[str] = field(default_factory=set)
    days: set[str] = field(default_factory=set)
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    values: list = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    agents: set[str] = field(default_factory=set)

    def add(self, signal: dict, value: Any = None) -> None:
        ts = _as_dt(signal.get("ts")) or _now()
        self.occurrences += 1
        self.sessions.add(_session_of(signal))
        self.days.add(ts.date().isoformat())
        self.first_seen = min(self.first_seen, ts) if self.first_seen else ts
        self.last_seen = max(self.last_seen, ts) if self.last_seen else ts
        agent = str((signal.get("payload") or {}).get("agent") or "")
        if agent:
            self.agents.add(agent)
        if value is not None:
            self.values.append(value)
        if len(self.evidence) < 10:
            self.evidence.append(
                {
                    "at": _iso(ts),
                    "agent": agent or "app",
                    "session": _session_of(signal)[:80],
                }
            )


def _label_for_filter(key: str, values: list) -> tuple[str, dict]:
    metric = key.split(":", 1)[1] if ":" in key and not key.startswith("filter:city:") else ""
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    if key.startswith("filter:city:"):
        value = _nice(values[-1]) if values else key.rsplit(":", 1)[1].replace("-", " ").title()
        return f"City: {value}", {"entity_type": "city", "column": "houses.city", "value": value}
    if key.startswith("filter:zip:"):
        value = str(values[-1]) if values else key.rsplit(":", 1)[1]
        return f"ZIP: {value}", {"entity_type": "zip", "column": "houses.zip", "value": value}
    if key.startswith("filter:county:"):
        value = _nice(values[-1]) if values else key.rsplit(":", 1)[1].replace("-", " ").title()
        return f"County: {value}", {"entity_type": "county", "value": value}
    if key.startswith("filter:msa:"):
        value = _nice(values[-1]) if values else key.rsplit(":", 1)[1].replace("-", " ").title()
        return f"Metro: {value}", {"entity_type": "msa", "value": value}

    median = statistics.median(nums) if nums else None
    value = {
        "metric": metric,
        "median": median,
        "min": min(nums) if nums else None,
        "max": max(nums) if nums else None,
        "samples": sorted(set(nums))[-12:],
    }
    if median is None:
        return "Recurring filter", value
    if metric == "max_price":
        label = f"Price ceiling around {_money(median)}"
    elif metric == "min_price":
        label = f"Price floor around {_money(median)}"
    elif metric == "min_beds":
        label = f"Usually {_number(median)}+ bedrooms"
    elif metric == "max_beds":
        label = f"Up to {_number(median)} bedrooms"
    elif metric == "min_baths":
        label = f"Usually {_number(median)}+ bathrooms"
    elif metric == "max_baths":
        label = f"Up to {_number(median)} bathrooms"
    elif metric == "min_sqft":
        label = f"Usually {_number(median)}+ sq ft"
    elif metric == "max_sqft":
        label = f"Up to {_number(median)} sq ft"
    elif metric == "min_walk_score":
        label = f"Walk Score {_number(median)}+"
    elif metric == "min_bike_score":
        label = f"Bike Score {_number(median)}+"
    elif metric == "min_transit_score":
        label = f"Transit Score {_number(median)}+"
    elif metric == "max_commute_drive":
        label = f"Commute under {_number(median)} min"
    elif metric == "max_hoa":
        label = f"HOA under {_money(median)}/month"
    elif metric == "min_year_built":
        label = f"Built since {_number(median)}"
    else:
        label = "Recurring filter"
    return label, value


def _candidate_from_agg(agg: _Agg) -> dict:
    if agg.kind == "filter":
        label, value = _label_for_filter(agg.key, agg.values)
    elif agg.kind == "theme":
        theme = agg.key.split(":", 1)[1]
        label, value = _THEME_LABELS.get(theme, _human_concept(theme)), {"theme": theme}
    else:
        label = _LAYER_LABELS.get(agg.key.split(":", 1)[1], _human_concept(agg.key.split(":", 1)[1]))
        value = {"layer": agg.key.split(":", 1)[1]}
    confidence = _confidence(agg.occurrences, len(agg.sessions), agg.last_seen)
    return {
        "preference_key": agg.key,
        "kind": agg.kind,
        "label": label,
        "value": value,
        "occurrences": agg.occurrences,
        "sessions": len(agg.sessions),
        "days": len(agg.days),
        "first_seen_at": agg.first_seen,
        "last_seen_at": agg.last_seen,
        "confidence": confidence,
        "evidence": agg.evidence,
        "agents": sorted(agg.agents),
    }


def _collect_individual(signals: list[dict]) -> dict[str, _Agg]:
    """Aggregate filter/theme/layer keys from turn and UI signals."""
    aggs: dict[str, _Agg] = {}
    for signal in signals:
        payload = signal.get("payload") or {}
        for key in payload.get("filter_keys") or []:
            key = str(key)
            if not key.startswith("filter:"):
                continue
            agg = aggs.setdefault(key, _Agg(key, "filter"))
            values = (payload.get("filter_values") or {}).get(key) or []
            # One signal is one observation of the key, even when the turn named
            # two cities: a session count must not be inflated by an IN list.
            agg.add(signal)
            for value in values:
                if value not in agg.values:
                    agg.values.append(value)
        for key in payload.get("theme_keys") or []:
            key = str(key)
            if not key.startswith("theme:"):
                continue
            aggs.setdefault(key, _Agg(key, "theme")).add(signal)
        for key in payload.get("layer_keys") or []:
            key = str(key)
            if not key.startswith("layer:"):
                continue
            aggs.setdefault(key, _Agg(key, "layer")).add(signal)
    return aggs


def _passes(agg: _Agg) -> bool:
    min_occ, min_sessions = _thresholds(agg.kind)
    if agg.occurrences < min_occ or len(agg.sessions) < min_sessions:
        return False
    fresh = int(_cfg("preferences_fresh_days", 180) or 0)
    if fresh > 0 and agg.last_seen and (_now() - agg.last_seen).days > fresh:
        return False  # a stale pattern is history, not a current suggestion
    return True


def _bundle_label(keys: list[str], labels: dict[str, str]) -> str:
    cats = {k.split(":", 1)[0] for k in keys}
    parts = [labels.get(k, _human_concept(k.split(":", 1)[-1])) for k in keys]
    if cats == {"filter"}:
        return (
            f"Usually combine {parts[0].lower()} with {parts[1].lower()}"
            if len(parts) == 2
            else "Recurring filter combination"
        )
    if "theme" in cats and "filter" in cats:
        theme = parts[[k.split(":", 1)[0] for k in keys].index("theme")]
        filt = parts[[k.split(":", 1)[0] for k in keys].index("filter")]
        return f"Usually search {theme.lower()} with {filt.lower()}"
    if "layer" in cats and "filter" in cats:
        layer = parts[[k.split(":", 1)[0] for k in keys].index("layer")]
        filt = parts[[k.split(":", 1)[0] for k in keys].index("filter")]
        return f"Usually search {filt.lower()} using {layer.lower()}"
    if "theme" in cats and "layer" in cats:
        theme = parts[[k.split(":", 1)[0] for k in keys].index("theme")]
        layer = parts[[k.split(":", 1)[0] for k in keys].index("layer")]
        return f"Usually explore {theme.lower()} with {layer.lower()}"
    return "Recurring combination"


def _dimension(key: str) -> str:
    """The dimension a filter measures: `min_beds` and `max_beds` are one thing."""
    metric = key.split(":", 1)[1] if ":" in key else key
    if metric in _AREA_TYPES or key.startswith(("filter:city:", "filter:zip:", "filter:county:", "filter:msa:")):
        return "area"
    return re.sub(r"^(min|max)_", "", metric)


def _collect_bundles(signals: list[dict], individual: dict[str, dict]) -> dict[str, dict]:
    """Co-occurrence across filters, themes and layers — the actual combination signal."""
    supported = {key: cand for key, cand in individual.items() if key != "bundle:search_profile"}
    if len(supported) < 2:
        return {}
    labels = {key: cand["label"] for key, cand in supported.items()}

    pair_stats: dict[tuple[str, str], dict] = {}
    for signal in signals:
        payload = signal.get("payload") or {}
        present = [
            key
            for key in list(payload.get("filter_keys") or [])
            + list(payload.get("theme_keys") or [])
            + list(payload.get("layer_keys") or [])
            if key in supported
        ]
        present = sorted(set(present))
        for i, a in enumerate(present):
            for b in present[i + 1 :]:
                ca, cb = a.split(":", 1)[0], b.split(":", 1)[0]
                if {ca, cb} == {"layer"} or {ca, cb} == {"theme"}:
                    continue  # two themes or two layers co-occur too easily to mean a combination
                if ca == cb == "filter" and _dimension(a) == _dimension(b):
                    continue  # max_price/min_price are one dimension, not a combination
                stat = pair_stats.setdefault(
                    (a, b), {"occurrences": 0, "sessions": set(), "dates": set(), "last": None, "first": None}
                )
                stat["occurrences"] += 1
                stat["sessions"].add(_session_of(signal))
                ts = _as_dt(signal.get("ts")) or _now()
                stat["dates"].add(ts.date().isoformat())
                stat["last"] = max(stat["last"], ts) if stat["last"] else ts
                stat["first"] = min(stat["first"], ts) if stat["first"] else ts

    min_occ, min_sessions = _thresholds("bundle")
    ranked = sorted(
        (
            (pair, stat)
            for pair, stat in pair_stats.items()
            if stat["occurrences"] >= min_occ
            and len(stat["sessions"]) >= min_sessions
            and (
                int(_cfg("preferences_fresh_days", 180) or 0) <= 0
                or not stat["last"]
                or (_now() - stat["last"]).days <= int(_cfg("preferences_fresh_days", 180) or 0)
            )
        ),
        key=lambda item: (-item[1]["occurrences"], item[0]),
    )[:6]

    out: dict[str, dict] = {}
    for (a, b), stat in ranked:
        members = [a, b]
        key = "bundle:" + "+".join(_slug(m.replace(":", "-")) for m in sorted(members))
        conf = min(supported[a]["confidence"], supported[b]["confidence"]) * 0.85 + 0.15 * min(
            1.0, stat["occurrences"] / 8
        )
        out[key] = {
            "preference_key": key,
            "kind": "bundle",
            "label": _bundle_label(members, labels),
            "value": {"members": members, "categories": sorted({m.split(":", 1)[0] for m in members})},
            "occurrences": stat["occurrences"],
            "sessions": len(stat["sessions"]),
            "days": len(stat["dates"]),
            "first_seen_at": stat["first"],
            "last_seen_at": stat["last"],
            "confidence": round(min(0.97, conf), 4),
            "evidence": [
                {"at": _iso(stat["last"]), "agent": "combined", "session": ""},
            ],
            "agents": [],
        }

    # One human-readable search style, built only when all three categories exist.
    top_filter = max(
        (c for c in supported.values() if c["kind"] == "filter"),
        key=lambda c: (c["confidence"], c["occurrences"]),
        default=None,
    )
    top_theme = max(
        (c for c in supported.values() if c["kind"] == "theme"),
        key=lambda c: (c["confidence"], c["occurrences"]),
        default=None,
    )
    top_layer = max(
        (c for c in supported.values() if c["kind"] == "layer"),
        key=lambda c: (c["confidence"], c["occurrences"]),
        default=None,
    )
    if top_filter and top_theme and top_layer:
        members = [top_filter["preference_key"], top_theme["preference_key"], top_layer["preference_key"]]
        matching = [
            s
            for s in signals
            if len(
                set(members)
                & set(
                    list((s.get("payload") or {}).get("filter_keys") or [])
                    + list((s.get("payload") or {}).get("theme_keys") or [])
                    + list((s.get("payload") or {}).get("layer_keys") or [])
                )
            )
            >= 2
        ]
        sessions = {_session_of(s) for s in matching}
        min_occ, min_sessions = _thresholds("bundle")
        if len(matching) >= min_occ and len(sessions) >= min_sessions:
            ts = [_as_dt(s.get("ts")) for s in matching]
            ts = [t for t in ts if t]
            out["bundle:search_profile"] = {
                "preference_key": "bundle:search_profile",
                "kind": "bundle",
                "label": f"Search style: {top_filter['label']}, {top_theme['label']}, {top_layer['label']}",
                "value": {"members": members, "categories": ["filter", "theme", "layer"]},
                "occurrences": len(matching),
                "sessions": len(sessions),
                "days": len({t.date().isoformat() for t in ts}),
                "first_seen_at": min(ts) if ts else None,
                "last_seen_at": max(ts) if ts else None,
                "confidence": round(min(c["confidence"] for c in (top_filter, top_theme, top_layer)) * 0.95, 4),
                "evidence": [{"at": _iso(max(ts)) if ts else None, "agent": "combined", "session": ""}],
                "agents": [],
            }
    return out


def _collect_shortlist(conn, user_id: str) -> dict[str, dict]:
    """Patterns across the homes the user actually hearted (the strongest signal)."""
    memory.backfill_favorites(conn, user_id)
    rows = conn.execute(
        """
        SELECT h.house_id, h.city, h.price, h.beds, h.baths, h.sqft, h.walk_score, h.transit_score, f.created_at
        FROM user_favorites f JOIN houses h ON h.house_id = f.house_id
        WHERE f.user_id = ?
        ORDER BY f.created_at, h.house_id
        """,
        [user_id],
    ).fetchall()
    if len(rows) < 2:
        return {}
    out: dict[str, dict] = {}

    def add(key: str, label: str, value: dict, count: int, ts: list) -> None:
        dates = [t for t in ts if isinstance(t, datetime)]
        out[key] = {
            "preference_key": key,
            "kind": "shortlist",
            "label": label,
            "value": value,
            "occurrences": count,
            "sessions": 1,
            "days": len({t.date().isoformat() for t in dates}) or 1,
            "first_seen_at": min(dates) if dates else None,
            "last_seen_at": max(dates) if dates else None,
            "confidence": _confidence(count, 1, max(dates) if dates else None, strong=True),
            "evidence": [{"at": _iso(max(dates)) if dates else None, "agent": "shortlist", "session": "saved homes"}],
            "agents": ["shortlist"],
        }

    cities: dict[str, list] = {}
    prices: dict[int, list] = {}
    beds: dict[str, list] = {}
    sqft: dict[int, list] = {}
    walkable: list = []
    transit: list = []
    for house_id, city, price, bed, _bath, area, walk, transit_score, created in rows:
        if city:
            cities.setdefault(_nice(city), []).append(created)
        if price:
            prices.setdefault(int(float(price) // 100_000) * 100_000, []).append(created)
        if bed is not None:
            beds.setdefault(_number(float(bed)), []).append(created)
        if area:
            sqft.setdefault(int(float(area) // 500) * 500, []).append(created)
        if walk is not None and float(walk) >= 70:
            walkable.append(created)
        if transit_score is not None and float(transit_score) >= 50:
            transit.append(created)

    for city, ts in cities.items():
        if len(ts) >= 2:
            add(
                f"shortlist:city:{_slug(city)}",
                f"Shortlisted homes in {city}",
                {"entity_type": "city", "value": city, "houses": len(ts)},
                len(ts),
                ts,
            )
    for bucket, ts in prices.items():
        if len(ts) >= 2:
            add(
                f"shortlist:price:{bucket}",
                f"Shortlisted homes around {_money(bucket)}–{_money(bucket + 100_000)}",
                {"min": bucket, "max": bucket + 100_000, "houses": len(ts)},
                len(ts),
                ts,
            )
    for label, ts in beds.items():
        if len(ts) >= 2:
            add(
                f"shortlist:beds:{_slug(label)}",
                f"Shortlisted {label}-bedroom homes",
                {"beds": label, "houses": len(ts)},
                len(ts),
                ts,
            )
    for bucket, ts in sqft.items():
        if len(ts) >= 2:
            add(
                f"shortlist:sqft:{bucket}",
                f"Shortlisted homes around {_number(bucket)}–{_number(bucket + 500)} sq ft",
                {"min": bucket, "max": bucket + 500, "houses": len(ts)},
                len(ts),
                ts,
            )
    if len(walkable) >= 2:
        add(
            "shortlist:walkable",
            "Shortlisted walkable homes (Walk Score 70+)",
            {"min_walk_score": 70, "houses": len(walkable)},
            len(walkable),
            walkable,
        )
    if len(transit) >= 2:
        add(
            "shortlist:transit",
            "Shortlisted transit-rich homes (Transit Score 50+)",
            {"min_transit_score": 50, "houses": len(transit)},
            len(transit),
            transit,
        )
    return out


def _favorite_tolerance_rows(conn, user_id: str, *, with_commute: bool) -> list:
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
            return conn.execute(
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
    return conn.execute(
        """
        SELECT f.house_id, h.address, h.city, h.price, f.created_at, NULL
        FROM user_favorites f JOIN houses h ON h.house_id = f.house_id
        WHERE f.user_id = ?
        ORDER BY f.created_at, f.house_id
        """,
        [user_id],
    ).fetchall()


def _add_tolerance(out: dict[str, dict], rows: list, metric: str, stated: float, total: int) -> None:
    """Build one price or commute tolerance from at least two over-limit hearts."""
    if len(rows) < 2:
        return
    known: list[tuple] = []
    over: list[tuple] = []
    for house_id, address, city, price, created, drive_min in rows:
        amount = _as_number(price if metric == "max_price" else drive_min)
        if amount is None:
            continue
        item = (house_id, address, city, created, amount)
        known.append(item)
        if amount > stated:
            over.append(item)
    if len(over) < 2:
        return  # one expensive heart is an outlier, not a tolerance
    highest = max(item[4] for item in over)
    step = 5_000 if metric == "max_price" else 5
    suggested = math.ceil(highest / step) * step
    if suggested <= stated:
        return
    over.sort(key=lambda item: (-item[4], item[0]))
    houses = [
        {
            "house_id": house_id,
            "address": address or city or house_id,
            "value": amount,
            "over_by": amount - stated,
        }
        for house_id, address, city, _created, amount in over[:8]
    ]
    evidence = [
        {
            "at": _iso(created) if created else None,
            "agent": "shortlist",
            "session": "saved home",
            "house_id": house_id,
            "address": address or city or house_id,
            "value": amount,
            "over_by": amount - stated,
        }
        for house_id, address, city, created, amount in over[:8]
    ]
    dates = [item[3] for item in over if item[3] is not None]
    last_seen = max(dates) if dates else None
    first_seen = min(dates) if dates else None
    days = len({(d.date() if isinstance(d, datetime) else d).isoformat() for d in dates}) or 1
    if metric == "max_price":
        criterion_key = "filter:max_price"
        basis = "hearted homes" if len(known) == total else "hearted homes with a price"
        label = f"Raise the price ceiling to {_money(suggested)}"
        summary = (
            f"{len(over)} of {len(known)} {basis} cost more than your stated "
            f"{_money(stated)} ceiling. The highest is {_money(highest)}."
        )
    else:
        criterion_key = "filter:max_commute_drive"
        label = f"Allow a {_number(suggested)} min commute"
        summary = (
            f"{len(over)} of {len(known)} hearted homes with a drive time are over your stated "
            f"{_number(stated)} min limit. The longest is {_number(highest)} min."
        )
    key = f"tolerance:{metric}"
    out[key] = {
        "preference_key": key,
        "kind": "tolerance",
        "label": label,
        "value": {
            "criterion": metric,
            "criterion_key": criterion_key,
            "metric": metric,
            "stated": stated,
            "suggested": suggested,
            "above": len(over),
            "known": len(known),
            "total": total,
            "highest": highest,
            "houses": houses,
            "summary": summary,
        },
        "occurrences": len(over),
        "sessions": 1,
        "days": days,
        "first_seen_at": first_seen,
        "last_seen_at": last_seen,
        "confidence": _confidence(len(over), 1, last_seen, strong=True),
        "evidence": evidence,
        "agents": ["shortlist"],
    }


def _collect_tolerances(conn, user_id: str, existing: dict[str, dict]) -> dict[str, dict]:
    """Compare a confirmed budget or commute limit with the homes actually hearted."""
    price_pref = existing.get("filter:max_price")
    drive_pref = existing.get("filter:max_commute_drive")
    price_limit = _pref_number(price_pref) if (price_pref or {}).get("status") == "confirmed" else None
    drive_limit = _pref_number(drive_pref) if (drive_pref or {}).get("status") == "confirmed" else None
    if price_limit is None and drive_limit is None:
        return {}
    memory.backfill_favorites(conn, user_id)
    out: dict[str, dict] = {}
    if price_limit is not None:
        rows = _favorite_tolerance_rows(conn, user_id, with_commute=False)
        _add_tolerance(out, rows, "max_price", price_limit, len(rows))
    if drive_limit is not None:
        rows = _favorite_tolerance_rows(conn, user_id, with_commute=True)
        _add_tolerance(out, rows, "max_commute_drive", drive_limit, len(rows))
    return out


def _merge_decisions(candidates: dict[str, dict], existing: dict[str, dict]) -> list[dict]:
    """Preserve confirmed and still-suppressed decisions while updating evidence."""
    now = _now()
    out: list[dict] = []
    for key, cand in candidates.items():
        prev = existing.get(key)
        status, source, value, label = "suggested", "observed", cand["value"], cand["label"]
        decided_at = suppressed_until = None
        if prev and prev["status"] == "confirmed":
            status, source = "confirmed", "confirmed"
            value, label = prev["value"], prev["label"]
            decided_at = prev["decided_at"]
        elif (
            prev
            and prev["status"] == "dismissed"
            and _as_dt(prev.get("suppressed_until"))
            and _as_dt(prev.get("suppressed_until")) > now
        ):
            status, source, value, label = "dismissed", prev.get("source") or "observed", prev["value"], prev["label"]
            decided_at, suppressed_until = prev["decided_at"], prev["suppressed_until"]
        evidence = list(cand["evidence"])
        if status != "suggested":
            evidence.insert(0, {"at": _iso(now), "agent": "observed", "session": ""})
            evidence.append({"observed": cand["value"], "occurrences": cand["occurrences"]})
        out.append(
            {
                **cand,
                "status": status,
                "source": source,
                "label": label,
                "value": value,
                "decided_at": decided_at,
                "suppressed_until": suppressed_until,
                "evidence": evidence[:12],
                "updated_at": now,
            }
        )
    return out


def rebuild(user_id: str = DEFAULT_USER) -> dict:
    """Recompute preferences from evidence.  Idempotent; never demotes a decision."""
    if not _enabled():
        return {"enabled": False, "signals": 0, "preferences": 0}
    conn = _conn()
    memory.ensure_tables(conn)
    signals = memory.load_signals(conn, user_id=user_id)
    existing = {p["preference_key"]: p for p in memory.load_preferences(conn, user_id)}

    aggs = _collect_individual(signals)
    individual = {key: _candidate_from_agg(agg) for key, agg in aggs.items() if _passes(agg)}
    bundles = _collect_bundles(signals, individual)
    shortlist = _collect_shortlist(conn, user_id)
    tolerances = _collect_tolerances(conn, user_id, existing)

    candidates = {**individual, **bundles, **shortlist, **tolerances}
    merged = _merge_decisions(candidates, existing)

    for pref in merged:
        memory.upsert_preference(conn, pref, user_id)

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
        memory.delete_preference(conn, key, user_id)

    prefs = memory.load_preferences(conn, user_id)
    return {
        "enabled": True,
        "signals": len(signals),
        "preferences": len(prefs),
        "suggested": sum(1 for p in prefs if p["status"] == "suggested"),
        "confirmed": sum(1 for p in prefs if p["status"] == "confirmed"),
    }


# ── capture ───────────────────────────────────────────────────────────────────


def _maybe_rebuild() -> None:
    if _cfg("preferences_rebuild_after_signal", True):
        try:
            rebuild()
        except Exception:
            logger.debug("preferences: rebuild after signal failed", exc_info=True)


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
    # A refusal, an empty result or a failure is not evidence of interest.  Any
    # future code in answer_status.CODES is non-success automatically.
    if status and status != "ok":
        return None
    try:
        facts = _facts_from_turn(question or "", agent_key, plan, meta)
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
        inserted = memory.insert_signal(
            _conn(),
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
        inserted = memory.insert_signal(
            _conn(),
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


def _house_snapshot(house_id: str) -> dict:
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


def record_favorite(house_id: str, is_favorite: bool, *, user_id: str = DEFAULT_USER) -> bool:
    """Update the shortlist and append an auditable favorite signal."""
    try:
        conn = _conn()
        if is_favorite:
            memory.set_favorite(conn, house_id, user_id=user_id)
        else:
            memory.remove_favorite(conn, house_id, user_id=user_id)
        # The shortlist is feature state and must keep tracking even while
        # capture is switched off; only the audit signal is optional.
        key = f"favorite:{house_id}:{int(bool(is_favorite))}:{_now().strftime('%Y%m%d%H%M%S%f')}"
        return record_event(
            "favorite_added" if is_favorite else "favorite_removed",
            {"is_favorite": bool(is_favorite), "snapshot": _house_snapshot(house_id)},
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
        memory.set_fact(_conn(), "work_location", value, source="commute", user_id=user_id)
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
        memory.delete_fact(_conn(), "work_location", user_id)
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


def purge(days: int | None = None, *, user_id: str = DEFAULT_USER) -> int:
    window = int(days if days is not None else _cfg("preferences_signal_retention_days", 365) or 365)
    return memory.purge_signals(_conn(), window, user_id)


# ── review and read model ─────────────────────────────────────────────────────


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
            f"({pref['days']} {'day' if pref['days'] == 1 else 'days'}); last {_human_age(pref.get('last_seen_at')) or 'recently'}."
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


def _facts_view(conn, user_id: str) -> dict[str, dict]:
    facts = memory.load_facts(conn, user_id)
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


def profile(user_id: str = DEFAULT_USER) -> dict:
    """The whole reviewable profile: facts, summary, and every preference by status."""
    conn = _conn()
    memory.ensure_tables(conn)
    prefs = memory.load_preferences(conn, user_id)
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
    facts = _facts_view(conn, user_id)

    def top(kind: str, limit: int = 3) -> list[dict]:
        pool = confirmed + suggested
        return [p for p in pool if p["kind"] == kind][:limit]

    active = confirmed + suggested
    search_profile = next((p for p in active if p["key"] == "bundle:search_profile"), None)
    stats = memory.signal_stats(conn, user_id)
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


def _rebuild_quietly(user_id: str = DEFAULT_USER) -> None:
    """Refresh derived suggestions without turning a saved decision into an HTTP error."""
    try:
        rebuild(user_id)
    except Exception:
        logger.debug("preferences: rebuild after confirm failed", exc_info=True)


def _confirm_tolerance(conn, pref: dict, *, user_id: str) -> dict:
    """Accept a tolerance by widening the underlying budget/commute filter."""
    data = dict(pref.get("value") or {})
    criterion_key = str(data["criterion_key"])
    suggested = _as_number(data.get("suggested"))
    if suggested is None:
        raise KeyError(pref["preference_key"])
    target = memory.get_preference(conn, criterion_key, user_id)
    current_limit = _pref_number(target)
    now = _now()

    # The stated limit moved above the old suggestion while the card was open.
    # There is nothing to widen; drop the stale card and let rebuild re-evaluate.
    if current_limit is not None and suggested <= current_limit:
        memory.delete_preference(conn, pref["preference_key"], user_id)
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
    label, _ = _label_for_filter(criterion_key, [suggested])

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
    memory.upsert_preference(conn, updated, user_id)
    memory.delete_preference(conn, pref["preference_key"], user_id)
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
    conn = _conn()
    memory.ensure_tables(conn)
    pref = memory.get_preference(conn, preference_key, user_id)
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
    memory.upsert_preference(conn, updated, user_id)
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
    conn = _conn()
    memory.ensure_tables(conn)
    pref = memory.get_preference(conn, preference_key, user_id)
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
    memory.upsert_preference(conn, updated, user_id)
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
    conn = _conn()
    memory.ensure_tables(conn)
    if preference_key:
        memory.delete_preference(conn, preference_key, user_id)
        rebuild(user_id)
    else:
        for pref in memory.load_preferences(conn, user_id):
            if pref["status"] == "confirmed" and not include_confirmed:
                continue
            memory.delete_preference(conn, pref["preference_key"], user_id)
        rebuild(user_id)
    return profile(user_id)


def set_fact(fact_key: str, value: Any, *, source: str = "explicit", user_id: str = DEFAULT_USER) -> dict:
    conn = _conn()
    memory.ensure_tables(conn)
    memory.set_fact(conn, fact_key, value, source=source, user_id=user_id)
    return profile(user_id)


def delete_fact(fact_key: str, *, user_id: str = DEFAULT_USER) -> dict:
    conn = _conn()
    memory.ensure_tables(conn)
    memory.delete_fact(conn, fact_key, user_id)
    if fact_key == "work_location":
        try:
            store.delete_setting("work_location")
        except Exception:
            logger.debug("preferences: clearing legacy work location failed", exc_info=True)
    return profile(user_id)


def delete_all(*, include_confirmed: bool = True, user_id: str = DEFAULT_USER) -> dict:
    """Forget learned preferences, facts and evidence; explicit saved homes stay.

    The shortlist is re-derived from the favorites that remain, so the map's
    hearts and the Preferences panel cannot disagree after a forget.
    """
    conn = _conn()
    memory.ensure_tables(conn)
    memory.delete_all(conn, user_id, include_confirmed=include_confirmed)
    try:
        store.delete_setting("work_location")
    except Exception:
        logger.debug("preferences: clearing legacy work location failed", exc_info=True)
    try:
        rebuild(user_id)
    except Exception:
        logger.debug("preferences: rebuild after forget failed", exc_info=True)
    return profile(user_id)


# ── application seams ─────────────────────────────────────────────────────────


def prompt_context(user_id: str = DEFAULT_USER) -> str:
    """A short, precedence-aware block for the agents' system prompts.

    Confirmed preferences only: a suggestion is a question for the user, not an
    instruction to the model.  The block explicitly forbids adding filters,
    metrics or numbers, so it cannot become a second planning channel.
    """
    if not _enabled() or not _cfg("preferences_context_enabled", True):
        return ""
    try:
        conn = _conn()
        confirmed = [p for p in memory.load_preferences(conn, user_id) if p["status"] == "confirmed"]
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


def apply_confirmed_defaults(plan: Any, request: str = "", user_id: str = DEFAULT_USER) -> list[str]:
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
        conn = _conn()
        confirmed = [
            p
            for p in memory.load_preferences(conn, user_id)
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
