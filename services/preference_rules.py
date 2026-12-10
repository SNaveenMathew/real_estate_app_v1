"""Taxonomy and pure helpers for the user-preference layer.

This module owns the small, stable vocabulary: which columns become which
preference, which tables map to data layers, the review thresholds, and the
formatting helpers shared by signal analysis and the public service.  It holds
no database access and no HTTP behaviour.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any

import db.user_memory as memory
from config import settings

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
