"""Signal analysis for the user-preference layer.

The public service captures typed turns and UI events; this module turns that
evidence into reviewable candidates.  It reads no HTTP state and writes no
preferences: the only database calls are the shortlist and tolerance row
helpers in ``preference_store``.  Everything here is deterministic, so the same
signals always produce the same candidates.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

from services import preference_store as prefs_store
from services.preference_rules import (
    _AREA_TYPES,
    _BETWEEN_RULES,
    _HOUSE_TOOL_LAYERS,
    _HOUSE_TOOL_THEMES,
    _LAYER_LABELS,
    _NUM,
    _NUMERIC_RULES,
    _TABLE_LAYERS,
    _THEME_LABELS,
    _THEME_RULES,
    _as_dt,
    _as_number,
    _cfg,
    _confidence,
    _human_concept,
    _iso,
    _money,
    _nice,
    _now,
    _number,
    _pref_number,
    _session_of,
    _slug,
    _thresholds,
)

logger = logging.getLogger(__name__)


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
    rows = prefs_store.shortlist_rows(conn, user_id)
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
    out: dict[str, dict] = {}
    if price_limit is not None:
        rows = prefs_store.tolerance_rows(conn, user_id, with_commute=False)
        _add_tolerance(out, rows, "max_price", price_limit, len(rows))
    if drive_limit is not None:
        rows = prefs_store.tolerance_rows(conn, user_id, with_commute=True)
        _add_tolerance(out, rows, "max_commute_drive", drive_limit, len(rows))
    return out


def merge_decisions(candidates: dict[str, dict], existing: dict[str, dict]) -> list[dict]:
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


# Public names used by the service; the underscore originals stay importable for tests.
facts_from_turn = _facts_from_turn
label_for_filter = _label_for_filter


def build_candidates(signals: list[dict], existing: dict[str, dict], conn, user_id: str) -> dict[str, dict]:
    """Every reviewable candidate from the retained evidence."""
    aggs = _collect_individual(signals)
    individual = {key: _candidate_from_agg(agg) for key, agg in aggs.items() if _passes(agg)}
    bundles = _collect_bundles(signals, individual)
    shortlist = _collect_shortlist(conn, user_id)
    tolerances = _collect_tolerances(conn, user_id, existing)
    return {**individual, **bundles, **shortlist, **tolerances}
