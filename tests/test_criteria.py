"""The criterion seed's 5/4/3 split, version-gated promotion, and SQL gate."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db import criteria  # noqa: E402

GRAPH_KEYS = {"max_price", "in_area", "min_sqft", "max_commute_drive", "min_walk_score"}
DATA_GATED_KEYS = {"min_beds", "min_baths", "max_age", "max_hoa"}
NO_COLUMN_KEYS = {"school_district", "property_type", "min_lot_sqft"}


def test_seed_is_the_plan_5_4_3_split():
    assert criteria.seed_split() == {
        "graph": 5,
        "data_gated": 4,
        "no_column": 3,
        "declared_only": 7,
        "total": 12,
    }
    assert {d.key for d in criteria.graph_criteria()} == GRAPH_KEYS
    assert {d.key for d in criteria.data_gated_criteria()} == DATA_GATED_KEYS
    assert {d.key for d in criteria.no_column_criteria()} == NO_COLUMN_KEYS
    assert {d.key for d in criteria.declared_only_criteria()} == DATA_GATED_KEYS | NO_COLUMN_KEYS


def test_seed_keys_are_unique_and_versioned():
    assert len(criteria.CRITERION_SEED) == 12
    assert len({d.key for d in criteria.CRITERION_SEED}) == 12
    assert all(d.version >= 1 for d in criteria.CRITERION_SEED)
    assert all(d.graph_version == 2 for d in criteria.data_gated_criteria())


@pytest.mark.parametrize("key", sorted(DATA_GATED_KEYS))
def test_the_four_data_gated_criteria_are_declared_only_by_default(key):
    d = criteria.get_criterion(key)
    assert d.status == criteria.DATA_GATED
    assert d.declared_only
    assert not criteria.is_query_eligible(key)
    with pytest.raises(criteria.CriterionNotEligible):
        criteria.predicate_for(key, 1)


@pytest.mark.parametrize("key", sorted(DATA_GATED_KEYS))
def test_data_arrival_without_a_version_bump_does_not_promote(key):
    promoted = criteria.promote_criterion(key, version=1, data_available=True, has_hoa_gate=True)
    assert not criteria.is_query_eligible(key, defs=promoted)
    assert criteria.get_criterion(key, promoted).status == criteria.DATA_GATED


@pytest.mark.parametrize("key", sorted(DATA_GATED_KEYS))
def test_a_version_bump_without_data_does_not_promote(key):
    promoted = criteria.promote_criterion(key, version=2, data_available=False, has_hoa_gate=True)
    assert not criteria.is_query_eligible(key, defs=promoted)
    assert criteria.get_criterion(key, promoted).status == criteria.DATA_GATED


@pytest.mark.parametrize("key", ["min_beds", "min_baths", "max_age"])
def test_a_reviewed_version_bump_with_data_promotes_beds_baths_and_age(key):
    promoted = criteria.promote_criterion(key, version=2, data_available=True)
    assert criteria.is_query_eligible(key, defs=promoted)
    assert criteria.get_criterion(key, promoted).status == criteria.GRAPH
    assert criteria.get_criterion(key, promoted).version == 2
    # The original seed is immutable and remains declared-only.
    assert criteria.get_criterion(key).status == criteria.DATA_GATED


def test_max_hoa_also_needs_the_has_hoa_gate():
    no_gate = criteria.promote_criterion("max_hoa", version=2, data_available=True, has_hoa_gate=False)
    assert not criteria.is_query_eligible("max_hoa", defs=no_gate)

    promoted = criteria.promote_criterion("max_hoa", version=2, data_available=True, has_hoa_gate=True)
    assert criteria.is_query_eligible("max_hoa", defs=promoted)
    predicate = criteria.predicate_for("max_hoa", 250, defs=promoted)
    assert "houses.has_hoa IS FALSE" in predicate
    assert "houses.has_hoa IS TRUE" in predicate
    assert "houses.hoa_fee <= 250" in predicate


@pytest.mark.parametrize("key", sorted(NO_COLUMN_KEYS))
def test_no_column_criteria_never_promote(key):
    promoted = criteria.promote_criterion(key, version=2, data_available=True)
    assert not criteria.is_query_eligible(key, defs=promoted)
    assert criteria.get_criterion(key, promoted).status == criteria.NO_COLUMN


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("max_price", 450000, "houses.price <= 450000"),
        ("min_sqft", 1500, "houses.sqft >= 1500"),
        ("min_walk_score", 60, "houses.walk_score >= 60"),
        ("max_commute_drive", 30, "house_commute.drive_min <= 30"),
    ],
)
def test_graph_criteria_compile_predicates_without_a_promotion(key, value, expected):
    assert criteria.is_query_eligible(key)
    assert criteria.predicate_for(key, value) == expected


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("min_beds", 3, "houses.beds >= 3"),
        ("min_baths", 2, "houses.baths >= 2"),
        ("max_age", 30, "houses.year_built >= EXTRACT(YEAR FROM CURRENT_DATE) - 30"),
    ],
)
def test_promoted_criteria_compile_their_predicates(key, value, expected):
    promoted = criteria.promote_criterion(key, version=2, data_available=True)
    assert criteria.predicate_for(key, value, defs=promoted) == expected


def test_seed_is_persisted_in_criterion_defs(fresh_db):
    conn = fresh_db.get_conn()
    rows = conn.execute("SELECT criterion_key, status, version FROM criterion_defs").fetchall()
    assert len(rows) == 12
    assert {row[0] for row in rows} == {d.key for d in criteria.CRITERION_SEED}
    assert {row[1] for row in rows if row[0] in DATA_GATED_KEYS} == {criteria.DATA_GATED}
    assert criteria.seed_split(criteria.load_seed(conn))["total"] == 12
    assert criteria.is_query_eligible("min_beds", defs=criteria.load_seed(conn)) is False


def test_reviewed_promotion_updates_the_persisted_row(fresh_db):
    conn = fresh_db.get_conn()
    promoted = criteria.promote_criterion("min_beds", version=2, data_available=True)
    assert criteria.sync_seed(conn, promoted) == 1
    row = conn.execute("SELECT status, version FROM criterion_defs WHERE criterion_key = 'min_beds'").fetchone()
    assert row == (criteria.GRAPH, 2)
    assert criteria.is_query_eligible("min_beds", defs=criteria.load_seed(conn)) is True
    assert criteria.is_query_eligible("min_beds", defs=criteria.active_seed(conn)) is True


def test_older_default_seed_does_not_revert_a_persisted_promotion(fresh_db):
    conn = fresh_db.get_conn()
    promoted = criteria.promote_criterion("min_beds", version=2, data_available=True)
    assert criteria.sync_seed(conn, promoted) == 1
    assert criteria.sync_seed(conn) == 0  # startup with the older v1 code seed
    assert criteria.is_query_eligible("min_beds", defs=criteria.active_seed(conn)) is True


def _plan():
    from agents.query_planner import QueryPlan

    return QueryPlan(
        required_tables=["houses"],
        semantic_keys=["house_inventory"],
        filters=[],
        entity_filters=[],
        scope_filters=[],
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT house_id FROM houses WHERE houses.beds >= 3",
        "SELECT house_id FROM houses WHERE baths > 2",
        "SELECT house_id FROM houses WHERE year_built >= 2000",
        "SELECT house_id FROM houses WHERE hoa_fee < 250",
        "SELECT house_id FROM houses WHERE houses.has_hoa IS FALSE",
        "SELECT house_id FROM houses ORDER BY houses.beds DESC",
        "SELECT house_id FROM houses ORDER BY houses.hoa_fee ASC",
        "SELECT house_id FROM houses h WHERE h.beds >= 3",
        "SELECT house_id FROM houses h ORDER BY h.hoa_fee ASC",
        "SELECT houses.beds, houses.house_id FROM houses ORDER BY 1",
        "SELECT city FROM houses GROUP BY city HAVING AVG(houses.beds) > 3",
        "SELECT ROW_NUMBER() OVER (ORDER BY houses.hoa_fee) AS rn FROM houses",
        "SELECT COUNT(*) FILTER (WHERE houses.beds >= 3) FROM houses",
        "SELECT h.house_id FROM houses h JOIN houses h2 ON h.beds = h2.beds",
    ],
)
def test_sql_gate_rejects_filters_and_rankings_on_declared_only_columns(fresh_db, sql):
    from agents.tools import _validate_sql_against_plan

    with pytest.raises(ValueError, match="declared-only criterion column"):
        _validate_sql_against_plan(sql, _plan())


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT house_id, beds, hoa_fee FROM houses",
        "SELECT house_id FROM houses WHERE houses.sqft >= 1500",
        "SELECT house_id FROM houses WHERE houses.city = 'Pittsburgh'",
        "SELECT house_id FROM houses WHERE houses.city = 'Beds'",
        "SELECT house_id FROM houses ORDER BY houses.price ASC",
        "SELECT house_id FROM houses ORDER BY houses.walk_score ASC",
    ],
)
def test_sql_gate_allows_graph_criteria_and_plain_projections(fresh_db, sql):
    from agents.tools import _validate_sql_against_plan

    _validate_sql_against_plan(sql, _plan())


@pytest.mark.parametrize(
    "key,sql,kwargs",
    [
        ("min_beds", "WHERE houses.beds >= 3", {}),
        ("min_baths", "WHERE houses.baths > 2", {}),
        ("max_age", "WHERE houses.year_built >= 2000", {}),
        ("max_hoa", "ORDER BY houses.hoa_fee ASC", {"has_hoa_gate": True}),
    ],
)
def test_sql_gate_allows_each_promoted_criterion(fresh_db, key, sql, kwargs):
    from agents.tools import _validate_sql_against_plan

    promoted = criteria.promote_criterion(key, version=2, data_available=True, **kwargs)
    criteria.sync_seed(fresh_db.get_conn(), promoted)
    _validate_sql_against_plan(f"SELECT house_id FROM houses {sql}", _plan())


def test_sql_inspector_exposes_the_clauses_the_gate_uses():
    from agents import sql_inspector as si

    ins = si.inspect_sql("SELECT house_id FROM houses WHERE houses.beds >= 3 ORDER BY houses.hoa_fee DESC")
    assert "houses.beds" in ins.filter_columns
    assert "houses.hoa_fee" in ins.order_columns

    having = si.inspect_sql("SELECT city FROM houses GROUP BY city HAVING AVG(houses.beds) > 3")
    assert "houses.beds" in having.filter_columns

    window = si.inspect_sql("SELECT ROW_NUMBER() OVER (ORDER BY houses.hoa_fee) AS rn FROM houses")
    assert "houses.hoa_fee" in window.order_columns
