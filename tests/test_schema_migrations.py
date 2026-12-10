"""Schema upgrade paths must preserve data, not re-apply column defaults."""

import duckdb

from db import schema_ddl


def test_is_favorite_survives_reconnect_schema_initialization():
    conn = duckdb.connect()
    conn.execute("CREATE TABLE houses (house_id VARCHAR, is_favorite BOOLEAN)")
    conn.execute("INSERT INTO houses VALUES ('h1', TRUE), ('h2', FALSE)")

    schema_ddl.create_core_tables(conn)

    rows = conn.execute("SELECT house_id, is_favorite FROM houses ORDER BY house_id").fetchall()
    assert rows == [("h1", True), ("h2", False)]


def test_house_commute_gains_the_catalogued_computed_at_column():
    conn = duckdb.connect()
    conn.execute(
        "CREATE TABLE house_commute (house_id VARCHAR, work_key VARCHAR, drive_min DOUBLE, PRIMARY KEY (house_id, work_key))"
    )
    conn.execute("INSERT INTO house_commute VALUES ('h1', 'k1', 18.0)")

    schema_ddl.create_core_tables(conn)

    assert conn.execute("SELECT drive_min FROM house_commute").fetchone()[0] == 18.0
    assert conn.execute("SELECT computed_at FROM house_commute").fetchone()[0] is None


def test_house_commute_keeps_an_existing_computed_at_value():
    conn = duckdb.connect()
    conn.execute(
        "CREATE TABLE house_commute (house_id VARCHAR, work_key VARCHAR, drive_min DOUBLE, "
        "computed_at TIMESTAMP, PRIMARY KEY (house_id, work_key))"
    )
    conn.execute("INSERT INTO house_commute VALUES ('h1', 'k1', 18.0, TIMESTAMP '2026-12-01 08:30:00')")

    schema_ddl.create_core_tables(conn)

    assert str(conn.execute("SELECT computed_at FROM house_commute").fetchone()[0]) == "2026-12-01 08:30:00"


def test_msa_code_survives_schema_initialization_when_column_already_exists():
    conn = duckdb.connect()
    conn.execute("CREATE TABLE zhvi (region_id VARCHAR, msa_code VARCHAR)")
    conn.execute("INSERT INTO zhvi VALUES ('z1', '38300')")
    conn.execute("CREATE TABLE market_heat_index (region_id VARCHAR, msa_code VARCHAR)")
    conn.execute("INSERT INTO market_heat_index VALUES ('m1', '38300')")

    schema_ddl.create_geo_tables(conn)

    assert conn.execute("SELECT msa_code FROM zhvi").fetchone()[0] == "38300"
    assert conn.execute("SELECT msa_code FROM market_heat_index").fetchone()[0] == "38300"
