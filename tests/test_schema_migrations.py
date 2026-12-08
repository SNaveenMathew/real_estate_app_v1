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


def test_msa_code_survives_schema_initialization_when_column_already_exists():
    conn = duckdb.connect()
    conn.execute("CREATE TABLE zhvi (region_id VARCHAR, msa_code VARCHAR)")
    conn.execute("INSERT INTO zhvi VALUES ('z1', '38300')")
    conn.execute("CREATE TABLE market_heat_index (region_id VARCHAR, msa_code VARCHAR)")
    conn.execute("INSERT INTO market_heat_index VALUES ('m1', '38300')")

    schema_ddl.create_geo_tables(conn)

    assert conn.execute("SELECT msa_code FROM zhvi").fetchone()[0] == "38300"
    assert conn.execute("SELECT msa_code FROM market_heat_index").fetchone()[0] == "38300"
