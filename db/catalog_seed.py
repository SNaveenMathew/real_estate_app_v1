"""Built-in catalog definitions: the SEED for the unified catalog store.

This file is *not* read by the agents.  On first run (and on upgrade) ``db/catalog_store.sync_seed``
copies these definitions into the ``catalog_*`` tables of the DuckDB database; from then on the
store is the source of truth, and data sources added later (through the Data page) live in the
same tables.  You only need to edit this file to change what a fresh install starts with.
"""

from __future__ import annotations

from dataclasses import replace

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
    LOOKUP,
)


# ---------------------------------------------------------------------------
# Physical model
# ---------------------------------------------------------------------------

NRI_HAZARD_COLUMNS = {
    "avln_risks": "Avalanche",
    "cfld_risks": "Coastal Flooding",
    "cwav_risks": "Cold Wave",
    "drgt_risks": "Drought",
    "erqk_risks": "Earthquake",
    "hail_risks": "Hail",
    "hwav_risks": "Heat Wave",
    "hrcn_risks": "Hurricane",
    "istm_risks": "Ice Storm",
    "lnds_risks": "Landslide",
    "ltng_risks": "Lightning",
    "rfld_risks": "Riverine Flooding",
    "swnd_risks": "Strong Wind",
    "trnd_risks": "Tornado",
    "tsun_risks": "Tsunami",
    "vlcn_risks": "Volcanic Activity",
    "wfir_risks": "Wildfire",
    "wntw_risks": "Winter Weather",
}

# Shared shape for the FEMA NRI hazard scores: one tract-level measure per column,
# averaged within a tract and rolled up to its MSA, then ranked across MSAs.
_TRACT_TO_MSA_ROLLUP = {
    "source_grain": "tract",
    "target_grain": "MSA",
    "within_group": "AVG",
    "across_groups": "AVG",
    "group_key": "census_msa.name",
}


def _tract_hazard_concept(
    key, column, aliases, label, *, description=None, rank_in_msa=True, rollup_to_msa=True, **extra
):
    """One FEMA NRI hazard score at tract grain, optionally rolled up to its MSA.

    ``rank_in_msa=False`` keeps the rank operation ungrouped, and
    ``rollup_to_msa=False`` omits the rollup spec, grouping and default
    operation (coastal flooding is declared that way).
    """
    rank = RANK_DESC(f"AVG(nri_tracts.{column})", group_by="census_msa.name" if rank_in_msa else None)
    rollup = {}
    if rollup_to_msa:
        rollup = {
            "rollup_spec": dict(_TRACT_TO_MSA_ROLLUP),
            "groupings": ("census_msa.name",),
            "default_operation": "avg",
        }
    return _concept(
        key,
        ["nri_tracts"],
        aliases,
        description or f"FEMA NRI {label} risk score.",
        columns=(f"nri_tracts.{column}",),
        operations=(AVG(f"nri_tracts.{column}"), rank),
        null_policy="exclude NULL",
        grain="tract",
        entity_types=("MSA", "tract_fips"),
        rollup=True,
        **rollup,
        **extra,
    )


TABLES = {
    "houses": TableMeta(
        "houses",
        "Current Redfin inventory; one row per current house_id.",
        grain="one current row per house",
        hidden_columns=("raw_json",),
        column_notes=(
            ColumnNote("city", "Current listing city."),
            ColumnNote("state", "Current listing state."),
            ColumnNote("status", "Current Redfin listing status such as Active, Pending or Sold."),
            ColumnNote("price", "Current list price, not historical sold price."),
            ColumnNote(
                "walk_score",
                "Current Walk Score; NULL means missing. Numeric summaries exclude NULL unless missingness is requested.",
            ),
            ColumnNote("bike_score", "Current Bike Score; NULL means missing."),
            ColumnNote("transit_score", "Current Transit Score; NULL means missing."),
            ColumnNote("tract_fips", "11-digit tract FIPS; reliable tract-level join key."),
            ColumnNote(
                "msa_code",
                "CBSA code, resolved at load time from tract_fips via cbsa_counties (state_fips || county_fips = "
                "LEFT(tract_fips, 5)) because the Redfin export carries no MSA column. NULL when the tract is "
                "unknown or its county is in no CBSA; db/schema_ddl.py backfills rows loaded before the "
                "crosswalk existed. Join houses.msa_code = zhvi.msa_code (region_type='metro').",
            ),
            ColumnNote(
                "is_favorite", "Explicit saved/favorite flag. Do not infer it from ordinary 'my houses' wording."
            ),
        ),
    ),
    "house_snapshots": TableMeta(
        "house_snapshots",
        "Historical observed listing/sale states for houses.",
        grain="one observed state per house/source/status/price",
        column_notes=(
            ColumnNote("house_id", "Links to houses.house_id."),
            ColumnNote("snapshot_date", "Historical observation date; may be NULL."),
            ColumnNote("source_type", "redfin or sold."),
            ColumnNote("price", "Historical list price or matched sold price depending on source_type."),
        ),
    ),
    "nri_tracts": TableMeta(
        "nri_tracts",
        "FEMA National Risk Index metrics at census-tract grain.",
        grain="one row per census tract",
        column_notes=(
            ColumnNote("tract_fips", "11-digit tract FIPS primary key."),
            ColumnNote("county_fips", "5-digit state+county FIPS used for CBSA county bridging."),
            ColumnNote("risk_score", "Composite NRI risk score; higher means more risk."),
            ColumnNote("rfld_risks", "Riverine Flooding risk score; separate from coastal flooding."),
            ColumnNote("cfld_risks", "Coastal Flooding risk score."),
            ColumnNote("hrcn_risks", "Hurricane risk score."),
            ColumnNote("wfir_risks", "Wildfire risk score."),
        ),
    ),
    "census_tracts": TableMeta(
        "census_tracts",
        "2020 Census tract population records.",
        grain="one row per census tract",
        column_notes=(
            ColumnNote("tract_fips", "11-digit tract FIPS primary key."),
            ColumnNote("population", "Census total population."),
        ),
    ),
    "census_msa": TableMeta(
        "census_msa",
        "2020 Census population records for MSA/micropolitan statistical areas.",
        grain="one row per MSA/micropolitan area",
        column_notes=(
            ColumnNote(
                "msa_code",
                "Real 5-digit CBSA code when matched. X-prefixed placeholder for the areas whose 2024 delineation "
                "name is absent from the loaded 2023 cbsa_counties crosswalk (new metros and small micro areas); an "
                "X code never matches another table, and db/join_health.py reports that vintage gap.",
            ),
            ColumnNote("name", "Human-readable MSA display name, typically '<city>, <state> Metro Area'."),
            ColumnNote("population", "Census population for the MSA/micropolitan area."),
        ),
    ),
    "cbsa_counties": TableMeta(
        "cbsa_counties",
        "CBSA delineation bridge from MSA/CBSA code to constituent counties.",
        grain="one row per CBSA-county membership",
        column_notes=(
            ColumnNote("cbsa_code", "Joins census_msa.msa_code."),
            ColumnNote("state_fips", "2-digit zero-padded state FIPS."),
            ColumnNote(
                "county_fips",
                "3-digit zero-padded county FIPS; concatenate state_fips || county_fips to reach 5-digit county FIPS.",
            ),
        ),
    ),
    "zcta_boundaries": TableMeta(
        "zcta_boundaries",
        "Census TIGER/Line ZCTA5 boundary polygons. A ZCTA is the Census Bureau's statistical area for "
        "ZIP Code service areas, not an exact USPS ZIP boundary.",
        grain="one row per 5-digit ZCTA",
        hidden_columns=("properties_json",),
        column_notes=(
            ColumnNote("zcta5", "5-digit zero-padded Census ZCTA code; primary key."),
            ColumnNote("geo_id", "TIGER GEOID for the ZCTA; for ZCTA5 records this is normally the 5-digit code."),
            ColumnNote(
                "land_area_sq_mi",
                "Total land area in square miles, derived from TIGER ALAND20 (square metres).",
            ),
            ColumnNote("water_area_sq_mi", "Water area in square miles, derived from TIGER AWATER20."),
            ColumnNote("lat", "Representative-point latitude in EPSG:4326; not a population-weighted centroid."),
            ColumnNote("lon", "Representative-point longitude in EPSG:4326."),
            ColumnNote("geometry_json", "ZCTA boundary as a GeoJSON Polygon/MultiPolygon; used by the map layer."),
            ColumnNote("properties_json", "Every original TIGER attribute, preserved as JSON for provenance."),
        ),
    ),
    "place_boundaries": TableMeta(
        "place_boundaries",
        "Census Place boundary polygons: incorporated places and Census designated places "
        "(cities, towns, villages, boroughs, townships and CDPs). The national layer uses the "
        "1:500,000 Census Cartographic Boundary File, so shapes are generalized; per-state "
        "TIGER/Line files add full boundary precision.",
        grain="one row per Census Place",
        hidden_columns=("properties_json",),
        column_notes=(
            ColumnNote("place_geoid", "7-digit state+place GEOID; primary key."),
            ColumnNote("place_fips", "5-digit place code within the state."),
            ColumnNote("state_fips", "2-digit zero-padded state FIPS."),
            ColumnNote(
                "name",
                "Census NAME as published (e.g. 'Pittsburgh' or, in some vintages, 'Pittsburgh city'); "
                "NAMELSAD carries the full legal label.",
            ),
            ColumnNote(
                "short_name",
                "NAME with a trailing legal suffix removed when present (e.g. 'Pittsburgh'); useful for "
                "display and name matching, while name/namelsad retain the official Census label.",
            ),
            ColumnNote("namelsad", "TIGER NAMELSAD (name plus legal/statistical area description)."),
            ColumnNote("lsad", "Two-digit Census legal/statistical area description code; may be NULL."),
            ColumnNote(
                "classfp",
                "Census CLASSFP classification; NULL for rows from the national cartographic file, which omits it.",
            ),
            ColumnNote(
                "funcstat",
                "Census functional status; NULL for rows from the national cartographic file, which omits it.",
            ),
            ColumnNote("land_area_sq_mi", "Total land area in square miles, derived from TIGER ALAND."),
            ColumnNote("water_area_sq_mi", "Water area in square miles, derived from TIGER AWATER."),
            ColumnNote("aland", "Land area from the source TIGER/Census file, in square metres."),
            ColumnNote("awater", "Water area from the source TIGER/Census file, in square metres."),
            ColumnNote("lat", "Representative-point latitude in EPSG:4326; not a population-weighted centroid."),
            ColumnNote("lon", "Representative-point longitude in EPSG:4326."),
            ColumnNote("geometry_json", "Place boundary as a GeoJSON Polygon/MultiPolygon; used by the map layer."),
            ColumnNote("properties_json", "Every original TIGER attribute, preserved as JSON for provenance."),
        ),
    ),
    "sold_homes": TableMeta(
        "sold_homes",
        "County assessor sale records, including geocoded and ungeocoded transactions.",
        grain="one row per recorded sale",
        column_notes=(
            ColumnNote("city", "Sale city label."),
            ColumnNote("state", "Sale state."),
            ColumnNote("sold_price", "Recorded transaction amount."),
            ColumnNote(
                "is_arms_length",
                "TRUE/NULL are eligible for the documented market-sale filter; FALSE is non-arm's-length.",
            ),
            ColumnNote("tract_fips", "11-digit tract FIPS when geocoded; otherwise NULL."),
            ColumnNote("geocode_status", "Geocoding state such as pending or success."),
        ),
    ),
    "crime_incidents": TableMeta("crime_incidents", "Standardized crime incidents.", grain="one row per incident"),
    "crime_city_year": TableMeta(
        "crime_city_year",
        "City/year crime summary derived from crime_incidents. One row per city and year; safe to join to houses "
        "at the latest loaded year without multiplying by raw incidents.",
        grain="one row per city per year",
        domain="safety",
        column_notes=(
            ColumnNote("city", "Normalized crime city; joins houses.crime_city."),
            ColumnNote("year", "Calendar year of the incidents."),
            ColumnNote("incidents", "Count of incidents in the city/year."),
            ColumnNote("severity_weighted", "Sum of severity_weight across the city/year's incidents."),
        ),
    ),
    "bike_routes": TableMeta("bike_routes", "BikePGH-style line features.", grain="one row per line feature"),
    "bike_route_tracts": TableMeta(
        "bike_route_tracts",
        "Spatial bridge from bike routes to census tracts; one row per positive-length route/tract overlap. "
        "A route may have several rows, including rows in different counties or states.",
        grain="one row per route-tract overlap",
        column_notes=(
            ColumnNote("route_id", "Bike route that overlaps the tract; joins bike_routes.route_id."),
            ColumnNote("tract_fips", "11-digit Census tract FIPS; joins census_tracts.tract_fips."),
            ColumnNote(
                "overlap_m",
                "Length in meters of the route geometry inside the tract, measured in the local UTM CRS. "
                "A route can have several rows, so use COUNT(DISTINCT route_id) for route counts; summing overlap_m "
                "measures route length covered by the selected tracts, not a count of routes.",
            ),
        ),
    ),
    "bike_route_zctas": TableMeta(
        "bike_route_zctas",
        "Spatial bridge from bike routes to Census ZCTA5 boundaries; one row per positive-length overlap. "
        "A route can cross several ZCTAs.",
        grain="one row per route-ZCTA overlap",
        column_notes=(
            ColumnNote("route_id", "Bike route that overlaps the ZCTA; joins bike_routes.route_id."),
            ColumnNote("zcta5", "5-digit Census ZCTA; joins zcta_boundaries.zcta5."),
            ColumnNote("overlap_m", "Length in meters of the route inside the ZCTA, measured in local UTM."),
        ),
    ),
    "bike_route_places": TableMeta(
        "bike_route_places",
        "Spatial bridge from bike routes to Census Place boundaries; one row per positive-length overlap. "
        "A route can cross several places.",
        grain="one row per route-Place overlap",
        column_notes=(
            ColumnNote("route_id", "Bike route that overlaps the Place; joins bike_routes.route_id."),
            ColumnNote("place_geoid", "7-digit Census Place GEOID; joins place_boundaries.place_geoid."),
            ColumnNote("overlap_m", "Length in meters of the route inside the Place, measured in local UTM."),
        ),
    ),
    "zhvi": TableMeta(
        "zhvi",
        "Zillow Home Value Index (ZHVI) — smoothed, seasonally-adjusted typical home value, by region and month. Several geography levels share this table (region_type), so a query must name its level; the catalog concepts do.",
        grain="one row per region per month (region = region_id at one region_type)",
        column_notes=(
            ColumnNote(
                "region_id",
                "Zillow's own region identifier; not documented as unique across region_type values, so treat (region_id, region_type) as the region key.",
            ),
            ColumnNote(
                "region_type",
                "Geography level of this row: country, state, metro, county, city, zip, or neighborhood. Any number of levels can be loaded at the same time (an installation typically has a neighborhood and a zip export), so `AVG(home_value)` over the unfiltered table averages across grains and is not a home value: pin the level (`WHERE region_type = 'zip'`). Each zhvi* concept in SEMANTIC_GLOSSARY pins exactly one level in its filters.",
            ),
            ColumnNote(
                "region_name",
                "Display name. For region_type='zip' this is a clean 5-digit zip (normalized at load time — see services/zillow_sources.py::normalize_zip5 — so it always equality-joins cleanly against houses.zip, which is normalized the same way). For every other level it is a place name (metro rows use Zillow's short 'City, ST' form, e.g. 'New York, NY'), which is why this column is only a zip when region_type='zip' and must never be used as a zip key without that filter.",
            ),
            ColumnNote("home_value", "ZHVI dollar value for that region and month; NULL months are dropped, not zero."),
            ColumnNote("metro", "Containing metro area name; only populated for zip/neighborhood/city-level rows."),
            ColumnNote(
                "msa_code",
                "CBSA code, resolved at load time (services/data_loader.py::_compute_zillow_msa_codes) from region_name (metro rows) or the metro column (zip/neighborhood/city rows), reusing the same CBSA-name matcher census_msa is built from. NULL for state/country rows or an unmatched metro name. Join houses.msa_code = zhvi.msa_code (with region_type='metro') for a metro-level fallback when a house's own zip has no zip-level row.",
            ),
        ),
    ),
    "market_heat_index": TableMeta(
        "market_heat_index",
        "Zillow Market Heat Index — buyer/seller market temperature (~0-100+), by region and month.",
        grain="one row per region per month",
        column_notes=(
            ColumnNote(
                "region_id",
                "Zillow's own region identifier; not documented as unique across region_type values, so treat (region_id, region_type) as the region key.",
            ),
            ColumnNote(
                "region_type", "Geography level of this row: country, state, metro, county, city, zip, or neighborhood."
            ),
            ColumnNote(
                "region_name",
                "Display name for the region. Only the levels present in the downloaded export exist: the Metro "
                "Market Heat Index file supplies metro and country rows and no zip rows, even though the loader "
                "normalizes a zip-level file the same way as houses.zip (see zhvi.region_name note).",
            ),
            ColumnNote(
                "heat_index",
                "Higher values indicate a hotter, more seller-favorable market; lower values a more buyer-favorable one. Not strictly capped at 100.",
            ),
            ColumnNote("msa_code", "CBSA code; same resolution and join pattern as zhvi.msa_code (see that note)."),
        ),
    ),
    "geocode_cache": TableMeta("geocode_cache", "Internal geocoding cache.", agent_visible=False),
    "data_source_log": TableMeta(
        "data_source_log",
        "Tracks when each built-in data source was last refreshed from the Data page.",
        agent_visible=False,
        grain="one row per data source",
    ),
    "house_commute": TableMeta(
        "house_commute",
        "Commute time and distance from each house to the current work location.",
        setup_hint="Set a work location on the Commute tab to populate commute estimates for every house.",
        hidden_columns=("work_key",),
        grain="one row per house, for the current work location",
    ),
    "transit_agencies": TableMeta(
        "transit_agencies",
        "Federal Transit Administration (FTA) National Transit Database (NTD) transit agencies, modes, service statistics, expenses, and fares.",
        grain="one row per transit agency, mode, and type of service",
        domain="mobility",
        column_notes=(
            ColumnNote("ntd_id", "5-digit zero-padded NTD agency ID."),
            ColumnNote("agency", "Transit agency name, e.g. 'Pittsburgh Regional Transit' or 'King County Metro'."),
            ColumnNote(
                "mode",
                "2-letter transit mode code: MB (Bus), LR (Light Rail), HR (Heavy Rail/Subway), CR (Commuter Rail), DR (Demand Response), FB (Ferryboat).",
            ),
            ColumnNote("tos", "Type of service: DO (Directly Operated) or PT (Purchased Transportation)."),
            ColumnNote("hq_city", "Agency headquarters city."),
            ColumnNote("hq_state", "Agency headquarters 2-letter state code."),
            ColumnNote("uza_name", "Urbanized area name."),
            ColumnNote("msa_code", "Resolved CBSA/MSA code; joins census_msa.msa_code."),
            ColumnNote("uza_population", "Population of the urbanized area."),
            ColumnNote("operating_expenses", "Total annual operating expenses in dollars ($)."),
            ColumnNote("fare_revenues", "Total annual fare revenues in dollars ($)."),
            ColumnNote("avg_cost_per_trip", "Average operating cost per passenger trip ($)."),
            ColumnNote("avg_fares_per_trip", "Average fare revenue collected per passenger trip ($)."),
        ),
    ),
    "transit_ridership": TableMeta(
        "transit_ridership",
        "Monthly transit ridership (unlinked passenger trips - UPT) by agency, mode, and month (2002–2026).",
        grain="one row per agency, mode, type of service, and month",
        domain="mobility",
        column_notes=(
            ColumnNote("ntd_id", "5-digit zero-padded NTD agency ID; joins transit_agencies.ntd_id."),
            ColumnNote("agency", "Transit agency name."),
            ColumnNote("mode", "Transit mode code (MB, LR, HR, CR, etc.)."),
            ColumnNote("tos", "Type of service (DO or PT)."),
            ColumnNote("msa_code", "Resolved CBSA/MSA code; joins census_msa.msa_code."),
            ColumnNote("date", "First day of the reporting month (YYYY-MM-01)."),
            ColumnNote("year", "Reporting calendar year."),
            ColumnNote("month", "Reporting calendar month (1–12)."),
            ColumnNote(
                "upt", "Unlinked passenger trips (monthly ridership count). Sum over a year for annual ridership."
            ),
        ),
    ),
    "transit_safety": TableMeta(
        "transit_safety",
        "FTA NTD Safety and Security (S&S) time series: threshold-adjusted monthly/annual safety incidents, collisions, injuries, and fatalities.",
        grain="one row per year, agency, mode, and type of service",
        domain="mobility",
        column_notes=(
            ColumnNote("year", "Observation calendar year."),
            ColumnNote("ntd_id", "5-digit zero-padded NTD agency ID; joins transit_agencies.ntd_id."),
            ColumnNote("agency", "Transit agency name."),
            ColumnNote("mode", "Transit mode code."),
            ColumnNote("tos", "Type of service."),
            ColumnNote("city", "Agency reporting city."),
            ColumnNote("state", "Agency reporting state."),
            ColumnNote("uza_name", "Urbanized area name."),
            ColumnNote("msa_code", "Resolved CBSA/MSA code; joins census_msa.msa_code."),
            ColumnNote("event_total", "Total safety and security events."),
            ColumnNote("collision_total", "Total collision events."),
            ColumnNote("derailment_total", "Total derailment events."),
            ColumnNote("fire_total", "Total fire events."),
            ColumnNote("security_total", "Total security/crime events on transit."),
            ColumnNote("transit_worker_assault_events", "Assault/homicide events involving transit workers."),
            ColumnNote("total_fatalities", "Total fatalities across passengers, employees, and public."),
            ColumnNote("total_injuries", "Total injuries across passengers, employees, and public."),
            ColumnNote("serious_injuries", "Count of serious injuries."),
        ),
    ),
    "transit_routes": TableMeta(
        "transit_routes",
        "National Transit Map nationwide transit routes with geospatial line features (bus, rail, subway, light rail, ferry).",
        grain="one row per route shape line feature",
        domain="mobility",
        column_notes=(
            ColumnNote("route_uid", "Unique identifier for this route shape feature."),
            ColumnNote("route_id", "Agency route identifier (e.g. '61C', 'Blue Line')."),
            ColumnNote("ntd_id", "5-digit zero-padded NTD agency ID; joins transit_agencies.ntd_id."),
            ColumnNote("route_short_name", "Route short display name or number (e.g. '61C')."),
            ColumnNote("route_long_name", "Route full descriptive name."),
            ColumnNote("route_type_name", "Transit mode: Bus, Rail, Tram/Light rail, Subway/Metro, Ferry, etc."),
            ColumnNote("route_color", "Hex color code representing the transit route on maps."),
        ),
    ),
    "transit_route_agencies": TableMeta(
        "transit_route_agencies",
        "Bridge from each transit route shape to every NTD agency named in its multi-valued ntd_id field. "
        "One row per route/agency membership; unmatched agency IDs remain in the bridge for coverage measurement.",
        grain="one row per route-agency membership",
        domain="mobility",
        column_notes=(
            ColumnNote("route_uid", "Transit route shape feature; joins transit_routes.route_uid."),
            ColumnNote("ntd_id", "One 5-digit NTD agency ID split out of transit_routes.ntd_id."),
            ColumnNote("raw_ntd_id", "Original multi-valued transit_routes.ntd_id for provenance."),
        ),
    ),
    "transit_route_zctas": TableMeta(
        "transit_route_zctas",
        "Spatial bridge from transit route linework to Census ZCTA5 boundaries; one row per positive-length overlap. "
        "A route can cross several ZCTAs and a ZCTA can contain several routes.",
        grain="one row per transit route-ZCTA overlap",
        domain="mobility",
        column_notes=(
            ColumnNote(
                "route_uid", "Transit route shape feature that overlaps the ZCTA; joins transit_routes.route_uid."
            ),
            ColumnNote(
                "zcta5", "Census ZCTA5 code; joins zcta_boundaries.zcta5. A ZCTA approximates a ZIP service area."
            ),
            ColumnNote("overlap_m", "Length in metres of the route inside the ZCTA, measured in EPSG:5070."),
            ColumnNote(
                "route_fraction",
                "overlap_m divided by the route's total length, 0..1. Fractions need not sum to 1 when boundary coverage is incomplete.",
            ),
        ),
    ),
    "transit_route_places": TableMeta(
        "transit_route_places",
        "Spatial bridge from transit route linework to Census Place boundaries; one row per positive-length overlap. "
        "Coverage follows the installed Census Place layer; generalized cartographic polygons can shift overlap lengths.",
        grain="one row per transit route-Census Place overlap",
        domain="mobility",
        column_notes=(
            ColumnNote(
                "route_uid", "Transit route shape feature that overlaps the Place; joins transit_routes.route_uid."
            ),
            ColumnNote("place_geoid", "Census Place GEOID; joins place_boundaries.place_geoid."),
            ColumnNote("overlap_m", "Length in metres of the route inside the Place, measured in EPSG:5070."),
            ColumnNote(
                "route_fraction",
                "overlap_m divided by the route's total length, 0..1. Fractions need not sum to 1 when Place coverage is incomplete.",
            ),
        ),
    ),
}

RELATIONSHIPS = [
    Relationship(
        "houses",
        "tract_fips",
        "nri_tracts",
        "tract_fips",
        "Direct house-to-NRI tract identity join.",
        "many-to-one",
        grain_effect="house -> tract",
    ),
    Relationship(
        "houses",
        "tract_fips",
        "census_tracts",
        "tract_fips",
        "Direct house-to-Census tract identity join.",
        "many-to-one",
        grain_effect="house -> tract",
    ),
    Relationship(
        "bike_route_tracts",
        "route_id",
        "bike_routes",
        "route_id",
        "Route-to-tract bridge. One route can cross several tracts; do not assume a single tract per route.",
        "many-to-one",
        bridge=True,
        grain_effect="route-tract overlap -> route",
    ),
    Relationship(
        "bike_route_tracts",
        "tract_fips",
        "census_tracts",
        "tract_fips",
        "Tract side of the bike-route bridge; the existing tract -> county -> CBSA relationships continue from here.",
        "many-to-one",
        bridge=True,
        grain_effect="route-tract overlap -> tract",
    ),
    Relationship(
        "bike_route_zctas",
        "route_id",
        "bike_routes",
        "route_id",
        "Route side of the bike-route/ZCTA bridge. One route can cross several ZCTAs.",
        "many-to-one",
        bridge=True,
        grain_effect="route-ZCTA overlap -> route",
    ),
    Relationship(
        "bike_route_zctas",
        "zcta5",
        "zcta_boundaries",
        "zcta5",
        "ZCTA side of the bike-route bridge.",
        "many-to-one",
        bridge=True,
        grain_effect="route-ZCTA overlap -> ZCTA",
    ),
    Relationship(
        "bike_route_places",
        "route_id",
        "bike_routes",
        "route_id",
        "Route side of the bike-route/Place bridge. One route can cross several places.",
        "many-to-one",
        bridge=True,
        grain_effect="route-Place overlap -> route",
    ),
    Relationship(
        "bike_route_places",
        "place_geoid",
        "place_boundaries",
        "place_geoid",
        "Place side of the bike-route bridge; city limits are measured from TIGER polygons, not bike_routes.city.",
        "many-to-one",
        bridge=True,
        grain_effect="route-Place overlap -> Place",
    ),
    Relationship(
        "houses",
        "zip",
        "zcta_boundaries",
        "zcta5",
        "House ZIP to Census ZCTA boundary. This is a statistical ZIP-area approximation, not an exact "
        "USPS delivery boundary; use it for map/reference joins, not parcel-level containment.",
        "many-to-one",
        confidence="medium",
        preferred=False,
        grain_effect="house -> ZCTA boundary",
    ),
    Relationship(
        "sold_homes",
        "zip",
        "zcta_boundaries",
        "zcta5",
        "Sold-home ZIP to Census ZCTA boundary (statistical ZIP-area approximation, not USPS delivery geography).",
        "many-to-one",
        confidence="medium",
        preferred=False,
        grain_effect="sale -> ZCTA boundary",
    ),
    Relationship(
        "sold_homes",
        "tract_fips",
        "nri_tracts",
        "tract_fips",
        "Only sold rows with tract_fips populated can use this join.",
        "many-to-one",
        grain_effect="sale -> tract",
    ),
    Relationship(
        "census_msa",
        "msa_code",
        "cbsa_counties",
        "cbsa_code",
        "Canonical MSA-to-county bridge.",
        "one-to-many",
        bridge=True,
        grain_effect="MSA -> counties",
    ),
    Relationship(
        "cbsa_counties",
        "state_fips || county_fips",
        "nri_tracts",
        "county_fips",
        "County bridge into NRI tracts.",
        "one-to-many",
        bridge=True,
        grain_effect="county -> tracts",
    ),
    Relationship(
        "census_tracts",
        "tract_fips",
        "nri_tracts",
        "tract_fips",
        "Shared tract identity; permits pairing Census tract population with NRI tract metrics.",
        "one-to-one",
        grain_effect="tract <-> tract",
    ),
    Relationship(
        "cbsa_counties",
        "state_fips || county_fips",
        "census_tracts",
        "LEFT(tract_fips, 5)",
        "County-to-Census-tract geography bridge; tract FIPS begins with the 5-digit state+county FIPS.",
        "one-to-many",
        bridge=True,
        grain_effect="county -> Census tracts",
    ),
    Relationship(
        "house_snapshots",
        "house_id",
        "houses",
        "house_id",
        "Historical observation to current house.",
        "many-to-one",
        grain_effect="snapshot -> house",
    ),
    Relationship(
        "houses",
        "crime_city",
        "crime_city_year",
        "city",
        "City-level contextual relationship to the latest loaded crime year. The raw incident table is incident "
        "grain and must not be joined to houses without aggregation; this view is one row per city/year.",
        "many-to-one",
        confidence="medium",
        scope={"on": ["crime_city_year.year = (SELECT MAX(c.year) FROM crime_city_year c)"]},
        grain_effect="house -> city crime summary (latest year)",
    ),
    Relationship(
        "crime_incidents",
        "city",
        "crime_city_year",
        "city",
        "Incident rows to the city/year summary. This is a many-to-many path because the view keeps every "
        "loaded year; filter crime_city_year.year or aggregate before joining houses. The preferred house "
        "path is houses.crime_city = crime_city_year.city with the catalog's latest-year scope.",
        "many-to-many",
        confidence="medium",
        preferred=False,
        grain_effect="incident -> city/year summary (requires year filter)",
    ),
    Relationship(
        "house_commute",
        "house_id",
        "houses",
        "house_id",
        "Commute estimate for the current work location, one row per house.",
        "many-to-one",
        grain_effect="house -> house (current work location)",
    ),
    # ZHVI / Market Heat Index — see zhvi.msa_code / zhvi.region_name column notes above for how
    # each side is normalized so these are plain equality joins, not fuzzy string matching.
    # Two tiers per dataset (zip and metro); prefer zip when it has coverage, fall back to metro
    # (and further to a plain houses.state = zhvi.state_name equality, which needs no relationship
    # entry since both sides are already bare 2-letter codes). db.duckdb_store.get_zhvi_price_estimate
    # implements this same 3-tier fallback in code for House Chat's price-estimate tool; these
    # relationships are what let the general schema-driven agent do the equivalent in SQL.
    Relationship(
        "houses",
        "zip",
        "zhvi",
        "region_name",
        "House ZIP to zip-level ZHVI (filter zhvi.region_type = 'zip'). Both sides are normalized to a clean 5-digit zip at load time.",
        "one-to-many",
        scope={
            "on": [
                "zhvi.region_type = 'zip'",
                "zhvi.date = (SELECT MAX(z.date) FROM zhvi z WHERE z.region_type = 'zip')",
            ]
        },
        grain_effect="house -> zip-month series",
    ),
    Relationship(
        "sold_homes",
        "zip",
        "zhvi",
        "region_name",
        "Sold-home ZIP to zip-level ZHVI (filter zhvi.region_type = 'zip'), for comparing a recorded sale with the "
        "index at its ZIP. Loader keeps both sides as clean 5-digit zips, leading zeros included.",
        "one-to-many",
        scope={
            "on": [
                "zhvi.region_type = 'zip'",
                "zhvi.date = (SELECT MAX(z.date) FROM zhvi z WHERE z.region_type = 'zip')",
            ]
        },
        grain_effect="sale -> zip-month series",
    ),
    Relationship(
        "houses",
        "msa_code",
        "zhvi",
        "msa_code",
        "House metro to metro-level ZHVI (filter zhvi.region_type = 'metro'), for when the house's own zip has no zip-level ZHVI row.",
        "one-to-many",
        preferred=False,
        scope={
            "on": [
                "zhvi.region_type = 'metro'",
                "zhvi.date = (SELECT MAX(z.date) FROM zhvi z WHERE z.region_type = 'metro')",
            ]
        },
        grain_effect="house -> metro-month series",
    ),
    Relationship(
        "census_msa",
        "msa_code",
        "zhvi",
        "msa_code",
        "MSA to metro-level ZHVI (filter zhvi.region_type = 'metro').",
        "one-to-many",
        preferred=False,
        scope={
            "on": [
                "zhvi.region_type = 'metro'",
                "zhvi.date = (SELECT MAX(z.date) FROM zhvi z WHERE z.region_type = 'metro')",
            ]
        },
        grain_effect="MSA -> metro-month series",
    ),
    Relationship(
        "houses",
        "zip",
        "market_heat_index",
        "region_name",
        "House ZIP to zip-level Market Heat Index (filter market_heat_index.region_type = 'zip'). Only usable when "
        "a zip-level Market Heat Index export has been loaded; the Metro export has no zip rows, so this join "
        "matches nothing on a metro-only load (db/join_health.py reports it).",
        "one-to-many",
        preferred=False,
        scope={
            "on": [
                "market_heat_index.region_type = 'zip'",
                "market_heat_index.date = (SELECT MAX(m.date) FROM market_heat_index m WHERE m.region_type = 'zip')",
            ]
        },
        grain_effect="house -> zip-month series",
    ),
    Relationship(
        "houses",
        "msa_code",
        "market_heat_index",
        "msa_code",
        "House metro to metro-level Market Heat Index (filter market_heat_index.region_type = 'metro').",
        "one-to-many",
        scope={
            "on": [
                "market_heat_index.region_type = 'metro'",
                "market_heat_index.date = (SELECT MAX(m.date) FROM market_heat_index m WHERE m.region_type = 'metro')",
            ]
        },
        grain_effect="house -> metro-month series",
    ),
    Relationship(
        "census_msa",
        "msa_code",
        "market_heat_index",
        "msa_code",
        "MSA to metro-level Market Heat Index (filter market_heat_index.region_type = 'metro').",
        "one-to-many",
        scope={
            "on": [
                "market_heat_index.region_type = 'metro'",
                "market_heat_index.date = (SELECT MAX(m.date) FROM market_heat_index m WHERE m.region_type = 'metro')",
            ]
        },
        grain_effect="MSA -> metro-month series",
    ),
    # Transit relationships
    Relationship(
        "transit_route_agencies",
        "route_uid",
        "transit_routes",
        "route_uid",
        "Route side of the route-to-agency bridge. One route may name several NTD agencies in its source field; "
        "the bridge records each split membership once.",
        "many-to-one",
        bridge=True,
        grain_effect="route-agency membership -> route",
    ),
    Relationship(
        "transit_route_agencies",
        "ntd_id",
        "transit_agencies",
        "ntd_id",
        "Agency side of the route-to-agency bridge. transit_agencies still repeats NTD ID once per mode and type "
        "of service; aggregate those reporting units before summing over routes.",
        "many-to-many",
        bridge=True,
        grain_effect="route-agency membership -> agency reporting units",
    ),
    Relationship(
        "transit_route_zctas",
        "route_uid",
        "transit_routes",
        "route_uid",
        "Route side of the transit-route/ZCTA bridge. One route can cross several ZCTAs.",
        "many-to-one",
        bridge=True,
        grain_effect="route-ZCTA overlap -> route",
    ),
    Relationship(
        "transit_route_zctas",
        "zcta5",
        "zcta_boundaries",
        "zcta5",
        "ZCTA side of the transit-route/ZCTA bridge. One ZCTA can contain many route features.",
        "many-to-one",
        bridge=True,
        grain_effect="route-ZCTA overlap -> ZCTA",
    ),
    Relationship(
        "transit_route_places",
        "route_uid",
        "transit_routes",
        "route_uid",
        "Route side of the transit-route/Place bridge. One route can cross several Places.",
        "many-to-one",
        bridge=True,
        grain_effect="route-Place overlap -> route",
    ),
    Relationship(
        "transit_route_places",
        "place_geoid",
        "place_boundaries",
        "place_geoid",
        "Place side of the transit-route/Place bridge. Coverage follows the installed Census Place layer.",
        "many-to-one",
        bridge=True,
        grain_effect="route-Place overlap -> Place",
    ),
    Relationship(
        "transit_ridership",
        "ntd_id || ':' || mode || ':' || tos",
        "transit_agencies",
        "ntd_id || ':' || mode || ':' || tos",
        "Monthly ridership to the agency reporting unit (same NTD ID, mode and type of service). Joining on "
        "ntd_id alone fans out: transit_agencies has one row per agency, mode and type of service.",
        "many-to-one",
        grain_effect="ridership series -> agency reporting unit",
    ),
    Relationship(
        "transit_safety",
        "ntd_id || ':' || mode || ':' || tos",
        "transit_agencies",
        "ntd_id || ':' || mode || ':' || tos",
        "Safety time series to the agency reporting unit (same NTD ID, mode and type of service). Joining on "
        "ntd_id alone fans out: transit_agencies has one row per agency, mode and type of service.",
        "many-to-one",
        grain_effect="safety series -> agency reporting unit",
    ),
    Relationship(
        "transit_agencies",
        "msa_code",
        "census_msa",
        "msa_code",
        "Transit agency to Census MSA metro join.",
        "many-to-one",
        grain_effect="agency -> MSA",
    ),
    Relationship(
        "transit_agencies",
        "msa_code",
        "cbsa_counties",
        "cbsa_code",
        "Transit agency to CBSA constituent counties bridge.",
        "one-to-many",
        bridge=True,
        grain_effect="agency -> counties",
    ),
    Relationship(
        "transit_ridership",
        "msa_code",
        "census_msa",
        "msa_code",
        "Transit ridership to Census MSA metro join.",
        "many-to-one",
        grain_effect="ridership series -> MSA",
    ),
    Relationship(
        "transit_safety",
        "msa_code",
        "census_msa",
        "msa_code",
        "Transit safety metrics to Census MSA metro join.",
        "many-to-one",
        grain_effect="safety series -> MSA",
    ),
    Relationship(
        "houses",
        "lower(trim(city))",
        "transit_agencies",
        "lower(trim(hq_city))",
        "Contextual city-level link between houses and transit agency headquarters. Agency labels are stored in "
        "mixed/upper case, so both sides are case-folded; it is not a service-area relationship.",
        "many-to-many",
        confidence="medium",
        preferred=False,
    ),
    Relationship(
        "houses",
        "msa_code",
        "transit_agencies",
        "msa_code",
        "Contextual metro-level link between houses and transit agencies in the same CBSA.",
        "many-to-many",
        confidence="medium",
        preferred=False,
    ),
]

# ---------------------------------------------------------------------------
# Semantic contract.  Every concept is metadata; none is a routing branch.
# ---------------------------------------------------------------------------

SEMANTIC_GLOSSARY = {
    "house_inventory": _concept(
        "house_inventory",
        ["houses"],
        ["house", "houses", "home", "homes", "property", "properties", "house inventory", "home inventory"],
        "Current Redfin inventory.",
        columns=("houses.house_id", "houses.city"),
        operations=(
            COUNT("houses.house_id"),
            {
                "op": "distinct",
                "aliases": ["which cities", "cities", "list of cities", "which metros", "which markets", "which areas"],
                "expr": "houses.city",
            },
            _op(
                "lookup",
                ["what houses", "what homes", "which houses do i have", "what houses do i have"],
                "houses.address, houses.city, houses.state, houses.price, houses.status",
            ),
        ),
        grain="house",
        groupings=("houses.city",),
    ),
    "house_list_price": _concept(
        "house_list_price",
        ["houses"],
        ["list price", "listing price", "asking price", "current list price"],
        "Current listing price.",
        columns=("houses.price",),
        operations=(
            AVG("houses.price"),
            SUM("houses.price"),
            MEDIAN("houses.price"),
            RANK_DESC("AVG(houses.price)", group_by="houses.city"),
        ),
        grain="house",
    ),
    "house_status_active": _concept(
        "house_status_active",
        ["houses"],
        ["active listings", "active listing", "active houses", "currently active", "status active"],
        "Houses whose current Redfin status is Active.",
        columns=("houses.status",),
        operations=(COUNT("houses.house_id"),),
        filters=("houses.status = 'Active'",),
        grain="house",
    ),
    "house_status_pending": _concept(
        "house_status_pending",
        ["houses"],
        [
            "pending",
            "are pending",
            "is pending",
            "pending listings",
            "pending listing",
            "pending houses",
            "currently pending",
            "status pending",
        ],
        "Houses whose current Redfin status is Pending.",
        columns=("houses.status",),
        operations=(COUNT("houses.house_id"),),
        filters=("houses.status = 'Pending'",),
        grain="house",
    ),
    "house_status_sold": _concept(
        "house_status_sold",
        ["houses"],
        ["sold listings", "sold listing", "sold houses", "status sold"],
        "Houses whose current Redfin status is Sold.",
        columns=("houses.status",),
        operations=(COUNT("houses.house_id"),),
        filters=("houses.status = 'Sold'",),
        grain="house",
    ),
    "house_walk_score": _concept(
        "house_walk_score",
        ["houses"],
        ["walk score", "walkability", "walkable", "non-missing walk score"],
        "Current house Walk Score.",
        columns=("houses.walk_score",),
        operations=(
            AVG("houses.walk_score"),
            MAX("houses.walk_score"),
            MIN("houses.walk_score"),
        ),
        null_policy="exclude NULL",
        orderings=("houses.walk_score DESC", "houses.walk_score ASC"),
        grain="house",
    ),
    "house_missing_walk": _concept(
        "house_missing_walk",
        ["houses"],
        ["missing walk score", "missing Walk Score", "walk score missing", "missing a walk score"],
        "Count of houses whose Walk Score is NULL.",
        excluded_terms=("non-missing", "not missing", "available walk score"),
        columns=("houses.walk_score",),
        operations=(COUNT("houses.house_id"),),
        filters=("houses.walk_score IS NULL",),
        grain="house",
    ),
    "house_bike_score": _concept(
        "house_bike_score",
        ["houses"],
        ["bike score", "bikeability", "bikeable"],
        "Current house Bike Score.",
        columns=("houses.bike_score",),
        operations=(AVG("houses.bike_score"),),
        null_policy="exclude NULL",
        grain="house",
    ),
    "house_transit_score": _concept(
        "house_transit_score",
        ["houses"],
        ["transit score", "transit accessibility", "transit access"],
        "Current house Transit Score.",
        columns=("houses.transit_score",),
        operations=(AVG("houses.transit_score"),),
        null_policy="exclude NULL",
        grain="house",
    ),
    "house_favorite": _concept(
        "house_favorite",
        ["houses"],
        [
            "saved house",
            "saved houses",
            "favorite house",
            "favorite houses",
            "favorites",
            "my favorites",
            "saved list",
            "my saved list",
        ],
        "Explicit saved/favorited-house scope. Ordinary 'my houses' is not this concept.",
        columns=("houses.is_favorite",),
        filters=("houses.is_favorite = TRUE",),
        grain="house",
    ),
    "census_tract_population": _concept(
        "census_tract_population",
        ["census_tracts"],
        ["tract population", "census tract population", "population of the tract", "census population"],
        "Census population at tract grain. A named city/metro can identify the corresponding tract only through the documented geography bridge.",
        columns=("census_tracts.population",),
        operations=(RANK_DESC("census_tracts.population", group_by="census_msa.name"),),
        grain="tract",
        entity_types=("tract_fips", "MSA"),
        groupings=("census_msa.name",),
        rollup=False,
    ),
    "msa_population": _concept(
        "msa_population",
        ["census_msa"],
        [
            "MSA population",
            "metro population",
            "metro area population",
            "metro areas",
            "combined population",
            "combined MSA population",
            "largest metro",
            "largest MSA",
            "smallest metro",
            "smallest MSA",
            "population ranking",
            "rank MSAs",
            "top MSAs",
            "largest MSAs",
            "smallest MSAs",
            "MSAs by population",
            "all MSAs",
            "metros",
            "metropolitan areas",
            "metropolitan statistical areas",
            "micropolitan areas",
        ],
        "Census MSA population.",
        columns=("census_msa.population",),
        operations=(
            SUM("CAST(census_msa.population AS BIGINT)"),
            RANK_DESC("CAST(census_msa.population AS BIGINT)", group_by="census_msa.name"),
        ),
        grain="MSA",
        entity_types=("MSA",),
        groupings=("census_msa.name",),
        required_terms=("population",),
        derived_support={"provider": "msa_geometry", "measures": ["population"]},
    ),
    "census_tract_population_density": _concept(
        "census_tract_population_density",
        ["census_msa", "cbsa_counties", "census_tracts"],
        [
            "population density",
            "total population density",
            "people per square mile",
            "population per square mile",
            "population per sq mi",
            "population density by metro",
            "population density by MSA",
            "pop density",
            "density of population",
            "densely populated",
            "how dense",
            "how densely populated",
            "most densely populated",
            "least densely populated",
            "people per square kilometer",
            "persons per square mile",
            "residents per square mile",
            "inhabitants per square mile",
            "people per sq km",
            "population per square kilometer",
            "population per sq km",
        ],
        "Population density for a named MSA is total Census tract population divided by the sum of its tract polygon areas in square miles. Use the documented MSA-to-county-to-tract relationships and do not average tract-level density values.",
        columns=("census_tracts.population",),
        operations=(SUM("census_tracts.population"),),
        groupings=("census_msa.name",),
        grain="tract",
        entity_types=("MSA",),
        default_operation="sum",
        overrides=["census_land_area", "census_place_population"],  # their phrases sit inside this one's
        derived={"provider": "msa_geometry", "measures": ["population", "land_area", "density"]},
    ),
    "msa_cbsa_membership": _concept(
        "msa_cbsa_membership",
        ["census_msa", "cbsa_counties"],
        [
            "recognized CBSA",
            "part of a recognized CBSA",
            "recognized core based statistical area",
            "core based statistical area",
            "officially part of a CBSA",
            "CBSA match",
            "CBSA affiliation",
            "CBSA membership",
        ],
        "Whether a census_msa row has a matching cbsa_counties row by msa_code = cbsa_code. "
        "An X-prefixed census_msa.msa_code is documented as unresolved.",
        columns=("census_msa.msa_code", "census_msa.name", "cbsa_counties.cbsa_code"),
        operations=({"op": "membership", "aliases": [], "expr": "census_msa.msa_code, cbsa_counties.cbsa_code"},),
        default_operation="membership",
        grain="MSA",
        entity_types=("MSA",),
        groupings=("census_msa.name",),
    ),
    "nri_overall_risk": _tract_hazard_concept(
        "nri_overall_risk",
        "risk_score",
        ["overall NRI risk", "overall risk", "NRI risk", "composite NRI risk", "composite risk"],
        "overall",
        description="Composite FEMA NRI risk score at tract grain.",
    ),
    "nri_riverine_flood": _tract_hazard_concept(
        "nri_riverine_flood",
        "rfld_risks",
        ["riverine flood risk", "riverine flooding", "flood risk", "flooding risk", "river flood", "riverine flood"],
        "riverine flooding",
    ),
    "nri_coastal_flood": _tract_hazard_concept(
        "nri_coastal_flood",
        "cfld_risks",
        ["coastal flood risk", "coastal flooding", "coastal flood"],
        "coastal flooding",
        rank_in_msa=False,
        rollup_to_msa=False,
    ),
}

for col, label in NRI_HAZARD_COLUMNS.items():
    if col in {"rfld_risks", "cfld_risks"}:
        continue
    aliases = [label.lower(), f"{label.lower()} risk"]
    if col == "hrcn_risks":
        aliases += ["hurricane", "hurricanes"]
    if col == "wfir_risks":
        aliases += ["wildfire", "wildfires"]
    key = "nri_" + col[:-6] + "_risk"
    SEMANTIC_GLOSSARY[key] = _tract_hazard_concept(key, col, aliases, label)

SEMANTIC_GLOSSARY.update(
    {
        "sold_home_inventory": _concept(
            "sold_home_inventory",
            ["sold_homes"],
            ["sold home", "sold homes", "sold property", "sold properties"],
            "Recorded sold-home transactions, including their addresses.",
            columns=(
                "sold_homes.address",
                "sold_homes.city",
                "sold_homes.state",
                "sold_homes.sold_price",
                "sold_homes.sold_date",
            ),
            operations=(
                COUNT("sold_homes.sale_id"),
                AVG("sold_homes.sold_price"),
                MEDIAN("sold_homes.sold_price"),
                MAX("sold_homes.sold_price"),
                MIN("sold_homes.sold_price"),
                LOOKUP(
                    "sold_homes.address, sold_homes.city, sold_homes.state, sold_homes.sold_price, sold_homes.sold_date"
                ),
            ),
            grain="sale",
            default_operation="lookup",
            # "sold home" contains the generic house_inventory alias "home"; keep the sold table as the only
            # inventory source for an explicit sold-home request.
            overrides=["house_inventory"],
        ),
        "sold_price": _concept(
            "sold_price",
            ["sold_homes"],
            ["sold price", "sold prices", "sale price", "sales price", "sold-home records", "sold home records"],
            "Recorded sold-home transaction price.",
            columns=("sold_homes.sold_price",),
            operations=(
                AVG("sold_homes.sold_price"),
                MAX("sold_homes.sold_price"),
                RANK_DESC("AVG(sold_homes.sold_price)", group_by="sold_homes.city"),
            ),
            filters=(
                "(sold_homes.is_arms_length IS NULL OR sold_homes.is_arms_length = TRUE)",
                "sold_homes.sold_price > 1000",
            ),
            grain="sale",
            groupings=("sold_homes.city",),
        ),
        "arms_length_sale": _concept(
            "arms_length_sale",
            ["sold_homes"],
            ["arm's length", "arms length", "arms-length", "market sale", "market-rate sale"],
            "Market-comparable sale scope.",
            columns=("sold_homes.is_arms_length",),
            filters=(
                "(sold_homes.is_arms_length IS NULL OR sold_homes.is_arms_length = TRUE)",
                "sold_homes.sold_price > 1000",
            ),
            grain="sale",
        ),
        "history": _concept(
            "history",
            ["house_snapshots", "houses"],
            ["price history", "listing history", "historical price", "price changes", "price cuts"],
            "Historical listing/sale observations.",
            columns=("house_snapshots.snapshot_date", "house_snapshots.price"),
            operations=(LOOKUP("house_snapshots.snapshot_date, house_snapshots.price"),),
            filters=("house_snapshots.snapshot_date IS NOT NULL",),
            grain="snapshot",
        ),
        # ZHVI is one table at several geography levels. Three concepts pin one level each instead of one
        # level-blind concept, because the table now holds a zip export next to a neighborhood export and
        # an unfiltered AVG would average across grains. The zip level is the default ("zhvi", "typical
        # home value") because that is the level houses join to; the others are reachable by name.
        "zhvi": _concept(
            "zhvi",
            ["zhvi"],
            ["zhvi", "home value index", "zillow home value index", "home value trend", "typical home value"],
            "Zillow Home Value Index (ZHVI) for a zip code: smoothed, seasonally-adjusted typical home value per zip and month. Join through houses.zip = zhvi.region_name (and zhvi.region_type = 'zip'); see zhvi_metro and zhvi_neighborhood for the other levels.",
            columns=("zhvi.home_value",),
            operations=(
                AVG("zhvi.home_value"),
                MEDIAN("zhvi.home_value"),
                MIN("zhvi.home_value"),
                MAX("zhvi.home_value"),
                RANK_DESC("zhvi.home_value"),
                RANK_ASC("zhvi.home_value"),
            ),
            filters=("zhvi.region_type = 'zip'",),
            grain="zip-month",
            entity_types=("zip",),
            join=("houses.zip=zhvi.region_name",),
            level=True,
        ),
        "zhvi_metro": _concept(
            "zhvi_metro",
            ["zhvi"],
            ["metro home value", "home value by metro", "metro-level home value", "metro home values"],
            "ZHVI at metro (CBSA) level — the fallback tier when a house's own zip has no zip-level row. Filter zhvi.region_type = 'metro' and join on the CBSA code: houses.msa_code = zhvi.msa_code (or census_msa.msa_code = zhvi.msa_code). region_name holds the metro's display name at this level, not a zip.",
            columns=("zhvi.home_value",),
            operations=(
                AVG("zhvi.home_value"),
                MEDIAN("zhvi.home_value"),
                MIN("zhvi.home_value"),
                MAX("zhvi.home_value"),
            ),
            filters=("zhvi.region_type = 'metro'",),
            grain="metro-month",
            entity_types=("MSA",),
            join=("houses.msa_code=zhvi.msa_code", "census_msa.msa_code=zhvi.msa_code"),
            level=True,
        ),
        "zhvi_neighborhood": _concept(
            "zhvi_neighborhood",
            ["zhvi"],
            [
                "neighborhood home value",
                "home value by neighborhood",
                "neighborhood-level home value",
                "neighborhood home values",
            ],
            "ZHVI at neighborhood level — Zillow's neighborhood geography, reached by neighborhood name (zhvi.region_name where region_type = 'neighborhood'). No house column holds a neighborhood name (measured: houses.zip = a neighborhood region_name matches 0 rows), so this level is answered on its own, without a houses join.",
            columns=("zhvi.home_value",),
            operations=(
                AVG("zhvi.home_value"),
                MEDIAN("zhvi.home_value"),
                MIN("zhvi.home_value"),
                MAX("zhvi.home_value"),
            ),
            filters=("zhvi.region_type = 'neighborhood'",),
            grain="neighborhood-month",
            join=(),
            level=True,
        ),
        "market_heat_index": _concept(
            "market_heat_index",
            ["market_heat_index"],
            ["market heat index", "zillow heat index", "buyer's market", "seller's market", "market temperature"],
            "Zillow Market Heat Index at metro level: buyer/seller market temperature (~0-100+) by CBSA and month; "
            "higher is more seller-favorable. The table also has a country level; use market_heat_index_country "
            "for that, so a metro join never silently mixes grains.",
            columns=("market_heat_index.heat_index",),
            operations=(
                LOOKUP("market_heat_index.heat_index"),
                AVG("market_heat_index.heat_index"),
                MEDIAN("market_heat_index.heat_index"),
                MIN("market_heat_index.heat_index"),
                MAX("market_heat_index.heat_index"),
                RANK_DESC("market_heat_index.heat_index"),
                RANK_ASC("market_heat_index.heat_index"),
            ),
            filters=("market_heat_index.region_type = 'metro'",),
            grain="metro-month",
            entity_types=("MSA",),
            join=("houses.msa_code=market_heat_index.msa_code", "census_msa.msa_code=market_heat_index.msa_code"),
            level=True,
            default_operation="lookup",
        ),
        "market_heat_index_country": _concept(
            "market_heat_index_country",
            ["market_heat_index"],
            [
                "national market heat index",
                "country market heat",
                "us market temperature",
                "national buyer seller market",
            ],
            "Zillow Market Heat Index for the country as a whole. This level has no house join; use it for a "
            "national market-temperature answer.",
            columns=("market_heat_index.heat_index",),
            operations=(
                AVG("market_heat_index.heat_index"),
                MIN("market_heat_index.heat_index"),
                MAX("market_heat_index.heat_index"),
            ),
            filters=("market_heat_index.region_type = 'country'",),
            grain="country-month",
            level=True,
        ),
        # Transit concepts
        "transit_ridership": _concept(
            "transit_ridership",
            ["transit_ridership"],
            [
                "transit ridership",
                "public transit ridership",
                "bus ridership",
                "rail ridership",
                "subway ridership",
                "transit passenger trips",
                "unlinked passenger trips",
                "monthly transit ridership",
                "annual transit ridership",
                "transit trip count",
            ],
            "Unlinked passenger trips (monthly ridership count) by transit agency and mode.",
            columns=("transit_ridership.upt", "transit_ridership.agency"),
            operations=(
                SUM("transit_ridership.upt"),
                AVG("transit_ridership.upt"),
                RANK_DESC("SUM(transit_ridership.upt)", group_by="transit_ridership.agency"),
                RANK_ASC("SUM(transit_ridership.upt)", group_by="transit_ridership.agency"),
            ),
            grain="agency-month",
            groupings=("transit_ridership.agency", "transit_ridership.year"),
        ),
        "transit_safety_events": _concept(
            "transit_safety_events",
            ["transit_safety"],
            [
                "transit safety events",
                "transit safety incidents",
                "transit collisions",
                "transit accidents",
                "transit derailments",
                "transit fires",
                "transit safety records",
            ],
            "FTA NTD threshold-adjusted safety and security events on transit.",
            columns=("transit_safety.event_total", "transit_safety.collision_total"),
            operations=(
                SUM("transit_safety.event_total"),
                SUM("transit_safety.collision_total"),
                RANK_DESC("SUM(transit_safety.event_total)", group_by="transit_safety.agency"),
            ),
            grain="agency-year",
            groupings=("transit_safety.agency", "transit_safety.year"),
        ),
        "transit_fatalities": _concept(
            "transit_fatalities",
            ["transit_safety"],
            ["transit fatalities", "transit deaths", "public transit fatalities", "fatal transit accidents"],
            "Fatalities reported on transit systems across passengers, employees, and public.",
            columns=("transit_safety.total_fatalities",),
            operations=(
                SUM("transit_safety.total_fatalities"),
                RANK_DESC("SUM(transit_safety.total_fatalities)", group_by="transit_safety.agency"),
            ),
            grain="agency-year",
            groupings=("transit_safety.agency", "transit_safety.year"),
        ),
        "transit_injuries": _concept(
            "transit_injuries",
            ["transit_safety"],
            ["transit injuries", "public transit injuries", "transit worker injuries", "transit serious injuries"],
            "Injuries and serious injuries reported on public transit systems.",
            columns=("transit_safety.total_injuries", "transit_safety.serious_injuries"),
            operations=(
                SUM("transit_safety.total_injuries"),
                SUM("transit_safety.serious_injuries"),
                RANK_DESC("SUM(transit_safety.total_injuries)", group_by="transit_safety.agency"),
            ),
            grain="agency-year",
            groupings=("transit_safety.agency", "transit_safety.year"),
        ),
        "transit_operating_expenses": _concept(
            "transit_operating_expenses",
            ["transit_agencies"],
            ["transit operating expenses", "transit operating cost", "transit agency budget", "transit cost per trip"],
            "Annual operating expenses and average cost per trip for transit agencies.",
            columns=("transit_agencies.operating_expenses", "transit_agencies.avg_cost_per_trip"),
            operations=(
                SUM("transit_agencies.operating_expenses"),
                AVG("transit_agencies.avg_cost_per_trip"),
                RANK_DESC("SUM(transit_agencies.operating_expenses)", group_by="transit_agencies.agency"),
            ),
            grain="agency",
            groupings=("transit_agencies.agency",),
        ),
        "transit_fare_revenues": _concept(
            "transit_fare_revenues",
            ["transit_agencies"],
            [
                "transit fare revenues",
                "transit fare revenue",
                "transit ticket revenue",
                "transit farebox revenue",
                "transit fares collected",
            ],
            "Annual fare revenues and average fare collected per passenger trip.",
            columns=("transit_agencies.fare_revenues", "transit_agencies.avg_fares_per_trip"),
            operations=(
                SUM("transit_agencies.fare_revenues"),
                AVG("transit_agencies.avg_fares_per_trip"),
                RANK_DESC("SUM(transit_agencies.fare_revenues)", group_by="transit_agencies.agency"),
            ),
            grain="agency",
            groupings=("transit_agencies.agency",),
        ),
        "transit_routes": _concept(
            "transit_routes",
            ["transit_routes"],
            ["transit routes", "transit route count", "number of transit routes", "public transit routes"],
            "National Transit Map transit route lines.",
            columns=("transit_routes.route_id", "transit_routes.route_short_name"),
            operations=(
                COUNT("transit_routes.route_uid"),
                {
                    "op": "distinct",
                    "aliases": ["list of transit routes", "which transit routes"],
                    "expr": "transit_routes.route_short_name",
                },
            ),
            grain="route",
        ),
        "transit_agencies": _concept(
            "transit_agencies",
            ["transit_agencies"],
            ["transit agencies", "public transit agencies", "transit operators", "ntd agencies"],
            "Federal Transit Administration (FTA) NTD transit agencies. Because transit_agencies has one row per "
            "agency, mode, and type of service, use COUNT(DISTINCT transit_agencies.ntd_id) for agency counts.",
            columns=("transit_agencies.ntd_id", "transit_agencies.agency"),
            operations=(
                COUNT("DISTINCT transit_agencies.ntd_id"),
                _op("distinct", ["which transit agencies", "list of transit agencies"], "transit_agencies.agency"),
            ),
            grain="agency-mode-service",
            groupings=("transit_agencies.agency",),
            default_operation="count",
        ),
        "transit_route_agencies": _concept(
            "transit_route_agencies",
            ["transit_route_agencies"],
            [
                "transit route agencies",
                "agencies operating a route",
                "route agency membership",
                "multi-agency transit route",
            ],
            "Bridge from route shape features to each NTD agency named in the route's multi-valued ntd_id "
            "field. Use the bridge rather than equality on transit_routes.ntd_id.",
            columns=("transit_route_agencies.route_uid", "transit_route_agencies.ntd_id"),
            operations=(COUNT("transit_route_agencies.route_uid"),),
            grain="route-agency membership",
        ),
        "transit_routes_by_agency": _concept(
            "transit_routes_by_agency",
            ["transit_routes", "transit_route_agencies", "transit_agencies"],
            [
                "transit routes by agency",
                "routes per agency",
                "agency route count",
                "how many transit routes are operated by each transit agency",
                "which transit agency operates the most routes",
                "transit routes operated by agency",
                "bus routes by agency",
            ],
            "Distinct route shape features grouped by the NTD agency that operates them, through the "
            "route/agency bridge that expands semicolon-separated ntd_id values. COUNT(DISTINCT route_uid) "
            "is required because one route may list several agencies.",
            columns=("transit_routes.route_uid", "transit_routes.route_short_name", "transit_agencies.agency"),
            operations=(
                COUNT("DISTINCT transit_routes.route_uid"),
                _op(
                    "count",
                    ["how many routes", "number of routes", "route count"],
                    "DISTINCT transit_routes.route_uid",
                ),
                _op(
                    "distinct",
                    ["which agencies", "list of agencies"],
                    "transit_agencies.agency",
                ),
            ),
            grain="route-agency membership",
            groupings=("transit_agencies.agency",),
            join=(
                "transit_route_agencies.route_uid=transit_routes.route_uid",
                "transit_route_agencies.ntd_id=transit_agencies.ntd_id",
            ),
        ),
        "crime_city_summary": _concept(
            "crime_city_summary",
            ["crime_city_year"],
            [
                "crime by city",
                "city crime summary",
                "annual crime count",
                "severity weighted crime",
                "crime incidents by city",
            ],
            "City/year crime counts and severity-weighted totals, derived from the raw incident table. "
            "The house relationship uses the latest loaded year; use this table directly for trends.",
            columns=("crime_city_year.incidents", "crime_city_year.severity_weighted"),
            operations=(
                SUM("crime_city_year.incidents"),
                AVG("crime_city_year.incidents"),
                SUM("crime_city_year.severity_weighted"),
                RANK_DESC("SUM(crime_city_year.incidents)", group_by="crime_city_year.city"),
            ),
            grain="city-year",
            groupings=("crime_city_year.city", "crime_city_year.year"),
            join=("houses.crime_city=crime_city_year.city",),
        ),
        "transit_routes_in_zcta": _concept(
            "transit_routes_in_zcta",
            ["zcta_boundaries", "transit_route_zctas"],
            [
                "transit routes serve zip",
                "transit routes serve zcta",
                "transit routes in zip",
                "transit routes in zcta",
                "bus routes in zip",
                "routes serving zip",
            ],
            "Distinct transit route shape features whose linework has a positive-length overlap with a Census ZCTA. "
            "A route crossing several ZCTAs is counted in each; use route_uid for shape features, not route_id, so "
            "duplicate shapes from different feeds do not collapse silently.",
            columns=("transit_route_zctas.route_uid",),
            operations=(
                {
                    "op": "count",
                    "aliases": [
                        "how many transit routes",
                        "number of transit routes",
                        "how many bus routes",
                        "route count",
                    ],
                    "expr": "DISTINCT transit_route_zctas.route_uid",
                },
            ),
            grain="route-ZCTA overlap",
            entity_types=("zip",),
            requires_entity=["zip"],
            groupings=("zcta_boundaries.zcta5",),
        ),
        "transit_route_miles_in_zcta": _concept(
            "transit_route_miles_in_zcta",
            ["zcta_boundaries", "transit_route_zctas"],
            [
                "transit route miles in zip",
                "transit route-miles in zcta",
                "route miles in zip",
                "route-miles in a zip",
                "miles of transit in zip",
            ],
            "Transit route-miles inside a Census ZCTA, from the positive-length linework overlap measured in metres.",
            columns=("transit_route_zctas.overlap_m",),
            operations=(
                {
                    "op": "sum",
                    "aliases": ["route miles", "route-miles", "transit route miles", "miles of transit"],
                    "expr": "transit_route_zctas.overlap_m / 1609.344",
                },
            ),
            grain="route-ZCTA overlap",
            entity_types=("zip",),
            requires_entity=["zip"],
            groupings=("zcta_boundaries.zcta5",),
        ),
        "transit_routes_in_place": _concept(
            "transit_routes_in_place",
            ["place_boundaries", "transit_route_places"],
            [
                "transit routes serve city",
                "transit routes in city",
                "transit routes inside city limits",
                "transit routes through city",
                "bus routes in city",
                "city limits",
            ],
            "Distinct transit route shape features whose linework has a positive-length overlap with a Census Place. "
            "Coverage follows the installed Census Place layer; generalized cartographic polygons can shift overlap "
            "lengths, so treat route-miles as an approximation when that layer is in use.",
            columns=("transit_route_places.route_uid",),
            operations=(
                {
                    "op": "count",
                    "aliases": [
                        "how many transit routes",
                        "number of transit routes",
                        "how many bus routes",
                        "route count",
                    ],
                    "expr": "DISTINCT transit_route_places.route_uid",
                },
            ),
            grain="route-Place overlap",
            entity_types=("place",),
            requires_entity=["place"],
            required_terms=["transit", "routes"],
            groupings=("place_boundaries.place_geoid",),
        ),
        "transit_route_miles_in_place": _concept(
            "transit_route_miles_in_place",
            ["place_boundaries", "transit_route_places"],
            [
                "transit route miles in city",
                "transit route-miles inside city",
                "route miles in city",
                "route-miles in a city",
                "miles of transit in city",
                "route miles in city limits",
            ],
            "Transit route-miles inside a Census Place, from the positive-length linework overlap measured in metres. "
            "Coverage follows the installed Census Place layer; generalized cartographic polygons can shift lengths.",
            columns=("transit_route_places.overlap_m",),
            operations=(
                {
                    "op": "sum",
                    "aliases": ["route miles", "route-miles", "transit route miles", "miles of transit"],
                    "expr": "transit_route_places.overlap_m / 1609.344",
                },
            ),
            grain="route-Place overlap",
            entity_types=("place",),
            requires_entity=["place"],
            required_terms=["transit", "route"],
            groupings=("place_boundaries.place_geoid",),
        ),
    }
)

# Bike-route bridge semantics.  These mirror the transit bridge concepts: one route can overlap
# several tracts/ZCTAs/places, so counts are DISTINCT route_id and lengths sum the measured
# overlap.  The bridge tables are agent-visible physical tables, so leaving them without a
# concept would make the ontology's table coverage incomplete even though their joins exist.
SEMANTIC_GLOSSARY.update(
    {
        "bike_routes_in_tract": _concept(
            "bike_routes_in_tract",
            ["census_tracts", "bike_route_tracts"],
            [
                "bike routes serve tract",
                "bike routes in tract",
                "bike lanes in tract",
                "cycling routes in tract",
                "bike routes in census tract",
            ],
            "Distinct bike route features with a positive-length overlap with a census tract. A route crossing "
            "several tracts is counted in each; use route_id so multi-row bridge overlaps stay distinct.",
            columns=("bike_route_tracts.route_id",),
            operations=(
                {
                    "op": "count",
                    "aliases": ["how many bike routes", "number of bike routes", "bike route count"],
                    "expr": "DISTINCT bike_route_tracts.route_id",
                },
            ),
            grain="route-tract overlap",
            entity_types=("tract_fips",),
            requires_entity=["tract_fips"],
            required_terms=["bike"],
            overrides=["bike_routes"],
            groupings=("census_tracts.tract_fips",),
        ),
        "bike_route_miles_in_tract": _concept(
            "bike_route_miles_in_tract",
            ["census_tracts", "bike_route_tracts"],
            [
                "bike route miles in tract",
                "bike lane miles in tract",
                "cycling route miles in tract",
                "miles of bike routes in tract",
            ],
            "Bike route-miles inside a census tract, from the positive-length linework overlap measured in meters.",
            columns=("bike_route_tracts.overlap_m",),
            operations=(
                {
                    "op": "sum",
                    "aliases": ["bike route miles", "bike lane miles", "miles of bike routes"],
                    "expr": "bike_route_tracts.overlap_m / 1609.344",
                },
            ),
            grain="route-tract overlap",
            entity_types=("tract_fips",),
            requires_entity=["tract_fips"],
            required_terms=["bike"],
            overrides=["bike_routes"],
            groupings=("census_tracts.tract_fips",),
        ),
        "bike_routes_in_zcta": _concept(
            "bike_routes_in_zcta",
            ["zcta_boundaries", "bike_route_zctas"],
            [
                "bike routes serve zip",
                "bike routes in zip",
                "bike lanes in zip",
                "cycling routes in zip",
                "bike routes in zcta",
            ],
            "Distinct bike route features with a positive-length overlap with a Census ZCTA. A route crossing "
            "several ZCTAs is counted in each.",
            columns=("bike_route_zctas.route_id",),
            operations=(
                {
                    "op": "count",
                    "aliases": ["how many bike routes", "number of bike routes", "bike route count"],
                    "expr": "DISTINCT bike_route_zctas.route_id",
                },
            ),
            grain="route-ZCTA overlap",
            entity_types=("zip",),
            requires_entity=["zip"],
            required_terms=["bike"],
            overrides=["bike_routes"],
            groupings=("zcta_boundaries.zcta5",),
        ),
        "bike_route_miles_in_zcta": _concept(
            "bike_route_miles_in_zcta",
            ["zcta_boundaries", "bike_route_zctas"],
            [
                "bike route miles in zip",
                "bike lane miles in zip",
                "cycling route miles in zip",
                "miles of bike routes in zip",
            ],
            "Bike route-miles inside a Census ZCTA, from the positive-length linework overlap measured in meters.",
            columns=("bike_route_zctas.overlap_m",),
            operations=(
                {
                    "op": "sum",
                    "aliases": ["bike route miles", "bike lane miles", "miles of bike routes"],
                    "expr": "bike_route_zctas.overlap_m / 1609.344",
                },
            ),
            grain="route-ZCTA overlap",
            entity_types=("zip",),
            requires_entity=["zip"],
            required_terms=["bike"],
            overrides=["bike_routes"],
            groupings=("zcta_boundaries.zcta5",),
        ),
        "bike_routes_in_place": _concept(
            "bike_routes_in_place",
            ["place_boundaries", "bike_route_places"],
            [
                "bike routes serve city",
                "bike routes in city",
                "bike lanes in city",
                "cycling routes in city",
                "bike routes inside city limits",
            ],
            "Distinct bike route features with a positive-length overlap with a Census Place. Coverage follows "
            "the installed Census Place layer; generalized cartographic polygons can shift overlap lengths.",
            columns=("bike_route_places.route_id",),
            operations=(
                {
                    "op": "count",
                    "aliases": ["how many bike routes", "number of bike routes", "bike route count"],
                    "expr": "DISTINCT bike_route_places.route_id",
                },
            ),
            grain="route-Place overlap",
            entity_types=("place",),
            requires_entity=["place"],
            required_terms=["bike"],
            overrides=["bike_routes"],
            groupings=("place_boundaries.place_geoid",),
        ),
        "bike_route_miles_in_place": _concept(
            "bike_route_miles_in_place",
            ["place_boundaries", "bike_route_places"],
            [
                "bike route miles in city",
                "bike lane miles in city",
                "cycling route miles in city",
                "miles of bike routes in city",
            ],
            "Bike route-miles inside a Census Place, from the positive-length linework overlap measured in meters. "
            "Coverage follows the installed Census Place layer; generalized cartographic polygons can shift lengths.",
            columns=("bike_route_places.overlap_m",),
            operations=(
                {
                    "op": "sum",
                    "aliases": ["bike route miles", "bike lane miles", "miles of bike routes"],
                    "expr": "bike_route_places.overlap_m / 1609.344",
                },
            ),
            grain="route-Place overlap",
            entity_types=("place",),
            requires_entity=["place"],
            required_terms=["bike"],
            overrides=["bike_routes"],
            groupings=("place_boundaries.place_geoid",),
        ),
    }
)

# Commute concepts. Each mode phrase (e.g. "bike commute") textually contains the generic
# "commute" alias that house_commute_drive matches, so — per the `overrides` mechanism in
# db/schema_catalog.py's semantic_matches() — each of the other four declares drive as
# overridden: a query naming a specific mode is never *also* read as the generic (drive)
# commute concept. "shortest"/"longest" are given directly as rank-operation aliases since
# the built-in RANK_ASC/RANK_DESC alias lists don't include them.
SEMANTIC_GLOSSARY.update(
    {
        "house_commute_drive": _concept(
            "house_commute_drive",
            ["house_commute"],
            [
                "commute",
                "commute time",
                "commute time to work",
                "driving commute",
                "drive to work",
                "driving to work",
                "drive time to work",
                "time to work",
            ],
            "Free-flow driving commute time to the current work location.",
            columns=("house_commute.drive_min", "house_commute.drive_miles"),
            operations=(
                AVG("house_commute.drive_min"),
                MEDIAN("house_commute.drive_min"),
                _op(
                    "rank",
                    ["shortest commute", "quickest commute", "fastest commute", "best commute"],
                    "house_commute.drive_min",
                    direction="ASC",
                    group_by="houses.address",
                ),
                _op(
                    "rank",
                    ["longest commute", "slowest commute", "worst commute"],
                    "house_commute.drive_min",
                    direction="DESC",
                    group_by="houses.address",
                ),
            ),
            null_policy="exclude NULL",
            grain="house",
        ),
        "house_commute_bike": _concept(
            "house_commute_bike",
            ["house_commute"],
            [
                "bike commute",
                "biking commute",
                "bike to work",
                "biking to work",
                "cycling commute",
                "cycling to work",
                "bike time to work",
            ],
            "Free-flow biking commute time to the current work location.",
            columns=("house_commute.bike_min", "house_commute.bike_miles"),
            operations=(
                AVG("house_commute.bike_min"),
                MEDIAN("house_commute.bike_min"),
                _op(
                    "rank",
                    ["shortest bike commute", "quickest bike commute", "fastest bike commute"],
                    "house_commute.bike_min",
                    direction="ASC",
                    group_by="houses.address",
                ),
                _op(
                    "rank",
                    ["longest bike commute", "slowest bike commute"],
                    "house_commute.bike_min",
                    direction="DESC",
                    group_by="houses.address",
                ),
            ),
            null_policy="exclude NULL",
            grain="house",
        ),
        "house_commute_walk": _concept(
            "house_commute_walk",
            ["house_commute"],
            ["walk commute", "walking commute", "walk to work", "walking to work", "walk time to work"],
            "Free-flow walking commute time to the current work location.",
            columns=("house_commute.walk_min", "house_commute.walk_miles"),
            operations=(
                AVG("house_commute.walk_min"),
                MEDIAN("house_commute.walk_min"),
                _op(
                    "rank",
                    ["shortest walk commute", "quickest walk commute"],
                    "house_commute.walk_min",
                    direction="ASC",
                    group_by="houses.address",
                ),
                _op(
                    "rank",
                    ["longest walk commute", "slowest walk commute"],
                    "house_commute.walk_min",
                    direction="DESC",
                    group_by="houses.address",
                ),
            ),
            null_policy="exclude NULL",
            grain="house",
        ),
        "house_commute_transit": _concept(
            "house_commute_transit",
            ["house_commute"],
            [
                "transit commute",
                "public transit commute",
                "transit to work",
                "public transit to work",
                "bus commute",
                "train commute",
            ],
            "Public-transit commute time to the current work location (requires a self-hosted trip planner).",
            columns=("house_commute.transit_min", "house_commute.transit_transfers"),
            operations=(
                AVG("house_commute.transit_min"),
                MEDIAN("house_commute.transit_min"),
                _op(
                    "rank",
                    ["shortest transit commute", "quickest transit commute"],
                    "house_commute.transit_min",
                    direction="ASC",
                    group_by="houses.address",
                ),
                _op(
                    "rank",
                    ["longest transit commute", "slowest transit commute"],
                    "house_commute.transit_min",
                    direction="DESC",
                    group_by="houses.address",
                ),
            ),
            null_policy="exclude NULL",
            grain="house",
        ),
        "house_commute_distance": _concept(
            "house_commute_distance",
            ["house_commute"],
            ["commute distance", "distance to work", "how far to work", "miles to work", "driving distance to work"],
            "Commute distance in miles (driving distance to the current work location).",
            columns=("house_commute.drive_miles", "house_commute.straight_line_miles"),
            operations=(
                AVG("house_commute.drive_miles"),
                MAX("house_commute.drive_miles"),
                MIN("house_commute.drive_miles"),
            ),
            null_policy="exclude NULL",
            grain="house",
        ),
    }
)
for _mode_key in ("house_commute_bike", "house_commute_walk", "house_commute_transit", "house_commute_distance"):
    SEMANTIC_GLOSSARY[_mode_key]["overrides"] = ["house_commute_drive"]

# ---------------------------------------------------------------------------
# Census place questions ("population of Denver", "land area of Pittsburgh", "which counties make up ...").
#
# Design rules these concepts follow (see AGENT_ARCHITECTURE.md §11.3 "Concept knobs" and §11.8 "Adding a dataset"):
#   * Aliases are SPECIFIC phrases, never bare generic words.  onboarding (services/dataset_onboarding.py) refuses to
#     let an uploaded dataset claim an alias a built-in concept already owns, so a generic alias here would make that
#     word undiscoverable for every future dataset.
#   * ``requires_entity`` keeps natural phrasing ("population of ...") from capturing questions that merely contain the
#     words: the concept applies only when the request names a metro/place that really exists in the data.
#   * ``excluded_terms`` hands house/tract/listing questions back to the concepts that own them.
#   * ``derived`` / ``derived_support`` route polygon-derived measures to a registered provider, not to SQL.
#   * ``scope_guard=False``: these concepts add no new filterable column names to the unplanned-filter guard.
# ---------------------------------------------------------------------------
_HOUSE_WORDS = ("house", "houses", "home", "homes", "listing", "listings", "property", "properties", "sold")
_TRACT_WORDS = ("tract", "tracts", "census tract", "fips", "block group")
_DENSITY_WORDS = ("density", "per square mile", "per square kilometer", "per sq mi", "per sq km")
_METRO_GEOMETRY = {"provider": "msa_geometry"}

SEMANTIC_GLOSSARY.update(
    {
        "census_place_population": _concept(
            "census_place_population",
            ["census_msa"],
            [
                "population of",
                "population in",
                "populations of",
                "s population",
                "how many people live in",
                "how many people are in",
                "how many people reside in",
                "how many residents",
                "number of residents",
                "number of people living in",
                "residents of",
                "inhabitants of",
                "people live in",
                "people living in",
                "how populous",
                "how many live in",
            ],
            "Total Census population of a named metropolitan/micropolitan statistical area. A city name resolves to the metro "
            "area that contains it, so the figure describes the whole metro area, not the city limits.",
            columns=("census_msa.name", "census_msa.population"),
            operations=(LOOKUP("census_msa.name, census_msa.population"),),
            grain="MSA",
            entity_types=("MSA",),
            groupings=("census_msa.name",),
            excluded_terms=_HOUSE_WORDS + _TRACT_WORDS + _DENSITY_WORDS,
            requires_entity=["MSA"],
            scope_guard=False,
            derived_support=dict(_METRO_GEOMETRY, measures=["population"]),
        ),
        "census_land_area": _concept(
            "census_land_area",
            ["census_msa", "cbsa_counties", "census_tracts"],
            [
                "land area",
                "land areas",
                "total land area",
                "square miles",
                "square mile",
                "sq mi",
                "sq miles",
                "sq mile",
                "square kilometers",
                "square kilometres",
                "square kilometer",
                "square kilometre",
                "square km",
                "sq km",
                "bigger in area",
                "larger in area",
                "biggest in area",
                "largest in area",
                "smaller in area",
                "smallest in area",
                "area comparison",
                "geographic area",
            ],
            "Land area of a named metropolitan/micropolitan statistical area: the summed areas of the census-tract boundary "
            "polygons of its member counties, in square miles (or square kilometers when asked). It is NOT a stored column; the "
            "application computes it. A city name resolves to the metro area that contains it, so the figure describes the whole "
            "metro area, not the city limits.",
            grain="tract",
            entity_types=("MSA",),
            groupings=("census_msa.name",),
            excluded_terms=_HOUSE_WORDS
            + ("lot", "lots", "square feet", "square foot", "sqft", "sq ft", "acre", "acres"),
            scope_guard=False,
            derived=dict(_METRO_GEOMETRY, measures=["land_area"]),
        ),
        "census_profile": _concept(
            "census_profile",
            ["census_msa", "cbsa_counties", "census_tracts"],
            [
                "census data",
                "census profile",
                "census statistics",
                "census facts",
                "census numbers",
                "census information",
                "quick facts",
                "key facts",
            ],
            "Headline census figures for a named metro area: population, land area and population density.",
            grain="tract",
            entity_types=("MSA",),
            groupings=("census_msa.name",),
            excluded_terms=_HOUSE_WORDS + _TRACT_WORDS,
            requires_entity=["MSA"],
            scope_guard=False,
            derived=dict(_METRO_GEOMETRY, measures=["population", "land_area", "density"]),
        ),
        "msa_counties": _concept(
            "msa_counties",
            ["census_msa", "cbsa_counties"],
            [
                "counties in",
                "counties are in",
                "counties make up",
                "counties does",
                "which counties",
                "member counties",
                "constituent counties",
                "list of counties",
                "county list",
                "counties comprise",
                "counties belong",
            ],
            "The counties that make up a named metropolitan/micropolitan statistical area (CBSA delineation).",
            columns=("cbsa_counties.county_name", "cbsa_counties.state_name"),
            operations=(LOOKUP("cbsa_counties.county_name, cbsa_counties.state_name"),),
            grain="county",
            entity_types=("MSA",),
            groupings=("census_msa.name",),
            excluded_terms=_HOUSE_WORDS + _TRACT_WORDS,
            requires_entity=["MSA"],
            scope_guard=False,
        ),
        "census_unloaded_topics": _concept(
            "census_unloaded_topics",
            [],
            [
                "median household income",
                "household income",
                "median income",
                "per capita income",
                "average income",
                "income level",
                "income levels",
                "income distribution",
                "poverty",
                "poverty rate",
                "unemployment",
                "unemployment rate",
                "median age",
                "average age",
                "age distribution",
                "age groups",
                "age breakdown",
                "demographics",
                "demographic",
                "demographic breakdown",
                "racial makeup",
                "racial composition",
                "ethnic makeup",
                "race and ethnicity",
                "population by race",
                "population by age",
                "foreign born",
                "household size",
                "average household size",
                "number of households",
                "homeownership rate",
                "owner occupied",
                "renter occupied",
                "vacancy rate",
                "housing units",
                "median rent",
                "median gross rent",
                "educational attainment",
                "education level",
                "college educated",
                "population growth",
                "population change",
                "population trend",
                "population over time",
                "population history",
                "growth in population",
                "population decline",
                "population increase",
            ],
            "Census topics that are NOT part of the loaded data: household and per-capita income, poverty, unemployment, age, "
            "race and ethnicity, households and household size, housing units, vacancy and rent, education, and population change "
            "over time. What IS loaded: total population of metropolitan/micropolitan areas and of census tracts from the latest "
            "decennial Census, which counties make up each metro area, and land area and population density derived from tract "
            "boundaries. Never estimate values for the unloaded topics.",
            gap=True,
            scope_guard=False,
        ),
    }
)

# Crime incidents and bike routes were agent-visible, but neither table had a concept and neither city
# column had an entity domain.  A city-scoped question ("How many crime incidents are in Pittsburgh?")
# therefore planned a table with no operation: the deterministic compiler refused it ("plan has no
# operation") and the model's own correct WHERE city = '...' was then rejected as an unplanned filter.
# One concept per table is the whole fix.  Like house_inventory / sold_price these declare no
# entity_types: the planner then resolves the city from the concept's own tables (query_planner's
# preferred_tables branch) instead of pulling every city domain into the plan.
SEMANTIC_GLOSSARY.update(
    {
        "crime_incidents": _concept(
            "crime_incidents",
            ["crime_incidents"],
            ["crime incidents", "crime incident", "reported crimes", "crime reports", "crime records", "crimes"],
            "Standardized crime incidents, one row per incident, each with a severity weight.",
            columns=("crime_incidents.incident_id", "crime_incidents.severity_weight", "crime_incidents.city"),
            operations=(
                COUNT("crime_incidents.incident_id"),
                AVG("crime_incidents.severity_weight"),
                SUM("crime_incidents.severity_weight"),
                # "how many cities have crime incidents" counts DISTINCT cities; this alias is longer than
                # COUNT's bare "how many", so _select_operation prefers it and it compiles to
                # COUNT(DISTINCT crime_incidents.city).
                _op("count", ["how many cities", "number of cities"], "DISTINCT crime_incidents.city"),
            ),
            grain="incident",
            groupings=("crime_incidents.city",),
        ),
        "bike_routes": _concept(
            "bike_routes",
            ["bike_routes"],
            ["bike routes", "bike lanes", "bike trails", "cycling routes"],
            "BikePGH-style bike route line features, one row per route segment.",
            columns=("bike_routes.route_id", "bike_routes.city"),
            operations=(
                # DISTINCT is required after the route-tract bridge: a route can have several bridge
                # rows (several tracts/counties), and COUNT(route_id) would count overlaps, not routes.
                COUNT("DISTINCT bike_routes.route_id"),
                _op("distinct", ["which cities", "cities", "list of cities"], "bike_routes.city"),
            ),
            grain="route",
            entity_types=("county", "MSA", "tract_fips", "zip", "place"),
            groupings=("bike_routes.city",),
        ),
        "zcta_boundary_area": _concept(
            "zcta_boundary_area",
            ["zcta_boundaries"],
            ["ZCTA land area", "ZCTA area", "ZIP code area", "ZIP Code Tabulation Area area"],
            "Land area of Census ZCTA5 boundary polygons in square miles. A ZCTA is a statistical "
            "approximation of a ZIP Code service area, not an exact USPS delivery boundary.",
            columns=("zcta_boundaries.land_area_sq_mi",),
            operations=(
                AVG("zcta_boundaries.land_area_sq_mi"),
                MEDIAN("zcta_boundaries.land_area_sq_mi"),
                SUM("zcta_boundaries.land_area_sq_mi"),
                MIN("zcta_boundaries.land_area_sq_mi"),
                MAX("zcta_boundaries.land_area_sq_mi"),
            ),
            grain="ZCTA",
            entity_types=("zip",),
            groupings=("zcta_boundaries.zcta5",),
            overrides=["census_land_area"],
            default_operation="avg",
        ),
        "place_boundary_area": _concept(
            "place_boundary_area",
            ["place_boundaries"],
            ["place land area", "Census Place area", "city limits area", "municipal land area"],
            "Land area of Census Place boundary polygons (incorporated places and Census designated "
            "places), in square miles. The boundary is the legal/statistical city or town limit, not a ZIP area.",
            columns=("place_boundaries.land_area_sq_mi",),
            operations=(
                AVG("place_boundaries.land_area_sq_mi"),
                MEDIAN("place_boundaries.land_area_sq_mi"),
                SUM("place_boundaries.land_area_sq_mi"),
                MIN("place_boundaries.land_area_sq_mi"),
                MAX("place_boundaries.land_area_sq_mi"),
            ),
            grain="Place",
            entity_types=("place",),
            groupings=("place_boundaries.short_name",),
            overrides=["census_land_area"],
            default_operation="avg",
        ),
    }
)

# ---------------------------------------------------------------------------
# Column metadata: role and unit in ONE vocabulary map, notes per table.
#
# Why an overlay instead of editing every TableMeta above: role and unit are a
# cross-cutting vocabulary (key | label | measure | dimension | date | geo |
# other), and keeping them in one place makes a missing or typo'd argument
# visible at a glance.  The overlay is merged into TABLES immediately below, so
# the seed still hands the store ordinary ColumnNote objects and nothing at
# runtime knows this exists.
#
# ``sync_seed`` copies role/unit into catalog_columns (it previously wrote only
# the note, which is why every built-in column reported an empty role/unit), and
# db/ontology.py projects all three onto the property nodes.
# ---------------------------------------------------------------------------

COLUMN_ROLES: dict[str, tuple[str, str]] = {
    # houses
    "houses.house_id": ("key", ""),
    "houses.address": ("label", ""),
    "houses.city": ("label", ""),
    "houses.state": ("label", ""),
    "houses.zip": ("geo", ""),
    "houses.lat": ("geo", "decimal degrees"),
    "houses.lon": ("geo", "decimal degrees"),
    "houses.status": ("dimension", ""),
    "houses.price": ("measure", "USD"),
    "houses.beds": ("measure", "count"),
    "houses.baths": ("measure", "count"),
    "houses.sqft": ("measure", "sqft"),
    "houses.year_built": ("dimension", "year"),
    "houses.hoa_fee": ("measure", "USD/month"),
    "houses.price_per_sq_ft": ("measure", "USD/sqft"),
    "houses.walk_score": ("measure", "score (0-100)"),
    "houses.bike_score": ("measure", "score (0-100)"),
    "houses.transit_score": ("measure", "score (0-100)"),
    "houses.tract_fips": ("key", ""),
    "houses.msa_code": ("key", ""),
    "houses.nearest_big_city": ("label", ""),
    "houses.crime_city": ("key", ""),
    "houses.source_file": ("other", ""),
    "houses.raw_json": ("other", ""),
    "houses.is_favorite": ("dimension", "boolean"),
    "houses.created_at": ("date", ""),
    # house_snapshots
    "house_snapshots.snapshot_id": ("key", ""),
    "house_snapshots.house_id": ("key", ""),
    "house_snapshots.snapshot_date": ("date", ""),
    "house_snapshots.source_file": ("other", ""),
    "house_snapshots.source_type": ("dimension", ""),
    "house_snapshots.status": ("dimension", ""),
    "house_snapshots.price": ("measure", "USD"),
    "house_snapshots.beds": ("measure", "count"),
    "house_snapshots.baths": ("measure", "count"),
    "house_snapshots.sqft": ("measure", "sqft"),
    "house_snapshots.hoa_fee": ("measure", "USD/month"),
    "house_snapshots.year_built": ("dimension", "year"),
    "house_snapshots.walk_score": ("measure", "score (0-100)"),
    "house_snapshots.bike_score": ("measure", "score (0-100)"),
    "house_snapshots.transit_score": ("measure", "score (0-100)"),
    "house_snapshots.created_at": ("date", ""),
    # house_commute
    "house_commute.house_id": ("key", ""),
    "house_commute.work_key": ("key", ""),
    "house_commute.work_label": ("label", ""),
    "house_commute.drive_min": ("measure", "minutes"),
    "house_commute.drive_miles": ("measure", "miles"),
    "house_commute.bike_min": ("measure", "minutes"),
    "house_commute.bike_miles": ("measure", "miles"),
    "house_commute.walk_min": ("measure", "minutes"),
    "house_commute.walk_miles": ("measure", "miles"),
    "house_commute.transit_min": ("measure", "minutes"),
    "house_commute.transit_transfers": ("measure", "count"),
    "house_commute.straight_line_miles": ("measure", "miles"),
    "house_commute.status": ("dimension", ""),
    "house_commute.source": ("dimension", ""),
    "house_commute.computed_at": ("date", ""),
    # market_heat_index
    "market_heat_index.region_id": ("key", ""),
    "market_heat_index.region_type": ("dimension", ""),
    "market_heat_index.region_name": ("label", ""),
    "market_heat_index.size_rank": ("measure", "rank (0 = largest)"),
    "market_heat_index.state_name": ("label", ""),
    "market_heat_index.state": ("label", ""),
    "market_heat_index.city": ("label", ""),
    "market_heat_index.metro": ("label", ""),
    "market_heat_index.county_name": ("label", ""),
    "market_heat_index.msa_code": ("key", ""),
    "market_heat_index.date": ("date", ""),
    "market_heat_index.heat_index": ("measure", "index (~0-100+)"),
    "market_heat_index.source_file": ("other", ""),
    # zhvi
    "zhvi.region_id": ("key", ""),
    "zhvi.region_type": ("dimension", ""),
    "zhvi.region_name": ("label", ""),
    "zhvi.size_rank": ("measure", "rank (0 = largest)"),
    "zhvi.state_name": ("label", ""),
    "zhvi.state": ("label", ""),
    "zhvi.city": ("label", ""),
    "zhvi.metro": ("label", ""),
    "zhvi.county_name": ("label", ""),
    "zhvi.msa_code": ("key", ""),
    "zhvi.date": ("date", ""),
    "zhvi.home_value": ("measure", "USD"),
    "zhvi.source_file": ("other", ""),
    # nri_tracts
    "nri_tracts.tract_fips": ("key", ""),
    "nri_tracts.county_fips": ("key", ""),
    "nri_tracts.state_fips": ("key", ""),
    "nri_tracts.state_name": ("label", ""),
    "nri_tracts.county_name": ("label", ""),
    "nri_tracts.nri_id": ("key", ""),
    "nri_tracts.risk_score": ("measure", "percentile (0-100)"),
    "nri_tracts.risk_ratng": ("dimension", ""),
    "nri_tracts.risk_npctl": ("measure", "percentile (0-100)"),
    "nri_tracts.eal_score": ("measure", "percentile (0-100)"),
    "nri_tracts.eal_ratng": ("dimension", ""),
    "nri_tracts.eal_valt": ("measure", "USD/year"),
    "nri_tracts.sovi_score": ("measure", "percentile (0-100)"),
    "nri_tracts.sovi_ratng": ("dimension", ""),
    "nri_tracts.resl_score": ("measure", "percentile (0-100)"),
    "nri_tracts.resl_ratng": ("dimension", ""),
    "nri_tracts.avln_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.cfld_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.cwav_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.drgt_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.erqk_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.hail_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.hwav_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.hrcn_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.istm_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.lnds_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.ltng_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.rfld_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.swnd_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.trnd_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.tsun_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.vlcn_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.wfir_risks": ("measure", "percentile (0-100)"),
    "nri_tracts.wntw_risks": ("measure", "percentile (0-100)"),
    # sold_homes
    "sold_homes.sale_id": ("key", ""),
    "sold_homes.source_county": ("label", ""),
    "sold_homes.source_file": ("other", ""),
    "sold_homes.parid": ("key", ""),
    "sold_homes.address": ("label", ""),
    "sold_homes.city": ("label", ""),
    "sold_homes.state": ("label", ""),
    "sold_homes.zip": ("geo", ""),
    "sold_homes.full_address": ("label", ""),
    "sold_homes.lat": ("geo", "decimal degrees"),
    "sold_homes.lon": ("geo", "decimal degrees"),
    "sold_homes.geocode_status": ("dimension", ""),
    "sold_homes.geocode_source": ("dimension", ""),
    "sold_homes.geocode_accuracy": ("dimension", ""),
    "sold_homes.sold_price": ("measure", "USD"),
    "sold_homes.sold_date": ("date", ""),
    "sold_homes.record_date": ("date", ""),
    "sold_homes.list_price": ("measure", "USD"),
    "sold_homes.sqft": ("measure", "sqft"),
    "sold_homes.beds": ("measure", "count"),
    "sold_homes.baths": ("measure", "count"),
    "sold_homes.year_built": ("dimension", "year"),
    "sold_homes.sale_code": ("dimension", ""),
    "sold_homes.sale_desc": ("label", ""),
    "sold_homes.instr_type": ("dimension", ""),
    "sold_homes.instr_type_desc": ("label", ""),
    "sold_homes.deed_book": ("key", ""),
    "sold_homes.deed_page": ("key", ""),
    "sold_homes.muni_code": ("key", ""),
    "sold_homes.muni_desc": ("label", ""),
    "sold_homes.school_code": ("key", ""),
    "sold_homes.school_desc": ("label", ""),
    "sold_homes.is_arms_length": ("dimension", "boolean"),
    "sold_homes.arms_length_flag": ("dimension", ""),
    "sold_homes.tract_fips": ("key", ""),
    "sold_homes.county_fips": ("key", ""),
    # transit_agencies
    "transit_agencies.ntd_id": ("key", ""),
    "transit_agencies.legacy_ntd_id": ("key", ""),
    "transit_agencies.agency": ("label", ""),
    "transit_agencies.mode": ("dimension", ""),
    "transit_agencies.tos": ("dimension", ""),
    "transit_agencies.three_mode": ("dimension", ""),
    "transit_agencies.mode_status": ("dimension", ""),
    "transit_agencies.reporter_type": ("dimension", ""),
    "transit_agencies.organization_type": ("dimension", ""),
    "transit_agencies.hq_city": ("label", ""),
    "transit_agencies.hq_state": ("label", ""),
    "transit_agencies.uace_cd": ("key", ""),
    "transit_agencies.uza_name": ("label", ""),
    "transit_agencies.uza_sq_miles": ("measure", "sq miles"),
    "transit_agencies.uza_population": ("measure", "people"),
    "transit_agencies.service_area_population": ("measure", "people"),
    "transit_agencies.service_area_sq_miles": ("measure", "sq miles"),
    "transit_agencies.operating_expenses": ("measure", "USD"),
    "transit_agencies.fare_revenues": ("measure", "USD"),
    "transit_agencies.avg_cost_per_trip": ("measure", "USD/trip"),
    "transit_agencies.avg_fares_per_trip": ("measure", "USD/trip"),
    "transit_agencies.msa_code": ("key", ""),
    # transit_ridership
    "transit_ridership.ntd_id": ("key", ""),
    "transit_ridership.agency": ("label", ""),
    "transit_ridership.mode": ("dimension", ""),
    "transit_ridership.tos": ("dimension", ""),
    "transit_ridership.msa_code": ("key", ""),
    "transit_ridership.date": ("date", ""),
    "transit_ridership.year": ("dimension", "year"),
    "transit_ridership.month": ("dimension", "month"),
    "transit_ridership.upt": ("measure", "trips"),
    # transit_safety
    "transit_safety.year": ("dimension", "year"),
    "transit_safety.ntd_id": ("key", ""),
    "transit_safety.agency": ("label", ""),
    "transit_safety.mode": ("dimension", ""),
    "transit_safety.tos": ("dimension", ""),
    "transit_safety.city": ("label", ""),
    "transit_safety.state": ("label", ""),
    "transit_safety.uace_cd": ("key", ""),
    "transit_safety.uza_name": ("label", ""),
    "transit_safety.reporter_type": ("dimension", ""),
    "transit_safety.msa_code": ("key", ""),
    "transit_safety.event_total": ("measure", "count"),
    "transit_safety.collision_total": ("measure", "count"),
    "transit_safety.derailment_total": ("measure", "count"),
    "transit_safety.fire_total": ("measure", "count"),
    "transit_safety.security_total": ("measure", "count"),
    "transit_safety.transit_worker_assault_events": ("measure", "count"),
    "transit_safety.total_fatalities": ("measure", "count"),
    "transit_safety.fatality_passenger": ("measure", "count"),
    "transit_safety.fatality_employee": ("measure", "count"),
    "transit_safety.fatality_other": ("measure", "count"),
    "transit_safety.total_injuries": ("measure", "count"),
    "transit_safety.injury_passenger": ("measure", "count"),
    "transit_safety.injury_employee": ("measure", "count"),
    "transit_safety.injury_other": ("measure", "count"),
    "transit_safety.serious_injuries": ("measure", "count"),
    "transit_safety.upt": ("measure", "trips"),
    "transit_safety.vrm": ("measure", "miles"),
    "transit_safety.vrh": ("measure", "hours"),
    "transit_safety.voms": ("measure", "vehicles"),
    # transit_routes
    "transit_routes.route_uid": ("key", ""),
    "transit_routes.route_id": ("key", ""),
    "transit_routes.ntd_id": ("key", ""),
    "transit_routes.feed_id": ("key", ""),
    "transit_routes.shape_id": ("key", ""),
    "transit_routes.agency_id": ("key", ""),
    "transit_routes.route_short_name": ("label", ""),
    "transit_routes.route_long_name": ("label", ""),
    "transit_routes.route_desc": ("other", ""),
    "transit_routes.route_type": ("dimension", "GTFS code"),
    "transit_routes.route_type_name": ("dimension", ""),
    "transit_routes.route_url": ("other", ""),
    "transit_routes.route_color": ("other", "hex color"),
    "transit_routes.route_text_color": ("other", "hex color"),
    "transit_routes.download_date": ("date", ""),
    "transit_routes.min_lon": ("geo", "decimal degrees"),
    "transit_routes.min_lat": ("geo", "decimal degrees"),
    "transit_routes.max_lon": ("geo", "decimal degrees"),
    "transit_routes.max_lat": ("geo", "decimal degrees"),
    "transit_routes.geometry_json": ("other", ""),
    "transit_routes.properties_json": ("other", ""),
    # crime_incidents
    "crime_incidents.incident_id": ("key", ""),
    "crime_incidents.city": ("label", ""),
    "crime_incidents.source_file": ("other", ""),
    "crime_incidents.occurred_at": ("date", ""),
    "crime_incidents.year": ("dimension", "year"),
    "crime_incidents.month": ("dimension", "month"),
    "crime_incidents.year_month": ("dimension", "YYYY-MM"),
    "crime_incidents.lat": ("geo", "decimal degrees"),
    "crime_incidents.lon": ("geo", "decimal degrees"),
    "crime_incidents.category": ("dimension", ""),
    "crime_incidents.category_label": ("label", ""),
    "crime_incidents.severity_weight": ("measure", "weight (1-10)"),
    "crime_incidents.raw_type": ("label", ""),
    "crime_incidents.location_text": ("label", ""),
    # bike_routes
    "bike_routes.route_id": ("key", ""),
    "bike_routes.city": ("label", ""),
    "bike_routes.layer_type": ("dimension", ""),
    "bike_routes.layer_label": ("label", ""),
    "bike_routes.color": ("other", ""),
    "bike_routes.source_file": ("other", ""),
    "bike_routes.min_lon": ("geo", "decimal degrees"),
    "bike_routes.min_lat": ("geo", "decimal degrees"),
    "bike_routes.max_lon": ("geo", "decimal degrees"),
    "bike_routes.max_lat": ("geo", "decimal degrees"),
    "bike_routes.geometry_json": ("other", ""),
    "bike_routes.properties_json": ("other", ""),
    # bike_route_tracts
    "bike_route_tracts.route_id": ("key", ""),
    "bike_route_tracts.tract_fips": ("key", ""),
    "bike_route_tracts.overlap_m": ("measure", "meters"),
    # zcta_boundaries
    "zcta_boundaries.zcta5": ("key", ""),
    "zcta_boundaries.geo_id": ("key", ""),
    "zcta_boundaries.classfp": ("dimension", ""),
    "zcta_boundaries.mtfcc": ("dimension", ""),
    "zcta_boundaries.funcstat": ("dimension", ""),
    "zcta_boundaries.aland": ("measure", "square metres"),
    "zcta_boundaries.awater": ("measure", "square metres"),
    "zcta_boundaries.land_area_sq_mi": ("measure", "sq miles"),
    "zcta_boundaries.water_area_sq_mi": ("measure", "sq miles"),
    "zcta_boundaries.lat": ("geo", "decimal degrees"),
    "zcta_boundaries.lon": ("geo", "decimal degrees"),
    "zcta_boundaries.min_lon": ("geo", "decimal degrees"),
    "zcta_boundaries.min_lat": ("geo", "decimal degrees"),
    "zcta_boundaries.max_lon": ("geo", "decimal degrees"),
    "zcta_boundaries.max_lat": ("geo", "decimal degrees"),
    "zcta_boundaries.geometry_json": ("other", "GeoJSON"),
    "zcta_boundaries.properties_json": ("other", "JSON"),
    "zcta_boundaries.source_file": ("other", ""),
    # place_boundaries
    "place_boundaries.place_geoid": ("key", ""),
    "place_boundaries.place_fips": ("key", ""),
    "place_boundaries.state_fips": ("key", ""),
    "place_boundaries.name": ("label", ""),
    "place_boundaries.short_name": ("label", ""),
    "place_boundaries.namelsad": ("label", ""),
    "place_boundaries.lsad": ("dimension", ""),
    "place_boundaries.classfp": ("dimension", ""),
    "place_boundaries.funcstat": ("dimension", ""),
    "place_boundaries.aland": ("measure", "square metres"),
    "place_boundaries.awater": ("measure", "square metres"),
    "place_boundaries.land_area_sq_mi": ("measure", "sq miles"),
    "place_boundaries.water_area_sq_mi": ("measure", "sq miles"),
    "place_boundaries.lat": ("geo", "decimal degrees"),
    "place_boundaries.lon": ("geo", "decimal degrees"),
    "place_boundaries.min_lon": ("geo", "decimal degrees"),
    "place_boundaries.min_lat": ("geo", "decimal degrees"),
    "place_boundaries.max_lon": ("geo", "decimal degrees"),
    "place_boundaries.max_lat": ("geo", "decimal degrees"),
    "place_boundaries.geometry_json": ("other", "GeoJSON"),
    "place_boundaries.properties_json": ("other", "JSON"),
    "place_boundaries.source_file": ("other", ""),
    # bike_route_zctas
    "bike_route_zctas.route_id": ("key", ""),
    "bike_route_zctas.zcta5": ("key", ""),
    "bike_route_zctas.overlap_m": ("measure", "meters"),
    # bike_route_places
    "bike_route_places.route_id": ("key", ""),
    "bike_route_places.place_geoid": ("key", ""),
    "bike_route_places.overlap_m": ("measure", "meters"),
    # transit_route_zctas
    "transit_route_zctas.route_uid": ("key", ""),
    "transit_route_zctas.zcta5": ("key", ""),
    "transit_route_zctas.overlap_m": ("measure", "meters"),
    "transit_route_zctas.route_fraction": ("measure", "fraction of route"),
    # transit_route_places
    "transit_route_places.route_uid": ("key", ""),
    "transit_route_places.place_geoid": ("key", ""),
    "transit_route_places.overlap_m": ("measure", "meters"),
    "transit_route_places.route_fraction": ("measure", "fraction of route"),
    # cbsa_counties
    "cbsa_counties.cbsa_code": ("key", ""),
    "cbsa_counties.cbsa_title": ("label", ""),
    "cbsa_counties.msa_type": ("dimension", ""),
    "cbsa_counties.state_fips": ("key", ""),
    "cbsa_counties.county_fips": ("key", ""),
    "cbsa_counties.county_name": ("label", ""),
    "cbsa_counties.state_name": ("label", ""),
    # census_msa / census_tracts
    "census_msa.msa_code": ("key", ""),
    "census_msa.name": ("label", ""),
    "census_msa.geo_id": ("key", ""),
    "census_msa.population": ("measure", "people"),
    "census_tracts.tract_fips": ("key", ""),
    "census_tracts.geo_id": ("key", ""),
    "census_tracts.name": ("label", ""),
    "census_tracts.population": ("measure", "people"),
    # geocode_cache
    "geocode_cache.address_key": ("key", ""),
    "geocode_cache.full_address": ("label", ""),
    "geocode_cache.lat": ("geo", "decimal degrees"),
    "geocode_cache.lon": ("geo", "decimal degrees"),
    "geocode_cache.tract_fips": ("key", ""),
    "geocode_cache.geocode_source": ("dimension", ""),
    "geocode_cache.geocode_accuracy": ("dimension", ""),
    "geocode_cache.geocoded_at": ("date", ""),
    # data_source_log
    "data_source_log.source_key": ("key", ""),
    "data_source_log.display_name": ("label", ""),
    "data_source_log.last_loaded_at": ("date", ""),
    "data_source_log.row_count": ("measure", "count"),
    "data_source_log.source_files": ("other", "JSON list"),
    "data_source_log.message": ("other", ""),
}

# Notes for columns the seed previously left undocumented.  Semantics are taken
# from the loader that writes the column, the source's own dictionary (FEMA NRI
# v1.20, FTA NTD glossary, GTFS reference, WPRDC Allegheny sales, Zillow
# Research), or the app table's DDL comment - never guessed from the name.
COLUMN_NOTES: dict[str, dict[str, str]] = {
    "houses": {
        "house_id": "Stable house identifier: MD5 of address|city|zip, so a house keeps its id across refreshes and re-uploads.",
        "address": "Street address as exported by Redfin, without city/state/zip.",
        "zip": "ZIP code as exported; normalized to 5 digits on load (services/zillow_sources.py::normalize_zip5), so it equality-joins zhvi zip rows.",
        "lat": "Latitude from the Redfin export; NULL when the export omitted coordinates.",
        "lon": "Longitude from the Redfin export; NULL when the export omitted coordinates.",
        "beds": "Bedroom count as listed. Fractional values occur when a source reports a range midpoint.",
        "baths": "Bathroom count as listed; fractional values encode a half bath.",
        "sqft": "Interior square footage as listed, not measured.",
        "year_built": "Year the structure was built, as listed.",
        "hoa_fee": "Monthly HOA fee as listed; NULL means the export did not state one (no HOA and an unknown HOA are indistinguishable here).",
        "price_per_sq_ft": "Price divided by square footage; recomputed on load when the export omits it, NULL when sqft is missing.",
        "nearest_big_city": "Nearest large city label, either supplied in the Redfin export or inferred for a suburb-only listing.",
        "crime_city": "Normalized key into crime_incidents.city (load_redfin). Set explicitly in the export when one city's crime data should apply to a house in another jurisdiction.",
        "source_file": "Redfin export file this row came from; several exports may contribute to the same house.",
        "raw_json": "Every Redfin field not mapped to a column, as JSON. Hidden from the agents.",
        "created_at": "When this house row was first inserted by a load.",
    },
    "house_snapshots": {
        "snapshot_id": "Hash of house_id + source + status + price, so re-loading the same export cannot duplicate a snapshot.",
        "source_file": "Export file the snapshot was taken from.",
        "status": "Listing or sale status at snapshot time (e.g. Active, Pending, Sold).",
        "beds": "Bedroom count at snapshot time.",
        "baths": "Bathroom count at snapshot time.",
        "sqft": "Interior square footage at snapshot time.",
        "hoa_fee": "Monthly HOA fee at snapshot time.",
        "year_built": "Year built at snapshot time.",
        "walk_score": "Walk Score at snapshot time (0-100).",
        "bike_score": "Bike Score at snapshot time (0-100).",
        "transit_score": "Transit Score at snapshot time (0-100).",
        "created_at": "When the snapshot row was written.",
    },
    "house_commute": {
        "house_id": "House this commute row belongs to.",
        "work_key": "Normalized destination key (the saved work address, hashed/normalized) so re-geocoding the same place reuses its row.",
        "work_label": "Human-readable destination label shown to the user.",
        "drive_min": "Free-flow drive time from the routing service, multiplied by commute_drive_factor (1.0 = free flow).",
        "drive_miles": "Drive distance reported by the routing service.",
        "bike_min": "Bike time from the bike router; NULL when the origin or destination could not be snapped to the network.",
        "bike_miles": "Bike distance reported by the bike router.",
        "walk_min": "Walk time from the foot router.",
        "walk_miles": "Walk distance reported by the foot router.",
        "transit_min": "Door-to-door transit time from OpenTripPlanner; only populated when OTP_BASE_URL is configured.",
        "transit_transfers": "Number of transfers on the chosen transit itinerary.",
        "straight_line_miles": "Great-circle distance between origin and destination, the fallback when a router is unavailable.",
        "status": "Outcome of the last commute computation (e.g. ok, partial, failed), so a failed mode is distinguishable from zero minutes.",
        "source": "Which router(s) produced these values.",
        "computed_at": "When the commute row was last computed.",
    },
    "market_heat_index": {
        "size_rank": "Zillow's size/popularity rank for the region (0 = largest); use it to prefer big metros when several regions match.",
        "state_name": "State name for state/county/city/zip rows; NULL for country rows.",
        "state": "Two-letter state abbreviation; NULL for country rows.",
        "city": "City name for city-level rows; NULL at other geography levels.",
        "metro": "Containing metro area name; populated for county/city/zip/neighborhood rows.",
        "county_name": "County name for county rows; NULL elsewhere.",
        "date": "Observation month (first of month).",
        "source_file": "Zillow CSV this row came from.",
    },
    "zhvi": {
        "size_rank": "Zillow's size/popularity rank for the region (0 = largest); use it to prefer big metros when several regions match.",
        "state_name": "State name for the region; NULL for country rows.",
        "state": "Two-letter state abbreviation; NULL for country rows.",
        "city": "City name for city-level rows; NULL at other geography levels.",
        "county_name": "County name for county rows; NULL elsewhere.",
        "date": "Observation month (first of month) of the ZHVI value.",
        "source_file": "Zillow CSV this row came from.",
    },
    "nri_tracts": {
        "state_fips": "2-digit zero-padded state FIPS of the tract.",
        "state_name": "State name as published with the NRI record.",
        "county_name": "County name as published with the NRI record.",
        "nri_id": "FEMA's own National Risk Index identifier for this tract (NRI_ID).",
        "risk_ratng": "FEMA's composite Risk Index rating band (e.g. 'Relatively Low', 'Very High'), derived from the score's percentile.",
        "risk_npctl": "State percentile of the NRI Risk Index (RISK_SPCTL in the 2023+ shapefile; stored under the older RISK_NPCTL name).",
        "eal_score": "Expected Annual Loss score: national percentile of the tract's EAL value (0-100).",
        "eal_ratng": "FEMA's Expected Annual Loss rating band.",
        "eal_valt": "Expected Annual Loss, total: the average dollar loss per year from natural hazards across buildings, population and agriculture.",
        "sovi_score": "Social Vulnerability score: national percentile of the tract's SOVI value (0-100).",
        "sovi_ratng": "FEMA's Social Vulnerability rating band.",
        "resl_score": "Community Resilience score: national percentile of the tract's RESL value (0-100).",
        "resl_ratng": "FEMA's Community Resilience rating band.",
        "avln_risks": "Hazard-specific Risk Index score for Avalanche: national percentile (0-100). NULL/'No Rating' where the hazard does not apply to the tract.",
        "cfld_risks": "Hazard-specific Risk Index score for Coastal Flooding: national percentile (0-100). NULL/'No Rating' where the hazard does not apply.",
        "cwav_risks": "Hazard-specific Risk Index score for Cold Wave: national percentile (0-100).",
        "drgt_risks": "Hazard-specific Risk Index score for Drought: national percentile (0-100).",
        "erqk_risks": "Hazard-specific Risk Index score for Earthquake: national percentile (0-100).",
        "hail_risks": "Hazard-specific Risk Index score for Hail: national percentile (0-100).",
        "hwav_risks": "Hazard-specific Risk Index score for Heat Wave: national percentile (0-100).",
        "istm_risks": "Hazard-specific Risk Index score for Ice Storm: national percentile (0-100).",
        "lnds_risks": "Hazard-specific Risk Index score for Landslide: national percentile (0-100).",
        "ltng_risks": "Hazard-specific Risk Index score for Lightning: national percentile (0-100).",
        "swnd_risks": "Hazard-specific Risk Index score for Strong Wind: national percentile (0-100).",
        "trnd_risks": "Hazard-specific Risk Index score for Tornado: national percentile (0-100).",
        "tsun_risks": "Hazard-specific Risk Index score for Tsunami: national percentile (0-100). NULL where inland.",
        "vlcn_risks": "Hazard-specific Risk Index score for Volcanic Activity: national percentile (0-100).",
        "wntw_risks": "Hazard-specific Risk Index score for Winter Weather: national percentile (0-100).",
    },
    "sold_homes": {
        "sale_id": "Stable sale identifier: hash of parid+sold_date, or address+sold_date when no parcel id is present.",
        "source_county": "County this export belongs to, e.g. 'Allegheny, PA'; other counties use a reduced generic parser.",
        "source_file": "Export file the sale came from.",
        "parid": "County assessor parcel identifier (PARID); the parcel key, not the sale key.",
        "address": "Street portion of the property address only (no city/state/zip).",
        "zip": "5-digit ZIP of the property, normalized on load.",
        "full_address": "Complete address string used for geocoding; lat/lon are NULL until a geocode succeeds.",
        "lat": "Latitude from the geocoder; NULL until geocoded.",
        "lon": "Longitude from the geocoder; NULL until geocoded.",
        "geocode_source": "Which geocoder produced lat/lon: census_batch, census_single, nominatim, or manual.",
        "geocode_accuracy": "Geocoder's own accuracy label: Exact, Non_Exact, No_Match, or a Nominatim location type.",
        "sold_date": "Date of sale as recorded by the county (may differ from the deed recording date).",
        "record_date": "Date the deed was recorded, which can lag the sale by weeks or months.",
        "list_price": "Asking price when a listing record was cross-referenced; NULL for county-only data, which carries no listing history.",
        "sqft": "Interior square footage when cross-referenced; NULL for county-only records.",
        "beds": "Bedroom count when cross-referenced; NULL for county-only records.",
        "baths": "Bathroom count when cross-referenced; NULL for county-only records.",
        "year_built": "Year built when cross-referenced; NULL for county-only records.",
        "sale_code": "County sales-validation code (SALECODE). Codes mark sales that are not valid market evidence (e.g. 'H' = one deed covering several parcels).",
        "sale_desc": "Human-readable meaning of sale_code (SALEDESC).",
        "instr_type": "Recording instrument code (INSTRTYP), e.g. DE for deed, CO for corrective instrument.",
        "instr_type_desc": "Human-readable instrument type (INSTRTYPDESC).",
        "deed_book": "Deed book number; deed_book + deed_page identifies the recorded instrument.",
        "deed_page": "Deed page number within the book.",
        "muni_code": "Municipality code (MUNICODE) of the parcel.",
        "muni_desc": "Municipality name (MUNIDESC).",
        "school_code": "School district code (SCHOOLCODE) of the parcel.",
        "school_desc": "School district name (SCHOOLDESC).",
        "arms_length_flag": "Why a sale is not arm's length (the matched code and its reason); NULL when it is a qualifying market sale.",
        "county_fips": "5-digit state+county FIPS of the parcel.",
    },
    "transit_agencies": {
        "legacy_ntd_id": "The agency's previous NTD ID, kept when FTA renumbers an agency so history can still be matched.",
        "three_mode": "NTD '3 Mode' grouping (e.g. bus, rail, other), a coarser roll-up than mode.",
        "mode_status": "NTD mode/type-of-service status (active or inactive) as of the report.",
        "reporter_type": "NTD reporter category: Full, Rural, Reduced Asset, Small Systems, Building or Separate Service reporter.",
        "organization_type": "The agency's legal entity type (e.g. city government, transit authority, private operator).",
        "uace_cd": "Census urbanized area code (UACE) of the agency's primary UZA; stable across census years.",
        "uza_sq_miles": "Land area of the agency's primary urbanized area in square miles.",
        "service_area_population": "Population of the agency's service area, as reported to the NTD.",
        "service_area_sq_miles": "Land area of the agency's service area in square miles.",
    },
    "transit_routes": {
        "feed_id": "Identifier of the GTFS feed these routes were extracted from.",
        "shape_id": "GTFS shape identifier for the route's path geometry (shapes.txt).",
        "agency_id": "GTFS agency identifier the route belongs to (routes.txt).",
        "route_desc": "GTFS route description, supplementary to the short/long name; NULL when the feed omits it.",
        "route_type": "GTFS numeric route type: 0 tram/light rail, 1 subway, 2 rail, 3 bus, 4 ferry, 5 cable tram, 6 aerial lift, 7 funicular, 11 trolleybus, 12 monorail.",
        "route_url": "GTFS route_url: a web page about this particular route, when the feed supplies one.",
        "route_text_color": "GTFS route_text_color: legible text color (hex) to draw over route_color; defaults to black.",
        "download_date": "Date the GTFS feed was downloaded, stored as text exactly as the feed declared it.",
        "min_lon": "Western edge of the route geometry's bounding box.",
        "min_lat": "Southern edge of the route geometry's bounding box.",
        "max_lon": "Eastern edge of the route geometry's bounding box.",
        "max_lat": "Northern edge of the route geometry's bounding box.",
        "geometry_json": "Route path as a GeoJSON LineString (from the shape or the feed's own geometry).",
        "properties_json": "Remaining GTFS route attributes as JSON, so nothing in the feed is lost.",
    },
    "transit_safety": {
        "uace_cd": "Census urbanized area code (UACE) of the agency's primary UZA.",
        "reporter_type": "NTD reporter category of the agency for that year.",
        "fatality_passenger": "Fatalities among passengers in reported safety events.",
        "fatality_employee": "Fatalities among transit employees in reported safety events.",
        "fatality_other": "Fatalities among other people (e.g. pedestrians, cyclists) in reported safety events.",
        "injury_passenger": "Injuries to passengers in reported safety events.",
        "injury_employee": "Injuries to transit employees in reported safety events.",
        "injury_other": "Injuries to other people (e.g. pedestrians, cyclists) in reported safety events.",
        "upt": "Unlinked passenger trips: passengers are counted at every boarding, so a transfer counts twice.",
        "vrm": "Vehicle revenue miles: miles vehicles travel in revenue service, including layover/recovery; excludes deadheading and training.",
        "vrh": "Vehicle revenue hours: hours vehicles are in revenue service, including layover/recovery; excludes deadheading and training.",
        "voms": "Vehicles operated in maximum service: revenue vehicles needed to meet the annual peak service requirement, counted at the busiest day of the peak season.",
    },
    "crime_incidents": {
        "incident_id": "Stable incident id: the source city's own identifier when it has one, else a file+row-position hash generated at load.",
        "city": "City the incident came from; one folder per city under data/crime/.",
        "source_file": "Export file the incident was read from.",
        "occurred_at": "Timestamp of the offence as parsed by the city's reader; NULL when the source only gave a date or an unparseable value.",
        "year": "Calendar year of occurred_at, duplicated as a column so grouping does not need a date function.",
        "month": "Calendar month (1-12) of occurred_at.",
        "year_month": "YYYY-MM label of occurred_at, for month-over-month grouping.",
        "lat": "Latitude of the incident; rows outside the city's bounding box or with zero coordinates are dropped at load.",
        "lon": "Longitude of the incident.",
        "category": "Standardized taxonomy key assigned by services/crime_taxonomy.py from the raw offence text (e.g. violent_assault, property_theft).",
        "category_label": "Human-readable label for category.",
        "severity_weight": "Severity weight of category on a 1-10 scale, used to weight incidents so five car break-ins do not outweigh one shooting. A judgment call, not a legal classification.",
        "raw_type": "The offence text exactly as the source city published it, before classification.",
        "location_text": "Free-text location (block, street or address) as published; NULL when the source omits it.",
    },
    "bike_routes": {
        "route_id": "Stable feature id: MD5 of city + layer_type + file + row position.",
        "city": "City the bike network belongs to.",
        "layer_type": "Stable layer key derived from the source folder (bike_lanes, protected_bike_lanes, sharrows, trails, ...).",
        "layer_label": "Display name of the layer, matching the source's folder name.",
        "color": "Layer color preserved from the original BikePGH visualization so the map matches the published style.",
        "source_file": "Shapefile the feature came from.",
        "min_lon": "Western edge of the feature's bounding box.",
        "min_lat": "Southern edge of the feature's bounding box.",
        "max_lon": "Eastern edge of the feature's bounding box.",
        "max_lat": "Northern edge of the feature's bounding box.",
        "geometry_json": "Feature geometry as GeoJSON (stored as text), so viewport queries need no shapefile at runtime.",
        "properties_json": "All remaining shapefile attributes as JSON.",
    },
    "bike_route_tracts": {
        "route_id": "Route whose line intersects the tract.",
        "tract_fips": "11-digit Census tract FIPS; county is LEFT(tract_fips, 5), never a column on bike_routes.",
        "overlap_m": "Length of the route line inside the tract in meters; a route may have several rows.",
    },
    "bike_route_zctas": {
        "route_id": "Route whose line intersects the ZCTA.",
        "zcta5": "Census ZCTA5 boundary code; joins zcta_boundaries.zcta5.",
        "overlap_m": "Length of the route line inside the ZCTA in meters; a route may have several rows.",
    },
    "bike_route_places": {
        "route_id": "Route whose line intersects the Place.",
        "place_geoid": "Census Place GEOID; joins place_boundaries.place_geoid.",
        "overlap_m": "Length of the route line inside the Place in meters; a route may have several rows.",
    },
    "zcta_boundaries": {
        "zcta5": "5-digit Census ZCTA code. A ZCTA approximates a USPS ZIP service area; it is not the ZIP's delivery boundary and is not a ZIP+4 range.",
        "classfp": "TIGER CLASSFP code for the ZCTA (B5 = 5-digit ZCTA).",
        "mtfcc": "TIGER MTFCC feature class (G6350 = statistical area).",
        "funcstat": "TIGER functional status; ZCTAs are statistical (S).",
        "aland": "Land area from TIGER ALAND20 in square metres; NULL only when the source omitted it.",
        "awater": "Water area from TIGER AWATER20 in square metres.",
        "land_area_sq_mi": "Total land area: ALAND20 divided by 2,589,988.110336.",
        "water_area_sq_mi": "AWATER20 divided by 2,589,988.110336.",
        "lat": "TIGER INTPTLAT20 representative point, or a geometry representative point when that field is absent. Approximate for polygons.",
        "lon": "TIGER INTPTLON20 representative point, or a geometry representative point when that field is absent.",
        "min_lon": "Western edge of the ZCTA's EPSG:4326 bounding box; the map layer's viewport filter uses these bbox columns.",
        "min_lat": "Southern edge of the ZCTA's EPSG:4326 bounding box.",
        "max_lon": "Eastern edge of the ZCTA's EPSG:4326 bounding box.",
        "max_lat": "Northern edge of the ZCTA's EPSG:4326 bounding box.",
        "geometry_json": "ZCTA polygon as GeoJSON text (Polygon/MultiPolygon), reprojected to EPSG:4326.",
        "properties_json": "Every original TIGER attribute, preserved as JSON so nothing is lost.",
        "source_file": "TIGER .shp or .zip under data/tiger/ that contributed this row; later duplicate ZCTA files win.",
    },
    "place_boundaries": {
        "place_geoid": "7-digit state FIPS + 5-digit place FIPS (Census GEOID).",
        "place_fips": "Census PLACEFP: 5-digit place code unique only within its state.",
        "state_fips": "2-digit zero-padded state FIPS from Census STATEFP.",
        "name": "Census NAME as published (e.g. 'Pittsburgh' or, in some vintages, 'Pittsburgh city'); NAMELSAD carries the full legal label.",
        "short_name": "NAME with a trailing city/town/village/borough/township/municipality/CDP suffix removed when present. A display convenience; name remains authoritative.",
        "namelsad": "Census NAMELSAD, the name plus legal/statistical area description.",
        "classfp": "Census CLASSFP classification; NULL for rows from the national cartographic file, which omits it.",
        "funcstat": "Census functional status; NULL for rows from the national cartographic file, which omits it.",
        "land_area_sq_mi": "Total land area: ALAND divided by 2,589,988.110336.",
        "water_area_sq_mi": "AWATER divided by 2,589,988.110336.",
        "lat": "Census INTPTLAT representative point, or a geometry representative point when that field is absent (the national cartographic file omits it). Approximate for polygons.",
        "lon": "Census INTPTLON representative point, or a geometry representative point when that field is absent (the national cartographic file omits it).",
        "min_lon": "Western edge of the Place's EPSG:4326 bounding box; the map layer's viewport filter uses these bbox columns.",
        "min_lat": "Southern edge of the Place's EPSG:4326 bounding box.",
        "max_lon": "Eastern edge of the Place's EPSG:4326 bounding box.",
        "max_lat": "Northern edge of the Place's EPSG:4326 bounding box.",
        "geometry_json": "Place boundary as GeoJSON text (Polygon/MultiPolygon), reprojected to EPSG:4326. This is the legal/statistical municipal boundary, not a ZIP area; the national 1:500,000 cartographic file is generalized.",
        "properties_json": "Every original TIGER attribute, preserved as JSON so nothing is lost.",
        "source_file": "Census .shp or .zip under data/tiger/ or a matching data/ folder that contributed this row; multiple files are merged, and duplicate GEOIDs keep the newest vintage (TIGER/Line over cartographic on a tie).",
    },
    "cbsa_counties": {
        "cbsa_title": "Full CBSA title as published (e.g. 'Pittsburgh, PA Metropolitan Statistical Area').",
        "msa_type": "Metropolitan or Micropolitan statistical area, as the delineation file declares.",
        "county_name": "County name as published in the delineation file.",
        "state_name": "State name of the county.",
    },
    "census_msa": {
        "geo_id": "Census GEO_ID of the metro area, e.g. 310M300US17460; the API's own identifier, used to trace the row back to its source table.",
    },
    "census_tracts": {
        "geo_id": "Census GEO_ID of the tract: '1400000US' followed by the 11-digit tract FIPS.",
        "name": "Census display name of the tract (e.g. 'Census Tract 101.02, Allegheny County, PA').",
    },
    "geocode_cache": {
        "address_key": "MD5 of the normalized full address; the cache key that prevents re-calling the Census geocoder for a known address.",
        "full_address": "Normalized address string that was geocoded.",
        "lat": "Cached latitude.",
        "lon": "Cached longitude.",
        "tract_fips": "11-digit tract FIPS returned by the geocoder's geography lookup, when available.",
        "geocode_source": "Which geocoder produced the cached point: census_batch, census_single, nominatim or manual.",
        "geocode_accuracy": "Geocoder accuracy label for the cached point (Exact, Non_Exact, or a Nominatim location type).",
        "geocoded_at": "When this address was geocoded; the cache is re-used indefinitely, so a stale point is possible after boundary changes.",
    },
    "data_source_log": {
        "source_key": "Identifier of the data source as registered in services/data_sources.py (e.g. nri, redfin, sold, zhvi).",
        "display_name": "Human-readable source name shown on the Data page.",
        "last_loaded_at": "When the source was last refreshed.",
        "row_count": "Rows the source held after the last refresh.",
        "source_files": "JSON list of the files that contributed to the last refresh.",
        "message": "Refresh outcome, including any warnings the load raised.",
    },
}


PROVENANCE_SPECS: dict[str, dict[str, object]] = {
    "houses": {
        "source_key": "redfin",
        "source_citation": "Redfin Favorites CSV export (redfin.com)",
        "vintage": "Live listing export",
        "licence": "Personal export (non-redistribution)",
        "freshness_sla_days": 7,
    },
    "house_snapshots": {
        "source_key": "redfin",
        "source_citation": "Redfin / Sold Home historical import snapshots",
        "vintage": "Point-in-time snapshot series",
        "licence": "Personal/local archive",
        "freshness_sla_days": 7,
    },
    "house_commute": {
        "source_key": "derived",
        "source_citation": "Local routing engines (OSRM / Valhalla / OpenTripPlanner)",
        "vintage": "Computed per work location",
        "licence": "Derived local routing output",
        "freshness_sla_days": 30,
    },
    "nri_tracts": {
        "source_key": "nri",
        "source_citation": "FEMA National Risk Index (hazards.fema.gov/nri)",
        "vintage": "NRI v1.20 (2023+ release)",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 365,
    },
    "census_tracts": {
        "source_key": "census_tracts",
        "source_citation": "US Census Bureau Decennial PL 94-171 (data.census.gov)",
        "vintage": "2020 Decennial Census",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 365,
    },
    "census_msa": {
        "source_key": "census_msa",
        "source_citation": "US Census Bureau Decennial PL 94-171 (data.census.gov)",
        "vintage": "2020 Decennial Census",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 365,
    },
    "cbsa_counties": {
        "source_key": "cbsa",
        "source_citation": "US Census Bureau / OMB CBSA Delineation Crosswalk",
        "vintage": "2023 OMB Delineation",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 365,
    },
    "zcta_boundaries": {
        "source_key": "tiger_zcta",
        "source_citation": "US Census Bureau TIGER/Line ZCTA5 Boundaries",
        "vintage": "2026 TIGER/Line",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 365,
    },
    "place_boundaries": {
        "source_key": "tiger_places",
        "source_citation": "US Census Bureau Cartographic/TIGER Place Boundaries",
        "vintage": "2025 TIGER Cartographic",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 365,
    },
    "sold_homes": {
        "source_key": "sold",
        "source_citation": "WPRDC / County Assessor Real Estate Sales",
        "vintage": "County recorded transactions",
        "licence": "Open Data (County / WPRDC)",
        "freshness_sla_days": 30,
    },
    "crime_incidents": {
        "source_key": "crime_pittsburgh",
        "source_citation": "Municipal Open-Data Crime Incident Feeds (WPRDC / city portals)",
        "vintage": "Multi-year incident feed",
        "licence": "Municipal Open Data",
        "freshness_sla_days": 30,
    },
    "crime_city_year": {
        "source_key": "crime_pittsburgh",
        "source_citation": "Aggregated city-year crime summary derived from crime_incidents",
        "vintage": "Derived from crime_incidents",
        "licence": "Municipal Open Data",
        "freshness_sla_days": 30,
    },
    "bike_routes": {
        "source_key": "bike",
        "source_citation": "BikePGH / Municipal Bike Infrastructure Map (WPRDC)",
        "vintage": "Published GIS release",
        "licence": "Open Data (BikePGH / WPRDC)",
        "freshness_sla_days": 180,
    },
    "bike_route_tracts": {
        "source_key": "bike",
        "source_citation": "Spatial overlay of bike_routes x Census Tracts",
        "vintage": "Derived spatial bridge",
        "licence": "Open Data / Public Domain",
        "freshness_sla_days": 180,
    },
    "bike_route_zctas": {
        "source_key": "bike",
        "source_citation": "Spatial overlay of bike_routes x Census ZCTAs",
        "vintage": "Derived spatial bridge",
        "licence": "Open Data / Public Domain",
        "freshness_sla_days": 180,
    },
    "bike_route_places": {
        "source_key": "bike",
        "source_citation": "Spatial overlay of bike_routes x Census Places",
        "vintage": "Derived spatial bridge",
        "licence": "Open Data / Public Domain",
        "freshness_sla_days": 180,
    },
    "zhvi": {
        "source_key": "zhvi",
        "source_citation": "Zillow Research Home Value Index (zillow.com/research/data)",
        "vintage": "Monthly smoothed ZHVI series",
        "licence": "Zillow Research Public Data Terms",
        "freshness_sla_days": 45,
    },
    "market_heat_index": {
        "source_key": "market_heat_index",
        "source_citation": "Zillow Research Market Heat Index (zillow.com/research/data)",
        "vintage": "Monthly heat index series",
        "licence": "Zillow Research Public Data Terms",
        "freshness_sla_days": 45,
    },
    "transit_agencies": {
        "source_key": "fta_ridership",
        "source_citation": "USDOT / FTA National Transit Database (NTD)",
        "vintage": "NTD annual/monthly reporting",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 90,
    },
    "transit_ridership": {
        "source_key": "fta_ridership",
        "source_citation": "USDOT / FTA NTD Monthly Unlinked Passenger Trips (UPT)",
        "vintage": "2002-2026 NTD monthly series",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 45,
    },
    "transit_safety": {
        "source_key": "fta_safety",
        "source_citation": "USDOT / FTA NTD Safety & Security (S&S) Time Series",
        "vintage": "NTD Safety & Security annual/monthly",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 90,
    },
    "transit_routes": {
        "source_key": "fta_routes",
        "source_citation": "USDOT BTS National Transit Map GTFS Routes",
        "vintage": "Latest NTM release",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 90,
    },
    "transit_route_agencies": {
        "source_key": "fta_routes",
        "source_citation": "BTS National Transit Map Route-to-NTD Agency Bridge",
        "vintage": "Derived from transit_routes",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 90,
    },
    "transit_route_zctas": {
        "source_key": "fta_routes",
        "source_citation": "Spatial overlay of transit_routes x Census ZCTAs",
        "vintage": "Derived spatial bridge",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 90,
    },
    "transit_route_places": {
        "source_key": "fta_routes",
        "source_citation": "Spatial overlay of transit_routes x Census Places",
        "vintage": "Derived spatial bridge",
        "licence": "Public Domain (US Federal Government)",
        "freshness_sla_days": 90,
    },
    "geocode_cache": {
        "source_key": "internal",
        "source_citation": "Census/Nominatim geocoding cache",
        "vintage": "Internal cache",
        "licence": "Internal system table",
    },
    "data_source_log": {
        "source_key": "internal",
        "source_citation": "Application refresh audit log",
        "vintage": "Runtime audit log",
        "licence": "Internal system table",
    },
}


def _with_column_metadata(name: str, meta: TableMeta) -> TableMeta:
    """Merge the role/unit vocabulary and the added notes into one table's column notes.

    Existing notes always win (they are the reviewed prose); the overlay only fills a blank note, and
    sets role/unit where the seed did not state them.  A typo'd column name cannot silently vanish: it
    produces a note for a column the table does not have, which db/catalog_lint.py reports.
    """
    merged = {note.column: note for note in meta.column_notes}
    for column, text in COLUMN_NOTES.get(name, {}).items():
        current = merged.get(column)
        merged[column] = ColumnNote(column, text) if current is None else replace(current, note=current.note or text)
    for ref, (role, unit) in COLUMN_ROLES.items():
        table, _, column = ref.partition(".")
        if table != name:
            continue
        current = merged.get(column)
        merged[column] = (
            ColumnNote(column, "", role=role, unit=unit) if current is None else replace(current, role=role, unit=unit)
        )
    prov = PROVENANCE_SPECS.get(name, {})
    return replace(
        meta,
        column_notes=tuple(merged.values()),
        source_key=str(meta.source_key or prov.get("source_key", "")),
        source_citation=str(meta.source_citation or prov.get("source_citation", "")),
        vintage=str(meta.vintage or prov.get("vintage", "")),
        as_of_date=str(meta.as_of_date or prov.get("as_of_date", "")),
        licence=str(meta.licence or prov.get("licence", "")),
        freshness_sla_days=meta.freshness_sla_days
        if meta.freshness_sla_days is not None
        else prov.get("freshness_sla_days"),  # type: ignore[arg-type]
    )


TABLES = {name: _with_column_metadata(name, meta) for name, meta in TABLES.items()}


# ---------------------------------------------------------------------------
# Subsumption (the only source of subClassOf edges in db/ontology.py).
#
# Two families are genuine narrower-than relations and nothing here is inferred:
#
# * NRI hazard-specific risk is FEMA's single-hazard slice of the composite Risk Index, so each of
#   the 18 hazard concepts is a narrower concept than nri_overall_risk.  It is a slice, not a
#   component measure: the composite is not the sum of these scores.
# * A status-filtered house count is a narrower version of house_inventory (same table, same
#   measure, one extra predicate).
#
# Deliberately NOT declared, because it would be a false hierarchy rather than a taxonomy:
# the commute modes are siblings over one table (no parent exists); house_missing_walk is the
# complement of house_walk_score, not a subtype; arms_length_sale qualifies sold_price rather
# than being a narrower price; transit fatalities/injuries are outcomes reported beside event
# counts, not kinds of event.  A real "commute time" or "safety outcome" parent would have to be
# a new concept, which changes what the planner can match - a separate change with its own eval.
# ---------------------------------------------------------------------------

_NRI_HAZARD_CONCEPTS = (
    "nri_avln_risk",
    "nri_coastal_flood",
    "nri_cwav_risk",
    "nri_drgt_risk",
    "nri_erqk_risk",
    "nri_hail_risk",
    "nri_hrcn_risk",
    "nri_hwav_risk",
    "nri_istm_risk",
    "nri_lnds_risk",
    "nri_ltng_risk",
    "nri_riverine_flood",
    "nri_swnd_risk",
    "nri_trnd_risk",
    "nri_tsun_risk",
    "nri_vlcn_risk",
    "nri_wfir_risk",
    "nri_wntw_risk",
)

_BROADER: dict[str, list[str]] = {key: ["nri_overall_risk"] for key in _NRI_HAZARD_CONCEPTS}
_BROADER.update(
    {
        "house_status_active": ["house_inventory"],
        "house_status_pending": ["house_inventory"],
        "house_status_sold": ["house_inventory"],
    }
)

for _key, _parents in _BROADER.items():
    if _key in SEMANTIC_GLOSSARY:
        SEMANTIC_GLOSSARY[_key] = {**SEMANTIC_GLOSSARY[_key], "broader": list(_parents)}


ENTITY_DOMAINS = (
    EntityDomain(
        "house_city",
        "houses",
        "city",
        "city",
        "Current house city labels",
        match_mode="exact_or_prefix",
        preferred_for=(
            "house_inventory",
            "house_list_price",
            "house_walk_score",
            "house_bike_score",
            "house_transit_score",
        ),
    ),
    EntityDomain(
        "sold_city",
        "sold_homes",
        "city",
        "city",
        "Sold-home city labels",
        match_mode="exact_or_prefix",
        preferred_for=("sold_price",),
    ),
    EntityDomain(
        "msa_name",
        "census_msa",
        "name",
        "MSA",
        "MSA display names",
        match_mode="components",
        preferred_for=(
            "msa_population",
            "nri_overall_risk",
            "nri_riverine_flood",
            "census_place_population",
            "census_land_area",
        ),
    ),
    EntityDomain(
        "county_name",
        "cbsa_counties",
        "county_name",
        "county",
        "County names from the CBSA delineation crosswalk",
        match_mode="exact_or_prefix",
        preferred_for=(),
    ),
    EntityDomain(
        "tract_fips",
        "census_tracts",
        "tract_fips",
        "tract_fips",
        "Census tract identifiers",
        match_mode="exact",
        preferred_for=("census_tract_population",),
    ),
    EntityDomain(
        "nri_tract_fips",
        "nri_tracts",
        "tract_fips",
        "tract_fips",
        "NRI tract identifiers",
        match_mode="exact",
        preferred_for=("nri_overall_risk", "nri_riverine_flood"),
    ),
    EntityDomain(
        "sold_tract_fips",
        "sold_homes",
        "tract_fips",
        "tract_fips",
        "Sold-home tract identifiers when geocoded",
        match_mode="exact",
        preferred_for=("sold_price", "arms_length_sale"),
    ),
    EntityDomain(
        "transit_agency_name",
        "transit_agencies",
        "agency",
        "agency",
        "Transit agency names",
        match_mode="components",
        preferred_for=(
            "transit_ridership",
            "transit_safety_events",
            "transit_operating_expenses",
            "transit_fare_revenues",
        ),
    ),
    EntityDomain(
        "transit_mode",
        "transit_agencies",
        "mode",
        "transit_mode",
        "Transit mode codes (MB, LR, HR, CR, DR, FB)",
        match_mode="exact",
        preferred_for=("transit_ridership", "transit_safety_events"),
    ),
    EntityDomain(
        "crime_city",
        "crime_incidents",
        "city",
        "city",
        "Crime-incident city labels",
        match_mode="exact_or_prefix",
        preferred_for=("crime_incidents",),
    ),
    EntityDomain(
        "crime_city_year_city",
        "crime_city_year",
        "city",
        "city",
        "City labels in the city/year crime summary view",
        match_mode="exact_or_prefix",
        preferred_for=("crime_city_summary",),
    ),
    EntityDomain(
        "bike_route_city",
        "bike_routes",
        "city",
        "city",
        "Bike-route city labels",
        match_mode="exact_or_prefix",
        preferred_for=("bike_routes",),
    ),
    # Street address and ZIP anchors over the current inventory.  ``exact_or_prefix`` is the mode whose
    # meaning is "the stored value appears in the request as a phrase": a house number or a street name
    # on its own does NOT anchor, only the whole address the catalog holds, so these cannot silently turn
    # into a filter.  (``exact`` is not a live value-match mode - 11-digit tract FIPS goes through its own
    # literal path - so declaring it here would be a silent no-op.)
    EntityDomain(
        "zcta5",
        "zcta_boundaries",
        "zcta5",
        "zip",
        "Census ZCTA5 boundary codes (statistical ZIP areas, not USPS delivery boundaries)",
        match_mode="exact_or_prefix",
        preferred_for=(),
    ),
    EntityDomain(
        "place_name",
        "place_boundaries",
        "short_name",
        "place",
        "Census Place boundary names (cities, towns, villages, boroughs, townships and CDPs)",
        match_mode="exact_or_prefix",
        preferred_for=(),
    ),
    EntityDomain(
        "house_address",
        "houses",
        "address",
        "address",
        "Current-house street addresses, anchored only when the whole address appears in the request",
        match_mode="exact_or_prefix",
    ),
    EntityDomain(
        "house_zip",
        "houses",
        "zip",
        "zip",
        "Current-house 5-digit ZIP codes",
        match_mode="exact_or_prefix",
    ),
)

# Display grouping for the Data page's schema map (metadata, not routing).
SEED_DOMAINS = {
    "houses": "housing",
    "house_snapshots": "housing",
    "nri_tracts": "risk",
    "census_tracts": "geography",
    "census_msa": "geography",
    "cbsa_counties": "geography",
    "zcta_boundaries": "geography",
    "place_boundaries": "geography",
    "bike_route_tracts": "mobility",
    "bike_route_zctas": "mobility",
    "bike_route_places": "mobility",
    "sold_homes": "sales",
    "crime_incidents": "safety",
    "crime_city_year": "safety",
    "bike_routes": "mobility",
    "transit_agencies": "mobility",
    "transit_ridership": "mobility",
    "transit_safety": "mobility",
    "transit_routes": "mobility",
    "transit_route_agencies": "mobility",
    "transit_route_zctas": "mobility",
    "transit_route_places": "mobility",
    "zhvi": "housing",
    "market_heat_index": "housing",
    "geocode_cache": "system",
    "data_source_log": "system",
    "house_commute": "housing",
}
