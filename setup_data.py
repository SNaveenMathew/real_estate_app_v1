"""
setup_data.py — Run this ONCE (or whenever data files change) to populate DuckDB.

Usage:
    python setup_data.py                    # load everything
    python setup_data.py --only redfin      # load only Redfin
    python setup_data.py --only nri         # load only NRI
    python setup_data.py --only census      # load only Census
    python setup_data.py --only sold        # load only Sold
    python setup_data.py --only bike        # load only Bike Lanes
    python setup_data.py --only tiger       # load both TIGER boundary layers (ZCTA5 + Place)
    python setup_data.py --only zcta        # load only Census ZCTA5 boundaries
    python setup_data.py --only places      # load only Census Place boundaries
    python setup_data.py --only crime       # load only Crime (data/crime/<city>/)
    python setup_data.py --only zhvi        # load only Zillow Home Value Index
    python setup_data.py --only market_heat_index  # load only Zillow Market Heat Index
    python setup_data.py --resolve-tracts   # re-run tract FIPS resolution
"""

import sys
import time
import argparse
import logging
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from config import settings
import db.duckdb_store as store
from db import schema_ddl
import db.schema_catalog as schema
from services import data_loader
from services import geo_utils


def banner(text: str):
    print(f"\n{'─' * 55}")
    print(f"  {text}")
    print(f"{'─' * 55}")


def _run_commute_step(explicit: bool) -> None:
    """Compute house -> work commute estimates for houses that lack a fresh one (free routing services)."""
    import asyncio
    from config import settings
    from services import commute

    place = commute.get_work()
    if place is None and getattr(settings, "work_address", ""):
        try:
            place = commute.geocode_work_address(settings.work_address)
            commute.set_work(place)
            print(f"  ✓ Work location saved from WORK_ADDRESS: {place.label}")
        except commute.RoutingError as exc:
            print(f"  ! WORK_ADDRESS could not be located: {exc}")
            return
    if place is None:
        if explicit:
            print("  (no work location set: use the sidebar's Commute tab or WORK_ADDRESS in .env)")
        else:
            print("  (skipped: no work location set)")
        return
    snap = asyncio.run(commute.refresh_now("missing"))
    print(f"  ✓ {snap['message']}" if snap["state"] == "done" else f"  ! {snap['message']}")
    for w in snap["warnings"]:
        print(f"    - {w}")


def _log_source(key: str, rows: int, source_files: list[str] | None = None) -> None:
    """Record a setup load in the same ledger the Data page uses.

    The Data page previously showed "never refreshed" for almost every built-in
    source because only uploads called ``record_source_load``.  A setup run is a
    load too; recording it keeps freshness and provenance honest without making
    the loaders depend on the HTTP layer.
    """
    try:
        from services import data_sources as source_registry

        source = source_registry.REGISTRY.get(key)
        if source is None:
            return
        store.record_source_load(
            key,
            source.label,
            int(rows or 0),
            list(source_files or []),
            "Loaded by setup_data.py",
        )
    except Exception as exc:  # best-effort: a ledger write must not fail a successful load
        print(f"  ⚠ Source ledger write failed for {key}: {exc}")


def run_all(only: str = None, resolve_tracts: bool = False, no_geocoding: bool = False):
    t0 = time.time()
    if only == "verify":
        # Read-only: check every catalog relationship against the data that is already loaded.
        from db import join_health

        schema_ddl.initialize(store.get_conn())
        result = join_health.print_report(verbose=True)
        print("Join verification:")
        print(f"Join verification: {len(result.errors)} error(s), {len(result.warnings)} warning(s)")
        return
    print("\n🏠 Real Estate Intelligence — Data Setup")
    print(f"   DuckDB: {settings.duckdb_path}")
    print(f"   Chroma: {settings.chroma_dir}")

    # Ensure directories exist
    for d in [
        settings.data_dir / "nri",
        settings.data_dir / "census",
        settings.data_dir / "redfin",
        settings.data_dir / "sold",
        settings.data_dir / "crime",
        settings.data_dir / "shapefiles",
        settings.tiger_dir,
        settings.zhvi_dir,
        settings.market_heat_dir,
        settings.uploads_dir,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # Determine geo_utils backend and report to the user
    use_geo = geo_utils if resolve_tracts else None
    if resolve_tracts:
        banner("Geo utilities — tract FIPS resolution")
        from services.geo_utils import geometry_source

        src = geometry_source()
        print(f"  Active geometry source: {src}")
        if "NRI" in src:
            print("  ✓ Using NRI shapefile geometry (fastest — no extra download)")
        elif "TIGER" in src:
            print("  ✓ Using TIGER/Line shapefiles")
        else:
            print("  ⚠ Falling back to Census Geocoder API (slow — add NRI shapefile or TIGER files)")

    # ── NRI ──────────────────────────────────────────────────────────────
    if only in (None, "nri"):
        banner("FEMA National Risk Index (census tract level)")
        if settings.nri_shp.exists():
            print(f"  Found shapefile: {settings.nri_shp.name}")
        elif settings.nri_csv.exists():
            print(f"  Found CSV: {settings.nri_csv.name}")
            print("  Tip: The shapefile is preferred — it also provides tract geometries")
            print("  for fast spatial join, eliminating the need for TIGER/Line files.")
        else:
            print(f"  ✗ NRI data not found in data/nri/")
            print("  Download from: https://www.fema.gov/about/openfema/data-sets/national-risk-index-data")
            print("  → Click 'NRI Census Tract Shapefile' → extract .zip into data/nri/")
            print("  → Or: 'NRI Census Tract CSV' → place .csv in data/nri/")
        n = data_loader.load_nri()
        if n:
            print(f"  ✓ {n:,} tracts loaded")
            _log_source("nri", n)
            # If shapefile was just loaded, the geometry cache now exists —
            # make it available for tract resolution in subsequent steps
            if settings.nri_shp.exists():
                geo_utils.clear_geometry_cache()
                use_geo = geo_utils  # always resolve tracts when shapefile is present

    # ── Crime ────────────────────────────────────────────────────────────
    if only in (None, "crime"):
        banner("Crime (severity-weighted, per city)")
        crime_dir = settings.data_dir / "crime"
        city_dirs = (
            sorted(
                p
                for p in crime_dir.iterdir()
                if p.is_dir() and (any(p.glob("*.csv")) or any(p.glob("*.xlsx")) or any(p.glob("*.xls")))
            )
            if crime_dir.exists()
            else []
        )
        supported = ", ".join(data_loader.CRIME_CITY_KEYS)
        if not city_dirs:
            print(f"  ✗ No city folders with data found in data/crime/")
            print(f"  → Drop each city's raw export into data/crime/<city>/, e.g. data/crime/chicago/")
            print(f"  → Currently supported cities: {supported}")
        else:
            found = ", ".join(p.name for p in city_dirs)
            unsupported = sorted(set(p.name for p in city_dirs) - set(data_loader.CRIME_CITY_KEYS))
            print(f"  Found data for: {found}")
            if unsupported:
                print(
                    f"  ⚠ No parser registered for: {', '.join(unsupported)} — see "
                    f"services/crime_sources.py to add one (supported: {supported})"
                )
            n = data_loader.load_crime()
            if n:
                print(f"  ✓ {n:,} crime incidents loaded")
                try:
                    from services import data_sources as source_registry

                    counts = {
                        str(row["city"]).strip().lower(): int(row["n"])
                        for row in store.query(
                            "SELECT city, COUNT(*) AS n FROM crime_incidents WHERE city IS NOT NULL GROUP BY city"
                        ).to_dict("records")
                    }
                    for city_dir in city_dirs:
                        key = f"crime_{city_dir.name.lower()}"
                        city_count = counts.get(city_dir.name.lower(), 0)
                        if key in source_registry.REGISTRY and city_count:
                            _log_source(
                                key,
                                city_count,
                                [str(p) for p in city_dir.glob("*") if p.is_file()],
                            )
                except Exception:
                    pass

    # ── Bike Lanes ─────────────────────────────────────────────────────────
    if only in (None, "bike", "bike_lanes"):
        banner("Bike Lanes / BikePGH-style route data")
        bike_dir = settings.data_dir / "bike"
        city_dirs = sorted(p for p in bike_dir.iterdir() if p.is_dir()) if bike_dir.exists() else []
        if not city_dirs:
            print("  ⚠ No city folders found in data/bike/")
            print("  → Drop each city's BikePGH-style layers into data/bike/<city>/")
            print("  → Example: data/bike/pittsburgh/Bike Lanes/Bike Lanes.shp")
        else:
            print(f"  Found city folders: {', '.join(p.name for p in city_dirs)}")
            n = data_loader.load_bike_routes()
            if n:
                print(f"  ✓ {n:,} bike route features loaded")
                _log_source("bike", n)
            data_loader.load_bike_route_tracts()
            data_loader.load_bike_route_zctas()
            data_loader.load_bike_route_places()

    # ── Census TIGER boundaries ────────────────────────────────────────────
    if only in (None, "tiger", "zcta", "places", "place"):
        banner("Census ZCTA5 and Place Boundaries")
        if only in (None, "tiger", "zcta"):
            print("  ZCTA5 (Census ZIP Code Tabulation Areas):")
            n = data_loader.load_tiger_zcta5()
            if n:
                _log_source("tiger_zcta", n)
        if only in (None, "tiger", "places", "place"):
            print("  Place (incorporated places / Census designated places):")
            n = data_loader.load_tiger_places()
            if n:
                _log_source("tiger_places", n)

    # ── Census (CBSA crosswalk must come first: MSA name→code matching and houses.msa_code need it;
    #    the full run therefore loads census before redfin) ──
    if only in (None, "census"):
        banner("CBSA County Crosswalk")
        census_dir = settings.cbsa_xlsx.parent
        cbsa_candidates = (
            list(census_dir.glob("list*.xlsx"))
            + list(census_dir.glob("list*.xls"))
            + list(census_dir.glob("list*.csv"))
        )
        if not cbsa_candidates:
            print(f"  ⚠ No CBSA delineation file found in: {census_dir}")
            print(
                "  Download: https://www.census.gov/geographies/reference-files/time-series/demo/metro-micro/delineation-files.html"
            )
            print("  → Save any list*.xlsx / list*.csv into data/census/")
        else:
            print(f"  Found: {cbsa_candidates[0].name}")
            n = data_loader.load_cbsa_crosswalk()
            if n:
                print(f"  ✓ {n:,} CBSA→county mappings loaded")
                _log_source("cbsa", n)
                # Houses loaded before this file existed have no msa_code; fill them now so the order
                # between census and redfin stops deciding the result.
                filled = schema_ddl.backfill_house_msa_codes(store.get_conn())
                if filled:
                    print(f"  ✓ Filled msa_code on {filled:,} houses from the new crosswalk")

        banner("Census — Tract Populations (DECENNIALPL2020.P1)")
        if not settings.census_tract_csv.exists():
            print(f"  ⚠ File not found: {settings.census_tract_csv}")
            print("  Download from data.census.gov → Table DECENNIALPL2020.P1")
            print("  Filter: Geography = Census Tracts (all states)")
            print("  Save as: data/census/DECENNIALPL2020_P1_tract.csv")
        else:
            n = data_loader.load_census_tracts()
            print(f"  ✓ {n:,} census tracts loaded")
            if n:
                _log_source("census_tracts", n)

        banner("Census — MSA Populations (DECENNIALPL2020.P1)")
        # Auto-detect: accept settings path OR any DECENNIALPL2020_P1*.csv in the dir
        census_dir = settings.census_msa_csv.parent
        msa_candidates = ([settings.census_msa_csv] if settings.census_msa_csv.exists() else []) + sorted(
            census_dir.glob("DECENNIALPL2020_P1*.csv")
        )
        seen = set()
        msa_candidates = [p for p in msa_candidates if not (str(p) in seen or seen.add(str(p)))]
        if not msa_candidates:
            print(f"  ⚠ No MSA population file found in: {census_dir}")
            print("  Download from data.census.gov → Table DECENNIALPL2020.P1")
            print("  Filter: Geography = Metropolitan Statistical Areas → All")
            print("  Save as: data/census/DECENNIALPL2020_P1_msa.csv")
        else:
            print(f"  Found: {msa_candidates[0].name}")
            n = data_loader.load_census_msa()
            if n:
                print(f"  ✓ {n:,} MSAs loaded")
                _log_source("census_msa", n)

    # ── Zillow Home Value Index (ZHVI) ──────────────────────────────────────
    if only in (None, "zhvi"):
        banner("Zillow Home Value Index (ZHVI)")
        csv_files = list(settings.zhvi_dir.glob("*.csv")) if settings.zhvi_dir.exists() else []
        if not csv_files:
            print(f"  ✗ ZHVI data not found in {settings.zhvi_dir}/")
            print("  Download from: https://www.zillow.com/research/data/")
            print("  → Data Type: 'ZHVI' → pick any geography (Zip/Neighborhood/City/Metro/")
            print("    County/State) and home type/tier — 'Smoothed, Seasonally Adjusted ($)'")
            print(f"    is the typical choice → save the CSV(s) into {settings.zhvi_dir}/")
        else:
            print(f"  Found {len(csv_files)} file(s): {[f.name for f in csv_files]}")
            n = data_loader.load_zhvi()
            if n:
                print(f"  ✓ {n:,} ZHVI rows loaded")
                _log_source("zhvi", n)

    # ── Zillow Market Heat Index ─────────────────────────────────────────────
    if only in (None, "market_heat_index"):
        banner("Zillow Market Heat Index")
        csv_files = list(settings.market_heat_dir.glob("*.csv")) if settings.market_heat_dir.exists() else []
        if not csv_files:
            print(f"  ✗ Market Heat Index data not found in {settings.market_heat_dir}/")
            print("  Download from: https://www.zillow.com/research/data/")
            print("  → Data Type: 'Market Heat Index' → pick any geography")
            print(f"    → save the CSV(s) into {settings.market_heat_dir}/")
        else:
            print(f"  Found {len(csv_files)} file(s): {[f.name for f in csv_files]}")
            n = data_loader.load_market_heat_index()
            if n:
                print(f"  ✓ {n:,} Market Heat Index rows loaded")
                _log_source("market_heat_index", n)

    # ── Federal Transit Administration (FTA) ──────────────────────────────
    if only in (None, "fta", "transit"):
        banner("Federal Transit Administration (FTA) Data")
        loaded = data_loader.load_fta_data()
        for key in ("fta_ridership", "fta_safety", "fta_routes"):
            if int(loaded.get(key.replace("fta_", ""), 0) or 0):
                _log_source(key, int(loaded.get(key.replace("fta_", ""), 0) or 0))

    # ── Redfin ────────────────────────────────────────────────────────────
    if only in (None, "redfin"):
        banner("Redfin Favorites / Saved Homes")
        csv_files = list(settings.redfin_dir.glob("*.csv"))
        if not csv_files:
            print(f"  ⚠ No CSV files in: {settings.redfin_dir}")
            print("  → Drop your Redfin export CSVs (with lat/lon) into data/redfin/")
        else:
            print(f"  Found {len(csv_files)} file(s): {[f.name for f in csv_files]}")
            if not store.get_conn().execute("SELECT 1 FROM cbsa_counties LIMIT 1").fetchone():
                print("  ⚠ cbsa_counties is empty: houses will load without msa_code, so metro joins return nothing.")
                print("    Load the census crosswalk first: python setup_data.py --only census")
                print("    (msa_code is backfilled automatically on the next start once it exists)")
            n = data_loader.load_redfin(use_geo)
            print(f"  ✓ {n:,} houses loaded")
            if n:
                _log_source("redfin", n, [str(p) for p in csv_files])

    # ── Sold homes ────────────────────────────────────────────────────────
    if only in (None, "sold"):
        banner("Sold Homes")
        csv_files = sorted(settings.sold_dir.rglob("*.csv"))
        if not csv_files:
            print(f"  ⚠ No CSV files found under: {settings.sold_dir}")
            print("  → Drop sold-homes CSV files into data/sold/ or any subfolder")
            print("  → Supported counties: Allegheny PA (auto-detected)")
            print("  → Other formats: generic fallback parser will be used")
        else:
            print(f"  Found {len(csv_files)} file(s): {[f.name for f in csv_files]}")
            n = data_loader.load_sold_homes(
                run_geocoding=not no_geocoding,
                geo_utils=use_geo,
            )
            print(f"  ✓ {n:,} sold homes loaded")
            if n:
                _log_source("sold", n, [str(p) for p in csv_files])

    # ── Re-geocode pending ────────────────────────────────────────────────
    if only == "geocode":
        banner("Re-geocode Pending Sold Homes")
        from services.geocoder import geocode_pending

        resolved = geocode_pending(verbose=True)
        print(f"  ✓ {resolved} newly resolved")

    # ── Match sold homes → houses ─────────────────────────────────────────
    if only in (None, "sold", "match"):
        banner("Matching Sold Records → Houses")
        n_matched = store.match_sold_to_houses()
        print(f"  ✓ {n_matched} sold records linked to houses as historical snapshots")

    # ── Commute times (only when a work location is saved or WORK_ADDRESS is set) ──
    if only in (None, "redfin", "commute"):
        banner("Commute Times")
        _run_commute_step(explicit=(only == "commute"))

    # ── Repair X-coded msa_codes ──────────────────────────────────────────
    if only == "repair":
        banner("Repair X-coded MSA Codes in census_msa")
        print("  This re-runs name→CBSA code matching with the improved normalizer")
        print("  (accent stripping). Safe to run on an existing database.\n")
        repaired = data_loader.repair_msa_codes()
        if repaired:
            print(f"\n  ✓ Fixed {repaired} msa_codes — re-run the flood risk query.")
        else:
            print("\n  ✓ No repairs needed.")
        store.close()
        return

    # ── Summary ───────────────────────────────────────────────────────────
    banner("Database Summary")
    try:
        _, counts = schema.availability_report()
        for tbl, cnt in counts.items():
            status = "✓" if cnt > 0 else "○"
            print(f"  {status} {tbl:<20} {cnt:>10,} rows")
    except Exception as e:  # best-effort: a summary probe must not fail a completed load
        print(f"  Error reading summary: {e}")

    # ── Sold homes geocoding coverage ─────────────────────────────────────
    try:
        geo_stats = store.get_geocode_stats()
        if geo_stats["total"] > 0:
            print(f"\n  Sold homes geocoding ({geo_stats['total']} total):")
            for row in geo_stats["breakdown"]:
                src = row.get("geocode_source") or "—"
                st = row.get("geocode_status") or "pending"
                print(f"    {st:<10} via {src:<20} {int(row['count']):>6,}")
            pending_count = store.query(
                "SELECT COUNT(*) as n FROM sold_homes WHERE geocode_status IS NULL OR geocode_status = 'pending'"
            ).iloc[0]["n"]
            if pending_count > 0:
                print(f"\n  ⚠ {int(pending_count)} addresses still pending geocoding")
                print("    → Run: python setup_data.py --only geocode")
    except Exception:  # best-effort: a summary probe must not fail a completed load
        pass

    # ── Tract FIPS coverage ───────────────────────────────────────────────
    try:
        total = store.query("SELECT COUNT(*) as n FROM houses").iloc[0]["n"]
        resolved = store.query("SELECT COUNT(*) as n FROM houses WHERE tract_fips IS NOT NULL").iloc[0]["n"]
        if total > 0:
            pct = 100 * resolved / total
            print(f"\n  Redfin houses tract FIPS: {int(resolved)}/{int(total)} ({pct:.0f}%)")
            if resolved < total:
                print("  → Run: python setup_data.py --resolve-tracts")
    except Exception:  # best-effort: a summary probe must not fail a completed load
        pass

    # ── Arm's-length breakdown ────────────────────────────────────────────
    try:
        al_df = store.query("""
            SELECT is_arms_length, COUNT(*) as n
            FROM sold_homes
            WHERE sold_price IS NOT NULL
            GROUP BY is_arms_length
        """)
        if len(al_df) > 0:
            total_sold = int(al_df["n"].sum())
            al_n = int(al_df[al_df["is_arms_length"] == True]["n"].sum())
            nal_n = int(al_df[al_df["is_arms_length"] == False]["n"].sum())
            print(f"\n  Arm's-length classification ({total_sold} sold records):")
            print(f"    ✓ Arm's-length:     {al_n:>6,} ({100 * al_n // max(total_sold, 1)}%)")
            print(f"    ✗ Non-arm's-length: {nal_n:>6,} ({100 * nal_n // max(total_sold, 1)}%)")
    except Exception:  # best-effort: a summary probe must not fail a completed load
        pass

    # Verify the catalog's join claims against the data that was just loaded: key types, value formats, coverage
    # and the cardinality each relationship declares (db/join_health.py).  Read-only, and a failure never aborts
    # a load that otherwise succeeded - it names what to fix.
    from db import join_health

    print()
    print("Verifying catalog joins ...")
    health = join_health.print_report()
    if health.errors:
        print("  ⚠ Fix the join errors above: the catalog describes a join the loaded data does not satisfy.")

    elapsed = time.time() - t0
    print(f"\n✅ Done in {elapsed:.1f}s\n")
    store.close()


if __name__ == "__main__":
    # Loaders report through the ``services.loaders`` logger. Message-only formatting keeps the
    # terminal output identical to the old print stream, and stdout keeps it with the banners.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="Load data into DuckDB")
    parser.add_argument(
        "--only",
        choices=[
            "nri",
            "census",
            "redfin",
            "sold",
            "crime",
            "zhvi",
            "market_heat_index",
            "geocode",
            "repair",
            "match",
            "bike",
            "bike_lanes",
            "tiger",
            "zcta",
            "places",
            "place",
            "commute",
            "fta",
            "transit",
            "verify",
        ],
        help=(
            "Load only a specific dataset, or run a maintenance task:\n"
            "  nri               — FEMA National Risk Index\n"
            "  census            — CBSA crosswalk + tract + MSA populations (in correct order)\n"
            "  redfin            — Redfin favorites CSVs\n"
            "  sold              — County sold-homes CSVs\n"
            "  crime             — Per-city crime data (data/crime/<city>/)\n"
            "  zhvi              — Zillow Home Value Index (data/zhvi/)\n"
            "  market_heat_index — Zillow Market Heat Index (data/market_heat_index/)\n"
            "  bike              — Bike Lanes (BikePGH active transportation network)\n"
            "  tiger             — Both TIGER boundary layers (ZCTA5 + Place)\n"
            "  zcta              — Census ZCTA5 boundaries (data/tiger/)\n"
            "  places            — Census Place boundaries (data/tiger/)\n"
            "  fta / transit     — Federal Transit Administration (NTD agencies, ridership, safety, routes)\n"
            "  geocode           — Retry pending geocodes for sold homes\n"
            "  commute           — Commute times to your saved work location (see the Commute tab)\n"
            "  repair            — Fix X-coded msa_codes in census_msa (no data reload needed)"
            "  verify            — Check every catalog join key (type, format, coverage, cardinality) against the data"
        ),
    )
    parser.add_argument(
        "--resolve-tracts",
        action="store_true",
        help="Resolve census tract FIPS for houses via spatial join or Census API",
    )
    parser.add_argument(
        "--no-geocoding",
        action="store_true",
        help="Skip geocoding step for sold homes (useful for dry runs)",
    )
    args = parser.parse_args()
    run_all(only=args.only, resolve_tracts=args.resolve_tracts, no_geocoding=args.no_geocoding)
