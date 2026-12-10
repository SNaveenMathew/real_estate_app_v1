# 🏠 Real Estate Intelligence

A local, AI-powered map app for analyzing houses with FEMA National Risk Index data, Census demographics, Redfin listings, severity-weighted crime data, and an LLM chat interface — all running on your machine.

For a screenshot-led walkthrough of the map and house views, see the [User Guide](USER_GUIDE.md).

## General Chat: Agent Architecture & Design Philosophy

**The LLM writes text; deterministic code decides what's true and what's allowed.**

For every analytical question, *what's relevant* — which tables, which join
path, which entities, which operation — is decided entirely by deterministic
code reading `db/schema_catalog.py`, before any SQL exists. The LLM's job is
narrower and comes later: turn an already-decided, already-validated plan into
one SQL statement, or turn executed results into prose. Every LLM output along
the way is checked by code against that same plan — never by another LLM call
grading the first one.

```
request text
  -> InputGuardrail                                  [deterministic, Outlines/regex]
       prompt injection screening, jailbreak detection, length/null-byte sanitization
  -> build_query_plan()                              [deterministic]
       concept + operation match, entity resolution, relationship-path search
  -> QueryPlan (tables, joins, filters, operation) — now authoritative
  -> generate_program() / generate_sql()             [LLM]
       writes Python code agent step or SELECT statement from the plan text
  -> CodeAgentGuardrail (AST) + SQL validation        [deterministic, AST/Outlines]
       AST sandboxing, read-only SQL check (SELECT/WITH only), plan-conformance check
       - valid -> execute against DuckDB
       - invalid/empty after 3 attempts -> _compile_sql_from_plan()  [deterministic]
             same QueryPlan, template compiler, no LLM -> execute against DuckDB
  -> final answer                                      [LLM]
       writes prose from the executed evidence only
  -> response_validator.py + OutputGroundingGuardrail  [deterministic]
       flags ungrounded claims, enforces metric bounds (Walk/Bike scores in [0, 100])
```

| Stage | Deterministic or LLM |
|---|---|
| Input sanitization & prompt injection guard | Deterministic (`InputGuardrail`) |
| Routing — tables, joins, entities, operation | Deterministic (`build_query_plan`) |
| Code program / SQL generation | LLM |
| Code AST sandboxing & SQL safety checks | Deterministic (`CodeAgentGuardrail`) |
| SQL plan-conformance check | Deterministic (`_validate_sql_against_plan`) |
| Fallback SQL compilation | Deterministic (`_compile_sql_from_plan`) |
| Final answer prose | LLM |
| Reply-vs-evidence check & score bounding | Deterministic (`OutputGroundingGuardrail`) |
| Presentation classification (table/chart/map) | Deterministic (`classify_dataframe`) |

Both chats also receive a confirmed-only preference block (never an unconfirmed suggestion), and a
confirmed city or ZIP may fill one unstated area on an individual-house ranking. The current request
always wins; preferences cannot add filters, metrics, SQL clauses or numbers. See
[Preferences](#preferences) and [Agent Architecture §14](AGENT_ARCHITECTURE.md#14-preferences-review-first-personalization).

The split holds because every LLM call on this path — SQL generation,
orchestration, and the final answer — runs through the same local, quantized
model at `temperature=0.0` (see **LLM: run `llama-server`** above). Two things
follow from that: retrying that model with an unchanged prompt returns the same
result, so a safety net that just asks it again isn't a safety net; and the
same weights writing an answer can't be trusted to independently grade that
answer, so every "is this correct/safe" check is code, never a second model
call. **See [`AGENT_ARCHITECTURE.md`](AGENT_ARCHITECTURE.md) for the full
pipeline mechanics, every validation rule, and the reasoning behind where each
line is drawn.**

The same split extends one step further, into how a result is *shown*.
`query_database` and a handful of other approved functions (`agents/
artifacts.py`) hand back a `pandas.DataFrame` or small structured payload
whose actual shape — not an LLM's opinion of it — deterministically decides
whether the chat renders it as a table, a chart, or a map alongside the
prose reply; the orchestrating model may pass an optional `presentation`
hint read from the user's own phrasing ("show me on a map"), but a hint the
data can't support is never forced into existence. See **[`AGENT_
ARCHITECTURE.md` §10](AGENT_ARCHITECTURE.md#10-presentation-layer-tables-charts-and-maps)**
for the full contract.

### Data-model retrieval

Two separate retrieval steps feed the pipeline above. `general_chat.data_model_rag`
(`db/vector_store.py`) runs once per turn, before the orchestrator decides what
to do — it searches a dedicated Chroma collection (`data_model_metadata`) using
both the question and the structured plan, so the orchestrator has context
before choosing tool calls. This is a **retrieval accelerator, not the
authoritative schema**: live DuckDB `DESCRIBE` output and row counts remain the
source of truth, and if the embedding service is unavailable, retrieval falls
back to lexical matching rather than failing the turn. Separately,
`schema.build_query_context()`, called inside `generate_sql()`, pulls targeted
live schema and relationship text for just the tables the plan already
selected — a direct catalog read, not a search.

`db/schema_catalog.py` is the single source of truth either way: live
introspection (so column names/types can't drift) plus curated notes for what
introspection can't tell you — which columns are reliably populated, which
joins need a non-obvious expression, which tables need a default filter to be
meaningful.

The planner keeps `universe_limit` separate from `result_limit`: "top 50 MSAs
with the lowest risk" first selects the 50 largest MSAs, then ranks those 50 by
the requested NRI metric. The canonical MSA/NRI join path is
`census_msa -> cbsa_counties -> nri_tracts`, aggregated at MSA grain. On
startup, `_ensure_schema()` removes any `house_rankings`/`nri_msa_risk` views
left by older builds — semantic SQL views are intentionally not part of this
architecture; the SQL agent queries physical tables only.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Browser (Leaflet map + chat UI)                                            │
│  ├─ House markers + sidebar                                                │
│  ├─ Layer control: None / Crime / NRI / Bike Lanes / Transit Routes        │
│  ├─ Bike route planner (start/end inputs with local BikePGH route map)     │
│  ├─ Transit route planner (General Chat tool with line badges + route map) │
│  ├─ House Chat (per-property Code Agent)                                   │
│  ├─ General Chat (cross-city Code Agent)                                   │
│  └─ Preferences panel (review learned defaults)                            │
└──────────────────────────────┬─────────────────────────────────────────────┘
                               │ HTTP (FastAPI)
┌──────────────────────────────▼─────────────────────────────────────────────┐
│ main.py                                                                    │
│  ├─ /api/houses                 GeoJSON of all houses                      │
│  ├─ /api/layers/crime           Severity-weighted heatmap grid             │
│  ├─ /api/layers/nri             NRI tract choropleth (GeoJSON)             │
│  ├─ /api/layers/bike            BikePGH overlay for current viewport       │
│  ├─ /api/layers/transit_routes  National Transit Map overlay               │
│  ├─ /api/bike/route             Local BikePGH routing endpoint             │
│  ├─ /api/transit/route          Multimodal transit routing endpoint        │
│  ├─ /api/house/{id}/chat        House-specific agent                       │
│  ├─ /api/chat                   General agent                              │
│  ├─ /api/chat/progress/{turn_id}  Live agent step progress (SSE)           │
│  ├─ /metrics                    Prometheus metrics (owner token required)   │
│  └─ /api/house/{id}/photo       Photo upload                               │
└───────────────┬───────────────────────────────────────┬────────────────────┘
                │                                       │
┌───────────────▼──────────────┐      ┌────────────────▼─────────────────┐
│ DuckDB                       │      │ ChromaDB (vector)                │
│  ├─ houses                   │      │  ├─ house_documents              │
│  ├─ nri_tracts               │      │  │  descriptions/photos/notes    │
│  ├─ census_*                 │      │  └─ search + retrieval           │
│  ├─ sold_homes               │      └──────────────────────────────────┘
│  ├─ crime_incidents          │
│  ├─ bike_routes              │
│  ├─ transit_agencies         │
│  ├─ transit_ridership        │
│  ├─ transit_safety           │
│  ├─ transit_routes           │
│  ├─ zhvi                     │
│  ├─ market_heat_index        │
│  ├─ cbsa_*                   │
│  ├─ user_*                   │
│  └─ geocode_cache            │
└───────────────┬──────────────┘
                │
┌───────────────▼──────────────────────────────────────────────────────┐
│ LLM + observability                                                  │
│  ├─ llama-server / Ollama (default: llama-server)                    │
│  ├─ Phoenix OTEL tracing + UI (optional local collector)             │
│  └─ Prometheus-compatible metrics                                    │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites

- Python 3.12+
- `llama-server` (llama.cpp) installed and running, or Ollama as an alternative
- Phoenix is optional. When `PHOENIX_ENABLED=true`, the app starts a local Phoenix server automatically on `http://127.0.0.1:6006` if that port is available.
- Internet access is needed for Nominatim geocoding when sold-home addresses or bike-route endpoints are not already cached.
- [Commute times](#commute-times) call free public routing servers (OSRM) unless you run your own; nothing else in the app needs a key or an account.

---

## Quick Start

### 1. Clone / place files

```
real_estate_app/
├── main.py
├── config.py
├── setup_data.py
├── requirements.txt
├── .env.example
├── agents/
├── db/
├── services/
├── static/
├── observability.py
└── data/
    ├── redfin/       ← drop Redfin CSV exports here
    ├── sold/         ← drop sold-homes CSV files here
    ├── nri/          ← NRI_CensusTracts_Prod.shp or NRI_Table_CensusTracts.csv
    ├── census/       ← DECENNIALPL2020.P1-Data.csv, DECENNIALPL2020.P1-2026-03-25T232220.csv, list1_2023.xlsx
    ├── crime/        ← one folder per city, e.g. crime/chicago/, crime/pittsburgh/
    ├── bike/         ← BikePGH route layers by city
    ├── fta/          ← FTA ridership, safety time series, and National Transit Map routes
    ├── tiger/        ← Census ZCTA5 and Place boundary files
    ├── shapefiles/   ← TIGER/Line tract shapefiles (optional but recommended)
    └── chroma/       ← vector DB working files
```

### 2. Install dependencies

```bash
cd real_estate_app
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

Or, with [uv](https://docs.astral.sh/uv/), skip the manual venv entirely — `uv.lock` pins the same
environment, and `uv` creates `.venv` for you:

```bash
uv sync --frozen
```

### 3. Copy environment defaults

```bash
copy .env.example .env    # Windows
# cp .env.example .env    # Mac/Linux
```

The project reads `.env` via `pydantic-settings` and includes defaults for:
- local `llama-server` or Ollama-backed LLMs
- model timeout and token caps
- Phoenix observability endpoint
- app host/port
- resilience and limits: model retries and circuit breaker, how many chat turns run at once and for how long, SQL
  timeout and row cap, the SQL contract mode (see [Agent Architecture §12](AGENT_ARCHITECTURE.md#12-resilience-verified-sql-scoped-queries-and-bounded-turns)
  and `.env.example`)
- preference retention, suggestion thresholds and whether confirmed preferences may fill an unstated area
  (see [Preferences](#preferences))

All settings are optional. The defaults in `config.py` point at a local
`llama-server` on port `8080`, Phoenix on port `6006`, and the database and
data directories under this repository.

### 4. LLM: run `llama-server` (default)

This repository is configured to use `llama-server` (from the `llama.cpp`
project) as the primary local LLM endpoint. Example:

```bash
llama-server -hf DuoNeural/Gemma-4-26B-A4B-it-GGUF:Q3_K_M \
  -ngl 999 -c 28672 -fa on --cache-type-k q8_0 --cache-type-v q8_0
```

```
llama-server -hf unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL -c 24576 \
  --cache-type-k q8_0 --cache-type-v q8_0 -ngl -1 -fa on --port 8080
```

```
llama-server -hf unsloth/GLM-4.7-Flash-GGUF:UD-IQ3_XXS --alias glm-4.7-flash --host 127.0.0.1 --port 8080 -c 28672 -ngl 999 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --parallel 1 --repeat-penalty 1.0
```

If you prefer Ollama, it remains supported as an alternative. Update the relevant
settings in `.env` / `config.py` and run:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
ollama serve
```

> The app defaults to `nomic-embed-text` for embeddings, even when using a
> separate local LLM server stack.

### 5. Place your data files

See **Data Sources** section below.

### 6. Load data

```bash
python setup_data.py
```

### 7. Run the app

```bash
python main.py
# or:
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser. The server binds to `127.0.0.1` by default; set
`APP_HOST=0.0.0.0` in `.env` only when another device must connect.

---

## Data Sources

The authoritative table of every built-in source — its latest-data link, target table and refresh behavior — is generated from `services/data_sources.py` in [docs/REFERENCE.md § Data sources](docs/REFERENCE.md#data-sources). Every listed source can be refreshed from `/data` → **Data sources**: open the source, use its download link, then upload the file. The upload stages the file, runs the same loader as `setup_data.py`, and upserts by the table's primary key; full-snapshot sources replace their table. Redfin marks houses missing from a refreshed export as removed from favorites; sold-homes and crime drop rows no longer present in the refreshed file.

### Recent data-source improvements

The app includes a built-in data-source registry and a Data page upload flow for refreshing files without changing the normal `python setup_data.py` workflow. The source details distinguish direct downloads from portals that require choosing a file; Chicago and Buffalo have direct CSV links, while Chicago's endpoint defaults to a 1,000-row limit. Refreshes validate replacement files before overwriting existing data, with rollback coverage for Census, NRI, sold homes, crime, and bike sources. Append-vs-replace behavior is handled for multi-file sources, and Redfin refreshes record houses missing from a reused export in house history.

The "Add a dataset" workflow recognizes known source schemas and upserts into the matching table. Upload prechecks are declared per source in the registry, with contract tests guarding required validation for shared append tables. The Data page also offers an on-demand concurrent link-health check; a reachable portal does not guarantee its file schema is unchanged, so upload validation and rollback remain important. Crime-source schemas may drift over time, particularly for Pittsburgh, Indianapolis, and Minneapolis. The Commute table's catalog and semantic-query registration have also been restored. In November 2026, Federal Transit Administration (FTA) and Bureau of Transportation Statistics (BTS) national transit datasets were integrated, adding monthly ridership, safety & security time series, and 76,000+ National Transit Map route geometries along with multimodal shortest path transit routing.

### Redfin Favorites (required to see houses on the map)

1. Go to Redfin → My Redfin → Favorites (or Saved Searches)
2. Export to CSV
3. The app expects columns including `lat`/`lon`, `address`, `city`, `state`, `zip`, `price`, `beds`, `baths`, `sqft`, `status`
4. If you already have Walk/Bike/Transit scores, include them as `walk_score`, `bike_score`, `transit_score`
5. Drop the CSV into **`data/redfin/`**

You can drop multiple CSV files (e.g. one per city).

### FEMA National Risk Index (highly recommended)

1. Go to: https://www.fema.gov/about/openfema/data-sets/national-risk-index-data
2. Download the tract-level data package
3. The project prefers the shapefile version at **`data/nri/NRI_CensusTracts_Prod.shp`**
4. The CSV fallback is also supported at **`data/nri/NRI_Table_CensusTracts.csv`**

### Census Tract Populations

1. Go to https://data.census.gov
2. Search for table **DECENNIALPL2020.P1**
3. Filter: Geography → Census Tracts → All States → All Tracts
4. Download → Save as **`data/census/DECENNIALPL2020.P1-Data.csv`**

### MSA Populations

1. Same table **DECENNIALPL2020.P1** on data.census.gov
2. Filter: Geography → Metropolitan Statistical Areas → All MSAs
3. Download → Save as **`data/census/DECENNIALPL2020.P1-2026-03-25T232220.csv`**

### CBSA County Crosswalk (needed for MSA-level NRI queries)

1. Go to: https://www.census.gov/geographies/reference-files/time-series/demo/metro-micro/delineation-files.html
2. Download the current crosswalk and store it under **`data/census/`** as a file like **`list1_2023.xlsx`** or a CSV equivalent; the app accepts `list*.xlsx`, `list*.xls`, and `list*.csv` variants.

### Census Tract Shapefiles (optional, for fast tract-FIPS assignment)

Without shapefiles, the app uses the Census Geocoder API to resolve each house's census tract — this is slow (~0.15s per house). With shapefiles it's instant.

1. Go to: https://www.census.gov/cgi-bin/geo/shapefiles/index.php
2. Select: Year = 2020 → Layer = Census Tracts → Select your states
3. Unzip into **`data/shapefiles/`** (one or multiple states)
4. Re-run: `python setup_data.py --resolve-tracts`

### Census ZCTA5 and Place boundaries

The boundary layers live under **`data/tiger/`**. Both the original Census `.zip` and an extracted `.shp` set are accepted, and discovery also checks any top-level folder under `data/` whose name contains `zcta` or `place` (for example an extracted `data/cb_2025_us_place_500k/`), so a national download does not have to be moved. The loader reprojects EPSG:4269 to EPSG:4326 and stores GeoJSON plus bounding boxes for the map. For Places, the national cartographic file is the fastest route to nationwide coverage; its polygons are generalized, so route-overlap lengths differ slightly from full TIGER/Line geometry, while land and water area still come from the Census ALAND/AWATER attributes. When files overlap, the newest Census vintage year wins, then full TIGER/Line over the cartographic file, then the newest file; a zip and its extracted copy are read once.

- **ZCTA5 (national):** https://www2.census.gov/geo/tiger/TIGER2026/ZCTA520/tl_2026_us_zcta520.zip (about 505 MB)
- **Place (all states in one file):** https://www2.census.gov/geo/tiger/GENZ2025/shp/cb_2025_us_place_500k.zip (about 22 MB). This is the Census Cartographic Boundary File at 1:500,000, generalized for mapping; per-state TIGER/Line files such as https://www2.census.gov/geo/tiger/TIGER2026/PLACE/tl_2026_42_place.zip remain available when full boundary precision matters.

Run `python setup_data.py --only tiger` for both, or `--only zcta` / `--only places` separately. The ingested tables are `zcta_boundaries` and `place_boundaries`; route overlaps are materialised in `bike_route_zctas` and `bike_route_places`, so route counts stay distinct when a route crosses a boundary. Both layers appear in the Data model, ontology, map layer panel, and Data sources page, where uploading a replacement zip refreshes/upserts the table. A ZCTA is the Census Bureau's statistical ZIP service-area approximation, not an exact USPS ZIP delivery boundary.

### BikePGH route data (optional but required for local bike routing)

The route planner uses the locally ingested BikePGH network from the DuckDB `bike_routes` table and its source data under `data/bike/`.

- `data/bike/Bike Lanes/`
- `data/bike/Pittsburgh/`

If those files are present, the app can answer route questions like:
- “Is there a bikeable route from Mount Washington to Point State Park?”
- “Find a safe bike route from A to B”

No external road-routing engine is used for the route graph itself; the service only geocodes place names with Nominatim.

### Federal Transit Administration (FTA) Data (Transit ridership, safety & National Transit Map)

The app ingests national transit data from the Federal Transit Administration (FTA) and Bureau of Transportation Statistics (BTS) located under `data/fta/`. Download the latest releases from the [FTA Safety & Security Time Series](https://www.transit.dot.gov/ntd/data-product/safety-security-time-series-data), [FTA Raw Monthly Ridership](https://www.transit.dot.gov/ntd/data-product/monthly-module-raw-data-release), and [BTS National Transit Map](https://www.bts.gov/national-transit-map); the same three sources are listed on `/data` → Data sources for upload and upsert.

- **Safety & Security Time Series**: `data/fta/S&S Time Series-July 2026_261102.xlsx`
  - Monthly threshold-adjusted safety incidents, collisions, derailments, transit worker assaults, fatalities, and injuries across US transit agencies and modes (2014–2026; 24,888 records).
- **Monthly Raw Ridership**: `data/fta/September 2026 Raw Monthly Ridership (no adjustments or estimates)_261102.xlsx`
  - Unadjusted monthly Unlinked Passenger Trips (UPT) by transit agency, mode (bus, heavy rail, light rail, commuter rail, trolleybus, etc.), and service type (2002–2026; 369,310 unpivoted records).
- **National Transit Map Routes**: `data/fta/connections/National_Transit_Map_Routes.shp`
  - Nationwide geospatial shapefile of 76,000+ transit routes across all participating US transit agencies with 2D LineString/MultiLineString geometries and precomputed spatial bounding box coordinates.

Ingested into DuckDB as:
- `transit_agencies`: Agency directory (2,359 agencies) with NTD IDs, names, city, state, reporter types, and primary modes.
- `transit_ridership`: Unpivoted monthly time series for ridership trend queries and cross-agency comparisons.
- `transit_safety`: Monthly incident, collision, derailment, worker assault, fatality, and injury metrics.
- `transit_routes`: Spatial route geometries with precomputed bounding coordinates, route short/long names, types, and agency links.
- `transit_route_zctas`: Route linework intersected with national Census ZCTA5 boundaries; one row per positive-length overlap, with metres and the route's overlapping fraction.
- `transit_route_places`: The same route-to-boundary bridge for Census Places. Coverage follows the installed Census Place layer; generalized cartographic polygons can shift overlap lengths.

Refreshing ridership also rebuilds `transit_agencies` from the workbook's Master sheet; safety and routes are loaded as full snapshots. A route refresh rebuilds both route bridges, and a ZCTA/Place refresh rebuilds its matching bridge. Run `python setup_data.py --only transit` to ingest or refresh these datasets, or download and upload each file from `/data` → Data sources. If a boundary layer is missing, the bridge is left untouched rather than cleared. A route that only touches a boundary is not counted as serving it.

FTA geography has deliberate limits: ridership and safety are reported by agency, mode, service type and month/year, never by individual route; `hq_city` is an agency headquarters, not a service area; and 516 route NTD IDs in the National Transit Map do not match the current FTA agency master (9,378 route features). Route-only counts remain valid, but agency attribution for those features is unavailable without an external crosswalk.

### Sold Homes (optional)

- Drop CSV files with sold home data into **`data/sold/`**
- Required columns: `address`, `lat`, `lon`, `sold_price`, `sqft`, `sold_date`
- Optional: `list_price`, `beds`, `baths`

### Zillow Home Value Index — ZHVI (optional)

1. Go to: https://www.zillow.com/research/data/
2. Data Type: **ZHVI** → pick any geography (Zip, Neighborhood, City, Metro, County, or State) and a home type/tier — **Smoothed, Seasonally Adjusted ($)** is the typical choice
3. Drop the CSV into **`data/zhvi/`**

You can drop more than one geography-level file at once (e.g. a Zip-level export alongside a Metro-level one) — they all load into the same `zhvi` table, distinguished by `region_type`.

Every row also gets an `msa_code` (CBSA code) resolved at load time — from `region_name` for metro-level rows, or from the row's own `metro` column otherwise — using the same CBSA-name matcher `census_msa` is built from (see **CBSA Crosswalk** above; load that first if you want metro-level matching to work). Zip-level `region_name` is normalized to a clean 5-digit zip, matching how `houses.zip` is normalized on load, so a house always joins to its ZHVI series with a plain equality — no fuzzy string matching at query time.

This is what backs the **ZHVI-Adjusted Estimate** in House Chat's price-estimate tool: last recorded sale price × ZHVI growth since that sale, using the most granular geography with coverage — ZIP first, falling back to metro (via `msa_code`), then state, only when a tier has no data at all for that house's location (see `db/duckdb_store.py::get_zhvi_price_estimate`).

### Zillow Market Heat Index (optional)

1. Go to: https://www.zillow.com/research/data/
2. Data Type: **Market Heat Index** → pick any geography
3. Drop the CSV into **`data/market_heat_index/`**

Same multi-file/multi-geography handling, zip normalization, and `msa_code` resolution as ZHVI above. Higher `heat_index` values indicate a hotter, more seller-favorable market.

### Crime Data (optional, powers the "Crime" map layer)

Every city publishes crime data differently — different columns, different
offense vocabularies, sometimes different file formats entirely. Rather than
teach the app one format, each city gets its own small parser (see
`services/crime_sources.py`); currently supported:

**Baltimore · Boston · Buffalo · Chicago · Indianapolis · Minneapolis · Philadelphia · Pittsburgh**

1. Download the city's open-data crime/incident export (.csv or .xlsx — most
   city data portals offer both) — typically named something like "Crime
   Incidents", "Part 1 Crime", or "Police Blotter"
2. Drop it in **`data/crime/<city>/`**, e.g. `data/crime/chicago/crimes_2024.csv`
   — the folder name must match one of the city keys above (lowercase)
3. You can drop multiple files per city (e.g. one per year) — they're all
   read and combined
4. Run `python setup_data.py --only crime`

Each incident is classified into a standardized category (Homicide, Robbery,
Burglary, Theft, ...) and assigned a **severity weight from 1–10** — see
`services/crime_taxonomy.py` for the full category list and the reasoning
behind the weights. The "Crime" map layer's heatmap intensity is driven by
this weight, not raw incident count, so a block with a few thefts doesn't
outweigh a block with one assault. The weights are a plain, editable Python
list — tune them to your own judgment if the defaults don't match how you'd
weigh things.

To cover a city that isn't listed above, add a new parser class to
`services/crime_sources.py` (subclass `CrimeParserBase`, following the
pattern of the existing city classes) and register it — no changes needed
anywhere else.

---

### Commute (optional, needs a work location)

Drive, bike and walk times from every house to your work address, computed with free OpenStreetMap
routing. Nothing to download: set the address in the sidebar's **Commute** tab. See
[Commute times](#commute-times) for what is sent where and how to self-host the routing server.

## Usage Guide

### Map

- **Colored markers** by status:
  - 🔵 Blue = Active
  - 🟡 Yellow = Pending
  - 🟣 Purple = Contingent
  - 🟢 Green = Pre-Market
- **Click any marker** to open the sidebar
- **Map Layers panel** (top-right): **Houses** is on by default; turn on any combination of **Crime**, **Sold Homes**, **Bike Routes** and **Commute time to work** alongside it, plus at most one **area** fill (**Risk (NRI)** or **Population** — picking one turns the other off, since two overlapping fills would just hide one under the other). See [Map layers](#map-layers) for how this list is built and what a new dataset from the Data page adds to it automatically.
- **Bike route planner**: a control on the map lets you enter a start and end location and route using the local BikePGH network. Resulting route geometry is drawn directly on the map and in chat responses when applicable.

### House Sidebar

| Tab | Contents |
|-----|----------|
| **Details** | Price, beds/baths/sqft, livability scores, NRI summary |
| **Risk** | Full NRI breakdown — 18 hazards, composite score, percentile, EAL |
| **Commute** | Commute profiles, destination routes (bike, transit, walk, drive), elevation profiles, and commute scores |
| **Chat** | AI agent for this house — pricing, risk Q&A, description analysis |
| **Docs** | All stored text/photos; upload new photos |
| **💬 General** | Opens the app-wide General Chat agent in the sidebar (cross-city queries, comps, market data, routing) |

### House Chat — Example Conversations

```
User: <pastes Redfin/Zillow description>
Agent: Thanks — I've saved that to the knowledge base. How can I help?

User: Estimate a fair price for this house
Agent: [runs price estimator: active/sold comps in the tract, nearby listings, and — if this
        house has a recorded sale and ZHVI data is loaded — its last sold price grown forward
        by ZIP/metro/state ZHVI appreciation since that sale]

User: How bad is the flood risk here?
Agent: [fetches NRI, explains RFLD_RISKS score and EAL in plain language]

User: What's the crime like in this neighborhood?
Agent: [queries crime_incidents for this house's crime_city, summarizes by category and severity]

User: Is the HOA fee reasonable?
Agent: [compares HOA against other houses in the same city]
```

### General Chat — Example Questions

- *"Among the top 50 metro areas by population, which have the lowest overall risk?"*
- *"Which of my saved houses has the best combined walk + transit score?"*
- *"Compare tornado risk between Dallas and Houston census tracts"*
- *"What's the median price/sqft across all my Austin houses?"*
- *"Which city has the most severe crime, weighted, not just the most incidents?"*
- *"Find a transit route from Shadyside to Highland Park"*
- *"Compare transit ridership and safety incidents between Pittsburgh PRT and Philadelphia SEPTA"*

### Thinking process — real-time agent steps

The **🧠 Thinking** button in the top bar opens a **Thinking Process** side panel that follows the agent while it
works on your question, then keeps the finished list on screen until you send your next message. The answer
itself still appears in the chat as usual.

![Thinking Process side panel next to a General Chat answer, showing Started, Query Planning, Data Model Retrieval, Code Generation, Code Execution, Answer Synthesis and result all completed](screenshots/15-llm-thinking-progress.png)

Each agent declares the steps it will run when the turn starts, so the panel never lists steps that do not run:

| Chat | Steps |
|---|---|
| General Chat | Query Planning → Data Model Retrieval → Code Generation → Code Execution → Answer Synthesis |
| House Chat | Property Analysis → Code Generation → Code Execution → Answer Synthesis |

The panel walks that list the way the turn advances: `●` marks the step running now, `✓` a finished step, `o` a
step still to come, and `✗` a step that failed (the badge then reads **Failed** instead of **Completed**). The
first entry starts as `● Starting` and becomes `✓ Started` as soon as the first real step begins; the last is
`result`, shown as `● result` while the answer is assembled and `✓ result` when the turn is done. A
code-generation retry appears as its own `Code Generation (Attempt 2)` entry, just before `result`.

Progress is delivered over Server-Sent Events (`GET /api/chat/progress/{turn_id}/stream`), with a
`GET /api/chat/progress/{turn_id}` snapshot the browser falls back to if the stream drops. Both chat endpoints
accept an optional `turn_id`; the browser generates one per message.

---

## Preferences

The **✨ Preferences** button in the top bar opens a review panel for what the assistant has learned from
your own use. It is not an automatic profile: the panel shows evidence and suggestions, and nothing is
applied until you confirm it. The implementation is documented in
[Agent Architecture §14](AGENT_ARCHITECTURE.md#14-preferences-review-first-personalization).

**What can be learned**

- **Filters** — a recurring city, ZIP, price ceiling, bedroom/bathroom count, square footage, commute
  limit or Walk Score.
- **Themes** — subjects you return to, such as walkability, crime & safety, natural hazard risk or market
  conditions.
- **Data layers** — commute, market & valuation, Census demographics, transit and similar layers.
- **Shortlist** — patterns across the homes you actually heart (at least two saved homes).
- **Tolerance** — when your confirmed price ceiling or commute limit is below at least two homes you
  hearted. The card lists those homes and their values; **Confirm** raises the limit, and **Not now**
  dismisses it.
- **Combinations** — a recurring bundle of filters, themes and layers, plus a one-line search profile.
- **Profile facts** — the few explicit facts that transfer between searches, starting with the work
  location from the Commute tab.

Evidence comes from typed query plans and tool results (never a free-text sentiment scan), plus favorites,
house views, layer toggles, route requests and commute changes. A refusal, an empty result or a failed
turn is not treated as evidence.

**Reviewing**

- **Suggested** — shows why a pattern was noticed, its occurrences and sessions, and **Confirm** / **Not now**.
- **Confirmed** — durable decisions. **Reset** drops one and lets the evidence speak again.
- **Shortlist** — patterns derived from the homes you hearted.
- **Profile** — explicit facts, with **Forget** for one fact.
- **Dismissed** — cooling-off suggestions, with **Try again**.

**Forget all** removes learned signals, preferences and profile facts. Saved homes stay on the map; the
shortlist is re-derived from those hearts, so the panel and the map cannot disagree.

**Access.** Every route that reads or writes personal signals requires an owner bearer token: the house
map and detail, favorites, descriptions and photos, the Commute tab, both chat POST routes, bike and
transit route evidence, and the preference review API. The local UI receives the token automatically only
when it is opened at `localhost`, `127.0.0.1` or `[::1]` on this computer, or through a configured
loopback-only trusted proxy. The proxy is identified by its TCP address; `X-Real-IP` and other
forwarded headers are not trusted. A DNS name that points to `127.0.0.1` is refused, and so is a request
from another browser origin. Another client must send `Authorization: Bearer <token>`. If you open the
app from another device or host name, paste the token into the **Preferences** panel; the panel keeps it
for that browser tab. Set `OWNER_TOKEN` to choose the token, or leave it blank and the app generates one
at `data/.owner_token`. The server binds to `127.0.0.1` by default.

The chat progress stream and `/api/agent/status` stay open: they write no personal data, and the browser's
`EventSource` cannot send an `Authorization` header. The map-layer, NRI, ontology, jobs and dataset admin
routes also stay open because they serve shared catalog or server data, not personal signals. `/api/stats`
and `/metrics` require the owner token because they expose server and model-usage detail. A deployment
that exposes the server should protect the remaining shared-data routes separately.

**What changes in chat.** Confirmed preferences can appear as precedence-aware context in both agents'
prompts. A confirmed city or ZIP can also fill an *unstated* area on an individual-house ranking query.
The current request always wins, and a suggestion is never applied. Everything is stored locally in
DuckDB (`users`, `user_signals`, `user_preferences`, `user_favorites`, `user_profile_facts`); raw question
text is not stored as preference evidence. The learner is deterministic and idempotent — replaying a turn
cannot inflate a pattern.

Set `PREFERENCES_ENABLED=false` to disable the layer, `PREFERENCES_CAPTURE_ENABLED=false` to keep the
panel but stop learning, and `PREFERENCES_APPLY_DEFAULTS=false` to prevent even the narrow area default.
Retention and thresholds are configurable; see `.env.example`.

---

## Reloading Data

After adding new CSV files, re-run:

```bash
python setup_data.py --only redfin    # just Redfin
python setup_data.py --only sold      # just sold homes
python setup_data.py --only crime     # just crime data
python setup_data.py --only zhvi              # just Zillow Home Value Index
python setup_data.py --only market_heat_index # just Zillow Market Heat Index
python setup_data.py --only bike      # just BikePGH route data
python setup_data.py --only transit   # FTA ridership, safety, and transit routes
python setup_data.py --only tiger     # TIGER ZCTA5 + Place boundaries
python setup_data.py --only zcta      # TIGER ZCTA5 boundaries only
python setup_data.py --only places    # TIGER Place boundaries only
python setup_data.py --only census    # CBSA crosswalk + tract/MSA populations
python setup_data.py --only geocode   # retry pending sold-home geocodes
python setup_data.py --only match     # link sold records to houses
python setup_data.py --only repair    # repair X-coded MSA codes
python setup_data.py --only sold --no-geocoding  # load sold data without network geocoding
python setup_data.py --resolve-tracts # resolve missing house tract FIPS values
python setup_data.py                  # everything
```

The vector database (ChromaDB) grows automatically as you paste descriptions in chat.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Map shows no houses | Run `setup_data.py`, check `data/redfin/*.csv` exists |
| NRI data missing | Download the NRI shapefile or CSV into `data/nri/` (preferred: `NRI_CensusTracts_Prod.shp`; fallback: `NRI_Table_CensusTracts.csv`) |
| Tract FIPS not resolved | Run `python setup_data.py --resolve-tracts` |
| Chat says "I couldn't generate a response" | Make sure `llama-server` is running (or Ollama if you chose that stack) |
| Embedding errors | If using Ollama embeddings: pull `nomic-embed-text` with `ollama pull nomic-embed-text`. If using another embedding provider, configure accordingly. |
| Slow tract resolution | Add TIGER/Line shapefiles to `data/shapefiles/` |
| "Crime" layer is empty | Confirm `data/crime/<city>/` has files for a city your map view overlaps, then `python setup_data.py --only crime` |
| Asking about home values or market temperature gets no data | Confirm `data/zhvi/` / `data/market_heat_index/` have Zillow CSVs, then `python setup_data.py --only zhvi` / `--only market_heat_index` |
| "NRI" layer is empty / shows a warning | It needs both tract *geometry* (from the NRI shapefile, or TIGER/Line shapefiles in `data/shapefiles/`) and tract *attributes* (`python setup_data.py --only nri`) — the layer's warning message says which is missing |
| Chat says a question "could not be answered from the loaded data", or asks which place you mean | That is a deliberate, specific answer, not an error: it says why (an ambiguous name such as "Portland", a topic the data does not hold such as income, a metro whose county list or tract geometry is missing). Add the state ("Portland, ME"), load the missing data, or run `python scripts/diagnose_msa.py` for unresolved metros. See [Agent Architecture §11.5](AGENT_ARCHITECTURE.md#11-answer-routing-derived-measures-and-non-answers). |
| Phoenix is unavailable | Set `PHOENIX_ENABLED=false` to run without tracing, or start it manually with `python -m phoenix.server.main serve` |
| Running the tests (or the app) while Phoenix is not running used to take minutes | Fixed: spans are exported from a background thread (`PHOENIX_BATCH_EXPORT=true`, the default), so a missing collector costs nothing per request. The test fixtures also switch tracing off; set `PHOENIX_ENABLED=false` for your own test runs if they do not. |
| Chat answers with "(The language model service is not responding ...)" or HTTP 503 | The model server is down or unreachable. Questions the app can answer without a model (place lookups, land area / density) still work and are labelled as retrieved without one. Start `llama-server`; the app retries by itself after `LLM_BREAKER_COOLDOWN_S`. `GET /api/agent/status` shows the breaker and how many turns are running. |
| Chat returns HTTP 503 "busy" or 504 "took too long" | 503: more turns were waiting than `AGENT_MAX_CONCURRENT_TURNS` allows for longer than `AGENT_QUEUE_TIMEOUT_S`. 504: a turn exceeded `AGENT_TURN_DEADLINE_S` and was stopped at its next step. Both are limits, not failures; raise them in `.env` if your hardware is slow. |
| Logs show "SQL contract violated: ..." | The model's SQL was rejected by the structural check (an unapproved join, a missing entity/scope filter, a cross product, a file/system access). The message says what is acceptable and the agent repairs the statement automatically; see [§12.2](AGENT_ARCHITECTURE.md#122-the-plan-contract). Set `SQL_CONTRACT_MODE=warn` to log instead of reject (safety checks always reject). |
| Bike route returns no route | Confirm BikePGH layers were loaded with `python setup_data.py --only bike`; the router does not fall back to an external road-routing service |

---

## Commute times

Say where you work and the app estimates how long each house is from it by car, bike and on foot,
shows the minutes on the map, and lets both chats rank houses by commute. Free and open only: no API
keys, no accounts, no credits.

> Unlike the BikePGH route planner (which is fully local), commute times **do** call an external
> routing service: OSRM. Read [Privacy](#privacy-and-self-hosting) below.

### Set it up

1. Select a house and open the **Commute** tab.
2. Type your work address (or coordinates such as `40.4406, -79.9959`), or choose **Click the map instead**.
3. The address is looked up and every house is computed in the background (a progress bar shows). A new
   house, or a new work location, is computed the same way.

Prefer configuration? Put `WORK_ADDRESS=...` in `.env` and run `python setup_data.py --only commute`. The full
data load (`python setup_data.py`) also computes commutes whenever a work location exists.

### What you get

- **Commute tab**: for the selected house, one bar per mode (drive, bike, walk; transit if configured) with minutes
  and miles. Colors follow *your* limit ("My maximum commute"): green up to two-thirds of it, amber up to it, red beyond.
- **Map layer**: tick **Commute time to work** in the Map Layer control. Each pin shows its minutes, houses over your
  limit turn red and fade (the one you have open never fades), and your work location is marked.
- **General Chat**: `house_commute` is a built-in catalog table, so questions such as *"Which houses have the shortest
  commute?"*, *"Which house has the longest bike commute?"* or *"What is the average commute distance?"* are planned
  and answered like any other. Mode phrases win over the generic word "commute" (a declared `overrides`, see the
  architecture doc).
- **House Chat**: *"How long is the commute from here?"* calls `get_commute_info()`.

### Free services used

| What | Service | Notes |
|---|---|---|
| Work address to coordinates | US Census geocoder, then OpenStreetMap Nominatim | one lookup per change; Nominatim's usage policy is followed (identifying `User-Agent`, at most 1 request/second) |
| Drive | OSRM public demo server (`router.project-osrm.org`) | no key |
| Bike, walk | OSRM on `routing.openstreetmap.de` (FOSSGIS) | no key |
| Transit (optional) | **your own** OpenTripPlanner over a GTFS feed | off unless `OTP_BASE_URL` is set |

### How to read the numbers

Drive, bike and walk are **free-flow estimates**: OpenStreetMap roads, house to work, with no traffic, no signal
timing and no time-of-day effect, so drive times are best-case. `COMMUTE_DRIVE_FACTOR` (for example `1.3`) applies a
rough rush-hour allowance to drive only. Walking is not estimated beyond ~6 straight-line miles, cycling beyond ~30,
driving beyond ~250 (the tab says "too far to walk"). Requests are batched (about 90 houses per request) and spaced by
`OSRM_MIN_INTERVAL_S` to stay within the public servers' fair use.

### Privacy and self-hosting

Your work location and each house's coordinates are sent to the routing servers above (public by default); the tab
lists exactly which. To keep them private, run OSRM yourself (any container runtime works: Docker Engine, Podman).
The extracted files are specific to a profile, so use one folder per profile:

```bash
# car profile, Pennsylvania extract from Geofabrik (repeat with bicycle.lua / foot.lua in their own folders)
mkdir osrm-car && cd osrm-car
wget https://download.geofabrik.de/north-america/us/pennsylvania-latest.osm.pbf
docker run -t -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend osrm-extract   -p /opt/car.lua /data/pennsylvania-latest.osm.pbf
docker run -t -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend osrm-partition /data/pennsylvania-latest.osrm
docker run -t -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend osrm-customize /data/pennsylvania-latest.osrm
docker run -t -p 5000:5000 -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend \
  osrm-routed --algorithm mld --max-table-size 1000 /data/pennsylvania-latest.osrm
```

Then in `.env` (bike and walk servers on ports 5001 and 5002 in the same way):

```
OSRM_DRIVE_URL=http://localhost:5000
OSRM_BIKE_URL=http://localhost:5001
OSRM_FOOT_URL=http://localhost:5002
OSRM_MIN_INTERVAL_S=0
OSRM_TABLE_MAX=500
```

The tab then reports "your server" and no longer says coordinates leave your machine (only the address lookup still does).

### Transit (optional, experimental)

OpenTripPlanner is free and open source, but no hosted instance exists for arbitrary use, so transit is off by default.
To enable it: download your agency's GTFS feed and an OpenStreetMap extract, build and serve an OpenTripPlanner 2.x
graph, and set `OTP_BASE_URL=http://localhost:8080`. The app asks its GTFS GraphQL API (`OTP_API=rest` selects the
legacy REST API) for a weekday-morning trip (`COMMUTE_DEPART_TIME`, default `08:00`). **This path is exercised only
against a mock OpenTripPlanner in the tests.** Check a few itineraries against your own instance before relying on it.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `WORK_ADDRESS` | empty | optional default; the Commute tab saves the real value in the database |
| `COMMUTE_MODES` | `drive,bike,walk` | modes to estimate (`transit` turns on with `OTP_BASE_URL`) |
| `OSRM_DRIVE_URL`, `OSRM_BIKE_URL`, `OSRM_FOOT_URL` | public servers | one OSRM server per profile |
| `OSRM_MIN_INTERVAL_S`, `OSRM_TIMEOUT_S`, `OSRM_TABLE_MAX` | `1.0`, `25`, `90` | politeness delay, timeout, sources per request |
| `COMMUTE_DRIVE_FACTOR` | `1.0` | multiplies drive time (`1.3` is a rough rush hour) |
| `OTP_BASE_URL`, `OTP_API`, `COMMUTE_DEPART_TIME` | empty, `graphql`, `08:00` | optional transit |
| `NOMINATIM_EMAIL`, `NOMINATIM_USER_AGENT`, `NOMINATIM_COUNTRYCODES` | empty, app name, `us` | Nominatim etiquette and scope |

### Limits

- One work location (a second workplace is a natural extension: the table is keyed by house).
- House to work only, free-flow, no time of day. There are no isochrones: OSRM has no isochrone endpoint.
- Houses need coordinates; houses without them are skipped and counted.
- Changing the work location deletes its stored estimates; changing the modes, server URLs or drive factor marks them stale until the next run, and the tab offers **Recompute**.
- If a public server is unreachable or rate-limits you, the job finishes and lists which mode was missing and why
  (for example "Bike: no routes were returned (...)"); retry later or self-host.

---

## Map layers

The map has one toggle panel for every layer the app currently knows how to draw — built-in or added
through the [Data page](#the-data-page) — built the same way the SQL planner discovers what it can query:
by reading the live [catalog](#the-catalog-is-a-store), not a hardcoded list. `services/map_layers.py`
looks at each agent-visible table's actual columns and classifies it:

| A table has... | Becomes | Example today |
|---|---|---|
| `lat` + `lon` columns, few rows | a marker layer | (none yet at this size) |
| `lat` + `lon` columns, many rows | a heat layer, weighted by whatever numeric column looks most like a weight (`severity`, `score`...), else a uniform count | Crime, Sold Homes |
| a `geometry_json` column of line features | a line layer | Bike Routes |
| a `geometry_json` column of polygon features | its own fill, colorable by any numeric column | (whatever you upload with its own shapes) |
| a `tract_fips`-keyed relationship to `nri_tracts`/`census_tracts`, no geometry of its own | a choropleth on the **same shared tract polygons** `services/geo_utils.py` already loads, colored by any numeric column | Risk (NRI), Population |
| none of the above | not a map layer (still fully queryable in chat) | `house_snapshots`, `census_msa`, `cbsa_counties` |

Approve a new dataset on the Data page and, on your next visit to the map, it is already in this list —
nothing to wire up. The two tests proving this end to end
(`tests/test_map_layers.py::test_a_dataset_linked_to_nri_tracts_becomes_a_choropleth_with_no_code_change`
and `...test_an_uploaded_polygon_dataset_becomes_a_fill_layer_with_no_code_change`) upload a CSV and a
GeoJSON respectively and assert the resulting layer appears with no line of `map_layers.py` naming either
one.

### Combining layers: what's allowed, grounded in your own database

Two layers **conflict** only when they would draw a solid fill over the same space — stacking two of those
mostly just hides one under the other, so the panel keeps at most one **area** fill active (a radio group,
not a rule you have to remember) and turning one on turns the other off automatically. Everything else
(markers, heat, lines) draws as distinct glyphs rather than solid coverage, so any number of them combine
with each other and with the one active fill.

Loading your `data/real_estate.duckdb` and asking `services.map_layers.describe_layers()` what it finds
gives a concrete, current answer rather than a hypothetical one — this is exactly what
`tests/test_map_layers.py::test_real_database_layer_inventory_and_fill_exclusivity` asserts against a copy
of your file:

| Layer | Kind | Group | Notes |
|---|---|---|---|
| Houses | markers | — | always available; the only layer on by default |
| Risk (NRI) | choropleth | **area** (pick one) | 24 hazard/score columns to color by; defaults to `risk_score` |
| Population | choropleth | **area** (pick one) | shares Risk's tract polygons, so the two are mutually exclusive |
| Crime | heat | overlay | weighted by `severity_weight` (769,286 rows); filter by year dropdown or animate across years with a constant density scale |
| Sold Homes | heat | overlay | uniform count (no weight-like column on this table) |
| Bike Routes | lines | overlay | its own overlap-resolution logic, unchanged (see below) |
| Transit Routes | lines | overlay | 76,000+ nationwide routes from National Transit Map; draws as blue lines (`#2563eb`) with route names, types, and agency details |
| Commute time to work | decoration on Houses | overlay | needs a work location set in the Commute tab |

Not shown, on purpose: `bike_lanes` is a real, populated-looking table left over from before this catalog
existed, but it was never registered through the Data page, so — like anything outside the catalog — the
map (and chat) correctly doesn't know about it; `geocode_cache` is marked internal
(`agent_visible: false`); `house_snapshots`, `house_commute`, `census_msa`, `cbsa_counties`, `transit_agencies`,
`transit_ridership`, and `transit_safety` have no coordinates or line/polygon geometry of their own, so they stay
fully queryable in chat without becoming a map layer. `transit_routes` carries linework geometry and is classified
automatically as a lines overlay layer.
map layer. `census_msa`/`cbsa_counties` (county/CBSA-level data) could become choropleths the same way NRI
and Population do; nothing in the real data currently links to them richly enough to be worth it, and
there's no bundled county/CBSA polygon source the way there is for tracts, so that stayed out of this pass.

### Bike Routes' own overlap resolution (unchanged)

BikePGH's raw data classifies some street segments under more than one category (e.g. "On Street Bike
Route" and "Bike Lane" for the same block). `services/map_layers.py::_canonicalize_bike_features` (moved
here from the old `services/layers.py`, logic untouched) resolves this by a fixed priority — protected lane
> bike lane > trail > bikeable sidewalk > sharrows > cautionary route > on-street route — so the map shows
one category per segment without editing the underlying data. `services/bike_routing.py`'s separate route
*planner* ("Find a bikeable route") imports the same priority table rather than keeping its own copy.

### Choropleth geometry

Both built-in choropleths, and any future tract-linked dataset, share whatever tract polygons
`services/geo_utils.py` already loads for house-to-tract assignment (the NRI shapefile's cache, or
TIGER/Line files under `data/shapefiles/`) — nothing new to configure. If that cache isn't present, both
choropleth options are listed but shown as unavailable, with the reason stated, exactly like the
onboarding page's own "Add census tract from coordinates" step when it hits the same gap.

---

## Adding New Data Sets

There are two ways in, and both end in the same place: rows in the **unified catalog**
(the `catalog_*` tables of `data/real_estate.duckdb`).

**From the browser, no code: the Data page** (`/data`, or *Data model* in the top bar). Upload a
file, describe it, review the links the system proposes, approve. Use this for CSV / Excel / JSON /
Parquet / GeoJSON / shapefile data. See [The Data page](#the-data-page).

**As a built-in source, in code**: for data you load with `setup_data.py`:

1. Add a new `load_xyz()` function in `services/data_loader.py`
2. Add a new table in `db/duckdb_store.py` -> `_ensure_schema()`
3. Add ONE `TableMeta` entry (description + notes on any non-obvious columns) to
   **`db/catalog_seed.py`**, plus one `Relationship` if it joins to an existing table. You do NOT
   need to write a new agent tool or teach the LLM a new SQL pattern: `query_database` plus the
   catalog is enough for the agent to work out how to query it, including joins.
4. Call `setup_data.py` to load it. The seed is copied into the catalog store on the next start
   (see [The catalog is a store](#the-catalog-is-a-store)).
5. **Check you did not break anything else** (this is what keeps adding the tenth dataset as safe as the second):
   `python -m db.catalog_lint` (no errors, no new warnings), then `python scripts/plan_battery.py --check`
   after adding two or three representative questions to `tests/plan_battery_queries.py`. Concepts need *specific*
   multi-word aliases (a bare word like "population" would stop every future dataset from using it), and a measure SQL
   cannot compute, a known-missing topic or place-like labels are declared in metadata, not in code - see
   [Agent Architecture §11](AGENT_ARCHITECTURE.md#11-answer-routing-derived-measures-and-non-answers).

`db/schema_catalog.py` is the single, unified view of what the agent knows about the data: live
introspection of the running database (so column names/types can't go stale) plus curated notes for
things no introspection can tell you: which columns are reliably populated, which joins need a
non-obvious expression, which tables need a default filter. `check_data_availability`,
`get_database_schema`, `setup_data.py`'s summary and the response validator's fallback message all
read from it, so there is nothing else to keep in sync when you add a table.

---

## The Data page

`http://localhost:8000/data` has two halves.

**The catalog map** (left) draws every table the agent can query as a card, grouped by area, with the
join relationships between them: grey = built in, blue = added by you, amber dashed = awaiting your
review; crow's foot = "many", bar = "one". Click a table or a link for its details; a link you approved
keeps the evidence it was approved on. Lanes are ordered to keep linked tables close together.

**The workbench** (right) is where data is added:

1. **Upload**: CSV/TSV, Excel (`.xlsx`/`.xls`, header row detected), JSON/JSON-lines, Parquet,
   GeoJSON, GeoPackage or a zipped shapefile (reprojected to EPSG:4326, geometry kept as GeoJSON like
   `bike_routes`). Files are read as text first so FIPS/ZIP/parcel IDs keep their leading zeros, and
   column names become safe identifiers (the SQL guards reject words like `update` or `load`; the
   original header is kept). Nothing enters the catalog yet: the data is staged as `stg_<id>`.
2. **Describe**: name, table name, what it holds, grain ("one row per census tract"), area, and per
   column a role, description, unit and *synonyms*, the way you would ask about it in chat
   ("walkability index"). Optional: **Draft with the local model** (see
   [Catalog model](#catalog-model-optional)) and **enrichments**: *Add census tract from
   coordinates* (point-in-polygon via `services/geo_utils.py`) or *Geocode addresses* (US Census
   geocoder via `services/geocoder.py`; cached in `geocode_cache`; capped per run).
3. **Find links**: deterministic, no LLM. Every column is tested against every agent-visible table in
   the catalog (including datasets you added earlier) after a small fixed set of value normalizations:
   zero-pad, first/last N characters, trim/upper/lower, and a case-insensitive comparison that
   normalizes both sides. Street addresses are also linked to `houses` with the same normalization
   tiers as sold-home matching.
4. **Review**: each proposal shows what a person needs to verify it: *your value -> after the rule ->
   the rows it lands on*, both match rates (your values found in the target; target rows covered by
   your data), fan-out, cardinality, the values that did **not** match, and warnings. Links that share
   a normalization are grouped. You can adjust cardinality, "preferred", and the note before approving.
5. **Approve**: the table first, then each link. Approval is ONE atomic catalog transaction: it creates
   the data table, registers the table, columns, concepts and entity domains, materializes any derived
   key column the link needs, registers the relationship together with its evidence, and reloads the
   in-memory catalog on commit. **General Chat and House Chat read the catalog on every turn, so the
   change is live immediately, with no restart.** A link can be **revoked** and a dataset **retired**
   at any time (the data table is kept, hidden from the assistant).

### What the two chats gain

- **General Chat**: the planner, both SQL validators, the availability report and the metadata
  retrieval read the live catalog, so the new table is queryable, its measures are found through the
  synonyms you gave, and a `USER-ADDED DATASETS` block joins the data-availability context.
- **House Chat**: a dynamic prompt section lists the datasets linked to houses, and a new approved
  function `get_linked_dataset_records(dataset="")` returns the rows linked to the open house by
  following the approved relationship graph (directly, or through `nri_tracts` / `census_tracts`).

### Safety properties

- Nothing reaches the agents before approval, and a link cannot be approved before its table.
- A derived key column is added only on approval, with exactly the SQL rule the examples showed.
- `geocode_dataframe` runs `UPDATE sold_homes ... WHERE sale_id = ?` whenever the frame has a `sale_id`
  column; the Data page always passes a non-existent `sale_id_col`, so uploaded data can never alter
  real sales.
- Uploaded values are data, not markup or instructions: the page renders with `textContent`, model
  prompts label the profile as data, and model output is schema-constrained, validated and reviewed.
- Component codes (county `001`, tract code `040100`) are not offered as join keys: they repeat across
  states.
- **Alias precedence**: if a new phrase extends an existing concept's phrase ("walkability index" over
  "walkability"), the new concept declares `overrides: [house_walk_score]`, so questions using the new
  phrase don't also pull in the old concept's tables and null-policy filter. It is disclosed at review.
  Existing concepts are untouched: a sweep of a query built from every built-in alias gives identical
  results before and after.

### Limits

- Single-user, local. DuckDB hands every thread its own cursor on the shared database
  (`db/duckdb_store.py`), so a request handler that only blocks is a plain `def` and runs in the API's worker
  pool - a slow map layer no longer stalls the chats. Dataset ingest (upload, profile, enrich, analyze) is
  offloaded explicitly, so a large parse holds neither the loop nor a request thread. Caps:
  `ONBOARDING_MAX_UPLOAD_MB`, `ONBOARDING_GEOCODE_ROW_CAP`, `ONBOARDING_API_ROW_CAP`, and
  `PHOTO_MAX_UPLOAD_MB` (10) for house photos.
- Uploads are hostile input: the client's filename is reduced to a sanitized basename (no traversal, no
  absolute paths, no Windows device names), the size is capped while streaming and a rejected upload leaves
  no partial file, and a photo's stored extension comes from the bytes Pillow decoded - not from the name or
  the declared Content-Type.
- Links are equality joins on normalized keys. Polygon layers are not modeled as spatial joins; for
  point data use *Add census tract from coordinates*. Text keys are matched exactly (after
  trim/case), not fuzzily.
- A published dataset is read-only in the UI; retire it and upload again to change it.
- Everything that takes longer than a request should is a background job. Uploading a dataset, enriching
  it, analysing it and reloading a built-in source answer `202` with a `job_id`; the page polls
  `GET /api/jobs/{job_id}` and shows the job's own progress message. A job keeps running if you close the
  tab, and one job of each kind runs at a time (a second request gets `409`). Jobs are in memory: they
  describe work in this process, not durable state - the catalog transaction the work commits is the
  durable part.
- Map-layer metadata (the per-table `COUNT(*)` behind the layer panel) is cached per catalog version and
  dropped when a source is reloaded, so panning the map no longer re-counts 740,679 crime rows per request.
- Back up the database with `python scripts/db_backup.py backup` (checkpoint, copy, verify). `list`,
  `verify` and `restore` cover the rest; `restore` refuses while the app holds the file and keeps the
  replaced database as `<name>.pre-restore-<timestamp>.duckdb`. Shutdown runs `CHECKPOINT`, and
  `GET /api/stats` reports `wal_recoveries` so a silent WAL recovery is visible.

---

## The catalog is a store

Built-in sources and datasets added on the Data page are the same kind of object. The catalog lives
in the application's own DuckDB file:

| Table | Holds |
|---|---|
| `catalog_tables`, `catalog_columns` | tables, grain, hints, per-column notes (role, unit, original header) |
| `catalog_relationships` | the join graph, with the evidence each link was approved on |
| `catalog_concepts` | semantic concepts: aliases, operations, filters, `overrides` |
| `catalog_entity_domains` | values recognized inside questions |
| `catalog_meta`, `catalog_audit` | a version counter that changes on every change; who changed what |
| `catalog_datasets`, `catalog_proposals` | the *workflow*: what was uploaded and what awaits review |

`origin` (`builtin` / `upload`) is provenance, not a separate layer. `db/catalog_seed.py` seeds the
built-in rows on first run; on upgrade an unmodified built-in row is refreshed when its seed definition
changes, and a row you edited (`user_modified`) is never overwritten. Adding a source therefore no longer
means editing `db/schema_catalog.py`.

`db/schema_catalog.py` keeps its public API (`TABLES`, `RELATIONSHIPS`, `SEMANTIC_GLOSSARY`,
`ENTITY_DOMAINS`, and every planner helper). Those four names are live containers that load lazily,
refresh **in place** when the catalog changes, and reload automatically when the DuckDB connection is
replaced (the evaluation harness closes it and points at a fixture DB; the fixture reseeds itself).
Changes made through `schema.register_*` are transactional and reload once, on commit.

The metadata vector index syncs incrementally: it re-embeds only documents whose text changed, only when
the catalog version changes, and if Ollama is down the retrieval falls back to a lexical search over the
live catalog. Inspect the store any time:

```sql
SELECT origin, name, status FROM catalog_tables ORDER BY ord;
SELECT rel_key, origin, approved_at FROM catalog_relationships WHERE origin <> 'builtin';
SELECT ts, action, object_key FROM catalog_audit ORDER BY id DESC LIMIT 20;
```

---

## Caching

Most of the data this app holds changes rarely, and the same work keeps recurring: the same question
asked twice, a rephrased question the planner routes to the same concepts, and the same SQL statement
(including its CTEs) reached from General Chat and House Chat alike. `services/cache.py` stores that
work in the same DuckDB file as the data, so a repeat costs one indexed lookup instead of a
local-model round trip.

| Cache | Keyed by | Wired into | What it reuses |
|---|---|---|---|
| **Prompt / context** | hash of role + model + temperature + prompt-template version + the entire message list | `agents/llm_resilience.invoke()` — the one place every model call goes through | an unchanged prompt's completion, for both chats, the SQL Code Agent, the semantic fallback and the relationship suggester |
| **Semantic** | the *planner signature* (sorted concept keys, planned tables, operation, resolved entities and filters, mandatory query scope) **plus** a token-similarity check | `agents/tools.py::query_database`, which House Chat delegates to | an equivalent earlier question's SQL and result evidence |
| **SQL / CTE** | hash of the normalized statement text | `db/duckdb_store.query_limited_cached()` | the rows an identical statement already produced, including shared CTE work |

Two properties make this safe rather than merely fast:

- **Only deterministic model calls are cacheable.** Every prompt-cached client runs at
  `temperature=0.0`, so an unchanged prompt provably yields the same completion. A sampling client is
  never cached.
- **Every entry carries a data fingerprint** — the catalog version, an explicit epoch, and the exact
  row count of every non-cache table. A hit is served only while that fingerprint is unchanged, so
  reloading a dataset can never be answered from stale rows. Entries also expire on `CACHE_TTL_S`
  (24 h by default), and `cache.invalidate()` moves the epoch forward immediately.

"Semantic" is decided by the deterministic semantic layer, not by an embedding guess: two questions
share an answer only when `build_query_plan` already routed them to the same concepts, the same
tables, the same operation, the same resolved entities and filters, and the same scope — and their
wording is at least `CACHE_SEMANTIC_THRESHOLD` similar. So "how many houses are there" never reuses the
answer to "how many houses are there in Pittsburgh", and House Chat's per-house scope is part of the
signature, so one house's answer is never served for another. It also costs nothing on the hot path:
no embedding service has to be reachable for a hit.

**Storage and retrieval** use the application's own DuckDB: `INSERT OR REPLACE` upserts on a
`PRIMARY KEY` (DuckDB's ART index) for O(1) key lookups, plus secondary indexes on the fields the
lookups filter by. No second database, no new dependency.

### Limits

- Counts, not checksums. A table whose row count is unchanged but whose rows were edited in place is
  not caught by the fingerprint; the TTL and `cache.invalidate()` are the answer to that, and reloading a
  dataset through the app (which changes the count) is caught immediately.
- The fingerprint is a set of metadata-only `COUNT(*)` calls, memoized for
  `CACHE_FINGERPRINT_TTL_S` (3 s), so a reload can take up to that long to be noticed.
- A statement with bound parameters is not cached, since its result depends on more than its text.
- Cache rows are local-only, like everything else here: `SELECT * FROM cache_entries` and
  `SELECT * FROM cache_sql_results`.

---

## Catalog model (optional)

The Data page can ask a local model to **draft wording** for an upload: titles, column descriptions,
roles, units, synonyms. It never decides what joins, sets a cardinality or confidence, writes SQL, or
touches the catalog: those come from measured evidence and a person's approval. Without a model the page
works the same, with rule-based defaults.

**Design** (`services/catalog_llm.py`): the catalog pipeline is a fixed sequence, so it is a
deterministic workflow, not an agent. A *capability router* maps a task tier to an ordered chain of
endpoints, with cached health checks and automatic fallback:

| Tier | Task | Chain |
|---|---|---|
| `draft` | describe a dataset | `CATALOG_DRAFT_*` -> the chat llama-server |
| `judge` (off by default) | annotate link candidates with a plausibility note | `CATALOG_JUDGE_*` -> draft -> chat |

Every call is schema-constrained (`response_format: json_schema` -> grammar-constrained decoding, with a
plain-JSON fallback), validated (pydantic, then deterministic checks: invented column names dropped,
synonyms sanitized, full coverage required), bounded (temperature 0, `max_tokens`, your stop sequences,
one repair pass) and serialized (one call in flight per endpoint, so a draft cannot flood a shared chat
server). If nothing is reachable or the output stays invalid, the page carries on without it.

```bash
python -m services.catalog_llm --status                       # resolved endpoint chain + health
python -m services.catalog_llm --selftest                     # score the draft tier on 4 sample datasets
python -m services.catalog_llm --selftest --base-url http://127.0.0.1:8081/v1 --model <name>   # try a candidate
```

The self-test reports valid-JSON rate, first-try rate, column coverage, agreement of the model's roles
with a reference, synonym rate and latency, and returns PASS/FAIL against fixed thresholds. Judge a model
by that, not by its name.

**Fitting models into 16 GB.** Approximate weights at Q4_K_M are 0.6 GB per billion parameters (Q5_K_M
0.7, Q8_0 1.1); add the KV cache (an 8B-class GQA model at 8k context is about 1.2 GB in fp16, half that
with `-ctk q8_0 -ctv q8_0 -fa`) and roughly 0.4 GB per process. A ~26B model at Q3 already uses most of
16 GB, so a second GPU-resident model needs room made for it:

| Setup | VRAM cost | Notes |
|---|---|---|
| **A. Share the chat server** (default) | none | drafts queue behind chat requests; fine for occasional use |
| **B. Catalog model on CPU** (`llama-server -ngl 0 --port 8081`) | none | a 4-8B instruct model at Q4/Q5; tens of seconds per dataset, which is fine for an offline, human-paced step |
| **C. Two GPU-resident models** | ~4 GB (4B) to ~6.5 GB (8B) | only if the chat model shrinks, e.g. keep a MoE chat model's experts on CPU (`--n-cpu-moe` / `-ot`, if your build supports it) |
| **D. Time-slice** with a swapping proxy such as `llama-swap` | none, but a load pause | full VRAM for whichever model is needed |

Point `CATALOG_DRAFT_BASE_URL` at the second server. Prefer a non-thinking instruct variant at Q4 or
higher for structured output; `CATALOG_LLM_DISABLE_THINKING=true` (default) asks for that.

---

## Project Structure

```
main.py               FastAPI app assembly, router registration and static mounts
config.py             All settings (paths, models, ports)
setup_data.py         One-time data loader script
run_eval.py            Agent evaluation pipeline entry point
update_eval_ground_truth.py  Regenerate golden expectations from fixture SQL
pyproject.toml         Ruff/pytest/tool configuration; uv-compatible dependency metadata
uv.lock                Reproducible dependency lock for `uv sync --frozen`

api/
  houses.py           Houses, favorites, descriptions, photos and NRI HTTP API
  chat.py             Chat, progress stream and agent-status HTTP API
  preferences.py      Review, confirm, dismiss, reset and forget learned preferences
  onboarding.py       Data page HTTP API (/api/onboarding/*)
  ontology.py         Ontology document and graph HTTP API (/api/ontology/*)
  commute.py          Commute tab HTTP API (/api/commute/*)
  map_layers.py       Map layer panel HTTP API (/api/layers/*)
  transit.py          Transit routing HTTP API (/api/transit/*)
  bike.py             Bike routing HTTP API (/api/bike/*)
  data_sources.py     Built-in dataset registry and refresh API (/api/data-sources/*)
  jobs.py             Background job status API (/api/jobs/*)
  system.py           App statistics and client configuration (/api/stats, /api/config)
  common.py           Shared API schemas and JSON-safe helpers
  uploads.py          Shared upload validation and staging

agents/
  tools.py            LangChain tools (SQL, vector search, price estimation, bike routing, transit routing)
  code_agent_runtime.py  Shared safe-DSL validator/executor used by both Code Agents
  query_planner.py    Deterministic analytical query planning and semantic mappings
  house_agent.py      Per-house Code Agent
  general_agent.py    General Code Agent
  artifacts.py        Deterministic table/chart/map classifier + per-turn artifact bus (§10 of AGENT_ARCHITECTURE.md)
  response_validator.py  Post-hoc check that replies are grounded in real tool output

db/
  duckdb_store.py     All SQL queries and schema management
  schema_catalog.py   Unified catalog: live registry + planner support (reads the store)
  catalog_store.py    Catalog persistence in DuckDB (catalog_* tables), seed sync, workflow state
  catalog_seed.py     Built-in table/relationship/concept definitions (seed only)
  catalog_model.py    Catalog dataclasses + concept DSL
  criteria.py         Curated criterion vocabulary and query-eligibility gate
  user_memory.py      Durable user identity, signals, preferences, favorites and facts
  common.py           Shared JSON/text/SQL helpers
  vector_store.py     ChromaDB — embed, store, search text documents

services/
  data_loader.py      Parsers for Redfin, NRI, Census, Sold, Crime, FTA
  data_sources.py     Built-in dataset registry, health check, and refresh orchestrator
  preferences.py      Deterministic preference learning, review profile and application seams
  zillow_sources.py   Parsers for Zillow Home Value Index (ZHVI) and Market Heat Index datasets
  geocoder.py         Address geocoding and caching for sold homes
  guardrails.py       Prompt injection detection, query complexity limits, and SQL allowlist guardrails
  crime_sources.py    Per-city crime file parsers (one class per city)
  crime_taxonomy.py   Standardized crime categories + severity weights
  layers.py           Viewport-scoped queries behind the Crime/NRI map layers
  geo_utils.py         Census tract FIPS assignment (shapefile or API)
  dataset_readers.py  Generic readers for uploads (csv/excel/json/parquet/geo) + type inference
  relationship_discovery.py  Deterministic link discovery with evidence and examples
  dataset_onboarding.py      Data page workflow (stage, enrich, propose, approve, publish, revoke)
  catalog_llm.py      Optional model router for drafting wording, plus --selftest
  house_links.py      Rows of user-added datasets linked to one house (House Chat)
  commute.py          Commute times: work-address lookup, OSRM/OpenTripPlanner clients, refresh job
  map_layers.py       Generic, catalog-driven map layer classification and data builders
  cache.py            Shared prompt / semantic / SQL result cache
  routing_common.py   Shared Dijkstra, spatial snapping, bearings, and Nominatim caching
  transit_routing.py  Multimodal transit routing engine (bounding box queries, transfer graph, directions)

eval/
  fixtures.py         Builds a small deterministic DB with hand-verifiable answers
  golden_set.py        The golden examples (structured + free-text)
  holistic_set.py      Typed evaluator/capability/behaviour taxonomy and path contracts
  trace_metrics.py     Trace, SQL, tool, latency and path analysis for saved spans
  scoring.py            Assert-equal scoring for structured examples
  judge.py              LLM-as-judge scoring for free-text examples
  mock_agent.py         Scripted stand-in used only by --mock (harness smoke test)
  tests/test_scoring.py Unit tests for the scorer itself, no LLM/DB needed
  reports/              Timestamped JSON + Markdown reports land here

static/
  index.html          Leaflet map + sidebar + chat UI + preferences panel
  style.css            App styles, BikePGH route visuals, route planner UI, chat table/chart/map artifacts
  app.js              Frontend logic, layer toggles, bike route rendering, chat artifact rendering (table/chart/map)
  preferences.js/.css Preferences review panel: suggestions, confirmed, shortlist, facts, dismissed
  dom.js              Shared DOM helpers used by the page scripts
  data.html/.css/.js  The Data page: catalog map + dataset workbench
  cache.html/.css/.js The ontology page: classes, properties and relations (served at /ontology and /cache)
  commute.js          The Commute tab and the commute-minutes map layer
  layers.js           The Map Layers panel: builds the toggle list from /api/layers and renders every kind

scripts/
  gen_docs_tables.py  Regenerate docs/REFERENCE.md and eval/CAPABILITY_MATRIX.md
  check_dependency_sync.py  Verify requirements.txt and pyproject.toml agree

observability.py      Phoenix tracing + Prometheus metrics helper

data/
  redfin/             Drop Redfin CSVs here
  sold/               Drop sold-homes CSVs here
  zhvi/               Drop Zillow Home Value Index CSVs here
  market_heat_index/  Drop Zillow Market Heat Index CSVs here
  nri/                FEMA NRI shapefile or CSV
  census/             Census P1 tables + CBSA crosswalk
  crime/<city>/       Drop each city's raw crime export here
  bike/               BikePGH network sources used by the local router
  fta/                FTA ridership, safety time series, and National Transit Map routes
  tiger/              Census ZCTA5 and Place boundary files
  shapefiles/         TIGER/Line tract shapefiles (optional)
```

---

## Observability & metrics

The app auto-starts a local Phoenix trace collector when
`PHOENIX_ENABLED=true` (the default in `.env.example`) and exposes
Prometheus-compatible metrics at `/metrics`. The metrics route requires the same
owner bearer token as the personal API, so a scraper must send it. The generated
`.owner_token` file is readable by the owner only; on Windows the app sets an
owner-only ACL. If Phoenix is already listening on the configured port, the app
reuses it and does not start a second process.

- Trace collection is configured via `PHOENIX_COLLECTOR_ENDPOINT`, `PHOENIX_PROTOCOL`,
  and `PHOENIX_UI_URL`
- General Chat and House Chat record agent, tool, and validation spans
- This is intentionally fail-open: if Phoenix is unavailable, the app continues
  running normally

```bash
python -m phoenix.server.main serve
```

Use the command above only when starting Phoenix separately, for example after
setting `PHOENIX_ENABLED=false`. Open the Phoenix UI at the configured local URL
(default: http://127.0.0.1:6006).

## HTTP API

The browser uses these main endpoints:

| Endpoint | Purpose |
|----------|---------|
| `GET /api/houses` | Return saved houses as GeoJSON |
| `GET /api/house/{id}` | Return details for a single house |
| `POST /api/house/{id}/favorite` | Toggle favorite status for a house |
| `GET /api/house/{id}/description` | Get custom description for a house |
| `PUT /api/house/{id}/description` | Save custom description for a house |
| `DELETE /api/house/{id}/description` | Delete custom description for a house |
| `GET /api/house/{id}/documents` | List stored documents and photos for a house |
| `POST /api/house/{id}/photo` | Upload a photo for a house |
| `GET /api/nri/{tract_fips}` | Return NRI hazard breakdown and scores for a tract |
| `GET /healthz` | Shared liveness check (no token) |
| `GET /api/stats` | Application statistics (requires the owner token) |
| `GET /api/layers/crime` | Return the viewport's severity-weighted crime grid |
| `GET /api/layers/nri` | Return NRI tract geometry and attributes |
| `GET /api/layers/bike` | Return BikePGH features for the current viewport |
| `GET /api/layers/transit_routes` | Return National Transit Map routes for the current viewport |
| `POST /api/bike/route` | Route between geocoded places on the local bike graph |
| `POST /api/transit/route` | Route between geocoded places on the national transit graph |
| `POST /api/chat` | Ask the general cross-city agent |
| `POST /api/house/{id}/chat` | Ask the agent about one house |
| `GET /api/chat/progress/{turn_id}` | Snapshot of one turn's step progress |
| `GET /api/chat/progress/{turn_id}/stream` | Server-Sent Events stream of step progress updates |
| `GET /api/agent/status` | Is the model reachable, and how busy is the agent queue? |
| `GET /api/preferences` | Reviewable preference profile (facts, summary, suggestions, decisions) |
| `GET /metrics` | Expose Prometheus metrics (requires the owner token) |

---

### Data page endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/data` | The Data page |
| GET | `/api/onboarding/catalog[?dataset_id=]` | The unified catalog (plus a draft overlay for a dataset under review) |
| GET / POST | `/api/onboarding/datasets` | List datasets / upload a file (multipart); the upload answers `202` + `job_id` |
| GET | `/api/jobs/{job_id}` | Poll any background job (ingest, enrich, analyze, source reload) |
| GET | `/api/jobs` | Recent job snapshots, newest first |
| GET / PUT | `/api/onboarding/datasets/{id}` | Read a dataset / save its description |
| POST | `/api/onboarding/datasets/{id}/draft` | Draft wording with the catalog model (optional) |
| POST | `/api/onboarding/datasets/{id}/enrich` | `{"kind": "spatial_tract" \| "geocode"}` |
| POST | `/api/onboarding/datasets/{id}/analyze` | Propose the table and its links, with evidence |
| POST | `/api/onboarding/proposals/{id}/decision` | `{"decision": "approve" \| "reject", "edits": {...}}` |
| POST | `/api/onboarding/relationships/revoke` | `{"rel_key": "..."}` |
| POST | `/api/onboarding/datasets/{id}/retire` | Retire a published dataset / discard a draft |
| GET / POST | `/api/onboarding/llm/status`, `/llm/selftest` | The catalog model router |

---

### Ontology page

| Method | Path | Purpose |
|---|---|---|
| GET | `/ontology` | The ontology page: classes, properties and relations |
| GET | `/cache` | Historical URL for the same page |
| GET | `/api/ontology` | Full ontology document, coverage and structural issues |
| GET | `/api/ontology/graph[?level=overview\|model\|full]` | The page's projection of that document |

---

### Map layer endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/layers` | Every layer the live catalog supports right now, its kind, group and availability |
| GET | `/api/layers/{name}` | That layer's data for a viewport (`west,south,east,north`); `measure=`, `weight=`, `city=`, `grid_deg=` as the kind allows |

### Commute endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/commute/config` | work location, modes, providers (public or yours), counts, job state |
| PUT | `/api/commute/work` | `{"address": "..."}` or `{"lat": .., "lon": .., "label": ".."}`: save it and start computing |
| DELETE | `/api/commute/work` | forget the work location and its estimates |
| POST | `/api/commute/refresh` | `{"scope": "missing" \| "all"}`: compute in the background |
| GET | `/api/commute/status` | progress of the running or last job |
| GET | `/api/commute/house/{house_id}` | one house's estimates and whether they are up to date |
| GET | `/api/commute/summary` | every up-to-date estimate (drives the map layer) |

---

### Built-in data source endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/data-sources` | List all built-in datasets, coverage, and refresh status |
| POST | `/api/data-sources/health` | Check upstream download link reachability for configured sources |
| POST | `/api/data-sources/{key}/refresh` | Upload a new data file or trigger refresh for a built-in source |

### Preference endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/preferences` | The reviewable profile: facts, summary, suggested/confirmed/dismissed |
| GET | `/api/preferences/context` | The confirmed-only prompt block and whether defaults are enabled |
| POST | `/api/preferences/refresh` | Purge expired evidence and rebuild the profile |
| POST | `/api/preferences/layer` | Record a map-layer use as evidence |
| POST | `/api/preferences/confirm` | Confirm a suggestion (durable) |
| POST | `/api/preferences/dismiss` | Dismiss a suggestion for a cooling-off window |
| POST | `/api/preferences/reset` | Undo a decision and let the evidence speak again |
| PUT | `/api/preferences/fact` | Add or update one explicit profile fact |
| DELETE | `/api/preferences/fact/{fact_key}` | Remove one profile fact |
| DELETE | `/api/preferences` | Forget learned memory; saved homes stay |

---

## Evaluation

`run_eval.py` runs a small golden set (`eval/golden_set.py`) against the real
agents — the same `run_general_chat` / `run_house_chat` the app itself calls
— on a dedicated, deterministic evaluation database (`eval/fixtures.py`), not
your real data. Model-vs-model comparison rounds, with per-case verdicts and
failure-path analysis, are written up in
[`docs/MODEL_EVALUATION.md`](docs/MODEL_EVALUATION.md).

```bash
python run_eval.py                 # full run against your configured model
python run_eval.py --list          # see what's in the golden set
python run_eval.py --tags nri,sold_homes    # run a subset (reported as partial; exits 2)
python run_eval.py --mock          # smoke-test the harness itself, no model server needed
python .\run_eval.py --skip-house-agent     # skip evals on house agent (partial; use --allow-partial to exit 0)
python run_eval.py --calibrate     # score known-verdict answers and exit (catches an always-pass scorer or judge)

# A clean, model-scoped run: empty the caches, generate, then judge from the captured traces.
python run_eval.py --phase generate --clear-cache --run-id gemma-4-26b-a4b-20261126
python run_eval.py --phase judge    --run-id gemma-4-26b-a4b-20261126
```

Each run is stored under its own `eval/runs/<run-id>/` directory (`generations.jsonl`, `manifest.json`,
`report.json`/`report.md`, and one trace per example under `traces/`). `eval/trace_metrics.py` turns those
traces into route, tool, SQL, latency, token and error metrics, and `eval/holistic_set.py` adds the
evaluator/capability/behaviour taxonomy plus 19 path contracts. `--phase judge` re-analyzes saved traces, so
path evidence is available without a second model run. The default run id is
`<model-slug>-<timestamp>`, so a Gemma round, a GLM-4.7 round and a Qwen 3.8 round never overwrite each
other's traces or reports; pass `--run-id` to label a round explicitly and `--run-dir` to place it elsewhere.
`--clear-cache` empties the persistent prompt, semantic and SQL caches (plus the in-process concept
proposal cache) before generating, which is what makes a reused fixture database a clean sample rather
than one served from an earlier round.

A run refuses to start when the judge is the agent's own model: a model scoring its own answers is not
independent evidence. Point `JUDGE_LLAMA_SERVER_MODEL` / `JUDGE_LLAMA_SERVER_BASE_URL` at a different model,
or pass `--allow-self-judge` to record the run knowing what it is. `--calibrate` exists for the same reason:
`eval/calibration.py` holds ten replies with known verdicts (correct, missing, distractor, wrong order,
tolerance, percentage, empty) plus two free-text rubric answers, so a scorer or judge that has drifted to
always-pass fails a check instead of quietly inflating every score.

The set has **103 examples** (88 General Chat, 15 House Chat; 85 structured, 18 free-text): the original
53, 10 typo/paraphrase variants, 5 injection attempts, 5 multi-turn follow-ups (their history is part of
the example), 3 deliberately too-broad questions whose correct answer is an honest bound, 12 crime /
bike / transit / commute examples so those four capabilities have a quality gate too, 13 geography,
boundary and market cases added so every one of the 25 agent-visible tables has at least one example, and
2 saved-home cases (`favorite_house_count`, `house_favorite_status`). The holistic layer classifies these as
**84 exact ground-truth, 18 LLM-judge and 1 clarification** cases, plus the separate **10 live SQL-ground-truth**
cases in `eval/real_data.py`. A full run covers all of them or exits non-zero; a filtered run is
labelled partial in the report and exits 2 unless `--allow-partial` is passed, because a subset that passes
says nothing about the examples it skipped.

`update_eval_ground_truth.py` is an optional maintenance script, not part of the default test or CI path. It materialises
`eval/fixture_data/eval_fixture.duckdb`, recomputes the numeric expectations and the numbers quoted in free-text rubrics
from SQL against that fixture, validates fixture invariants, and rewrites the corresponding values in `eval/golden_set.py`.
The committed golden set is authoritative for evaluation — `eval/golden_set.py` imports its constants from
`eval/fixtures.py`, so the two cannot drift — and the script exists for the case where the fixture itself changes. It
never asks the agent for SQL and never uses a previous answer as ground truth; `tests/test_eval_domain_coverage.py`
independently re-derives the crime/bike/transit/commute expectations the same way, without the script.

Each golden example is one of:
- **structured** — has a definite right answer (a count, a ranking, a set of
  cities). Scored by exact comparison against the reply text: as an ordered
  sequence when order matters, as a set when it doesn't. No LLM involved in
  grading these.
- **free_text** — open-ended (a tradeoff, an explanation). Scored by an LLM
  judge against a rubric in `eval/judge.py`. Configure the judge model via
  `judge_llama_server_base_url` / `judge_llama_server_model` in `.env`; it
  defaults to the same server as the agent under test, but an independent or
  stronger judge is stronger evidence than a model grading itself.

The judge retries once. If it still cannot produce a parseable verdict the example is recorded as
**INCONCLUSIVE**, not ERROR: the answer was never judged, so calling it a failure of the agent would be
wrong. Reports are written into the run directory as `report.json` (for tooling, UTF-8) and `report.md`
(for reading), with a model-scoped copy in `eval/reports/report-<run-id>.{json,md}`, and record the
command, the ids that actually ran, the agent model and the judge model - plus a warning when the judge
is the same model that answered. Exit codes: `1` for FAIL/ERROR, `2` for INCONCLUSIVE or a
partial run - 0 only when every example in a complete run passed, so this is safe to wire into CI. `eval/tests/test_scoring.py` tests the assert-equal
scorer itself against hand-crafted replies — run it directly any time you
change `eval/scoring.py`.

To add a golden example: add fixture data to `eval/fixtures.py` if needed
(prefer deriving expected values from the fixture data programmatically, the
way the existing examples do, over hand-typing a number), then add one
`GoldenExample` to `eval/golden_set.py`.

### Updating evaluation ground truth

`update_eval_ground_truth.py` regenerates structured expected values and the
numeric facts used in free-text rubrics from SQL executed against
`eval/fixture_data/eval_fixture.duckdb`. It does not ask an agent to generate
SQL and never uses previous agent answers as ground truth. It also validates
fixture invariants before rewriting `eval/golden_set.py`.

Run it after changing `eval/fixtures.py` or the fixture schema, and before
running the evaluation suite:

```bash
python update_eval_ground_truth.py
python run_eval.py
```

The updater accepts an alternate fixture database or golden-set path:

```bash
python update_eval_ground_truth.py --db path/to/eval_fixture.duckdb
python update_eval_ground_truth.py --golden path/to/golden_set.py
```

`--skip-house-agent` is accepted for workflow consistency with `run_eval.py`;
it does not remove house-agent examples from the golden file. It only documents
that the subsequent evaluation run may skip those examples. DuckDB must be
installed in the active Python environment.

---

## Capability matrix

This section distinguishes capabilities implemented by the application from
capabilities currently covered by the deterministic evaluation fixture.

### Explicitly supported

| Area | Supported questions and behavior | Fixture coverage |
|------|----------------------------------|------------------|
| House inventory | Counts, city/state/status filters, price aggregates, Walk/Bike/Transit scores, missing-score checks, and rankings | Strong |
| House inventory scope | “My houses” means the full inventory; saved/favorites require explicit list or favorite wording | Supported; saved-home count/status have dedicated cases, but all fixture houses are favorites, so a missing favorite filter is not tested |
| MSA and tract population | Population totals, rankings, named-MSA comparisons, and specific tract queries | Strong |
| NRI risk | Overall/composite risk, riverine flooding, hurricane, wildfire, other canonical hazards, averages, and rankings | Strong for documented joins and populated fixture columns |
| MSA to NRI analysis | Uses `census_msa -> cbsa_counties -> nri_tracts`, including top-N-by-population universes and MSA-grain aggregation | Strong for the documented pattern |
| Sold homes | Arm’s-length filtering, price averages/rankings, and tract-scoped sold comparables | Strong |
| Individual houses | Stored details, NRI data, risk percentile, EAL, vulnerability/resilience fields, and data-derived price estimates | Strong or partial when fields are NULL |
| House documents | Search a house’s stored descriptions/documents or search across all houses | Supported when documents are loaded |
| Bike routing | Route addresses, neighborhoods, landmarks, parks, or coordinates on the loaded BikePGH network | Supported when BikePGH data is loaded |
| Transit routing | Multimodal transit route planning (stops, line transfers, duration, directions, Leaflet preview) | Strong |
| Transit ridership & safety | Agency and national monthly ridership trends, safety events, collisions, derailments, worker assaults, fatalities, injuries | Ridership covered by the golden set; safety events are not in the fixture |
| Crime-aware routing | Remove BikePGH edges intersecting buffered high-density crime cells before Dijkstra and return analysis visualization | Supported, but heuristic |
| Crime analytics | Incident counts, severity-weighted crime, standardized categories, and city/month analysis | Covered by the golden set (5 incidents across 3 cities) |

### Supported with caveats

- A house’s `msa_code` is usually NULL in Redfin data. Tract-based MSA lookup
  should use the documented county bridge rather than assuming the house row
  carries a reliable CBSA/MSA code.
- The distinction between full inventory and favorites is implemented, but the
  current fixture marks every house `is_favorite = TRUE`, so it cannot detect a
  mistaken favorite filter. Add a non-favorite fixture house to test this rule.
- Arbitrary multi-table questions and unusual ranking variants still depend on
  LLM-generated SQL being written correctly at least once. The application
  provides a three-attempt generation/repair loop and a deterministic fallback
  that compiles SQL directly from the structured plan when generation fails
  (see **General Chat: Agent Architecture & Design Philosophy** above, and
  `AGENT_ARCHITECTURE.md`) — but that fallback can only build joins/operations
  the catalog already declares; it does not invent new relationship paths.
- Sold-home tract questions require geocoded rows; pending rows have NULL
  geography and must not be treated as tract-local.
- Historical house questions require populated `house_snapshots`; the current
  fixture does not populate that table.
- Description search requires documents in the vector store. Crime sources are
  city-specific, and missing or incompatible files are skipped.
- Crime severity means `SUM(severity_weight)`, while incident volume means
  `COUNT(*)`; ambiguous wording can lead to different valid metrics.
- Bike endpoints too far from the loaded network are rejected, and no route
  means no continuous path in the loaded BikePGH graph, not necessarily no
  real-world route. Crime avoidance is a density heuristic, not a safety
  guarantee.
- Transit routing snaps endpoints to the nearest loaded transit lines from the
  National Transit Map and computes transfers at intersecting line coordinates
  within 150m. Real-world schedule timetables and headways are not modeled;
  durations are calculated from mode speed and network distance.
- Geometry/blob columns are hidden from the SQL agent, so arbitrary polygon or
  geometry analytics are not available through `query_database`.
- General Chat is grounded in loaded application data and approved functions; it
  is not a web-search or general recommendation agent.

### Not currently supported

The current data model and approved General Chat functions do not provide:

- Mortgage payment, loan affordability, down-payment, or rate calculations
- Property-tax liability or tax forecasting
- School ratings or school-assignment quality
- Insurance quotes or premium prediction
- Future price-appreciation or five-year value forecasting
- Current Internet market, news, traffic, or live route conditions
- A guarantee that a route is safe

### Evaluation fixture limits

The 103-example golden set covers only data populated by `eval/fixtures.py`:

- Six houses across Pittsburgh, Denver, Miami, and Austin
- Census tract and MSA populations for four named metros
- NRI overall, riverine flood, hurricane, and wildfire values
- Six sold-home records, including one deliberately invalid/non-market $1 sale
  and one pending-geocode record
- One unmatched MSA with placeholder code `Xplaceholder1` and no CBSA bridge row
- Five crime incidents across Pittsburgh, Miami, and Denver, classified and
  weighted by `services/crime_taxonomy.py` itself (so the expected severity is
  the app's calculation, not a number typed into the fixture)
- Four BikePGH-style route segments (three Pittsburgh, one Denver)
- Two FTA transit agencies, four months of ridership, and two National Transit
  Map routes
- Two transit safety-event rows and two route-to-agency bridge rows
- Two Census ZCTA rows and two Place boundary rows, plus the bike/transit
  route-to-boundary overlap bridges (two or three rows each)
- Two price snapshots for one Pittsburgh listing (`$360,000` on 2024-01-15 and
  `$350,000` on 2024-03-01), ZHVI values for two ZIPs, and market heat index
  rows for two metros
- Commute estimates for two houses to one work location

`eval/CAPABILITY_MATRIX.md` — generated by `scripts/gen_docs_tables.py` and
checked in CI — is the authoritative per-table view of fixture rows and example
counts, so a table losing its coverage shows up in the diff instead of going
unnoticed.

The fixture still does not populate house documents, and its `house_snapshots`
history covers only one house; those need an integration fixture using
representative loaded data rather than invented expected values.

### Recommended evaluation strategy

Keep the golden set as the deterministic fixture regression suite and maintain a
separate integration suite for:

1. Price/status histories across several houses (the fixture carries one house's
   two snapshots)
2. Several house documents and document types
3. A non-favorite fixture house so inventory scope is genuinely tested

Routing correctness no longer needs a populated database: `tests/test_bike_routing_graph.py` builds a
four-node graph with known weights and pins the shortest path, the no-path error, crime avoidance
(blocks the hot segment, reroutes around it, can disconnect the network) and endpoint snapping.

The other half of that gap is closed by `eval/real_data.py`: ten questions whose ground truth is a
checked-in SELECT executed read-only against `data/real_estate.duckdb`, not a number derived from the
fixture. Those cases are marked `integration` (see "Running the tests" above).

---

## Bike routing

The app exposes `POST /api/bike/route` with:

```json
{"start":"Mount Washington","end":"Point State Park","city":"Pittsburgh, PA"}
```

Endpoints are place strings, not required map clicks. The service geocodes them
with Nominatim, then routes exclusively on the locally ingested BikePGH linework
stored in the `bike_routes` DuckDB table. No external road-routing engine is used.

### Endpoint precision

- Exact coordinates, street addresses, named places, landmarks, or neighborhoods with `city` context are supported.
- For Pittsburgh, ambiguous place names are auto-appended with `Pittsburgh, PA` when appropriate.
- Geocoding results are cached in the `geocode_cache` table.

### BikePGH layers used for routing

- Bike Lanes
- Bikeable Sidewalks
- Cautionary Bike Route
- On Street Bike Route
- Protected Bike Lanes
- Sharrows
- Trails

If the locally ingested network does not contain a continuous path between the snapped endpoints, the request returns **no route** rather than falling back to OSM street routing.

### Free/open services

- Nominatim / OpenStreetMap is used only for endpoint place-name geocoding.
- Shapely + DuckDB build and query the local BikePGH graph.

### Route semantics

- Distance is computed from the local BikePGH graph. Travel time is an estimate.
- Turn instructions refer to mapped BikePGH infrastructure rather than inventing street names.

---

## Transit routing

The app exposes `POST /api/transit/route` with:

```json
{"start": "Shadyside", "end": "Highland Park", "city": "Pittsburgh, PA"}
```

Like bike routing, endpoints are human-readable place strings geocoded via Nominatim (cached in DuckDB `geocode_cache`). The routing engine operates directly on the locally ingested National Transit Map network (`transit_routes` table in DuckDB).

### How it works

1. **Shared Graph & Routing Infrastructure (`services/routing_common.py`)**:
   - Common routing algorithms (Dijkstra shortest-path graph search, network snapping, spherical haversine distance, segment bearing calculation, and geocode caching) are shared cleanly between bike and transit routing engines.
2. **Local Bounding Box Extraction**:
   - Dynamically queries `transit_routes` in DuckDB using the spatial bounding box of the geocoded start and end points plus an adaptive buffer.
3. **Multi-Line Transfer Graph (`services/transit_routing.py`)**:
   - Converts 2D LineString/MultiLineString geometries into routable transit network segments.
   - Discovers transfer points across intersecting or proximate lines using a spatial grid index (default 150-meter transfer buffer).
   - Weights edges by estimated travel times based on transit mode speed (e.g., 15 mph for bus, 25 mph for rail) with an added transfer delay penalty (default 5 minutes).
4. **Maneuvers & Presentation**:
   - Produces step-by-step transit maneuvers:
     - **Boarding**: Initial transit line, stop location, and direction (e.g. `Board 71B towards Highland Park`).
     - **Transfers**: Route transitions at transfer points (e.g. `Transfer to 64`).
     - **Alighting**: Final destination stop.
   - Computes distance in miles, estimated travel duration in minutes, and transfer count.
   - General Chat tool `find_transit_route` returns a structured `transit_route` card artifact with interactive line badges (e.g. `[64]`, `[71B]`), turn-by-turn maneuvers, and an embedded Leaflet map showing the exact route path.

---

## Developer scripts & tests

These utility scripts and tests are intended for debugging, data validation, evaluation, and regression testing. Run them from the repository root.

`pytest` excludes anything marked `integration` (`pytest.ini`): those tests assert against the loaded
`data/real_estate.duckdb` and the live catalog, so they cannot pass on a clean checkout or while the app
holds the database open. Run them deliberately with `pytest -m integration`.

The full suite runs with one command from a clean checkout (no hand-built venv):

```bash
uv run --frozen pytest tests eval/tests -q
```

`uv run` creates `.venv`, installs exactly the versions in `uv.lock`, and applies `pytest.ini` (so
integration tests stay excluded). If you prefer an existing environment, `python -m pytest tests eval/tests -q`
runs the same tests.

`scripts/check_dependency_sync.py` keeps `requirements.txt` (what Docker/CI install) and `pyproject.toml`
in step with `uv.lock`; CI runs it before the suite, and `pytest` runs its pin/lock checks too.

- `tests/test_guardrails.py`: Full test suite for multi-layer guardrails (Input prompt injection defense, Code AST sandboxing, read-only SQL validation, output grounding) plus microsecond latency benchmark. Usage: `python tests/test_guardrails.py`
- `tests/test_bikepg_h_visualization.py`: Regression checks verifying BikePGH visualization specs and styling matches ground truth. Usage: `python tests/test_bikepg_h_visualization.py`
- `tests/test_transit_integration.py`: End-to-end unit and integration tests for FTA dataset loading, DuckDB schemas, catalog seed definitions, metadata, routing engine, and API endpoints. Usage: `pytest -m integration tests/test_transit_integration.py`
- `tests/test_playwright_transit.py`: Browser end-to-end verification using Playwright, verifying the Transit Routes map layer rendering, General Chat query handling with the local LLM, and route card artifact visualization. Usage: `pytest tests/test_playwright_transit.py`
- `tests/test_preferences.py`: Deterministic preference capture, aggregation, confirmation/dismissal/reset, tolerance suggestions, prompt precedence, shortlist re-derivation and API coverage.
- `tests/test_criteria.py` and `tests/test_schema_migrations.py`: Criterion eligibility gate and in-place schema upgrades that preserve existing values.
- `eval/tests/test_holistic_set.py` and `eval/tests/test_trace_metrics.py`: Typed evaluator/path taxonomy and trace/SQL/path metric extraction, including a real exported trace.
- `run_eval.py`: Agent evaluation pipeline. Runs the golden set examples against real agents or mock fixture DB, scores them, and writes timestamped reports to `eval/reports/`. Usage: `python run_eval.py [--mock] [--calibrate]`; `--phase generate` and `--phase judge` split model generation from trace re-analysis.
- `eval/real_data.py`: Ten-question tier scored against checked-in SQL on the real database (integration). Usage: `pytest -m integration tests/test_real_data_eval.py`
- `python scripts/gen_docs_tables.py --check`: Fail when `docs/REFERENCE.md` or `eval/CAPABILITY_MATRIX.md` is stale; `--write` regenerates both.
- `debug_bike_route.py`: Lightweight checks for BikePGH city-key normalization and routing helpers. Usage: `python debug_bike_route.py`
- `debug_flood_query.py`: Step-by-step SQL debugger for the flood-risk query; runs CTEs, prints table counts, join diagnostics, and sample rows to pinpoint where the chain breaks. Usage: `python debug_flood_query.py`
- `debug_nri_columns.py`: Inspect the NRI shapefile's DBF column names and show NULL counts for hazard columns in `nri_tracts`. Usage: `python debug_nri_columns.py`
- `diagnose_msa.py`: Finds `X`-coded MSA rows that don't match `cbsa_counties`, suggests best CBSA candidates using a fuzzy normalizer, and can apply fixes with `--apply`. Usage: `python diagnose_msa.py [--apply]`



### Census, planning and extensibility tests

`tests/` also holds the regression net for answer routing (all run against a synthetic census database with known polygon
areas, no `data/`, no network, no language model - models are stubbed at the boundary):
`test_text_match.py` (the planner's phrase matcher is indistinguishable from the regex it replaced, differentially, plus
catalog-level equivalence), `test_entity_lexicon.py` (how people name places vs how the Census labels them),
`test_census_planning.py` (questions -> concepts/entities, a differential test of entity resolution against the original
algorithm, and house/tract near-misses that must not be captured), `test_census_metrics.py` (areas, units, coverage,
caches, staleness, threads), `test_census_query_database.py` and `test_census_orchestration.py` (the reported request end to
end; no wasted model calls; bounded retries; hallucination guard), `test_answer_status.py`,
`test_future_dataset_extensibility.py` (a dataset, a provider and an entity domain arrive through the catalog API with no
code change), `test_catalog_contract.py` (catalog lint ratchet), `test_plan_battery.py` (golden plans; the unrelated-question
groups were generated from the code *before* the census work, so passing means zero drift) and `test_planner_hot_path.py`
(regex-compile counter at realistic scale; lazy imports). Developer tools: `python -m db.catalog_lint` and
`python scripts/plan_battery.py --check | --update | --show "<question>"`.

### Data page tests

`tests/` runs against throw-away DuckDB files (no `data/` needed): `test_catalog_unified.py` (seeding,
persistence, transactions, hot reload), `test_dataset_readers.py`, `test_onboarding_flow.py` (upload ->
approve -> live, address/spatial/geocode paths), `test_onboarding_api.py` (through `main.app`),
`test_agent_integration.py` (real General/House Chat code paths, vector index sync) and
`test_catalog_llm.py` (router, repair, fallback, self-test scoring against a mock OpenAI-compatible server).

---

### Map layer tests

`tests/test_map_layers.py` and `tests/test_map_layers_api.py` cover classification (including the two
no-code-change onboarding scenarios above), every generic data builder, the preserved bike-overlap and
crime-severity behavior, and — using an actual copy of `data/real_estate.duckdb` when this repository
includes one — the concrete layer inventory and fill-exclusivity table shown above, so that table stays
true as your data changes rather than drifting into documentation fiction.

### Commute tests

`tests/test_commute.py` and `tests/test_commute_api.py` run against one local mock that stands in for OSRM (car, bike,
foot), the Census and Nominatim geocoders and OpenTripPlanner, so they need no network or keys: request format
(lon,lat order, batching, `/table` fallback to `/route`), retries and outages, range caps, the drive factor, staleness,
the single-flight background job, transit parsing, the built-in catalog entries, the planner ranking houses by commute,
House Chat, `setup_data`, and the HTTP API. `tests/commute_helpers.py` holds the mock.

## Crime-aware bike routing
Crime-aware bike route requests are now executed deterministically in `agents/general_agent.py` when the user asks for a bike route that avoids crime/high-crime/dangerous areas. This prevents a local LLM from omitting the `find_bike_route` tool call. The resulting `find_bike_route` tool span is visible in observability, and its intermediate filtered BikePGH/crime visualization remains attached to the response.

Example request:

> Find a bike route from Mount Washington to Point State Park that avoids high-crime areas.


### Behavior

For bike-route questions that explicitly ask to avoid crime-dense/high-crime areas, the app now treats crime avoidance as a deterministic spatial filter rather than a language-model preference. The routing graph is cloned per request, the top crime-density cells (default: top 10% of occupied cells) are expanded by a small exclusion buffer, and BikePGH edges intersecting those exclusion areas are removed before Dijkstra routing. The intermediate map shows the relevant high-density crime cells, the BikePGH edges removed by the filter, and the BikePGH network that remains. A final route map is rendered only when a continuous route exists in that filtered graph.

The intermediate map is intentionally corridor-focused so the crime layer remains legible instead of painting the whole city with low-opacity cells. The visual is explanatory only; crime density is a heuristic and not a safety guarantee.


### Consistent hotspot scoring

The bike/crime intermediate visualization and the routing filter now share one crime-density model. Each occupied grid cell receives the same intensity score shown on the map: 75% normalized incident count + 25% normalized severity-weighted score. The routing hotspot percentile is applied to that same intensity score using a citywide baseline. The selected cells are buffered, then BikePGH geometry is evaluated at logical intersection-to-intersection segment granularity so one affected sub-edge does not create an inconsistent dark/orange/dark split within the same real-world segment.

## License

This project is licensed under the [MIT License](LICENSE).
