"""Central configuration — edit .env or override here."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── llama-server ──────────────────────────────────────────────────────────────
    llama_server_base_url: str = "http://127.0.0.1:8080/v1"
    llama_server_model: str = "DuoNeural/Gemma-4-26B-A4B-it-GGUF:Q3_K_M"  # options: DuoNeural/Gemma-4-26B-A4B-it-GGUF:Q3_K_M, unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL, glm-4.7-flash, llama3.2, mistral, etc.

    # ── LLM generation limits ───────────────────────────────────────────────
    # Defensive bounds applied to every local LLM call (general agent, house
    # agent, SQL Code Agent). Without these, a call that never emits a
    # recognized stop token runs all the way out to the server's context
    # limit (-c) instead of stopping on its own. This isn't hypothetical —
    # some llama-server GGUF conversions (this Gemma-4-26B-A4B-it quant
    # included; check the server's startup log for "removing '</s>' token
    # from EOG list") drop the model's normal end-of-turn token from the
    # server's own stop-token set, so generation only stops where WE tell it
    # to. `stop` matches on the decoded text itself, so it works even when
    # the server's internal EOG/token-id classification is wrong. `max_tokens`
    # is the hard backstop for when the model never emits a stop sequence at
    # all. Both matter beyond just the one slow reply: with a unified/shared
    # KV cache (`kv_unified` in the server log), one runaway call can consume
    # nearly the whole cache and starve every other concurrent chat, forcing
    # them to reprocess their prompts from scratch too.
    # Round 2 finding: 700 turned out too tight. Every single Code Agent call
    # for a 3-table join with a 2-hazard average hit EXACTLY 700 decoded
    # tokens, never less, across 7 retries in one turn — never a natural,
    # earlier stop. So `stop` isn't reliably firing for this call shape (a
    # bare, non-tool-calling text completion) on this model/template combo;
    # `max_tokens` is doing 100% of the work of bounding it, which means it
    # also has to be generous enough to let a legitimately complex query
    # actually finish. Paired with a tightened "SQL only" instruction in
    # agents/tools.py, which cuts down how much of that budget goes to
    # non-SQL text in the first place.
    agent_max_tokens: int = 2048  # ReAct agent turn: reasoning + tool call + final answer
    # Raised from 1500 on 14 Dec 2026: 19 of 301 SQL calls in the pass^3 runs hit exactly 1500 and returned EMPTY
    # content (the highest successful call used 1476). The cap still bounds a runaway call; 3000 leaves room for the
    # model to finish without approaching the 120 s request timeout.
    code_agent_max_tokens: int = 3000  # SQL Code Agent: raised from 700, then 1500 — see "Round 2" above
    llm_request_timeout: float = 120.0  # seconds, per HTTP request to llama-server
    phoenix_batch_export: bool = (
        True  # False = export each span synchronously: blocks every request while the collector is down
    )
    llm_max_retries: int = (
        1  # client-level retries; the library default (2) multiplies the worst-case wait to ~3x the timeout
    )

    # ── Resilience (agents/llm_resilience.py, agents/turn_runner.py, agents/tools.py, db/duckdb_store.py) ────────
    # Model unavailable -> degrade (deterministic planning/compiling/evidence), don't hang and don't 500.
    llm_breaker_threshold: int = 3  # consecutive transient failures before the model is treated as down
    llm_breaker_cooldown_s: float = 30.0  # then calls fail instantly until this passes; one probe call is let through
    # A chat turn runs on a worker thread so the server stays responsive; these bound it.
    agent_max_concurrent_turns: int = 2  # local model servers cannot parallelize much; extra turns queue
    agent_queue_timeout_s: float = 30.0  # waiting longer than this for a slot -> "busy" (HTTP 503)
    agent_turn_deadline_s: float = 600.0  # a turn running longer than this is cancelled at its next step (HTTP 504)
    # The vocabulary an agent program may call is tagged and deadline-bounded (agents/capabilities.py). Each call has
    # its own limit; this is the cumulative budget for one turn, so five "cheap" calls cannot add up to a hang.
    approved_function_budget_s: float = 180.0
    # LLM-written SQL is verified structurally against the plan (agents/plan_contract.py).
    #   enforce (default): reject any violation   warn: reject only safety violations   off: likewise (safety is never optional)
    sql_contract_mode: str = "enforce"
    sql_timeout_s: float = 30.0  # a runaway statement is interrupted after this long
    sql_max_rows: int = 50000  # rows materialized from one statement (more -> truncated, and said so)
    # When no catalog alias matches, a short model call may PROPOSE concept keys (never SQL); see agents/semantic_fallback.py.
    semantic_fallback_enabled: bool = True
    semantic_fallback_timeout_s: float = 20.0
    # When a turn cannot be planned but a place IS recognized, the orchestrator asks one clarifying question
    # instead of guessing the measure (agents/clarification.py).  Never triggered by model uncertainty, only
    # by an answer status plus an entity the catalog actually recognizes.
    clarification_enabled: bool = True
    # Server-side chat memory (services/session_memory.py): turns kept per session_id, so a reload or a second
    # tab continues the conversation. The client's own history, when it sends one, still takes precedence.
    session_memory_max_turns: int = 20
    # Sessions whose newest turn is older than this are deleted at startup: per-session trimming
    # bounds one conversation, not the number of conversations that ever existed. 0 disables it.
    session_memory_retention_days: int = 30
    # ── User preferences (services/preferences.py) ───────────────────────────
    # Durable, reviewable memory learned from typed plans, data layers, themes
    # and the shortlist.  Capture never changes an answer; a confirmed
    # preference can fill an unstated area on a house-ranking query, and a
    # compact confirmed-only block is offered to the agents as context.
    preferences_enabled: bool = True
    preferences_capture_enabled: bool = True
    preferences_rebuild_after_signal: bool = True
    preferences_apply_defaults: bool = True
    preferences_context_enabled: bool = True
    preferences_signal_retention_days: int = 365
    preferences_fresh_days: int = 180  # a stale pattern stops being suggested; a confirmed decision stays
    preferences_dismiss_days: int = 180
    preferences_min_occurrences: int = 3
    preferences_min_sessions: int = 2
    # Dataset onboarding: a model may suggest extra column pairs to TEST for joins (services/relationship_suggestions.py).
    # Off by default: it adds one model call to onboarding. Suggested pairs are still validated against the data and
    # still need the user's approval.
    relationship_llm_suggestions_enabled: bool = False
    relationship_llm_timeout_s: float = 20.0

    # ── Presentation layer (agents/artifacts.py) ────────────────────────────
    # Caps on how much of an executed result becomes a table/chart/map
    # artifact in chat, independent of the separate ~50-row cap on the text
    # evidence shown to the LLM in agents/tools.py::run_code_query. A hinted
    # chart (the orchestrator read an explicit "chart this" from the user)
    # gets a slightly larger allowance than the automatic/unhinted case.
    presentation_table_max_rows: int = 200
    presentation_chart_max_points: int = 50
    presentation_chart_max_points_hinted: int = 100
    presentation_map_max_points: int = 300

    # ── Cache (services/cache.py) ────────────────────────────────────────────
    # Most datasets here change rarely, and the same prompt, question or CTE keeps recurring across
    # General Chat and House Chat.  Three caches share one DuckDB-backed store, all keyed on a data
    # fingerprint so a reloaded dataset can never be answered from stale rows:
    #   prompt   - a temperature-0 model call replayed for an unchanged prompt (agents/llm_resilience.py)
    #   semantic - an equivalent question: same planner concepts/tables/operation/scope (agents/tools.py)
    #   sql      - an identical statement's result, including shared CTE work (db/duckdb_store.py)
    cache_enabled: bool = True
    cache_prompt_enabled: bool = True
    cache_semantic_enabled: bool = True
    cache_sql_enabled: bool = True
    cache_ttl_s: float = 86400.0  # entries older than this stop matching (24 h); 0 disables caching
    cache_max_entries: int = 5000  # per table; the least recently used rows are dropped beyond it
    # How alike two questions must be to share a cached answer.  This is the SECOND gate: the planner
    # signature (concepts + tables + operation + scope) must already match exactly.
    cache_semantic_threshold: float = 0.85
    cache_semantic_scan_limit: int = 400  # stored questions compared per lookup, newest first
    cache_fingerprint_ttl_s: float = 3.0  # how long a computed data fingerprint is reused in-process

    # ── Observability / Phoenix ─────────────────────────────────────────────
    # Local Phoenix is open source and runs entirely on the developer machine.
    phoenix_enabled: bool = True
    phoenix_collector_endpoint: str = "http://127.0.0.1:6006/v1/traces"
    phoenix_protocol: str = "http/protobuf"
    phoenix_ui_url: str = "http://127.0.0.1:6006"
    phoenix_project_name: str = "real-estate-general-chat"

    # ── Ollama embeddings ───────────────────────────────────────────────────
    ollama_base_url: str = "http://127.0.0.1:11434"

    # ── Embedding model ─────────────────────────────────────────────────────
    ollama_embed_model: str = "nomic-embed-text"  # pull once: ollama pull nomic-embed-text

    # ── Paths ────────────────────────────────────────────────────────────────
    data_dir: Path = BASE_DIR / "data"
    # NRI data — provide EITHER the shapefile OR the CSV (shapefile preferred:
    # it contains both risk attributes AND tract geometries in one file).
    # Download from: https://www.fema.gov/about/openfema/data-sets/national-risk-index-data
    # Shapefile: NRI_Shapefile_CensusTracts.zip → extract into data/nri/
    # CSV fallback: NRI_Table_CensusTracts.csv → place in data/nri/
    nri_shp: Path = BASE_DIR / "data" / "nri" / "NRI_CensusTracts_Prod.shp"
    # nri_csv: Path = BASE_DIR / "data" / "nri" / "NRI_Table_CensusTracts.csv"
    census_tract_csv: Path = BASE_DIR / "data" / "census" / "DECENNIALPL2020.P1-Data.csv"
    census_msa_csv: Path = BASE_DIR / "data" / "census" / "DECENNIALPL2020.P1-2026-03-25T232220.csv"
    # MSA → county crosswalk from Census Bureau
    # https://www.census.gov/geographies/reference-files/time-series/demo/metro-micro/delineation-files.html
    # cbsa_csv: Path = BASE_DIR / "data" / "census" / "list1_2020.csv"
    cbsa_xlsx: Path = BASE_DIR / "data" / "census" / "list1_2023.xlsx"
    redfin_dir: Path = BASE_DIR / "data" / "redfin"  # drop any number of Redfin CSVs here
    # Sold homes data
    # Allegheny County, PA: https://data.wprdc.org/dataset/real-estate-sales
    sold_dir: Path = BASE_DIR / "data" / "sold"
    # Zillow Research data — https://www.zillow.com/research/data/
    # Drop any number/geography-level of files into each folder (see services/zillow_sources.py)
    zhvi_dir: Path = BASE_DIR / "data" / "zhvi"  # ZHVI ("Home Values" -> ZHVI)
    market_heat_dir: Path = BASE_DIR / "data" / "market_heat_index"  # Market Heat Index
    shapefile_dir: Path = BASE_DIR / "data" / "shapefiles"
    # Census TIGER/Line boundary shapefiles.  Keep this separate from
    # shapefile_dir: geo_utils treats every .shp there as a census tract.
    tiger_dir: Path = BASE_DIR / "data" / "tiger"
    fta_dir: Path = BASE_DIR / "data" / "fta"
    fta_safety_file: Path = BASE_DIR / "data" / "fta" / "S&S Time Series-July 2026_261102.xlsx"
    fta_ridership_file: Path = (
        BASE_DIR / "data" / "fta" / "September 2026 Raw Monthly Ridership (no adjustments or estimates)_261102.xlsx"
    )
    fta_routes_shp: Path = BASE_DIR / "data" / "fta" / "connections" / "National_Transit_Map_Routes.shp"
    uploads_dir: Path = BASE_DIR / "uploads"
    photo_max_upload_mb: int = 10  # house photos, not datasets: a much smaller cap than
    # onboarding_max_upload_mb, enforced while streaming

    # ── Data onboarding (uploaded datasets; see services/dataset_onboarding.py) ──
    # The nationwide TIGER ZCTA5 zip is about 505 MB; leave headroom for later vintages.
    onboarding_max_upload_mb: int = 600
    onboarding_sample_rows: int = 8
    onboarding_geocode_row_cap: int = 2000  # rows sent to the Census geocoder per run
    onboarding_api_row_cap: int = 500  # rows allowed through the per-point Census API when no tract geometry is loaded

    # ── Catalog LLM router (optional; drafts descriptions/synonyms only; see services/catalog_llm.py) ──
    # Tier "draft" -> CATALOG_DRAFT_*, tier "judge" -> CATALOG_JUDGE_*; empty values fall back to the chat
    # llama-server above. Nothing here is required: without a model the Data page uses rule-based defaults.
    catalog_llm_enabled: bool = True
    catalog_llm_judge_enabled: bool = False
    catalog_draft_base_url: str = ""  # e.g. http://127.0.0.1:8081/v1 (a separate small llama-server)
    catalog_draft_model: str = ""
    catalog_judge_base_url: str = ""
    catalog_judge_model: str = ""
    catalog_llm_timeout: float = 90.0
    catalog_llm_max_tokens: int = 1600
    catalog_llm_max_repairs: int = 1
    catalog_llm_disable_thinking: bool = True

    # ── Commute (free/open services only; see services/commute.py) ──────────
    work_address: str = ""  # optional default; the Commute tab saves the real value in the DB
    commute_modes: str = "drive,bike,walk"  # 'transit' is added automatically when OTP_BASE_URL is set
    osrm_drive_url: str = "https://router.project-osrm.org"
    osrm_bike_url: str = "https://routing.openstreetmap.de/routed-bike"
    osrm_foot_url: str = "https://routing.openstreetmap.de/routed-foot"
    osrm_min_interval_s: float = 1.0  # politeness delay between requests to a public server (0 for your own)
    osrm_timeout_s: float = 25.0
    osrm_table_max: int = 90  # sources per /table request (the public demo allows 100 coordinates)
    commute_drive_factor: float = 1.0  # multiply free-flow drive time (e.g. 1.3 for rush hour); 1.0 = free-flow
    otp_base_url: str = ""  # self-hosted OpenTripPlanner; empty = no transit
    otp_api: str = "graphql"  # graphql | rest
    commute_depart_time: str = "08:00"
    census_geocoder_url: str = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"
    nominatim_base_url: str = "https://nominatim.openstreetmap.org"
    nominatim_user_agent: str = "RealEstateIntelligence/1.0 (local personal app)"
    nominatim_email: str = ""  # optional contact, per Nominatim's usage policy
    nominatim_countrycodes: str = "us"  # empty = worldwide

    # ── DuckDB ───────────────────────────────────────────────────────────────
    duckdb_path: Path = BASE_DIR / "data" / "real_estate.duckdb"

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_dir: Path = BASE_DIR / "data" / "chroma"

    # ── Evaluation: judge model ─────────────────────────────────────────────
    # Run the judge on its own endpoint so it never shares the agent's GPU
    # residency. Qwen3.5-4B defaults to thinking; the judge server must disable
    # it (--reasoning off). Q8_0 is 8-bit, not unquantized: a 4B Q8_0 is
    # roughly 4.5 GB.
    judge_llama_server_base_url: str = "http://127.0.0.1:8081/v1"
    judge_llama_server_model: str = "unsloth/Qwen3.5-4B-GGUF:Q8_0"  # CPU judge; independent of the Gemma agent
    judge_max_tokens: int = 256
    judge_timeout_s: float = 60.0
    judge_prompt_max_chars: int = 12000
    # Independent samples per free-text verdict. 1 = one call. 2+ = the same rubric is graded again; any split is
    # recorded as INCONCLUSIVE (judge_disagreement), never silently rounded to a pass or a failure.
    judge_samples: int = 1

    # Optional per-million-token pricing overrides for USD cost attribution (0.0 for local free inference).
    llm_prompt_cost_per_1m_usd: float = 0.0
    llm_completion_cost_per_1m_usd: float = 0.0

    # ── Evaluation: fixtures & reports ──────────────────────────────────────
    eval_fixture_duckdb_path: Path = BASE_DIR / "eval" / "fixture_data" / "eval_fixture.duckdb"
    eval_reports_dir: Path = BASE_DIR / "eval" / "reports"
    eval_runs_dir: Path = BASE_DIR / "eval" / "runs"

    # ── App ──────────────────────────────────────────────────────────────────
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    owner_token: str = ""  # blank: generate one next to the DuckDB file
    owner_trusted_proxy_hosts: str = ""  # loopback-only proxies allowed to receive the token
    carto_api_key: str = ""


settings = Settings()


# Shared stop sequences for every local LLM call — see the "LLM generation
# limits" comment above. A plain constant, not a Settings field: these are
# about how we talk to this specific local model/server combo, not something
# that needs per-deployment .env overrides.
LLM_STOP_SEQUENCES: list[str] = ["<end_of_turn>", "</s>"]
