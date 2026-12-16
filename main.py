"""
FastAPI backend for the Real Estate Analysis App.
Run: uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.auth import require_owner
from config import settings
import db.duckdb_store as store
from observability import (
    initialize_observability,
    ensure_phoenix_server,
    stop_phoenix_server,
)

# Segmented API routers
from api import (
    auth_router,
    houses_router,
    chat_router,
    bike_router,
    transit_router,
    system_router,
    commute_router,
    data_sources_router,
    map_layers_router,
    onboarding_router,
    ontology_router,
    jobs_router,
    preferences_router,
)

# Resolved through ``sys.modules`` by api/chat.py, so tests can replace the turn function.
from agents.general_agent import run_general_chat

logger = logging.getLogger(__name__)


# ── Phoenix process lifecycle ────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_phoenix_server()
    initialize_observability()
    try:
        # Retention is a startup job: per-session trimming already happens on every write, but
        # nothing ever removed sessions that stopped being used (services/session_memory.purge).
        from services import session_memory

        purged = session_memory.purge()
        if purged:
            logger.info("session memory: removed %s turn(s) older than the retention window", purged)
    except Exception:  # startup: retention must never block the app from starting
        logger.debug("session memory retention skipped", exc_info=True)
    try:
        # An existing database can hold commute rows for a work location that is no
        # longer current. They must go before the first query can average them.
        from services import commute

        pruned = commute.prune_stale_rows()
        if pruned:
            logger.info("commute: removed %s estimate(s) from a previous work location", pruned)
    except Exception:  # startup: stale-row cleanup must never block the app from starting
        logger.debug("commute stale-row cleanup skipped", exc_info=True)
    try:
        from services import preferences

        removed = preferences.purge()
        if removed:
            logger.info("user preferences: removed %s signal(s) older than the retention window", removed)
        # Rebuild once at startup so a first visit is not empty: existing
        # favorites and the last retained evidence produce the same reviewable
        # suggestions the live capture would, without waiting for a new turn.
        rebuilt = preferences.rebuild()
        if rebuilt.get("preferences"):
            logger.info("user preferences: %s reviewable preference(s) at startup", rebuilt["preferences"])
    except Exception:  # startup: preference retention must never block the app from starting
        logger.debug("preference signal retention skipped", exc_info=True)
    try:
        yield
    finally:
        store.close()
        stop_phoenix_server()


# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Real Estate Analysis API",
    description="Local, AI-powered analytical real estate intelligence backend service.",
    version="1.0.0",
    lifespan=lifespan,
)

# No CORS middleware: the bundled UI is same-origin (`connect-src 'self'`) and the
# personal routes require a bearer token. A cross-origin page must not call this API.

# Most of the JSON this service returns is GeoJSON: /api/houses was 1.51 MB uncompressed for
# 323 properties, and a map layer or choropleth is 50-245 KB. JSON repeats its keys on every
# feature, so gzip is not a marginal win here - it is 5-8x on the payloads that matter.
app.add_middleware(GZipMiddleware, minimum_size=1024)

# Ensure upload directory exists
settings.uploads_dir.mkdir(parents=True, exist_ok=True)

# Register modular service routers
app.include_router(auth_router)
app.include_router(houses_router)
app.include_router(chat_router)
app.include_router(bike_router)
app.include_router(transit_router)
app.include_router(system_router)
app.include_router(commute_router)
app.include_router(data_sources_router)
app.include_router(map_layers_router)
app.include_router(onboarding_router)
app.include_router(ontology_router)
app.include_router(jobs_router)
app.include_router(preferences_router)


# Prometheus metrics endpoint.  Metrics expose request and model-usage detail, so they use the
# same owner bearer token as the personal API even when the process binds to loopback.
@app.get("/metrics", include_in_schema=False, dependencies=[Depends(require_owner)])
@app.get("/metrics/", include_in_schema=False, dependencies=[Depends(require_owner)])
def metrics():
    """Expose Prometheus metrics; the owner bearer token is required."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST, headers={"Cache-Control": "no-store"})


# ── Optional static UI serving (for standalone local dev runs) ───────────────
# In containerized/service deployments, the dedicated Frontend service (Nginx)
# serves static files and proxies /api traffic. Mounting here allows running
# `python main.py` or `uvicorn main:app` directly without a separate web server.
static_dir = Path("static")
if static_dir.exists() and static_dir.is_dir():
    app.mount("/static", StaticFiles(directory="static"), name="static")

    def _asset_version(names: tuple[str, ...], length: int = 8) -> str:
        """SHA-1 of the named assets — changes whenever any of them changes."""
        h = hashlib.sha1()
        for name in names:
            p = static_dir / name
            if p.exists():
                h.update(p.read_bytes())
        return h.hexdigest()[:length]

    def _cache_bust(html: str, version: str) -> str:
        """Point every /static js/css reference at the given version."""
        return re.sub(
            r'(/static/[^"\']+\.(?:js|css))(\?v=[^"\']*)?',
            lambda m: f"{m.group(1)}?v={version}",
            html,
        )

    _STATIC_VER = _asset_version(
        (
            "sanitize.js",
            "api-auth.js",
            "app.js",
            "commute.js",
            "layers.js",
            "preferences.js",
            "style.css",
            "preferences.css",
        )
    )

    @app.get("/data", response_class=HTMLResponse)
    def data_page():
        """The Data page: schema map, dataset upload, and review of proposed catalog changes."""
        html = (static_dir / "data.html").read_text(encoding="utf-8")
        html = _cache_bust(html, _asset_version(("dom.js", "data.js", "data.css"), 10))
        return HTMLResponse(content=html, headers={"Cache-Control": "no-cache"})

    def _render_graph_page() -> HTMLResponse:
        """The ontology page: the data model's classes and relations, drawn as a graph."""
        html = (static_dir / "cache.html").read_text(encoding="utf-8")
        html = _cache_bust(html, _asset_version(("dom.js", "cache.js", "cache.css"), 10))
        return HTMLResponse(content=html, headers={"Cache-Control": "no-cache"})

    @app.get("/ontology", response_class=HTMLResponse)
    def ontology_page():
        return _render_graph_page()

    @app.get("/cache", response_class=HTMLResponse)
    def cache_page():
        """Historical URL for the same page; the issue called it the cache/connectedness page."""
        return _render_graph_page()

    @app.get("/", response_class=HTMLResponse)
    def root():
        html = (static_dir / "index.html").read_text(encoding="utf-8")
        client_config = json.dumps({"cartoApiKey": settings.carto_api_key}).replace("</", "<\\/")
        html = html.replace("</head>", f"<script>window.APP_CONFIG={client_config};</script>\n</head>", 1)
        html = _cache_bust(html, _STATIC_VER)
        return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=settings.app_host, port=settings.app_port, reload=True)
