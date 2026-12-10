"""HTTP API endpoints for system stats and client configuration."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from api.auth import require_owner
from config import settings
import db.duckdb_store as store
import db.vector_store as vs

router = APIRouter(tags=["system"])


@router.get("/healthz", include_in_schema=False)
def healthz():
    """Shared liveness endpoint for container and process health checks."""
    return {"status": "ok"}


@router.get("/api/stats", dependencies=[Depends(require_owner)])
def stats(response: Response):
    """Application counts for the map badge; the owner bearer token is required."""
    response.headers["Cache-Control"] = "no-store"
    houses = store.query("SELECT COUNT(*) as n FROM houses").iloc[0]["n"]
    tracts = store.query("SELECT COUNT(*) as n FROM nri_tracts").iloc[0]["n"]
    sold = store.query("SELECT COUNT(*) as n FROM sold_homes").iloc[0]["n"]
    wal_recoveries = store.wal_recovery_count()
    crime = store.query("SELECT COUNT(*) as n FROM crime_incidents").iloc[0]["n"]
    docs = vs.collection_count()
    return {
        "houses": int(houses),
        "nri_tracts": int(tracts),
        "sold_homes": int(sold),
        "crime_incidents": int(crime),
        "vector_documents": docs,
        "wal_recoveries": wal_recoveries,
    }


@router.get("/api/config")
def get_client_config():
    """Return runtime client configuration (e.g. Map tiles API key)."""
    return {
        "cartoApiKey": settings.carto_api_key,
    }
