"""HTTP API for the user-preference layer.

The panel is a review surface, not a settings form that silently rewrites the
assistant: every suggestion has its evidence, and only an explicit confirm can
make it durable.  All handlers are plain ``def`` and run in FastAPI's worker
pool because they read DuckDB (db/duckdb_store.py gives each thread its cursor).

    GET    /api/preferences              profile: facts, summary, suggestions, confirmed, dismissed
    POST   /api/preferences/refresh      rebuild from retained evidence and return the profile
    POST   /api/preferences/layer        {layer, on} -> a map layer was turned on
    POST   /api/preferences/confirm      {preference_key, value?} -> durable preference
    POST   /api/preferences/dismiss      {preference_key, days?} -> cooling-off suppression
    POST   /api/preferences/reset        {preference_key?, include_confirmed?} -> undo decisions
    PUT    /api/preferences/fact         {fact_key, value} -> explicit profile fact
    DELETE /api/preferences/fact/{key}   remove one fact
    DELETE /api/preferences              {include_confirmed?} -> forget learned memory; saved homes stay
    GET    /api/preferences/context      the exact confirmed-only prompt block

Every route requires the owner bearer token (``api/auth.py``).
"""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from api.auth import require_owner
from config import settings
from services import preferences

router = APIRouter(
    prefix="/api/preferences",
    tags=["preferences"],
    dependencies=[Depends(require_owner)],
)

_FACT_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_LAYER_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class PreferenceRequest(BaseModel):
    preference_key: str


class ConfirmRequest(PreferenceRequest):
    value: object | None = None


class DismissRequest(PreferenceRequest):
    days: int | None = None


class ResetRequest(BaseModel):
    preference_key: str | None = None
    include_confirmed: bool = False


class FactRequest(BaseModel):
    fact_key: str
    value: object


class LayerRequest(BaseModel):
    layer: str
    on: bool = True
    session_id: str | None = None


class DeleteRequest(BaseModel):
    include_confirmed: bool = True


@router.get("")
def get_profile():
    return preferences.profile()


@router.get("/context")
def get_context():
    return {
        "enabled": bool(getattr(settings, "preferences_enabled", True)),
        "context": preferences.prompt_context(),
        "applies_defaults": bool(getattr(settings, "preferences_apply_defaults", True)),
    }


@router.post("/refresh")
def refresh():
    removed = preferences.purge()
    result = preferences.rebuild()
    return {**preferences.profile(), "purged_signals": removed, "rebuild": result}


@router.post("/layer")
def layer_used(req: LayerRequest):
    if not req.on or not _LAYER_KEY.match(req.layer):
        return {"recorded": False}
    return {"recorded": preferences.record_layer_use(req.layer, session_id=req.session_id)}


@router.post("/confirm")
def confirm(req: ConfirmRequest):
    try:
        return preferences.confirm(req.preference_key, req.value)
    except KeyError:
        raise HTTPException(404, "Unknown preference")


@router.post("/dismiss")
def dismiss(req: DismissRequest):
    try:
        return preferences.dismiss(req.preference_key, req.days)
    except KeyError:
        raise HTTPException(404, "Unknown preference")


@router.post("/reset")
def reset(req: ResetRequest):
    return preferences.reset(req.preference_key, include_confirmed=req.include_confirmed)


@router.put("/fact")
def put_fact(req: FactRequest):
    if not _FACT_KEY.match(req.fact_key):
        raise HTTPException(422, "fact_key must be lower snake_case")
    return preferences.set_fact(req.fact_key, req.value)


@router.delete("/fact/{fact_key}")
def delete_fact(fact_key: str):
    if not _FACT_KEY.match(fact_key):
        raise HTTPException(422, "fact_key must be lower snake_case")
    return preferences.delete_fact(fact_key)


@router.delete("")
def delete_all(req: DeleteRequest = DeleteRequest()):
    return preferences.delete_all(include_confirmed=req.include_confirmed)
