"""HTTP API endpoints for houses, property documents, favorites, photos, and NRI risk.

Threading: these handlers are plain ``def``. Every one of them reads or writes DuckDB or
Chroma and nothing on the way waits, so FastAPI runs them in its worker pool and the
store's per-thread cursors (db/duckdb_store.py) serve each thread its own handle. As
``async def`` they held the event loop for the whole query - a 1.4 MB ``/api/houses``
payload froze every other request for the duration.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.encoders import jsonable_encoder

from api.auth import require_owner
from api.common import safe_dict, DocumentRequest
from api.uploads import sanitize_filename, save_stream, sniff_image_extension
from config import settings
import db.duckdb_store as store
import db.vector_store as vs
from services import preferences as user_preferences

router = APIRouter(tags=["houses"])


@router.get("/api/houses", dependencies=[Depends(require_owner)])
def get_houses(
    request: Request,
    west: float | None = None,
    south: float | None = None,
    east: float | None = None,
    north: float | None = None,
    city: str | None = None,
):
    """Return houses as a GeoJSON FeatureCollection.

    Two things make the payload affordable: a viewport (``west/south/east/north``, all four or
    none, plus an optional exact ``city``) so the map can ask for what it is showing instead of
    every property, and a strong ``ETag`` over the serialised body, so a client that already has
    the collection gets a 304 rather than 1.5 MB of unchanged GeoJSON.
    """
    bounds = (west, south, east, north)
    if any(v is not None for v in bounds):
        if any(v is None for v in bounds):
            raise HTTPException(400, "west, south, east and north must be given together")
        if west >= east or south >= north:
            raise HTTPException(400, "bbox must satisfy west < east and south < north")
        bounds = (west, south, east, north)
    else:
        bounds = None
    city_key = (city or "").strip().lower() or None

    houses = store.get_all_houses()
    features = []
    for h in houses:
        h = safe_dict(h)
        if h.get("lat") is None or h.get("lon") is None:
            continue
        if bounds is not None and not (bounds[0] <= h["lon"] <= bounds[2] and bounds[1] <= h["lat"] <= bounds[3]):
            continue
        if city_key is not None and str(h.get("city") or "").strip().lower() != city_key:
            continue
        props = {k: v for k, v in h.items() if k not in ("lat", "lon", "raw_json")}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [h["lon"], h["lat"]]},
                "properties": props,
            }
        )

    body = json.dumps(
        jsonable_encoder({"type": "FeatureCollection", "features": features}), separators=(",", ":")
    ).encode()
    etag = '"' + hashlib.md5(body).hexdigest() + '"'
    headers = {"ETag": etag, "Cache-Control": "no-cache"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


@router.get("/api/house/{house_id}", dependencies=[Depends(require_owner)])
def get_house(house_id: str):
    house = store.get_house(house_id)
    if not house:
        raise HTTPException(404, "House not found")
    try:
        user_preferences.record_house_view(house_id)
    except Exception:
        pass  # a preference signal is never allowed to fail a house view
    house = safe_dict(house)
    docs = vs.get_house_documents(house_id)
    nri = None
    if house.get("tract_fips"):
        nri = store.get_nri_for_tract(house["tract_fips"])
        if nri:
            nri = safe_dict(nri)
    history = [safe_dict(h) for h in store.get_house_history(house_id)]
    return {"house": house, "documents": docs, "nri": nri, "history": history}


@router.post("/api/house/{house_id}/favorite", dependencies=[Depends(require_owner)])
def toggle_favorite(house_id: str):
    """Toggle the favorite status of a house."""
    house = store.get_house(house_id)
    if not house:
        raise HTTPException(404, "House not found")
    new_val = store.toggle_favorite(house_id)
    try:
        user_preferences.record_favorite(house_id, new_val)
    except Exception:
        pass  # the favorite already changed; memory catches up on the next rebuild
    return {"house_id": house_id, "is_favorite": new_val}


@router.put("/api/house/{house_id}/description", dependencies=[Depends(require_owner)])
def update_description(house_id: str, req: DocumentRequest):
    """Replace the single stored description for a house."""
    house = store.get_house(house_id)
    if not house:
        raise HTTPException(404, "House not found")
    if not req.text.strip():
        raise HTTPException(400, "Text is empty")
    doc_id = vs.upsert_description(house_id, req.text)
    return {"status": "saved", "doc_id": doc_id}


@router.delete("/api/house/{house_id}/description", dependencies=[Depends(require_owner)])
def delete_description(house_id: str):
    """Delete the stored description for a house."""
    house = store.get_house(house_id)
    if not house:
        raise HTTPException(404, "House not found")
    desc = vs.get_description(house_id)
    if not desc:
        return {"status": "not_found"}
    vs.delete_document(desc["id"])
    return {"status": "deleted"}


@router.get("/api/house/{house_id}/description", dependencies=[Depends(require_owner)])
def get_description_endpoint(house_id: str):
    """Get the stored description for a house."""
    desc = vs.get_description(house_id)
    return {"description": desc}


@router.post("/api/house/{house_id}/photo", dependencies=[Depends(require_owner)])
def upload_photo(
    house_id: str,
    file: UploadFile = File(...),
    caption: str = Form(""),
):
    """Upload a photo for a house. Stores the file and a reference in the vector DB.

    The client supplies neither the path nor the type: ``house_id`` is sanitized because
    it becomes a directory name, the file is streamed under ``photo_max_upload_mb``, and
    the stored extension comes from the bytes Pillow decoded - never from the filename or
    Content-Type.
    """
    house = store.get_house(house_id)
    if not house:
        raise HTTPException(404, "House not found")

    limit = int(getattr(settings, "photo_max_upload_mb", 10)) * 1024 * 1024
    house_dir = Path(settings.uploads_dir) / sanitize_filename(house_id, fallback="house")
    house_dir.mkdir(parents=True, exist_ok=True)

    staged = house_dir / f".{uuid.uuid4().hex}.part"  # never visible under a serving name while it is checked
    save_stream(file.file, staged, max_bytes=limit)
    try:
        ext = sniff_image_extension(staged)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise

    stem = Path(sanitize_filename(file.filename, fallback="photo")).stem[:60]
    dest = house_dir / f"{stem}-{uuid.uuid4().hex[:8]}{ext}"
    staged.replace(dest)

    doc_id = vs.add_photo(house_id, dest, caption=caption[:500])
    return {"status": "uploaded", "doc_id": doc_id, "path": str(dest)}


@router.get("/api/house/{house_id}/documents", dependencies=[Depends(require_owner)])
def get_documents(house_id: str):
    docs = vs.get_house_documents(house_id)
    return {"documents": docs}


@router.get("/api/nri/{tract_fips}")
def get_nri(tract_fips: str):
    nri = store.get_nri_for_tract(tract_fips)
    if not nri:
        raise HTTPException(404, "NRI data not found for this tract")
    return nri
