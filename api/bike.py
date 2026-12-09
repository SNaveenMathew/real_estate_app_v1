"""HTTP API endpoints for bicycle routing."""

from __future__ import annotations

import traceback
from fastapi import APIRouter, Depends, HTTPException

from services import bike_routing
from api.auth import require_owner
from api.common import BikeRouteRequest

router = APIRouter(tags=["bike"])


@router.post("/api/bike/route", dependencies=[Depends(require_owner)])
async def get_bike_route(req: BikeRouteRequest):
    """Find a bicycle route between place names or addresses."""
    try:
        result = await bike_routing.route_bike(req.start, req.end, city=req.city)
        try:
            from services import preferences as user_preferences

            user_preferences.record_route("bike", start=req.start, end=req.end, city=req.city)
        except Exception:
            pass  # route evidence is best-effort; the route is the product
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"Bike routing service error: {e}")
