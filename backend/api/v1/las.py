"""
QlSAD LAS & Petrophysics API — Phase 3
=========================================
REST endpoints for well-log management, LAS parsing, and
petrophysical interpretation.

Endpoints:
  POST /las/parse          — Parse uploaded LAS bytes
  POST /las/petrophysics   — Run petrophysics on cached dataset
  GET  /las/{cache_key}/summary    — Get dataset summary
  GET  /las/{cache_key}/curves     — List available curves
  GET  /las/{cache_key}/curve/{name} — Get curve array data
  GET  /wells              — List registered wells
  POST /wells              — Register a new well
  GET  /wells/{well_id}    — Get well metadata
  GET  /formations         — List Libyan formations database
  GET  /formations/{name}  — Get formation details
"""

from __future__ import annotations

import base64
from typing import Any

from fastapi import APIRouter, HTTPException, UploadFile, File, Query, status

from backend.core.exceptions import LASParseError, PetrophysicsError
from backend.core.logging import get_logger
from backend.schemas.las import (
    LASDatasetSummary, LASParseRequest, PetrophysicsRequest,
    ReservoirSummaryResponse, CurveDataResponse,
)

router = APIRouter()
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# LAS Parsing
# ---------------------------------------------------------------------------

@router.post(
    "/parse",
    tags=["Well Logs"],
    summary="Parse a LAS file and return dataset summary",
    description=(
        "Upload a LAS file as multipart/form-data. The file is parsed, normalised, "
        "and the summary is returned. The full curve data is cached in Redis and "
        "accessible via the returned ``cache_key`` for 2 hours."
    ),
)
async def parse_las_file(
    file: UploadFile = File(..., description="LAS file (.las / .las2)"),
    basin: str = Query(default="SIRTE", description="Libyan basin context"),
    normalize: bool = Query(default=True),
    despike: bool = Query(default=True),
    resample_step_m: float = Query(default=0.1524, gt=0.01),
    async_processing: bool = Query(default=False,
                                    description="Submit to Celery queue instead of inline parse"),
) -> dict[str, Any]:
    """Parse an uploaded LAS file."""
    content = await file.read()
    filename = file.filename or "upload.las"

    if async_processing:
        try:
            from backend.workers.tasks.las_tasks import parse_las_file_task
            from backend.workers.celery_app import QUEUE_HIGH
            b64 = base64.b64encode(content).decode()
            result = parse_las_file_task.apply_async(
                args=[b64, filename],
                kwargs={"basin": basin, "normalize": normalize, "despike": despike,
                        "resample_step_m": resample_step_m},
                queue=QUEUE_HIGH,
            )
            logger.info("las_parse_submitted", task_id=result.id, filename=filename)
            return {"task_id": result.id, "status": "submitted", "filename": filename}
        except Exception as exc:
            logger.warning("celery_unavailable_falling_back_inline", error=str(exc))

    # Inline parse
    try:
        from backend.services.las.parser import LASParser
        from backend.services.las.normalizer import LASNormalizer

        parser = LASParser()
        dataset = parser.parse_bytes(content, filename=filename)

        if normalize:
            normalizer = LASNormalizer()
            dataset, _ = normalizer.normalize(dataset, despike=despike, clip_outliers=True)
            dataset = normalizer.resample(dataset, step_m=resample_step_m)
            dataset = normalizer.fill_short_gaps(dataset)

        summary = dataset.to_summary()
        summary["basin"] = basin

        # Cache result
        try:
            from backend.cache.redis_client import get_redis
            from backend.cache.cache_manager import CacheTTL
            import json
            redis = await get_redis()
            cache_key = f"las_data:inline_{filename.replace('.', '_')}"
            curves_data: dict[str, Any] = {"DEPTH": dataset.depth.tolist()}
            for curve in dataset.available_curves:
                arr = dataset.get_curve(curve)
                if arr is not None:
                    import numpy as np
                    curves_data[curve] = [None if (v != v) else float(v) for v in arr]
            await redis.set_json(
                "las_datasets", cache_key,
                {"summary": summary, "curves": curves_data,
                 "header": {"well_name": dataset.header.well_name,
                            "uwi": dataset.header.uwi,
                            "field": dataset.header.field_name,
                            "company": dataset.header.company,
                            "depth_unit": dataset.header.depth_unit}},
                ttl=CacheTTL.LAS_PARSED,
            )
            summary["cache_key"] = cache_key
        except Exception:
            pass

        return {"status": "success", "summary": summary}

    except LASParseError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": exc.message})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post(
    "/petrophysics",
    response_model=dict,
    tags=["Well Logs"],
    summary="Run petrophysics on a cached LAS dataset",
)
async def run_petrophysics(
    request: PetrophysicsRequest,
    async_processing: bool = Query(default=False),
) -> dict[str, Any]:
    """Run the full petrophysical workflow on a previously parsed LAS dataset."""
    if async_processing:
        try:
            from backend.workers.tasks.las_tasks import run_petrophysics_task
            from backend.workers.celery_app import QUEUE_HIGH
            result = run_petrophysics_task.apply_async(
                args=[request.las_cache_key],
                kwargs={"basin": request.basin, "formation": request.formation,
                        "lithology": request.lithology, "vsh_method": request.vsh_method,
                        "sw_irr": request.sw_irr, "rsh": request.rsh},
                queue=QUEUE_HIGH,
            )
            return {"task_id": result.id, "status": "submitted"}
        except Exception as exc:
            logger.warning("celery_unavailable", error=str(exc))

    # Inline execution
    try:
        import numpy as np
        from backend.cache.redis_client import get_redis
        from backend.cache.cache_manager import CacheTTL
        from backend.config.settings import LibyanBasin
        from backend.services.petrophysics.calibration import get_calibration
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.clastic import ClasticWorkflow
        from backend.services.geology.reservoir import ReservoirCharacteriser

        redis = await get_redis()
        cached = await redis.get_json("las_datasets", request.las_cache_key)
        if not cached:
            raise HTTPException(status_code=404,
                                detail=f"Cache key '{request.las_cache_key}' not found or expired.")

        curves = cached["curves"]
        header = cached.get("header", {})

        def _curve(name: str) -> np.ndarray:
            raw = curves.get(name, [])
            return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)

        depth = _curve("DEPTH"); gr = _curve("GR"); rhob = _curve("RHOB")
        nphi  = _curve("NPHI")
        rt    = _curve("RT") if "RT" in curves else _curve("ILD")
        pe    = _curve("PE") if "PE" in curves else None
        dt    = _curve("DT") if "DT" in curves else None

        try:
            basin_enum = LibyanBasin(request.basin.upper())
        except ValueError:
            basin_enum = LibyanBasin.SIRTE

        calibration = get_calibration(basin_enum)

        if request.lithology == "clastic":
            workflow = ClasticWorkflow(calibration, formation=request.formation)
            result = workflow.run(depth, gr, rhob, nphi, rt, rsh=request.rsh,
                                   sw_irr=request.sw_irr, vsh_method=request.vsh_method)
        else:
            workflow = CarbonateWorkflow(calibration, formation=request.formation or "")
            result = workflow.run(
                depth, gr, rhob, nphi, rt,
                pe=pe if pe is not None and not np.all(np.isnan(pe)) else None,
                dt=dt if dt is not None and not np.all(np.isnan(dt)) else None,
                rsh=request.rsh, sw_irr=request.sw_irr, vsh_method=request.vsh_method,
            )

        rc = ReservoirCharacteriser()
        reservoir = rc.characterise(result, well_name=header.get("well_name", "Unknown"),
                                     formation=request.formation or "Unknown",
                                     basin=request.basin)
        return {"status": "success", "reservoir_summary": reservoir.to_dict()}

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Cached dataset access
# ---------------------------------------------------------------------------

@router.get(
    "/{cache_key}/summary",
    tags=["Well Logs"],
    summary="Get summary for a cached LAS dataset",
)
async def get_las_summary(cache_key: str) -> dict[str, Any]:
    from backend.cache.redis_client import get_redis
    redis = await get_redis()
    cached = await redis.get_json("las_datasets", cache_key)
    if not cached:
        raise HTTPException(status_code=404, detail="Cache key not found or expired.")
    return cached.get("summary", {})


@router.get("/{cache_key}/curves", tags=["Well Logs"], summary="List curves in a cached LAS dataset")
async def list_curves(cache_key: str) -> dict[str, Any]:
    from backend.cache.redis_client import get_redis
    redis = await get_redis()
    cached = await redis.get_json("las_datasets", cache_key)
    if not cached:
        raise HTTPException(status_code=404, detail="Cache key not found.")
    curves = cached.get("curves", {})
    return {"curves": [c for c in curves if c != "DEPTH"], "depth_present": "DEPTH" in curves}


@router.get("/{cache_key}/curve/{curve_name}", tags=["Well Logs"],
            summary="Get a single curve array with its depth")
async def get_curve_data(
    cache_key: str, curve_name: str,
    depth_min: float | None = Query(default=None),
    depth_max: float | None = Query(default=None),
) -> CurveDataResponse:
    import numpy as np
    from backend.cache.redis_client import get_redis
    redis = await get_redis()
    cached = await redis.get_json("las_datasets", cache_key)
    if not cached:
        raise HTTPException(status_code=404, detail="Cache key not found.")
    curves = cached.get("curves", {})
    name_upper = curve_name.upper()
    if name_upper not in curves:
        raise HTTPException(status_code=404,
                            detail=f"Curve '{curve_name}' not in this dataset. Available: {list(curves.keys())}")
    depth_raw = curves.get("DEPTH", [])
    values_raw = curves[name_upper]
    depth_arr = np.array([0.0 if v is None else v for v in depth_raw])
    mask = np.ones(len(depth_arr), dtype=bool)
    if depth_min is not None: mask &= depth_arr >= depth_min
    if depth_max is not None: mask &= depth_arr <= depth_max
    depth_f = [float(v) for v in depth_arr[mask]]
    values_f = [values_raw[i] for i in range(len(values_raw)) if mask[i]]
    header = cached.get("header", {})
    return CurveDataResponse(
        well_name=header.get("well_name", "Unknown"), curve=name_upper,
        depth=depth_f, values=values_f,
        depth_range_m=[min(depth_f), max(depth_f)] if depth_f else [0.0, 0.0],
    )


# ---------------------------------------------------------------------------
# Formation database
# ---------------------------------------------------------------------------

@router.get("/formations", tags=["Geology"], summary="List Libyan formations database")
async def list_formations(
    basin: str | None = Query(default=None, description="SIRTE|MURZUQ|GHADAMES|CYRENAICA"),
    role: str | None = Query(default=None, description="reservoir|seal|source"),
) -> dict[str, Any]:
    from backend.services.geology.formations import FormationDatabase
    db = FormationDatabase()
    formations = db.to_dict_list(basin=basin)
    if role:
        formations = [f for f in formations if f.get("role") == role.lower()]
    return {"formations": formations, "count": len(formations)}


@router.get("/formations/{name}", tags=["Geology"], summary="Get a formation by name")
async def get_formation(name: str) -> dict[str, Any]:
    from backend.services.geology.formations import FormationDatabase
    db = FormationDatabase()
    formation = db.get(name)
    if not formation:
        raise HTTPException(status_code=404, detail=f"Formation '{name}' not found.")
    return {"name": formation.name, "basin": formation.basin, "age": formation.age,
            "lithology": formation.lithology.value, "role": formation.role.value,
            "depth_range_m": list(formation.depth_range_m), "notes": formation.notes,
            "aliases": list(formation.aliases), "gr_range_api": list(formation.gr_range_api),
            "porosity_range": list(formation.porosity_range)}
