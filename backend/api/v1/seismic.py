"""
QlSAD Seismic API — Phase 5
==============================
REST endpoints for SEG-Y survey management, trace extraction,
seismic attribute computation, and well-to-seismic tie.
"""

from __future__ import annotations
import base64
from typing import Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from backend.core.exceptions import SeismicParseError
from backend.core.logging import get_logger
from backend.schemas.seismic import (
    SeismicDatasetSummary, InlineRequest, CrosslineRequest,
    TimeSliceRequest, AttributeRequest, WellTieRequest,
)

router = APIRouter()
logger = get_logger(__name__)


@router.post("/parse", tags=["Seismic"], summary="Parse SEG-Y file and return survey metadata")
async def parse_segy(
    file: UploadFile = File(...),
    load_data: bool = Query(default=False, description="Load full trace array into memory"),
    max_traces: int | None = Query(default=None, ge=1),
    async_processing: bool = Query(default=False),
) -> dict[str, Any]:
    content = await file.read()
    filename = file.filename or "survey.segy"

    if async_processing:
        try:
            from backend.workers.tasks.seismic_tasks import ingest_segy_task
            from backend.workers.celery_app import QUEUE_BULK
            b64 = base64.b64encode(content).decode()
            result = ingest_segy_task.apply_async(
                args=[b64, filename], kwargs={"load_data": load_data, "max_traces": max_traces},
                queue=QUEUE_BULK,
            )
            return {"task_id": result.id, "status": "submitted", "filename": filename}
        except Exception as exc:
            logger.warning("celery_unavailable", error=str(exc))

    try:
        from backend.services.seismic.parser import SEGYParser
        parser = SEGYParser()
        dataset = parser.parse_bytes(content, filename=filename,
                                      load_data=load_data, max_traces=max_traces)

        # Cache dataset if data was loaded
        cache_key = None
        if load_data and dataset.data is not None:
            try:
                from backend.cache.redis_client import get_redis
                from backend.cache.cache_manager import CacheTTL
                import pickle
                redis = await get_redis()
                cache_key = f"segy:inline_{filename.replace('.', '_')}"
                # Store summary only in JSON; full data via cache key for trace extraction
                await redis.set_json("seismic_meta", cache_key, dataset.to_summary(),
                                     ttl=CacheTTL.SEISMIC_METADATA)
            except Exception:
                pass

        summary = dataset.to_summary()
        if cache_key:
            summary["cache_key"] = cache_key
        return {"status": "success", "survey": summary}

    except SeismicParseError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": exc.message})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/surveys", tags=["Seismic"], summary="List cached seismic surveys")
async def list_surveys() -> dict[str, Any]:
    try:
        from backend.cache.redis_client import get_redis
        redis = await get_redis()
        # Return any cached survey metadata
        return {"surveys": [], "message": "Survey listing requires database integration (Phase 8)"}
    except Exception as exc:
        return {"surveys": [], "error": str(exc)}


@router.post("/attributes/compute", tags=["Seismic"],
             summary="Compute a seismic attribute on an inline section")
async def compute_attribute(
    file: UploadFile = File(..., description="SEG-Y file"),
    inline_number: int = Query(...),
    attribute: str = Query(default="envelope",
                            description="envelope|instantaneous_phase|instantaneous_frequency|sweetness|rms_amplitude"),
    window_ms: float = Query(default=100.0, ge=10.0),
    apply_agc: bool = Query(default=True),
) -> dict[str, Any]:
    try:
        content = await file.read()
        filename = file.filename or "survey.segy"
        from backend.services.seismic.parser import SEGYParser
        from backend.services.seismic.trace_extractor import TraceExtractor
        from backend.services.seismic.attributes import AttributeEngine

        parser = SEGYParser()
        dataset = parser.parse_bytes(content, filename=filename, load_data=True)
        extractor = TraceExtractor(dataset)
        section = extractor.extract_inline(inline_number)

        if apply_agc:
            section = extractor.apply_agc(section, window_ms=250.0)

        engine = AttributeEngine(sample_interval_ms=dataset.sample_interval_ms)
        attr_map = {
            "envelope": engine.envelope,
            "instantaneous_phase": engine.instantaneous_phase,
            "instantaneous_frequency": engine.instantaneous_frequency,
            "sweetness": engine.sweetness,
            "rms_amplitude": lambda d: engine.rms_amplitude(d, window_ms=window_ms),
        }
        fn = attr_map.get(attribute, engine.envelope)
        result = fn(section.data)

        return {
            "status": "success", "attribute": result.name,
            "units": result.units, "description": result.description,
            "summary": result.to_summary(),
        }
    except SeismicParseError as exc:
        raise HTTPException(status_code=422, detail=exc.message)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/well-tie", tags=["Seismic"], summary="Generate synthetic seismogram for well tie")
async def well_tie(
    segy_file: UploadFile = File(..., description="SEG-Y file"),
    las_cache_key: str = Query(..., description="Cache key from parsed LAS file"),
    wavelet_freq_hz: float = Query(default=35.0, ge=5.0, le=150.0),
    wavelet_type: str = Query(default="ricker"),
) -> dict[str, Any]:
    try:
        import numpy as np
        from backend.cache.redis_client import get_redis
        from backend.services.seismic.parser import SEGYParser
        from backend.services.seismic.well_tie import WellTieEngine

        # Load cached LAS curves
        redis = await get_redis()
        cached = await redis.get_json("las_datasets", las_cache_key)
        if not cached:
            raise HTTPException(status_code=404, detail="LAS cache key not found.")

        curves = cached["curves"]
        header = cached.get("header", {})

        def _c(n: str) -> np.ndarray:
            raw = curves.get(n, [])
            return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)

        depth = _c("DEPTH"); dt = _c("DT"); rhob = _c("RHOB")

        # Parse SEG-Y (geometry scan only for speed)
        content = await segy_file.read()
        filename = segy_file.filename or "survey.segy"
        parser = SEGYParser()
        dataset = parser.parse_bytes(content, filename=filename, load_data=True, max_traces=5000)

        engine = WellTieEngine(
            sample_interval_ms=dataset.sample_interval_ms,
            record_length_ms=dataset.record_length_ms,
        )
        synthetic = engine.generate_synthetic(
            depth, dt, rhob,
            well_name=header.get("well_name", "Well"),
            wavelet_freq_hz=wavelet_freq_hz, wavelet_type=wavelet_type,
        )

        return {
            "status": "success",
            "well_name": synthetic.well_name,
            "wavelet": synthetic.wavelet.name,
            "formation_tops_twt": synthetic.formation_tops_twt,
            "synthetic_trace": synthetic.synthetic[:500].tolist(),
            "time_axis_ms": synthetic.twt_axis_ms[:500].tolist(),
            "record_length_ms": dataset.record_length_ms,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
