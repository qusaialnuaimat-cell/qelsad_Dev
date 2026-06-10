"""QlSAD Seismic Celery Tasks — Phase 6."""

from __future__ import annotations
import base64
import time
from typing import Any
from backend.workers.celery_app import celery_app, QlSADTask
from backend.core.logging import get_logger

logger = get_logger(__name__)


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.seismic_tasks.ingest_segy_task",
                 soft_time_limit=1800, time_limit=1900)
def ingest_segy_task(self: QlSADTask, file_b64: str, filename: str, *,
                     load_data: bool = False, max_traces: int | None = None) -> dict[str, Any]:
    """Parse SEG-Y metadata and cache the survey summary."""
    from backend.services.seismic.parser import SEGYParser
    from backend.cache.redis_client import get_sync_redis
    from backend.cache.cache_manager import CacheTTL
    import tempfile, os

    task_id = self.request.id
    redis = get_sync_redis()
    self.update_progress(0, 4, description=f"Decoding {filename}")
    redis.publish_progress(task_id, 0, f"Starting SEG-Y ingest: {filename}")

    content = base64.b64decode(file_b64)
    self.update_progress(1, 4, description="Parsing SEG-Y headers")
    redis.publish_progress(task_id, 25, "Parsing headers")

    parser = SEGYParser()
    dataset = parser.parse_bytes(content, filename=filename, load_data=load_data, max_traces=max_traces)
    self.update_progress(2, 4, description="Caching survey metadata")
    redis.publish_progress(task_id, 75, "Caching metadata")

    summary = dataset.to_summary()
    cache_key = f"segy:{task_id}"
    redis.set_json("seismic_meta", cache_key, summary, ttl=CacheTTL.SEISMIC_METADATA)

    self.update_progress(4, 4, description="Complete")
    redis.publish_progress(task_id, 100, "SEG-Y ingest complete")
    logger.info("segy_ingest_complete", task_id=task_id, filename=filename,
                traces=summary.get("total_traces"))
    return {"status": "success", "summary": summary, "cache_key": cache_key, "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.seismic_tasks.compute_attributes_task",
                 soft_time_limit=900, time_limit=1000)
def compute_attributes_task(self: QlSADTask, file_b64: str, filename: str, *,
                             inline_number: int, attributes: list[str] | None = None,
                             apply_agc: bool = True) -> dict[str, Any]:
    """Compute seismic attributes for an inline section."""
    from backend.services.seismic.parser import SEGYParser
    from backend.services.seismic.trace_extractor import TraceExtractor
    from backend.services.seismic.attributes import AttributeEngine

    task_id = self.request.id
    redis = get_sync_redis_local()
    self.update_progress(0, 4, description="Parsing SEG-Y")

    content = base64.b64decode(file_b64)
    parser = SEGYParser()
    dataset = parser.parse_bytes(content, filename=filename, load_data=True)
    self.update_progress(1, 4, description="Extracting inline")

    extractor = TraceExtractor(dataset)
    section = extractor.extract_inline(inline_number)
    if apply_agc:
        section = extractor.apply_agc(section)

    self.update_progress(2, 4, description="Computing attributes")
    engine = AttributeEngine(sample_interval_ms=dataset.sample_interval_ms)
    attr_names = attributes or ["envelope", "instantaneous_frequency", "sweetness"]
    results: dict[str, Any] = {}
    for attr_name in attr_names:
        fn = getattr(engine, attr_name, None)
        if fn:
            r = fn(section.data)
            results[attr_name] = r.to_summary()

    self.update_progress(4, 4, description="Complete")
    return {"status": "success", "inline": inline_number, "attributes": results, "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.seismic_tasks.extract_inline_task",
                 soft_time_limit=120, time_limit=150)
def extract_inline_task(self: QlSADTask, file_b64: str, filename: str, *,
                        inline_number: int, apply_agc: bool = True) -> dict[str, Any]:
    """Extract a single inline and return basic statistics."""
    from backend.services.seismic.parser import SEGYParser
    from backend.services.seismic.trace_extractor import TraceExtractor
    import numpy as np

    content = base64.b64decode(file_b64)
    parser = SEGYParser()
    dataset = parser.parse_bytes(content, filename=filename, load_data=True)
    extractor = TraceExtractor(dataset)
    section = extractor.extract_inline(inline_number)
    if apply_agc:
        section = extractor.apply_agc(section)
    return {"status": "success", **section.to_summary(), "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.seismic_tasks.generate_synthetic_task",
                 soft_time_limit=300, time_limit=360)
def generate_synthetic_task(self: QlSADTask, las_cache_key: str, *,
                             wavelet_freq_hz: float = 35.0, record_length_ms: float = 4000.0,
                             sample_interval_ms: float = 2.0) -> dict[str, Any]:
    """Generate synthetic seismogram from a cached LAS dataset."""
    import numpy as np
    from backend.services.seismic.well_tie import WellTieEngine
    from backend.cache.redis_client import get_sync_redis

    redis = get_sync_redis()
    cached = redis.get_json("las_datasets", las_cache_key)
    if not cached:
        raise ValueError(f"LAS cache key '{las_cache_key}' not found.")

    curves = cached["curves"]
    header = cached.get("header", {})

    def _c(n: str) -> np.ndarray:
        raw = curves.get(n, [])
        return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)

    engine = WellTieEngine(sample_interval_ms=sample_interval_ms, record_length_ms=record_length_ms)
    synth = engine.generate_synthetic(
        _c("DEPTH"), _c("DT"), _c("RHOB"),
        well_name=header.get("well_name", "Well"),
        wavelet_freq_hz=wavelet_freq_hz,
    )
    return {
        "status": "success", "well_name": synth.well_name,
        "synthetic": synth.synthetic[:500].tolist(),
        "time_axis_ms": synth.twt_axis_ms[:500].tolist(),
        "formation_tops_twt": synth.formation_tops_twt,
        "completed_at": time.time(),
    }


def get_sync_redis_local():
    from backend.cache.redis_client import get_sync_redis
    return get_sync_redis()
