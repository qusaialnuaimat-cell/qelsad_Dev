"""
QlSAD LAS Celery Tasks
========================
Async task wrappers for the LAS parsing and petrophysics engine.

These tasks move heavy well-log computation off the API thread and
into the Celery worker pool, keeping the UI responsive during
multi-well analysis or large LAS file parsing.

Tasks:
  parse_las_file_task       — Parse a LAS file from base64 bytes
  run_petrophysics_task     — Run full petrophysics on a parsed dataset
  batch_las_ingestion_task  — Ingest multiple LAS files sequentially

All tasks emit granular PROGRESS updates via ``update_progress()``
and publish real-time events to Redis pub/sub.

Serialisation:
  LAS data is too large for JSON task arguments. File bytes are passed
  as base64-encoded strings; results are stored in Redis via the
  result cache, not inline in Celery's result backend.

Usage::

    from backend.workers.tasks.las_tasks import (
        parse_las_file_task,
        run_petrophysics_task,
    )
    import base64

    # Submit LAS parse job
    with open("A1-NC174.las", "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    result = parse_las_file_task.apply_async(
        args=[b64, "A1-NC174.las"],
        kwargs={"basin": "SIRTE"},
        queue="qlsad.high",
    )
    print(result.id)
"""

from __future__ import annotations

import base64
import time
from typing import Any

from backend.workers.celery_app import celery_app, QlSADTask
from backend.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# LAS file parsing task
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    base=QlSADTask,
    name="backend.workers.tasks.las_tasks.parse_las_file_task",
    soft_time_limit=300,
    time_limit=360,
)
def parse_las_file_task(
    self: QlSADTask,
    file_b64: str,
    filename: str,
    *,
    basin: str = "SIRTE",
    normalize: bool = True,
    resample_step_m: float = 0.1524,
    despike: bool = True,
) -> dict[str, Any]:
    """
    Parse a LAS file and return a JSON-serialisable dataset summary.

    The full parsed dataset is cached in Redis under the key
    ``las_datasets:{task_id}`` for downstream petrophysics tasks.

    Args:
        file_b64:          Base64-encoded LAS file bytes.
        filename:          Original filename (used for logging and error messages).
        basin:             Libyan basin for geological context (default: SIRTE).
        normalize:         Apply unit normalisation and outlier clipping.
        resample_step_m:   Depth resampling step in metres (0.1524 = 0.5 ft).
        despike:           Apply running-median despiking to noisy curves.

    Returns:
        A JSON-serialisable dict containing the dataset summary and
        all curve statistics. Full array data is stored in Redis.
    """
    from backend.services.las.parser import LASParser
    from backend.services.las.normalizer import LASNormalizer
    from backend.cache.redis_client import get_sync_redis
    from backend.cache.cache_manager import CacheTTL
    import json

    task_id = self.request.id
    redis = get_sync_redis()

    self.update_progress(0, 5, description=f"Starting LAS parse: {filename}")
    redis.publish_progress(task_id, 0, f"Starting: {filename}")

    try:
        # 1. Decode bytes
        self.update_progress(1, 5, description="Decoding file bytes")
        content = base64.b64decode(file_b64)

        # 2. Parse
        self.update_progress(2, 5, description="Parsing LAS structure")
        parser = LASParser()
        dataset = parser.parse_bytes(content, filename=filename)

        # 3. Normalise
        if normalize:
            self.update_progress(3, 5, description="Normalising curves and units")
            normalizer = LASNormalizer()
            dataset, norm_report = normalizer.normalize(
                dataset, despike=despike, clip_outliers=True
            )
            dataset = normalizer.resample(dataset, step_m=resample_step_m)
            dataset = normalizer.fill_short_gaps(dataset, max_gap_m=2.0)

        # 4. Build summary
        self.update_progress(4, 5, description="Building dataset summary")
        summary = dataset.to_summary()
        summary["task_id"] = task_id
        summary["basin"] = basin
        summary["normalized"] = normalize

        # 5. Cache full numpy arrays for downstream petrophysics tasks
        # Arrays are stored as lists (JSON-serialisable) with a 2-hour TTL
        curves_data: dict[str, list[float]] = {}
        curves_data["DEPTH"] = dataset.depth.tolist()
        for curve in dataset.available_curves:
            arr = dataset.get_curve(curve)
            if arr is not None:
                curves_data[curve] = [None if v != v else float(v) for v in arr]  # NaN → None

        cache_key = f"las_data:{task_id}"
        redis.set_json(
            "las_datasets", cache_key,
            {
                "summary": summary,
                "curves": curves_data,
                "header": {
                    "well_name": dataset.header.well_name,
                    "uwi": dataset.header.uwi,
                    "field": dataset.header.field_name,
                    "company": dataset.header.company,
                    "depth_unit": dataset.header.depth_unit,
                    "null_value": dataset.header.null_value,
                },
            },
            ttl=CacheTTL.LAS_PARSED,
        )

        self.update_progress(5, 5, description="Complete")
        redis.publish_progress(task_id, 100, "LAS parsing complete", {"filename": filename})

        logger.info(
            "las_parse_task_complete",
            task_id=task_id,
            filename=filename,
            well=summary.get("well_name"),
            curves=len(dataset.available_curves),
        )

        return {
            "status": "success",
            "summary": summary,
            "cache_key": cache_key,
            "completed_at": time.time(),
        }

    except Exception as exc:
        logger.error("las_parse_task_failed", task_id=task_id, filename=filename, error=str(exc))
        redis.publish_progress(task_id, 0, f"Failed: {exc}")
        raise


# ---------------------------------------------------------------------------
# Petrophysics task
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    base=QlSADTask,
    name="backend.workers.tasks.las_tasks.run_petrophysics_task",
    soft_time_limit=600,
    time_limit=700,
)
def run_petrophysics_task(
    self: QlSADTask,
    las_cache_key: str,
    *,
    basin: str = "SIRTE",
    formation: str | None = None,
    lithology: str = "carbonate",
    vsh_method: str = "larionov_tertiary",
    sw_irr: float = 0.20,
    rsh: float = 2.0,
) -> dict[str, Any]:
    """
    Run the full petrophysical workflow on a cached LAS dataset.

    Requires a prior ``parse_las_file_task`` run whose cache key is provided.
    Supports both carbonate and clastic lithofacies workflows.

    Args:
        las_cache_key:  Redis cache key from ``parse_las_file_task``.
        basin:          Libyan basin for calibration (SIRTE|MURZUQ|GHADAMES).
        formation:      Formation name for specific Rw lookup (optional).
        lithology:      ``"carbonate"`` or ``"clastic"``.
        vsh_method:     Shale volume method.
        sw_irr:         Irreducible water saturation for permeability.
        rsh:            Shale resistivity (Ωm).

    Returns:
        Reservoir summary dict with pay intervals, averages, and net pay.
    """
    import numpy as np
    from backend.cache.redis_client import get_sync_redis
    from backend.cache.cache_manager import CacheTTL
    from backend.config.settings import LibyanBasin
    from backend.services.petrophysics.calibration import get_calibration
    from backend.services.petrophysics.carbonate import CarbonateWorkflow
    from backend.services.petrophysics.clastic import ClasticWorkflow
    from backend.services.geology.reservoir import ReservoirCharacteriser

    task_id = self.request.id
    redis = get_sync_redis()

    self.update_progress(0, 7, description="Loading cached LAS data")
    redis.publish_progress(task_id, 0, "Loading LAS data from cache")

    # Load cached LAS data
    cached = redis.get_json("las_datasets", las_cache_key)
    if not cached:
        raise ValueError(f"LAS cache key '{las_cache_key}' not found or expired. Re-parse the file first.")

    curves = cached["curves"]
    header = cached.get("header", {})
    well_name = header.get("well_name", "Unknown")

    def _curve(name: str) -> np.ndarray:
        raw = curves.get(name, [])
        arr = np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)
        return arr

    depth = _curve("DEPTH")
    gr    = _curve("GR")
    rhob  = _curve("RHOB")
    nphi  = _curve("NPHI")
    rt    = _curve("RT") if "RT" in curves else _curve("ILD")
    pe    = _curve("PE") if "PE" in curves else None
    dt    = _curve("DT") if "DT" in curves else None

    self.update_progress(1, 7, description="Loading basin calibration")
    redis.publish_progress(task_id, 15, "Loading calibration")
    calibration = get_calibration(LibyanBasin(basin.upper()) if basin.upper() in [b.value for b in LibyanBasin] else LibyanBasin.SIRTE)

    self.update_progress(2, 7, description="Computing shale volume")
    redis.publish_progress(task_id, 30, "Computing Vsh")

    self.update_progress(3, 7, description="Computing porosity and water saturation")
    redis.publish_progress(task_id, 50, "Running petrophysics")

    if lithology.lower() == "clastic":
        workflow = ClasticWorkflow(calibration, formation=formation)
        result = workflow.run(
            depth, gr, rhob, nphi, rt,
            rsh=rsh, sw_irr=sw_irr, vsh_method=vsh_method,
        )
    else:
        workflow = CarbonateWorkflow(calibration, formation=formation or "")
        result = workflow.run(
            depth, gr, rhob, nphi, rt,
            pe=pe if pe is not None and not np.all(np.isnan(pe)) else None,
            dt=dt if dt is not None and not np.all(np.isnan(dt)) else None,
            rsh=rsh, sw_irr=sw_irr, vsh_method=vsh_method,
        )

    self.update_progress(4, 7, description="Characterising reservoir")
    redis.publish_progress(task_id, 70, "Reservoir characterisation")
    rc = ReservoirCharacteriser()
    reservoir_summary = rc.characterise(
        result,
        well_name=well_name,
        formation=formation or "Unknown",
        basin=basin,
    )

    self.update_progress(5, 7, description="Building output curves")
    redis.publish_progress(task_id, 85, "Building output curves")

    # Serialise computed curves for caching
    computed_curves = {
        "DEPTH": depth.tolist(),
        "VSH":   result.vsh.tolist(),
        "PHIE":  result.phie.tolist(),
        "SW":    (result.sw_archie if hasattr(result, "sw_archie") else result.sw).tolist(),
        "PERM":  result.perm_md.tolist(),
        "PHIT":  result.phit.tolist(),
        "BVW":   result.bvw.tolist(),
        "BVHC":  result.bvhc.tolist(),
        "NET_PAY": result.net_pay_mask.astype(int).tolist(),
    }

    petro_cache_key = f"petro:{task_id}"
    redis.set_json(
        "petrophysics", petro_cache_key,
        {"curves": computed_curves, "summary": reservoir_summary.to_dict()},
        ttl=CacheTTL.PETROPHYSICS,
    )

    self.update_progress(6, 7, description="Finalising results")
    self.update_progress(7, 7, description="Complete")
    redis.publish_progress(task_id, 100, "Petrophysics complete")

    summary_dict = reservoir_summary.to_dict()
    summary_dict["petro_cache_key"] = petro_cache_key
    summary_dict["sw_method"] = result.sw_method if hasattr(result, "sw_method") else ""
    summary_dict["lithology"] = lithology
    summary_dict["completed_at"] = time.time()

    logger.info(
        "petrophysics_task_complete",
        task_id=task_id,
        well=well_name,
        net_pay_m=summary_dict.get("net_pay_m"),
        ntg=summary_dict.get("net_to_gross"),
    )

    return {"status": "success", "reservoir_summary": summary_dict}


# ---------------------------------------------------------------------------
# Batch LAS ingestion task
# ---------------------------------------------------------------------------

@celery_app.task(
    bind=True,
    base=QlSADTask,
    name="backend.workers.tasks.las_tasks.batch_las_ingestion_task",
    soft_time_limit=3600,
    time_limit=3700,
)
def batch_las_ingestion_task(
    self: QlSADTask,
    files: list[dict[str, str]],   # [{"b64": "...", "filename": "..."}]
    *,
    basin: str = "SIRTE",
    normalize: bool = True,
    run_petro: bool = False,
    lithology: str = "carbonate",
) -> dict[str, Any]:
    """
    Ingest multiple LAS files sequentially with per-file progress.

    Args:
        files:      List of dicts with ``b64`` (base64 bytes) and ``filename``.
        basin:      Libyan basin for all files in this batch.
        normalize:  Apply normalisation pipeline to all files.
        run_petro:  Also run petrophysics after each parse.
        lithology:  ``"carbonate"`` or ``"clastic"``.

    Returns:
        Batch summary with per-file success/failure status.
    """
    from backend.cache.redis_client import get_sync_redis

    task_id = self.request.id
    redis = get_sync_redis()
    total = len(files)
    results: list[dict[str, Any]] = []

    for i, file_entry in enumerate(files):
        filename = file_entry.get("filename", f"file_{i}.las")
        self.update_progress(i, total, description=f"Processing {filename} ({i+1}/{total})")
        redis.publish_progress(task_id, i / total * 100, f"Processing {filename}")

        try:
            # Parse inline (synchronous call — we're already in a worker)
            parse_result = parse_las_file_task.apply(
                args=[file_entry["b64"], filename],
                kwargs={"basin": basin, "normalize": normalize},
            ).get(timeout=300)

            file_result: dict[str, Any] = {
                "filename": filename,
                "status": "success",
                "well_name": parse_result.get("summary", {}).get("well_name", ""),
                "cache_key": parse_result.get("cache_key", ""),
            }

            if run_petro and parse_result.get("cache_key"):
                petro_result = run_petrophysics_task.apply(
                    args=[parse_result["cache_key"]],
                    kwargs={"basin": basin, "lithology": lithology},
                ).get(timeout=600)
                file_result["reservoir_summary"] = petro_result.get("reservoir_summary", {})

        except Exception as exc:
            logger.error("batch_las_file_failed", filename=filename, error=str(exc))
            file_result = {"filename": filename, "status": "failed", "error": str(exc)}

        results.append(file_result)

    self.update_progress(total, total, description="Batch complete")
    redis.publish_progress(task_id, 100, f"Batch complete: {total} files processed")

    success_count = sum(1 for r in results if r["status"] == "success")
    return {
        "status": "success",
        "total_files": total,
        "success_count": success_count,
        "failure_count": total - success_count,
        "results": results,
        "completed_at": time.time(),
    }
