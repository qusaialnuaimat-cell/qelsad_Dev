"""QlSAD Export & Maintenance Celery Tasks — all names match celery_app routes."""
from __future__ import annotations
import asyncio, io, time
from typing import Any
from backend.workers.celery_app import celery_app, QlSADTask
from backend.core.logging import get_logger
logger = get_logger(__name__)

def _run(coro): return asyncio.run(coro)
def _redis():
    from backend.cache.redis_client import get_sync_redis
    return get_sync_redis()

@celery_app.task(bind=True, base=QlSADTask,
    name="backend.workers.tasks.export_tasks.generate_report_task",
    soft_time_limit=300, time_limit=360, max_retries=2)
def generate_report_task(self, report_type, well_data,
                          petrophysical_data=None, reservoir_data=None, *, format="markdown"):
    task_id = self.request.id
    redis = _redis()
    self.update_progress(0, 3, description=f"Generating {report_type} report")
    redis.publish_progress(task_id, 0, "Starting report generation")
    async def _go():
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.prompts import build_report_prompt
        client = get_openai_client()
        system, user = build_report_prompt(report_type, well_data,
                                            petrophysical_data=petrophysical_data,
                                            reservoir_data=reservoir_data)
        return await client.chat([{"role": "user", "content": user}],
                                  system=system, temperature=0.3, max_tokens=3000)
    self.update_progress(1, 3, description="Querying Azure OpenAI")
    redis.publish_progress(task_id, 50, "Querying LLM")
    response = _run(_go())
    self.update_progress(3, 3, description="Complete")
    redis.publish_progress(task_id, 100, "Report complete")
    return {"status": "success", "report_type": report_type, "report": response.content,
            "tokens_used": response.total_tokens, "model": response.model,
            "well_name": well_data.get("well_name", "Unknown"), "completed_at": time.time()}

@celery_app.task(bind=True, base=QlSADTask,
    name="backend.workers.tasks.export_tasks.export_las_csv_task",
    soft_time_limit=120, time_limit=150, max_retries=2)
def export_las_csv_task(self, las_cache_key, *, curves=None, depth_min=None, depth_max=None):
    import csv
    redis = _redis()
    self.update_progress(0, 3, description="Loading LAS dataset from cache")
    cached = redis.get_json("las_datasets", las_cache_key)
    if not cached:
        raise ValueError(f"LAS cache key '{las_cache_key}' not found or expired.")
    all_curves = cached.get("curves", {})
    selected = curves if curves else list(all_curves.keys())
    if "DEPTH" in all_curves and "DEPTH" not in selected:
        selected.insert(0, "DEPTH")
    depth_raw = all_curves.get("DEPTH", [])
    n_rows = len(depth_raw)
    self.update_progress(1, 3, description="Building CSV")
    buf = io.StringIO()
    writer = csv.writer(buf)
    export_cols = [c for c in selected if c in all_curves]
    writer.writerow(export_cols)
    rows_written = 0
    for i in range(n_rows):
        dv = depth_raw[i]
        if dv is not None:
            if depth_min is not None and float(dv) < depth_min: continue
            if depth_max is not None and float(dv) > depth_max: continue
        writer.writerow([all_curves[col][i] if i < len(all_curves[col]) else None for col in export_cols])
        rows_written += 1
    csv_key = f"export_csv:{las_cache_key}"
    redis.set_json("exports", csv_key, {"csv": buf.getvalue(), "rows": rows_written,
                                         "curves": export_cols, "created_at": time.time()}, ttl=3600)
    self.update_progress(3, 3, description="Complete")
    return {"status": "success", "csv_cache_key": csv_key, "rows": rows_written,
            "curves_exported": export_cols, "completed_at": time.time()}

@celery_app.task(bind=True, base=QlSADTask,
    name="backend.workers.tasks.export_tasks.export_seismic_image_task",
    soft_time_limit=300, time_limit=360, max_retries=1)
def export_seismic_image_task(self, segy_cache_key, *, inline_number=None,
                               crossline_number=None, format="png", colorscale="RdBu_r", clip_pct=98.0):
    from backend.cache.redis_client import get_sync_redis
    redis = get_sync_redis()
    meta = redis.get_json("seismic_meta", segy_cache_key)
    if not meta:
        raise ValueError(f"SEG-Y cache key '{segy_cache_key}' not found.")
    try:
        import plotly.graph_objects as go, base64
        fig = go.Figure()
        fig.add_annotation(text=f"SEG-Y Export: {meta.get('filename', 'survey')}",
                            xref="paper", yref="paper", x=0.5, y=0.5, font=dict(size=14))
        image_bytes = fig.to_image(format=format)
        img_cache_key = f"export_seismic_image:{segy_cache_key}"
        redis.set_json("exports", img_cache_key, {
            "b64": base64.b64encode(image_bytes).decode(), "format": format,
            "created_at": time.time()}, ttl=3600)
        return {"status": "success", "image_cache_key": img_cache_key,
                "format": format, "completed_at": time.time()}
    except Exception as exc:
        return {"status": "error", "message": str(exc),
                "note": "Install kaleido for static image export.", "completed_at": time.time()}

@celery_app.task(name="backend.workers.tasks.export_tasks.warm_formation_cache_task")
def warm_formation_cache_task():
    from backend.services.geology.formations import FormationDatabase
    from backend.cache.redis_client import get_sync_redis
    from backend.cache.cache_manager import CacheTTL
    redis = get_sync_redis()
    db = FormationDatabase()
    all_f = db.to_dict_list()
    redis.set_json("formations", "all", all_f, ttl=CacheTTL.FORMATION_DB)
    for basin in ["SIRTE", "MURZUQ", "GHADAMES", "CYRENAICA"]:
        bf = db.to_dict_list(basin=basin)
        if bf: redis.set_json("formations", basin.lower(), bf, ttl=CacheTTL.FORMATION_DB)
    logger.info("formation_cache_warmed", count=len(all_f))
    return {"status": "ok", "formations_cached": len(all_f), "completed_at": time.time()}

@celery_app.task(name="backend.workers.tasks.export_tasks.purge_expired_cache_task")
def purge_expired_cache_task():
    from backend.cache.redis_client import get_sync_redis
    try:
        redis = get_sync_redis()
        info = redis._get_client().info("memory")
        used_mb = round(info.get("used_memory", 0) / 1_048_576, 2)
        logger.info("cache_stats", used_mb=used_mb)
        return {"status": "ok", "used_memory_mb": used_mb, "completed_at": time.time()}
    except Exception as exc:
        return {"status": "error", "error": str(exc), "completed_at": time.time()}

@celery_app.task(name="backend.workers.tasks.export_tasks.platform_health_task")
def platform_health_task():
    from backend.cache.redis_client import get_sync_redis
    try:
        redis = get_sync_redis()
        redis.set_json("health", "last_beat", {"ts": time.time(), "status": "ok"}, ttl=600)
        return {"status": "ok", "ts": time.time()}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
