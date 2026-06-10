"""QlSAD PDF Celery Tasks — Phase 6."""
from __future__ import annotations
import base64, time
from typing import Any
from backend.workers.celery_app import celery_app, QlSADTask
from backend.core.logging import get_logger
logger = get_logger(__name__)

@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.pdf_tasks.extract_pdf_task",
                 soft_time_limit=600, time_limit=700)
def extract_pdf_task(self: QlSADTask, file_b64: str, filename: str, *,
                     max_pages: int | None = None) -> dict[str, Any]:
    from backend.services.pdf.extractor import PDFExtractor
    from backend.cache.redis_client import get_sync_redis
    from backend.cache.cache_manager import CacheTTL

    task_id = self.request.id
    redis = get_sync_redis()
    self.update_progress(0, 4, description=f"Extracting: {filename}")
    redis.publish_progress(task_id, 0, f"Starting PDF extraction: {filename}")

    content = base64.b64decode(file_b64)
    self.update_progress(1, 4, description="Running text extraction")
    redis.publish_progress(task_id, 30, "Extracting text")

    extractor = PDFExtractor()
    result = extractor.extract(content, filename=filename, max_pages=max_pages)

    self.update_progress(2, 4, description="Classifying document")
    redis.publish_progress(task_id, 60, "Classifying document type")
    from backend.services.pdf.classifier import DocumentClassifier
    classification = DocumentClassifier().classify(result)

    self.update_progress(3, 4, description="Caching results")
    cache_key = f"pdf:{task_id}"
    redis.set_json("pdf_extractions", cache_key, {
        "summary": result.to_summary(),
        "document_type": classification.document_type,
        "sections": classification.sections,
        "geological_context": classification.geological_context,
        "classification_confidence": classification.confidence,
    }, ttl=CacheTTL.SHORT * 2)

    self.update_progress(4, 4, description="Complete")
    redis.publish_progress(task_id, 100, "PDF extraction complete")
    return {"status": "success", "summary": result.to_summary(),
            "document_type": classification.document_type,
            "cache_key": cache_key, "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.pdf_tasks.classify_document_task",
                 soft_time_limit=120, time_limit=150)
def classify_document_task(self: QlSADTask, file_b64: str, filename: str) -> dict[str, Any]:
    from backend.services.pdf.extractor import PDFExtractor
    from backend.services.pdf.classifier import DocumentClassifier
    content = base64.b64decode(file_b64)
    extractor = PDFExtractor()
    result = extractor.extract(content, filename=filename, max_pages=5)
    classification = DocumentClassifier().classify(result)
    return {"status": "success", "filename": filename,
            "document_type": classification.document_type,
            "confidence": classification.confidence,
            "geological_context": classification.geological_context,
            "sections_found": list(classification.sections.keys()),
            "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.pdf_tasks.batch_pdf_ingestion_task",
                 soft_time_limit=3600, time_limit=3700)
def batch_pdf_ingestion_task(self: QlSADTask, files: list[dict[str, str]], *,
                              ingest_to_rag: bool = True) -> dict[str, Any]:
    total = len(files)
    results = []
    for i, f in enumerate(files):
        self.update_progress(i, total, description=f"Processing {f.get('filename', 'file')}")
        try:
            r = extract_pdf_task.apply(args=[f["b64"], f.get("filename", f"doc_{i}.pdf")]).get(timeout=600)
            entry = {"filename": f.get("filename"), "status": "success",
                     "document_type": r.get("document_type"), "cache_key": r.get("cache_key")}
            if ingest_to_rag and r.get("cache_key"):
                ingest_result = ingest_document_rag_task.apply(
                    args=[f["b64"], f.get("filename", f"doc_{i}.pdf")]).get(timeout=600)
                entry["rag_chunks"] = ingest_result.get("chunks_stored", 0)
        except Exception as exc:
            entry = {"filename": f.get("filename"), "status": "failed", "error": str(exc)}
        results.append(entry)
    self.update_progress(total, total, description="Batch complete")
    success = sum(1 for r in results if r["status"] == "success")
    return {"status": "success", "total": total, "success": success,
            "failed": total - success, "results": results, "completed_at": time.time()}


# ---- RAG Tasks ----

@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.rag_tasks.ingest_document_rag_task",
                 soft_time_limit=900, time_limit=1000)
def ingest_document_rag_task(self: QlSADTask, file_b64: str, filename: str, *,
                              max_pages: int | None = None) -> dict[str, Any]:
    import asyncio
    from backend.config.settings import get_settings
    task_id = self.request.id
    redis = get_sync_redis_local()
    self.update_progress(0, 5, description=f"Starting RAG ingest: {filename}")
    redis.publish_progress(task_id, 0, f"RAG ingest: {filename}")

    settings = get_settings()
    if not settings.openai_configured:
        raise RuntimeError("Azure OpenAI not configured — cannot generate embeddings.")

    content = base64.b64decode(file_b64)

    async def _run():
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline
        client = get_openai_client()
        svc = EmbeddingService(client)
        pipeline = RAGPipeline(client, svc)
        return await pipeline.ingest_pdf(content, filename=filename, max_pages=max_pages)

    self.update_progress(2, 5, description="Embedding and storing chunks")
    redis.publish_progress(task_id, 40, "Generating embeddings")
    result = asyncio.run(_run())
    self.update_progress(5, 5, description="Complete")
    redis.publish_progress(task_id, 100, "RAG ingest complete")
    return {"status": "success", "filename": result.filename,
            "document_type": result.document_type, "chunks_stored": result.chunks_stored,
            "page_count": result.page_count, "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.rag_tasks.batch_rag_ingestion_task",
                 soft_time_limit=7200, time_limit=7300)
def batch_rag_ingestion_task(self: QlSADTask, files: list[dict[str, str]]) -> dict[str, Any]:
    total = len(files)
    results = []
    for i, f in enumerate(files):
        self.update_progress(i, total, description=f"Ingesting {f.get('filename', 'doc')}")
        try:
            r = ingest_document_rag_task.apply(args=[f["b64"], f.get("filename", f"doc_{i}.pdf")]).get(timeout=900)
            results.append({"filename": f.get("filename"), "status": "success",
                             "chunks": r.get("chunks_stored", 0)})
        except Exception as exc:
            results.append({"filename": f.get("filename"), "status": "failed", "error": str(exc)})
    success = sum(1 for r in results if r["status"] == "success")
    return {"status": "success", "total": total, "success": success, "results": results,
            "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.rag_tasks.answer_question_task",
                 soft_time_limit=120, time_limit=150)
def answer_question_task(self: QlSADTask, question: str, *, basin: str | None = None,
                          formation: str | None = None) -> dict[str, Any]:
    import asyncio
    async def _run():
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline
        client = get_openai_client()
        svc = EmbeddingService(client)
        pipeline = RAGPipeline(client, svc)
        return await pipeline.ask(question, basin_filter=basin, formation_filter=formation)
    answer = asyncio.run(_run())
    return {"status": "success", "answer": answer.text, "sources": answer.sources,
            "retrieved_count": answer.retrieved_count, "completed_at": time.time()}


# ---- Export Tasks ----

@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.export_tasks.generate_report_task",
                 soft_time_limit=300, time_limit=360)
def generate_report_task(self: QlSADTask, report_type: str, well_data: dict,
                          petrophysical_data: dict | None = None,
                          reservoir_data: dict | None = None) -> dict[str, Any]:
    import asyncio
    async def _run():
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.prompts import build_report_prompt
        client = get_openai_client()
        system, user = build_report_prompt(report_type, well_data,
                                            petrophysical_data=petrophysical_data,
                                            reservoir_data=reservoir_data)
        response = await client.chat([{"role": "user", "content": user}],
                                      system=system, temperature=0.3, max_tokens=3000)
        return response.content
    report_text = asyncio.run(_run())
    return {"status": "success", "report_type": report_type, "report": report_text,
            "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.export_tasks.export_las_csv_task",
                 soft_time_limit=120, time_limit=150)
def export_las_csv_task(self: QlSADTask, las_cache_key: str) -> dict[str, Any]:
    import csv, io
    from backend.cache.redis_client import get_sync_redis
    redis = get_sync_redis()
    cached = redis.get_json("las_datasets", las_cache_key)
    if not cached:
        raise ValueError("LAS cache key not found.")
    curves = cached["curves"]
    buf = io.StringIO()
    writer = csv.writer(buf)
    headers = list(curves.keys())
    writer.writerow(headers)
    n = len(curves.get("DEPTH", []))
    for i in range(n):
        row = [curves[h][i] if i < len(curves[h]) else None for h in headers]
        writer.writerow(row)
    csv_key = f"export_csv:{las_cache_key}"
    redis.set_json("exports", csv_key, {"csv": buf.getvalue()}, ttl=3600)
    return {"status": "success", "csv_cache_key": csv_key, "rows": n, "completed_at": time.time()}


@celery_app.task(bind=True, base=QlSADTask, name="backend.workers.tasks.export_tasks.export_seismic_image_task",
                 soft_time_limit=300, time_limit=360)
def export_seismic_image_task(self: QlSADTask, *args, **kwargs) -> dict[str, Any]:
    return {"status": "success", "message": "Seismic image export delegated to Phase 7 visualizer",
            "completed_at": time.time()}


@celery_app.task(name="backend.workers.tasks.export_tasks.warm_formation_cache_task")
def warm_formation_cache_task() -> dict[str, Any]:
    from backend.services.geology.formations import FormationDatabase
    db = FormationDatabase()
    formations = db.to_dict_list()
    from backend.cache.redis_client import get_sync_redis
    redis = get_sync_redis()
    redis.set_json("formations", "all", formations, ttl=21600)
    logger.info("formation_cache_warmed", count=len(formations))
    return {"status": "ok", "formations_cached": len(formations)}


@celery_app.task(name="backend.workers.tasks.export_tasks.purge_expired_cache_task")
def purge_expired_cache_task() -> dict[str, Any]:
    logger.info("cache_purge_task_ran")
    return {"status": "ok", "message": "Redis TTL handles expiry automatically"}


@celery_app.task(name="backend.workers.tasks.export_tasks.platform_health_task")
def platform_health_task() -> dict[str, Any]:
    from backend.cache.redis_client import get_sync_redis
    try:
        redis = get_sync_redis()
        redis.set_json("health", "last_beat", {"ts": time.time()}, ttl=600)
        return {"status": "ok", "ts": time.time()}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def get_sync_redis_local():
    from backend.cache.redis_client import get_sync_redis
    return get_sync_redis()
