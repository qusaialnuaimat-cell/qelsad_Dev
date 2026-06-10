"""QlSAD RAG Celery Tasks — all task names match celery_app._TASK_ROUTES exactly."""
from __future__ import annotations
import asyncio, base64, time
from typing import Any
from backend.workers.celery_app import celery_app, QlSADTask
from backend.core.logging import get_logger
logger = get_logger(__name__)

def _run(coro): return asyncio.run(coro)
def _redis():
    from backend.cache.redis_client import get_sync_redis
    return get_sync_redis()

@celery_app.task(bind=True, base=QlSADTask,
    name="backend.workers.tasks.rag_tasks.ingest_document_rag_task",
    soft_time_limit=900, time_limit=1000, max_retries=2)
def ingest_document_rag_task(self, file_b64, filename, *, max_pages=None,
                              document_type=None, formation=None, basin=None):
    from backend.config.settings import get_settings
    task_id = self.request.id
    redis = _redis()
    self.update_progress(0, 5, description=f"Starting RAG ingest: {filename}")
    redis.publish_progress(task_id, 0, f"RAG ingest: {filename}")
    if not get_settings().openai_configured:
        raise RuntimeError("Azure OpenAI not configured — cannot generate embeddings.")
    content = base64.b64decode(file_b64)
    self.update_progress(2, 5, description="Generating embeddings")
    redis.publish_progress(task_id, 40, "Generating embeddings")
    async def _go():
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline
        client = get_openai_client()
        pipeline = RAGPipeline(client, EmbeddingService(client))
        return await pipeline.ingest_pdf(content, filename=filename, max_pages=max_pages)
    result = _run(_go())
    self.update_progress(5, 5, description="Complete")
    redis.publish_progress(task_id, 100, "RAG ingest complete")
    logger.info("rag_ingest_complete", task_id=task_id, filename=filename,
                chunks=result.chunks_stored, pages=result.page_count)
    return {"status": "success", "filename": result.filename,
            "document_type": result.document_type, "chunks_stored": result.chunks_stored,
            "page_count": result.page_count, "warnings": result.warnings,
            "geological_context": result.geological_context, "completed_at": time.time()}

@celery_app.task(bind=True, base=QlSADTask,
    name="backend.workers.tasks.rag_tasks.batch_rag_ingestion_task",
    soft_time_limit=7200, time_limit=7300, max_retries=1)
def batch_rag_ingestion_task(self, files):
    total = len(files); results = []
    for i, f in enumerate(files):
        self.update_progress(i, total, description=f"Ingesting {f.get('filename','doc')}")
        try:
            r = ingest_document_rag_task.apply(
                args=[f["b64"], f.get("filename", f"doc_{i}.pdf")],
                kwargs={"max_pages": f.get("max_pages")}).get(timeout=900)
            results.append({"filename": f.get("filename"), "status": "success",
                             "chunks_stored": r.get("chunks_stored", 0)})
        except Exception as exc:
            results.append({"filename": f.get("filename"), "status": "failed", "error": str(exc)})
    success = sum(1 for r in results if r["status"] == "success")
    return {"status": "success", "total": total, "success": success,
            "results": results, "completed_at": time.time()}

@celery_app.task(bind=True, base=QlSADTask,
    name="backend.workers.tasks.rag_tasks.answer_question_task",
    soft_time_limit=120, time_limit=150, max_retries=1)
def answer_question_task(self, question, *, basin=None, formation=None,
                          top_k=8, temperature=0.2):
    async def _go():
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline
        client = get_openai_client()
        pipeline = RAGPipeline(client, EmbeddingService(client), top_k=top_k)
        return await pipeline.ask(question, basin_filter=basin,
                                   formation_filter=formation, temperature=temperature)
    result = _run(_go())
    return {"status": "success", "answer": result.text, "sources": result.sources,
            "retrieved_count": result.retrieved_count, "model": result.model,
            "completed_at": time.time()}
