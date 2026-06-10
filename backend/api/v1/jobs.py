"""
QlSAD Async Jobs API — Phase 6
=================================
REST endpoints for submitting, monitoring, and managing
background Celery tasks.

Endpoints:
  POST /jobs/las          — Submit LAS parse (+optional petro) job
  POST /jobs/seismic      — Submit SEG-Y ingest job
  POST /jobs/pdf          — Submit PDF extraction job
  POST /jobs/rag/ingest   — Submit document to RAG pipeline
  POST /jobs/report       — Submit report generation job
  GET  /jobs/{id}         — Get job status
  GET  /jobs              — List recent jobs
  DELETE /jobs/{id}       — Revoke pending job
  GET  /jobs/{id}/stream  — SSE real-time progress stream
  GET  /jobs/metrics      — Worker and queue metrics
"""

from __future__ import annotations
import base64
from typing import Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import StreamingResponse
from backend.core.logging import get_logger
from backend.schemas.jobs import (
    JobSubmitResponse, JobStatusResponse, LASParseJobRequest,
    SEGYIngestJobRequest, PDFIngestJobRequest, RAGIngestJobRequest,
    ReportJobRequest, QueueMetricsResponse, WorkerSummaryResponse,
)

router = APIRouter()
logger = get_logger(__name__)


def _celery_available() -> bool:
    try:
        from backend.workers.celery_app import celery_app
        return True
    except Exception:
        return False


@router.post("/las", response_model=JobSubmitResponse, tags=["Jobs"],
             summary="Submit LAS parse job to queue")
async def submit_las_job(
    file: UploadFile = File(...),
    basin: str = Query(default="SIRTE"),
    normalize: bool = Query(default=True),
    run_petro: bool = Query(default=False),
    lithology: str = Query(default="carbonate"),
    formation: str | None = Query(default=None),
) -> JobSubmitResponse:
    if not _celery_available():
        raise HTTPException(503, "Celery worker not available. Start workers first.")
    from backend.workers.tasks.las_tasks import parse_las_file_task
    from backend.workers.celery_app import QUEUE_HIGH
    from backend.workers.monitoring import JobRegistry
    content = await file.read()
    b64 = base64.b64encode(content).decode()
    result = parse_las_file_task.apply_async(
        args=[b64, file.filename or "upload.las"],
        kwargs={"basin": basin, "normalize": normalize},
        queue=QUEUE_HIGH,
    )
    await JobRegistry().register(result.id, task_type="las_parse", queue=QUEUE_HIGH,
                                  metadata={"filename": file.filename, "basin": basin})
    logger.info("las_job_submitted", task_id=result.id)
    return JobSubmitResponse(task_id=result.id, task_type="las_parse",
                              queue=QUEUE_HIGH, message=f"LAS parse queued: {file.filename}")


@router.post("/seismic", response_model=JobSubmitResponse, tags=["Jobs"],
             summary="Submit SEG-Y ingest job")
async def submit_seismic_job(
    file: UploadFile = File(...),
    load_data: bool = Query(default=False),
    max_traces: int | None = Query(default=None),
) -> JobSubmitResponse:
    if not _celery_available():
        raise HTTPException(503, "Celery worker not available.")
    from backend.workers.tasks.seismic_tasks import ingest_segy_task
    from backend.workers.celery_app import QUEUE_BULK
    from backend.workers.monitoring import JobRegistry
    content = await file.read()
    b64 = base64.b64encode(content).decode()
    result = ingest_segy_task.apply_async(
        args=[b64, file.filename or "survey.segy"],
        kwargs={"load_data": load_data, "max_traces": max_traces},
        queue=QUEUE_BULK,
    )
    await JobRegistry().register(result.id, task_type="segy_ingest", queue=QUEUE_BULK,
                                  metadata={"filename": file.filename})
    return JobSubmitResponse(task_id=result.id, task_type="segy_ingest", queue=QUEUE_BULK)


@router.post("/pdf", response_model=JobSubmitResponse, tags=["Jobs"],
             summary="Submit PDF extraction job")
async def submit_pdf_job(
    file: UploadFile = File(...),
    max_pages: int | None = Query(default=None),
    ingest_to_rag: bool = Query(default=False),
) -> JobSubmitResponse:
    if not _celery_available():
        raise HTTPException(503, "Celery worker not available.")
    from backend.workers.tasks.pdf_tasks import extract_pdf_task
    from backend.workers.celery_app import QUEUE_DEFAULT
    from backend.workers.monitoring import JobRegistry
    content = await file.read()
    b64 = base64.b64encode(content).decode()
    result = extract_pdf_task.apply_async(
        args=[b64, file.filename or "doc.pdf"],
        kwargs={"max_pages": max_pages},
        queue=QUEUE_DEFAULT,
    )
    await JobRegistry().register(result.id, task_type="pdf_extract", queue=QUEUE_DEFAULT,
                                  metadata={"filename": file.filename})
    return JobSubmitResponse(task_id=result.id, task_type="pdf_extract", queue=QUEUE_DEFAULT)


@router.post("/rag/ingest", response_model=JobSubmitResponse, tags=["Jobs"],
             summary="Submit document to RAG knowledge base")
async def submit_rag_ingest(file: UploadFile = File(...),
                             max_pages: int | None = Query(default=None)) -> JobSubmitResponse:
    if not _celery_available():
        raise HTTPException(503, "Celery worker not available.")
    from backend.workers.tasks.pdf_tasks import ingest_document_rag_task
    from backend.workers.celery_app import QUEUE_RAG
    from backend.workers.monitoring import JobRegistry
    content = await file.read()
    b64 = base64.b64encode(content).decode()
    result = ingest_document_rag_task.apply_async(
        args=[b64, file.filename or "doc.pdf"],
        kwargs={"max_pages": max_pages}, queue=QUEUE_RAG,
    )
    await JobRegistry().register(result.id, task_type="rag_ingest", queue=QUEUE_RAG,
                                  metadata={"filename": file.filename})
    return JobSubmitResponse(task_id=result.id, task_type="rag_ingest", queue=QUEUE_RAG)


# ---------------------------------------------------------------------------
# Status & monitoring
# ---------------------------------------------------------------------------

@router.get("/{task_id}", response_model=JobStatusResponse, tags=["Jobs"],
            summary="Get job status")
async def get_job_status(task_id: str) -> JobStatusResponse:
    from backend.workers.monitoring import TaskMonitor
    monitor = TaskMonitor()
    status = await monitor.get_status(task_id)
    return JobStatusResponse(**status.to_dict(), is_terminal=status.is_terminal)


@router.get("", response_model=list[JobStatusResponse], tags=["Jobs"],
            summary="List recent jobs")
async def list_jobs(limit: int = Query(default=20, ge=1, le=100),
                    task_type: str | None = Query(default=None),
                    state: str | None = Query(default=None)) -> list[JobStatusResponse]:
    from backend.workers.monitoring import TaskMonitor
    monitor = TaskMonitor()
    statuses = await monitor.list_recent_jobs(limit=limit, task_type=task_type, state=state)
    return [JobStatusResponse(**s.to_dict(), is_terminal=s.is_terminal) for s in statuses]


@router.delete("/{task_id}", tags=["Jobs"], summary="Revoke a pending job")
async def revoke_job(task_id: str, terminate: bool = Query(default=False)) -> dict[str, Any]:
    from backend.workers.monitoring import TaskMonitor
    monitor = TaskMonitor()
    ok = await monitor.revoke_task(task_id, terminate=terminate)
    return {"task_id": task_id, "revoked": ok}


@router.get("/{task_id}/stream", tags=["Jobs"], summary="SSE real-time job progress stream")
async def stream_job(task_id: str) -> StreamingResponse:
    from backend.workers.monitoring import TaskMonitor
    monitor = TaskMonitor()
    return StreamingResponse(
        monitor.stream_progress(task_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/metrics/queues", response_model=list[QueueMetricsResponse], tags=["Jobs"],
            summary="Queue metrics")
async def queue_metrics() -> list[QueueMetricsResponse]:
    from backend.workers.monitoring import MetricsCollector
    collector = MetricsCollector()
    metrics = await collector.get_queue_metrics()
    return [QueueMetricsResponse(**m.__dict__) for m in metrics]


@router.get("/metrics/workers", response_model=WorkerSummaryResponse, tags=["Jobs"],
            summary="Worker fleet summary")
async def worker_summary() -> WorkerSummaryResponse:
    from backend.workers.monitoring import MetricsCollector
    collector = MetricsCollector()
    summary = await collector.get_worker_summary()
    return WorkerSummaryResponse(**summary)
