"""QlSAD Async Job Queue Pydantic Schemas."""

from __future__ import annotations
from typing import Any
from pydantic import Field
from backend.schemas.base import RequestSchema, ResponseSchema


class JobSubmitResponse(ResponseSchema):
    task_id: str
    task_type: str
    queue: str
    status: str = "PENDING"
    message: str = ""


class JobStatusResponse(ResponseSchema):
    task_id: str; state: str; task_type: str = ""; percent: float = 0.0
    description: str = ""; result: Any = None; error: str = ""
    submitted_at: float = 0.0; started_at: float | None = None
    completed_at: float | None = None; elapsed_s: float | None = None
    retries: int = 0; queue: str = ""; owner: str = ""
    metadata: dict[str, Any] = {}
    is_terminal: bool = False


class LASParseJobRequest(RequestSchema):
    filename: str = Field(min_length=1, max_length=512)
    basin: str = "SIRTE"
    normalize: bool = True
    despike: bool = True
    resample_step_m: float = Field(default=0.1524, gt=0.01)
    run_petro: bool = False
    lithology: str = "carbonate"
    formation: str | None = None


class SEGYIngestJobRequest(RequestSchema):
    filename: str = Field(min_length=1, max_length=512)
    load_data: bool = False
    max_traces: int | None = None


class PDFIngestJobRequest(RequestSchema):
    filename: str = Field(min_length=1, max_length=512)
    max_pages: int | None = None
    ingest_to_rag: bool = True


class RAGIngestJobRequest(RequestSchema):
    filename: str = Field(min_length=1, max_length=512)
    document_type: str | None = None
    formation: str | None = None
    basin: str | None = None


class ReportJobRequest(RequestSchema):
    report_type: str = "well_petrophysical"
    well_data: dict[str, Any] = {}
    petrophysical_cache_key: str | None = None
    format: str = Field(default="markdown", description="markdown | pdf | docx")


class QueueMetricsResponse(ResponseSchema):
    queue_name: str; pending_tasks: int = 0; active_tasks: int = 0
    workers_online: int = 0; tasks_completed_1h: int = 0
    tasks_failed_1h: int = 0; avg_duration_s: float = 0.0


class WorkerSummaryResponse(ResponseSchema):
    total_workers: int = 0; online_workers: int = 0
    workers: list[dict[str, Any]] = []
