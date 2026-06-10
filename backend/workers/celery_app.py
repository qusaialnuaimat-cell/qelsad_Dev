"""
QlSAD Celery Application
==========================
Celery application factory and configuration for QlSAD's async
task processing infrastructure.

Architecture:
  - Redis broker  (redis://localhost:6379/0)
  - Redis result backend (redis://localhost:6379/1)
  - 5 named priority queues (critical → bulk)
  - JSON task serialisation (safer than pickle, human-readable results)
  - Custom base task class with structured logging, retries, and
    per-task progress tracking
  - Celery Beat periodic schedule for maintenance tasks

Queue topology:
  ┌─────────────────────────────────────────────┐
  │  Priority  │  Queue Name        │  Workers  │
  ├────────────┼────────────────────┼───────────┤
  │  CRITICAL  │  qlsad.critical    │  2        │
  │  HIGH      │  qlsad.high        │  4        │
  │  DEFAULT   │  qlsad.default     │  4        │
  │  BULK      │  qlsad.bulk        │  2        │
  │  RAG       │  qlsad.rag         │  2        │
  └────────────┴────────────────────┴───────────┘

Starting workers::

    # All queues (development)
    celery -A backend.workers.celery_app worker --loglevel=info

    # High-priority only (production)
    celery -A backend.workers.celery_app worker \
        -Q qlsad.critical,qlsad.high -c 4 --loglevel=info

    # Bulk queue (large file processing)
    celery -A backend.workers.celery_app worker \
        -Q qlsad.bulk -c 2 --loglevel=info

    # Beat scheduler (periodic tasks)
    celery -A backend.workers.celery_app beat --loglevel=info

Usage::

    from backend.workers.celery_app import celery_app
    from backend.workers.tasks.las_tasks import parse_las_file_task

    result = parse_las_file_task.apply_async(
        args=[file_bytes_b64, filename],
        queue="qlsad.high",
    )
    print(result.id)   # task UUID
"""

from __future__ import annotations

import traceback
from typing import Any

from celery import Celery, Task
from celery.signals import (
    task_failure,
    task_postrun,
    task_prerun,
    task_retry,
    worker_ready,
    worker_shutdown,
)
from kombu import Exchange, Queue

from backend.config.settings import get_settings
from backend.core.logging import configure_logging, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Queue and exchange definitions
# ---------------------------------------------------------------------------

_EXCHANGE_NAME = "qlsad"
_EXCHANGE = Exchange(_EXCHANGE_NAME, type="direct")

QUEUE_CRITICAL = "qlsad.critical"
QUEUE_HIGH     = "qlsad.high"
QUEUE_DEFAULT  = "qlsad.default"
QUEUE_BULK     = "qlsad.bulk"
QUEUE_RAG      = "qlsad.rag"

_QUEUES = [
    Queue(QUEUE_CRITICAL, _EXCHANGE, routing_key=QUEUE_CRITICAL,
          queue_arguments={"x-max-priority": 10}),
    Queue(QUEUE_HIGH,     _EXCHANGE, routing_key=QUEUE_HIGH,
          queue_arguments={"x-max-priority": 7}),
    Queue(QUEUE_DEFAULT,  _EXCHANGE, routing_key=QUEUE_DEFAULT,
          queue_arguments={"x-max-priority": 5}),
    Queue(QUEUE_BULK,     _EXCHANGE, routing_key=QUEUE_BULK,
          queue_arguments={"x-max-priority": 2}),
    Queue(QUEUE_RAG,      _EXCHANGE, routing_key=QUEUE_RAG,
          queue_arguments={"x-max-priority": 3}),
]

# ---------------------------------------------------------------------------
# Task routing table
# ---------------------------------------------------------------------------

_TASK_ROUTES: dict[str, dict[str, str]] = {
    # LAS tasks
    "backend.workers.tasks.las_tasks.parse_las_file_task":       {"queue": QUEUE_HIGH},
    "backend.workers.tasks.las_tasks.run_petrophysics_task":     {"queue": QUEUE_HIGH},
    "backend.workers.tasks.las_tasks.batch_las_ingestion_task":  {"queue": QUEUE_BULK},

    # Seismic tasks
    "backend.workers.tasks.seismic_tasks.ingest_segy_task":           {"queue": QUEUE_BULK},
    "backend.workers.tasks.seismic_tasks.compute_attributes_task":    {"queue": QUEUE_DEFAULT},
    "backend.workers.tasks.seismic_tasks.extract_inline_task":        {"queue": QUEUE_HIGH},
    "backend.workers.tasks.seismic_tasks.generate_synthetic_task":    {"queue": QUEUE_HIGH},

    # PDF / document tasks
    "backend.workers.tasks.pdf_tasks.extract_pdf_task":              {"queue": QUEUE_DEFAULT},
    "backend.workers.tasks.pdf_tasks.classify_document_task":        {"queue": QUEUE_DEFAULT},
    "backend.workers.tasks.pdf_tasks.batch_pdf_ingestion_task":      {"queue": QUEUE_BULK},

    # RAG tasks
    "backend.workers.tasks.rag_tasks.ingest_document_rag_task":      {"queue": QUEUE_RAG},
    "backend.workers.tasks.rag_tasks.batch_rag_ingestion_task":      {"queue": QUEUE_BULK},
    "backend.workers.tasks.rag_tasks.answer_question_task":          {"queue": QUEUE_RAG},

    # Export tasks
    "backend.workers.tasks.export_tasks.generate_report_task":       {"queue": QUEUE_DEFAULT},
    "backend.workers.tasks.export_tasks.export_las_csv_task":        {"queue": QUEUE_HIGH},
    "backend.workers.tasks.export_tasks.export_seismic_image_task":  {"queue": QUEUE_DEFAULT},
}

# ---------------------------------------------------------------------------
# Beat schedule (periodic tasks)
# ---------------------------------------------------------------------------

_BEAT_SCHEDULE: dict[str, dict[str, Any]] = {
    # Warm critical caches every 15 minutes
    "warm-formation-cache": {
        "task": "backend.workers.tasks.export_tasks.warm_formation_cache_task",
        "schedule": 900.0,   # every 15 min
        "options": {"queue": QUEUE_CRITICAL, "expires": 300},
    },
    # Purge expired Redis cache keys every hour
    "purge-expired-cache": {
        "task": "backend.workers.tasks.export_tasks.purge_expired_cache_task",
        "schedule": 3600.0,
        "options": {"queue": QUEUE_BULK, "expires": 3500},
    },
    # Heartbeat / connectivity check every 5 minutes
    "platform-health-check": {
        "task": "backend.workers.tasks.export_tasks.platform_health_task",
        "schedule": 300.0,
        "options": {"queue": QUEUE_CRITICAL, "expires": 60},
    },
}

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_celery_app() -> Celery:
    """
    Create and configure the QlSAD Celery application.

    Reads all configuration from ``Settings`` so the same .env file
    controls both the FastAPI application and the worker processes.

    Returns:
        A fully configured ``Celery`` application instance.
    """
    settings = get_settings()

    app = Celery(
        "qlsad",
        broker=settings.celery_broker_url,
        backend=settings.celery_result_backend,
        include=[
            "backend.workers.tasks.las_tasks",
            "backend.workers.tasks.seismic_tasks",
            "backend.workers.tasks.pdf_tasks",
            "backend.workers.tasks.rag_tasks",
            "backend.workers.tasks.export_tasks",
        ],
    )

    app.conf.update(
        # ----- Serialisation -----
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        event_serializer="json",

        # ----- Queues & routing -----
        task_queues=_QUEUES,
        task_routes=_TASK_ROUTES,
        task_default_queue=QUEUE_DEFAULT,
        task_default_exchange=_EXCHANGE_NAME,
        task_default_routing_key=QUEUE_DEFAULT,

        # ----- Task behaviour -----
        task_acks_late=True,           # Ack only after task completes (safer)
        task_reject_on_worker_lost=True,
        task_track_started=True,       # Emit STARTED state when task begins
        task_send_sent_event=True,
        worker_prefetch_multiplier=1,  # One task at a time per worker (backpressure)

        # ----- Result backend -----
        result_expires=86400,          # Results live 24 hours in Redis
        result_backend_transport_options={
            "visibility_timeout": 43200,   # 12 hours for very slow tasks
        },

        # ----- Retry policy -----
        task_soft_time_limit=1800,     # Soft: 30 min — triggers SoftTimeLimitExceeded
        task_time_limit=2100,          # Hard: 35 min — SIGKILL

        # ----- Worker -----
        worker_max_tasks_per_child=100,    # Restart worker after 100 tasks (memory leak prevention)
        worker_max_memory_per_child=512000,  # 512 MB before restart
        worker_disable_rate_limits=False,

        # ----- Beat scheduler -----
        beat_schedule=_BEAT_SCHEDULE,
        beat_scheduler="celery.beat:PersistentScheduler",

        # ----- Monitoring -----
        worker_send_task_events=True,

        # ----- Timezone -----
        timezone="UTC",
        enable_utc=True,

        # ----- Broker transport options (Redis) -----
        broker_transport_options={
            "visibility_timeout": 43200,
            "fanout_prefix": True,
            "fanout_patterns": True,
            "priority_steps": list(range(11)),   # 0–10 priority levels
        },

        # ----- Redis result backend options -----
        redis_max_connections=20,
    )

    return app


# ---------------------------------------------------------------------------
# Application singleton
# ---------------------------------------------------------------------------

celery_app = create_celery_app()


# ---------------------------------------------------------------------------
# Custom base task class
# ---------------------------------------------------------------------------

class QlSADTask(Task):
    """
    Base class for all QlSAD Celery tasks.

    Provides:
      - Structured logging on start/success/failure
      - Automatic retry with exponential backoff on transient errors
      - Progress reporting via ``update_progress()``
      - Geological context binding to the log context
    """

    abstract = True
    max_retries = 3
    default_retry_delay = 30       # seconds
    autoretry_for = (ConnectionError, TimeoutError, OSError)
    retry_backoff = True           # exponential backoff
    retry_backoff_max = 300        # max 5 minutes between retries
    retry_jitter = True            # add random jitter to avoid thundering herd

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        configure_logging()    # ensure logging is set up in worker process
        return super().__call__(*args, **kwargs)

    def update_progress(
        self,
        current: int,
        total: int,
        *,
        description: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        """
        Emit a PROGRESS state update visible to the API and UI.

        Args:
            current:     Number of units completed.
            total:       Total number of units.
            description: Human-readable progress description.
            extra:       Optional dict with additional metadata (well_name, etc.)
        """
        pct = round(current / max(total, 1) * 100, 1)
        meta: dict[str, Any] = {
            "current": current,
            "total": total,
            "percent": pct,
            "description": description,
        }
        if extra:
            meta.update(extra)
        self.update_state(state="PROGRESS", meta=meta)

    def on_failure(
        self,
        exc: Exception,
        task_id: str,
        args: tuple,
        kwargs: dict,
        einfo: Any,
    ) -> None:
        logger.error(
            "celery_task_failed",
            task_id=task_id,
            task_name=self.name,
            error=str(exc),
            traceback=traceback.format_exc()[:1000],
        )
        super().on_failure(exc, task_id, args, kwargs, einfo)

    def on_retry(
        self,
        exc: Exception,
        task_id: str,
        args: tuple,
        kwargs: dict,
        einfo: Any,
    ) -> None:
        logger.warning(
            "celery_task_retry",
            task_id=task_id,
            task_name=self.name,
            attempt=self.request.retries,
            max_retries=self.max_retries,
            error=str(exc),
        )

    def on_success(
        self,
        retval: Any,
        task_id: str,
        args: tuple,
        kwargs: dict,
    ) -> None:
        logger.info(
            "celery_task_success",
            task_id=task_id,
            task_name=self.name,
        )


# ---------------------------------------------------------------------------
# Worker lifecycle signals
# ---------------------------------------------------------------------------

@worker_ready.connect
def on_worker_ready(sender: Any, **kwargs: Any) -> None:
    configure_logging()
    logger.info("celery_worker_ready", hostname=getattr(sender, "hostname", "unknown"))


@worker_shutdown.connect
def on_worker_shutdown(sender: Any, **kwargs: Any) -> None:
    logger.info("celery_worker_shutdown", hostname=getattr(sender, "hostname", "unknown"))


@task_prerun.connect
def on_task_prerun(task_id: str, task: Any, **kwargs: Any) -> None:
    logger.info("task_started", task_id=task_id, task_name=task.name)


@task_postrun.connect
def on_task_postrun(task_id: str, task: Any, state: str, **kwargs: Any) -> None:
    logger.info("task_finished", task_id=task_id, task_name=task.name, state=state)


@task_failure.connect
def on_task_failure(
    task_id: str, exception: Exception, traceback: Any, **kwargs: Any
) -> None:
    logger.error(
        "task_failed_signal",
        task_id=task_id,
        error=str(exception),
    )


@task_retry.connect
def on_task_retry(request: Any, reason: Exception, einfo: Any, **kwargs: Any) -> None:
    logger.warning("task_retry_signal", task_id=request.id, reason=str(reason))
