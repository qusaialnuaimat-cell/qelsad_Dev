"""
QlSAD Task Monitoring
=======================
Provides real-time job status tracking, progress querying, and
Server-Sent Events (SSE) streaming for the QlSAD task queue.

Components:
  ``TaskMonitor``     — Query Celery task states and progress metadata
  ``ProgressTracker`` — Store and retrieve granular per-task progress
  ``JobRegistry``     — Persist job submission metadata (type, args, owner)
  ``MetricsCollector``— Aggregate worker and queue performance metrics
  SSE generator       — Async generator for streaming progress to Streamlit

Task lifecycle states:
  PENDING   — Task received by broker, not yet started
  STARTED   — Worker has picked up and begun the task
  PROGRESS  — Custom state emitted by ``QlSADTask.update_progress()``
  SUCCESS   — Task completed successfully
  FAILURE   — Task raised an unhandled exception
  RETRY     — Task is being retried after a transient failure
  REVOKED   — Task was cancelled before execution

Usage::

    from backend.workers.monitoring import TaskMonitor

    monitor = TaskMonitor()

    status = await monitor.get_status("abc-123")
    print(status.state)      # "PROGRESS"
    print(status.percent)    # 45.0
    print(status.result)     # None (not yet complete)

    # SSE streaming generator
    async for event in monitor.stream_progress("abc-123"):
        print(event)         # "data: {\"percent\": 45}\n\n"
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from backend.cache.redis_client import AsyncRedisClient, get_redis
from backend.core.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TaskStatus:
    """Complete status snapshot for a single task."""
    task_id: str
    state: str                       # PENDING|STARTED|PROGRESS|SUCCESS|FAILURE|RETRY|REVOKED
    task_type: str = ""              # e.g. "las_parse", "segy_ingest"
    percent: float = 0.0             # 0–100
    description: str = ""            # human-readable progress description
    result: Any = None               # populated on SUCCESS
    error: str = ""                  # populated on FAILURE
    traceback: str = ""
    submitted_at: float = 0.0        # unix timestamp
    started_at: float | None = None
    completed_at: float | None = None
    retries: int = 0
    queue: str = ""
    owner: str = ""                  # user/service that submitted the task
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.state in ("SUCCESS", "FAILURE", "REVOKED")

    @property
    def elapsed_s(self) -> float | None:
        if self.started_at:
            end = self.completed_at or time.time()
            return round(end - self.started_at, 2)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "state": self.state,
            "task_type": self.task_type,
            "percent": self.percent,
            "description": self.description,
            "result": self.result,
            "error": self.error,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed_s": self.elapsed_s,
            "retries": self.retries,
            "queue": self.queue,
            "owner": self.owner,
            "metadata": self.metadata,
        }


@dataclass
class QueueMetrics:
    """Metrics snapshot for a single Celery queue."""
    queue_name: str
    pending_tasks: int = 0
    active_tasks: int = 0
    workers_online: int = 0
    tasks_completed_1h: int = 0
    tasks_failed_1h: int = 0
    avg_duration_s: float = 0.0


# ---------------------------------------------------------------------------
# Task Monitor
# ---------------------------------------------------------------------------

class TaskMonitor:
    """
    Queries Celery task states and QlSAD progress metadata.

    Combines Celery's result backend (via ``AsyncResult``) with the
    supplementary metadata stored in Redis by ``JobRegistry``.
    """

    def __init__(self) -> None:
        self._registry = JobRegistry()

    async def get_status(self, task_id: str) -> TaskStatus:
        """
        Return a complete ``TaskStatus`` for a task ID.

        Merges Celery state (from result backend) with supplementary
        metadata from the job registry.

        Args:
            task_id: Celery task UUID.

        Returns:
            A ``TaskStatus`` snapshot. Returns PENDING if the task
            is unknown to Celery.
        """
        # Fetch base from job registry
        registry_meta = await self._registry.get(task_id)

        # Fetch live state from Celery
        celery_state, celery_meta = self._get_celery_state(task_id)

        status = TaskStatus(
            task_id=task_id,
            state=celery_state,
            submitted_at=registry_meta.get("submitted_at", 0.0),
            task_type=registry_meta.get("task_type", ""),
            queue=registry_meta.get("queue", ""),
            owner=registry_meta.get("owner", ""),
            metadata=registry_meta.get("metadata", {}),
        )

        # Map Celery meta to status fields
        if isinstance(celery_meta, dict):
            status.percent = float(celery_meta.get("percent", 0.0))
            status.description = str(celery_meta.get("description", ""))
            status.retries = int(celery_meta.get("retries", 0))

            if celery_state == "SUCCESS":
                status.result = celery_meta
                status.percent = 100.0
                status.completed_at = celery_meta.get("completed_at", time.time())
            elif celery_state == "FAILURE":
                exc = celery_meta.get("exc_message", "") or str(celery_meta)
                status.error = str(exc)
                status.traceback = str(celery_meta.get("exc_traceback", ""))
                status.completed_at = time.time()
        elif celery_state == "SUCCESS" and celery_meta is not None:
            status.result = celery_meta
            status.percent = 100.0

        if celery_state == "STARTED":
            status.started_at = time.time()
        elif celery_state == "PENDING":
            status.percent = 0.0

        return status

    def _get_celery_state(self, task_id: str) -> tuple[str, Any]:
        """
        Query Celery's result backend for task state.

        Returns:
            Tuple of (state_string, result_or_meta_dict).
        """
        try:
            from celery.result import AsyncResult
            from backend.workers.celery_app import celery_app

            result = AsyncResult(task_id, app=celery_app)
            state = result.state
            meta: Any = {}

            if state == "PROGRESS":
                meta = result.info or {}
            elif state == "SUCCESS":
                meta = result.result
            elif state == "FAILURE":
                exc = result.info
                meta = {
                    "exc_message": str(exc),
                    "exc_type": type(exc).__name__ if exc else "UnknownError",
                }
            elif state in ("RETRY", "STARTED"):
                meta = result.info or {}

            return state, meta

        except Exception as exc:
            logger.warning("celery_state_query_failed", task_id=task_id, error=str(exc))
            return "UNKNOWN", {}

    async def revoke_task(
        self,
        task_id: str,
        *,
        terminate: bool = False,
    ) -> bool:
        """
        Revoke (cancel) a pending or running task.

        Args:
            task_id:   Celery task UUID.
            terminate: If True, SIGTERM the worker running this task.
                       Use only for hung tasks — can destabilise workers.

        Returns:
            True if the revocation signal was sent.
        """
        try:
            from celery.result import AsyncResult
            from backend.workers.celery_app import celery_app

            AsyncResult(task_id, app=celery_app).revoke(terminate=terminate)
            logger.info("task_revoked", task_id=task_id, terminate=terminate)
            return True
        except Exception as exc:
            logger.error("task_revoke_failed", task_id=task_id, error=str(exc))
            return False

    async def list_recent_jobs(
        self,
        *,
        limit: int = 50,
        task_type: str | None = None,
        state: str | None = None,
    ) -> list[TaskStatus]:
        """
        Return the most recent job submissions from the registry.

        Args:
            limit:     Maximum results.
            task_type: Filter by task type (e.g. ``"las_parse"``).
            state:     Filter by state (e.g. ``"PROGRESS"``).

        Returns:
            List of ``TaskStatus`` objects, most recent first.
        """
        job_ids = await self._registry.list_recent(limit=limit * 3)
        statuses: list[TaskStatus] = []

        for jid in job_ids:
            s = await self.get_status(jid)
            if task_type and s.task_type != task_type:
                continue
            if state and s.state != state:
                continue
            statuses.append(s)
            if len(statuses) >= limit:
                break

        return statuses

    # ------------------------------------------------------------------
    # SSE streaming
    # ------------------------------------------------------------------

    async def stream_progress(
        self,
        task_id: str,
        *,
        poll_interval_s: float = 0.5,
        timeout_s: float = 3600.0,
    ) -> AsyncGenerator[str, None]:
        """
        Async generator that yields Server-Sent Events for a task.

        Polls the task status and emits SSE-formatted events until the
        task reaches a terminal state or the timeout is exceeded.

        Yields:
            SSE-formatted strings: ``"data: {json}\\n\\n"``

        Usage in FastAPI::

            @router.get("/jobs/{task_id}/stream")
            async def stream_job(task_id: str):
                from sse_starlette.sse import EventSourceResponse
                return EventSourceResponse(monitor.stream_progress(task_id))
        """
        start_time = time.time()
        last_state = ""
        last_percent = -1.0

        while True:
            if time.time() - start_time > timeout_s:
                yield _sse_event({"task_id": task_id, "state": "TIMEOUT", "percent": 0.0})
                break

            try:
                status = await self.get_status(task_id)
                # Only emit if something changed
                if status.state != last_state or abs(status.percent - last_percent) >= 1.0:
                    yield _sse_event(status.to_dict())
                    last_state = status.state
                    last_percent = status.percent

                if status.is_terminal:
                    # Emit one final event and stop
                    break

            except Exception as exc:
                yield _sse_event({
                    "task_id": task_id,
                    "state": "ERROR",
                    "error": str(exc),
                })
                break

            await asyncio.sleep(poll_interval_s)


def _sse_event(data: dict[str, Any]) -> str:
    """Format a dict as a Server-Sent Event string."""
    return f"data: {json.dumps(data, default=str)}\n\n"


# ---------------------------------------------------------------------------
# Job Registry
# ---------------------------------------------------------------------------

class JobRegistry:
    """
    Persists job submission metadata in Redis so jobs survive process restarts.

    Stores the task type, queue, submission time, and caller metadata
    for every job submitted via the QlSAD API.
    """

    _NAMESPACE = "jobs"
    _INDEX_KEY = "job_index"
    _MAX_INDEX = 10_000     # rolling list length

    async def register(
        self,
        task_id: str,
        *,
        task_type: str,
        queue: str = "",
        owner: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Register a new job submission."""
        redis = await get_redis()
        entry = {
            "task_id": task_id,
            "task_type": task_type,
            "queue": queue,
            "owner": owner,
            "submitted_at": time.time(),
            "metadata": metadata or {},
        }
        await redis.set_json(self._NAMESPACE, task_id, entry, ttl=CacheTTL_JOBS)

        # Add to rolling index list
        try:
            client = await redis._get_client()
            index_key = f"qlsad:{self._NAMESPACE}:{self._INDEX_KEY}"
            await client.lpush(index_key, task_id)
            await client.ltrim(index_key, 0, self._MAX_INDEX - 1)
            await client.expire(index_key, 86400 * 7)   # 7 days
        except Exception:
            pass

    async def get(self, task_id: str) -> dict[str, Any]:
        """Retrieve job metadata. Returns empty dict if not found."""
        redis = await get_redis()
        data = await redis.get_json(self._NAMESPACE, task_id)
        return data or {}

    async def list_recent(self, limit: int = 50) -> list[str]:
        """Return the most recently registered task IDs (newest first)."""
        try:
            redis = await get_redis()
            client = await redis._get_client()
            index_key = f"qlsad:{self._NAMESPACE}:{self._INDEX_KEY}"
            raw = await client.lrange(index_key, 0, limit - 1)
            return [r.decode() if isinstance(r, bytes) else r for r in raw]
        except Exception as exc:
            logger.warning("job_registry_list_failed", error=str(exc))
            return []


# TTL for job metadata (imported by registry)
from backend.cache.cache_manager import CacheTTL
CacheTTL_JOBS = CacheTTL.JOB_STATUS


# ---------------------------------------------------------------------------
# Queue Metrics
# ---------------------------------------------------------------------------

class MetricsCollector:
    """
    Collects Celery worker and queue metrics for the monitoring dashboard.

    Uses Celery's ``inspect`` API to query live worker state.
    Results are cached in Redis for 30 seconds to avoid hammering workers.
    """

    _CACHE_TTL = 30   # seconds

    async def get_queue_metrics(self) -> list[QueueMetrics]:
        """Return metrics for all QlSAD queues."""
        from backend.workers.celery_app import (
            celery_app,
            QUEUE_CRITICAL, QUEUE_HIGH, QUEUE_DEFAULT, QUEUE_BULK, QUEUE_RAG,
        )

        queues = [QUEUE_CRITICAL, QUEUE_HIGH, QUEUE_DEFAULT, QUEUE_BULK, QUEUE_RAG]
        metrics: list[QueueMetrics] = []

        try:
            inspect = celery_app.control.inspect(timeout=5.0)
            active = inspect.active() or {}
            reserved = inspect.reserved() or {}

            # Count active tasks per queue
            active_by_queue: dict[str, int] = {}
            pending_by_queue: dict[str, int] = {}
            workers_by_queue: dict[str, int] = {}

            for worker_name, task_list in active.items():
                for task in task_list:
                    q = task.get("delivery_info", {}).get("routing_key", "qlsad.default")
                    active_by_queue[q] = active_by_queue.get(q, 0) + 1
                    workers_by_queue[q] = workers_by_queue.get(q, 0) + 1

            for worker_name, task_list in reserved.items():
                for task in task_list:
                    q = task.get("delivery_info", {}).get("routing_key", "qlsad.default")
                    pending_by_queue[q] = pending_by_queue.get(q, 0) + 1

            for queue_name in queues:
                metrics.append(QueueMetrics(
                    queue_name=queue_name,
                    active_tasks=active_by_queue.get(queue_name, 0),
                    pending_tasks=pending_by_queue.get(queue_name, 0),
                    workers_online=len(active),
                ))

        except Exception as exc:
            logger.warning("metrics_collection_failed", error=str(exc))
            for queue_name in queues:
                metrics.append(QueueMetrics(queue_name=queue_name))

        return metrics

    async def get_worker_summary(self) -> dict[str, Any]:
        """Return a brief summary of the worker fleet."""
        try:
            from backend.workers.celery_app import celery_app
            inspect = celery_app.control.inspect(timeout=3.0)
            ping = inspect.ping() or {}
            stats = inspect.stats() or {}

            workers = []
            for hostname, ping_result in ping.items():
                worker_stats = stats.get(hostname, {})
                workers.append({
                    "hostname": hostname,
                    "status": "online" if ping_result else "offline",
                    "total_tasks": worker_stats.get("total", {}).get("qlsad", 0),
                    "concurrency": worker_stats.get("pool", {}).get("max-concurrency", 0),
                })

            return {
                "total_workers": len(workers),
                "online_workers": sum(1 for w in workers if w["status"] == "online"),
                "workers": workers,
            }
        except Exception as exc:
            logger.warning("worker_summary_failed", error=str(exc))
            return {"total_workers": 0, "online_workers": 0, "workers": []}
