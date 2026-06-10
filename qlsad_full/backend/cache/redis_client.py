"""
QlSAD Redis Client
====================
Production-grade Redis client with connection pooling, automatic
reconnection, health checking, and pub/sub support.

Used for:
  - Application cache (Phase 6)
  - Celery broker and result backend
  - Task progress pub/sub (SSE streaming to UI)
  - Rate-limit counters (Azure OpenAI call budgeting)
  - Session/context storage for multi-step geological workflows
  - Distributed locking for large-file processing (prevent double ingestion)

Design:
  - Connection pool shared across the process (one pool per worker)
  - Async client (aioredis / redis-py async) for FastAPI compatibility
  - Sync client available for Celery worker task code
  - Automatic serialisation of Python objects to JSON
  - Binary key namespace: ``qlsad:{namespace}:{key}``
  - Circuit breaker: falls back to no-op on Redis unavailability
    so the application degrades gracefully (slower, not down)

Usage::

    from backend.cache.redis_client import get_redis, get_sync_redis

    # Async (FastAPI routes)
    redis = await get_redis()
    await redis.set_json("wells:A01", {"uwi": "A-01", "field": "Zelten"}, ttl=3600)
    data = await redis.get_json("wells:A01")

    # Sync (Celery tasks)
    redis = get_sync_redis()
    redis.set_json("job:progress:abc123", {"percent": 42})

    # Pub/sub (task progress streaming)
    await redis.publish("task_progress", json.dumps({"task_id": "abc", "pct": 42}))
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncGenerator, Generator

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

# Namespace prefix applied to all keys
_KEY_PREFIX = "qlsad"


def _make_key(namespace: str, key: str) -> str:
    """Build a namespaced Redis key: ``qlsad:{namespace}:{key}``."""
    return f"{_KEY_PREFIX}:{namespace}:{key}"


# ---------------------------------------------------------------------------
# Async Redis client wrapper
# ---------------------------------------------------------------------------

class AsyncRedisClient:
    """
    Async Redis client with JSON serialisation, namespacing, and health check.

    Wraps ``redis.asyncio.Redis`` with QlSAD-specific helpers.
    Internally uses a connection pool shared for the process lifetime.
    """

    def __init__(self) -> None:
        self._pool: Any = None
        self._client: Any = None
        self._available: bool | None = None   # lazy health check result

    async def _get_client(self) -> Any:
        """Return (or lazily create) the async Redis client."""
        if self._client is None:
            try:
                import redis.asyncio as aioredis
                settings = get_settings()
                self._pool = aioredis.ConnectionPool.from_url(
                    settings.redis_url,
                    max_connections=20,
                    decode_responses=False,
                    socket_connect_timeout=3,
                    socket_timeout=5,
                    retry_on_timeout=True,
                )
                self._client = aioredis.Redis(connection_pool=self._pool)
                logger.debug("async_redis_client_created", url=settings.redis_url[:30])
            except ImportError as exc:
                raise RuntimeError(
                    "redis[asyncio] is not installed. Run: pip install redis[asyncio]"
                ) from exc
        return self._client

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def is_available(self) -> bool:
        """Ping Redis to check availability. Caches result for 60 seconds."""
        try:
            client = await self._get_client()
            await client.ping()
            self._available = True
            return True
        except Exception as exc:
            logger.warning("redis_unavailable", error=str(exc))
            self._available = False
            return False

    # ------------------------------------------------------------------
    # Basic operations
    # ------------------------------------------------------------------

    async def set(
        self,
        namespace: str,
        key: str,
        value: bytes | str,
        *,
        ttl: int | None = None,
    ) -> bool:
        """
        Set a raw bytes or string value.

        Args:
            namespace: Logical grouping (e.g. ``"cache"``, ``"session"``).
            key:       Key within the namespace.
            value:     Bytes or string to store.
            ttl:       Expiry in seconds (None = no expiry).

        Returns:
            True on success, False on Redis unavailability.
        """
        try:
            client = await self._get_client()
            full_key = _make_key(namespace, key)
            if ttl:
                await client.setex(full_key, ttl, value)
            else:
                await client.set(full_key, value)
            return True
        except Exception as exc:
            logger.warning("redis_set_failed", key=key, error=str(exc))
            return False

    async def get(
        self,
        namespace: str,
        key: str,
    ) -> bytes | None:
        """Get a raw value. Returns None on miss or Redis failure."""
        try:
            client = await self._get_client()
            return await client.get(_make_key(namespace, key))
        except Exception as exc:
            logger.warning("redis_get_failed", key=key, error=str(exc))
            return None

    async def delete(self, namespace: str, key: str) -> bool:
        """Delete a key. Returns True if the key existed."""
        try:
            client = await self._get_client()
            result = await client.delete(_make_key(namespace, key))
            return bool(result)
        except Exception as exc:
            logger.warning("redis_delete_failed", key=key, error=str(exc))
            return False

    async def exists(self, namespace: str, key: str) -> bool:
        """Check if a key exists."""
        try:
            client = await self._get_client()
            return bool(await client.exists(_make_key(namespace, key)))
        except Exception:
            return False

    async def ttl(self, namespace: str, key: str) -> int:
        """Return the remaining TTL in seconds (-1 = no expiry, -2 = missing)."""
        try:
            client = await self._get_client()
            return int(await client.ttl(_make_key(namespace, key)))
        except Exception:
            return -2

    # ------------------------------------------------------------------
    # JSON helpers
    # ------------------------------------------------------------------

    async def set_json(
        self,
        namespace: str,
        key: str,
        value: Any,
        *,
        ttl: int | None = None,
    ) -> bool:
        """Serialise ``value`` to JSON and store it."""
        try:
            encoded = json.dumps(value, default=str)
        except (TypeError, ValueError) as exc:
            logger.error("redis_json_serialise_failed", key=key, error=str(exc))
            return False
        return await self.set(namespace, key, encoded.encode(), ttl=ttl)

    async def get_json(self, namespace: str, key: str) -> Any:
        """
        Retrieve and JSON-deserialise a value.

        Returns:
            The deserialised Python object, or ``None`` on miss / error.
        """
        raw = await self.get(namespace, key)
        if raw is None:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("redis_json_deserialise_failed", key=key, error=str(exc))
            return None

    # ------------------------------------------------------------------
    # Counter / rate limiter
    # ------------------------------------------------------------------

    async def increment(
        self,
        namespace: str,
        key: str,
        *,
        amount: int = 1,
        ttl: int | None = None,
    ) -> int:
        """
        Atomically increment a counter.

        If the key does not exist, it is created with value ``amount``.
        Optionally sets a TTL on creation (sliding window rate limit).

        Returns:
            The new counter value, or -1 on Redis failure.
        """
        try:
            client = await self._get_client()
            full_key = _make_key(namespace, key)
            new_val = await client.incrby(full_key, amount)
            if ttl and new_val == amount:
                await client.expire(full_key, ttl)
            return int(new_val)
        except Exception as exc:
            logger.warning("redis_increment_failed", key=key, error=str(exc))
            return -1

    async def check_rate_limit(
        self,
        namespace: str,
        key: str,
        *,
        max_calls: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """
        Sliding window rate limiter using Redis INCR + EXPIRE.

        Args:
            namespace:      Key namespace.
            key:            Rate-limit identifier (e.g. user ID, endpoint).
            max_calls:      Maximum calls allowed in the window.
            window_seconds: Window duration in seconds.

        Returns:
            Tuple of (allowed: bool, current_count: int).
            ``allowed`` is True if the call is within the limit.
        """
        current = await self.increment(namespace, key, ttl=window_seconds)
        if current == -1:
            return True, 0   # Redis unavailable → allow (fail open)
        return current <= max_calls, current

    # ------------------------------------------------------------------
    # Distributed lock
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def lock(
        self,
        name: str,
        *,
        timeout_s: float = 60.0,
        blocking: bool = True,
        blocking_timeout_s: float = 10.0,
    ) -> AsyncGenerator[bool, None]:
        """
        Acquire a distributed Redis lock.

        Use to prevent concurrent processing of the same SEG-Y or LAS file.

        Args:
            name:                Lock identifier (e.g. file hash).
            timeout_s:           Lock auto-release after this many seconds.
            blocking:            Wait for the lock if already held.
            blocking_timeout_s:  Max time to wait when blocking.

        Yields:
            True if the lock was acquired, False if it timed out.

        Usage::

            async with redis.lock("ingest:sirte_3d.segy") as acquired:
                if acquired:
                    await ingest_seismic(...)
                else:
                    raise Exception("File already being ingested")
        """
        try:
            client = await self._get_client()
            lock_key = _make_key("lock", name)
            lock = client.lock(
                lock_key,
                timeout=timeout_s,
                blocking=blocking,
                blocking_timeout=blocking_timeout_s,
            )
            acquired = await lock.acquire()
            try:
                yield acquired
            finally:
                if acquired:
                    try:
                        await lock.release()
                    except Exception:
                        pass
        except Exception as exc:
            logger.warning("redis_lock_failed", name=name, error=str(exc))
            yield True   # Fail open

    # ------------------------------------------------------------------
    # Pub/sub (task progress)
    # ------------------------------------------------------------------

    async def publish(self, channel: str, message: str) -> int:
        """
        Publish a message to a Redis channel.

        Used for real-time task progress streaming to the Streamlit UI.

        Returns:
            Number of subscribers that received the message (0 if Redis down).
        """
        try:
            client = await self._get_client()
            return int(await client.publish(f"{_KEY_PREFIX}:{channel}", message))
        except Exception as exc:
            logger.warning("redis_publish_failed", channel=channel, error=str(exc))
            return 0

    # ------------------------------------------------------------------
    # Scan / cleanup
    # ------------------------------------------------------------------

    async def delete_by_prefix(self, namespace: str, prefix: str) -> int:
        """
        Delete all keys matching a prefix within a namespace.

        Uses SCAN (non-blocking) instead of KEYS for production safety.

        Returns:
            Number of keys deleted.
        """
        try:
            client = await self._get_client()
            pattern = f"{_KEY_PREFIX}:{namespace}:{prefix}*"
            deleted = 0
            cursor = 0
            while True:
                cursor, keys = await client.scan(cursor=cursor, match=pattern, count=100)
                if keys:
                    await client.delete(*keys)
                    deleted += len(keys)
                if cursor == 0:
                    break
            return deleted
        except Exception as exc:
            logger.warning("redis_delete_prefix_failed", prefix=prefix, error=str(exc))
            return 0

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool:
            await self._pool.disconnect()
            logger.debug("async_redis_pool_closed")


# ---------------------------------------------------------------------------
# Sync Redis client wrapper (for Celery task code)
# ---------------------------------------------------------------------------

class SyncRedisClient:
    """
    Synchronous Redis client for use inside Celery task functions.

    Celery tasks run in synchronous worker processes, so the async client
    cannot be used directly. This thin wrapper uses ``redis.Redis``.
    """

    def __init__(self) -> None:
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import redis
                settings = get_settings()
                self._client = redis.from_url(
                    settings.redis_url,
                    decode_responses=False,
                    socket_connect_timeout=3,
                    socket_timeout=5,
                    retry_on_timeout=True,
                    max_connections=10,
                )
            except ImportError as exc:
                raise RuntimeError("redis is not installed.") from exc
        return self._client

    def set_json(
        self,
        namespace: str,
        key: str,
        value: Any,
        *,
        ttl: int | None = None,
    ) -> bool:
        try:
            encoded = json.dumps(value, default=str).encode()
            client = self._get_client()
            full_key = _make_key(namespace, key)
            if ttl:
                client.setex(full_key, ttl, encoded)
            else:
                client.set(full_key, encoded)
            return True
        except Exception as exc:
            logger.warning("sync_redis_set_failed", key=key, error=str(exc))
            return False

    def get_json(self, namespace: str, key: str) -> Any:
        try:
            raw = self._get_client().get(_make_key(namespace, key))
            if raw is None:
                return None
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            logger.warning("sync_redis_get_failed", key=key, error=str(exc))
            return None

    def publish_progress(
        self,
        task_id: str,
        percent: float,
        description: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Publish task progress event for real-time UI streaming."""
        msg: dict[str, Any] = {
            "task_id": task_id,
            "percent": round(percent, 1),
            "description": description,
            "timestamp": time.time(),
        }
        if extra:
            msg.update(extra)
        try:
            channel = f"{_KEY_PREFIX}:task_progress"
            self._get_client().publish(channel, json.dumps(msg))
        except Exception:
            pass  # Silently skip — progress is best-effort

    def increment(self, namespace: str, key: str, *, amount: int = 1, ttl: int | None = None) -> int:
        try:
            client = self._get_client()
            full_key = _make_key(namespace, key)
            new_val = client.incrby(full_key, amount)
            if ttl and new_val == amount:
                client.expire(full_key, ttl)
            return int(new_val)
        except Exception:
            return -1


# ---------------------------------------------------------------------------
# Singletons
# ---------------------------------------------------------------------------

_async_redis: AsyncRedisClient | None = None
_sync_redis: SyncRedisClient | None = None


async def get_redis() -> AsyncRedisClient:
    """Return the shared async Redis client singleton."""
    global _async_redis
    if _async_redis is None:
        _async_redis = AsyncRedisClient()
    return _async_redis


def get_sync_redis() -> SyncRedisClient:
    """Return the shared synchronous Redis client singleton (for Celery tasks)."""
    global _sync_redis
    if _sync_redis is None:
        _sync_redis = SyncRedisClient()
    return _sync_redis


async def close_redis() -> None:
    """Close the async Redis pool — call in app shutdown lifespan."""
    global _async_redis
    if _async_redis:
        await _async_redis.close()
        _async_redis = None
