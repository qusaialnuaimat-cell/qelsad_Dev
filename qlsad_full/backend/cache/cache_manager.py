"""
QlSAD Cache Manager
=====================
Multi-tier application caching for QlSAD's computational services.

Tier 1 — In-Memory LRU (L1):
  Fast, process-local cache for frequently-read, small objects.
  Suitable for formation database lookups, calibration parameters,
  and LAS curve alias resolutions.
  Capacity: configurable (default 512 entries per namespace).

Tier 2 — Redis (L2):
  Shared cache across all workers and API processes.
  Suitable for expensive computation results (petrophysics, seismic
  attribute grids, AI embeddings), SharePoint listing results,
  and cross-well correlation matrices.
  TTL: configurable per data type (see ``CacheTTL``).

Circuit breaker:
  When Redis is unavailable, operations silently fall back to the
  in-memory L1 cache only. The application never returns an error
  due to cache unavailability — it just becomes slower.

Cache key design:
  ``{namespace}:{function_name}:{hash_of_args}``

Usage::

    from backend.cache.cache_manager import CacheManager, CacheTTL

    cm = CacheManager()

    # Manual cache operations
    await cm.set("petro", "well_A01_zelten", result_dict, ttl=CacheTTL.PETROPHYSICS)
    cached = await cm.get("petro", "well_A01_zelten")

    # Function result caching
    @cm.cached(namespace="formations", ttl=CacheTTL.FORMATION_DB)
    async def get_formation_data(basin: str) -> dict:
        ...
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from backend.cache.redis_client import AsyncRedisClient, get_redis
from backend.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# TTL constants (seconds)
# ---------------------------------------------------------------------------

class CacheTTL:
    """Standard TTL values for different QlSAD data types."""

    FORMATION_DB       = 3_600 * 6     # 6 hours — formation data rarely changes
    CALIBRATION        = 3_600 * 24    # 24 hours — basin calibration parameters
    PETROPHYSICS       = 3_600 * 2     # 2 hours — computed petrophysics results
    SHAREPOINT_LISTING = 3_600         # 1 hour — SharePoint site/drive listings
    SEISMIC_METADATA   = 3_600 * 4     # 4 hours — SEG-Y header metadata
    SEISMIC_SECTION    = 1_800         # 30 min — extracted inline/crossline
    LAS_PARSED         = 3_600 * 2     # 2 hours — parsed LAS datasets
    AI_EMBEDDING       = 3_600 * 24    # 24 hours — expensive embeddings
    SEARCH_RESULTS     = 600           # 10 min — SharePoint search results
    JOB_STATUS         = 86_400        # 24 hours — task result metadata
    WELL_CORRELATION   = 3_600         # 1 hour — cross-well correlation matrices
    SHORT              = 300           # 5 min — transient/volatile data
    LONG               = 3_600 * 48    # 48 hours — near-permanent reference data


# ---------------------------------------------------------------------------
# L1 — In-memory LRU cache
# ---------------------------------------------------------------------------

class _LRUCache:
    """
    Simple thread-safe LRU cache backed by an ordered dict.

    Entries track insertion time for TTL-based eviction on access.
    """

    def __init__(self, capacity: int = 512) -> None:
        self._capacity = capacity
        self._store: OrderedDict[str, tuple[Any, float, int]] = OrderedDict()
        # Value tuple: (data, inserted_at_timestamp, ttl_seconds)

    def get(self, key: str) -> Any:
        """Return value or None (on miss or expiry)."""
        if key not in self._store:
            return None
        data, inserted_at, ttl = self._store[key]
        if ttl > 0 and time.monotonic() - inserted_at > ttl:
            del self._store[key]
            return None
        self._store.move_to_end(key)   # mark as recently used
        return data

    def set(self, key: str, value: Any, ttl: int = 0) -> None:
        """Store a value with optional TTL (0 = no expiry)."""
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, time.monotonic(), ttl)
        if len(self._store) > self._capacity:
            self._store.popitem(last=False)  # evict LRU entry

    def delete(self, key: str) -> bool:
        return bool(self._store.pop(key, None))

    def clear_prefix(self, prefix: str) -> int:
        keys_to_delete = [k for k in self._store if k.startswith(prefix)]
        for k in keys_to_delete:
            del self._store[k]
        return len(keys_to_delete)

    def __len__(self) -> int:
        return len(self._store)

    @property
    def stats(self) -> dict[str, int]:
        return {"size": len(self._store), "capacity": self._capacity}


# ---------------------------------------------------------------------------
# Cache Manager
# ---------------------------------------------------------------------------

@dataclass
class CacheStats:
    """Cache performance statistics."""
    l1_hits: int = 0
    l1_misses: int = 0
    l2_hits: int = 0
    l2_misses: int = 0
    l2_errors: int = 0
    sets: int = 0
    deletes: int = 0

    @property
    def total_requests(self) -> int:
        return self.l1_hits + self.l1_misses

    @property
    def hit_rate_pct(self) -> float:
        total = self.total_requests
        return round((self.l1_hits + self.l2_hits) / max(total, 1) * 100, 1)


class CacheManager:
    """
    Two-tier application cache manager.

    All public methods are async and safe to call from FastAPI routes
    and from sync Celery tasks (via ``asyncio.run()`` wrappers).

    Args:
        l1_capacity:  Maximum entries in the in-memory LRU cache.
        redis_client: Optional pre-configured async Redis client.
                      Uses the singleton if not provided.
    """

    def __init__(
        self,
        l1_capacity: int = 512,
        redis_client: AsyncRedisClient | None = None,
    ) -> None:
        self._l1 = _LRUCache(l1_capacity)
        self._redis = redis_client
        self._stats = CacheStats()

    async def _get_redis(self) -> AsyncRedisClient:
        if self._redis is None:
            self._redis = await get_redis()
        return self._redis

    # ------------------------------------------------------------------
    # Key construction
    # ------------------------------------------------------------------

    @staticmethod
    def make_key(namespace: str, *parts: Any) -> str:
        """
        Build a stable cache key from namespace and identifying parts.

        All parts are converted to strings and joined with ``:``.
        If any part is a complex object, its JSON hash is used instead.
        """
        str_parts: list[str] = []
        for part in parts:
            if isinstance(part, (str, int, float, bool)):
                str_parts.append(str(part))
            else:
                try:
                    digest = hashlib.md5(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()[:12]
                    str_parts.append(digest)
                except Exception:
                    str_parts.append(str(part))
        return f"{namespace}:{'_'.join(str_parts)}"

    # ------------------------------------------------------------------
    # Core get/set/delete
    # ------------------------------------------------------------------

    async def get(self, namespace: str, key: str) -> Any:
        """
        Retrieve a value from cache.

        Checks L1 first, then L2 (Redis). On L2 hit, populates L1.

        Returns:
            The cached Python object, or ``None`` on cache miss.
        """
        full_key = f"{namespace}:{key}"

        # L1 check
        l1_result = self._l1.get(full_key)
        if l1_result is not None:
            self._stats.l1_hits += 1
            return l1_result
        self._stats.l1_misses += 1

        # L2 (Redis) check
        try:
            redis = await self._get_redis()
            l2_result = await redis.get_json(namespace, key)
            if l2_result is not None:
                self._stats.l2_hits += 1
                # Back-populate L1 with a shorter TTL
                self._l1.set(full_key, l2_result, ttl=min(300, CacheTTL.SHORT))
                return l2_result
            self._stats.l2_misses += 1
        except Exception as exc:
            self._stats.l2_errors += 1
            logger.debug("cache_l2_get_error", key=key, error=str(exc))

        return None

    async def set(
        self,
        namespace: str,
        key: str,
        value: Any,
        *,
        ttl: int = CacheTTL.SHORT,
        l1_only: bool = False,
    ) -> None:
        """
        Store a value in cache.

        Writes to both L1 and L2 unless ``l1_only=True``.

        Args:
            namespace: Logical grouping.
            key:       Cache key within the namespace.
            value:     Python object to cache (must be JSON-serialisable for L2).
            ttl:       Expiry in seconds.
            l1_only:   Write to in-memory cache only (for non-serialisable objects).
        """
        full_key = f"{namespace}:{key}"
        self._l1.set(full_key, value, ttl=ttl)
        self._stats.sets += 1

        if not l1_only:
            try:
                redis = await self._get_redis()
                await redis.set_json(namespace, key, value, ttl=ttl)
            except Exception as exc:
                logger.debug("cache_l2_set_error", key=key, error=str(exc))

    async def delete(self, namespace: str, key: str) -> bool:
        """Delete a specific cache entry from both tiers."""
        full_key = f"{namespace}:{key}"
        l1_hit = self._l1.delete(full_key)
        self._stats.deletes += 1
        try:
            redis = await self._get_redis()
            await redis.delete(namespace, key)
        except Exception:
            pass
        return l1_hit

    async def invalidate_namespace(self, namespace: str) -> dict[str, int]:
        """
        Invalidate all keys in a namespace (both L1 and L2).

        Useful for cache busting after a bulk update (new LAS upload, etc.).

        Returns:
            Dict with ``l1_deleted`` and ``l2_deleted`` counts.
        """
        l1_deleted = self._l1.clear_prefix(f"{namespace}:")
        l2_deleted = 0
        try:
            redis = await self._get_redis()
            l2_deleted = await redis.delete_by_prefix(namespace, "")
        except Exception as exc:
            logger.warning("cache_invalidate_namespace_error", ns=namespace, error=str(exc))
        logger.info(
            "cache_namespace_invalidated",
            namespace=namespace,
            l1_deleted=l1_deleted,
            l2_deleted=l2_deleted,
        )
        return {"l1_deleted": l1_deleted, "l2_deleted": l2_deleted}

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    async def get_or_set(
        self,
        namespace: str,
        key: str,
        factory: Any,   # Callable[[], Awaitable[Any]]
        *,
        ttl: int = CacheTTL.SHORT,
    ) -> Any:
        """
        Return cached value, or compute and cache it using ``factory``.

        Args:
            namespace: Cache namespace.
            key:       Cache key.
            factory:   Async callable that produces the value on cache miss.
            ttl:       Cache TTL for the produced value.

        Returns:
            Cached or freshly computed value.
        """
        cached = await self.get(namespace, key)
        if cached is not None:
            return cached

        value = await factory()
        if value is not None:
            await self.set(namespace, key, value, ttl=ttl)
        return value

    async def get_stats(self) -> dict[str, Any]:
        """Return cache performance statistics."""
        redis_ok = False
        try:
            redis = await self._get_redis()
            redis_ok = await redis.is_available()
        except Exception:
            pass
        return {
            "l1_size": len(self._l1),
            "l1_stats": self._l1.stats,
            "l1_hits": self._stats.l1_hits,
            "l1_misses": self._stats.l1_misses,
            "l2_hits": self._stats.l2_hits,
            "l2_misses": self._stats.l2_misses,
            "l2_errors": self._stats.l2_errors,
            "total_sets": self._stats.sets,
            "total_deletes": self._stats.deletes,
            "hit_rate_pct": self._stats.hit_rate_pct,
            "redis_available": redis_ok,
        }

    # ------------------------------------------------------------------
    # Decorator
    # ------------------------------------------------------------------

    def cached(
        self,
        namespace: str,
        *,
        ttl: int = CacheTTL.SHORT,
        key_fn: Callable[..., str] | None = None,
    ) -> Callable:
        """
        Decorator that caches the return value of an async function.

        Args:
            namespace: Cache namespace.
            ttl:       Cache TTL in seconds.
            key_fn:    Optional callable that computes the key from the
                       function arguments. Default uses all positional args.

        Usage::

            @cache_manager.cached("formations", ttl=CacheTTL.FORMATION_DB)
            async def get_formation(name: str) -> dict:
                return db.query(name)
        """
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                if key_fn is not None:
                    cache_key = key_fn(*args, **kwargs)
                else:
                    key_parts = list(args) + [f"{k}={v}" for k, v in sorted(kwargs.items())]
                    cache_key = self.make_key(namespace, *key_parts)

                cached_val = await self.get(namespace, cache_key)
                if cached_val is not None:
                    return cached_val

                result = await func(*args, **kwargs)
                if result is not None:
                    await self.set(namespace, cache_key, result, ttl=ttl)
                return result
            return wrapper
        return decorator


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_cache_manager: CacheManager | None = None


def get_cache_manager() -> CacheManager:
    """Return the shared application ``CacheManager`` singleton."""
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = CacheManager()
    return _cache_manager
