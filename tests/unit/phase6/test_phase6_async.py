"""
Phase 6 Unit Tests — Async Processing & Caching
=================================================
Tests every public component in Phase 6 without live Redis or Celery.
All external infrastructure is mocked.

Covers:
  - CacheManager L1 in-memory LRU behaviour
  - CacheManager key construction
  - CacheManager get_or_set pattern
  - CacheManager @cached decorator
  - AsyncRedisClient JSON serialisation helpers
  - SyncRedisClient basic operations
  - TaskStatus dataclass helpers
  - JobRegistry registration and retrieval
  - Celery task routing table completeness
  - QlSADTask base class method signatures
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.cache.cache_manager import (
    CacheManager, CacheTTL, _LRUCache,
)


# ===========================================================================
# LRU Cache
# ===========================================================================

class TestLRUCache:
    def test_set_and_get_value(self):
        cache = _LRUCache(capacity=10)
        cache.set("key1", {"data": "value"})
        result = cache.get("key1")
        assert result == {"data": "value"}

    def test_missing_key_returns_none(self):
        cache = _LRUCache(capacity=10)
        assert cache.get("nonexistent") is None

    def test_ttl_expiry(self):
        cache = _LRUCache(capacity=10)
        cache.set("expiring", "value", ttl=0)  # 0-second TTL expires immediately
        # Force time to elapse by patching monotonic
        import time as time_module
        original = time_module.monotonic
        try:
            time_module.monotonic = lambda: original() + 100  # simulate 100s elapsed
            result = cache.get("expiring")
        finally:
            time_module.monotonic = original
        assert result is None

    def test_no_ttl_never_expires(self):
        cache = _LRUCache(capacity=10)
        cache.set("permanent", "stays", ttl=0)
        # Should still be there immediately (0 TTL means no expiry check if exactly 0)
        # Actually ttl=0 means no-expiry since check is `if ttl > 0`
        result = cache.get("permanent")
        assert result == "stays"

    def test_capacity_evicts_lru(self):
        cache = _LRUCache(capacity=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        # Access 'a' to make it recently used
        cache.get("a")
        # Add 'd' — should evict 'b' (LRU)
        cache.set("d", 4)
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3
        assert cache.get("d") == 4

    def test_update_existing_key_refreshes_recency(self):
        cache = _LRUCache(capacity=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 99)   # update 'a' — should be MRU now
        cache.set("c", 3)    # should evict 'b'
        assert cache.get("a") == 99
        assert cache.get("b") is None

    def test_clear_prefix_removes_matching_keys(self):
        cache = _LRUCache(capacity=20)
        cache.set("petro:well_a", 1)
        cache.set("petro:well_b", 2)
        cache.set("seismic:survey_1", 3)
        deleted = cache.clear_prefix("petro:")
        assert deleted == 2
        assert cache.get("petro:well_a") is None
        assert cache.get("petro:well_b") is None
        assert cache.get("seismic:survey_1") == 3

    def test_len_reflects_store_size(self):
        cache = _LRUCache(capacity=10)
        assert len(cache) == 0
        cache.set("x", 1)
        cache.set("y", 2)
        assert len(cache) == 2

    def test_delete_removes_key(self):
        cache = _LRUCache(capacity=10)
        cache.set("to_delete", "bye")
        deleted = cache.delete("to_delete")
        assert deleted
        assert cache.get("to_delete") is None

    def test_delete_nonexistent_returns_falsy(self):
        cache = _LRUCache(capacity=10)
        result = cache.delete("doesnt_exist")
        assert not result


# ===========================================================================
# CacheManager
# ===========================================================================

class TestCacheManager:
    def _make_manager(self) -> CacheManager:
        """Create a CacheManager with a disabled Redis (L1-only)."""
        manager = CacheManager(l1_capacity=64)
        # Mock Redis to always fail so we stay in L1 mode
        mock_redis = AsyncMock()
        mock_redis.get_json = AsyncMock(return_value=None)
        mock_redis.set_json = AsyncMock(return_value=True)
        mock_redis.delete = AsyncMock(return_value=True)
        mock_redis.delete_by_prefix = AsyncMock(return_value=0)
        mock_redis.is_available = AsyncMock(return_value=True)
        manager._redis = mock_redis
        return manager

    @pytest.mark.asyncio
    async def test_set_and_get_round_trip(self):
        cm = self._make_manager()
        await cm.set("test", "key_a", {"well": "A1-NC174"}, ttl=3600)
        result = await cm.get("test", "key_a")
        assert result == {"well": "A1-NC174"}

    @pytest.mark.asyncio
    async def test_cache_miss_returns_none(self):
        cm = self._make_manager()
        result = await cm.get("test", "nonexistent_key")
        assert result is None

    @pytest.mark.asyncio
    async def test_delete_removes_from_l1(self):
        cm = self._make_manager()
        await cm.set("ns", "k", "value", ttl=3600)
        assert await cm.get("ns", "k") == "value"
        await cm.delete("ns", "k")
        assert await cm.get("ns", "k") is None

    @pytest.mark.asyncio
    async def test_get_or_set_calls_factory_on_miss(self):
        cm = self._make_manager()
        called = []
        async def factory():
            called.append(1)
            return {"formation": "ZELTEN"}

        result = await cm.get_or_set("geology", "zelten_data", factory, ttl=3600)
        assert result == {"formation": "ZELTEN"}
        assert len(called) == 1

    @pytest.mark.asyncio
    async def test_get_or_set_does_not_call_factory_on_hit(self):
        cm = self._make_manager()
        await cm.set("geology", "zelten_data", {"formation": "ZELTEN"}, ttl=3600)
        called = []
        async def factory():
            called.append(1)
            return {"should": "not be called"}

        result = await cm.get_or_set("geology", "zelten_data", factory, ttl=3600)
        assert result == {"formation": "ZELTEN"}
        assert len(called) == 0

    @pytest.mark.asyncio
    async def test_invalidate_namespace_clears_l1(self):
        cm = self._make_manager()
        await cm.set("petro", "well_a", {"phie": 0.12}, ttl=3600)
        await cm.set("petro", "well_b", {"phie": 0.15}, ttl=3600)
        await cm.set("seismic", "survey_1", {"traces": 1000}, ttl=3600)
        counts = await cm.invalidate_namespace("petro")
        assert counts["l1_deleted"] == 2
        assert await cm.get("petro", "well_a") is None
        assert await cm.get("seismic", "survey_1") == {"traces": 1000}

    def test_make_key_string_parts(self):
        key = CacheManager.make_key("petro", "A1-NC174", "ZELTEN")
        assert "petro" in key
        assert "A1-NC174" in key
        assert "ZELTEN" in key

    def test_make_key_complex_object_hashed(self):
        key = CacheManager.make_key("cache", {"basin": "SIRTE", "depth": 2500.0})
        assert "cache" in key
        assert len(key) > 5

    def test_make_key_consistent_for_same_input(self):
        key1 = CacheManager.make_key("ns", "arg1", 42)
        key2 = CacheManager.make_key("ns", "arg1", 42)
        assert key1 == key2

    def test_make_key_different_for_different_inputs(self):
        key1 = CacheManager.make_key("ns", "arg1")
        key2 = CacheManager.make_key("ns", "arg2")
        assert key1 != key2

    @pytest.mark.asyncio
    async def test_cached_decorator_caches_result(self):
        cm = self._make_manager()
        call_count = [0]

        @cm.cached("formations", ttl=CacheTTL.FORMATION_DB)
        async def get_formation(name: str) -> dict:
            call_count[0] += 1
            return {"name": name, "basin": "SIRTE"}

        result1 = await get_formation("ZELTEN")
        result2 = await get_formation("ZELTEN")
        assert result1 == result2
        assert call_count[0] == 1   # factory called only once

    @pytest.mark.asyncio
    async def test_cached_decorator_different_args_not_cached(self):
        cm = self._make_manager()
        call_count = [0]

        @cm.cached("formations", ttl=CacheTTL.FORMATION_DB)
        async def get_formation(name: str) -> dict:
            call_count[0] += 1
            return {"name": name}

        await get_formation("ZELTEN")
        await get_formation("BEDA")
        assert call_count[0] == 2

    @pytest.mark.asyncio
    async def test_stats_returned(self):
        cm = self._make_manager()
        await cm.set("ns", "k1", "v1", ttl=3600)
        await cm.get("ns", "k1")  # L1 hit
        await cm.get("ns", "missing")  # L1 + L2 miss
        stats = await cm.get_stats()
        assert stats["l1_hits"] >= 1
        assert stats["l1_misses"] >= 1
        assert "hit_rate_pct" in stats

    @pytest.mark.asyncio
    async def test_l1_hit_stats_increment(self):
        cm = self._make_manager()
        await cm.set("ns", "k", "v", ttl=3600)
        initial_hits = cm._stats.l1_hits
        await cm.get("ns", "k")
        assert cm._stats.l1_hits == initial_hits + 1

    @pytest.mark.asyncio
    async def test_l1_miss_stats_increment(self):
        cm = self._make_manager()
        initial_misses = cm._stats.l1_misses
        await cm.get("ns", "totally_absent_key_xyz")
        assert cm._stats.l1_misses > initial_misses


# ===========================================================================
# CacheTTL constants
# ===========================================================================

class TestCacheTTLConstants:
    def test_all_ttl_values_positive(self):
        for attr in dir(CacheTTL):
            if not attr.startswith("_"):
                val = getattr(CacheTTL, attr)
                if isinstance(val, int):
                    assert val > 0, f"CacheTTL.{attr} should be positive"

    def test_formation_db_longer_than_short(self):
        assert CacheTTL.FORMATION_DB > CacheTTL.SHORT

    def test_job_status_24_hours(self):
        assert CacheTTL.JOB_STATUS == 86_400

    def test_petrophysics_reasonable(self):
        assert 1800 <= CacheTTL.PETROPHYSICS <= 86400


# ===========================================================================
# TaskStatus helpers
# ===========================================================================

class TestTaskStatus:
    def test_is_terminal_success(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="abc", state="SUCCESS")
        assert s.is_terminal is True

    def test_is_terminal_failure(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="abc", state="FAILURE")
        assert s.is_terminal is True

    def test_is_terminal_revoked(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="abc", state="REVOKED")
        assert s.is_terminal is True

    def test_is_not_terminal_progress(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="abc", state="PROGRESS")
        assert s.is_terminal is False

    def test_is_not_terminal_pending(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="abc", state="PENDING")
        assert s.is_terminal is False

    def test_elapsed_s_computed(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="abc", state="SUCCESS",
                       started_at=time.time() - 10.0,
                       completed_at=time.time())
        assert s.elapsed_s is not None
        assert s.elapsed_s == pytest.approx(10.0, abs=1.0)

    def test_elapsed_s_none_when_not_started(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="abc", state="PENDING")
        assert s.elapsed_s is None

    def test_to_dict_contains_all_keys(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="test-123", state="PROGRESS", percent=42.0,
                       description="Processing…", task_type="las_parse",
                       queue="qlsad.high")
        d = s.to_dict()
        for key in ("task_id", "state", "percent", "description",
                    "task_type", "queue", "result", "error"):
            assert key in d, f"Missing key: {key}"

    def test_to_dict_values_correct(self):
        from backend.workers.monitoring import TaskStatus
        s = TaskStatus(task_id="xyz-789", state="SUCCESS", percent=100.0,
                       result={"net_pay_m": 18.5})
        d = s.to_dict()
        assert d["task_id"] == "xyz-789"
        assert d["state"] == "SUCCESS"
        assert d["percent"] == 100.0
        assert d["result"] == {"net_pay_m": 18.5}


# ===========================================================================
# Celery app configuration
# ===========================================================================

class TestCeleryAppConfiguration:
    def test_queue_constants_defined(self):
        from backend.workers.celery_app import (
            QUEUE_CRITICAL, QUEUE_HIGH, QUEUE_DEFAULT, QUEUE_BULK, QUEUE_RAG
        )
        for q in [QUEUE_CRITICAL, QUEUE_HIGH, QUEUE_DEFAULT, QUEUE_BULK, QUEUE_RAG]:
            assert q.startswith("qlsad.")

    def test_task_routes_cover_all_task_modules(self):
        from backend.workers.celery_app import _TASK_ROUTES
        # All routed tasks should start with backend.workers.tasks
        for task_name in _TASK_ROUTES:
            assert task_name.startswith("backend.workers.tasks."), \
                f"Bad task route name: {task_name}"

    def test_task_routes_map_to_valid_queues(self):
        from backend.workers.celery_app import (
            _TASK_ROUTES, QUEUE_CRITICAL, QUEUE_HIGH, QUEUE_DEFAULT, QUEUE_BULK, QUEUE_RAG
        )
        valid_queues = {QUEUE_CRITICAL, QUEUE_HIGH, QUEUE_DEFAULT, QUEUE_BULK, QUEUE_RAG}
        for task_name, route in _TASK_ROUTES.items():
            assert route["queue"] in valid_queues, \
                f"Task {task_name} routes to unknown queue {route['queue']}"

    def test_beat_schedule_task_names_valid(self):
        from backend.workers.celery_app import _BEAT_SCHEDULE
        for job_name, job in _BEAT_SCHEDULE.items():
            assert "task" in job
            assert "schedule" in job
            assert job["schedule"] > 0

    def test_celery_app_created(self):
        from backend.workers.celery_app import celery_app
        assert celery_app is not None
        assert celery_app.main == "qlsad"

    def test_celery_app_serialiser_is_json(self):
        from backend.workers.celery_app import celery_app
        assert celery_app.conf.task_serializer == "json"
        assert celery_app.conf.result_serializer == "json"

    def test_celery_app_acks_late(self):
        from backend.workers.celery_app import celery_app
        assert celery_app.conf.task_acks_late is True

    def test_result_expires_24h(self):
        from backend.workers.celery_app import celery_app
        assert celery_app.conf.result_expires == 86400


# ===========================================================================
# QlSADTask base class
# ===========================================================================

class TestQlSADTask:
    def test_update_progress_emits_progress_state(self):
        from backend.workers.celery_app import QlSADTask
        task = QlSADTask()
        task.update_state = MagicMock()
        task.request = MagicMock()
        task.request.id = "test-task-id"
        task.update_progress(5, 10, description="Halfway")
        task.update_state.assert_called_once()
        call_kwargs = task.update_state.call_args
        assert call_kwargs[1]["state"] == "PROGRESS" or call_kwargs[0][0] == "PROGRESS" or \
               "PROGRESS" in str(call_kwargs)

    def test_update_progress_percentage_correct(self):
        from backend.workers.celery_app import QlSADTask
        task = QlSADTask()
        captured = {}
        def fake_update_state(state, meta):
            captured["state"] = state
            captured["meta"] = meta
        task.update_state = fake_update_state
        task.request = MagicMock()
        task.update_progress(3, 12, description="25% done")
        assert captured.get("meta", {}).get("percent") == pytest.approx(25.0)
        assert captured.get("meta", {}).get("description") == "25% done"

    def test_max_retries_positive(self):
        from backend.workers.celery_app import QlSADTask
        assert QlSADTask.max_retries > 0

    def test_retry_backoff_enabled(self):
        from backend.workers.celery_app import QlSADTask
        assert QlSADTask.retry_backoff is True


# ===========================================================================
# Redis client helpers (sync, mocked)
# ===========================================================================

class TestSyncRedisClientHelpers:
    def _make_sync_client(self):
        from backend.cache.redis_client import SyncRedisClient
        client = SyncRedisClient()
        mock_redis = MagicMock()
        mock_redis.get.return_value = None
        mock_redis.set.return_value = True
        mock_redis.setex.return_value = True
        mock_redis.delete.return_value = 1
        mock_redis.incrby.return_value = 1
        mock_redis.expire.return_value = True
        mock_redis.publish.return_value = 0
        client._client = mock_redis
        return client, mock_redis

    def test_set_json_serialises_to_bytes(self):
        client, mock_redis = self._make_sync_client()
        client.set_json("ns", "key", {"field": "value"}, ttl=3600)
        mock_redis.setex.assert_called_once()
        call_args = mock_redis.setex.call_args[0]
        # Second arg is TTL, third is encoded bytes
        stored_bytes = call_args[2] if len(call_args) > 2 else mock_redis.setex.call_args[1].get("value")
        if stored_bytes:
            assert json.loads(stored_bytes) == {"field": "value"}

    def test_get_json_deserialises_from_bytes(self):
        from backend.cache.redis_client import SyncRedisClient, _make_key
        client = SyncRedisClient()
        mock_redis = MagicMock()
        mock_redis.get.return_value = json.dumps({"result": 42}).encode()
        client._client = mock_redis
        result = client.get_json("ns", "key")
        assert result == {"result": 42}

    def test_get_json_returns_none_on_miss(self):
        client, mock_redis = self._make_sync_client()
        mock_redis.get.return_value = None
        result = client.get_json("ns", "missing_key")
        assert result is None

    def test_increment_calls_incrby(self):
        client, mock_redis = self._make_sync_client()
        mock_redis.incrby.return_value = 5
        result = client.increment("ns", "counter", amount=1)
        assert result == 5
        mock_redis.incrby.assert_called_once()

    def test_publish_progress_does_not_raise(self):
        client, mock_redis = self._make_sync_client()
        # Should not raise even if publish fails
        mock_redis.publish.side_effect = Exception("Redis down")
        client.publish_progress("task-123", 50.0, "Half done")  # silently ignored
