import json
import threading
import time
from typing import Any, Dict, List, Optional

import certifi
import redis as sync_redis
import redis.asyncio as aioredis
from redis.exceptions import ConnectionError, RedisError, TimeoutError

from app.core.config import settings
from app.core.logging import logger


def build_redis_pool_kwargs(url: str) -> Dict[str, Any]:
    """Builds shared Redis connection pool configuration with Upstash TLS support."""
    is_ssl = settings.REDIS_SSL or url.startswith("rediss://")
    pool_kwargs: Dict[str, Any] = {
        "max_connections": settings.REDIS_MAX_CONNECTIONS,
        "socket_timeout": settings.REDIS_TIMEOUT_SECONDS,
        "socket_connect_timeout": settings.REDIS_TIMEOUT_SECONDS,
        "retry_on_timeout": True,
        "health_check_interval": 30,
        "decode_responses": True,
    }
    if is_ssl:
        pool_kwargs["ssl_ca_certs"] = certifi.where()
    return pool_kwargs


class _InMemoryTTLStore:
    """Thread-safe fallback store for offline dev/unit tests when REDIS_REQUIRED=false."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kv: Dict[str, tuple[str, float]] = {}
        self._lists: Dict[str, List[str]] = {}

    def _purge_expired(self, key: str) -> None:
        item = self._kv.get(key)
        if item and item[1] < time.monotonic():
            del self._kv[key]

    def set_nx(self, key: str, value: str, ttl_seconds: int) -> bool:
        with self._lock:
            self._purge_expired(key)
            if key in self._kv:
                return False
            self._kv[key] = (value, time.monotonic() + ttl_seconds)
            return True

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            self._purge_expired(key)
            item = self._kv.get(key)
            return item[0] if item else None

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        with self._lock:
            self._kv[key] = (value, time.monotonic() + ttl_seconds)

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._kv.pop(key, None) is not None

    def lpush_trimmed(self, key: str, value: str, max_len: int) -> None:
        with self._lock:
            bucket = self._lists.setdefault(key, [])
            bucket.insert(0, value)
            del bucket[max_len:]

    def lrange(self, key: str, limit: int) -> List[str]:
        with self._lock:
            return list(self._lists.get(key, [])[:limit])


_memory_fallback = _InMemoryTTLStore()


class RedisService:
    """
    Production-grade Async Redis Client Manager.
    Supports Upstash Cloud Redis over TLS/SSL (rediss://) and graceful local fallbacks.
    """

    def __init__(self) -> None:
        self.client: Optional[aioredis.Redis] = None
        self._pool: Optional[aioredis.ConnectionPool] = None
        self.is_connected: bool = False

    async def connect(self) -> bool:
        """Initializes connection pool and verifies connection via ping."""
        try:
            display_url = settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL
            logger.info(f"Connecting to Redis at {display_url}...")

            pool_kwargs = build_redis_pool_kwargs(settings.REDIS_URL)
            self._pool = aioredis.ConnectionPool.from_url(settings.REDIS_URL, **pool_kwargs)
            self.client = aioredis.Redis(connection_pool=self._pool)

            start = time.perf_counter()
            await self.client.ping()
            latency = (time.perf_counter() - start) * 1000

            self.is_connected = True
            logger.info(f"Redis connection established successfully (latency: {latency:.2f}ms).")
            return True

        except (ConnectionError, TimeoutError, RedisError) as e:
            self.is_connected = False
            logger.warning(f"Could not connect to Redis: {e}")
            if settings.REDIS_REQUIRED:
                raise e
            return False
        except Exception as e:
            self.is_connected = False
            logger.error(f"Unexpected error initializing Redis: {e}")
            if settings.REDIS_REQUIRED:
                raise e
            return False

    async def disconnect(self) -> None:
        """Gracefully closes the connection pool."""
        if self.client:
            logger.info("Closing Redis connection pool...")
            await self.client.aclose()
            self.is_connected = False
            logger.info("Redis connection closed.")

    async def ping(self) -> bool:
        """Verifies if Redis connection is active."""
        if not self.client or not self.is_connected:
            return False
        try:
            return bool(await self.client.ping())
        except Exception as e:
            logger.warning(f"Redis ping failed: {e}")
            self.is_connected = False
            return False

    async def get(self, key: str) -> Optional[str]:
        """Retrieve value from cache."""
        if not self.client or not self.is_connected:
            return None
        try:
            return await self.client.get(key)
        except RedisError as e:
            logger.error(f"Redis get failed for key '{key}': {e}")
            return None

    async def set(self, key: str, value: Any, expire_seconds: Optional[int] = None) -> bool:
        """Set value in cache with optional TTL."""
        if not self.client or not self.is_connected:
            return False
        try:
            return bool(await self.client.set(name=key, value=value, ex=expire_seconds))
        except RedisError as e:
            logger.error(f"Redis set failed for key '{key}': {e}")
            return False

    async def delete(self, key: str) -> bool:
        """Delete key from cache (and fallback store if active)."""
        removed_fallback = _memory_fallback.delete(key)
        if not self.client or not self.is_connected:
            return removed_fallback
        try:
            return bool(await self.client.delete(key)) or removed_fallback
        except RedisError as e:
            logger.error(f"Redis delete failed for key '{key}': {e}")
            return removed_fallback

    async def get_json(self, key: str) -> Optional[Any]:
        """Retrieves and JSON-decodes a cached value."""
        raw = await self.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError) as exc:
            logger.warning(f"Invalid JSON cached at key '{key}': {exc}")
            return None

    async def set_json(self, key: str, payload: Any, expire_seconds: Optional[int] = None) -> bool:
        """Serializes payload to JSON and stores it in Redis."""
        return await self.set(key=key, value=json.dumps(payload, default=str), expire_seconds=expire_seconds)

    async def claim_idempotency_key(self, key: str, value: str, expire_seconds: int) -> bool:
        """
        Atomically claims an idempotency key (`SET NX EX`).
        Returns True if newly claimed, False if already processed (duplicate).
        Raises RedisError if Redis is required and unreachable.
        """
        if self.client and self.is_connected:
            try:
                claimed = await self.client.set(name=key, value=value, ex=expire_seconds, nx=True)
                return bool(claimed)
            except RedisError as exc:
                logger.error(f"Redis idempotency claim failed for '{key}': {exc}")
                if settings.REDIS_REQUIRED:
                    raise
        elif settings.REDIS_REQUIRED:
            raise ConnectionError("Redis is required for distributed idempotency but is disconnected.")

        logger.warning(f"Redis disconnected; using in-memory idempotency fallback for '{key}'.")
        return _memory_fallback.set_nx(key, value, expire_seconds)

    async def push_dlq_entry(self, entry: Dict[str, Any]) -> bool:
        """Appends a dead-lettered payload to a bounded Redis list."""
        serialized = json.dumps(entry, default=str)
        if self.client and self.is_connected:
            try:
                async with self.client.pipeline(transaction=True) as pipe:
                    pipe.lpush(settings.DLQ_REDIS_KEY, serialized)
                    pipe.ltrim(settings.DLQ_REDIS_KEY, 0, settings.DLQ_MAX_ENTRIES - 1)
                    await pipe.execute()
                return True
            except RedisError as exc:
                logger.error(f"Failed writing DLQ entry to Redis: {exc}")

        _memory_fallback.lpush_trimmed(settings.DLQ_REDIS_KEY, serialized, settings.DLQ_MAX_ENTRIES)
        return False

    async def list_dlq_entries(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Reads recent Dead Letter Queue entries from Redis (or fallback)."""
        safe_limit = max(1, min(limit, settings.DLQ_MAX_ENTRIES))
        raw_items: List[str] = []

        if self.client and self.is_connected:
            try:
                raw_items = await self.client.lrange(settings.DLQ_REDIS_KEY, 0, safe_limit - 1)
            except RedisError as exc:
                logger.error(f"Failed reading DLQ entries from Redis: {exc}")
                raw_items = _memory_fallback.lrange(settings.DLQ_REDIS_KEY, safe_limit)
        else:
            raw_items = _memory_fallback.lrange(settings.DLQ_REDIS_KEY, safe_limit)

        parsed: List[Dict[str, Any]] = []
        for item in raw_items:
            try:
                parsed.append(json.loads(item))
            except (TypeError, ValueError):
                continue
        return parsed

    async def get_health(self) -> dict:
        """Returns structured health and latency metrics for Redis."""
        if not self.client:
            return {
                "status": "disconnected",
                "configured": bool(settings.REDIS_URL),
                "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                "latency_ms": None,
                "error": "Client not initialized",
            }

        try:
            start = time.perf_counter()
            await self.client.ping()
            latency = (time.perf_counter() - start) * 1000
            self.is_connected = True
            return {
                "status": "healthy",
                "configured": True,
                "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                "latency_ms": round(latency, 2),
                "error": None,
            }
        except (ConnectionError, TimeoutError):
            logger.info("Redis connection timed out or closed; attempting re-connect...")
            try:
                await self.connect()
                start = time.perf_counter()
                await self.client.ping()
                latency = (time.perf_counter() - start) * 1000
                self.is_connected = True
                return {
                    "status": "healthy",
                    "configured": True,
                    "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                    "latency_ms": round(latency, 2),
                    "error": None,
                }
            except Exception as retry_err:
                self.is_connected = False
                return {
                    "status": "unhealthy",
                    "configured": True,
                    "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                    "latency_ms": None,
                    "error": str(retry_err),
                }
        except Exception as e:
            self.is_connected = False
            return {
                "status": "unhealthy",
                "configured": True,
                "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                "latency_ms": None,
                "error": str(e),
            }


class SyncRedisService:
    """
    Synchronous Redis client dedicated to Celery workers so task execution never touches
    FastAPI's asyncio connection pool across event loops.
    """

    def __init__(self) -> None:
        self._client: Optional[sync_redis.Redis] = None
        self._lock = threading.Lock()

    def _get_client(self) -> Optional[sync_redis.Redis]:
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                try:
                    kwargs = build_redis_pool_kwargs(settings.REDIS_URL)
                    kwargs.pop("max_connections", None)
                    client = sync_redis.Redis.from_url(settings.REDIS_URL, **kwargs)
                    client.ping()
                    self._client = client
                except Exception as exc:
                    logger.warning(f"Sync Redis client unavailable: {exc}")
                    return None
        return self._client

    def claim_idempotency_key(self, key: str, value: str, expire_seconds: int) -> bool:
        client = self._get_client()
        if client is not None:
            try:
                return bool(client.set(name=key, value=value, ex=expire_seconds, nx=True))
            except RedisError as exc:
                logger.error(f"Sync Redis idempotency claim failed for '{key}': {exc}")
                if settings.REDIS_REQUIRED:
                    raise
        elif settings.REDIS_REQUIRED:
            raise ConnectionError("Sync Redis unavailable when REDIS_REQUIRED=true.")

        return _memory_fallback.set_nx(key, value, expire_seconds)

    def get_json(self, key: str) -> Optional[Any]:
        client = self._get_client()
        raw: Optional[str] = None
        if client is not None:
            try:
                raw = client.get(key)
            except RedisError as exc:
                logger.warning(f"Sync Redis get_json failed for '{key}': {exc}")
        if raw is None:
            raw = _memory_fallback.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return None

    def set_json(self, key: str, payload: Any, expire_seconds: int) -> bool:
        serialized = json.dumps(payload, default=str)
        client = self._get_client()
        if client is not None:
            try:
                return bool(client.set(name=key, value=serialized, ex=expire_seconds))
            except RedisError as exc:
                logger.warning(f"Sync Redis set_json failed for '{key}': {exc}")
        _memory_fallback.set(key, serialized, expire_seconds)
        return False

    def push_dlq_entry(self, entry: Dict[str, Any]) -> bool:
        serialized = json.dumps(entry, default=str)
        client = self._get_client()
        if client is not None:
            try:
                with client.pipeline(transaction=True) as pipe:
                    pipe.lpush(settings.DLQ_REDIS_KEY, serialized)
                    pipe.ltrim(settings.DLQ_REDIS_KEY, 0, settings.DLQ_MAX_ENTRIES - 1)
                    pipe.execute()
                return True
            except RedisError as exc:
                logger.error(f"Sync Redis DLQ write failed: {exc}")
        _memory_fallback.lpush_trimmed(settings.DLQ_REDIS_KEY, serialized, settings.DLQ_MAX_ENTRIES)
        return False


# Global singleton instances
redis_service = RedisService()
sync_redis_service = SyncRedisService()
