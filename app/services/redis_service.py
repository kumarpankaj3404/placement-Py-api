import time
from typing import Optional, Any
import certifi
import redis.asyncio as aioredis
from redis.exceptions import RedisError, ConnectionError, TimeoutError

from app.core.config import settings
from app.core.logging import logger


class RedisService:
    """
    Production-grade Redis Client Manager.
    Supports both local Redis (redis://) and Upstash Redis over TLS/SSL (rediss://).
    """

    def __init__(self) -> None:
        self.client: Optional[aioredis.Redis] = None
        self._pool: Optional[aioredis.ConnectionPool] = None
        self.is_connected: bool = False

    async def connect(self) -> bool:
        """
        Initializes connection pool and verifies connection via ping.
        """
        try:
            display_url = settings.REDIS_URL.split('@')[-1] if '@' in settings.REDIS_URL else settings.REDIS_URL
            logger.info(f"Connecting to Redis at {display_url}...")

            is_ssl = settings.REDIS_SSL or settings.REDIS_URL.startswith("rediss://")

            pool_kwargs: dict[str, Any] = {
                "max_connections": settings.REDIS_MAX_CONNECTIONS,
                "socket_timeout": settings.REDIS_TIMEOUT_SECONDS,
                "socket_connect_timeout": settings.REDIS_TIMEOUT_SECONDS,
                "retry_on_timeout": True,
                "health_check_interval": 30,
                "decode_responses": True,
            }

            # For TLS/SSL (e.g. Upstash rediss://), inject trusted CA certs without passing invalid 'ssl' kwarg
            if is_ssl:
                pool_kwargs["ssl_ca_certs"] = certifi.where()

            self._pool = aioredis.ConnectionPool.from_url(
                settings.REDIS_URL,
                **pool_kwargs,
            )
            self.client = aioredis.Redis(connection_pool=self._pool)

            # Test connection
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
        """
        Gracefully closes the connection pool.
        """
        if self.client:
            logger.info("Closing Redis connection pool...")
            await self.client.aclose()
            self.is_connected = False
            logger.info("Redis connection closed.")

    async def ping(self) -> bool:
        """
        Verifies if Redis connection is active.
        """
        if not self.client or not self.is_connected:
            return False
        try:
            return await self.client.ping()
        except Exception as e:
            logger.warning(f"Redis ping failed: {e}")
            self.is_connected = False
            return False

    async def get(self, key: str) -> Optional[str]:
        """
        Retrieve value from cache.
        """
        if not self.client or not self.is_connected:
            return None
        try:
            return await self.client.get(key)
        except RedisError as e:
            logger.error(f"Redis get failed for key '{key}': {e}")
            return None

    async def set(self, key: str, value: Any, expire_seconds: Optional[int] = None) -> bool:
        """
        Set value in cache with optional TTL.
        """
        if not self.client or not self.is_connected:
            return False
        try:
            return bool(await self.client.set(name=key, value=value, ex=expire_seconds))
        except RedisError as e:
            logger.error(f"Redis set failed for key '{key}': {e}")
            return False

    async def delete(self, key: str) -> bool:
        """
        Delete key from cache.
        """
        if not self.client or not self.is_connected:
            return False
        try:
            return bool(await self.client.delete(key))
        except RedisError as e:
            logger.error(f"Redis delete failed for key '{key}': {e}")
            return False

    async def get_health(self) -> dict:
        """
        Returns structured health and latency metrics for Redis.
        """
        if not self.client:
            return {
                "status": "disconnected",
                "configured": bool(settings.REDIS_URL),
                "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                "latency_ms": None,
                "error": "Client not initialized"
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
                "error": None
            }
        except (ConnectionError, TimeoutError):
            # Attempt a quick reconnect if the cloud server closed the idle connection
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
                    "error": None
                }
            except Exception as retry_err:
                self.is_connected = False
                return {
                    "status": "unhealthy",
                    "configured": True,
                    "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                    "latency_ms": None,
                    "error": str(retry_err)
                }
        except Exception as e:
            self.is_connected = False
            return {
                "status": "unhealthy",
                "configured": True,
                "url": settings.REDIS_URL.split("@")[-1] if "@" in settings.REDIS_URL else settings.REDIS_URL,
                "latency_ms": None,
                "error": str(e)
            }


# Global singleton instance
redis_service = RedisService()
