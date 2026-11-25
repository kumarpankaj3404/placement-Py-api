import ssl
import threading
from typing import Any, Dict, Optional

import certifi
from celery import Celery
from celery.signals import before_task_publish, task_postrun, task_prerun
from kombu import Queue

from app.core.config import settings
from app.core.logging import (
    get_correlation_id,
    logger,
    reset_correlation_id,
    set_correlation_id,
)

_cid_tokens = threading.local()


def _ssl_options_for_url(url: str) -> Optional[Dict[str, Any]]:
    if settings.REDIS_SSL or url.startswith("rediss://"):
        return {
            "ssl_cert_reqs": ssl.CERT_REQUIRED,
            "ssl_ca_certs": certifi.where(),
        }
    return None


def create_celery_app() -> Celery:
    """
    Configures the production Celery application targeting Upstash Cloud Redis (TLS).
    Settings minimize idle pub/sub and heartbeat command overhead for free-tier Redis.
    """
    broker_url = settings.effective_celery_broker_url
    result_backend = settings.effective_celery_result_backend

    celery = Celery(
        "placeprep_worker",
        broker=broker_url,
        backend=result_backend,
        include=[
            "app.worker.tasks.submission_tasks",
            "app.worker.tasks.generation_tasks",
        ],
    )

    conf_updates: Dict[str, Any] = {
        "task_serializer": "json",
        "accept_content": ["json"],
        "result_serializer": "json",
        "timezone": "UTC",
        "enable_utc": True,
        "task_always_eager": settings.CELERY_TASK_ALWAYS_EAGER,
        "task_eager_propagates": False,
        "task_acks_late": True,
        "task_reject_on_worker_lost": True,
        "worker_prefetch_multiplier": 1,
        "worker_enable_remote_control": False,
        "worker_send_task_events": False,
        "task_send_sent_event": False,
        "result_expires": settings.CELERY_RESULT_EXPIRES_SECONDS,
        "broker_connection_retry_on_startup": True,
        "broker_pool_limit": settings.REDIS_MAX_CONNECTIONS,
        "broker_transport_options": {
            "visibility_timeout": settings.CELERY_VISIBILITY_TIMEOUT_SECONDS,
            "socket_timeout": settings.REDIS_TIMEOUT_SECONDS,
            "socket_connect_timeout": settings.REDIS_TIMEOUT_SECONDS,
            "health_check_interval": 30,
        },
        "task_default_queue": "default",
        "task_queues": (
            Queue("default"),
            Queue("submissions"),
            Queue("ai_generation"),
        ),
        "task_routes": {
            "app.worker.tasks.submission_tasks.*": {"queue": "submissions"},
            "app.worker.tasks.generation_tasks.*": {"queue": "ai_generation"},
        },
    }

    broker_ssl = _ssl_options_for_url(broker_url)
    if broker_ssl:
        conf_updates["broker_use_ssl"] = broker_ssl

    backend_ssl = _ssl_options_for_url(result_backend)
    if backend_ssl:
        conf_updates["redis_backend_use_ssl"] = backend_ssl

    celery.conf.update(conf_updates)
    return celery


celery_app = create_celery_app()


@before_task_publish.connect
def inject_correlation_id_header(headers: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
    """Propagates active HTTP request X-Correlation-ID into Celery task message headers."""
    if headers is not None and not headers.get("correlation_id"):
        active_cid = get_correlation_id()
        if active_cid != "N/A":
            headers["correlation_id"] = active_cid


@task_prerun.connect
def bind_task_correlation_id(task: Any = None, **kwargs: Any) -> None:
    """Binds incoming Celery task correlation_id to ContextVar logger before task execution."""
    incoming_cid: Optional[str] = None
    if task is not None and getattr(task, "request", None) is not None:
        req = task.request
        headers = getattr(req, "headers", None) or {}
        incoming_cid = headers.get("correlation_id") or getattr(req, "correlation_id", None)
    _cid_tokens.token = set_correlation_id(incoming_cid)
    logger.debug(f"Starting Celery task '{getattr(task, 'name', 'unknown')}' id={getattr(getattr(task, 'request', None), 'id', 'N/A')}")


@task_postrun.connect
def clear_task_correlation_id(**kwargs: Any) -> None:
    """Resets correlation_id ContextVar cleanly after Celery task completion."""
    token = getattr(_cid_tokens, "token", None)
    if token is not None:
        reset_correlation_id(token)
        _cid_tokens.token = None
