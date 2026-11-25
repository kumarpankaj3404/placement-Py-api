import base64
import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import jwt
from fastapi import Header, Request

from app.core.config import settings
from app.core.exceptions import (
    AuthenticationError,
    ServiceMisconfiguredError,
    SignatureVerificationError,
)
from app.core.logging import logger

_PLACEHOLDER_SECRETS = {
    "change-me-in-staging-and-production",
    "your-internal-api-key",
    "mock-internal-key",
}


def _is_configured_secret(value: str) -> bool:
    cleaned = (value or "").strip()
    return bool(cleaned) and cleaned not in _PLACEHOLDER_SECRETS


@dataclass(frozen=True)
class QStashVerificationContext:
    """Metadata extracted from a verified Upstash QStash webhook request."""

    verified: bool
    message_id: Optional[str] = None
    retried: int = 0
    claims: Dict[str, Any] = field(default_factory=dict)


async def verify_internal_service(
    x_internal_secret: Optional[str] = Header(default=None, alias="X-Internal-Secret"),
) -> bool:
    """
    Validates service-to-service calls from the Node.js Core Platform using X-Internal-Secret.
    Fails closed in staging/production if INTERNAL_API_KEY is missing or placeholder.
    """
    configured_key = settings.INTERNAL_API_KEY.strip()
    has_real_key = _is_configured_secret(configured_key)

    if has_real_key:
        if not x_internal_secret or not hmac.compare_digest(x_internal_secret.strip(), configured_key):
            raise AuthenticationError("Invalid or missing X-Internal-Secret header.")
        return True

    if settings.is_production_like:
        raise ServiceMisconfiguredError(
            "INTERNAL_API_KEY must be configured in staging/production environments."
        )

    logger.debug("INTERNAL_API_KEY not configured in non-production mode; allowing local request.")
    return True


def verify_upstash_signature_bytes(
    *,
    raw_body: bytes,
    signature_header: str,
    signing_keys: List[str],
    expected_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verifies an Upstash QStash JWT signature against one or more signing keys
    (supporting current + next key rotation) and validates the SHA-256 raw body digest.
    """
    if not signature_header or not signature_header.strip():
        raise SignatureVerificationError("Missing Upstash-Signature header.")

    if not signing_keys:
        raise ServiceMisconfiguredError("QStash signing keys are not configured.")

    last_error: Optional[Exception] = None
    decoded_claims: Optional[Dict[str, Any]] = None

    for key in signing_keys:
        try:
            decoded_claims = jwt.decode(
                signature_header.strip(),
                key,
                algorithms=["HS256"],
                issuer="Upstash",
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iss": True,
                    "require": ["exp", "iss", "sub", "body"],
                },
            )
            break
        except jwt.ExpiredSignatureError as exc:
            raise SignatureVerificationError("Upstash QStash signature has expired.") from exc
        except jwt.PyJWTError as exc:
            last_error = exc

    if decoded_claims is None:
        raise SignatureVerificationError(
            f"Upstash QStash signature verification failed: {last_error}"
        )

    # Validate unpadded base64url(sha256(raw_body)) against JWT 'body' claim
    digest = hashlib.sha256(raw_body).digest()
    computed_hash = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    claimed_hash = str(decoded_claims.get("body", "")).rstrip("=")

    if not hmac.compare_digest(computed_hash, claimed_hash):
        raise SignatureVerificationError("Upstash QStash body SHA-256 hash mismatch.")

    if expected_url and expected_url.strip():
        if not hmac.compare_digest(str(decoded_claims.get("sub", "")), expected_url.strip()):
            raise SignatureVerificationError("Upstash QStash destination URL (sub) mismatch.")

    return decoded_claims


async def verify_qstash_request(
    request: Request,
    upstash_signature: Optional[str] = Header(default=None, alias="Upstash-Signature"),
    upstash_message_id: Optional[str] = Header(default=None, alias="Upstash-Message-Id"),
    upstash_retried: Optional[str] = Header(default="0", alias="Upstash-Retried"),
    x_internal_secret: Optional[str] = Header(default=None, alias="X-Internal-Secret"),
) -> QStashVerificationContext:
    """
    FastAPI dependency authenticating Upstash QStash webhook deliveries.
    Always enforces cryptographic JWT signature verification in staging/production
    and whenever QSTASH_VERIFY_SIGNATURE=true.
    """
    try:
        retried_count = int(upstash_retried or "0")
    except ValueError:
        retried_count = 0

    signing_keys = [
        k.strip()
        for k in (settings.QSTASH_CURRENT_SIGNING_KEY, settings.QSTASH_NEXT_SIGNING_KEY)
        if k and k.strip()
    ]

    must_verify = settings.is_production_like or settings.QSTASH_VERIFY_SIGNATURE

    if must_verify:
        if not signing_keys:
            if settings.is_production_like:
                raise ServiceMisconfiguredError(
                    "QSTASH_CURRENT_SIGNING_KEY must be configured in staging/production."
                )
            raise SignatureVerificationError(
                "Upstash-Signature cannot be verified because QSTASH_CURRENT_SIGNING_KEY is not configured. "
                "Set signing keys or set QSTASH_VERIFY_SIGNATURE=false for local development."
            )

        raw_body = await request.body()
        claims = verify_upstash_signature_bytes(
            raw_body=raw_body,
            signature_header=upstash_signature or "",
            signing_keys=signing_keys,
            expected_url=settings.QSTASH_EXPECTED_URL or None,
        )
        return QStashVerificationContext(
            verified=True,
            message_id=upstash_message_id or claims.get("jti"),
            retried=retried_count,
            claims=claims,
        )

    # Non-production explicit bypass (QSTASH_VERIFY_SIGNATURE=false): still check internal secret if configured
    if _is_configured_secret(settings.INTERNAL_API_KEY):
        await verify_internal_service(x_internal_secret=x_internal_secret)

    logger.debug("QStash signature verification bypassed in non-production mode (QSTASH_VERIFY_SIGNATURE=false).")
    return QStashVerificationContext(
        verified=False,
        message_id=upstash_message_id,
        retried=retried_count,
        claims={},
    )
