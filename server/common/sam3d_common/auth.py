"""X-API-Key auth dependency (contract section 3)."""

from __future__ import annotations

import hmac

from fastapi import Request

from .config import get_settings
from .errors import ApiError


def api_key_dependency(request: Request) -> None:
    """FastAPI dependency: constant-time check of the X-API-Key header.

    Raises a 401 ``ApiError`` (code ``unauthorized``) on a missing or bad key.
    """
    provided = request.headers.get("X-API-Key") or ""
    expected = get_settings().api_key
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise ApiError(401, "unauthorized", "missing or invalid X-API-Key header")
