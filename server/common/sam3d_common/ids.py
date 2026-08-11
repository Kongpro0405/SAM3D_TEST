"""Opaque id generation (contract section 3)."""

from __future__ import annotations

import secrets


def new_id(prefix: str) -> str:
    """Return ``f"{prefix}_{12 lowercase hex chars}"`` (e.g. ``img_ab12cd34ef56``)."""
    return f"{prefix}_{secrets.token_hex(6)}"
