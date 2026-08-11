"""Environment-driven settings shared by both API services (contract section 5)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All values come from env vars (case-insensitive) or an optional .env file."""

    # protected_namespaces cleared: `model_preload` intentionally starts with "model_".
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    api_key: str = "change-me"                            # API_KEY
    data_dir: Path = Path("/data")                        # DATA_DIR
    storage_mode: Literal["gcs", "local"] = "local"       # STORAGE_MODE
    gcs_bucket: str = ""                                  # GCS_BUCKET
    gcs_prefix: str = "sam3d"                             # GCS_PREFIX
    signed_url_ttl_seconds: int = 86400                   # SIGNED_URL_TTL_SECONDS
    files_base_url: str = ""                              # FILES_BASE_URL
    cors_origins: str = "*"                               # CORS_ORIGINS
    segment_cache_size: int = 4                           # SEGMENT_CACHE_SIZE
    model_preload: bool = True                            # MODEL_PRELOAD


@lru_cache
def get_settings() -> Settings:
    return Settings()
