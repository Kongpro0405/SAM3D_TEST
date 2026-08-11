"""Result asset storage: GCS with V4 signed URLs, or local /files/ (contract section 5)."""

from __future__ import annotations

import datetime as dt
import mimetypes
import os
import shutil
from pathlib import Path
from typing import Any

from .config import Settings

_EXTRA_CONTENT_TYPES = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".ply": "application/octet-stream",
    ".npy": "application/octet-stream",
}


def _content_type(path: Path) -> str:
    override = _EXTRA_CONTENT_TYPES.get(path.suffix.lower())
    if override:
        return override
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


class ResultStorage:
    """``put_file(local_path, dest_rel) -> (url, bytes)``.

    dest_rel convention: ``"{job_id}/{filename}"`` e.g. ``"objjob_ab/model.glb"``.

    gcs mode: upload to ``gs://{bucket}/{prefix}/{dest_rel}`` and return a V4
    signed URL. On a GCE VM without a key file, signing goes through the IAM
    signBlob API using the metadata-server access token (requires
    roles/iam.serviceAccountTokenCreator on the service account itself). When
    GOOGLE_APPLICATION_CREDENTIALS points at a key file, plain key-based
    signing is used.

    local mode: copy to ``{DATA_DIR}/results/{dest_rel}`` and return
    ``f"{files_base_url}/{dest_rel}"`` (served by nginx at /files/).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._bucket: Any = None  # lazily created google.cloud.storage.Bucket

    def put_file(self, local_path: Path, dest_rel: str) -> tuple[str, int]:
        local_path = Path(local_path)
        size = local_path.stat().st_size
        dest_rel = dest_rel.lstrip("/")
        if self._settings.storage_mode == "gcs":
            url = self._put_gcs(local_path, dest_rel)
        else:
            url = self._put_local(local_path, dest_rel)
        return url, size

    def _put_local(self, local_path: Path, dest_rel: str) -> str:
        dest = self._settings.data_dir / "results" / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, dest)
        base = self._settings.files_base_url.rstrip("/")
        return f"{base}/{dest_rel}"

    def _get_bucket(self) -> Any:
        if self._bucket is None:
            from google.cloud import storage as gcs_storage

            client = gcs_storage.Client()
            self._bucket = client.bucket(self._settings.gcs_bucket)
        return self._bucket

    def _put_gcs(self, local_path: Path, dest_rel: str) -> str:
        bucket = self._get_bucket()
        prefix = self._settings.gcs_prefix.strip("/")
        blob_name = f"{prefix}/{dest_rel}" if prefix else dest_rel
        blob = bucket.blob(blob_name)
        blob.upload_from_filename(
            str(local_path), content_type=_content_type(local_path)
        )
        expiration = dt.timedelta(seconds=self._settings.signed_url_ttl_seconds)

        if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            # Key file available: the storage client credentials can sign directly.
            return blob.generate_signed_url(
                version="v4", expiration=expiration, method="GET"
            )

        # GCE path: no private key locally; sign via IAM with the token creds.
        import google.auth
        from google.auth.transport import requests as google_auth_requests

        credentials, _project = google.auth.default()
        credentials.refresh(google_auth_requests.Request())
        return blob.generate_signed_url(
            version="v4",
            expiration=expiration,
            method="GET",
            service_account_email=credentials.service_account_email,
            access_token=credentials.token,
        )
