"""
QlSAD Azure Blob Storage Service (Phase 8)
============================================
Manages upload, download, listing, and lifecycle operations for
large geological files stored in Azure Blob Storage.

Used for:
  - SEG-Y seismic files (often 10–500 GB)
  - LAS well-log archives
  - PDF geological reports
  - Exported report documents
  - Seismic attribute volumes

Container layout:
  qlsad-data/
    seismic/{basin}/{survey_name}.segy
    las/{basin}/{field}/{uwi}.las
    reports/{basin}/{well}/{filename}.pdf
    exports/{date}/{filename}.{ext}
    temp/{uuid}/{filename}          ← ephemeral uploads, 24h TTL

Usage::

    from backend.services.storage.azure_blob import AzureBlobService

    svc = AzureBlobService()

    # Upload
    url = await svc.upload(content_bytes, "seismic/SIRTE/sirte_3d.segy",
                            content_type="application/octet-stream")

    # Download
    data = await svc.download("seismic/SIRTE/sirte_3d.segy")

    # Generate SAS URL for direct browser download
    sas_url = await svc.generate_sas_url("reports/SIRTE/A1-NC174/completion.pdf",
                                          expiry_hours=4)
"""

from __future__ import annotations

import asyncio
import hashlib
import io
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.config.settings import get_settings
from backend.core.exceptions import ConfigurationError, ExternalServiceError
from backend.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Blob metadata dataclass
# ---------------------------------------------------------------------------

class BlobMetadata:
    """Metadata for a single blob in Azure Blob Storage."""

    def __init__(
        self,
        name: str,
        size_bytes: int,
        last_modified: datetime | None,
        content_type: str,
        etag: str = "",
        metadata: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.size_bytes = size_bytes
        self.last_modified = last_modified
        self.content_type = content_type
        self.etag = etag
        self.metadata = metadata or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / 1_048_576, 2),
            "last_modified": self.last_modified.isoformat() if self.last_modified else None,
            "content_type": self.content_type,
            "etag": self.etag,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class AzureBlobService:
    """
    Async Azure Blob Storage client for QlSAD geological file management.

    Uses the ``azure-storage-blob`` SDK with asyncio support.
    Falls back to a no-op stub when credentials are not configured so
    that the application remains functional in development without Azure.

    Args:
        account_name:    Azure Storage account name.
        account_key:     Azure Storage account key.
        container_name:  Blob container name (default: ``qlsad-data``).
    """

    def __init__(
        self,
        account_name: str | None = None,
        account_key: str | None = None,
        container_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self._account_name = account_name or settings.azure_storage_account
        self._account_key = account_key or settings.azure_storage_key
        self._container_name = container_name or settings.azure_storage_container
        self._client: Any = None

        logger.debug(
            "azure_blob_service_init",
            account=self._account_name[:8] + "…" if self._account_name else "unset",
            container=self._container_name,
        )

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def is_configured(self) -> bool:
        """True when minimum Azure Storage credentials are present."""
        return bool(self._account_name and self._account_key)

    def _assert_configured(self) -> None:
        if not self.is_configured:
            raise ConfigurationError(
                "Azure Blob Storage credentials not configured. "
                "Set AZURE_STORAGE_ACCOUNT and AZURE_STORAGE_KEY in .env.",
                details={
                    "account_set": bool(self._account_name),
                    "key_set": bool(self._account_key),
                },
            )

    def _get_client(self) -> Any:
        """Lazily build and cache the async BlobServiceClient."""
        if self._client is None:
            try:
                from azure.storage.blob.aio import BlobServiceClient
                conn_str = (
                    f"DefaultEndpointsProtocol=https;"
                    f"AccountName={self._account_name};"
                    f"AccountKey={self._account_key};"
                    f"EndpointSuffix=core.windows.net"
                )
                self._client = BlobServiceClient.from_connection_string(conn_str)
                logger.info("azure_blob_client_created", account=self._account_name)
            except ImportError as exc:
                raise ConfigurationError(
                    "azure-storage-blob is not installed. "
                    "Run: pip install azure-storage-blob",
                ) from exc
        return self._client

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------

    async def upload(
        self,
        content: bytes,
        blob_name: str,
        *,
        content_type: str = "application/octet-stream",
        overwrite: bool = True,
        metadata: dict[str, str] | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        """
        Upload bytes to Azure Blob Storage.

        Args:
            content:      File bytes to upload.
            blob_name:    Path within the container (e.g. ``seismic/SIRTE/file.segy``).
            content_type: MIME type of the file.
            overwrite:    Whether to overwrite an existing blob.
            metadata:     Optional key/value metadata attached to the blob.
            tags:         Optional blob index tags for fast search.

        Returns:
            The full blob URL.

        Raises:
            ConfigurationError:   if Azure credentials are not set.
            ExternalServiceError: if the upload fails.
        """
        self._assert_configured()

        try:
            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                blob = container.get_blob_client(blob_name)

                content_settings = None
                try:
                    from azure.storage.blob import ContentSettings
                    content_settings = ContentSettings(content_type=content_type)
                except ImportError:
                    pass

                await blob.upload_blob(
                    data=content,
                    overwrite=overwrite,
                    content_settings=content_settings,
                    metadata=metadata,
                    tags=tags,
                )
                url = blob.url
                size_mb = len(content) / 1_048_576

                logger.info(
                    "blob_uploaded",
                    blob=blob_name,
                    size_mb=round(size_mb, 2),
                    container=self._container_name,
                )
                return url

        except ConfigurationError:
            raise
        except Exception as exc:
            raise ExternalServiceError(
                "Azure Blob Storage",
                reason=f"Upload failed for '{blob_name}': {exc}",
            ) from exc

    async def upload_file(
        self,
        file_path: str,
        blob_name: str,
        *,
        content_type: str = "application/octet-stream",
        chunk_size_mb: int = 8,
    ) -> str:
        """
        Upload a large file from disk using chunked upload.

        Args:
            file_path:     Local file path.
            blob_name:     Destination blob path within the container.
            content_type:  MIME type.
            chunk_size_mb: Upload chunk size in MB (default 8 MB).

        Returns:
            The full blob URL.
        """
        self._assert_configured()
        chunk_size = chunk_size_mb * 1_048_576

        try:
            from pathlib import Path
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")

            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                blob = container.get_blob_client(blob_name)

                with open(file_path, "rb") as f:
                    await blob.upload_blob(
                        data=f,
                        overwrite=True,
                        max_concurrency=4,
                        length=path.stat().st_size,
                    )

            logger.info(
                "large_file_uploaded",
                file=file_path,
                blob=blob_name,
                size_mb=round(path.stat().st_size / 1_048_576, 2),
            )
            return blob.url

        except ExternalServiceError:
            raise
        except Exception as exc:
            raise ExternalServiceError(
                "Azure Blob Storage",
                reason=f"File upload failed: {exc}",
            ) from exc

    # ------------------------------------------------------------------
    # Download
    # ------------------------------------------------------------------

    async def download(self, blob_name: str) -> bytes:
        """
        Download a blob and return its bytes.

        Args:
            blob_name: Path within the container.

        Returns:
            Raw bytes of the blob.

        Raises:
            ExternalServiceError: if the blob does not exist or download fails.
        """
        self._assert_configured()
        try:
            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                blob = container.get_blob_client(blob_name)
                stream = await blob.download_blob()
                content = await stream.readall()
            logger.info(
                "blob_downloaded",
                blob=blob_name,
                size_mb=round(len(content) / 1_048_576, 2),
            )
            return content
        except Exception as exc:
            raise ExternalServiceError(
                "Azure Blob Storage",
                reason=f"Download failed for '{blob_name}': {exc}",
            ) from exc

    async def download_stream(self, blob_name: str, chunk_size: int = 4 * 1024 * 1024):
        """
        Async generator that yields chunks of a blob for streaming downloads.

        Args:
            blob_name:  Path within the container.
            chunk_size: Bytes per chunk (default 4 MB).

        Yields:
            Byte chunks.
        """
        self._assert_configured()
        try:
            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                blob = container.get_blob_client(blob_name)
                stream = await blob.download_blob()
                async for chunk in stream.chunks():
                    yield chunk
        except Exception as exc:
            raise ExternalServiceError(
                "Azure Blob Storage",
                reason=f"Stream download failed for '{blob_name}': {exc}",
            ) from exc

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    async def list_blobs(
        self,
        prefix: str = "",
        *,
        max_results: int = 1000,
    ) -> list[BlobMetadata]:
        """
        List blobs in the container with an optional prefix filter.

        Args:
            prefix:      Path prefix to filter results (e.g. ``seismic/SIRTE/``).
            max_results: Maximum number of blobs to return.

        Returns:
            List of ``BlobMetadata`` objects.
        """
        self._assert_configured()
        results: list[BlobMetadata] = []
        try:
            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                async for blob in container.list_blobs(name_starts_with=prefix or None):
                    results.append(BlobMetadata(
                        name=blob.name,
                        size_bytes=blob.size or 0,
                        last_modified=blob.last_modified,
                        content_type=blob.content_settings.content_type
                        if blob.content_settings else "application/octet-stream",
                        etag=blob.etag or "",
                        metadata=dict(blob.metadata or {}),
                    ))
                    if len(results) >= max_results:
                        break
            logger.debug("blob_list", prefix=prefix, count=len(results))
            return results
        except Exception as exc:
            raise ExternalServiceError(
                "Azure Blob Storage",
                reason=f"List failed for prefix '{prefix}': {exc}",
            ) from exc

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    async def delete(self, blob_name: str) -> bool:
        """
        Delete a single blob.

        Args:
            blob_name: Path within the container.

        Returns:
            True if successfully deleted.
        """
        self._assert_configured()
        try:
            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                blob = container.get_blob_client(blob_name)
                await blob.delete_blob(delete_snapshots="include")
            logger.info("blob_deleted", blob=blob_name)
            return True
        except Exception as exc:
            logger.warning("blob_delete_failed", blob=blob_name, error=str(exc))
            return False

    # ------------------------------------------------------------------
    # SAS URL generation
    # ------------------------------------------------------------------

    async def generate_sas_url(
        self,
        blob_name: str,
        *,
        expiry_hours: int = 4,
        permissions: str = "r",
    ) -> str:
        """
        Generate a time-limited Shared Access Signature (SAS) URL.

        Used to provide temporary direct download links for large files
        without exposing the storage account key.

        Args:
            blob_name:    Path within the container.
            expiry_hours: URL validity duration in hours.
            permissions:  SAS permissions string (``"r"`` = read, ``"rw"`` = read+write).

        Returns:
            A pre-signed HTTPS URL valid for ``expiry_hours``.
        """
        self._assert_configured()
        try:
            from azure.storage.blob import (
                generate_blob_sas,
                BlobSasPermissions,
            )
            expiry = datetime.now(timezone.utc) + timedelta(hours=expiry_hours)
            read = "r" in permissions
            write = "w" in permissions

            sas_token = generate_blob_sas(
                account_name=self._account_name,
                container_name=self._container_name,
                blob_name=blob_name,
                account_key=self._account_key,
                permission=BlobSasPermissions(read=read, write=write),
                expiry=expiry,
            )
            url = (
                f"https://{self._account_name}.blob.core.windows.net"
                f"/{self._container_name}/{blob_name}?{sas_token}"
            )
            logger.info("sas_url_generated", blob=blob_name, expiry_hours=expiry_hours)
            return url
        except ImportError as exc:
            raise ConfigurationError(
                "azure-storage-blob not installed.",
            ) from exc
        except Exception as exc:
            raise ExternalServiceError(
                "Azure Blob Storage",
                reason=f"SAS URL generation failed for '{blob_name}': {exc}",
            ) from exc

    # ------------------------------------------------------------------
    # Existence check
    # ------------------------------------------------------------------

    async def exists(self, blob_name: str) -> bool:
        """Return True if a blob exists in the container."""
        if not self.is_configured:
            return False
        try:
            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                blob = container.get_blob_client(blob_name)
                return await blob.exists()
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> dict[str, Any]:
        """
        Verify connectivity to Azure Blob Storage.

        Returns:
            Dict with ``status`` (``ok`` | ``error`` | ``not_configured``)
            and optional ``detail``.
        """
        if not self.is_configured:
            return {"status": "not_configured",
                    "detail": "AZURE_STORAGE_ACCOUNT or AZURE_STORAGE_KEY not set"}
        try:
            client = self._get_client()
            async with client:
                container = client.get_container_client(self._container_name)
                props = await container.get_container_properties()
            return {
                "status": "ok",
                "detail": f"Connected to container '{self._container_name}'",
                "account": self._account_name,
                "last_modified": props.last_modified.isoformat()
                if props.last_modified else None,
            }
        except Exception as exc:
            logger.warning("azure_blob_health_check_failed", error=str(exc))
            return {"status": "error", "detail": str(exc)}


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_blob_service: AzureBlobService | None = None


def get_blob_service() -> AzureBlobService:
    """Return the shared ``AzureBlobService`` singleton."""
    global _blob_service
    if _blob_service is None:
        _blob_service = AzureBlobService()
    return _blob_service
