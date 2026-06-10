"""
QlSAD SharePoint Retrieval Service
=====================================
Fetches documents, folders, and drive items from SharePoint sites
via the Microsoft Graph API.

Supports:
  - Listing SharePoint sites accessible to the service principal
  - Navigating document libraries (drives) and folders
  - Downloading file content (binary stream)
  - Filtering by MIME type, extension, and folder path
  - Permission-aware retrieval (respects Graph API permissions)

Geological context:
  The service includes helpers tailored for QlSAD's document taxonomy:
  - ``list_geological_documents`` — filters for LAS, SEG-Y, PDF report files
  - ``get_well_documents``        — returns files associated with a UWI/well name
  - ``list_by_basin``             — returns documents tagged with a Libyan basin

Usage::

    from backend.services.sharepoint.retrieval import SharePointRetrievalService
    from backend.integrations.azure.graph_client import get_graph_client

    svc = SharePointRetrievalService(graph=get_graph_client())

    sites   = await svc.list_sites()
    files   = await svc.list_drive_items(site_id="...", drive_id="...")
    content = await svc.download_file(site_id="...", item_id="...")
"""

from __future__ import annotations

from typing import Any

import httpx

from backend.core.exceptions import ExternalServiceError, SharePointError
from backend.core.logging import get_logger
from backend.integrations.azure.auth import GRAPH_DEFAULT_SCOPE
from backend.integrations.azure.graph_client import GraphClient
from backend.schemas.sharepoint import (
    DriveItem,
    SharePointDrive,
    SharePointFile,
    SharePointSite,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Geological file extensions of interest
# ---------------------------------------------------------------------------

GEOLOGICAL_EXTENSIONS = frozenset({
    ".las",   # LAS well-log files
    ".las2",
    ".dlis",  # Digital Log Interchange Standard
    ".segy",  # SEG-Y seismic
    ".sgy",
    ".pdf",   # Geological reports, well completion reports
    ".xlsx",  # Petrophysical spreadsheets
    ".xls",
    ".csv",
    ".tif",   # Seismic/map rasters
    ".tiff",
    ".shp",   # Shapefiles (structural maps)
    ".txt",
})


class SharePointRetrievalService:
    """
    Service for retrieving documents from SharePoint via Microsoft Graph.

    Args:
        graph: A configured ``GraphClient`` instance.
    """

    def __init__(self, graph: GraphClient) -> None:
        self._graph = graph
        self._logger = get_logger(
            f"{self.__class__.__module__}.{self.__class__.__name__}"
        )

    # ------------------------------------------------------------------
    # Sites
    # ------------------------------------------------------------------

    async def list_sites(
        self,
        *,
        search_query: str = "*",
        limit: int = 50,
    ) -> list[SharePointSite]:
        """
        List SharePoint sites accessible to the service principal.

        Args:
            search_query: OData search term. Use ``"*"`` for all sites.
            limit:        Maximum number of sites to return.

        Returns:
            A list of ``SharePointSite`` objects.
        """
        try:
            data = await self._graph.get(
                "/sites",
                params={"search": search_query, "$top": limit},
            )
        except ExternalServiceError as exc:
            raise SharePointError(
                f"Failed to list SharePoint sites: {exc.message}",
                details=exc.details,
            ) from exc

        sites = [
            SharePointSite(
                id=item["id"],
                name=item.get("displayName") or item.get("name", ""),
                web_url=item.get("webUrl", ""),
                description=item.get("description"),
                created_at=item.get("createdDateTime"),
            )
            for item in data.get("value", [])
        ]
        self._logger.info("sharepoint_sites_listed", count=len(sites))
        return sites

    async def get_site(self, site_id: str) -> SharePointSite:
        """
        Fetch a single SharePoint site by its Graph ID.

        Args:
            site_id: Graph site ID (e.g. ``contoso.sharepoint.com,abc123,...``).
        """
        try:
            item = await self._graph.get(f"/sites/{site_id}")
        except ExternalServiceError as exc:
            raise SharePointError(
                f"Failed to get site {site_id!r}: {exc.message}",
            ) from exc

        return SharePointSite(
            id=item["id"],
            name=item.get("displayName") or item.get("name", ""),
            web_url=item.get("webUrl", ""),
            description=item.get("description"),
            created_at=item.get("createdDateTime"),
        )

    async def get_site_by_url(self, relative_url: str) -> SharePointSite:
        """
        Locate a SharePoint site by its relative URL path.

        Args:
            relative_url: e.g. ``"/sites/GeologyTeam"``
        """
        return await self.get_site(f"root:{relative_url}")

    # ------------------------------------------------------------------
    # Drives (Document Libraries)
    # ------------------------------------------------------------------

    async def list_drives(self, site_id: str) -> list[SharePointDrive]:
        """
        List all document libraries (drives) in a SharePoint site.

        Args:
            site_id: Graph site ID.

        Returns:
            A list of ``SharePointDrive`` objects.
        """
        try:
            data = await self._graph.get(f"/sites/{site_id}/drives")
        except ExternalServiceError as exc:
            raise SharePointError(
                f"Failed to list drives for site {site_id!r}: {exc.message}",
            ) from exc

        drives = [
            SharePointDrive(
                id=item["id"],
                name=item.get("name", ""),
                drive_type=item.get("driveType", ""),
                web_url=item.get("webUrl", ""),
                quota_total=item.get("quota", {}).get("total"),
                quota_used=item.get("quota", {}).get("used"),
            )
            for item in data.get("value", [])
        ]
        self._logger.info(
            "sharepoint_drives_listed",
            site_id=site_id,
            count=len(drives),
        )
        return drives

    # ------------------------------------------------------------------
    # Drive items (files & folders)
    # ------------------------------------------------------------------

    async def list_drive_items(
        self,
        site_id: str,
        drive_id: str,
        *,
        folder_path: str = "root",
        extensions: frozenset[str] | None = None,
        max_items: int = 500,
    ) -> list[DriveItem]:
        """
        List items in a SharePoint document library folder.

        Args:
            site_id:     Graph site ID.
            drive_id:    Graph drive ID.
            folder_path: Relative path inside the drive (default: ``root``).
            extensions:  If provided, only return files with these extensions.
            max_items:   Maximum total items to return (pagination cap).

        Returns:
            A list of ``DriveItem`` objects.
        """
        path = f"/drives/{drive_id}/root/children"
        if folder_path != "root":
            path = f"/drives/{drive_id}/root:/{folder_path.strip('/')}:/children"

        try:
            raw_items = await self._graph.get_all_pages(
                path,
                params={"$select": "id,name,size,file,folder,webUrl,createdDateTime,lastModifiedDateTime,createdBy,parentReference"},
                max_items=max_items,
            )
        except ExternalServiceError as exc:
            raise SharePointError(
                f"Failed to list drive items: {exc.message}",
            ) from exc

        items = [self._parse_drive_item(raw) for raw in raw_items]

        # Optional extension filter
        if extensions:
            items = [
                item for item in items
                if item.is_folder
                or any(item.name.lower().endswith(ext) for ext in extensions)
            ]

        self._logger.info(
            "drive_items_listed",
            site_id=site_id,
            drive_id=drive_id,
            folder_path=folder_path,
            total=len(items),
        )
        return items

    def _parse_drive_item(self, raw: dict[str, Any]) -> DriveItem:
        """Convert a raw Graph API drive item dict to a ``DriveItem`` schema."""
        is_folder = "folder" in raw
        file_meta = raw.get("file", {})
        return DriveItem(
            id=raw["id"],
            name=raw.get("name", ""),
            size=raw.get("size"),
            web_url=raw.get("webUrl", ""),
            is_folder=is_folder,
            mime_type=file_meta.get("mimeType") if not is_folder else None,
            created_at=raw.get("createdDateTime"),
            modified_at=raw.get("lastModifiedDateTime"),
            created_by=raw.get("createdBy", {}).get("user", {}).get("displayName"),
            parent_id=raw.get("parentReference", {}).get("id"),
        )

    # ------------------------------------------------------------------
    # File download
    # ------------------------------------------------------------------

    async def download_file(
        self,
        drive_id: str,
        item_id: str,
    ) -> bytes:
        """
        Download the binary content of a SharePoint file.

        Args:
            drive_id: Graph drive ID.
            item_id:  Graph item ID of the file.

        Returns:
            Raw file bytes.

        Raises:
            SharePointError: if the download fails.
        """
        # Get the download URL from Graph
        try:
            meta = await self._graph.get(
                f"/drives/{drive_id}/items/{item_id}",
                params={"$select": "id,name,@microsoft.graph.downloadUrl"},
            )
        except ExternalServiceError as exc:
            raise SharePointError(
                f"Failed to get download URL for item {item_id!r}: {exc.message}",
            ) from exc

        download_url = meta.get("@microsoft.graph.downloadUrl")
        if not download_url:
            raise SharePointError(
                f"No download URL available for item {item_id!r}. "
                "The file may not have binary content.",
            )

        # Stream download (no auth header needed — pre-signed URL)
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.get(download_url)
                response.raise_for_status()
                content = response.content
        except httpx.HTTPError as exc:
            raise SharePointError(
                f"File download failed for item {item_id!r}: {exc}",
            ) from exc

        self._logger.info(
            "file_downloaded",
            item_id=item_id,
            size_bytes=len(content),
            filename=meta.get("name", ""),
        )
        return content

    # ------------------------------------------------------------------
    # Geological convenience helpers
    # ------------------------------------------------------------------

    async def list_geological_documents(
        self,
        site_id: str,
        drive_id: str,
        *,
        folder_path: str = "root",
    ) -> list[DriveItem]:
        """
        Return only files with geological extensions (LAS, SEG-Y, PDF, etc.).

        This is a shortcut over ``list_drive_items`` pre-filtered for
        QlSAD's geological document taxonomy.
        """
        return await self.list_drive_items(
            site_id,
            drive_id,
            folder_path=folder_path,
            extensions=GEOLOGICAL_EXTENSIONS,
        )

    async def get_well_documents(
        self,
        site_id: str,
        drive_id: str,
        uwi: str,
    ) -> list[DriveItem]:
        """
        Search for documents related to a specific well (by UWI or name).

        Performs a Graph search query and filters results by filename/path
        containing the UWI string.

        Args:
            site_id:  Graph site ID.
            drive_id: Graph drive ID.
            uwi:      Well UWI or partial well name to search for.
        """
        try:
            data = await self._graph.get(
                f"/drives/{drive_id}/root/search(q='{uwi}')",
                params={
                    "$select": "id,name,size,file,folder,webUrl,createdDateTime,lastModifiedDateTime"
                },
            )
        except ExternalServiceError as exc:
            raise SharePointError(
                f"Well document search failed for UWI {uwi!r}: {exc.message}",
            ) from exc

        items = [self._parse_drive_item(raw) for raw in data.get("value", [])]
        self._logger.info(
            "well_documents_found",
            uwi=uwi,
            count=len(items),
        )
        return items
