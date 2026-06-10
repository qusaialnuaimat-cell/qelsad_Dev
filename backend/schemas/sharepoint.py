"""
QlSAD SharePoint Schemas
==========================
Pydantic models for all SharePoint / Graph API request and response objects.

Grouped into:
  - Site / Drive / Item models (Graph API resource representations)
  - Document record model (internal enriched representation)
  - Search models (Microsoft Search API)
  - API request/response schemas (used by FastAPI routes)
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from backend.schemas.base import PaginatedResponse, RequestSchema, ResponseSchema


# ---------------------------------------------------------------------------
# Graph API resource models
# ---------------------------------------------------------------------------

class SharePointSite(ResponseSchema):
    """A SharePoint site accessible via Graph API."""
    id: str = Field(description="Graph site ID")
    name: str = Field(description="Display name")
    web_url: str = Field(description="SharePoint site URL")
    description: str | None = None
    created_at: str | None = None


class SharePointDrive(ResponseSchema):
    """A SharePoint document library (drive)."""
    id: str = Field(description="Graph drive ID")
    name: str = Field(description="Library display name")
    drive_type: str = Field(description="documentLibrary | personal | business")
    web_url: str
    quota_total: int | None = Field(None, description="Total quota in bytes")
    quota_used: int | None = Field(None, description="Used quota in bytes")


class DriveItem(ResponseSchema):
    """
    A file or folder within a SharePoint drive.
    Corresponds to the Graph API ``driveItem`` resource.
    """
    id: str = Field(description="Graph item ID")
    name: str = Field(description="Filename or folder name")
    size: int | None = Field(None, description="File size in bytes")
    web_url: str = Field(description="Direct SharePoint URL")
    is_folder: bool = Field(description="True if this item is a folder")
    mime_type: str | None = Field(None, description="MIME type (files only)")
    created_at: str | None = None
    modified_at: str | None = None
    created_by: str | None = None
    parent_id: str | None = None

    @property
    def extension(self) -> str:
        """Return the lowercased file extension (e.g. ``.las``)."""
        if "." in self.name:
            return "." + self.name.rsplit(".", 1)[-1].lower()
        return ""


# ---------------------------------------------------------------------------
# Internal document record (enriched by MetadataExtractor)
# ---------------------------------------------------------------------------

class DocumentRecord(ResponseSchema):
    """
    Enriched document metadata produced by ``MetadataExtractor``.

    This is QlSAD's internal representation of a SharePoint document,
    combining Graph API fields with geologically-inferred attributes.
    """
    item_id: str
    site_id: str
    drive_id: str
    filename: str
    web_url: str
    size_bytes: int | None = None
    mime_type: str | None = None

    # Geological inference
    document_type: str = Field(
        description="LAS | SEGY | REPORT | SPREADSHEET | MAP | SHAPEFILE | TEXT | UNKNOWN"
    )
    inferred_basin: str | None = Field(
        None,
        description="Libyan basin inferred from filename/path: SIRTE | MURZUQ | GHADAMES | CYRENAICA",
    )
    inferred_uwi: str | None = Field(
        None,
        description="Well UWI extracted from filename/path",
    )
    folder_path: str = ""

    # Timestamps
    created_at: str | None = None
    modified_at: str | None = None
    created_by: str | None = None

    # Raw SharePoint column values (content type fields, custom metadata)
    sharepoint_columns: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Search models
# ---------------------------------------------------------------------------

class SearchResult(ResponseSchema):
    """A single search hit from the Microsoft Search API."""
    hit_id: str
    rank: int = Field(description="Relevance rank (lower = more relevant)")
    summary: str = Field(description="Highlighted snippet from the document")
    item_id: str
    filename: str
    web_url: str
    size_bytes: int | None = None
    modified_at: str | None = None
    created_by: str | None = None
    file_extension: str | None = None
    parent_path: str | None = None


class SearchResultSet(ResponseSchema):
    """Paginated set of search results."""
    query: str = Field(description="The original search query")
    total_count: int = Field(description="Total matching items in the index")
    results: list[SearchResult]


# ---------------------------------------------------------------------------
# API request schemas
# ---------------------------------------------------------------------------

class SearchRequest(RequestSchema):
    """Request body for the ``POST /sharepoint/search`` endpoint."""
    query: str = Field(min_length=1, max_length=512, description="Search query string")
    entity_types: str = Field(
        default="files",
        description="files | lists | sites | all",
    )
    document_type: str | None = Field(
        None,
        description="Optional filter: LAS | SEGY | REPORT | SPREADSHEET",
    )
    basin: str | None = Field(
        None,
        description="Optional Libyan basin filter: SIRTE | MURZUQ | GHADAMES",
    )
    well_uwi: str | None = Field(None, description="Optional UWI term to include")
    page_size: int = Field(default=25, ge=1, le=100)
    from_offset: int = Field(default=0, ge=0)


class ClassifyRequest(RequestSchema):
    """Request body for the ``POST /sharepoint/classify`` endpoint."""
    filename: str = Field(min_length=1, max_length=512)


# ---------------------------------------------------------------------------
# API response schemas
# ---------------------------------------------------------------------------

SharePointSiteList = PaginatedResponse[SharePointSite]
DriveItemList = PaginatedResponse[DriveItem]
DocumentRecordList = PaginatedResponse[DocumentRecord]
