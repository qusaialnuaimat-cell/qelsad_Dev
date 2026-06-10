"""
QlSAD SharePoint API Routes — Phase 2
========================================
REST endpoints for SharePoint document retrieval, enterprise search,
metadata extraction, and Copilot-compatible retrieval workflows.

All endpoints require Azure credentials to be configured.
If ``AZURE_TENANT_ID`` / ``AZURE_CLIENT_ID`` / ``AZURE_CLIENT_SECRET``
are not set, a 503 is returned with a clear error message.

Endpoints:

    GET  /sharepoint/sites                      — list accessible sites
    GET  /sharepoint/sites/{site_id}            — get a single site
    GET  /sharepoint/sites/{site_id}/drives     — list document libraries
    GET  /sharepoint/drives/{drive_id}/items    — list drive items
    GET  /sharepoint/drives/{drive_id}/items/{item_id}/download
                                                 — download file content
    POST /sharepoint/search                     — full-text enterprise search
    POST /sharepoint/search/geological          — geological-context search
    POST /sharepoint/classify                   — classify a filename
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response

from backend.config.settings import get_settings
from backend.core.exceptions import SharePointError
from backend.core.logging import get_logger
from backend.integrations.azure.graph_client import GraphClient, get_graph_client
from backend.schemas.sharepoint import (
    ClassifyRequest,
    DocumentRecord,
    DocumentRecordList,
    DriveItem,
    DriveItemList,
    SearchRequest,
    SearchResultSet,
    SharePointDrive,
    SharePointSite,
    SharePointSiteList,
)
from backend.services.sharepoint.metadata import MetadataExtractor
from backend.services.sharepoint.retrieval import SharePointRetrievalService
from backend.services.sharepoint.search import EnterpriseSearchService

router = APIRouter()
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Dependency: guard Azure configuration
# ---------------------------------------------------------------------------

def require_azure_config() -> None:
    """
    FastAPI dependency that raises HTTP 503 if Azure is not configured.
    Attach to any route that requires Azure Graph access.
    """
    settings = get_settings()
    if not settings.azure_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "azure_not_configured",
                "message": (
                    "Azure credentials are not configured. "
                    "Set AZURE_TENANT_ID, AZURE_CLIENT_ID, and AZURE_CLIENT_SECRET "
                    "in your .env file."
                ),
            },
        )


# ---------------------------------------------------------------------------
# Service factory helpers (thin wrappers around DI)
# ---------------------------------------------------------------------------

def get_retrieval_service(
    graph: GraphClient = Depends(get_graph_client),
) -> SharePointRetrievalService:
    return SharePointRetrievalService(graph=graph)


def get_search_service(
    graph: GraphClient = Depends(get_graph_client),
) -> EnterpriseSearchService:
    return EnterpriseSearchService(graph=graph)


# ---------------------------------------------------------------------------
# Exception adapter
# ---------------------------------------------------------------------------

def _handle_sharepoint_error(exc: SharePointError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail={"code": exc.code, "message": exc.message, "details": exc.details},
    )


# ---------------------------------------------------------------------------
# Sites
# ---------------------------------------------------------------------------

@router.get(
    "/sites",
    response_model=list[SharePointSite],
    dependencies=[Depends(require_azure_config)],
    summary="List accessible SharePoint sites",
    description=(
        "Returns SharePoint sites accessible to the configured service principal. "
        "Results depend on Graph API permissions granted to the Azure AD app."
    ),
)
async def list_sites(
    search: str = Query(default="*", description="Site name search filter"),
    limit: int = Query(default=50, ge=1, le=200),
    svc: SharePointRetrievalService = Depends(get_retrieval_service),
) -> list[SharePointSite]:
    try:
        return await svc.list_sites(search_query=search, limit=limit)
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc


@router.get(
    "/sites/{site_id}",
    response_model=SharePointSite,
    dependencies=[Depends(require_azure_config)],
    summary="Get a SharePoint site by ID",
)
async def get_site(
    site_id: str,
    svc: SharePointRetrievalService = Depends(get_retrieval_service),
) -> SharePointSite:
    try:
        return await svc.get_site(site_id)
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc


# ---------------------------------------------------------------------------
# Drives (document libraries)
# ---------------------------------------------------------------------------

@router.get(
    "/sites/{site_id}/drives",
    response_model=list[SharePointDrive],
    dependencies=[Depends(require_azure_config)],
    summary="List document libraries in a SharePoint site",
)
async def list_drives(
    site_id: str,
    svc: SharePointRetrievalService = Depends(get_retrieval_service),
) -> list[SharePointDrive]:
    try:
        return await svc.list_drives(site_id)
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc


# ---------------------------------------------------------------------------
# Drive items
# ---------------------------------------------------------------------------

@router.get(
    "/drives/{drive_id}/items",
    response_model=DriveItemList,
    dependencies=[Depends(require_azure_config)],
    summary="List items in a document library",
    description=(
        "Returns files and folders within a SharePoint document library. "
        "Set ``geological_only=true`` to filter for LAS, SEG-Y, PDF, and spreadsheet files only."
    ),
)
async def list_drive_items(
    drive_id: str,
    site_id: str = Query(..., description="SharePoint site ID"),
    folder_path: str = Query(default="root", description="Relative folder path"),
    geological_only: bool = Query(default=False, description="Filter for geological files only"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    svc: SharePointRetrievalService = Depends(get_retrieval_service),
) -> DriveItemList:
    try:
        if geological_only:
            items = await svc.list_geological_documents(
                site_id, drive_id, folder_path=folder_path
            )
        else:
            items = await svc.list_drive_items(
                site_id, drive_id,
                folder_path=folder_path,
                max_items=limit + offset,
            )
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc

    page = items[offset: offset + limit]
    return DriveItemList(
        items=page,
        total=len(items),
        limit=limit,
        offset=offset,
        has_more=offset + limit < len(items),
    )


@router.get(
    "/drives/{drive_id}/items/{item_id}/metadata",
    response_model=DocumentRecord,
    dependencies=[Depends(require_azure_config)],
    summary="Get enriched geological metadata for a file",
    description=(
        "Returns a ``DocumentRecord`` with inferred geological attributes "
        "(basin, UWI, document type) extracted from the file's name and path."
    ),
)
async def get_item_metadata(
    drive_id: str,
    item_id: str,
    site_id: str = Query(...),
    folder_path: str = Query(default=""),
    svc: SharePointRetrievalService = Depends(get_retrieval_service),
) -> DocumentRecord:
    try:
        raw_items = await svc.list_drive_items(site_id, drive_id, folder_path=folder_path)
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc

    item = next((i for i in raw_items if i.id == item_id), None)
    if not item:
        raise HTTPException(status_code=404, detail=f"Item {item_id!r} not found in drive.")

    extractor = MetadataExtractor()
    return extractor.extract(item, site_id=site_id, drive_id=drive_id, folder_path=folder_path)


@router.get(
    "/drives/{drive_id}/items/{item_id}/download",
    dependencies=[Depends(require_azure_config)],
    summary="Download a SharePoint file",
    description="Returns the raw binary content of a SharePoint file.",
    responses={
        200: {"content": {"application/octet-stream": {}}, "description": "File bytes"},
    },
)
async def download_file(
    drive_id: str,
    item_id: str,
    svc: SharePointRetrievalService = Depends(get_retrieval_service),
) -> Response:
    try:
        content = await svc.download_file(drive_id, item_id)
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc

    logger.info("file_download_served", drive_id=drive_id, item_id=item_id, size=len(content))
    return Response(content=content, media_type="application/octet-stream")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

@router.post(
    "/search",
    response_model=SearchResultSet,
    dependencies=[Depends(require_azure_config)],
    summary="Enterprise full-text search",
    description=(
        "Search across all SharePoint content accessible to the service principal "
        "using the Microsoft Search API. Results are relevance-ranked."
    ),
)
async def search(
    request: SearchRequest,
    svc: EnterpriseSearchService = Depends(get_search_service),
) -> SearchResultSet:
    try:
        return await svc.search(
            request.query,
            entity_types=request.entity_types,
            page_size=request.page_size,
            from_offset=request.from_offset,
        )
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc


@router.post(
    "/search/geological",
    response_model=SearchResultSet,
    dependencies=[Depends(require_azure_config)],
    summary="Geological-aware enterprise search",
    description=(
        "Search with automatic geological query expansion. "
        "Augments the query with basin synonyms, document type hints, "
        "and UWI identifiers for improved recall on technical documents."
    ),
)
async def search_geological(
    request: SearchRequest,
    svc: EnterpriseSearchService = Depends(get_search_service),
) -> SearchResultSet:
    try:
        return await svc.search_geological(
            request.query,
            document_type=request.document_type,
            basin=request.basin,
            well_uwi=request.well_uwi,
            page_size=request.page_size,
        )
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

@router.post(
    "/classify",
    summary="Classify a filename for geological attributes",
    description=(
        "Given a filename, infer its document type (LAS, SEG-Y, REPORT…), "
        "any Libyan basin reference, and UWI. "
        "Does not require Azure credentials — purely local logic."
    ),
)
async def classify_filename(request: ClassifyRequest) -> dict:
    extractor = MetadataExtractor()
    classification = extractor.classify_filename(request.filename)
    logger.info("filename_classified", filename=request.filename, **{k: str(v) for k, v in classification.items()})
    return {"filename": request.filename, **classification}


@router.get(
    "/wells/{uwi}/documents",
    response_model=list[DriveItem],
    dependencies=[Depends(require_azure_config)],
    summary="Find SharePoint documents for a specific well",
    description=(
        "Searches the specified drive for files whose name contains the UWI. "
        "Useful for locating LAS files, completion reports, and seismic data "
        "for a specific Libyan well."
    ),
)
async def get_well_documents(
    uwi: str,
    drive_id: str = Query(..., description="Drive ID to search within"),
    site_id: str = Query(..., description="SharePoint site ID"),
    svc: SharePointRetrievalService = Depends(get_retrieval_service),
) -> list[DriveItem]:
    try:
        return await svc.get_well_documents(site_id, drive_id, uwi)
    except SharePointError as exc:
        raise _handle_sharepoint_error(exc) from exc
