"""
QlSAD Enterprise Search Service
===================================
Wraps the Microsoft Search API (via Graph) for enterprise-wide
full-text search across SharePoint document libraries.

Supports:
  - Free-text search across all accessible SharePoint content
  - Entity-type filtering (driveItem, listItem, site)
  - Field-level result trimming
  - Relevance-ranked results with hit highlights
  - Geological query expansion (well names, formation names, basin terms)

Copilot integration:
  Results are returned in a Copilot-compatible ``SearchResult`` format
  that can be passed directly to Azure OpenAI as retrieval context
  in Phase 4's RAG pipeline.

Usage::

    from backend.services.sharepoint.search import EnterpriseSearchService
    from backend.integrations.azure.graph_client import get_graph_client

    svc = EnterpriseSearchService(graph=get_graph_client())

    results = await svc.search("Zelten reservoir petrophysics Sirte Basin")
    results = await svc.search_geological("A1-NC174", document_type="LAS")
"""

from __future__ import annotations

from typing import Any

from backend.core.exceptions import ExternalServiceError, SharePointError
from backend.core.logging import get_logger
from backend.integrations.azure.graph_client import GraphClient
from backend.schemas.sharepoint import SearchResult, SearchResultSet

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Graph Search API endpoint
_SEARCH_ENDPOINT = "/search/query"

# Libyan geological term expansions for query augmentation
_GEOLOGICAL_SYNONYMS: dict[str, list[str]] = {
    "sirte": ["Sirt", "Syrte", "Sirte Basin"],
    "murzuq": ["Murzuk", "Fezzan"],
    "zelten": ["Intisar", "Augila-Nafoora"],
    "las": ["well log", "wireline log", "LAS file"],
    "segy": ["seismic", "SEG-Y", "reflection seismic"],
    "petrophysics": ["log analysis", "formation evaluation", "porosity permeability"],
}

# SharePoint Search entity types
_ENTITY_TYPES = {
    "all": ["driveItem", "listItem", "site"],
    "files": ["driveItem"],
    "lists": ["listItem"],
    "sites": ["site"],
}


class EnterpriseSearchService:
    """
    Enterprise search over SharePoint content via Microsoft Graph Search API.

    Args:
        graph: A configured ``GraphClient`` instance.
    """

    def __init__(self, graph: GraphClient) -> None:
        self._graph = graph
        self._logger = get_logger(
            f"{self.__class__.__module__}.{self.__class__.__name__}"
        )

    # ------------------------------------------------------------------
    # Core search
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        entity_types: str = "files",
        fields: list[str] | None = None,
        page_size: int = 25,
        from_offset: int = 0,
        site_id: str | None = None,
    ) -> SearchResultSet:
        """
        Execute a full-text search across SharePoint.

        Args:
            query:        Free-text search string.
            entity_types: Scope — ``"files"``, ``"lists"``, ``"sites"``, ``"all"``.
            fields:       Specific fields to return. Defaults to core set.
            page_size:    Number of results per page (max 500).
            from_offset:  Pagination offset.
            site_id:      Restrict search to a single SharePoint site (optional).

        Returns:
            A ``SearchResultSet`` containing ranked results.
        """
        selected_fields = fields or [
            "id", "name", "webUrl", "lastModifiedDateTime",
            "createdBy", "size", "fileExtension", "parentReference",
        ]

        request_body: dict[str, Any] = {
            "requests": [
                {
                    "entityTypes": _ENTITY_TYPES.get(entity_types, ["driveItem"]),
                    "query": {"queryString": query},
                    "fields": selected_fields,
                    "size": min(page_size, 500),
                    "from": from_offset,
                    "enableTopResults": True,
                }
            ]
        }

        # Scope to a single site if provided
        if site_id:
            request_body["requests"][0]["contentSources"] = [
                {"href": f"/sites/{site_id}"}
            ]

        self._logger.info(
            "enterprise_search_executing",
            query=query,
            entity_types=entity_types,
            page_size=page_size,
            offset=from_offset,
        )

        try:
            raw = await self._graph.post(_SEARCH_ENDPOINT, json=request_body)
        except ExternalServiceError as exc:
            raise SharePointError(
                f"Enterprise search failed: {exc.message}",
                details={"query": query, **exc.details},
            ) from exc

        return self._parse_search_response(raw, query=query)

    # ------------------------------------------------------------------
    # Geological search helpers
    # ------------------------------------------------------------------

    async def search_geological(
        self,
        query: str,
        *,
        document_type: str | None = None,
        basin: str | None = None,
        well_uwi: str | None = None,
        page_size: int = 25,
    ) -> SearchResultSet:
        """
        Geological-aware search with automatic query expansion.

        Augments the user query with:
          - Document type file extension if ``document_type`` is provided
          - Basin synonyms if ``basin`` is set
          - Well name / UWI appended as additional term

        Args:
            query:         Base search query.
            document_type: ``"LAS"``, ``"SEGY"``, or ``"REPORT"`` (optional filter).
            basin:         Libyan basin name for synonym expansion (optional).
            well_uwi:      UWI to include as an additional search term (optional).
            page_size:     Max results.

        Returns:
            A ``SearchResultSet``.
        """
        expanded_query = self._expand_geological_query(
            query,
            document_type=document_type,
            basin=basin,
            well_uwi=well_uwi,
        )

        self._logger.info(
            "geological_search",
            original_query=query,
            expanded_query=expanded_query,
            document_type=document_type,
            basin=basin,
            uwi=well_uwi,
        )

        return await self.search(expanded_query, page_size=page_size)

    def _expand_geological_query(
        self,
        query: str,
        *,
        document_type: str | None,
        basin: str | None,
        well_uwi: str | None,
    ) -> str:
        """Build an expanded query string with geological context terms."""
        parts = [query]

        # Append document type extension hint
        if document_type:
            ext_map = {
                "LAS": "filetype:las",
                "SEGY": "filetype:sgy OR filetype:segy",
                "REPORT": "filetype:pdf",
                "SPREADSHEET": "filetype:xlsx",
            }
            if hint := ext_map.get(document_type.upper()):
                parts.append(hint)

        # Append basin synonym
        if basin:
            basin_lower = basin.lower()
            if synonyms := _GEOLOGICAL_SYNONYMS.get(basin_lower):
                parts.append(f'("{basin}" OR "{synonyms[0]}")')
            else:
                parts.append(f'"{basin}"')

        # Append well identifier
        if well_uwi:
            parts.append(f'"{well_uwi}"')

        return " AND ".join(f"({p})" if " OR " in p else p for p in parts)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_search_response(
        self,
        raw: dict[str, Any],
        *,
        query: str,
    ) -> SearchResultSet:
        """Convert Graph Search API response to ``SearchResultSet``."""
        value = raw.get("value", [{}])
        hits_containers = value[0].get("hitsContainers", []) if value else []

        all_results: list[SearchResult] = []
        total_count = 0

        for container in hits_containers:
            total_count = max(total_count, container.get("total", 0))
            for hit in container.get("hits", []):
                resource = hit.get("resource", {})
                result = SearchResult(
                    hit_id=hit.get("hitId", ""),
                    rank=hit.get("rank", 0),
                    summary=hit.get("summary", ""),
                    item_id=resource.get("id", ""),
                    filename=resource.get("name", ""),
                    web_url=resource.get("webUrl", ""),
                    size_bytes=resource.get("size"),
                    modified_at=resource.get("lastModifiedDateTime"),
                    created_by=resource.get("createdBy", {}).get("user", {}).get("displayName"),
                    file_extension=resource.get("fileExtension"),
                    parent_path=resource.get("parentReference", {}).get("path"),
                )
                all_results.append(result)

        self._logger.info(
            "search_results_parsed",
            query=query,
            total=total_count,
            returned=len(all_results),
        )

        return SearchResultSet(
            query=query,
            total_count=total_count,
            results=all_results,
        )
