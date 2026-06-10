"""
QlSAD Microsoft Graph API Client
===================================
Async HTTP client wrapping the Microsoft Graph REST API v1.0.

Design:
  - Uses ``httpx.AsyncClient`` for full async support.
  - Handles token injection via ``AzureAuthManager``.
  - Implements OData ``@odata.nextLink`` pagination automatically.
  - Retries on transient HTTP 429 (rate-limit) and 5xx errors with
    exponential backoff.
  - All responses are returned as plain Python dicts for composability.

Usage::

    from backend.integrations.azure.graph_client import GraphClient
    from backend.integrations.azure.auth import get_auth_manager

    client = GraphClient(auth=get_auth_manager())

    # Fetch SharePoint site
    site = await client.get("/sites/root")

    # Fetch all pages of a drive listing
    items = await client.get_all_pages("/drives/{drive_id}/root/children")
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from backend.core.exceptions import ExternalServiceError
from backend.core.logging import get_logger
from backend.integrations.azure.auth import GRAPH_DEFAULT_SCOPE, AzureAuthManager

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRAPH_API_BASE = "https://graph.microsoft.com/v1.0"
GRAPH_BETA_BASE = "https://graph.microsoft.com/beta"

_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 1.5       # seconds — exponential: 1.5, 2.25, 3.375 …
_DEFAULT_TIMEOUT = 30.0         # seconds


# ---------------------------------------------------------------------------
# Graph client
# ---------------------------------------------------------------------------

class GraphClient:
    """
    Async client for the Microsoft Graph REST API.

    Args:
        auth:    An ``AzureAuthManager`` instance for token acquisition.
        base_url: Graph API base URL (default: v1.0). Use ``GRAPH_BETA_BASE``
                  for beta endpoints when needed.
        timeout:  Per-request timeout in seconds.
    """

    def __init__(
        self,
        auth: AzureAuthManager,
        base_url: str = GRAPH_API_BASE,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        self._auth = auth
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._http: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # HTTP client lifecycle
    # ------------------------------------------------------------------

    async def _get_http_client(self) -> httpx.AsyncClient:
        """Return (or lazily create) the shared httpx async client."""
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
            )
        return self._http

    async def close(self) -> None:
        """Close the underlying HTTP client. Call during app shutdown."""
        if self._http and not self._http.is_closed:
            await self._http.aclose()
            logger.debug("graph_client_closed")

    # ------------------------------------------------------------------
    # Internal request method
    # ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        full_url: str | None = None,
    ) -> dict[str, Any]:
        """
        Execute a single Graph API request with retry logic.

        Args:
            method:   HTTP method (GET, POST, PATCH, DELETE).
            path:     API path relative to base_url (e.g. ``/sites/root``).
            params:   Query parameters.
            json:     Request body for POST/PATCH.
            full_url: Override the base URL entirely (used for nextLink pagination).

        Returns:
            Parsed JSON response as a dict.

        Raises:
            ExternalServiceError: on non-retryable HTTP errors or exhausted retries.
        """
        headers = await self._auth.get_auth_headers(GRAPH_DEFAULT_SCOPE)
        url = full_url or f"{self._base_url}/{path.lstrip('/')}"
        http = await self._get_http_client()

        last_exc: Exception | None = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = await http.request(
                    method=method,
                    url=url,
                    headers=headers,
                    params=params,
                    json=json,
                )

                # Rate-limited — honour Retry-After header
                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", 5))
                    logger.warning(
                        "graph_api_rate_limited",
                        retry_after=retry_after,
                        attempt=attempt,
                        url=url,
                    )
                    await asyncio.sleep(retry_after)
                    continue

                # Server error — exponential backoff
                if response.status_code >= 500:
                    wait = _RETRY_BACKOFF_BASE ** attempt
                    logger.warning(
                        "graph_api_server_error",
                        status=response.status_code,
                        wait=wait,
                        attempt=attempt,
                        url=url,
                    )
                    await asyncio.sleep(wait)
                    continue

                # Client error (4xx except 429) — do not retry
                if response.status_code >= 400:
                    error_body = response.json() if response.content else {}
                    error_msg = (
                        error_body.get("error", {}).get("message", response.text)
                    )
                    logger.error(
                        "graph_api_client_error",
                        status=response.status_code,
                        error=error_msg,
                        url=url,
                    )
                    raise ExternalServiceError(
                        "Microsoft Graph",
                        reason=f"HTTP {response.status_code}: {error_msg}",
                    )

                # 204 No Content
                if response.status_code == 204:
                    return {}

                data: dict[str, Any] = response.json()
                logger.debug(
                    "graph_api_success",
                    method=method,
                    url=url,
                    status=response.status_code,
                )
                return data

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                wait = _RETRY_BACKOFF_BASE ** attempt
                logger.warning(
                    "graph_api_network_error",
                    error=str(exc),
                    attempt=attempt,
                    wait=wait,
                    url=url,
                )
                last_exc = exc
                await asyncio.sleep(wait)

        raise ExternalServiceError(
            "Microsoft Graph",
            reason=f"Request failed after {_MAX_RETRIES} attempts. Last error: {last_exc}",
        )

    # ------------------------------------------------------------------
    # Public HTTP verbs
    # ------------------------------------------------------------------

    async def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a GET request and return the parsed response."""
        return await self._request("GET", path, params=params)

    async def post(
        self,
        path: str,
        *,
        json: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a POST request and return the parsed response."""
        return await self._request("POST", path, json=json)

    async def patch(
        self,
        path: str,
        *,
        json: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a PATCH request and return the parsed response."""
        return await self._request("PATCH", path, json=json)

    async def delete(self, path: str) -> None:
        """Execute a DELETE request."""
        await self._request("DELETE", path)

    # ------------------------------------------------------------------
    # Pagination helper
    # ------------------------------------------------------------------

    async def get_all_pages(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        max_items: int = 5000,
    ) -> list[dict[str, Any]]:
        """
        Fetch all pages of a paginated Graph API collection.

        Follows ``@odata.nextLink`` automatically until all items are
        retrieved or ``max_items`` is reached.

        Args:
            path:      API path for the first page.
            params:    Query parameters for the first request.
            max_items: Safety cap to prevent runaway pagination.

        Returns:
            A flat list of all ``value`` items across all pages.
        """
        items: list[dict[str, Any]] = []
        next_url: str | None = None
        first_page = True

        while True:
            if first_page:
                data = await self._request("GET", path, params=params)
                first_page = False
            else:
                data = await self._request("GET", "", full_url=next_url)

            page_items = data.get("value", [])
            items.extend(page_items)

            logger.debug(
                "graph_pagination_page",
                page_items=len(page_items),
                total_so_far=len(items),
            )

            next_url = data.get("@odata.nextLink")
            if not next_url or len(items) >= max_items:
                break

        if len(items) >= max_items:
            logger.warning(
                "graph_pagination_max_items_reached",
                max_items=max_items,
                path=path,
            )

        return items[:max_items]


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_graph_client: GraphClient | None = None


def get_graph_client() -> GraphClient:
    """
    Return the shared ``GraphClient`` singleton.

    FastAPI dependency usage::

        from backend.integrations.azure.graph_client import get_graph_client
        from fastapi import Depends

        @router.get("/search")
        async def search(graph: GraphClient = Depends(get_graph_client)):
            result = await graph.get("/me")
            ...
    """
    global _graph_client
    if _graph_client is None:
        from backend.integrations.azure.auth import get_auth_manager
        _graph_client = GraphClient(auth=get_auth_manager())
    return _graph_client


async def close_graph_client() -> None:
    """Dispose the graph client — call in app shutdown lifespan."""
    global _graph_client
    if _graph_client:
        await _graph_client.close()
        _graph_client = None
