"""
QlSAD Azure Authentication
============================
Manages Azure credential acquisition and token caching for all
Microsoft services: Graph API, SharePoint, Azure OpenAI, Blob Storage.

Supports two authentication flows:

1. **Client Credentials (default)**
   Service principal login using ``AZURE_CLIENT_ID`` + ``AZURE_CLIENT_SECRET``.
   Used for server-to-server calls (background jobs, API routes).

2. **Device Code / Interactive (development only)**
   Delegated user login for local development and testing.

Token caching:
  Tokens are cached in memory using MSAL's ``SerializableTokenCache``.
  In production, swap to ``DistributedTokenCache`` backed by Redis (Phase 6).

Usage::

    from backend.integrations.azure.auth import AzureAuthManager

    auth = AzureAuthManager()
    token = await auth.get_access_token(scope="https://graph.microsoft.com/.default")
    headers = await auth.get_auth_headers()
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import msal

from backend.config.settings import get_settings
from backend.core.exceptions import ConfigurationError, ExternalServiceError
from backend.core.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Scope constants
# ---------------------------------------------------------------------------

GRAPH_DEFAULT_SCOPE = "https://graph.microsoft.com/.default"
SHAREPOINT_DEFAULT_SCOPE = "https://{tenant}.sharepoint.com/.default"


# ---------------------------------------------------------------------------
# Token cache entry (lightweight dataclass)
# ---------------------------------------------------------------------------

class _CachedToken:
    """In-memory token cache entry with expiry tracking."""

    __slots__ = ("access_token", "expires_at")

    def __init__(self, access_token: str, expires_in: int) -> None:
        self.access_token = access_token
        # Subtract 60 s as a safety margin before true expiry
        self.expires_at = time.monotonic() + expires_in - 60

    @property
    def is_valid(self) -> bool:
        return time.monotonic() < self.expires_at


# ---------------------------------------------------------------------------
# Auth manager
# ---------------------------------------------------------------------------

class AzureAuthManager:
    """
    Manages Azure token acquisition for QlSAD services.

    A single instance of this class should be used per application lifecycle
    (create once in lifespan, share via FastAPI dependency injection).

    Args:
        tenant_id:     Azure AD tenant ID (defaults to settings).
        client_id:     Azure AD application (client) ID.
        client_secret: Azure AD client secret.
    """

    def __init__(
        self,
        tenant_id: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
    ) -> None:
        settings = get_settings()
        self._tenant_id = tenant_id or settings.azure_tenant_id
        self._client_id = client_id or settings.azure_client_id
        self._client_secret = client_secret or settings.azure_client_secret

        self._token_cache: msal.SerializableTokenCache = msal.SerializableTokenCache()
        self._memory_cache: dict[str, _CachedToken] = {}
        self._app: msal.ConfidentialClientApplication | None = None

        logger.debug(
            "azure_auth_manager_initialised",
            tenant_id=self._tenant_id[:8] + "..." if self._tenant_id else "unset",
            client_id=self._client_id[:8] + "..." if self._client_id else "unset",
        )

    # ------------------------------------------------------------------
    # Configuration check
    # ------------------------------------------------------------------

    def _assert_configured(self) -> None:
        """Raise ConfigurationError if Azure credentials are missing."""
        missing = [
            name
            for name, val in [
                ("AZURE_TENANT_ID", self._tenant_id),
                ("AZURE_CLIENT_ID", self._client_id),
                ("AZURE_CLIENT_SECRET", self._client_secret),
            ]
            if not val
        ]
        if missing:
            raise ConfigurationError(
                f"Azure credentials not configured. Missing: {', '.join(missing)}. "
                "Set these in your .env file.",
                details={"missing_vars": missing},
            )

    # ------------------------------------------------------------------
    # MSAL application (lazily built)
    # ------------------------------------------------------------------

    def _get_msal_app(self) -> msal.ConfidentialClientApplication:
        """Return (or lazily create) the MSAL confidential client app."""
        if self._app is None:
            self._assert_configured()
            authority = f"https://login.microsoftonline.com/{self._tenant_id}"
            self._app = msal.ConfidentialClientApplication(
                client_id=self._client_id,
                client_credential=self._client_secret,
                authority=authority,
                token_cache=self._token_cache,
            )
            logger.info("msal_app_created", authority=authority)
        return self._app

    # ------------------------------------------------------------------
    # Token acquisition
    # ------------------------------------------------------------------

    async def get_access_token(
        self,
        scope: str = GRAPH_DEFAULT_SCOPE,
    ) -> str:
        """
        Acquire an access token for the given scope.

        Checks the in-memory cache first; calls MSAL only when the cached
        token is expired or absent.

        Args:
            scope: OAuth 2.0 scope URI (default: Microsoft Graph).

        Returns:
            A valid bearer token string.

        Raises:
            ConfigurationError:   if Azure credentials are not set.
            ExternalServiceError: if MSAL returns an error response.
        """
        # 1. Check lightweight in-memory cache
        cached = self._memory_cache.get(scope)
        if cached and cached.is_valid:
            logger.debug("token_cache_hit", scope=scope)
            return cached.access_token

        # 2. Acquire via MSAL (runs sync MSAL in executor to avoid blocking)
        logger.info("token_cache_miss_acquiring", scope=scope)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            self._acquire_token_sync,
            scope,
        )

        if "access_token" not in result:
            error = result.get("error", "unknown")
            description = result.get("error_description", "No description")
            logger.error(
                "token_acquisition_failed",
                error=error,
                description=description,
                scope=scope,
            )
            raise ExternalServiceError(
                "Azure AD",
                reason=f"{error}: {description}",
            )

        token = result["access_token"]
        expires_in = result.get("expires_in", 3600)
        self._memory_cache[scope] = _CachedToken(token, expires_in)

        logger.info(
            "token_acquired",
            scope=scope,
            expires_in=expires_in,
        )
        return token

    def _acquire_token_sync(self, scope: str) -> dict[str, Any]:
        """
        Synchronous MSAL token acquisition (client credentials flow).
        Called from ``run_in_executor`` to avoid blocking the event loop.
        """
        app = self._get_msal_app()

        # Try silent first (uses MSAL's built-in token cache)
        accounts = app.get_accounts()
        if accounts:
            result = app.acquire_token_silent([scope], account=accounts[0])
            if result:
                return result

        # Fall back to client credentials grant
        return app.acquire_token_for_client(scopes=[scope])

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    async def get_auth_headers(
        self,
        scope: str = GRAPH_DEFAULT_SCOPE,
    ) -> dict[str, str]:
        """
        Return a ready-to-use ``Authorization`` header dict.

        Args:
            scope: OAuth scope to acquire a token for.

        Returns:
            ``{"Authorization": "Bearer <token>", "Content-Type": "application/json"}``
        """
        token = await self.get_access_token(scope)
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    def invalidate_cache(self, scope: str | None = None) -> None:
        """
        Invalidate cached tokens.

        Args:
            scope: If provided, invalidate only this scope. Otherwise clears all.
        """
        if scope:
            self._memory_cache.pop(scope, None)
            logger.debug("token_cache_invalidated", scope=scope)
        else:
            self._memory_cache.clear()
            logger.debug("token_cache_cleared_all")


# ---------------------------------------------------------------------------
# Module-level singleton (used by FastAPI dependency)
# ---------------------------------------------------------------------------

_auth_manager: AzureAuthManager | None = None


def get_auth_manager() -> AzureAuthManager:
    """
    Return the shared ``AzureAuthManager`` singleton.

    FastAPI dependency usage::

        from backend.integrations.azure.auth import get_auth_manager
        from fastapi import Depends

        @router.get("/files")
        async def list_files(auth: AzureAuthManager = Depends(get_auth_manager)):
            headers = await auth.get_auth_headers()
            ...
    """
    global _auth_manager
    if _auth_manager is None:
        _auth_manager = AzureAuthManager()
    return _auth_manager
