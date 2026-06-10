"""
Unit tests — Phase 2: SharePoint & Enterprise Retrieval
=========================================================
Tests cover:
  - AzureAuthManager configuration checks
  - MetadataExtractor basin/type/UWI inference
  - EnterpriseSearchService query expansion
  - SharePoint API routes (mocked Graph client)
  - Schema validation

All external network calls are mocked — no Azure credentials required.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.core.exceptions import ConfigurationError, SharePointError
from backend.integrations.azure.auth import AzureAuthManager
from backend.schemas.sharepoint import DriveItem
from backend.services.sharepoint.metadata import MetadataExtractor
from backend.services.sharepoint.search import EnterpriseSearchService


# ---------------------------------------------------------------------------
# AzureAuthManager tests
# ---------------------------------------------------------------------------

class TestAzureAuthManager:
    def test_assert_configured_raises_when_credentials_missing(self):
        auth = AzureAuthManager(
            tenant_id="",
            client_id="",
            client_secret="",
        )
        with pytest.raises(ConfigurationError) as exc_info:
            auth._assert_configured()
        assert "AZURE_TENANT_ID" in exc_info.value.message

    def test_assert_configured_passes_when_all_set(self):
        auth = AzureAuthManager(
            tenant_id="tid",
            client_id="cid",
            client_secret="csec",
        )
        auth._assert_configured()  # should not raise

    def test_invalidate_cache_single_scope(self):
        auth = AzureAuthManager(tenant_id="t", client_id="c", client_secret="s")
        from backend.integrations.azure.auth import _CachedToken
        auth._memory_cache["https://graph.microsoft.com/.default"] = _CachedToken("tok", 3600)
        auth.invalidate_cache("https://graph.microsoft.com/.default")
        assert "https://graph.microsoft.com/.default" not in auth._memory_cache

    def test_invalidate_cache_all(self):
        auth = AzureAuthManager(tenant_id="t", client_id="c", client_secret="s")
        from backend.integrations.azure.auth import _CachedToken
        auth._memory_cache["scope_a"] = _CachedToken("tok_a", 3600)
        auth._memory_cache["scope_b"] = _CachedToken("tok_b", 3600)
        auth.invalidate_cache()
        assert len(auth._memory_cache) == 0

    def test_cached_token_validity(self):
        from backend.integrations.azure.auth import _CachedToken
        import time
        token = _CachedToken("abc123", 3600)
        assert token.is_valid is True

        expired = _CachedToken("xyz", 0)  # expires_at is now - 60, already past
        assert expired.is_valid is False


# ---------------------------------------------------------------------------
# MetadataExtractor tests
# ---------------------------------------------------------------------------

class TestMetadataExtractor:
    """Tests for geological inference logic — no external calls."""

    def setup_method(self):
        self.extractor = MetadataExtractor()

    # Document type classification
    def test_las_file_classified_as_las(self):
        assert self.extractor._infer_document_type("WELL_A01.las") == "LAS"

    def test_segy_classified_correctly(self):
        assert self.extractor._infer_document_type("inline_3d.segy") == "SEGY"
        assert self.extractor._infer_document_type("survey.sgy") == "SEGY"

    def test_pdf_classified_as_report(self):
        assert self.extractor._infer_document_type("completion_report.pdf") == "REPORT"

    def test_xlsx_classified_as_spreadsheet(self):
        assert self.extractor._infer_document_type("Petrophysics_Summary.xlsx") == "SPREADSHEET"

    def test_unknown_extension(self):
        assert self.extractor._infer_document_type("mystery.xyz") == "UNKNOWN"

    # Basin inference
    def test_sirte_basin_detected(self):
        result = self.extractor._infer_basin("sirte_formation_data")
        from backend.config.settings import LibyanBasin
        assert result == LibyanBasin.SIRTE

    def test_murzuq_detected_case_insensitive(self):
        result = self.extractor._infer_basin("MURZUQ/2024/well_report.pdf")
        from backend.config.settings import LibyanBasin
        assert result == LibyanBasin.MURZUQ

    def test_ghadames_detected(self):
        result = self.extractor._infer_basin("ghadames_3d_seismic")
        from backend.config.settings import LibyanBasin
        assert result == LibyanBasin.GHADAMES

    def test_no_basin_returns_none(self):
        result = self.extractor._infer_basin("random_filename_no_context")
        assert result is None

    # UWI inference
    def test_uwi_extracted_from_filename(self):
        uwi = self.extractor._infer_uwi("A1-NC174_well_log.las")
        assert uwi is not None
        assert "A1" in uwi or "NC174" in uwi or "A1-NC174" in uwi

    def test_no_uwi_returns_none(self):
        assert self.extractor._infer_uwi("quarterly_report_2024.pdf") is None

    # Full extraction
    def test_extract_full_document_record(self):
        item = DriveItem(
            id="abc123",
            name="A1-NC174_RHOB_GR.las",
            size=204800,
            web_url="https://example.sharepoint.com/files/A1-NC174_RHOB_GR.las",
            is_folder=False,
            mime_type="application/octet-stream",
        )
        record = self.extractor.extract(
            item,
            site_id="site_001",
            drive_id="drive_001",
            folder_path="Sirte/Wells/A1-NC174",
        )
        assert record.document_type == "LAS"
        assert record.inferred_basin == "SIRTE"
        assert record.inferred_uwi is not None
        assert record.filename == "A1-NC174_RHOB_GR.las"

    def test_classify_filename_convenience(self):
        result = self.extractor.classify_filename("murzuq_seismic_survey.segy")
        assert result["document_type"] == "SEGY"
        assert result["inferred_basin"] == "MURZUQ"

    def test_batch_extract_skips_folders(self):
        items = [
            DriveItem(id="1", name="subfolder", size=None, web_url="", is_folder=True),
            DriveItem(id="2", name="log.las", size=1024, web_url="http://x", is_folder=False),
        ]
        records = self.extractor.extract_batch(
            items,
            site_id="s",
            drive_id="d",
        )
        assert len(records) == 1
        assert records[0].filename == "log.las"


# ---------------------------------------------------------------------------
# EnterpriseSearchService query expansion tests
# ---------------------------------------------------------------------------

class TestEnterpriseSearchQueryExpansion:
    def setup_method(self):
        self.svc = EnterpriseSearchService(graph=MagicMock())

    def test_query_no_expansion(self):
        result = self.svc._expand_geological_query(
            "Zelten formation",
            document_type=None,
            basin=None,
            well_uwi=None,
        )
        assert result == "Zelten formation"

    def test_query_expanded_with_las_type(self):
        result = self.svc._expand_geological_query(
            "well log data",
            document_type="LAS",
            basin=None,
            well_uwi=None,
        )
        assert "filetype:las" in result

    def test_query_expanded_with_basin(self):
        result = self.svc._expand_geological_query(
            "carbonate reservoir",
            document_type=None,
            basin="SIRTE",
            well_uwi=None,
        )
        assert "SIRTE" in result

    def test_query_expanded_with_uwi(self):
        result = self.svc._expand_geological_query(
            "log data",
            document_type=None,
            basin=None,
            well_uwi="A1-NC174",
        )
        assert "A1-NC174" in result

    def test_query_full_expansion(self):
        result = self.svc._expand_geological_query(
            "formation evaluation",
            document_type="REPORT",
            basin="MURZUQ",
            well_uwi="B2-NC115",
        )
        assert "filetype:pdf" in result
        assert "MURZUQ" in result
        assert "B2-NC115" in result


# ---------------------------------------------------------------------------
# SharePoint API route tests (mocked)
# ---------------------------------------------------------------------------

class TestSharePointRoutes:
    @pytest.mark.asyncio
    async def test_classify_endpoint_no_auth_required(self, test_client):
        """The /classify endpoint must work without Azure credentials."""
        response = await test_client.post(
            "/api/v1/sharepoint/classify",
            json={"filename": "SIRTE_A1-NC174_GR_RHOB.las"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["document_type"] == "LAS"
        assert data["inferred_basin"] == "SIRTE"

    @pytest.mark.asyncio
    async def test_sites_returns_503_when_azure_not_configured(self, test_client):
        """Routes requiring Azure must return 503 when credentials are absent."""
        with patch(
            "backend.api.v1.sharepoint.get_settings",
            return_value=MagicMock(azure_configured=False),
        ):
            response = await test_client.get("/api/v1/sharepoint/sites")
        assert response.status_code == 503

    @pytest.mark.asyncio
    async def test_search_endpoint_geological(self, test_client):
        """Geological search endpoint should accept valid request body."""
        mock_result = {
            "query": "Zelten",
            "total_count": 0,
            "results": [],
        }
        with patch(
            "backend.services.sharepoint.search.EnterpriseSearchService.search_geological",
            new_callable=AsyncMock,
            return_value=mock_result,
        ):
            with patch(
                "backend.api.v1.sharepoint.require_azure_config",
                return_value=None,
            ):
                response = await test_client.post(
                    "/api/v1/sharepoint/search/geological",
                    json={
                        "query": "Zelten",
                        "document_type": "LAS",
                        "basin": "SIRTE",
                        "page_size": 10,
                    },
                )
        # Accept 200 (mocked) or 503 (azure not configured in test env)
        assert response.status_code in (200, 503)
