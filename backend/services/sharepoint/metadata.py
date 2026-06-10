"""
QlSAD SharePoint Metadata Extraction
=======================================
Extracts, normalises, and enriches metadata from SharePoint document items.

Responsibilities:
  - Map Graph API field names to QlSAD's internal schema
  - Infer geological context (basin, well, document type) from filename/path
  - Extract SharePoint column metadata (site columns, content types)
  - Build a ``DocumentRecord`` ready for database persistence

Geological inference rules:
  Filenames and folder paths are inspected using pattern matching to
  automatically tag documents with:
    - Basin (SIRTE, MURZUQ, GHADAMES, CYRENAICA)
    - Document type (LAS, SEGY, REPORT, SPREADSHEET, MAP)
    - UWI / well identifier fragments

Usage::

    from backend.services.sharepoint.metadata import MetadataExtractor

    extractor = MetadataExtractor()
    doc = extractor.extract(drive_item, site_id="...", drive_id="...")
    print(doc.document_type)   # "LAS"
    print(doc.inferred_basin)  # "SIRTE"
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from backend.config.settings import LibyanBasin
from backend.core.logging import get_logger
from backend.schemas.sharepoint import DocumentRecord, DriveItem

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Classification patterns
# ---------------------------------------------------------------------------

# Document type classification by file extension
_EXT_TO_DOCTYPE: dict[str, str] = {
    ".las": "LAS",
    ".las2": "LAS",
    ".dlis": "DLIS",
    ".segy": "SEGY",
    ".sgy": "SEGY",
    ".pdf": "REPORT",
    ".xlsx": "SPREADSHEET",
    ".xls": "SPREADSHEET",
    ".csv": "SPREADSHEET",
    ".tif": "MAP",
    ".tiff": "MAP",
    ".shp": "SHAPEFILE",
    ".txt": "TEXT",
}

# Basin inference — keywords matched case-insensitively against filename/path
_BASIN_PATTERNS: list[tuple[re.Pattern[str], LibyanBasin]] = [
    (re.compile(r"\b(sirte|sirt|syrte)\b", re.IGNORECASE), LibyanBasin.SIRTE),
    (re.compile(r"\b(murzuq|murzuk|murzuk)\b", re.IGNORECASE), LibyanBasin.MURZUQ),
    (re.compile(r"\b(ghadames|ghadamis)\b", re.IGNORECASE), LibyanBasin.GHADAMES),
    (re.compile(r"\b(cyrenaica|cyrene|jabal akhdar)\b", re.IGNORECASE), LibyanBasin.CYRENAICA),
    (re.compile(r"\b(kufra)\b", re.IGNORECASE), LibyanBasin.KUFRA),
]

# UWI / well name detection — Libyan UWI format: A1-NC174
# Common patterns: A1-NC174, B2-74, C17A-6, etc.
_UWI_PATTERN = re.compile(
    r"\b([A-Z]{1,3}[\d]{1,3}[A-Z]?[-_]\w{2,10})\b"
)


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class MetadataExtractor:
    """
    Extracts and enriches metadata from a ``DriveItem``.

    Instances are stateless; create once and reuse.
    """

    def extract(
        self,
        item: DriveItem,
        *,
        site_id: str,
        drive_id: str,
        folder_path: str = "",
        extra_columns: dict[str, Any] | None = None,
    ) -> DocumentRecord:
        """
        Build a ``DocumentRecord`` from a ``DriveItem``.

        Args:
            item:          The ``DriveItem`` to enrich.
            site_id:       SharePoint site identifier.
            drive_id:      SharePoint drive identifier.
            folder_path:   Relative folder path (used for basin inference).
            extra_columns: Optional SharePoint column values from a
                           ``/listItem/fields`` Graph API call.

        Returns:
            A fully-populated ``DocumentRecord``.
        """
        search_text = f"{item.name} {folder_path}".lower()

        document_type = self._infer_document_type(item.name)
        inferred_basin = self._infer_basin(search_text)
        inferred_uwi = self._infer_uwi(search_text)

        record = DocumentRecord(
            item_id=item.id,
            site_id=site_id,
            drive_id=drive_id,
            filename=item.name,
            web_url=item.web_url,
            size_bytes=item.size,
            mime_type=item.mime_type,
            document_type=document_type,
            inferred_basin=inferred_basin.value if inferred_basin else None,
            inferred_uwi=inferred_uwi,
            folder_path=folder_path,
            created_at=item.created_at,
            modified_at=item.modified_at,
            created_by=item.created_by,
            sharepoint_columns=extra_columns or {},
        )

        logger.debug(
            "metadata_extracted",
            filename=item.name,
            doc_type=document_type,
            basin=record.inferred_basin,
            uwi=inferred_uwi,
        )
        return record

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _infer_document_type(self, filename: str) -> str:
        """Classify document type from file extension."""
        lower = filename.lower()
        for ext, doc_type in _EXT_TO_DOCTYPE.items():
            if lower.endswith(ext):
                return doc_type
        return "UNKNOWN"

    def _infer_basin(self, text: str) -> LibyanBasin | None:
        """
        Attempt to infer the Libyan basin from the combined filename + path.

        Returns:
            The matched ``LibyanBasin`` enum value, or ``None`` if no match.
        """
        for pattern, basin in _BASIN_PATTERNS:
            if pattern.search(text):
                return basin
        return None

    def _infer_uwi(self, text: str) -> str | None:
        """
        Attempt to extract a UWI / well identifier from the text.

        Returns:
            The first matched UWI string, or ``None``.
        """
        match = _UWI_PATTERN.search(text.upper())
        return match.group(1) if match else None

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def extract_batch(
        self,
        items: list[DriveItem],
        *,
        site_id: str,
        drive_id: str,
        folder_path: str = "",
    ) -> list[DocumentRecord]:
        """
        Extract metadata from a list of drive items.

        Folders are automatically skipped.

        Args:
            items:       List of ``DriveItem`` objects.
            site_id:     SharePoint site identifier.
            drive_id:    Drive identifier.
            folder_path: Parent folder path context.

        Returns:
            A list of ``DocumentRecord`` objects (one per non-folder item).
        """
        records = [
            self.extract(
                item,
                site_id=site_id,
                drive_id=drive_id,
                folder_path=folder_path,
            )
            for item in items
            if not item.is_folder
        ]
        logger.info(
            "metadata_batch_extracted",
            input_count=len(items),
            output_count=len(records),
        )
        return records

    def classify_filename(self, filename: str) -> dict[str, str | None]:
        """
        Classify a filename without building a full DocumentRecord.

        Useful for quick validation or pre-screening in API routes.

        Returns:
            Dict with keys: ``document_type``, ``inferred_basin``, ``inferred_uwi``.
        """
        text = filename.lower()
        basin = self._infer_basin(text)
        return {
            "document_type": self._infer_document_type(filename),
            "inferred_basin": basin.value if basin else None,
            "inferred_uwi": self._infer_uwi(text),
        }
