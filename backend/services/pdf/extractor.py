"""
QlSAD PDF Extraction Engine
==============================
Extracts text, tables, images, and metadata from geological PDF documents.

Supports:
  - Digital PDFs (embedded text): pdfplumber for text + table extraction
  - Scanned PDFs (image-based): pytesseract OCR with image preprocessing
  - Mixed PDFs: per-page strategy selection
  - Table extraction with structure preservation
  - Page image rendering for visual inspection
  - Metadata extraction (author, date, title, page count)

Geological document types handled:
  - Well completion reports
  - Formation evaluation reports
  - Core analysis reports
  - Petrophysical summaries
  - Seismic interpretation reports
  - NOC Libya / field operator format documents

Usage::

    from backend.services.pdf.extractor import PDFExtractor

    extractor = PDFExtractor()

    # From bytes (SharePoint download)
    result = extractor.extract(pdf_bytes, filename="zelten_evaluation.pdf")

    print(result.full_text)          # all pages combined
    print(result.tables)             # extracted tables as list of dicts
    print(result.pages[0].text)      # page 1 text
    print(result.metadata)           # title, author, date
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.exceptions import PDFExtractionError
from backend.core.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ExtractedTable:
    """A table extracted from a PDF page."""
    page_number: int
    headers: list[str]
    rows: list[list[str]]
    raw_text: str = ""           # Fallback if structure parsing failed

    def to_markdown(self) -> str:
        """Render the table as Markdown."""
        if not self.headers and not self.rows:
            return self.raw_text
        lines: list[str] = []
        if self.headers:
            lines.append("| " + " | ".join(str(h) for h in self.headers) + " |")
            lines.append("| " + " | ".join("---" for _ in self.headers) + " |")
        for row in self.rows:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        return "\n".join(lines)

    def to_dict_list(self) -> list[dict[str, str]]:
        """Convert to list of dicts using headers as keys."""
        if not self.headers:
            return []
        return [
            {self.headers[i]: row[i] if i < len(row) else ""
             for i in range(len(self.headers))}
            for row in self.rows
        ]


@dataclass
class ExtractedPage:
    """Text and tables extracted from a single PDF page."""
    page_number: int             # 1-indexed
    text: str
    tables: list[ExtractedTable] = field(default_factory=list)
    is_ocr: bool = False         # True if OCR was used for this page
    char_count: int = 0
    word_count: int = 0
    image_count: int = 0


@dataclass
class PDFExtractionResult:
    """Complete extraction result for a PDF document."""
    filename: str
    page_count: int
    pages: list[ExtractedPage]
    tables: list[ExtractedTable]
    metadata: dict[str, Any]
    ocr_pages: list[int]         # page numbers that required OCR
    warnings: list[str]

    @property
    def full_text(self) -> str:
        """Concatenate all page texts with page markers."""
        parts: list[str] = []
        for page in self.pages:
            if page.text.strip():
                parts.append(f"--- Page {page.page_number} ---\n{page.text.strip()}")
        return "\n\n".join(parts)

    @property
    def total_words(self) -> int:
        return sum(p.word_count for p in self.pages)

    @property
    def is_scanned(self) -> bool:
        """True if majority of pages were processed via OCR."""
        return len(self.ocr_pages) > self.page_count / 2

    def get_page_text(self, page_number: int) -> str:
        """Return text for a specific 1-indexed page."""
        for p in self.pages:
            if p.page_number == page_number:
                return p.text
        return ""

    def to_summary(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "page_count": self.page_count,
            "total_words": self.total_words,
            "table_count": len(self.tables),
            "ocr_pages": self.ocr_pages,
            "is_scanned": self.is_scanned,
            "metadata": self.metadata,
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

_MIN_CHARS_PER_PAGE_DIGITAL = 50   # below this threshold, page is deemed scanned


class PDFExtractor:
    """
    Multi-strategy PDF extraction engine.

    Strategy selection per page:
      1. Try pdfplumber text extraction.
      2. If < 50 chars extracted, fall back to pytesseract OCR.
      3. Tables are extracted via pdfplumber's table finder on digital pages.

    Stateless — create once and reuse.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        content: bytes,
        *,
        filename: str = "document.pdf",
        ocr_language: str = "eng",
        extract_tables: bool = True,
        max_pages: int | None = None,
    ) -> PDFExtractionResult:
        """
        Extract text and tables from a PDF document.

        Args:
            content:        Raw bytes of the PDF file.
            filename:       Original filename for logging and metadata.
            ocr_language:   Tesseract language code (default ``eng``).
            extract_tables: Whether to run table detection on digital pages.
            max_pages:      Limit processing to first N pages (None = all).

        Returns:
            A fully populated ``PDFExtractionResult``.

        Raises:
            PDFExtractionError: if the PDF cannot be opened or parsed.
        """
        try:
            import pdfplumber
        except ImportError as exc:
            raise PDFExtractionError(
                filename, "pdfplumber is not installed. Run: pip install pdfplumber"
            ) from exc

        try:
            pdf_file = io.BytesIO(content)
            with pdfplumber.open(pdf_file) as pdf:
                total_pages = len(pdf.pages)
                limit = min(max_pages or total_pages, total_pages)
                metadata = self._extract_metadata(pdf)

                pages: list[ExtractedPage] = []
                all_tables: list[ExtractedTable] = []
                ocr_pages: list[int] = []
                warnings: list[str] = []

                for i, pdf_page in enumerate(pdf.pages[:limit], start=1):
                    page_result = self._process_page(
                        pdf_page,
                        page_number=i,
                        ocr_language=ocr_language,
                        extract_tables=extract_tables,
                    )
                    pages.append(page_result)
                    all_tables.extend(page_result.tables)
                    if page_result.is_ocr:
                        ocr_pages.append(i)

                if max_pages and total_pages > max_pages:
                    warnings.append(
                        f"Extraction limited to first {max_pages} of {total_pages} pages."
                    )

        except PDFExtractionError:
            raise
        except Exception as exc:
            raise PDFExtractionError(filename, str(exc)) from exc

        logger.info(
            "pdf_extracted",
            filename=filename,
            pages=len(pages),
            tables=len(all_tables),
            ocr_pages=len(ocr_pages),
            total_words=sum(p.word_count for p in pages),
        )

        return PDFExtractionResult(
            filename=filename,
            page_count=total_pages,
            pages=pages,
            tables=all_tables,
            metadata=metadata,
            ocr_pages=ocr_pages,
            warnings=warnings,
        )

    def extract_file(
        self,
        path: str | Path,
        **kwargs: Any,
    ) -> PDFExtractionResult:
        """Extract from a file path."""
        path = Path(path)
        if not path.exists():
            raise PDFExtractionError(path.name, f"File not found: {path}")
        return self.extract(path.read_bytes(), filename=path.name, **kwargs)

    # ------------------------------------------------------------------
    # Page processing
    # ------------------------------------------------------------------

    def _process_page(
        self,
        pdf_page: Any,
        *,
        page_number: int,
        ocr_language: str,
        extract_tables: bool,
    ) -> ExtractedPage:
        """Process a single pdfplumber Page object."""
        # Digital text extraction
        text = pdf_page.extract_text(x_tolerance=3, y_tolerance=3) or ""
        text = self._clean_text(text)

        is_ocr = False
        tables: list[ExtractedTable] = []

        if len(text.strip()) < _MIN_CHARS_PER_PAGE_DIGITAL:
            # Attempt OCR
            ocr_text = self._ocr_page(pdf_page, page_number=page_number, lang=ocr_language)
            if ocr_text:
                text = ocr_text
                is_ocr = True

        # Table extraction (digital pages only)
        if extract_tables and not is_ocr:
            tables = self._extract_page_tables(pdf_page, page_number=page_number)

        words = text.split()
        return ExtractedPage(
            page_number=page_number,
            text=text,
            tables=tables,
            is_ocr=is_ocr,
            char_count=len(text),
            word_count=len(words),
        )

    def _extract_page_tables(
        self,
        pdf_page: Any,
        *,
        page_number: int,
    ) -> list[ExtractedTable]:
        """Run pdfplumber table detection on a page."""
        tables: list[ExtractedTable] = []
        try:
            raw_tables = pdf_page.extract_tables(
                table_settings={
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    "min_words_vertical": 3,
                    "min_words_horizontal": 1,
                }
            )
            for raw in (raw_tables or []):
                if not raw or len(raw) < 2:
                    continue
                # First row as headers if it looks like a header row
                header_row = raw[0]
                headers = [str(cell or "").strip() for cell in header_row]
                rows = [
                    [str(cell or "").strip() for cell in row]
                    for row in raw[1:]
                    if any(str(cell or "").strip() for cell in row)
                ]
                tables.append(ExtractedTable(
                    page_number=page_number,
                    headers=headers,
                    rows=rows,
                ))
        except Exception as exc:
            logger.debug("table_extraction_failed", page=page_number, error=str(exc))
        return tables

    # ------------------------------------------------------------------
    # OCR
    # ------------------------------------------------------------------

    def _ocr_page(
        self,
        pdf_page: Any,
        *,
        page_number: int,
        lang: str,
    ) -> str:
        """Render a page to an image and run Tesseract OCR."""
        try:
            import pytesseract
            from PIL import Image, ImageFilter

            # Render at 300 DPI for better OCR accuracy
            page_image = pdf_page.to_image(resolution=300)
            pil_image: Image.Image = page_image.original

            # Preprocessing: grayscale → sharpen → threshold
            pil_image = pil_image.convert("L")
            pil_image = pil_image.filter(ImageFilter.SHARPEN)

            text = pytesseract.image_to_string(
                pil_image,
                lang=lang,
                config="--psm 3 --oem 3",   # Auto page segmentation, LSTM
            )
            text = self._clean_text(text)
            logger.debug("ocr_completed", page=page_number, chars=len(text))
            return text

        except ImportError:
            logger.warning(
                "ocr_unavailable",
                page=page_number,
                msg="pytesseract or Pillow not installed",
            )
            return ""
        except Exception as exc:
            logger.warning("ocr_failed", page=page_number, error=str(exc))
            return ""

    # ------------------------------------------------------------------
    # Metadata extraction
    # ------------------------------------------------------------------

    def _extract_metadata(self, pdf: Any) -> dict[str, Any]:
        """Extract PDF document metadata."""
        meta: dict[str, Any] = {}
        try:
            raw_meta = pdf.metadata or {}
            for key in ("Title", "Author", "Subject", "Creator", "Producer",
                        "CreationDate", "ModDate", "Keywords"):
                val = raw_meta.get(key) or raw_meta.get(key.lower())
                if val:
                    meta[key.lower()] = str(val).strip()
            meta["page_count"] = len(pdf.pages)
        except Exception:
            pass
        return meta

    # ------------------------------------------------------------------
    # Text cleaning
    # ------------------------------------------------------------------

    def _clean_text(self, text: str) -> str:
        """Remove ligatures, control characters, and excessive whitespace."""
        if not text:
            return ""
        # Common PDF ligature replacements
        replacements = {
            "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
            "\ufb03": "ffi", "\ufb04": "ffl",
            "\u2013": "-", "\u2014": "--", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        }
        for char, replacement in replacements.items():
            text = text.replace(char, replacement)
        # Remove control characters except newline/tab
        text = re.sub(r"[^\x09\x0a\x0d\x20-\x7e\x80-\xff]", " ", text)
        # Collapse multiple spaces (preserve newlines for structure)
        text = re.sub(r" {2,}", " ", text)
        # Collapse 3+ consecutive newlines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
