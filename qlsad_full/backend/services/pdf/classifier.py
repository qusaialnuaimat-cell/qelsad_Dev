"""
QlSAD Geological Document Classifier
=======================================
Classifies extracted PDF text into geological document types and
identifies structural sections within each document.

Document type classification uses keyword pattern matching and
heading detection — no LLM required (fast, offline, deterministic).

The LLM is used only for section extraction when the document
structure is ambiguous or the content is complex.

Document types:
  WELL_COMPLETION_REPORT    — Post-drilling summary
  FORMATION_EVALUATION      — Petrophysical / log analysis report
  CORE_ANALYSIS             — Core plug / SCAL report
  SEISMIC_INTERPRETATION    — 2D / 3D interpretation report
  DST_REPORT                — Drill Stem Test results
  GEOLOGICAL_STUDY          — Basin / play evaluation
  PRODUCTION_REPORT         — Field production history
  WELL_PROPOSAL             — Pre-drill well proposal
  UNKNOWN                   — Cannot be classified

Usage::

    from backend.services.pdf.classifier import DocumentClassifier
    from backend.services.pdf.extractor import PDFExtractionResult

    classifier = DocumentClassifier()
    result = classifier.classify(extraction_result)

    print(result.document_type)     # "FORMATION_EVALUATION"
    print(result.sections)          # {"executive_summary": "...", ...}
    print(result.confidence)        # 0.87
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from backend.core.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Classification patterns
# ---------------------------------------------------------------------------

# Each entry: (document_type, [positive_keywords], [negative_keywords], weight)
_CLASSIFICATION_RULES: list[tuple[str, list[str], list[str], float]] = [
    (
        "WELL_COMPLETION_REPORT",
        ["completion report", "well completion", "final well report",
         "casing program", "cementing", "perforations", "wellbore schematic",
         "drilling summary", "bit record", "mud program"],
        [],
        1.0,
    ),
    (
        "FORMATION_EVALUATION",
        ["formation evaluation", "petrophysical analysis", "log analysis",
         "wireline log", "well log interpretation", "water saturation",
         "effective porosity", "shale volume", "net pay", "archie",
         "LAS file", "gamma ray", "neutron density"],
        [],
        1.0,
    ),
    (
        "CORE_ANALYSIS",
        ["core analysis", "routine core", "special core", "SCAL",
         "porosity permeability", "capillary pressure", "relative permeability",
         "core plug", "thin section", "petrography", "core photograph"],
        [],
        1.0,
    ),
    (
        "SEISMIC_INTERPRETATION",
        ["seismic interpretation", "2D seismic", "3D seismic", "SEG-Y",
         "reflection seismic", "seismic section", "time slice", "amplitude",
         "horizon", "fault", "velocity model", "depth conversion",
         "two-way time", "TWT"],
        [],
        1.0,
    ),
    (
        "DST_REPORT",
        ["drill stem test", "DST", "flow period", "shut-in pressure",
         "ISIP", "FBHP", "buildup test", "pressure transient",
         "wellbore storage", "skin factor", "kh", "test string"],
        [],
        1.0,
    ),
    (
        "GEOLOGICAL_STUDY",
        ["geological study", "basin analysis", "play evaluation",
         "stratigraphic analysis", "structural interpretation",
         "source rock", "maturity", "migration pathway",
         "trap type", "regional geology", "exploration potential"],
        [],
        0.9,
    ),
    (
        "PRODUCTION_REPORT",
        ["production report", "production history", "field performance",
         "cumulative production", "decline curve", "water injection",
         "GOR trend", "production forecast", "reservoir pressure",
         "material balance"],
        [],
        1.0,
    ),
    (
        "WELL_PROPOSAL",
        ["well proposal", "drilling proposal", "pre-drill",
         "well prognosis", "proposed well", "exploration well",
         "appraisal well", "target formation", "prognosed depth",
         "AFE", "authority for expenditure"],
        [],
        1.0,
    ),
]

# Section heading patterns (regex, matched case-insensitively)
_SECTION_PATTERNS: dict[str, list[str]] = {
    "executive_summary": [
        r"executive\s+summary", r"summary", r"abstract",
    ],
    "well_information": [
        r"well\s+information", r"well\s+data", r"general\s+information",
        r"well\s+details",
    ],
    "geological_description": [
        r"geological?\s+description", r"litho(logy)?", r"stratigraphy",
        r"formation\s+description",
    ],
    "petrophysical_results": [
        r"petrophysical?\s+(analysis|results|evaluation)", r"log\s+analysis",
        r"formation\s+evaluation", r"reservoir\s+properties",
    ],
    "reservoir_summary": [
        r"reservoir\s+(summary|description|characteris)", r"net\s+pay",
        r"fluid\s+contacts", r"reservoir\s+intervals",
    ],
    "test_results": [
        r"(test|dst)\s+results", r"production\s+test", r"flow\s+test",
        r"drill\s+stem\s+test",
    ],
    "recommendations": [
        r"recommendation", r"conclusion", r"discussion", r"next\s+steps",
    ],
    "appendix": [
        r"appendix", r"annex", r"attachment",
    ],
}


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class ClassificationResult:
    """Output of the document classifier."""
    document_type: str
    confidence: float              # 0–1
    type_scores: dict[str, float]  # scores for all candidate types
    sections: dict[str, str]       # {section_name: text_content}
    section_page_map: dict[str, int]   # {section_name: start_page}
    geological_context: dict[str, Any]  # extracted formation/basin/well hints
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class DocumentClassifier:
    """
    Classifies geological PDF documents and extracts their structural sections.

    Stateless — create once and reuse across documents.
    """

    def classify(
        self,
        extraction_result: Any,   # PDFExtractionResult
    ) -> ClassificationResult:
        """
        Classify a PDF extraction result into a geological document type
        and identify its structural sections.

        Args:
            extraction_result: A ``PDFExtractionResult`` from ``PDFExtractor``.

        Returns:
            A ``ClassificationResult`` with type, confidence, and sections.
        """
        full_text = extraction_result.full_text.lower()
        filename = extraction_result.filename.lower()

        # 1. Score all document types
        type_scores = self._score_document_types(full_text, filename)

        # 2. Select best type
        if type_scores:
            best_type = max(type_scores, key=lambda k: type_scores[k])
            best_score = type_scores[best_type]
        else:
            best_type = "UNKNOWN"
            best_score = 0.0

        # Normalise confidence
        total = sum(type_scores.values()) or 1.0
        confidence = round(type_scores.get(best_type, 0.0) / total, 3)
        confidence = min(confidence * 3.0, 1.0)  # scale to 0-1 range

        # 3. Extract sections
        sections, section_pages = self._extract_sections(extraction_result)

        # 4. Extract geological context hints
        geo_context = self._extract_geological_context(extraction_result.full_text)

        logger.info(
            "document_classified",
            filename=extraction_result.filename,
            doc_type=best_type,
            confidence=round(confidence, 3),
            sections=list(sections.keys()),
        )

        return ClassificationResult(
            document_type=best_type,
            confidence=confidence,
            type_scores={k: round(v, 4) for k, v in type_scores.items()},
            sections=sections,
            section_page_map=section_pages,
            geological_context=geo_context,
        )

    # ------------------------------------------------------------------
    # Internal scoring
    # ------------------------------------------------------------------

    def _score_document_types(
        self,
        text_lower: str,
        filename: str,
    ) -> dict[str, float]:
        """Score all document type candidates against the full text."""
        scores: dict[str, float] = {}

        for doc_type, pos_keywords, neg_keywords, weight in _CLASSIFICATION_RULES:
            score = 0.0
            for kw in pos_keywords:
                if kw.lower() in text_lower or kw.lower() in filename:
                    score += weight

            # Penalty for negative keywords
            for nkw in neg_keywords:
                if nkw.lower() in text_lower:
                    score -= weight * 0.5

            if score > 0:
                scores[doc_type] = score

        return scores

    # ------------------------------------------------------------------
    # Section extraction
    # ------------------------------------------------------------------

    def _extract_sections(
        self,
        extraction_result: Any,
    ) -> tuple[dict[str, str], dict[str, int]]:
        """
        Identify and extract structural sections from the document.

        Returns:
            Tuple of ({section_name: text}, {section_name: start_page}).
        """
        sections: dict[str, str] = {}
        section_pages: dict[str, int] = {}

        # Scan page by page for section headings
        for page in extraction_result.pages:
            page_text = page.text
            page_num = page.page_number

            for section_name, patterns in _SECTION_PATTERNS.items():
                if section_name in sections:
                    continue
                for pattern in patterns:
                    if re.search(pattern, page_text, re.IGNORECASE):
                        # Extract the text from this point onward on this page
                        match = re.search(pattern, page_text, re.IGNORECASE)
                        if match:
                            start = match.start()
                            sections[section_name] = page_text[start:start + 3000].strip()
                            section_pages[section_name] = page_num
                            break

        return sections, section_pages

    # ------------------------------------------------------------------
    # Geological context extraction
    # ------------------------------------------------------------------

    def _extract_geological_context(self, text: str) -> dict[str, Any]:
        """
        Extract basin, formation, and well references from document text
        using simple regex patterns.
        """
        context: dict[str, Any] = {}

        # Basin detection
        basin_patterns = {
            "SIRTE": r"\b(sirte|sirt|syrte)\b",
            "MURZUQ": r"\b(murzuq|murzuk)\b",
            "GHADAMES": r"\b(ghadames|ghadamis)\b",
            "CYRENAICA": r"\b(cyrenaica|cyrene)\b",
        }
        basins_found = []
        for basin, pat in basin_patterns.items():
            if re.search(pat, text, re.IGNORECASE):
                basins_found.append(basin)
        if basins_found:
            context["basins"] = basins_found

        # Formation detection
        formations_known = [
            "Zelten", "Beda", "Waha", "Dahra", "Heira", "Nubian",
            "Mamuniyat", "Akakus", "Tanezzuft", "Acacus", "Gaha",
            "Khalifa", "Sirt Shale",
        ]
        formations_found = [f for f in formations_known if re.search(
            rf"\b{re.escape(f)}\b", text, re.IGNORECASE
        )]
        if formations_found:
            context["formations"] = formations_found

        # UWI / well name detection (Libyan format)
        uwi_matches = re.findall(r"\b([A-Z]{1,3}[\d]{1,3}[A-Z]?[-_]NC\d{2,3})\b", text.upper())
        if uwi_matches:
            context["wells"] = list(set(uwi_matches))

        # Depth mentions
        depth_matches = re.findall(r"\b(\d{3,5})\s*(?:m|metres?|ft|feet)\b", text, re.IGNORECASE)
        if depth_matches:
            depths = [float(d) for d in depth_matches]
            context["depth_range_m"] = [min(depths), max(depths)]

        return context
