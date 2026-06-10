"""
QlSAD Exception Hierarchy
===========================
All application-specific exceptions are defined here.

Hierarchy::

    QlSADError (base)
    ├── ConfigurationError
    ├── DatabaseError
    │   ├── RecordNotFoundError
    │   └── DuplicateRecordError
    ├── ServiceError
    │   └── ExternalServiceError
    ├── GeologicalError
    │   ├── LASParseError           (Phase 3)
    │   ├── SeismicParseError       (Phase 5)
    │   ├── PetrophysicsError       (Phase 3)
    │   └── FormationNotFoundError  (Phase 3)
    ├── DocumentError               (Phase 4)
    │   └── PDFExtractionError
    ├── SharePointError             (Phase 2)
    └── AIServiceError              (Phase 4)

Usage::

    from backend.core.exceptions import RecordNotFoundError

    raise RecordNotFoundError("well", identifier="A-01")
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class QlSADError(Exception):
    """
    Base exception for all QlSAD application errors.

    Attributes:
        message:  Human-readable description.
        code:     Short machine-readable error code (snake_case).
        details:  Optional dictionary with additional context.
    """

    code: str = "qlsad_error"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"message={self.message!r}, "
            f"code={self.code!r}, "
            f"details={self.details!r})"
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ConfigurationError(QlSADError):
    """Raised when required configuration is missing or invalid."""
    code = "configuration_error"


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

class DatabaseError(QlSADError):
    """Raised on database operation failures."""
    code = "database_error"


class RecordNotFoundError(DatabaseError):
    """Raised when a requested database record does not exist."""
    code = "record_not_found"

    def __init__(self, resource: str, identifier: Any) -> None:
        super().__init__(
            f"{resource} not found: {identifier!r}",
            details={"resource": resource, "identifier": str(identifier)},
        )


class DuplicateRecordError(DatabaseError):
    """Raised on unique-constraint violations."""
    code = "duplicate_record"

    def __init__(self, resource: str, field: str, value: Any) -> None:
        super().__init__(
            f"Duplicate {resource}: {field}={value!r}",
            details={"resource": resource, "field": field, "value": str(value)},
        )


# ---------------------------------------------------------------------------
# Service layer
# ---------------------------------------------------------------------------

class ServiceError(QlSADError):
    """Raised when a service-level operation fails."""
    code = "service_error"


class ExternalServiceError(ServiceError):
    """Raised when an upstream external service (Azure, etc.) fails."""
    code = "external_service_error"

    def __init__(self, service: str, reason: str) -> None:
        super().__init__(
            f"External service error [{service}]: {reason}",
            details={"service": service, "reason": reason},
        )


# ---------------------------------------------------------------------------
# Geological domain (stubs — implemented fully in Phase 3 / 5)
# ---------------------------------------------------------------------------

class GeologicalError(QlSADError):
    """Base for all geological domain errors."""
    code = "geological_error"


class LASParseError(GeologicalError):
    """Raised when a LAS well-log file cannot be parsed. (Phase 3)"""
    code = "las_parse_error"

    def __init__(self, filename: str, reason: str) -> None:
        super().__init__(
            f"Failed to parse LAS file '{filename}': {reason}",
            details={"filename": filename, "reason": reason},
        )


class SeismicParseError(GeologicalError):
    """Raised when a SEG-Y seismic file cannot be parsed. (Phase 5)"""
    code = "seismic_parse_error"

    def __init__(self, filename: str, reason: str) -> None:
        super().__init__(
            f"Failed to parse SEG-Y file '{filename}': {reason}",
            details={"filename": filename, "reason": reason},
        )


class PetrophysicsError(GeologicalError):
    """Raised on invalid petrophysical calculation inputs. (Phase 3)"""
    code = "petrophysics_error"


class FormationNotFoundError(GeologicalError):
    """Raised when a formation name is not found in the regional database. (Phase 3)"""
    code = "formation_not_found"

    def __init__(self, formation_name: str, basin: str) -> None:
        super().__init__(
            f"Formation '{formation_name}' not found in {basin} database",
            details={"formation": formation_name, "basin": basin},
        )


# ---------------------------------------------------------------------------
# Document intelligence (Phase 4)
# ---------------------------------------------------------------------------

class DocumentError(QlSADError):
    """Base for document processing errors."""
    code = "document_error"


class PDFExtractionError(DocumentError):
    """Raised when PDF text/data extraction fails. (Phase 4)"""
    code = "pdf_extraction_error"

    def __init__(self, filename: str, reason: str) -> None:
        super().__init__(
            f"PDF extraction failed for '{filename}': {reason}",
            details={"filename": filename, "reason": reason},
        )


# ---------------------------------------------------------------------------
# Enterprise / SharePoint (Phase 2)
# ---------------------------------------------------------------------------

class SharePointError(QlSADError):
    """Raised on SharePoint / Graph API operation failures. (Phase 2)"""
    code = "sharepoint_error"


# ---------------------------------------------------------------------------
# AI service (Phase 4)
# ---------------------------------------------------------------------------

class AIServiceError(QlSADError):
    """Raised when the Azure OpenAI service returns an error. (Phase 4)"""
    code = "ai_service_error"

    def __init__(self, reason: str, *, model: str | None = None) -> None:
        super().__init__(
            f"AI service error: {reason}",
            details={"reason": reason, "model": model or ""},
        )
