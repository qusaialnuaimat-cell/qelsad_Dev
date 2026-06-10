"""QlSAD AI & RAG Pydantic Schemas."""

from __future__ import annotations
from typing import Any
from pydantic import Field
from backend.schemas.base import RequestSchema, ResponseSchema


class ChatMessage(RequestSchema):
    role: str = Field(description="user | assistant | system")
    content: str = Field(min_length=1, max_length=32_000)


class ChatRequest(RequestSchema):
    messages: list[ChatMessage]
    system: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1500, ge=50, le=4096)
    stream: bool = False


class ChatResponse(ResponseSchema):
    content: str; model: str
    prompt_tokens: int; completion_tokens: int; total_tokens: int
    finish_reason: str = ""; latency_s: float = 0.0


class RAGQueryRequest(RequestSchema):
    question: str = Field(min_length=3, max_length=2048)
    basin_filter: str | None = None
    formation_filter: str | None = None
    document_type_filter: str | None = None
    top_k: int = Field(default=8, ge=1, le=30)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1500, ge=100, le=4096)
    chat_history: list[ChatMessage] = []


class RAGSourceResponse(ResponseSchema):
    source: str; page: int | None = None; section: str = ""
    formation: str | None = None; basin: str | None = None
    score: float; rank: int


class RAGAnswerResponse(ResponseSchema):
    text: str
    sources: list[RAGSourceResponse]
    retrieved_count: int
    prompt_tokens: int = 0; completion_tokens: int = 0
    model: str = ""; latency_s: float = 0.0


class DocumentIngestionRequest(RequestSchema):
    filename: str = Field(min_length=1, max_length=512)
    max_pages: int | None = Field(default=None, ge=1, le=500)


class IngestionResultResponse(ResponseSchema):
    filename: str; document_type: str; page_count: int
    chunks_stored: int; tables_extracted: int
    ocr_pages: list[int] = []
    geological_context: dict[str, Any] = {}
    classification_confidence: float = 0.0
    warnings: list[str] = []


class GeologicalEntityResponse(ResponseSchema):
    wells: list[dict] = []; formations: list[dict] = []
    fields: list[dict] = []; depth_intervals: list[dict] = []
    fluid_contacts: list[dict] = []; petrophysical_values: list[dict] = []
    test_results: list[dict] = []; basin_mentions: list[str] = []
    coordinates: list[dict] = []; seismic_surveys: list[dict] = []


class ExtractionRequest(RequestSchema):
    text: str = Field(min_length=10, max_length=40_000)
    extraction_type: str = Field(default="entities",
                                  description="entities | reservoir_summary | dst_results")


class ReportGenerationRequest(RequestSchema):
    report_type: str = Field(default="well_petrophysical",
                              description="well_petrophysical | formation_review")
    well_data: dict[str, Any] = {}
    petrophysical_data: dict[str, Any] | None = None
    reservoir_data: dict[str, Any] | None = None


class FilenameClassifyRequest(RequestSchema):
    filename: str = Field(min_length=1, max_length=512)
