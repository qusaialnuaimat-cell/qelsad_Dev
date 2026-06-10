"""
QlSAD AI Geological Intelligence API — Phase 4
=================================================
REST endpoints for AI-assisted geological interpretation,
RAG document Q&A, entity extraction, and report generation.

Endpoints:
  POST /ai/chat            — Direct geological chat completion
  POST /ai/rag/query       — RAG-augmented question answering
  POST /ai/rag/ingest      — Ingest PDF bytes into knowledge base
  POST /ai/extract         — Extract geological entities from text
  POST /ai/summarise       — Summarise geological document text
  POST /ai/report          — Generate technical geological report
  GET  /ai/knowledge-base  — Query knowledge base statistics
"""

from __future__ import annotations
import base64
from typing import Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import StreamingResponse
from backend.config.settings import get_settings
from backend.core.exceptions import AIServiceError, ConfigurationError
from backend.core.logging import get_logger
from backend.schemas.ai import (
    ChatRequest, ChatResponse, RAGQueryRequest, RAGAnswerResponse,
    DocumentIngestionRequest, IngestionResultResponse,
    ExtractionRequest, ReportGenerationRequest,
)

router = APIRouter()
logger = get_logger(__name__)


def _require_ai() -> None:
    settings = get_settings()
    if not settings.openai_configured:
        raise HTTPException(status_code=503, detail={
            "code": "ai_not_configured",
            "message": "Azure OpenAI credentials are not configured. "
                       "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, "
                       "and AZURE_OPENAI_DEPLOYMENT in your .env file.",
        })


# ---------------------------------------------------------------------------
# Direct chat
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse, tags=["AI"],
             summary="Geological AI chat completion")
async def geological_chat(request: ChatRequest) -> ChatResponse:
    _require_ai()
    try:
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.prompts import SYSTEM_GEOLOGICAL_ASSISTANT
        client = get_openai_client()
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        response = await client.chat(
            messages, system=request.system or SYSTEM_GEOLOGICAL_ASSISTANT,
            temperature=request.temperature, max_tokens=request.max_tokens,
        )
        return ChatResponse(
            content=response.content, model=response.model,
            prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens, finish_reason=response.finish_reason,
            latency_s=response.latency_s,
        )
    except (AIServiceError, ConfigurationError) as exc:
        raise HTTPException(status_code=502, detail={"code": exc.code, "message": exc.message})


@router.post("/chat/stream", tags=["AI"], summary="Streaming geological chat")
async def geological_chat_stream(request: ChatRequest) -> StreamingResponse:
    _require_ai()
    from backend.services.ai.client import get_openai_client
    from backend.services.ai.prompts import SYSTEM_GEOLOGICAL_ASSISTANT

    client = get_openai_client()
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    async def _stream():
        async for chunk in client.chat_stream(
            messages, system=request.system or SYSTEM_GEOLOGICAL_ASSISTANT,
            temperature=request.temperature, max_tokens=request.max_tokens,
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------

@router.post("/rag/query", response_model=RAGAnswerResponse, tags=["AI / RAG"],
             summary="Ask a question over the geological knowledge base")
async def rag_query(request: RAGQueryRequest) -> RAGAnswerResponse:
    _require_ai()
    try:
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline, ConversationTurn
        client = get_openai_client()
        embed_svc = EmbeddingService(client)
        pipeline = RAGPipeline(client, embed_svc, top_k=request.top_k)

        history = [ConversationTurn(role=m.role, content=m.content) for m in request.chat_history]
        answer = await pipeline.ask(
            request.question, basin_filter=request.basin_filter,
            formation_filter=request.formation_filter,
            document_type_filter=request.document_type_filter,
            chat_history=history, temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        from backend.schemas.ai import RAGSourceResponse
        sources = [RAGSourceResponse(**s) for s in answer.sources]
        return RAGAnswerResponse(
            text=answer.text, sources=sources,
            retrieved_count=answer.retrieved_count,
            prompt_tokens=answer.prompt_tokens, completion_tokens=answer.completion_tokens,
            model=answer.model, latency_s=answer.latency_s,
        )
    except (AIServiceError, ConfigurationError) as exc:
        raise HTTPException(status_code=502, detail={"code": exc.code, "message": exc.message})


@router.post("/rag/ingest", tags=["AI / RAG"], summary="Ingest a PDF document into the knowledge base")
async def ingest_pdf(
    file: UploadFile = File(...),
    max_pages: int | None = Query(default=None),
    async_processing: bool = Query(default=False),
) -> dict[str, Any]:
    _require_ai()
    content = await file.read()
    filename = file.filename or "document.pdf"

    if async_processing:
        try:
            from backend.workers.tasks.rag_tasks import ingest_document_rag_task
            from backend.workers.celery_app import QUEUE_RAG
            b64 = base64.b64encode(content).decode()
            result = ingest_document_rag_task.apply_async(
                args=[b64, filename], kwargs={"max_pages": max_pages}, queue=QUEUE_RAG,
            )
            return {"task_id": result.id, "status": "submitted", "filename": filename}
        except Exception as exc:
            logger.warning("celery_unavailable", error=str(exc))

    try:
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline
        client = get_openai_client()
        embed_svc = EmbeddingService(client)
        pipeline = RAGPipeline(client, embed_svc)
        result = await pipeline.ingest_pdf(content, filename=filename, max_pages=max_pages)
        return {"status": "success", "filename": result.filename,
                "document_type": result.document_type, "chunks_stored": result.chunks_stored,
                "page_count": result.page_count, "warnings": result.warnings}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

@router.post("/extract", tags=["AI"], summary="Extract geological entities from text")
async def extract_entities(request: ExtractionRequest) -> dict[str, Any]:
    _require_ai()
    try:
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.prompts import build_extraction_prompt
        client = get_openai_client()
        system, user = build_extraction_prompt(request.text, extraction_type=request.extraction_type)
        result = await client.chat_json(
            [{"role": "user", "content": user}], system=system, temperature=0.1,
        )
        return {"status": "success", "extraction_type": request.extraction_type, "entities": result}
    except (AIServiceError, ConfigurationError) as exc:
        raise HTTPException(status_code=502, detail={"code": exc.code, "message": exc.message})


# ---------------------------------------------------------------------------
# Summarisation
# ---------------------------------------------------------------------------

@router.post("/summarise", tags=["AI"], summary="Summarise a geological document")
async def summarise_document(
    file: UploadFile = File(...),
    doc_type: str = Query(default="geological_report",
                           description="geological_report | las_welllog"),
) -> dict[str, Any]:
    _require_ai()
    from backend.services.ai.client import get_openai_client
    from backend.services.ai.prompts import SUMMARISE_GEOLOGICAL_REPORT_SYSTEM

    content = await file.read()
    filename = file.filename or "document.pdf"
    text = ""

    if filename.lower().endswith(".pdf"):
        try:
            from backend.services.pdf.extractor import PDFExtractor
            extractor = PDFExtractor()
            extraction = extractor.extract(content, filename=filename, max_pages=20)
            text = extraction.full_text[:15_000]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"PDF extraction failed: {exc}")
    else:
        text = content.decode("utf-8", errors="replace")[:15_000]

    client = get_openai_client()
    response = await client.chat(
        [{"role": "user", "content": f"Summarise this document:\n\n{text}"}],
        system=SUMMARISE_GEOLOGICAL_REPORT_SYSTEM, temperature=0.3, max_tokens=2000,
    )
    return {"status": "success", "filename": filename, "summary": response.content,
            "tokens_used": response.total_tokens}


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

@router.post("/report", tags=["AI"], summary="Generate a formal geological technical report")
async def generate_report(request: ReportGenerationRequest) -> dict[str, Any]:
    _require_ai()
    try:
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.prompts import build_report_prompt
        client = get_openai_client()
        system, user = build_report_prompt(
            request.report_type, request.well_data,
            petrophysical_data=request.petrophysical_data,
            reservoir_data=request.reservoir_data,
        )
        response = await client.chat(
            [{"role": "user", "content": user}],
            system=system, temperature=0.3, max_tokens=3000,
        )
        return {"status": "success", "report_type": request.report_type,
                "report": response.content, "tokens_used": response.total_tokens}
    except (AIServiceError, ConfigurationError) as exc:
        raise HTTPException(status_code=502, detail={"code": exc.code, "message": exc.message})


# ---------------------------------------------------------------------------
# Knowledge base stats
# ---------------------------------------------------------------------------

@router.get("/knowledge-base", tags=["AI / RAG"],
            summary="Knowledge base statistics")
async def knowledge_base_stats() -> dict[str, Any]:
    try:
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        client = get_openai_client()
        svc = EmbeddingService(client)
        return {
            "memory_index_chunks": svc.memory_index_size,
            "openai_configured": get_settings().openai_configured,
        }
    except Exception as exc:
        return {"error": str(exc), "openai_configured": get_settings().openai_configured}
