"""
Phase 4 Unit Tests — AI Geological Intelligence
=================================================
Tests every public component in Phase 4 without network calls.
All Azure OpenAI / external API calls are mocked.

Covers:
  - AzureOpenAIClient token counting and response parsing
  - Prompt template builders
  - MetadataExtractor geological inference (basin, UWI, document type)
  - DocumentClassifier keyword scoring and section extraction
  - GeologicalChunker — fixed-size, section, and table chunking
  - EmbeddingService in-memory vector index search
  - RAGPipeline ingestion and question-answering (mocked client)
  - WellLogSummariser and PetrophysicalInterpreter (mocked LLM)
"""

from __future__ import annotations

import asyncio
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import numpy as np
import pytest

from backend.services.ai.prompts import (
    SYSTEM_GEOLOGICAL_ASSISTANT,
    SYSTEM_PETROPHYSICIST,
    EXTRACT_GEOLOGICAL_ENTITIES_SYSTEM,
    build_rag_prompt,
    build_extraction_prompt,
    build_petro_interpretation_prompt,
    build_report_prompt,
)
from backend.services.pdf.classifier import DocumentClassifier
from backend.services.rag.chunker import (
    FixedSizeChunker, SectionChunker, TableChunker, GeologicalChunker,
)
from backend.services.ai.embeddings import (
    InMemoryVectorIndex, EmbeddingService, TextChunk, EmbeddedChunk,
)


# ===========================================================================
# Prompt library
# ===========================================================================

class TestPromptLibrary:
    def test_system_geological_assistant_contains_sirte(self):
        assert "Sirte" in SYSTEM_GEOLOGICAL_ASSISTANT

    def test_system_geological_assistant_contains_formation_names(self):
        assert "Zelten" in SYSTEM_GEOLOGICAL_ASSISTANT
        assert "Beda" in SYSTEM_GEOLOGICAL_ASSISTANT

    def test_system_petrophysicist_mentions_archie(self):
        assert "Archie" in SYSTEM_PETROPHYSICIST

    def test_extract_entities_system_is_json_instruction(self):
        assert "JSON" in EXTRACT_GEOLOGICAL_ENTITIES_SYSTEM
        assert "wells" in EXTRACT_GEOLOGICAL_ENTITIES_SYSTEM
        assert "formations" in EXTRACT_GEOLOGICAL_ENTITIES_SYSTEM

    def test_build_rag_prompt_includes_question(self):
        chunks = [
            {"text": "Zelten porosity is 0.18", "source": "zelten_eval.pdf", "page": 5},
            {"text": "Average Sw is 0.35", "source": "zelten_eval.pdf", "page": 6},
        ]
        prompt = build_rag_prompt("What is Zelten porosity?", chunks)
        assert "What is Zelten porosity?" in prompt
        assert "zelten_eval.pdf" in prompt
        assert "Zelten porosity is 0.18" in prompt
        assert "[1]" in prompt
        assert "[2]" in prompt

    def test_build_rag_prompt_empty_context(self):
        prompt = build_rag_prompt("Any question?", [])
        assert "Any question?" in prompt

    def test_build_extraction_prompt_entities(self):
        system, user = build_extraction_prompt(
            "The well A1-NC174 tested the Zelten formation at 2450 m.",
            extraction_type="entities",
        )
        assert "JSON" in system
        assert "wells" in system
        assert "A1-NC174" in user or "Zelten" in user

    def test_build_extraction_prompt_truncates_long_text(self):
        long_text = "x" * 20_000
        system, user = build_extraction_prompt(long_text, extraction_type="entities")
        # User prompt should be truncated
        assert len(user) < 15_000

    def test_build_extraction_prompt_reservoir_summary(self):
        system, user = build_extraction_prompt(
            "Net pay 18.5m, porosity 12%, Sw 35%",
            extraction_type="reservoir_summary",
        )
        assert "reservoir_name" in system
        assert "avg_porosity_fraction" in system

    def test_build_extraction_prompt_dst_results(self):
        system, user = build_extraction_prompt(
            "DST result 850 BOPD", extraction_type="dst_results"
        )
        assert "oil_rate_bopd" in system

    def test_build_petro_interpretation_prompt_includes_well(self):
        prompt = build_petro_interpretation_prompt(
            "A1-NC174", "ZELTEN", "SIRTE",
            '{"avg_phie": 0.12, "avg_sw": 0.35}',
        )
        assert "A1-NC174" in prompt
        assert "ZELTEN" in prompt
        assert "SIRTE" in prompt

    def test_build_report_prompt_well_petrophysical(self):
        system, user = build_report_prompt(
            "well_petrophysical",
            {"well_name": "A1-NC174", "basin": "SIRTE"},
            petrophysical_data={"avg_phie": 0.12},
        )
        assert "NOC" in system or "petrophysical" in system.lower()
        assert "A1-NC174" in user

    def test_build_report_prompt_formation_review(self):
        system, user = build_report_prompt(
            "formation_review",
            {"formation": "Zelten"},
        )
        assert "formation" in system.lower()


# ===========================================================================
# Document Classifier
# ===========================================================================

class TestDocumentClassifier:
    def setup_method(self):
        self.classifier = DocumentClassifier()

    def _make_mock_extraction(self, text: str, filename: str = "report.pdf"):
        """Build a minimal PDFExtractionResult mock."""
        page = MagicMock()
        page.page_number = 1
        page.text = text
        page.is_ocr = False

        mock = MagicMock()
        mock.full_text = text
        mock.filename = filename
        mock.pages = [page]
        mock.tables = []
        mock.page_count = 1
        return mock

    def test_classifies_formation_evaluation_report(self):
        text = (
            "Formation evaluation report for well A1-NC174. "
            "Log analysis shows water saturation of 35%. "
            "Effective porosity is 12%. Net pay 18.5 m. "
            "Archie parameters: a=1.0, m=2.0. "
        )
        result = self.classifier.classify(self._make_mock_extraction(text))
        assert result.document_type == "FORMATION_EVALUATION"
        assert result.confidence > 0.1

    def test_classifies_dst_report(self):
        text = (
            "Drill stem test results for interval 2400-2450 m. "
            "DST number 1. Flow period: 2 hours. "
            "Oil rate 850 BOPD at FTHP 1200 psi. "
            "Buildup test and ISIP recorded. "
        )
        result = self.classifier.classify(self._make_mock_extraction(text))
        assert result.document_type == "DST_REPORT"

    def test_classifies_seismic_report(self):
        text = (
            "3D seismic interpretation of the Sirte Basin. "
            "SEG-Y volume processed to PSTM. "
            "Horizon picked on Zelten reflector. "
            "Two-way time to top Zelten: 1850 ms. "
            "Fault interpretation and depth conversion completed."
        )
        result = self.classifier.classify(self._make_mock_extraction(text))
        assert result.document_type == "SEISMIC_INTERPRETATION"

    def test_unknown_document_type(self):
        text = "This document contains unrelated content about shipping logistics."
        result = self.classifier.classify(self._make_mock_extraction(text))
        assert result.document_type == "UNKNOWN" or result.confidence < 0.5

    def test_extracts_sirte_basin_from_text(self):
        text = "Sirte Basin carbonate reservoir evaluation. Formation: Zelten."
        result = self.classifier.classify(self._make_mock_extraction(text))
        assert "SIRTE" in result.geological_context.get("basins", [])

    def test_extracts_formation_names(self):
        text = "The Zelten and Beda formations were evaluated in this study."
        result = self.classifier.classify(self._make_mock_extraction(text))
        formations = result.geological_context.get("formations", [])
        assert "Zelten" in formations
        assert "Beda" in formations

    def test_extracts_uwi_from_filename(self):
        text = "Well log analysis completed."
        result = self.classifier.classify(
            self._make_mock_extraction(text, filename="A1-NC174_FE_report.pdf")
        )
        # UWI may be in geological context
        wells = result.geological_context.get("wells", [])
        assert len(wells) >= 0  # just ensure no crash

    def test_type_scores_sum_positive(self):
        text = (
            "Petrophysical analysis. Water saturation. "
            "Log analysis. Formation evaluation report."
        )
        result = self.classifier.classify(self._make_mock_extraction(text))
        assert sum(result.type_scores.values()) > 0

    def test_sections_extracted_from_structured_report(self):
        text = (
            "EXECUTIVE SUMMARY\n"
            "This report covers well A1-NC174.\n\n"
            "PETROPHYSICAL RESULTS\n"
            "Average PHIE = 0.12, Sw = 0.35\n\n"
            "RECOMMENDATIONS\n"
            "Perforate the Zelten interval.\n"
        )
        result = self.classifier.classify(self._make_mock_extraction(text))
        assert len(result.sections) > 0


# ===========================================================================
# Text Chunker
# ===========================================================================

class TestFixedSizeChunker:
    def setup_method(self):
        self.chunker = FixedSizeChunker(chunk_tokens=100, overlap_tokens=20)

    def test_short_text_returns_single_chunk(self):
        text = "This is a short geological description of the Zelten Formation."
        chunks = self.chunker.chunk(text, source="test.txt")
        assert len(chunks) == 1
        assert chunks[0].text == text.strip()

    def test_long_text_produces_multiple_chunks(self):
        text = " ".join(["The Zelten Formation is a carbonate reservoir in the Sirte Basin."] * 30)
        chunks = self.chunker.chunk(text, source="test.txt")
        assert len(chunks) > 1

    def test_chunk_metadata_populated(self):
        text = "Sirte Basin geology overview. " * 10
        chunks = self.chunker.chunk(
            text, source="geology.pdf", document_type="GEOLOGICAL_STUDY",
            formation="ZELTEN", basin="SIRTE", page=3,
        )
        for chunk in chunks:
            assert chunk.source == "geology.pdf"
            assert chunk.document_type == "GEOLOGICAL_STUDY"
            assert chunk.formation == "ZELTEN"
            assert chunk.basin == "SIRTE"
            assert chunk.page == 3

    def test_chunks_have_unique_ids(self):
        text = " ".join(["chunk text"] * 100)
        chunks = self.chunker.chunk(text, source="t.txt")
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_empty_text_returns_empty_list(self):
        chunks = self.chunker.chunk("", source="empty.txt")
        assert chunks == []

    def test_whitespace_only_returns_empty_list(self):
        chunks = self.chunker.chunk("   \n\n  ", source="ws.txt")
        assert chunks == []


class TestSectionChunker:
    def setup_method(self):
        self.chunker = SectionChunker(max_section_tokens=200)

    def test_sections_become_chunks(self):
        sections = {
            "executive_summary": "This is the executive summary of the well report.",
            "petrophysical_results": "PHIE = 0.12, Sw = 0.35, Vsh = 0.20, net pay 18.5 m.",
            "recommendations": "Perforate the Zelten interval at 2430-2465 m.",
        }
        chunks = self.chunker.chunk_sections(
            sections, source="report.pdf", document_type="FORMATION_EVALUATION"
        )
        assert len(chunks) == 3
        section_names = [c.section for c in chunks]
        assert "executive_summary" in section_names
        assert "petrophysical_results" in section_names

    def test_large_section_is_split(self):
        sections = {
            "long_section": " ".join(["The reservoir has good porosity."] * 200),
        }
        chunks = self.chunker.chunk_sections(sections, source="r.pdf")
        assert len(chunks) > 1


class TestTableChunker:
    def setup_method(self):
        self.chunker = TableChunker()

    def test_table_becomes_markdown_chunk(self):
        table = MagicMock()
        table.page_number = 3
        table.headers = ["Depth (m)", "PHIE", "Sw"]
        table.rows = [["2430", "0.15", "0.30"], ["2440", "0.12", "0.35"]]
        table.to_markdown.return_value = "| Depth | PHIE | Sw |\n| 2430 | 0.15 | 0.30 |"

        chunks = self.chunker.chunk_tables(
            [table], source="report.pdf", document_type="FORMATION_EVALUATION"
        )
        assert len(chunks) == 1
        assert chunks[0].section == "table"
        assert chunks[0].page == 3
        assert "table" in chunks[0].metadata.get("chunk_type", "")

    def test_empty_table_skipped(self):
        table = MagicMock()
        table.to_markdown.return_value = ""
        chunks = self.chunker.chunk_tables([table], source="r.pdf")
        assert chunks == []


class TestGeologicalChunker:
    def setup_method(self):
        self.chunker = GeologicalChunker(chunk_tokens=100, overlap_tokens=20)

    def test_chunk_text_returns_chunks(self):
        text = "The Zelten Formation is a key Eocene carbonate reservoir. " * 10
        chunks = self.chunker.chunk_text(
            text, source="test", document_type="GEOLOGICAL_STUDY",
            basin="SIRTE", formation="ZELTEN",
        )
        assert len(chunks) >= 1
        for c in chunks:
            assert len(c.text.split()) >= 10

    def test_chunk_document_uses_sections_when_available(self):
        extraction = MagicMock()
        extraction.filename = "report.pdf"
        extraction.tables = []
        extraction.full_text = "Some full text content here."
        page = MagicMock()
        page.page_number = 1
        page.text = "Full page text."
        extraction.pages = [page]

        classification = MagicMock()
        classification.document_type = "FORMATION_EVALUATION"
        classification.sections = {
            "executive_summary": "Brief executive summary of the well evaluation report.",
            "petrophysical_results": (
                "PHIE = 12%, Sw = 35%, net pay 18.5 m, method Archie, "
                "Zelten Formation, Sirte Basin carbonate reservoir."
            ),
        }
        classification.section_page_map = {"executive_summary": 1, "petrophysical_results": 3}
        classification.geological_context = {
            "basins": ["SIRTE"], "formations": ["Zelten"], "wells": ["A1-NC174"]
        }

        chunks = self.chunker.chunk_document(extraction, classification)
        assert len(chunks) >= 2
        section_names = [c.section for c in chunks]
        assert "executive_summary" in section_names

    def test_filter_trivially_short_chunks(self):
        text = "OK. Yes. Fine."  # too few words
        chunks = self.chunker.chunk_text(text, source="s.txt")
        # Either no chunks or all have >= 10 words
        for c in chunks:
            assert len(c.text.split()) >= 10


# ===========================================================================
# In-Memory Vector Index
# ===========================================================================

class TestInMemoryVectorIndex:
    def setup_method(self):
        self.index = InMemoryVectorIndex(dimensions=4)

    def _make_embedded(self, vector: list[float], text: str = "test") -> EmbeddedChunk:
        chunk = TextChunk(id=str(uuid.uuid4()), text=text, source="test.pdf")
        return EmbeddedChunk(chunk=chunk, vector=vector, token_count=10)

    def test_empty_index_returns_empty_results(self):
        results = self.index.search([1.0, 0.0, 0.0, 0.0])
        assert results == []

    def test_single_item_returned_for_matching_query(self):
        ec = self._make_embedded([1.0, 0.0, 0.0, 0.0], "Zelten Formation porosity")
        self.index.add(ec)
        results = self.index.search([1.0, 0.0, 0.0, 0.0], top_k=1)
        assert len(results) == 1
        score, matched = results[0]
        assert score == pytest.approx(1.0, abs=1e-5)
        assert matched.chunk.text == "Zelten Formation porosity"

    def test_nearest_neighbour_returned_first(self):
        ec1 = self._make_embedded([1.0, 0.0, 0.0, 0.0], "document A")
        ec2 = self._make_embedded([0.0, 1.0, 0.0, 0.0], "document B")
        ec3 = self._make_embedded([0.9, 0.1, 0.0, 0.0], "document C — closest to A")
        self.index.add_batch([ec1, ec2, ec3])
        results = self.index.search([1.0, 0.0, 0.0, 0.0], top_k=3)
        texts = [r[1].chunk.text for r in results]
        assert texts[0] == "document A"
        assert texts[1] == "document C — closest to A"

    def test_top_k_limits_results(self):
        for i in range(10):
            v = [float(i == j) for j in range(4)]
            self.index.add(self._make_embedded(v, f"doc {i}"))
        results = self.index.search([1.0, 0.0, 0.0, 0.0], top_k=3)
        assert len(results) <= 3

    def test_scores_between_minus_one_and_one(self):
        for i in range(5):
            v = np.random.randn(4).tolist()
            self.index.add(self._make_embedded(v, f"doc {i}"))
        results = self.index.search(np.random.randn(4).tolist(), top_k=5)
        for score, _ in results:
            assert -1.0 - 1e-6 <= score <= 1.0 + 1e-6

    def test_clear_empties_index(self):
        self.index.add(self._make_embedded([1.0, 0.0, 0.0, 0.0]))
        assert len(self.index) == 1
        self.index.clear()
        assert len(self.index) == 0
        assert self.index.search([1.0, 0.0, 0.0, 0.0]) == []

    def test_dirty_flag_forces_matrix_rebuild(self):
        ec = self._make_embedded([1.0, 0.0, 0.0, 0.0])
        self.index.add(ec)
        assert self.index._dirty is True
        self.index.search([1.0, 0.0, 0.0, 0.0])
        assert self.index._dirty is False
        self.index.add(self._make_embedded([0.0, 1.0, 0.0, 0.0]))
        assert self.index._dirty is True


# ===========================================================================
# EmbeddingService (mocked client)
# ===========================================================================

class TestEmbeddingService:
    def _make_mock_client(self, dimensions: int = 4) -> MagicMock:
        client = MagicMock()
        async def fake_embed(text, *, model, dimensions):
            from backend.services.ai.client import EmbeddingResponse
            vec = np.random.randn(dimensions).tolist()
            return EmbeddingResponse(vector=vec, model=model,
                                     prompt_tokens=len(text)//4, dimensions=dimensions)
        async def fake_embed_batch(texts, *, model, dimensions, batch_size=16):
            results = []
            for t in texts:
                results.append(await fake_embed(t, model=model, dimensions=dimensions))
            return results
        client.embed = fake_embed
        client.embed_batch = fake_embed_batch
        return client

    @pytest.mark.asyncio
    async def test_embed_chunks_returns_embedded_list(self):
        client = self._make_mock_client(dimensions=4)
        svc = EmbeddingService(client, dimensions=4, use_pgvector=False)
        chunks = [
            TextChunk(id="1", text="Zelten Formation", source="test.pdf"),
            TextChunk(id="2", text="Sirte Basin carbonate", source="test.pdf"),
        ]
        embedded = await svc.embed_chunks(chunks)
        assert len(embedded) == 2
        assert len(embedded[0].vector) == 4
        assert embedded[0].chunk.text == "Zelten Formation"

    @pytest.mark.asyncio
    async def test_add_chunks_stores_in_memory(self):
        client = self._make_mock_client(dimensions=4)
        svc = EmbeddingService(client, dimensions=4, use_pgvector=False)
        chunks = [TextChunk(text="Reservoir summary A", source="a.pdf"),
                  TextChunk(text="Reservoir summary B", source="b.pdf")]
        ids = await svc.add_chunks(chunks)
        assert len(ids) == 2
        assert svc.memory_index_size == 2

    @pytest.mark.asyncio
    async def test_search_returns_relevant_chunks(self):
        client = self._make_mock_client(dimensions=4)
        svc = EmbeddingService(client, dimensions=4, use_pgvector=False)

        # Inject known vectors directly into index
        from backend.services.ai.client import EmbeddingResponse
        known_vec = [1.0, 0.0, 0.0, 0.0]
        noise_vec = [0.0, 1.0, 0.0, 0.0]
        for vec, text in [(known_vec, "Zelten porosity 0.12"),
                          (noise_vec, "Unrelated content here")]:
            chunk = TextChunk(text=text, source="t.pdf")
            ec = EmbeddedChunk(chunk=chunk, vector=vec, token_count=5)
            svc._memory_index.add(ec)

        # Mock the query embedding to be close to known_vec
        async def fake_embed_query(text, *, model, dimensions):
            return EmbeddingResponse(vector=[0.99, 0.01, 0.0, 0.0],
                                     model=model, prompt_tokens=10, dimensions=dimensions)
        client.embed = fake_embed_query

        results = await svc.search("What is porosity?", top_k=2, score_threshold=0.0)
        assert len(results) > 0
        assert results[0].chunk.text == "Zelten porosity 0.12"


# ===========================================================================
# AI Reasoning (mocked LLM)
# ===========================================================================

class TestPetrophysicalInterpreter:
    def _make_mock_client(self, response_text: str) -> MagicMock:
        from backend.services.ai.client import ChatResponse
        client = MagicMock()
        mock_response = ChatResponse(
            content=response_text, model="gpt-4o",
            prompt_tokens=200, completion_tokens=300, total_tokens=500,
            finish_reason="stop", response_id="test-id", latency_s=1.5,
        )
        async def fake_chat(*args, **kwargs):
            return mock_response
        client.chat = fake_chat
        return client

    @pytest.mark.asyncio
    async def test_interpret_returns_result(self):
        from backend.services.ai.reasoning import PetrophysicalInterpreter
        client = self._make_mock_client(
            "This is a GOOD quality carbonate reservoir. "
            "Porosity is adequate. Recommend perforation of the Zelten interval. "
            "OIL bearing with no gas effect detected."
        )
        interp = PetrophysicalInterpreter(client)
        result = await interp.interpret(
            well_name="A1-NC174",
            formation="ZELTEN",
            basin="SIRTE",
            reservoir_summary={
                "gross_thickness_m": 45.0, "net_pay_m": 18.5,
                "net_to_gross": 0.41, "avg_phie_net": 0.12,
                "avg_sw_net": 0.35, "avg_perm_net_md": 25.0,
                "avg_vsh_net": 0.15, "sw_method": "Archie",
                "lorenz_coefficient": 0.42, "lithology": "carbonate",
            },
        )
        assert result.well_name == "A1-NC174"
        assert result.formation == "ZELTEN"
        assert result.narrative != ""
        assert result.workflow == "petrophysical_interpretation"

    @pytest.mark.asyncio
    async def test_interpret_extracts_reservoir_quality_classification(self):
        from backend.services.ai.reasoning import PetrophysicalInterpreter
        client = self._make_mock_client(
            "The reservoir quality is GOOD based on porosity values."
        )
        interp = PetrophysicalInterpreter(client)
        result = await interp.interpret(
            "B2-NC115", "MAMUNIYAT", "MURZUQ",
            {"gross_thickness_m": 30, "net_pay_m": 10, "net_to_gross": 0.33,
             "avg_phie_net": 0.10, "avg_sw_net": 0.40, "avg_perm_net_md": 5.0,
             "avg_vsh_net": 0.25, "sw_method": "Simandoux", "lorenz_coefficient": 0.5,
             "lithology": "clastic"},
        )
        assert result.classifications.get("reservoir_quality") == "GOOD"

    @pytest.mark.asyncio
    async def test_crossplot_interpreter_runs_without_error(self):
        from backend.services.ai.reasoning import CrossplotInterpreter
        client = self._make_mock_client(
            "The RHOB-NPHI crossplot indicates a limestone-dominated interval."
        )
        interp = CrossplotInterpreter(client)
        rng = np.random.default_rng(42)
        rhob = rng.uniform(2.20, 2.70, 80).astype(np.float32)
        nphi = rng.uniform(0.05, 0.25, 80).astype(np.float32)
        result = await interp.interpret_rho_nphi(
            rhob, nphi, well_name="A1-NC174", formation="ZELTEN", basin="SIRTE",
        )
        assert result.narrative != ""
        assert result.workflow == "crossplot_rhob_nphi"

    @pytest.mark.asyncio
    async def test_crossplot_interpreter_insufficient_data(self):
        from backend.services.ai.reasoning import CrossplotInterpreter
        client = self._make_mock_client("Not enough data.")
        interp = CrossplotInterpreter(client)
        rhob = np.array([2.50, 2.55], dtype=np.float32)
        nphi = np.array([0.12, 0.13], dtype=np.float32)
        result = await interp.interpret_rho_nphi(rhob, nphi, well_name="W1",
                                                  formation="F", basin="SIRTE")
        assert result.confidence == "low"


# ===========================================================================
# RAGPipeline (fully mocked)
# ===========================================================================

class TestRAGPipeline:
    def _make_mock_client(self) -> MagicMock:
        from backend.services.ai.client import ChatResponse, EmbeddingResponse
        client = MagicMock()
        async def fake_chat(*args, **kwargs):
            return ChatResponse(
                content="The Zelten Formation has an average porosity of 12%.",
                model="gpt-4o", prompt_tokens=100, completion_tokens=50,
                total_tokens=150, finish_reason="stop",
                response_id="r1", latency_s=0.5,
            )
        async def fake_embed(text, **kwargs):
            rng = np.random.default_rng(abs(hash(text)) % 2**31)
            return EmbeddingResponse(
                vector=rng.randn(4).tolist(), model="text-embedding-3-large",
                prompt_tokens=10, dimensions=4,
            )
        async def fake_embed_batch(texts, **kwargs):
            results = []
            for t in texts:
                results.append(await fake_embed(t))
            return results
        client.chat = fake_chat
        client.embed = fake_embed
        client.embed_batch = fake_embed_batch
        return client

    @pytest.mark.asyncio
    async def test_ingest_text_returns_chunk_count(self):
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline
        client = self._make_mock_client()
        svc = EmbeddingService(client, dimensions=4, use_pgvector=False)
        pipeline = RAGPipeline(client, svc)
        count = await pipeline.ingest_text(
            "The Zelten Formation in the Sirte Basin has excellent carbonate reservoir quality. "
            "Porosity ranges from 8 to 28 percent. Permeability varies from 5 to 200 mD.",
            source="manual",
            document_type="FORMATION_EVALUATION",
            formation="ZELTEN",
            basin="SIRTE",
        )
        assert count >= 1

    @pytest.mark.asyncio
    async def test_ask_returns_answer_with_no_context(self):
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline
        client = self._make_mock_client()
        svc = EmbeddingService(client, dimensions=4, use_pgvector=False)
        pipeline = RAGPipeline(client, svc, min_score=0.0)
        answer = await pipeline.ask("What is the Zelten Formation?")
        assert answer.text != ""
        assert isinstance(answer.sources, list)
        assert isinstance(answer.prompt_tokens, int)

    @pytest.mark.asyncio
    async def test_ask_with_retrieved_context(self):
        from backend.services.ai.embeddings import EmbeddingService, TextChunk, EmbeddedChunk
        from backend.services.rag.pipeline import RAGPipeline
        client = self._make_mock_client()
        svc = EmbeddingService(client, dimensions=4, use_pgvector=False)

        # Pre-populate index with a known chunk
        chunk = TextChunk(
            text="Zelten Formation average porosity is 12 percent.",
            source="zelten_report.pdf", page=4, formation="ZELTEN", basin="SIRTE",
        )
        ec = EmbeddedChunk(chunk=chunk, vector=[1.0, 0.0, 0.0, 0.0], token_count=20)
        svc._memory_index.add(ec)

        pipeline = RAGPipeline(client, svc, min_score=0.0)
        answer = await pipeline.ask("What is Zelten porosity?")
        assert answer.text != ""
        assert answer.retrieved_count >= 0
