"""
QlSAD AI Geological Assistant — Streamlit Page (Phase 4)
===========================================================
Full-featured AI assistant providing:
  - Conversational geological Q&A (streaming)
  - RAG-augmented document search
  - PDF document ingestion into the knowledge base
  - Geological entity extraction from text/documents
  - Petrophysical interpretation assistant
  - Technical report generation
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
import json
from typing import Any

import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AI Assistant — QlSAD", page_icon="🤖", layout="wide")

# ---------------------------------------------------------------------------
# Azure OpenAI availability check
# ---------------------------------------------------------------------------
if not settings.openai_configured:
    st.error(
        "⚠️ **Azure OpenAI Not Configured**\n\n"
        "Set `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, and "
        "`AZURE_OPENAI_DEPLOYMENT` in your `.env` file.",
        icon="🔐",
    )
    st.info(
        "Once configured, this page provides:\n"
        "- Geological chat assistant with Sirte Basin knowledge\n"
        "- RAG-augmented document Q&A\n"
        "- Entity extraction from well reports\n"
        "- Petrophysical interpretation\n"
        "- Technical report generation",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "rag_mode" not in st.session_state:
    st.session_state["rag_mode"] = False

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
## 🤖 AI Geological Assistant
##### Sirte Basin intelligence · RAG document Q&A · Entity extraction
""")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🤖 AI Settings")
    mode = st.radio("Mode", ["💬 Direct Chat", "📚 RAG Document Q&A"], key="ai_mode")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    max_tokens = st.slider("Max tokens", 256, 3000, 1200, 128)

    st.divider()
    st.markdown("### 🌍 Geological Context")
    basin_filter = st.selectbox("Basin filter", ["Any", "SIRTE", "MURZUQ", "GHADAMES"])
    formation_filter = st.text_input("Formation filter", placeholder="e.g. Zelten")

    st.divider()
    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state["chat_history"] = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_chat, tab_ingest, tab_extract, tab_report = st.tabs([
    "💬 Chat", "📁 Ingest Documents", "🔍 Entity Extraction", "📄 Report Generation"
])

# ============================================================
# TAB 1 — CHAT
# ============================================================
with tab_chat:
    use_rag = "RAG" in mode

    # Display chat history
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"- **{src.get('source', 'Unknown')}** "
                            f"(p.{src.get('page', '?')}) — "
                            f"score: {src.get('score', 0):.3f}"
                        )

    # Chat input
    user_input = st.chat_input(
        "Ask a geological question…",
        key="chat_input",
    )

    if user_input:
        # Add user message to history
        st.session_state["chat_history"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate response
        with st.chat_message("assistant"):
            response_container = st.empty()
            sources_list = []

            try:
                from backend.services.ai.client import get_openai_client
                from backend.services.ai.prompts import SYSTEM_GEOLOGICAL_ASSISTANT

                client = get_openai_client()
                messages = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state["chat_history"]
                ]

                if use_rag:
                    # RAG mode — retrieve context first
                    from backend.services.ai.embeddings import EmbeddingService
                    from backend.services.rag.pipeline import RAGPipeline, ConversationTurn

                    embed_svc = EmbeddingService(client)
                    pipeline = RAGPipeline(client, embed_svc)

                    history = [
                        ConversationTurn(role=m["role"], content=m["content"])
                        for m in st.session_state["chat_history"][:-1]
                    ]
                    b_filter = None if basin_filter == "Any" else basin_filter
                    f_filter = formation_filter.strip() or None

                    with st.spinner("🔍 Searching knowledge base…"):
                        answer = asyncio.run(pipeline.ask(
                            user_input,
                            basin_filter=b_filter, formation_filter=f_filter,
                            chat_history=history, temperature=temperature,
                            max_tokens=max_tokens,
                        ))
                    response_container.markdown(answer.text)
                    sources_list = answer.sources

                    if sources_list:
                        with st.expander(f"📚 Sources used ({len(sources_list)})"):
                            for src in sources_list:
                                st.markdown(
                                    f"- **{src.get('source', 'Unknown')}** "
                                    f"(p.{src.get('page', '?')}, §{src.get('section', '—')}) "
                                    f"— score: {src.get('score', 0):.3f}"
                                )
                    full_response = answer.text

                else:
                    # Direct streaming chat
                    full_response = ""
                    with st.spinner(""):
                        chunks = []
                        async def _stream():
                            async for chunk in client.chat_stream(
                                messages[:-1] + [{"role": "user", "content": user_input}],
                                system=SYSTEM_GEOLOGICAL_ASSISTANT,
                                temperature=temperature,
                                max_tokens=max_tokens,
                            ):
                                chunks.append(chunk)
                        asyncio.run(_stream())
                    full_response = "".join(chunks)
                    response_container.markdown(full_response)

                st.session_state["chat_history"].append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources_list,
                })

            except Exception as exc:
                err_msg = f"❌ Error: {exc}"
                response_container.error(err_msg)
                st.session_state["chat_history"].append({"role": "assistant", "content": err_msg})


# ============================================================
# TAB 2 — DOCUMENT INGESTION
# ============================================================
with tab_ingest:
    st.subheader("📁 Ingest Geological Documents into Knowledge Base")
    st.caption("Upload PDF reports to add them to the RAG search index.")

    col_upload, col_info = st.columns([2, 1])

    with col_upload:
        uploaded_pdfs = st.file_uploader(
            "Upload PDF documents", type=["pdf"],
            accept_multiple_files=True,
        )
        max_pages_inp = st.number_input("Max pages per document (0 = all)", 0, 500, 0)
        ingest_btn = st.button("📥 Ingest to Knowledge Base", type="primary")

    with col_info:
        st.markdown("**Supported document types:**")
        st.markdown("""
        - Well completion reports
        - Formation evaluation reports
        - Core analysis reports
        - Seismic interpretation reports
        - DST test results
        - Geological studies
        """)

    if ingest_btn and uploaded_pdfs:
        from backend.services.ai.client import get_openai_client
        from backend.services.ai.embeddings import EmbeddingService
        from backend.services.rag.pipeline import RAGPipeline

        progress_bar = st.progress(0)
        status_area = st.empty()

        for i, pdf_file in enumerate(uploaded_pdfs):
            pct = int((i / len(uploaded_pdfs)) * 100)
            progress_bar.progress(pct)
            status_area.info(f"Processing {pdf_file.name}…")

            try:
                content = pdf_file.read()
                max_pg = int(max_pages_inp) or None

                client = get_openai_client()
                embed_svc = EmbeddingService(client)
                pipeline = RAGPipeline(client, embed_svc)

                result = asyncio.run(
                    pipeline.ingest_pdf(content, filename=pdf_file.name, max_pages=max_pg)
                )

                st.success(
                    f"✅ **{pdf_file.name}** — "
                    f"Type: {result.document_type} | "
                    f"Pages: {result.page_count} | "
                    f"Chunks: {result.chunks_stored}"
                )
                if result.geological_context:
                    ctx = result.geological_context
                    if ctx.get("basins"):
                        st.caption(f"  Basins detected: {', '.join(ctx['basins'])}")
                    if ctx.get("formations"):
                        st.caption(f"  Formations: {', '.join(ctx['formations'][:5])}")

            except Exception as exc:
                st.error(f"❌ Failed to ingest **{pdf_file.name}**: {exc}")

        progress_bar.progress(100)
        status_area.success(f"✅ Ingested {len(uploaded_pdfs)} document(s)")


# ============================================================
# TAB 3 — ENTITY EXTRACTION
# ============================================================
with tab_extract:
    st.subheader("🔍 Geological Entity Extraction")
    st.caption("Extract structured geological data from report text.")

    extraction_type = st.selectbox(
        "Extraction type",
        ["entities", "reservoir_summary", "dst_results"],
        format_func=lambda x: {
            "entities": "All Geological Entities",
            "reservoir_summary": "Reservoir Summary",
            "dst_results": "DST Test Results",
        }[x],
    )

    input_method = st.radio("Input method", ["Paste text", "Upload PDF"], horizontal=True)

    doc_text = ""
    if input_method == "Paste text":
        doc_text = st.text_area(
            "Paste geological report text",
            height=250,
            placeholder="Paste text from a well completion report, formation evaluation, or DST report…",
        )
    else:
        ext_pdf = st.file_uploader("Upload PDF for extraction", type=["pdf"], key="extract_pdf")
        if ext_pdf:
            with st.spinner("Extracting text from PDF…"):
                try:
                    from backend.services.pdf.extractor import PDFExtractor
                    extractor = PDFExtractor()
                    ext_result = extractor.extract(ext_pdf.read(), filename=ext_pdf.name, max_pages=10)
                    doc_text = ext_result.full_text[:15_000]
                    st.success(f"✅ Extracted {ext_result.total_words:,} words from {ext_result.page_count} pages")
                    with st.expander("Preview extracted text"):
                        st.text(doc_text[:2000])
                except Exception as exc:
                    st.error(f"PDF extraction failed: {exc}")

    if st.button("🔍 Extract Entities", type="primary") and doc_text.strip():
        with st.spinner("Extracting geological entities…"):
            try:
                from backend.services.ai.client import get_openai_client
                from backend.services.ai.prompts import build_extraction_prompt

                client = get_openai_client()
                system, user = build_extraction_prompt(doc_text, extraction_type=extraction_type)
                result = asyncio.run(
                    client.chat_json([{"role": "user", "content": user}],
                                     system=system, temperature=0.1)
                )
                st.success("✅ Extraction complete")
                st.json(result)

                # Highlight key findings
                if extraction_type == "entities":
                    col_w, col_f, col_t = st.columns(3)
                    wells = result.get("wells", [])
                    formations = result.get("formations", [])
                    test_results = result.get("test_results", [])
                    col_w.metric("Wells found", len(wells))
                    col_f.metric("Formations", len(formations))
                    col_t.metric("DST results", len(test_results))

                    if result.get("petrophysical_values"):
                        st.subheader("Petrophysical Values")
                        import pandas as pd
                        df_pv = pd.DataFrame(result["petrophysical_values"])
                        st.dataframe(df_pv, use_container_width=True, hide_index=True)

            except Exception as exc:
                st.error(f"Extraction failed: {exc}")


# ============================================================
# TAB 4 — REPORT GENERATION
# ============================================================
with tab_report:
    st.subheader("📄 Technical Report Generation")
    st.caption("Generate formal geological reports from petrophysical results.")

    report_type = st.selectbox(
        "Report type",
        ["well_petrophysical", "formation_review"],
        format_func=lambda x: {
            "well_petrophysical": "Well Petrophysical Evaluation",
            "formation_review": "Formation Review Note",
        }[x],
    )

    col_wd, col_pd = st.columns(2)

    with col_wd:
        st.markdown("**Well Data**")
        well_name_r = st.text_input("Well name", placeholder="e.g. A1-NC174", key="rep_well")
        field_r = st.text_input("Field name", placeholder="e.g. Zelten", key="rep_field")
        formation_r = st.text_input("Formation", placeholder="e.g. Zelten Carbonate")
        operator_r = st.text_input("Operator", placeholder="e.g. NOC Libya")
        td_r = st.number_input("Total depth (m)", 0.0, 10000.0, 3500.0)
        basin_r = st.selectbox("Basin", ["SIRTE", "MURZUQ", "GHADAMES"], key="rep_basin")

    with col_pd:
        st.markdown("**Reservoir Data (optional)**")
        gross_r = st.number_input("Gross thickness (m)", 0.0, 1000.0, 45.0)
        net_r = st.number_input("Net pay (m)", 0.0, 1000.0, 18.5)
        phie_r = st.number_input("Avg PHIE (fraction)", 0.0, 0.5, 0.12, 0.01)
        sw_r = st.number_input("Avg Sw (fraction)", 0.0, 1.0, 0.35, 0.01)
        perm_r = st.number_input("Avg perm (mD)", 0.0, 10000.0, 25.0)
        sw_method_r = st.selectbox("Sw method", ["Archie", "Simandoux", "Indonesian"])

    if st.button("📝 Generate Report", type="primary") and well_name_r:
        with st.spinner("Generating technical report…"):
            try:
                from backend.services.ai.client import get_openai_client
                from backend.services.ai.prompts import build_report_prompt

                well_data = {
                    "well_name": well_name_r, "field": field_r,
                    "formation": formation_r, "operator": operator_r,
                    "total_depth_m": td_r, "basin": basin_r,
                }
                petro_data = {
                    "gross_thickness_m": gross_r, "net_pay_m": net_r,
                    "avg_phie": phie_r, "avg_sw": sw_r,
                    "avg_perm_md": perm_r, "sw_method": sw_method_r,
                } if any([gross_r, net_r, phie_r]) else None

                client = get_openai_client()
                system, user = build_report_prompt(
                    report_type, well_data, petrophysical_data=petro_data
                )
                response = asyncio.run(
                    client.chat([{"role": "user", "content": user}],
                                system=system, temperature=0.3, max_tokens=3000)
                )

                st.success(f"✅ Report generated ({response.total_tokens} tokens)")
                st.markdown("---")
                st.markdown(response.content)

                st.download_button(
                    label="⬇️ Download Report (.md)",
                    data=response.content,
                    file_name=f"{well_name_r or 'report'}_{report_type}.md",
                    mime="text/markdown",
                )

            except Exception as exc:
                st.error(f"Report generation failed: {exc}")
