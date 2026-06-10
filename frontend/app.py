"""
QlSAD — Streamlit Frontend Entry Point
========================================
Launch with::

    streamlit run frontend/app.py

This module:
  - Configures Streamlit page settings
  - Initialises logging
  - Renders the main landing / home page
  - Provides navigation to sub-pages
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path when running via `streamlit run`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import configure_logging, get_logger

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

configure_logging()
logger = get_logger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Streamlit page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="QlSAD",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**QlSAD** — Libyan Geological Intelligence Platform\n\n"
            "Enterprise subsurface interpretation for Sirte Basin workflows "
            "and North African reservoir systems."
        ),
    },
)

# ---------------------------------------------------------------------------
# Sidebar branding
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="text-align: center; padding: 1rem 0;">
            <h1 style="font-size: 2rem; margin: 0;">
                <span style="font-weight: 300; color: #888;">Qls</span><span style="font-weight: 700;">AD</span>
            </h1>
            <p style="color: #888; font-size: 0.75rem; margin: 0; letter-spacing: 0.1em;">
                GEOLOGICAL INTELLIGENCE PLATFORM
            </p>
        </div>
        <hr style="border-color: #333;" />
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"v{settings.app_version} · {settings.app_env.value.upper()}")
    st.caption(f"Basin: **{settings.default_basin.value}**")

    st.divider()
    st.subheader("Navigation")
    st.page_link("frontend/app.py", label="🏠 Home", icon="🏠")

    # Phase-gated navigation — links will be added as phases are completed
    st.markdown("**Phases**")
    st.caption("📂 Phase 2 — SharePoint: *pending*")
    st.caption("🪨 Phase 3 — LAS / Petrophysics: *pending*")
    st.caption("🤖 Phase 4 — AI Intelligence: *pending*")
    st.caption("🌊 Phase 5 — Seismic: *pending*")
    st.caption("⚡ Phase 6 — Async Processing: *pending*")
    st.caption("📊 Phase 7 — Visualization: *pending*")
    st.caption("☁️ Phase 8 — Azure Deployment: *pending*")


# ---------------------------------------------------------------------------
# Main page content
# ---------------------------------------------------------------------------

col_title, col_badge = st.columns([4, 1])

with col_title:
    st.markdown(
        """
        ## <span style="font-weight: 300">Qls</span>**AD**
        ##### Libyan Geological Intelligence Platform
        """,
        unsafe_allow_html=True,
    )

with col_badge:
    st.markdown(f"`{settings.app_env.value.upper()}`")

st.divider()

# Platform overview
col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown("### 🛢️ Geological Focus")
    st.markdown(
        """
        - **Sirte Basin** — primary workflows
        - **Murzuq Basin** — regional integration
        - **Ghadames Basin** — structural context
        - **Cyrenaica** — carbonate systems
        - **North African** reservoir intelligence
        """
    )

with col_b:
    st.markdown("### ⚙️ Platform Capabilities")
    st.markdown(
        """
        - LAS well-log analysis *(Phase 3)*
        - Petrophysical interpretation *(Phase 3)*
        - SEG-Y seismic workflows *(Phase 5)*
        - AI-assisted geological reasoning *(Phase 4)*
        - SharePoint enterprise search *(Phase 2)*
        """
    )

with col_c:
    st.markdown("### 📋 Build Status")
    phases = [
        ("Phase 1", "Core Architecture", "✅"),
        ("Phase 2", "SharePoint Integration", "🔲"),
        ("Phase 3", "LAS & Petrophysics", "🔲"),
        ("Phase 4", "AI Intelligence", "🔲"),
        ("Phase 5", "Seismic", "🔲"),
        ("Phase 6", "Async Processing", "🔲"),
        ("Phase 7", "Visualization", "🔲"),
        ("Phase 8", "Cloud Deployment", "🔲"),
    ]
    for phase, description, icon in phases:
        st.markdown(f"{icon} **{phase}** — {description}")

st.divider()

# System status
st.subheader("System Configuration")
status_col1, status_col2, status_col3 = st.columns(3)

with status_col1:
    st.metric("Default Basin", settings.default_basin.value)

with status_col2:
    st.metric("Depth Units", settings.default_depth_unit.value)

with status_col3:
    azure_status = "✅ Configured" if settings.azure_configured else "⚠️ Not configured"
    st.metric("Azure Integration", azure_status)

logger.info("streamlit_home_rendered", env=settings.app_env.value)
