"""
QlSAD SharePoint Document Browser — Streamlit Page
======================================================
Provides a Streamlit UI for:
  - Browsing SharePoint sites and document libraries
  - Filtering geological documents (LAS, SEG-Y, PDF)
  - Running enterprise full-text and geological search
  - Downloading files directly from SharePoint

Accessed via the sidebar navigation once the app is running.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SharePoint — QlSAD",
    page_icon="📂",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Azure configuration check
# ---------------------------------------------------------------------------

if not settings.azure_configured:
    st.error(
        "⚠️ **Azure Not Configured**\n\n"
        "SharePoint integration requires Azure credentials. "
        "Set the following in your `.env` file:\n"
        "- `AZURE_TENANT_ID`\n"
        "- `AZURE_CLIENT_ID`\n"
        "- `AZURE_CLIENT_SECRET`",
        icon="🔐",
    )
    st.info(
        "Once configured, this page provides:\n"
        "- SharePoint site and drive browsing\n"
        "- Geological document filtering (LAS, SEG-Y, PDF)\n"
        "- Enterprise full-text search\n"
        "- Well document lookup by UWI",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------

st.markdown(
    """
    ## 📂 SharePoint Document Browser
    ##### Enterprise geological document retrieval
    """,
)
st.divider()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_browse, tab_search, tab_wellsearch = st.tabs([
    "📁 Browse Documents",
    "🔍 Enterprise Search",
    "🛢️ Well Documents",
])

# ---------------------------------------------------------------------------
# Tab 1 — Browse
# ---------------------------------------------------------------------------

with tab_browse:
    st.subheader("Browse Document Libraries")

    col_site, col_drive = st.columns(2)

    with col_site:
        site_filter = st.text_input(
            "Site search filter",
            value="*",
            help="Enter a site name or '*' to list all accessible sites.",
        )

    with col_drive:
        geo_only = st.checkbox(
            "Geological files only",
            value=True,
            help="Filter to LAS, SEG-Y, PDF, and spreadsheet files.",
        )

    if st.button("🔄 Load Sites", type="primary"):
        with st.spinner("Connecting to SharePoint..."):
            try:
                import asyncio
                import httpx

                response = httpx.get(
                    f"http://{settings.api_host}:{settings.api_port}"
                    f"{settings.api_prefix}/sharepoint/sites",
                    params={"search": site_filter},
                    timeout=30,
                )
                response.raise_for_status()
                sites = response.json()

                if not sites:
                    st.warning("No sites found. Check your Azure permissions.")
                else:
                    st.session_state["sharepoint_sites"] = sites
                    st.success(f"Found {len(sites)} site(s).")

            except Exception as exc:
                st.error(f"Failed to load sites: {exc}")

    # Site selector
    if "sharepoint_sites" in st.session_state:
        sites = st.session_state["sharepoint_sites"]
        site_names = {s["name"]: s["id"] for s in sites}
        selected_site_name = st.selectbox("Select site", options=list(site_names.keys()))
        selected_site_id = site_names[selected_site_name]

        if st.button("📚 Load Document Libraries"):
            with st.spinner("Loading drives..."):
                try:
                    import httpx
                    response = httpx.get(
                        f"http://{settings.api_host}:{settings.api_port}"
                        f"{settings.api_prefix}/sharepoint/sites/{selected_site_id}/drives",
                        timeout=30,
                    )
                    response.raise_for_status()
                    st.session_state["sharepoint_drives"] = response.json()
                    st.session_state["selected_site_id"] = selected_site_id
                except Exception as exc:
                    st.error(f"Failed to load drives: {exc}")

    # Drive selector + item listing
    if "sharepoint_drives" in st.session_state:
        drives = st.session_state["sharepoint_drives"]
        drive_names = {d["name"]: d["id"] for d in drives}
        selected_drive_name = st.selectbox("Select document library", options=list(drive_names.keys()))
        selected_drive_id = drive_names[selected_drive_name]
        folder_input = st.text_input("Folder path (leave blank for root)", value="")

        if st.button("📄 List Documents"):
            with st.spinner("Loading documents..."):
                try:
                    import httpx
                    params = {
                        "site_id": st.session_state["selected_site_id"],
                        "folder_path": folder_input or "root",
                        "geological_only": geo_only,
                        "limit": 200,
                    }
                    response = httpx.get(
                        f"http://{settings.api_host}:{settings.api_port}"
                        f"{settings.api_prefix}/sharepoint/drives/{selected_drive_id}/items",
                        params=params,
                        timeout=30,
                    )
                    response.raise_for_status()
                    data = response.json()
                    st.session_state["drive_items"] = data["items"]
                    st.session_state["selected_drive_id"] = selected_drive_id
                except Exception as exc:
                    st.error(f"Failed to list items: {exc}")

    # Document table
    if "drive_items" in st.session_state:
        items = st.session_state["drive_items"]
        if items:
            import pandas as pd
            df = pd.DataFrame([
                {
                    "Name": i["name"],
                    "Type": "📁" if i["is_folder"] else "📄",
                    "MIME": i.get("mime_type", "—"),
                    "Size (KB)": round(i["size"] / 1024, 1) if i.get("size") else "—",
                    "Modified": i.get("modified_at", "—")[:10] if i.get("modified_at") else "—",
                    "URL": i["web_url"],
                }
                for i in items
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(f"{len(items)} item(s) shown")
        else:
            st.info("No documents found in this location.")

# ---------------------------------------------------------------------------
# Tab 2 — Enterprise Search
# ---------------------------------------------------------------------------

with tab_search:
    st.subheader("Enterprise Search")
    st.caption("Full-text search across all SharePoint content via Microsoft Search API")

    search_query = st.text_input(
        "Search query",
        placeholder="e.g. Zelten reservoir petrophysics Sirte Basin",
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        doc_type_filter = st.selectbox(
            "Document type",
            options=["Any", "LAS", "SEGY", "REPORT", "SPREADSHEET"],
        )
    with col_b:
        basin_filter = st.selectbox(
            "Basin",
            options=["Any", "SIRTE", "MURZUQ", "GHADAMES", "CYRENAICA"],
        )
    with col_c:
        geo_search = st.checkbox("Use geological query expansion", value=True)

    if st.button("🔍 Search", type="primary") and search_query:
        with st.spinner("Searching SharePoint..."):
            try:
                import httpx
                endpoint = "geological" if geo_search else ""
                url = (
                    f"http://{settings.api_host}:{settings.api_port}"
                    f"{settings.api_prefix}/sharepoint/search"
                    + (f"/{endpoint}" if endpoint else "")
                )
                payload = {
                    "query": search_query,
                    "document_type": None if doc_type_filter == "Any" else doc_type_filter,
                    "basin": None if basin_filter == "Any" else basin_filter,
                    "page_size": 25,
                }
                response = httpx.post(url, json=payload, timeout=30)
                response.raise_for_status()
                results = response.json()

                total = results["total_count"]
                hits = results["results"]
                st.success(f"Found {total} result(s). Showing {len(hits)}.")

                for hit in hits:
                    with st.expander(f"📄 {hit['filename']} — Rank {hit['rank']}"):
                        st.markdown(f"**URL:** [{hit['web_url']}]({hit['web_url']})")
                        if hit.get("summary"):
                            st.markdown(f"**Preview:** {hit['summary']}")
                        cols = st.columns(3)
                        cols[0].metric("Extension", hit.get("file_extension", "—"))
                        cols[1].metric("Modified", (hit.get("modified_at") or "—")[:10])
                        cols[2].metric("Created by", hit.get("created_by") or "—")

            except Exception as exc:
                st.error(f"Search failed: {exc}")

# ---------------------------------------------------------------------------
# Tab 3 — Well Document Lookup
# ---------------------------------------------------------------------------

with tab_wellsearch:
    st.subheader("Well Document Lookup")
    st.caption("Find all SharePoint documents associated with a specific well UWI")

    col_uwi, col_site_w, col_drive_w = st.columns(3)

    with col_uwi:
        uwi_input = st.text_input("Well UWI / Name", placeholder="e.g. A1-NC174")
    with col_site_w:
        site_id_input = st.text_input("Site ID", help="SharePoint Graph site ID")
    with col_drive_w:
        drive_id_input = st.text_input("Drive ID", help="SharePoint Graph drive ID")

    if st.button("🛢️ Find Well Documents", type="primary") and uwi_input:
        if not site_id_input or not drive_id_input:
            st.warning("Please provide both Site ID and Drive ID.")
        else:
            with st.spinner(f"Searching for documents related to {uwi_input}..."):
                try:
                    import httpx
                    response = httpx.get(
                        f"http://{settings.api_host}:{settings.api_port}"
                        f"{settings.api_prefix}/sharepoint/wells/{uwi_input}/documents",
                        params={"site_id": site_id_input, "drive_id": drive_id_input},
                        timeout=30,
                    )
                    response.raise_for_status()
                    items = response.json()

                    if not items:
                        st.info(f"No documents found for well '{uwi_input}'.")
                    else:
                        st.success(f"Found {len(items)} document(s) for well **{uwi_input}**.")
                        import pandas as pd
                        df = pd.DataFrame([
                            {
                                "Filename": i["name"],
                                "MIME": i.get("mime_type", "—"),
                                "Size (KB)": round(i["size"] / 1024, 1) if i.get("size") else "—",
                                "Modified": (i.get("modified_at") or "—")[:10],
                                "URL": i["web_url"],
                            }
                            for i in items
                        ])
                        st.dataframe(df, use_container_width=True, hide_index=True)

                except Exception as exc:
                    st.error(f"Well document lookup failed: {exc}")
