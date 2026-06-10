"""
QlSAD Reservoir Dashboard — Streamlit Page (Phase 7)
======================================================
Enterprise reservoir characterisation summary workspace:
  - Net pay summary metrics (gross/net/N/G/PHIE/Sw/perm)
  - Pay interval table with depth, thickness, and properties
  - Lorenz and Dykstra–Parsons heterogeneity charts
  - Cumulative storage capacity (phi × h) and flow capacity (k × h) plots
  - STOIIP / GIIP deterministic estimates
  - AI petrophysical interpretation narrative
  - Export to Markdown report
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
import json
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

st.set_page_config(page_title="Reservoir Dashboard — QlSAD", page_icon="🛢️", layout="wide")

BG = "#1a1a2e"; PAPER = "#16213e"; FONT = "#e0e0e0"; GRID = "rgba(255,255,255,0.07)"

st.markdown("""
## 🛢️ Reservoir Characterisation Dashboard
##### Net pay · Heterogeneity · Volumetrics · AI interpretation
""")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🗂️ Data")
    las_key = st.text_input("LAS cache key", placeholder="las_data:ui_A1_NC174_las")
    load_run_btn = st.button("📂 Load & Run", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### ⚙️ Petrophysics")
    basin_r = st.selectbox("Basin", ["SIRTE", "MURZUQ", "GHADAMES"])
    lithology_r = st.radio("Lithology", ["carbonate", "clastic"], horizontal=True)
    formation_r = st.text_input("Formation", placeholder="ZELTEN")

    st.divider()
    st.markdown("### 📐 Volumetrics")
    area_km2 = st.number_input("Drainage area (km²)", 0.0, 10000.0, 0.0, 0.5)
    bo_r = st.number_input("Oil FVF (Bo)", 1.0, 2.5, 1.25, 0.01)
    rf_r = st.number_input("Recovery factor", 0.0, 1.0, 0.35, 0.01)

    st.divider()
    ai_interp_btn = st.button("🤖 AI Interpretation", use_container_width=True,
                               disabled=not settings.openai_configured)
    if not settings.openai_configured:
        st.caption("Set Azure OpenAI credentials to enable AI interpretation.")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
for k in ("res_summary", "res_curves", "res_reservoir"):
    if k not in st.session_state:
        st.session_state[k] = {}

# ---------------------------------------------------------------------------
# Load & run
# ---------------------------------------------------------------------------
if load_run_btn and las_key.strip():
    with st.spinner("Loading LAS data and running petrophysics…"):
        try:
            async def _load():
                from backend.cache.redis_client import get_redis
                r = await get_redis()
                return await r.get_json("las_datasets", las_key.strip())
            cached = asyncio.run(_load())
            if not cached:
                st.error("Cache key not found.")
                st.stop()

            curves = cached.get("curves", {})
            header = cached.get("header", {})

            def _c(name):
                raw = curves.get(name, [])
                if not raw: return None
                return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)

            depth = _c("DEPTH"); gr = _c("GR"); rhob = _c("RHOB")
            nphi = _c("NPHI")
            rt = _c("RT") or _c("ILD")
            pe = _c("PE"); dt = _c("DT")

            from backend.config.settings import LibyanBasin
            from backend.services.petrophysics.calibration import get_calibration
            from backend.services.petrophysics.carbonate import CarbonateWorkflow
            from backend.services.petrophysics.clastic import ClasticWorkflow
            from backend.services.geology.reservoir import ReservoirCharacteriser

            try:
                basin_enum = LibyanBasin(basin_r.upper())
            except ValueError:
                basin_enum = LibyanBasin.SIRTE

            cal = get_calibration(basin_enum)
            form = formation_r.strip().upper() or None

            if lithology_r == "clastic":
                wf = ClasticWorkflow(cal, formation=form)
                result = wf.run(depth, gr, rhob, nphi, rt)
            else:
                wf = CarbonateWorkflow(cal, formation=form or "")
                result = wf.run(
                    depth, gr, rhob, nphi, rt,
                    pe=pe if pe is not None and not np.all(np.isnan(pe)) else None,
                    dt=dt if dt is not None and not np.all(np.isnan(dt)) else None,
                )

            sw = result.sw_archie if hasattr(result, "sw_archie") else result.sw
            rc = ReservoirCharacteriser()
            res_sum = rc.characterise(
                result,
                well_name=header.get("well_name", "Unknown"),
                formation=form or "Unknown", basin=basin_r,
                area_km2=float(area_km2) if area_km2 > 0 else None,
                bo=float(bo_r), recovery_factor=float(rf_r),
            )

            st.session_state["res_curves"] = {
                "depth": depth.tolist(), "vsh": result.vsh.tolist(),
                "phie": result.phie.tolist(), "sw": sw.tolist(),
                "perm": result.perm_md.tolist(),
                "net_pay": result.net_pay_mask.astype(int).tolist(),
                "bvw": result.bvw.tolist(), "bvhc": result.bvhc.tolist(),
            }
            st.session_state["res_summary"] = res_sum.to_dict()
            st.session_state["res_reservoir"] = result
            st.success(
                f"✅ **{header.get('well_name', 'Well')}** — "
                f"Net pay: **{res_sum.net_pay_m:.1f} m** | "
                f"N/G: **{res_sum.net_to_gross:.2f}** | "
                f"Avg PHIE: **{res_sum.average_phie_net*100:.1f}%** | "
                f"Avg Sw: **{res_sum.average_sw_net*100:.1f}%**"
            )
        except Exception as exc:
            st.error(f"Failed: {exc}")
            import traceback; st.exception(exc)

# ---------------------------------------------------------------------------
# AI interpretation
# ---------------------------------------------------------------------------
if ai_interp_btn and st.session_state.get("res_summary"):
    with st.spinner("Generating AI interpretation…"):
        try:
            from backend.services.ai.client import get_openai_client
            from backend.services.ai.reasoning import PetrophysicalInterpreter

            client = get_openai_client()
            interp = PetrophysicalInterpreter(client)
            res_s = st.session_state["res_summary"]
            result_obj = asyncio.run(interp.interpret(
                well_name=res_s.get("well_name", "Unknown"),
                formation=res_s.get("formation", "Unknown"),
                basin=res_s.get("basin", "SIRTE"),
                reservoir_summary=res_s,
                pay_intervals=res_s.get("pay_intervals", []),
            ))
            st.session_state["ai_narrative"] = result_obj.narrative
            st.session_state["ai_classifications"] = result_obj.classifications
            st.session_state["ai_flags"] = result_obj.flags
            st.session_state["ai_recommendations"] = result_obj.recommendations
        except Exception as exc:
            st.error(f"AI interpretation failed: {exc}")

# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------
if not st.session_state.get("res_summary"):
    st.info("📁 Enter a LAS cache key and click **Load & Run**.")
    st.stop()

summary = st.session_state["res_summary"]
curves_r = st.session_state["res_curves"]

def _rc(name):
    raw = curves_r.get(name, [])
    return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32) if raw else None

depth_r = _rc("depth"); vsh_r = _rc("vsh"); phie_r = _rc("phie")
sw_r = _rc("sw"); perm_r = _rc("perm"); net_r = _rc("net_pay")
bvw_r = _rc("bvw"); bvhc_r = _rc("bvhc")

# ---------------------------------------------------------------------------
# Top-level KPI row
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Gross (m)", f"{summary['gross_thickness_m']:.1f}")
k2.metric("Net pay (m)", f"{summary['net_pay_m']:.1f}")
k3.metric("N/G", f"{summary['net_to_gross']:.3f}")
k4.metric("Avg PHIE", f"{summary['avg_phie_net']*100:.1f}%")
k5.metric("Avg Sw", f"{summary['avg_sw_net']*100:.1f}%")
k6.metric("Avg Perm", f"{summary['avg_perm_net_md']:.1f} mD")

k7, k8, k9, k10, k11, k12 = st.columns(6)
k7.metric("Lorenz", f"{summary['lorenz_coefficient']:.3f}")
k8.metric("Dykstra-Parsons", f"{summary['dykstra_parsons_v']:.3f}")
k9.metric("RQI mean", f"{summary['rqi_mean']:.4f}")
k10.metric("FZI mean", f"{summary['fzi_mean']:.4f}")
stoiip = summary.get("stoiip_mmrb")
k11.metric("STOIIP (MMrb)", f"{stoiip:.2f}" if stoiip else "N/A (no area)")
k12.metric("Sw method", summary.get("sw_method", "—"))

st.divider()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_pay, tab_het, tab_logs, tab_ai = st.tabs([
    "📋 Pay Intervals", "📊 Heterogeneity", "📈 Log Profiles", "🤖 AI Interpretation"
])

# ---- Pay Intervals ----
with tab_pay:
    pay_intervals = summary.get("pay_intervals", [])
    if pay_intervals:
        import pandas as pd
        df_pay = pd.DataFrame([{
            "Top (m)": p["top_m"], "Base (m)": p["base_m"],
            "Thickness (m)": p["thickness_m"],
            "Avg PHIE": f"{p['avg_phie']*100:.1f}%",
            "Avg Sw": f"{p['avg_sw']*100:.1f}%",
            "Avg Perm (mD)": f"{p['avg_perm_md']:.2f}",
        } for p in pay_intervals])
        st.dataframe(df_pay, use_container_width=True, hide_index=True)
        st.caption(f"Total pay intervals: {len(pay_intervals)}")
    else:
        st.info("No net pay intervals identified with current cutoffs.")

    fluid_contacts = summary.get("fluid_contacts", [])
    if fluid_contacts:
        st.subheader("Fluid Contacts")
        for fc in fluid_contacts:
            badge = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(fc["confidence"], "❓")
            st.info(f"{badge} **{fc['type']}** at **{fc['depth_m']:.1f} m** — "
                    f"confidence: {fc['confidence']}")

# ---- Heterogeneity ----
with tab_het:
    if perm_r is not None and net_r is not None:
        net_mask = net_r.astype(bool)
        k_net = perm_r[net_mask]
        k_net = k_net[~np.isnan(k_net) & (k_net > 0.001)]

        if len(k_net) > 5:
            fig_het = make_subplots(rows=1, cols=2,
                                     subplot_titles=["Lorenz Curve", "Permeability Distribution"])

            k_sorted = np.sort(k_net)[::-1]
            cum_k = np.cumsum(k_sorted) / k_sorted.sum()
            n = len(cum_k)
            cum_h = np.arange(1, n + 1) / n
            fig_het.add_trace(go.Scatter(
                x=cum_h, y=cum_k, mode="lines", name="Lorenz",
                line=dict(color="#3498db", width=2),
            ), row=1, col=1)
            fig_het.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Homogeneous",
                line=dict(color="#888", width=1, dash="dash"),
            ), row=1, col=1)
            fig_het.add_annotation(
                text=f"Lc = {summary['lorenz_coefficient']:.3f}<br>"
                     f"Vdp = {summary['dykstra_parsons_v']:.3f}",
                x=0.25, y=0.85, xref="x", yref="y", showarrow=False,
                font=dict(color=FONT, size=11), bgcolor="rgba(0,0,0,0.4)",
                row=1, col=1,
            )

            fig_het.add_trace(go.Histogram(
                x=np.log10(k_net), nbinsx=30, name="log10(k)",
                marker_color="#27ae60", opacity=0.75,
            ), row=1, col=2)

            fig_het.update_layout(
                height=420, plot_bgcolor=BG, paper_bgcolor=PAPER,
                font=dict(color=FONT), showlegend=False,
                margin=dict(l=50, r=20, t=50, b=40),
            )
            fig_het.update_xaxes(gridcolor=GRID); fig_het.update_yaxes(gridcolor=GRID)
            st.plotly_chart(fig_het, use_container_width=True)
        else:
            st.info("Not enough net pay data points for heterogeneity analysis.")
    else:
        st.info("Permeability and net pay required for heterogeneity analysis.")

# ---- Log Profiles ----
with tab_logs:
    if depth_r is not None and phie_r is not None:
        fig_log = make_subplots(
            rows=1, cols=4, shared_yaxes=True,
            subplot_titles=["Vsh", "PHIE", "Sw", "Perm (log mD)"],
            horizontal_spacing=0.02,
        )
        arrs = [("vsh", vsh_r, "#e67e22"), ("phie", phie_r, "#27ae60"),
                ("sw", sw_r, "#2980b9"), ("perm_log", None, "#8e44ad")]

        for ci, (name, arr, col) in enumerate(arrs, 1):
            if name == "perm_log":
                arr = np.where(perm_r > 0.001, np.log10(perm_r), np.nan) if perm_r is not None else None
            if arr is None:
                continue
            fig_log.add_trace(go.Scatter(
                x=arr, y=depth_r, mode="lines",
                name=name, line=dict(color=col, width=1.0),
            ), row=1, col=ci)
            fig_log.add_trace(go.Scatter(
                x=arr, y=depth_r, fill="tozerox",
                fillcolor=col + "22", line=dict(width=0), showlegend=False,
            ), row=1, col=ci)

        if net_r is not None:
            net_mask = net_r.astype(bool)
            net_depths = depth_r[net_mask]
            if len(net_depths) > 0:
                for ci in range(1, 5):
                    fig_log.add_hrect(y0=float(net_depths.min()),
                                      y1=float(net_depths.max()),
                                      fillcolor="rgba(255,215,0,0.10)",
                                      line_width=0, row=1, col=ci)

        fig_log.update_yaxes(autorange="reversed", gridcolor=GRID,
                              title_text="Depth (m)", row=1, col=1)
        fig_log.update_layout(height=600, plot_bgcolor=BG, paper_bgcolor=PAPER,
                               font=dict(color=FONT), showlegend=False)
        st.plotly_chart(fig_log, use_container_width=True)

# ---- AI Interpretation ----
with tab_ai:
    narrative = st.session_state.get("ai_narrative")
    if narrative:
        classifications = st.session_state.get("ai_classifications", {})
        flags = st.session_state.get("ai_flags", [])
        recommendations = st.session_state.get("ai_recommendations", [])

        if classifications:
            cols = st.columns(len(classifications))
            for i, (k, v) in enumerate(classifications.items()):
                cols[i].metric(k.replace("_", " ").title(), v)
        if flags:
            for flag in flags:
                st.warning(f"⚠️ {flag}")
        if recommendations:
            st.subheader("Recommendations")
            for rec in recommendations:
                st.markdown(f"• {rec}")
        st.divider()
        st.markdown(narrative)

        col_dl, _ = st.columns([1, 3])
        with col_dl:
            st.download_button(
                "⬇️ Download Report (.md)",
                data=narrative.encode(),
                file_name=f"{summary.get('well_name', 'well')}_reservoir_report.md",
                mime="text/markdown",
            )
    else:
        st.info("Click **AI Interpretation** in the sidebar to generate an AI narrative "
                "(requires Azure OpenAI credentials).")
