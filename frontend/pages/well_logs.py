"""
QlSAD Well Log Viewer — Streamlit Page (Phase 3)
==================================================
Full-featured well-log viewer with:
  - Multi-track log display (GR, RHOB/NPHI, RT, computed Vsh/PHIE/Sw)
  - Interactive depth zoom and track scaling
  - LAS file upload with inline parsing
  - Petrophysical calculation trigger
  - Net pay interval highlighting
  - Formation top overlay
  - Curve statistics panel
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import io
import json
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Well Logs — QlSAD", page_icon="📊", layout="wide")

st.markdown("""
## 📊 Well Log Viewer
##### LAS parsing, curve display, and petrophysical interpretation
""")
st.divider()

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "las_summary" not in st.session_state:
    st.session_state["las_summary"] = None
if "las_curves" not in st.session_state:
    st.session_state["las_curves"] = {}
if "petro_summary" not in st.session_state:
    st.session_state["petro_summary"] = None
if "petro_curves" not in st.session_state:
    st.session_state["petro_curves"] = {}
if "cache_key" not in st.session_state:
    st.session_state["cache_key"] = None

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    st.divider()

    uploaded = st.file_uploader("Upload LAS file", type=["las", "las2"],
                                 help="Supports LAS 1.2 and 2.0 formats")

    basin_choice = st.selectbox("Basin", ["SIRTE", "MURZUQ", "GHADAMES", "CYRENAICA"],
                                 index=0)
    normalize_cb = st.checkbox("Normalise & despike", value=True)
    resample_step = st.select_slider("Resample step (m)", [0.05, 0.1524, 0.5, 1.0], value=0.1524)

    parse_btn = st.button("▶ Parse LAS", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### 🧮 Petrophysics")
    lithology = st.radio("Lithology", ["carbonate", "clastic"], horizontal=True)
    vsh_method = st.selectbox("Vsh method",
                               ["larionov_tertiary", "clavier", "larionov_older", "linear"])
    formation_input = st.text_input("Formation name (optional)", placeholder="e.g. ZELTEN")
    run_petro_btn = st.button("▶ Run Petrophysics", use_container_width=True)

    st.divider()
    st.markdown("### 🎛️ Display")
    depth_min_inp = st.number_input("Depth min (m)", value=0.0, step=100.0)
    depth_max_inp = st.number_input("Depth max (m)", value=5000.0, step=100.0)
    show_petro = st.checkbox("Show computed curves", value=True)


# ---------------------------------------------------------------------------
# Parse LAS
# ---------------------------------------------------------------------------
if parse_btn and uploaded is not None:
    with st.spinner(f"Parsing {uploaded.name}…"):
        try:
            from backend.services.las.parser import LASParser
            from backend.services.las.normalizer import LASNormalizer

            content = uploaded.read()
            parser = LASParser()
            dataset = parser.parse_bytes(content, filename=uploaded.name)

            if normalize_cb:
                normalizer = LASNormalizer()
                dataset, _ = normalizer.normalize(dataset, despike=True, clip_outliers=True)
                dataset = normalizer.resample(dataset, step_m=resample_step)
                dataset = normalizer.fill_short_gaps(dataset)

            summary = dataset.to_summary()
            summary["basin"] = basin_choice

            curves: dict[str, list] = {"DEPTH": dataset.depth.tolist()}
            for curve in dataset.available_curves:
                arr = dataset.get_curve(curve)
                if arr is not None:
                    curves[curve] = [None if np.isnan(v) else float(v) for v in arr]

            st.session_state["las_summary"] = summary
            st.session_state["las_curves"] = curves
            st.session_state["petro_summary"] = None
            st.session_state["petro_curves"] = {}

            # Cache in Redis if available
            try:
                import asyncio
                from backend.cache.redis_client import get_redis
                from backend.cache.cache_manager import CacheTTL

                async def _cache():
                    redis = await get_redis()
                    key = f"las_data:ui_{uploaded.name.replace('.', '_')}"
                    await redis.set_json("las_datasets", key, {
                        "summary": summary, "curves": curves,
                        "header": {"well_name": dataset.header.well_name,
                                   "uwi": dataset.header.uwi,
                                   "field": dataset.header.field_name,
                                   "company": dataset.header.company,
                                   "depth_unit": dataset.header.depth_unit}
                    }, ttl=CacheTTL.LAS_PARSED)
                    return key

                cache_key = asyncio.run(_cache())
                st.session_state["cache_key"] = cache_key
                st.success(f"✅ Parsed **{summary['well_name']}** — "
                           f"{len(dataset.available_curves)} curves, "
                           f"{summary['sample_count']:,} samples, "
                           f"{summary['depth_range_m'][0]:.0f}–{summary['depth_range_m'][1]:.0f} m")
            except Exception:
                st.success(f"✅ Parsed **{summary['well_name']}** — "
                           f"{len(dataset.available_curves)} curves, {summary['sample_count']:,} samples")

        except Exception as exc:
            st.error(f"LAS parse failed: {exc}")


# ---------------------------------------------------------------------------
# Run petrophysics
# ---------------------------------------------------------------------------
if run_petro_btn and st.session_state.get("las_curves"):
    with st.spinner("Running petrophysics…"):
        try:
            from backend.config.settings import LibyanBasin
            from backend.services.petrophysics.calibration import get_calibration
            from backend.services.petrophysics.carbonate import CarbonateWorkflow
            from backend.services.petrophysics.clastic import ClasticWorkflow
            from backend.services.geology.reservoir import ReservoirCharacteriser

            curves = st.session_state["las_curves"]

            def _c(name: str) -> np.ndarray:
                raw = curves.get(name, [])
                return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)

            depth = _c("DEPTH")
            gr = _c("GR"); rhob = _c("RHOB"); nphi = _c("NPHI")
            rt = _c("RT") if "RT" in curves else _c("ILD")
            pe = _c("PE") if "PE" in curves else None
            dt = _c("DT") if "DT" in curves else None

            try:
                basin_enum = LibyanBasin(basin_choice.upper())
            except ValueError:
                basin_enum = LibyanBasin.SIRTE

            calibration = get_calibration(basin_enum)
            form = formation_input.strip().upper() or None

            if lithology == "clastic":
                wf = ClasticWorkflow(calibration, formation=form)
                result = wf.run(depth, gr, rhob, nphi, rt)
            else:
                wf = CarbonateWorkflow(calibration, formation=form or "")
                result = wf.run(
                    depth, gr, rhob, nphi, rt,
                    pe=pe if pe is not None and not np.all(np.isnan(pe)) else None,
                    dt=dt if dt is not None and not np.all(np.isnan(dt)) else None,
                )

            rc = ReservoirCharacteriser()
            reservoir = rc.characterise(
                result,
                well_name=st.session_state["las_summary"].get("well_name", "Unknown"),
                formation=form or "Unknown", basin=basin_choice,
            )

            sw = result.sw_archie if hasattr(result, "sw_archie") else result.sw
            st.session_state["petro_curves"] = {
                "VSH": result.vsh.tolist(), "PHIE": result.phie.tolist(),
                "SW": sw.tolist(), "PERM": result.perm_md.tolist(),
                "NET_PAY": result.net_pay_mask.astype(int).tolist(),
            }
            st.session_state["petro_summary"] = reservoir.to_dict()

            st.success(f"✅ Petrophysics complete — Net pay: **{reservoir.net_pay_m:.1f} m**, "
                       f"N/G: **{reservoir.net_to_gross:.2f}**, "
                       f"Avg PHIE: **{reservoir.average_phie_net*100:.1f}%**, "
                       f"Avg Sw: **{reservoir.average_sw_net*100:.1f}%**")

        except Exception as exc:
            st.error(f"Petrophysics failed: {exc}")
            import traceback; st.exception(exc)


# ---------------------------------------------------------------------------
# Main display area
# ---------------------------------------------------------------------------
summary = st.session_state.get("las_summary")
curves = st.session_state.get("las_curves", {})
petro = st.session_state.get("petro_curves", {})
petro_summary = st.session_state.get("petro_summary")

if not summary or not curves:
    st.info("📁 Upload a LAS file in the sidebar to begin.")
    st.stop()

# Depth filter
depth_arr = np.array([v for v in curves.get("DEPTH", []) if v is not None])
mask = (depth_arr >= depth_min_inp) & (depth_arr <= depth_max_inp)
depth_display = depth_arr[mask]

def _slice(key: str, source: dict = curves) -> np.ndarray | None:
    raw = source.get(key, [])
    if not raw:
        return None
    arr = np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)
    return arr[mask] if len(arr) == len(mask) else None

# ---------------------------------------------------------------------------
# Well log multi-track plot
# ---------------------------------------------------------------------------
tab_logs, tab_petro, tab_summary, tab_crossplot = st.tabs(
    ["📈 Log Tracks", "🧮 Petrophysics", "📋 Reservoir Summary", "⚫ Crossplot"]
)

with tab_logs:
    has_rt = "RT" in curves or "ILD" in curves
    n_tracks = 3 + (1 if has_rt else 0)
    titles = ["GR (API)", "RHOB–NPHI", "Caliper" if "CALI" in curves else "SP/DT"]
    if has_rt:
        titles.append("Resistivity (Ωm)")

    fig = make_subplots(
        rows=1, cols=n_tracks,
        shared_yaxes=True,
        subplot_titles=titles,
        horizontal_spacing=0.02,
    )

    # Track 1 — GR
    gr_arr = _slice("GR")
    if gr_arr is not None:
        fig.add_trace(go.Scatter(
            x=gr_arr, y=depth_display, mode="lines",
            name="GR", line=dict(color="#2ecc71", width=1),
        ), row=1, col=1)
        # GR fill
        fig.add_trace(go.Scatter(
            x=gr_arr, y=depth_display, fill="tozerox",
            fillcolor="rgba(46,204,113,0.15)", line=dict(width=0),
            showlegend=False, name="GR fill",
        ), row=1, col=1)
        # GR baseline at 50 API (typical clean sand)
        fig.add_trace(go.Scatter(
            x=[50] * len(depth_display), y=depth_display, mode="lines",
            name="GR_clean", line=dict(color="#27ae60", width=0.8, dash="dot"),
            showlegend=False,
        ), row=1, col=1)

    # Track 2 — RHOB / NPHI
    rhob_arr = _slice("RHOB")
    nphi_arr = _slice("NPHI")
    if rhob_arr is not None:
        fig.add_trace(go.Scatter(
            x=rhob_arr, y=depth_display, mode="lines",
            name="RHOB", line=dict(color="#e74c3c", width=1),
        ), row=1, col=2)
    if nphi_arr is not None:
        # NPHI on secondary x: flip direction (higher porosity = left)
        fig.add_trace(go.Scatter(
            x=nphi_arr, y=depth_display, mode="lines",
            name="NPHI", line=dict(color="#3498db", width=1),
        ), row=1, col=2)
    if rhob_arr is not None and nphi_arr is not None:
        # Crossover shading (gas effect)
        rho_scaled = 2.95 - rhob_arr   # flip so both increase left
        nphi_scaled = nphi_arr
        fig.add_trace(go.Scatter(
            x=rho_scaled, y=depth_display,
            fill=None, mode="lines", line=dict(width=0), showlegend=False,
        ), row=1, col=2)

    # Track 3 — DT or SP
    dt_arr = _slice("DT")
    sp_arr = _slice("SP")
    cali_arr = _slice("CALI")
    if cali_arr is not None:
        fig.add_trace(go.Scatter(
            x=cali_arr, y=depth_display, mode="lines",
            name="CALI", line=dict(color="#9b59b6", width=1),
        ), row=1, col=3)
    elif dt_arr is not None:
        fig.add_trace(go.Scatter(
            x=dt_arr, y=depth_display, mode="lines",
            name="DT (µs/ft)", line=dict(color="#f39c12", width=1),
        ), row=1, col=3)
    elif sp_arr is not None:
        fig.add_trace(go.Scatter(
            x=sp_arr, y=depth_display, mode="lines",
            name="SP (mV)", line=dict(color="#1abc9c", width=1),
        ), row=1, col=3)

    # Track 4 — Resistivity (log scale)
    if has_rt:
        rt_arr = _slice("RT") or _slice("ILD")
        if rt_arr is not None:
            import numpy as np
            rt_log = np.where(rt_arr > 0.01, np.log10(rt_arr), np.nan)
            fig.add_trace(go.Scatter(
                x=rt_log, y=depth_display, mode="lines",
                name="RT (log Ωm)", line=dict(color="#c0392b", width=1),
            ), row=1, col=4)

    # Net pay shading if available
    net_pay_arr = np.array(petro.get("NET_PAY", []), dtype=float)
    if len(net_pay_arr) == len(mask):
        net_pay_disp = net_pay_arr[mask]
        pay_depths = depth_display[net_pay_disp.astype(bool)]
        if len(pay_depths) > 0:
            for col_idx in range(1, n_tracks + 1):
                fig.add_hrect(
                    y0=float(pay_depths[0]), y1=float(pay_depths[-1]),
                    fillcolor="rgba(255,215,0,0.10)", line_width=0,
                    row=1, col=col_idx,
                )

    fig.update_layout(
        height=max(700, int(len(depth_display) * 0.25)),
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="#16213e",
        font=dict(color="#e0e0e0", size=11),
        margin=dict(l=60, r=20, t=40, b=40),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_yaxes(
        autorange="reversed",
        title_text="Depth (m MD)",
        gridcolor="rgba(255,255,255,0.08)",
        zeroline=False,
        row=1, col=1,
    )
    for col_idx in range(1, n_tracks + 1):
        fig.update_xaxes(
            gridcolor="rgba(255,255,255,0.06)",
            showline=True, linecolor="rgba(255,255,255,0.2)",
            row=1, col=col_idx,
        )

    st.plotly_chart(fig, use_container_width=True)

    # Curve statistics table
    st.divider()
    st.subheader("Curve Statistics")
    if summary.get("curves"):
        import pandas as pd
        rows = []
        for cname, stats in summary["curves"].items():
            rows.append({
                "Curve": cname, "Min": round(stats["min"], 4),
                "Max": round(stats["max"], 4), "Mean": round(stats["mean"], 4),
                "Coverage %": stats["coverage_pct"], "Null count": stats["null_count"],
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)


with tab_petro:
    if not petro:
        st.info("Run petrophysics from the sidebar to see computed curves.")
    else:
        fig_p = make_subplots(
            rows=1, cols=4, shared_yaxes=True,
            subplot_titles=["Vsh (v/v)", "PHIE (v/v)", "Sw (v/v)", "Perm (mD)"],
            horizontal_spacing=0.02,
        )
        color_map = {"VSH": "#e67e22", "PHIE": "#27ae60", "SW": "#2980b9", "PERM": "#8e44ad"}

        for col_i, (cname, color) in enumerate(color_map.items(), 1):
            arr = _slice(cname, petro)
            if arr is not None:
                x = np.log10(np.maximum(arr, 0.001)) if cname == "PERM" else arr
                fig_p.add_trace(go.Scatter(
                    x=x, y=depth_display, mode="lines",
                    name=cname, line=dict(color=color, width=1.2),
                ), row=1, col=col_i)
                if cname != "PERM":
                    fig_p.add_trace(go.Scatter(
                        x=x, y=depth_display, fill="tozerox",
                        fillcolor=f"rgba{tuple(int(color.lstrip('#')[i:i+2], 16) for i in (0,2,4)) + (0.12,)}",
                        line=dict(width=0), showlegend=False,
                    ), row=1, col=col_i)

        # Net pay bands
        net_pay_arr2 = np.array(petro.get("NET_PAY", []), dtype=float)
        if len(net_pay_arr2) == len(mask):
            net_d = depth_display[net_pay_arr2[mask].astype(bool)]
            if len(net_d) > 0:
                for ci in range(1, 5):
                    fig_p.add_hrect(y0=float(net_d[0]), y1=float(net_d[-1]),
                                    fillcolor="rgba(255,215,0,0.12)", line_width=0, row=1, col=ci)

        fig_p.update_layout(
            height=max(700, int(len(depth_display) * 0.25)),
            plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
            font=dict(color="#e0e0e0", size=11),
            margin=dict(l=60, r=20, t=40, b=40),
        )
        fig_p.update_yaxes(autorange="reversed", gridcolor="rgba(255,255,255,0.08)",
                            title_text="Depth (m MD)", row=1, col=1)
        st.plotly_chart(fig_p, use_container_width=True)


with tab_summary:
    if not petro_summary:
        st.info("Run petrophysics to see the reservoir summary.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Gross Thickness", f"{petro_summary['gross_thickness_m']:.1f} m")
        c2.metric("Net Pay", f"{petro_summary['net_pay_m']:.1f} m")
        c3.metric("N/G", f"{petro_summary['net_to_gross']:.2f}")
        c4.metric("Sw method", petro_summary.get("sw_method", "—"))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Avg PHIE (net)", f"{petro_summary['avg_phie_net']*100:.1f}%")
        c6.metric("Avg Sw (net)", f"{petro_summary['avg_sw_net']*100:.1f}%")
        c7.metric("Avg Perm (net)", f"{petro_summary['avg_perm_net_md']:.2f} mD")
        c8.metric("Lorenz coeff", f"{petro_summary['lorenz_coefficient']:.3f}")

        if petro_summary.get("pay_intervals"):
            st.subheader("Pay Intervals")
            import pandas as pd
            df_pay = pd.DataFrame(petro_summary["pay_intervals"])
            st.dataframe(df_pay, use_container_width=True, hide_index=True)

        if petro_summary.get("fluid_contacts"):
            st.subheader("Fluid Contacts")
            for fc in petro_summary["fluid_contacts"]:
                st.info(f"**{fc['type']}** at {fc['depth_m']:.1f} m — confidence: {fc['confidence']}")


with tab_crossplot:
    rhob_full = _slice("RHOB")
    nphi_full = _slice("NPHI")
    if rhob_full is None or nphi_full is None:
        st.info("RHOB and NPHI curves required for crossplot.")
    else:
        valid_mask = ~(np.isnan(rhob_full) | np.isnan(nphi_full))
        rho_v = rhob_full[valid_mask]
        nphi_v = nphi_full[valid_mask]

        # Lithology lines
        rho_range = np.linspace(1.9, 3.0, 100)
        phi_calcite = (2.71 - rho_range) / (2.71 - 1.0)
        phi_dolomite = (2.87 - rho_range) / (2.87 - 1.0)
        phi_quartz = (2.65 - rho_range) / (2.65 - 1.0)

        fig_xp = go.Figure()
        fig_xp.add_trace(go.Scatter(
            x=rho_v, y=nphi_v, mode="markers", name="Data",
            marker=dict(size=3, color="#3498db", opacity=0.5),
        ))
        fig_xp.add_trace(go.Scatter(
            x=rho_range, y=phi_calcite, mode="lines",
            name="Calcite (2.71)", line=dict(color="#e74c3c", dash="dash"),
        ))
        fig_xp.add_trace(go.Scatter(
            x=rho_range, y=phi_dolomite, mode="lines",
            name="Dolomite (2.87)", line=dict(color="#f39c12", dash="dash"),
        ))
        fig_xp.add_trace(go.Scatter(
            x=rho_range, y=phi_quartz, mode="lines",
            name="Quartz (2.65)", line=dict(color="#27ae60", dash="dash"),
        ))

        fig_xp.update_layout(
            title="RHOB–NPHI Crossplot (Limestone Scale)",
            xaxis_title="RHOB (g/cc)", yaxis_title="NPHI (v/v)",
            xaxis=dict(range=[1.9, 3.0]), yaxis=dict(range=[0.45, -0.1]),
            height=550, plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
            font=dict(color="#e0e0e0"),
        )
        st.plotly_chart(fig_xp, use_container_width=True)

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Mean RHOB", f"{float(np.nanmean(rho_v)):.3f} g/cc")
        col_b.metric("Mean NPHI", f"{float(np.nanmean(nphi_v)):.3f} v/v")
        gas_pct = float(np.mean(nphi_v < (2.71 - rho_v) / 1.71) * 100)
        col_c.metric("Gas crossover", f"{gas_pct:.1f}% of points")
