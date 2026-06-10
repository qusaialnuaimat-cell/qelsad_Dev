"""
QlSAD Geological Crossplot Page — Streamlit (Phase 7)
=======================================================
Interactive crossplot workspace for lithology and fluid discrimination:
  - RHOB–NPHI crossplot with limestone/dolomite/quartz matrix lines
  - Pickett plot (PHIE vs RT, log–log) for Rw estimation and Sw contours
  - M–N lithology plot (Wyllie)
  - RQI–FZI flow zone indicator plot
  - Neutron–Density Gas crossover indicator
  - Colour coding by: depth zone, Vsh, Sw, or net-pay flag
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

st.set_page_config(page_title="Crossplot — QlSAD", page_icon="⚫", layout="wide")

BG = "#1a1a2e"
PAPER = "#16213e"
FONT = "#e0e0e0"
GRID = "rgba(255,255,255,0.07)"

st.markdown("""
## ⚫ Geological Crossplot Workspace
##### Lithology discrimination · Fluid identification · Reservoir quality
""")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🗂️ Data Source")
    cache_key = st.text_input("LAS cache key", placeholder="las_data:ui_A1_NC174_las")
    load_btn = st.button("📂 Load", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### 🎨 Colour coding")
    colour_by = st.selectbox("Colour points by",
                              ["Depth", "GR", "Vsh", "Sw", "Net Pay", "PHIE"])

    st.divider()
    st.markdown("### 🔬 Pickett Plot Parameters")
    rw_pick = st.number_input("Rw (Ωm)", value=0.038, min_value=0.001, max_value=2.0,
                               step=0.001, format="%.3f")
    m_pick = st.number_input("m (cementation)", value=2.0, min_value=1.0, max_value=3.0, step=0.1)
    a_pick = st.number_input("a (tortuosity)", value=1.0, min_value=0.1, max_value=2.0, step=0.1)

    st.divider()
    st.markdown("### ✂️ Depth Filter")
    depth_min_c = st.number_input("Min depth (m)", value=0.0, step=100.0, key="c_dmin")
    depth_max_c = st.number_input("Max depth (m)", value=5000.0, step=100.0, key="c_dmax")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "xplot_curves" not in st.session_state:
    st.session_state["xplot_curves"] = {}
if "xplot_petro" not in st.session_state:
    st.session_state["xplot_petro"] = {}

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
if load_btn and cache_key.strip():
    with st.spinner("Loading…"):
        try:
            async def _load():
                from backend.cache.redis_client import get_redis
                r = await get_redis()
                return await r.get_json("las_datasets", cache_key.strip())
            data = asyncio.run(_load())
            if data:
                st.session_state["xplot_curves"] = data.get("curves", {})
                st.success(f"✅ Loaded: {data.get('header',{}).get('well_name', cache_key)}")
            else:
                st.error("Cache key not found.")
        except Exception as exc:
            st.error(f"Load failed: {exc}")

curves = st.session_state.get("xplot_curves", {})
petro = st.session_state.get("xplot_petro", {})

if not curves:
    st.info("📁 Enter a LAS cache key and click **Load**.")
    st.stop()

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _arr(name: str, src: dict | None = None) -> np.ndarray | None:
    s = src or curves
    raw = s.get(name)
    if not raw:
        return None
    return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)

depth = _arr("DEPTH")
if depth is None:
    st.error("No DEPTH curve found.")
    st.stop()

# Depth filter
d_mask = (depth >= depth_min_c) & (depth <= depth_max_c)
depth_f = depth[d_mask]

def _f(name: str, src: dict | None = None) -> np.ndarray | None:
    a = _arr(name, src)
    return a[d_mask] if a is not None and len(a) == len(d_mask) else None

rhob = _f("RHOB"); nphi = _f("NPHI"); gr = _f("GR")
rt = _f("RT") or _f("ILD"); dt = _f("DT")
vsh = _f("VSH", petro); phie = _f("PHIE", petro); sw_c = _f("SW", petro)
net_pay = _f("NET_PAY", petro)

# ---------------------------------------------------------------------------
# Colour array
# ---------------------------------------------------------------------------
def _make_colour(n: int) -> np.ndarray:
    if colour_by == "Depth":
        return depth_f
    if colour_by == "GR" and gr is not None:
        return gr
    if colour_by == "Vsh" and vsh is not None:
        return vsh
    if colour_by == "Sw" and sw_c is not None:
        return sw_c
    if colour_by == "Net Pay" and net_pay is not None:
        return net_pay.astype(float)
    if colour_by == "PHIE" and phie is not None:
        return phie
    return depth_f

def _colourscale() -> str:
    return {"GR": "Greens", "Vsh": "Oranges", "Sw": "Blues",
            "PHIE": "Viridis", "Net Pay": "RdYlGn"}.get(colour_by, "Plasma")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_rhob_nphi, tab_pickett, tab_mn, tab_rqi_fzi = st.tabs([
    "RHOB–NPHI", "Pickett Plot", "M–N Lithology", "RQI–FZI"
])

# ============================================================
# RHOB–NPHI
# ============================================================
with tab_rhob_nphi:
    if rhob is None or nphi is None:
        st.warning("RHOB and NPHI curves required.")
    else:
        valid = ~(np.isnan(rhob) | np.isnan(nphi))
        colour_vals = _make_colour(valid.sum())[valid]

        # Matrix lines
        rho_line = np.linspace(1.9, 3.05, 100)
        lines = [
            ("Calcite (2.71)", 2.71, "#e74c3c"),
            ("Dolomite (2.87)", 2.87, "#f39c12"),
            ("Quartz (2.65)", 2.65, "#27ae60"),
            ("Anhydrite (2.96)", 2.96, "#9b59b6"),
        ]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=rhob[valid], y=nphi[valid],
            mode="markers",
            name="Data",
            marker=dict(
                size=4, color=colour_vals, colorscale=_colourscale(),
                opacity=0.65, showscale=True,
                colorbar=dict(title=colour_by, thickness=12,
                              titlefont=dict(color=FONT, size=10),
                              tickfont=dict(color=FONT, size=9)),
            ),
        ))
        for name, rho_mat, col in lines:
            phi_vals = (rho_mat - rho_line) / (rho_mat - 1.0)
            fig.add_trace(go.Scatter(
                x=rho_line, y=phi_vals, mode="lines", name=name,
                line=dict(color=col, width=1.2, dash="dash"),
            ))

        fig.update_layout(
            title="RHOB–NPHI Crossplot (Limestone Scale)",
            xaxis=dict(title="RHOB (g/cc)", range=[1.9, 3.05], gridcolor=GRID,
                       tickfont=dict(color=FONT)),
            yaxis=dict(title="NPHI (v/v)", range=[0.50, -0.05], gridcolor=GRID,
                       tickfont=dict(color=FONT)),
            height=560, plot_bgcolor=BG, paper_bgcolor=PAPER,
            font=dict(color=FONT), legend=dict(font=dict(size=9)),
        )
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean RHOB", f"{float(np.nanmean(rhob[valid])):.3f} g/cc")
        c2.metric("Mean NPHI", f"{float(np.nanmean(nphi[valid])):.3f} v/v")
        gas_xo = float(np.mean(nphi[valid] < (2.71 - rhob[valid]) / 1.71) * 100)
        c3.metric("Gas crossover", f"{gas_xo:.1f}% of points")
        rho_mean = float(np.nanmean(rhob[valid]))
        lith = ("Limestone" if 2.62 < rho_mean < 2.75 else
                "Dolomite" if rho_mean >= 2.75 else
                "High-porosity carbonate")
        c4.metric("Inferred lithology", lith)

# ============================================================
# PICKETT PLOT
# ============================================================
with tab_pickett:
    if phie is None or rt is None:
        st.info("PHIE (computed) and RT/ILD required for Pickett plot.")
        if phie is None:
            st.caption("Run petrophysics on the Well Logs page first to compute PHIE.")
    else:
        valid_p = ~(np.isnan(phie) | np.isnan(rt) | (phie <= 0.001) | (rt <= 0.01))
        colour_p = _make_colour(valid_p.sum())[valid_p]
        phi_v = phie[valid_p]; rt_v = rt[valid_p]

        # Sw contour lines: Rt = (a * Rw) / (phi^m * Sw^n)  → solve for Rt given Sw
        phi_range = np.logspace(np.log10(0.02), np.log10(0.40), 80)
        n_sw = 2.0

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=phi_v, y=rt_v, mode="markers", name="Data",
            marker=dict(
                size=4, color=colour_p, colorscale=_colourscale(),
                opacity=0.65, showscale=True,
                colorbar=dict(title=colour_by, thickness=12,
                              titlefont=dict(color=FONT, size=10),
                              tickfont=dict(color=FONT, size=9)),
            ),
        ))

        for sw_contour, col in [(1.00, "#e74c3c"), (0.80, "#e67e22"),
                                 (0.60, "#f1c40f"), (0.40, "#27ae60"),
                                 (0.20, "#2980b9")]:
            rt_contour = (a_pick * rw_pick) / (phi_range ** m_pick * sw_contour ** n_sw)
            fig2.add_trace(go.Scatter(
                x=phi_range, y=rt_contour, mode="lines",
                name=f"Sw = {sw_contour:.0%}",
                line=dict(color=col, width=1.0, dash="dot"),
            ))

        fig2.update_layout(
            title=f"Pickett Plot — Rw={rw_pick} Ωm, m={m_pick}, a={a_pick}",
            xaxis=dict(title="PHIE (v/v)", type="log", range=[-2, np.log10(0.45)],
                       gridcolor=GRID, tickfont=dict(color=FONT)),
            yaxis=dict(title="RT (Ωm)", type="log", range=[-1, 4],
                       gridcolor=GRID, tickfont=dict(color=FONT)),
            height=560, plot_bgcolor=BG, paper_bgcolor=PAPER,
            font=dict(color=FONT), legend=dict(font=dict(size=9)),
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Quick Rw estimate from water-bearing points (low RT, high PHIE)
        if len(phi_v) > 5:
            water_mask = rt_v < float(np.percentile(rt_v, 20))
            if water_mask.any():
                Ro = np.nanmean(rt_v[water_mask])
                phi_w = np.nanmean(phi_v[water_mask])
                rw_est = Ro * phi_w ** m_pick / a_pick
                st.info(f"📌 Estimated Rw from water-bearing points: **{rw_est:.4f} Ωm** "
                        f"(Ro={Ro:.2f} Ωm, φ={phi_w:.3f})")

# ============================================================
# M–N PLOT
# ============================================================
with tab_mn:
    if rhob is None or nphi is None or dt is None:
        st.warning("RHOB, NPHI, and DT all required for M–N lithology plot.")
    else:
        valid_mn = ~(np.isnan(rhob) | np.isnan(nphi) | np.isnan(dt))
        if valid_mn.sum() < 5:
            st.warning("Not enough valid data points for M–N plot.")
        else:
            rho_v = rhob[valid_mn]; nphi_v = nphi[valid_mn]; dt_v = dt[valid_mn]
            colour_mn = _make_colour(valid_mn.sum())[valid_mn]

            # M = (t_fluid - DT) / (RHOB - rho_fluid) × 0.01
            # N = (nphi_fluid - NPHI) / (RHOB - rho_fluid)
            dt_fluid = 189.0; rho_fluid = 1.0; nphi_fluid = 1.0
            denom = np.where(np.abs(rho_v - rho_fluid) > 0.01, rho_v - rho_fluid, np.nan)
            M = (dt_fluid - dt_v) / denom * 0.01
            N = (nphi_fluid - nphi_v) / denom

            valid2 = (~np.isnan(M)) & (~np.isnan(N)) & (np.abs(M) < 5) & (np.abs(N) < 5)
            colour_mn2 = colour_mn[valid2]

            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=M[valid2], y=N[valid2], mode="markers", name="Data",
                marker=dict(size=4, color=colour_mn2, colorscale=_colourscale(),
                            opacity=0.65, showscale=True,
                            colorbar=dict(title=colour_by, thickness=12,
                                          titlefont=dict(color=FONT, size=10),
                                          tickfont=dict(color=FONT, size=9))),
            ))
            # Mineral points (Wyllie equation reference)
            minerals = {
                "Calcite": (0.827, 0.585), "Dolomite": (0.800, 0.621),
                "Quartz": (0.835, 0.669), "Anhydrite": (0.718, 0.505),
            }
            for mname, (mx, ny) in minerals.items():
                fig3.add_trace(go.Scatter(
                    x=[mx], y=[ny], mode="markers+text",
                    name=mname, text=[mname], textposition="top right",
                    marker=dict(size=12, symbol="star"),
                    textfont=dict(size=9, color=FONT),
                ))
            fig3.update_layout(
                title="M–N Lithology Crossplot (Wyllie)",
                xaxis=dict(title="M", range=[0.5, 1.1], gridcolor=GRID,
                           tickfont=dict(color=FONT)),
                yaxis=dict(title="N", range=[0.3, 0.9], gridcolor=GRID,
                           tickfont=dict(color=FONT)),
                height=560, plot_bgcolor=BG, paper_bgcolor=PAPER,
                font=dict(color=FONT), legend=dict(font=dict(size=9)),
            )
            st.plotly_chart(fig3, use_container_width=True)

# ============================================================
# RQI–FZI
# ============================================================
with tab_rqi_fzi:
    if phie is None:
        st.info("PHIE required. Run petrophysics first.")
    else:
        perm_c = _f("PERM", petro)
        if perm_c is None:
            st.info("Permeability (PERM) required. Run petrophysics first.")
        else:
            valid_r = ~(np.isnan(phie) | np.isnan(perm_c) | (phie <= 0.001) | (perm_c <= 0.001))
            phi_r = phie[valid_r]; k_r = perm_c[valid_r]
            colour_r = _make_colour(valid_r.sum())[valid_r]

            rqi = 0.0314 * np.sqrt(k_r / phi_r)
            phiz = phi_r / (1.0 - phi_r)
            fzi = np.where(phiz > 1e-6, rqi / phiz, np.nan)

            valid_f = ~(np.isnan(rqi) | np.isnan(fzi))
            colour_f = colour_r[valid_f]

            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(
                x=phiz[valid_f], y=rqi[valid_f], mode="markers", name="RQI vs φz",
                marker=dict(size=4, color=colour_f, colorscale=_colourscale(),
                            opacity=0.65, showscale=True,
                            colorbar=dict(title=colour_by, thickness=12,
                                          titlefont=dict(color=FONT, size=10),
                                          tickfont=dict(color=FONT, size=9))),
            ))
            # FZI unit slope lines
            phi_z_range = np.logspace(-2, 0.5, 100)
            for fzi_val, col in [(0.1, "#e74c3c"), (0.5, "#e67e22"),
                                  (2.0, "#27ae60"), (10.0, "#2980b9")]:
                fig4.add_trace(go.Scatter(
                    x=phi_z_range, y=fzi_val * phi_z_range,
                    mode="lines", name=f"FZI={fzi_val}",
                    line=dict(color=col, width=1.0, dash="dot"),
                ))
            fig4.update_layout(
                title="Reservoir Quality Index vs Pore Volume Ratio (FZI)",
                xaxis=dict(title="φz = φ/(1−φ)", type="log", gridcolor=GRID,
                           tickfont=dict(color=FONT)),
                yaxis=dict(title="RQI = 0.0314√(k/φ)", type="log", gridcolor=GRID,
                           tickfont=dict(color=FONT)),
                height=560, plot_bgcolor=BG, paper_bgcolor=PAPER,
                font=dict(color=FONT), legend=dict(font=dict(size=9)),
            )
            st.plotly_chart(fig4, use_container_width=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("Mean RQI", f"{float(np.nanmean(rqi[valid_f])):.4f}")
            c2.metric("Mean FZI", f"{float(np.nanmean(fzi[valid_f])):.4f}")
            c3.metric("FZI std dev", f"{float(np.nanstd(fzi[valid_f])):.4f}")
