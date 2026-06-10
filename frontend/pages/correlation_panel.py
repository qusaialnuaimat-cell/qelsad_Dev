"""
QlSAD Correlation Panel — Streamlit Page (Phase 7)
====================================================
Side-by-side multi-well log correlation workspace:
  - Load up to 6 wells from LAS cache keys
  - Align on shared depth or formation datum
  - Cross-correlate GR curves to estimate depth shifts
  - Display correlation results with confidence scores
  - Formation top propagation between wells
  - Highlight correlated marker beds
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

st.set_page_config(page_title="Correlation Panel — QlSAD", page_icon="🔗", layout="wide")

st.markdown("""
## 🔗 Multi-Well Correlation Panel
##### Cross-well log correlation · Depth alignment · Formation top propagation
""")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🗂️ Well Selection")
    n_wells = st.slider("Number of wells", 2, 6, 2)
    well_keys: list[str] = []
    well_labels: list[str] = []
    for i in range(n_wells):
        k = st.text_input(f"Well {i+1} cache key", placeholder=f"las_data:well_{i+1}",
                          key=f"corr_key_{i}")
        well_keys.append(k.strip())
        lbl = st.text_input(f"Well {i+1} label", placeholder=f"Well {i+1}",
                             key=f"corr_lbl_{i}")
        well_labels.append(lbl.strip() or f"Well {i+1}")

    load_btn = st.button("📂 Load All Wells", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### ⚙️ Correlation Settings")
    corr_curve = st.selectbox("Correlation curve", ["GR", "RHOB", "NPHI", "RT"])
    window_m = st.slider("Search window (m)", 20, 500, 150, 10)
    resample_m = st.slider("Resample step (m)", 0.1, 2.0, 0.5, 0.1)

    st.divider()
    st.markdown("### 🏔️ Source Formation Top")
    source_well_idx = st.number_input("Source well index (1-based)", 1, n_wells, 1) - 1
    source_formation = st.text_input("Formation name", "Top_Zelten")
    source_depth = st.number_input("Source depth (m)", 0.0, 10000.0, 2430.0, 10.0)
    propagate_btn = st.button("🔗 Propagate Formation Top", use_container_width=True)

    st.divider()
    st.markdown("### 🎛️ Display")
    fig_height = st.slider("Figure height (px)", 400, 2000, 800, 50)
    depth_min = st.number_input("Depth min (m)", value=0.0, step=100.0)
    depth_max = st.number_input("Depth max (m)", value=5000.0, step=100.0)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "corr_wells" not in st.session_state:
    st.session_state["corr_wells"] = {}   # {label: {curves, header}}
if "corr_results" not in st.session_state:
    st.session_state["corr_results"] = []
if "propagated_tops" not in st.session_state:
    st.session_state["propagated_tops"] = {}


def _load_well(cache_key: str) -> dict | None:
    async def _get():
        from backend.cache.redis_client import get_redis
        r = await get_redis()
        return await r.get_json("las_datasets", cache_key)
    return asyncio.run(_get())


def _curve(data: dict, name: str) -> np.ndarray | None:
    raw = data.get("curves", {}).get(name)
    if not raw:
        return None
    return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)


# ---------------------------------------------------------------------------
# Load wells
# ---------------------------------------------------------------------------
if load_btn:
    loaded = {}
    for i, (key, label) in enumerate(zip(well_keys, well_labels)):
        if not key:
            continue
        with st.spinner(f"Loading {label}…"):
            data = _load_well(key)
            if data:
                loaded[label] = data
                st.success(f"✅ {label} — {data.get('header', {}).get('well_name', key)}")
            else:
                st.error(f"❌ {label}: cache key '{key}' not found.")
    st.session_state["corr_wells"] = loaded
    st.session_state["corr_results"] = []
    st.session_state["propagated_tops"] = {}

# ---------------------------------------------------------------------------
# Run correlation
# ---------------------------------------------------------------------------
wells = st.session_state.get("corr_wells", {})
if len(wells) >= 2:
    col_corr, _ = st.columns([1, 3])
    with col_corr:
        if st.button("📐 Run Cross-Correlation"):
            from backend.services.geology.correlation import WellCorrelator
            correlator = WellCorrelator()
            labels = list(wells.keys())
            results = []
            ref_label = labels[0]
            ref_depth = _curve(wells[ref_label], "DEPTH")
            ref_curve = _curve(wells[ref_label], corr_curve)

            if ref_depth is not None and ref_curve is not None:
                for other_label in labels[1:]:
                    other_depth = _curve(wells[other_label], "DEPTH")
                    other_curve = _curve(wells[other_label], corr_curve)
                    if other_depth is None or other_curve is None:
                        st.warning(f"Curve '{corr_curve}' not found in {other_label}.")
                        continue
                    try:
                        result = correlator.correlate_curves(
                            ref_depth, ref_curve,
                            other_depth, other_curve,
                            well_a=ref_label, well_b=other_label,
                            curve_name=corr_curve, window_m=float(window_m),
                            resample_step_m=float(resample_m),
                        )
                        results.append(result)
                        qual = "🟢" if result.correlation_coefficient > 0.6 else \
                               "🟡" if result.correlation_coefficient > 0.3 else "🔴"
                        st.info(
                            f"{qual} **{ref_label} → {other_label}** | "
                            f"Shift: **{result.optimal_shift_m:+.1f} m** | "
                            f"r = **{result.correlation_coefficient:.3f}**"
                        )
                    except Exception as exc:
                        st.error(f"Correlation {ref_label}↔{other_label} failed: {exc}")

            st.session_state["corr_results"] = results

# ---------------------------------------------------------------------------
# Propagate formation tops
# ---------------------------------------------------------------------------
if propagate_btn and wells:
    from backend.services.geology.correlation import WellCorrelator
    correlator = WellCorrelator()
    labels = list(wells.keys())
    if source_well_idx < len(labels):
        src_label = labels[source_well_idx]
        src_data = wells[src_label]
        src_depth = _curve(src_data, "DEPTH")
        src_gr = _curve(src_data, "GR")
        propagated: dict[str, dict] = {}

        if src_depth is not None and src_gr is not None:
            for tgt_label, tgt_data in wells.items():
                if tgt_label == src_label:
                    continue
                tgt_depth = _curve(tgt_data, "DEPTH")
                tgt_gr = _curve(tgt_data, "GR")
                if tgt_depth is None or tgt_gr is None:
                    continue
                try:
                    top = correlator.propagate_formation_top(
                        float(source_depth), src_depth, src_gr,
                        tgt_depth, tgt_gr,
                        source_well=src_label, target_well=tgt_label,
                        formation_name=source_formation, window_m=float(window_m),
                    )
                    propagated[tgt_label] = {
                        "predicted_depth_m": top.predicted_depth_m,
                        "shift_m": top.shift_applied_m,
                        "confidence": top.confidence,
                    }
                    badge = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(top.confidence, "❓")
                    st.success(
                        f"{badge} **{tgt_label}** — {source_formation} predicted at "
                        f"**{top.predicted_depth_m:.1f} m** "
                        f"(shift {top.shift_applied_m:+.1f} m, {top.confidence} confidence)"
                    )
                except Exception as exc:
                    st.warning(f"{tgt_label}: propagation failed — {exc}")

        st.session_state["propagated_tops"] = propagated

# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------
if not wells:
    st.info("📁 Enter LAS cache keys in the sidebar and click **Load All Wells**.")
    st.stop()

# ---------------------------------------------------------------------------
# Multi-well log panel
# ---------------------------------------------------------------------------
labels = list(wells.keys())
n_w = len(labels)
propagated_tops = st.session_state.get("propagated_tops", {})

fig = make_subplots(
    rows=1, cols=n_w, shared_yaxes=True,
    subplot_titles=labels,
    horizontal_spacing=0.02,
)

COLOURS_MULTI = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c"]

for col_i, label in enumerate(labels, 1):
    data = wells[label]
    depth_w = _curve(data, "DEPTH")
    gr_w = _curve(data, corr_curve)
    if depth_w is None or gr_w is None:
        continue

    d_mask = (depth_w >= depth_min) & (depth_w <= depth_max)
    depth_d = depth_w[d_mask]
    curve_d = gr_w[d_mask]

    colour = COLOURS_MULTI[(col_i - 1) % len(COLOURS_MULTI)]
    fig.add_trace(go.Scatter(
        x=curve_d, y=depth_d, mode="lines",
        name=f"{label} {corr_curve}",
        line=dict(color=colour, width=1.2),
    ), row=1, col=col_i)
    fig.add_trace(go.Scatter(
        x=curve_d, y=depth_d, fill="tozerox",
        fillcolor=colour.replace(")", ",0.12)").replace("rgb", "rgba")
                   if colour.startswith("rgb") else colour + "1f",
        line=dict(width=0), showlegend=False,
    ), row=1, col=col_i)

    # Source formation top
    if col_i - 1 == source_well_idx and source_depth:
        fig.add_hline(y=float(source_depth),
                      line=dict(color="#3498db", width=1.5, dash="dash"),
                      annotation_text=source_formation,
                      annotation_font=dict(color="#3498db", size=9),
                      row=1, col=col_i)

    # Propagated tops
    if label in propagated_tops:
        pred_d = propagated_tops[label]["predicted_depth_m"]
        conf = propagated_tops[label]["confidence"]
        top_colour = {"high": "#27ae60", "medium": "#f39c12", "low": "#e74c3c"}.get(conf, "#888")
        fig.add_hline(y=pred_d,
                      line=dict(color=top_colour, width=1.2, dash="dot"),
                      annotation_text=f"~{source_formation}",
                      annotation_font=dict(color=top_colour, size=8),
                      row=1, col=col_i)

fig.update_yaxes(autorange="reversed", gridcolor="rgba(255,255,255,0.06)",
                 title_text="Depth (m MD)", row=1, col=1)
for ci in range(1, n_w + 1):
    fig.update_xaxes(title_text=corr_curve, gridcolor="rgba(255,255,255,0.06)",
                     row=1, col=ci)

fig.update_layout(
    title=f"Multi-Well Correlation — {corr_curve}",
    height=fig_height,
    plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
    font=dict(color="#e0e0e0"),
    showlegend=False,
    margin=dict(l=60, r=20, t=60, b=30),
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Correlation matrix
# ---------------------------------------------------------------------------
corr_results = st.session_state.get("corr_results", [])
if corr_results:
    st.divider()
    st.subheader("Cross-Correlation Results")
    import pandas as pd
    rows = []
    for r in corr_results:
        rows.append({
            "Well A": r.well_a, "Well B": r.well_b,
            "Curve": r.curve,
            "Optimal shift (m)": f"{r.optimal_shift_m:+.1f}",
            "Correlation r": f"{r.correlation_coefficient:.4f}",
            "Quality": "🟢 Good" if r.correlation_coefficient > 0.6
                       else ("🟡 Fair" if r.correlation_coefficient > 0.3 else "🔴 Poor"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
