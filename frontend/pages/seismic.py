"""
QlSAD Seismic Viewer — Streamlit Page (Phase 5)
=================================================
Interactive seismic interpretation workspace:
  - SEG-Y file upload and header inspection
  - Inline / crossline section display with Plotly heatmap
  - Amplitude conditioning (AGC, bandpass)
  - Seismic attribute panels (envelope, sweetness, frequency)
  - Well-to-seismic tie display
  - Time slice extraction
  - Survey geometry map
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
import time
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

st.set_page_config(page_title="Seismic — QlSAD", page_icon="🌊", layout="wide")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "segy_dataset" not in st.session_state:
    st.session_state["segy_dataset"] = None
if "segy_summary" not in st.session_state:
    st.session_state["segy_summary"] = None

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
## 🌊 Seismic Interpretation Workspace
##### SEG-Y ingestion · Inline / crossline display · Attributes · Well tie
""")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 SEG-Y File")
    segy_upload = st.file_uploader(
        "Upload SEG-Y file", type=["segy", "sgy", "seg"],
        help="Upload a 2D or 3D SEG-Y file. Large files may take a moment to load.",
    )
    load_data_cb = st.checkbox("Load trace data", value=True,
                                help="Load full trace array. Disable for geometry scan only.")
    max_traces_inp = st.number_input("Max traces to load", 0, 500_000, 10_000,
                                      help="0 = all traces")
    parse_btn = st.button("▶ Parse SEG-Y", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### 🎛️ Display Settings")
    colorscale = st.selectbox("Colour scale", ["RdBu_r", "Greys", "Viridis", "Seismic"])
    clip_pct = st.slider("Amplitude clip %", 50, 99, 98)
    agc_cb = st.checkbox("Apply AGC", value=True)
    agc_win = st.slider("AGC window (ms)", 50, 1000, 250, 25)
    bp_cb = st.checkbox("Bandpass filter", value=False)
    if bp_cb:
        f1, f2 = st.slider("Bandpass low-cut (Hz)", 1, 50, (5, 10))
        f3, f4 = st.slider("Bandpass high-cut (Hz)", 30, 200, (80, 100))

# ---------------------------------------------------------------------------
# Parse SEG-Y
# ---------------------------------------------------------------------------
if parse_btn and segy_upload is not None:
    with st.spinner(f"Parsing {segy_upload.name}…"):
        try:
            from backend.services.seismic.parser import SEGYParser
            content = segy_upload.read()
            max_tr = int(max_traces_inp) or None
            parser = SEGYParser()
            t0 = time.perf_counter()
            dataset = parser.parse_bytes(
                content, filename=segy_upload.name,
                load_data=load_data_cb, max_traces=max_tr,
            )
            elapsed = time.perf_counter() - t0
            st.session_state["segy_dataset"] = dataset
            st.session_state["segy_summary"] = dataset.to_summary()
            st.success(
                f"✅ Parsed **{segy_upload.name}** in {elapsed:.1f}s — "
                f"{dataset.geometry.total_traces:,} traces, "
                f"{dataset.sample_count} samples @ {dataset.sample_interval_ms} ms"
            )
        except Exception as exc:
            st.error(f"SEG-Y parse failed: {exc}")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
dataset = st.session_state.get("segy_dataset")
summary = st.session_state.get("segy_summary")

if dataset is None:
    st.info("📂 Upload a SEG-Y file in the sidebar to begin.")
    st.stop()

if dataset.data is None:
    st.warning("⚠️ Trace data not loaded. Re-parse with 'Load trace data' enabled to display sections.")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_meta, tab_section, tab_attrib, tab_tslice, tab_welltie = st.tabs([
    "📋 Survey Metadata",
    "📊 Sections",
    "🎨 Attributes",
    "⏱️ Time Slices",
    "🔗 Well Tie",
])

# ============================================================
# TAB 1 — METADATA
# ============================================================
with tab_meta:
    g = dataset.geometry
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Survey type", g.survey_type)
    col2.metric("Total traces", f"{g.total_traces:,}")
    col3.metric("Record length", f"{dataset.record_length_ms:.0f} ms")
    col4.metric("Sample interval", f"{dataset.sample_interval_ms} ms")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Inline range", f"{g.inline_min}–{g.inline_max}")
    col6.metric("XLine range", f"{g.crossline_min}–{g.crossline_max}")
    col7.metric("Bin size IL", f"{g.bin_size_il_m:.1f} m")
    col8.metric("Bin size XL", f"{g.bin_size_xl_m:.1f} m")

    col9, col10, col11, col12 = st.columns(4)
    col9.metric("Data format", dataset.data_format)
    col10.metric("Coordinate units", g.coordinate_units)
    col11.metric("X range", f"{g.x_min:.0f}–{g.x_max:.0f}")
    col12.metric("Y range", f"{g.y_min:.0f}–{g.y_max:.0f}")

    if summary.get("warnings"):
        for w in summary["warnings"]:
            st.warning(w)

    st.divider()
    st.subheader("Text Header")
    st.code(dataset.text_header[:1600] if dataset.text_header else "[No text header]",
            language="text")

    # Survey footprint map
    if dataset.cdp_x is not None and dataset.cdp_y is not None:
        valid_xy = (dataset.cdp_x != 0) & (dataset.cdp_y != 0)
        if valid_xy.any():
            st.subheader("Survey Footprint")
            fig_map = go.Figure(go.Scatter(
                x=dataset.cdp_x[valid_xy], y=dataset.cdp_y[valid_xy],
                mode="markers", marker=dict(size=2, color="#3498db", opacity=0.4),
                name="CDP locations",
            ))
            fig_map.update_layout(
                xaxis_title="X (m)", yaxis_title="Y (m)",
                height=400, plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                font=dict(color="#e0e0e0"),
            )
            st.plotly_chart(fig_map, use_container_width=True)

# ============================================================
# TAB 2 — SECTIONS
# ============================================================
with tab_section:
    if dataset.data is None:
        st.warning("Load trace data to display sections.")
        st.stop()

    from backend.services.seismic.trace_extractor import TraceExtractor
    extractor = TraceExtractor(dataset)

    section_type = st.radio("Section type", ["Inline", "Crossline"], horizontal=True)
    g = dataset.geometry

    if section_type == "Inline":
        default_il = g.inline_min + (g.inline_max - g.inline_min) // 2
        line_num = st.number_input("Inline number",
                                    min_value=g.inline_min, max_value=g.inline_max,
                                    value=default_il, step=1)
        extract_fn = extractor.extract_inline
    else:
        default_xl = g.crossline_min + (g.crossline_max - g.crossline_min) // 2
        line_num = st.number_input("Crossline number",
                                    min_value=g.crossline_min, max_value=g.crossline_max,
                                    value=default_xl, step=1)
        extract_fn = extractor.extract_crossline

    t_min = st.slider("Time min (ms)", 0.0, dataset.record_length_ms,
                       0.0, 10.0)
    t_max = st.slider("Time max (ms)", 0.0, dataset.record_length_ms,
                       dataset.record_length_ms, 10.0)

    if st.button("📊 Display Section", type="primary"):
        try:
            with st.spinner("Extracting section…"):
                section = extract_fn(int(line_num))

            if agc_cb:
                with st.spinner("Applying AGC…"):
                    section = extractor.apply_agc(section, window_ms=agc_win)
            if bp_cb:
                section = extractor.apply_bandpass(section, f1=f1, f2=f2, f3=f3, f4=f4)

            # Crop time
            t_mask = (section.time_axis_ms >= t_min) & (section.time_axis_ms <= t_max)
            data_crop = section.data[:, t_mask]
            time_crop = section.time_axis_ms[t_mask]

            # Amplitude clip
            vmax = float(np.nanpercentile(np.abs(data_crop), clip_pct))
            vmin = -vmax

            fig_sec = go.Figure(go.Heatmap(
                z=data_crop.T,
                x=section.trace_labels,
                y=time_crop,
                colorscale=colorscale,
                zmin=vmin, zmax=vmax,
                showscale=True,
                colorbar=dict(title="Amplitude"),
            ))
            fig_sec.update_yaxes(autorange="reversed", title="TWT (ms)")
            xl_title = "Crossline" if section_type == "Inline" else "Inline"
            fig_sec.update_xaxes(title=xl_title)
            fig_sec.update_layout(
                title=f"{section_type} {int(line_num)} — {section.n_traces} traces",
                height=600, plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                font=dict(color="#e0e0e0"),
            )
            st.plotly_chart(fig_sec, use_container_width=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("Traces", section.n_traces)
            m2.metric("RMS amplitude", f"{section.rms_amplitude:.4f}")
            m3.metric("Conditioned", ", ".join(section.conditioned) or "raw")

        except Exception as exc:
            st.error(f"Section extraction failed: {exc}")


# ============================================================
# TAB 3 — ATTRIBUTES
# ============================================================
with tab_attrib:
    if dataset.data is None:
        st.warning("Load trace data to compute attributes.")
        st.stop()

    from backend.services.seismic.trace_extractor import TraceExtractor
    from backend.services.seismic.attributes import AttributeEngine

    st.subheader("Seismic Attribute Computation")
    g = dataset.geometry
    attrib_il = st.number_input("Inline for attribute",
                                 min_value=g.inline_min, max_value=g.inline_max,
                                 value=g.inline_min + (g.inline_max - g.inline_min) // 2)
    attrib_choice = st.multiselect(
        "Attributes to compute",
        ["envelope", "instantaneous_phase", "instantaneous_frequency",
         "sweetness", "rms_amplitude"],
        default=["envelope", "sweetness"],
    )
    win_ms_attr = st.slider("Window (ms) for windowed attributes", 50, 500, 100, 25)

    if st.button("🎨 Compute Attributes", type="primary") and attrib_choice:
        try:
            ext = TraceExtractor(dataset)
            with st.spinner("Extracting inline…"):
                section = ext.extract_inline(int(attrib_il))
                if agc_cb:
                    section = ext.apply_agc(section, window_ms=agc_win)

            engine = AttributeEngine(sample_interval_ms=dataset.sample_interval_ms)
            n_cols = len(attrib_choice)
            fig_a = make_subplots(
                rows=1, cols=n_cols, shared_yaxes=True,
                subplot_titles=attrib_choice, horizontal_spacing=0.02,
            )

            for col_i, attr_name in enumerate(attrib_choice, 1):
                fn = getattr(engine, attr_name, None)
                if fn:
                    if attr_name == "rms_amplitude":
                        attr_result = engine.rms_amplitude(section.data, window_ms=win_ms_attr)
                    else:
                        attr_result = fn(section.data)

                    vmax_a = float(np.nanpercentile(np.abs(attr_result.data), 98))
                    fig_a.add_trace(go.Heatmap(
                        z=attr_result.data.T,
                        x=section.trace_labels,
                        y=section.time_axis_ms,
                        colorscale="Viridis",
                        zmin=0 if attr_name not in ("instantaneous_phase",) else -180,
                        zmax=vmax_a if attr_name != "instantaneous_phase" else 180,
                        showscale=True,
                        colorbar=dict(title=attr_result.units, x=col_i / n_cols),
                    ), row=1, col=col_i)

            fig_a.update_yaxes(autorange="reversed", title="TWT (ms)", row=1, col=1)
            fig_a.update_layout(
                height=550, plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                font=dict(color="#e0e0e0"),
            )
            st.plotly_chart(fig_a, use_container_width=True)

        except Exception as exc:
            st.error(f"Attribute computation failed: {exc}")


# ============================================================
# TAB 4 — TIME SLICES
# ============================================================
with tab_tslice:
    if dataset.data is None or dataset.geometry.survey_type != "3D":
        st.warning("Time slices require a loaded 3D SEG-Y dataset.")
        st.stop()

    st.subheader("Horizontal Time Slice")
    slice_time = st.slider("TWT (ms)", 0.0, dataset.record_length_ms,
                            dataset.record_length_ms / 3, dataset.sample_interval_ms)

    if st.button("⏱️ Extract Time Slice", type="primary"):
        try:
            from backend.services.seismic.trace_extractor import TraceExtractor
            ext = TraceExtractor(dataset)
            with st.spinner("Extracting time slice…"):
                tslice = ext.extract_time_slice(slice_time)

            vmax_ts = float(np.nanpercentile(np.abs(tslice.data[~np.isnan(tslice.data)]), clip_pct))

            fig_ts = go.Figure(go.Heatmap(
                z=tslice.data,
                colorscale=colorscale,
                zmin=-vmax_ts, zmax=vmax_ts,
                colorbar=dict(title="Amplitude"),
            ))
            fig_ts.update_layout(
                title=f"Time slice @ {tslice.line_number:.0f} ms TWT",
                xaxis_title="Crossline", yaxis_title="Inline",
                height=500, plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                font=dict(color="#e0e0e0"),
            )
            st.plotly_chart(fig_ts, use_container_width=True)
            nan_pct = float(np.isnan(tslice.data).sum() / tslice.data.size * 100)
            st.caption(f"Coverage: {100 - nan_pct:.1f}% | "
                       f"Size: {tslice.data.shape[0]}×{tslice.data.shape[1]} bins")

        except Exception as exc:
            st.error(f"Time slice failed: {exc}")


# ============================================================
# TAB 5 — WELL TIE
# ============================================================
with tab_welltie:
    st.subheader("🔗 Synthetic Seismogram & Well Tie")
    st.caption("Requires a cached LAS dataset with DT and RHOB curves.")

    las_key = st.text_input("LAS cache key", placeholder="las_data:ui_A1_NC174_las")
    wavelet_freq = st.slider("Ricker wavelet frequency (Hz)", 10, 80, 35)
    wavelet_phase = st.slider("Phase rotation (°)", -90, 90, 0, 5)

    if st.button("🔗 Generate Synthetic", type="primary") and las_key:
        try:
            from backend.cache.redis_client import get_redis
            from backend.services.seismic.well_tie import WellTieEngine

            async def _load():
                redis = await get_redis()
                return await redis.get_json("las_datasets", las_key)

            cached = asyncio.run(_load())
            if not cached:
                st.error("LAS cache key not found.")
                st.stop()

            curves_c = cached["curves"]
            header_c = cached.get("header", {})

            def _cv(n):
                raw = curves_c.get(n, [])
                return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)

            engine = WellTieEngine(
                sample_interval_ms=dataset.sample_interval_ms,
                record_length_ms=dataset.record_length_ms,
            )
            with st.spinner("Building synthetic…"):
                synth = engine.generate_synthetic(
                    _cv("DEPTH"), _cv("DT"), _cv("RHOB"),
                    well_name=header_c.get("well_name", "Well"),
                    wavelet_freq_hz=float(wavelet_freq),
                    wavelet_phase_deg=float(wavelet_phase),
                )

            # Display synthetic trace
            fig_wt = make_subplots(rows=1, cols=3, shared_yaxes=True,
                                    subplot_titles=["Acoustic Impedance", "RC Series", "Synthetic"],
                                    horizontal_spacing=0.04)

            t_axis = synth.twt_axis_ms
            fig_wt.add_trace(go.Scatter(x=synth.ai_time, y=t_axis, mode="lines",
                                         name="AI", line=dict(color="#e74c3c", width=1.2)),
                              row=1, col=1)
            fig_wt.add_trace(go.Scatter(x=synth.rc_series, y=t_axis, mode="lines",
                                         name="RC", line=dict(color="#f39c12", width=0.8)),
                              row=1, col=2)
            fig_wt.add_trace(go.Scatter(x=synth.synthetic, y=t_axis, mode="lines",
                                         name="Synthetic", line=dict(color="#27ae60", width=1.5)),
                              row=1, col=3)
            # Positive fill
            fig_wt.add_trace(go.Scatter(
                x=np.where(synth.synthetic > 0, synth.synthetic, 0),
                y=t_axis, fill="tozerox", fillcolor="rgba(39,174,96,0.3)",
                line=dict(width=0), showlegend=False,
            ), row=1, col=3)

            # Formation tops
            for fname, twt in synth.formation_tops_twt.items():
                for c in range(1, 4):
                    fig_wt.add_hline(y=twt, line=dict(color="#3498db", width=1, dash="dash"),
                                      annotation_text=fname, row=1, col=c)

            fig_wt.update_yaxes(autorange="reversed", title="TWT (ms)", row=1, col=1)
            fig_wt.update_layout(
                height=700, plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                font=dict(color="#e0e0e0"),
                title=f"Synthetic Seismogram — {synth.well_name} | Wavelet: {synth.wavelet.name}",
            )
            st.plotly_chart(fig_wt, use_container_width=True)

        except Exception as exc:
            st.error(f"Well tie failed: {exc}")
            import traceback; st.exception(exc)
