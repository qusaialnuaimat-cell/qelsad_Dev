"""
QlSAD Seismic Interpretation Dashboard — Streamlit Page (Phase 7)
===================================================================
Full enterprise seismic interpretation workspace integrating the
SeismicViewer component with all Phase 5 capabilities:
  - SEG-Y upload and survey metadata display
  - Interactive inline / crossline section with SeismicViewer
  - Amplitude conditioning (AGC + bandpass)
  - Multi-attribute side-by-side comparison panel
  - Horizontal time slice map display
  - Well-to-seismic synthetic tie panel
  - Formation top annotation across sections
  - Horizon overlay support
  - Export inline as PNG/HTML
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
import base64
import time
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger
from frontend.components.seismic_viewer import SeismicViewer

logger = get_logger(__name__)
settings = get_settings()

st.set_page_config(
    page_title="Seismic Dashboard — QlSAD",
    page_icon="🌊",
    layout="wide",
)

st.markdown("""
## 🌊 Seismic Interpretation Dashboard
##### SEG-Y display · Attributes · Time slices · Well tie · Formation tops
""")
st.divider()

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
for key in ("seis_dataset", "seis_summary", "seis_section",
            "seis_attr_results", "seis_tslice"):
    if key not in st.session_state:
        st.session_state[key] = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 SEG-Y File")
    segy_file = st.file_uploader(
        "Upload SEG-Y", type=["segy", "sgy", "seg"],
        help="2D or 3D SEG-Y. Large files will be parsed with header-scan first.",
    )
    max_traces = st.number_input("Max traces (0 = all)", 0, 1_000_000, 20_000, 1000)
    parse_btn = st.button("▶ Parse SEG-Y", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### 🎛️ Section Settings")
    section_type = st.radio("Section", ["Inline", "Crossline"], horizontal=True)
    line_number = st.number_input("Line number", value=1000, step=1)

    st.markdown("**Conditioning**")
    apply_agc = st.checkbox("AGC", value=True)
    agc_win = st.slider("AGC window (ms)", 50, 1000, 250, 25)
    apply_bp = st.checkbox("Bandpass", value=False)
    if apply_bp:
        f1f2 = st.slider("Low-cut (Hz)", 1, 50, (5, 10))
        f3f4 = st.slider("High-cut (Hz)", 30, 200, (80, 100))
    else:
        f1f2 = (5, 10); f3f4 = (80, 100)

    clip_pct = st.slider("Amplitude clip %", 50, 99, 98)
    colorscale = st.selectbox("Colour scale",
                               ["RdBu_r", "Greys_r", "Seismic", "Viridis", "RdYlGn_r"])

    st.divider()
    st.markdown("### ⏱️ Time Window")
    t_min = st.number_input("T min (ms)", value=0.0, step=100.0)
    t_max_inp = st.number_input("T max (ms)", value=4000.0, step=100.0)

    st.divider()
    st.markdown("### 🏔️ Formation Tops (TWT)")
    tops_txt = st.text_area(
        "name=time_ms per line",
        placeholder="Top Zelten=1850.0\nTop Beda=2240.0",
        height=90,
    )

    st.divider()
    st.markdown("### 🔗 Well Tie")
    las_key_tie = st.text_input("LAS cache key", placeholder="las_data:ui_A1_NC174_las",
                                 key="tie_key")
    wavelet_hz = st.slider("Wavelet freq (Hz)", 10, 80, 35)

# ---------------------------------------------------------------------------
# Parse SEG-Y
# ---------------------------------------------------------------------------
if parse_btn and segy_file is not None:
    with st.spinner(f"Parsing {segy_file.name}…"):
        try:
            from backend.services.seismic.parser import SEGYParser
            content = segy_file.read()
            mt = int(max_traces) or None
            t0 = time.perf_counter()
            parser = SEGYParser()
            dataset = parser.parse_bytes(content, filename=segy_file.name,
                                          load_data=True, max_traces=mt)
            elapsed = time.perf_counter() - t0
            st.session_state["seis_dataset"] = dataset
            st.session_state["seis_summary"] = dataset.to_summary()
            st.session_state["seis_section"] = None
            st.session_state["seis_attr_results"] = None
            st.session_state["seis_tslice"] = None
            g = dataset.geometry
            st.success(
                f"✅ **{segy_file.name}** parsed in {elapsed:.1f}s — "
                f"{g.survey_type} | {g.total_traces:,} traces | "
                f"{dataset.sample_interval_ms} ms | {dataset.record_length_ms:.0f} ms record"
            )
        except Exception as exc:
            st.error(f"Parse failed: {exc}")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
dataset = st.session_state.get("seis_dataset")
summary = st.session_state.get("seis_summary")

if dataset is None:
    st.info("📂 Upload a SEG-Y file and click **Parse SEG-Y**.")
    st.stop()

# ---------------------------------------------------------------------------
# Survey info strip
# ---------------------------------------------------------------------------
g = dataset.geometry
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Survey type", g.survey_type)
c2.metric("Total traces", f"{g.total_traces:,}")
c3.metric("Inline range", f"{g.inline_min}–{g.inline_max}")
c4.metric("XL range", f"{g.crossline_min}–{g.crossline_max}")
c5.metric("Record length", f"{dataset.record_length_ms:.0f} ms")
c6.metric("Sample interval", f"{dataset.sample_interval_ms} ms")
st.divider()

# ---------------------------------------------------------------------------
# Parse formation tops
# ---------------------------------------------------------------------------
formation_tops: dict[str, float] = {}
for line in tops_txt.strip().splitlines():
    if "=" in line:
        n, v = line.split("=", 1)
        try:
            formation_tops[n.strip()] = float(v.strip())
        except ValueError:
            pass

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_section, tab_compare, tab_tslice, tab_welltie, tab_meta = st.tabs([
    "📊 Section", "🎨 Attribute Compare", "⏱️ Time Slice",
    "🔗 Well Tie", "📋 Survey Info",
])

# ============================================================
# TAB — SECTION
# ============================================================
with tab_section:
    col_extract, _ = st.columns([1, 3])
    with col_extract:
        extract_btn = st.button("🖼️ Display Section", type="primary",
                                 use_container_width=True)

    if extract_btn:
        if dataset.data is None:
            st.error("Trace data not loaded. Re-parse with load_data enabled.")
        else:
            try:
                from backend.services.seismic.trace_extractor import TraceExtractor
                extractor = TraceExtractor(dataset)
                with st.spinner("Extracting section…"):
                    if section_type == "Inline":
                        section = extractor.extract_inline(int(line_number))
                    else:
                        section = extractor.extract_crossline(int(line_number))

                    if apply_agc:
                        section = extractor.apply_agc(section, window_ms=agc_win)
                    if apply_bp:
                        section = extractor.apply_bandpass(
                            section, f1=f1f2[0], f2=f1f2[1],
                            f3=f3f4[0], f4=f3f4[1],
                        )

                st.session_state["seis_section"] = section

            except Exception as exc:
                st.error(f"Extraction failed: {exc}")

    section = st.session_state.get("seis_section")
    if section is not None:
        viewer = SeismicViewer(
            data=section.data,
            time_axis_ms=section.time_axis_ms,
            trace_labels=section.trace_labels,
            title=f"{section_type} {int(line_number)} — {dataset.filename}",
        )
        for fname, ftwt in formation_tops.items():
            viewer.add_formation_top(fname, ftwt)

        fig_sec = viewer.build(
            height=620,
            clip_pct=float(clip_pct),
            colorscale=colorscale,
            t_min_ms=float(t_min),
            t_max_ms=float(t_max_inp),
            x_title="Crossline" if section_type == "Inline" else "Inline",
        )
        st.plotly_chart(fig_sec, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Traces", section.n_traces)
        m2.metric("Samples", section.n_samples)
        m3.metric("RMS amplitude", f"{section.rms_amplitude:.5f}")
        m4.metric("Processing", ", ".join(section.conditioned) or "raw")

        # Export
        col_html, _ = st.columns([1, 4])
        with col_html:
            import io
            buf = io.StringIO()
            fig_sec.write_html(buf)
            st.download_button(
                "⬇️ Export HTML",
                data=buf.getvalue().encode(),
                file_name=f"{section_type}_{int(line_number)}.html",
                mime="text/html",
            )


# ============================================================
# TAB — ATTRIBUTE COMPARE
# ============================================================
with tab_compare:
    if dataset.data is None:
        st.warning("Load trace data to compute attributes.")
    else:
        attr_choices = st.multiselect(
            "Select attributes to compare (max 4)",
            ["envelope", "instantaneous_phase", "instantaneous_frequency",
             "sweetness", "rms_amplitude", "similarity"],
            default=["envelope", "sweetness"],
            max_selections=4,
        )
        attr_line = st.number_input("Inline for attributes", value=int(line_number),
                                     step=1, key="attr_il")

        if st.button("🎨 Compute & Compare", type="primary") and attr_choices:
            try:
                from backend.services.seismic.trace_extractor import TraceExtractor
                from backend.services.seismic.attributes import AttributeEngine
                from plotly.subplots import make_subplots

                extractor = TraceExtractor(dataset)
                section = extractor.extract_inline(int(attr_line))
                if apply_agc:
                    section = extractor.apply_agc(section, window_ms=agc_win)

                engine = AttributeEngine(sample_interval_ms=dataset.sample_interval_ms)
                n_attrs = len(attr_choices)
                fig_cmp = make_subplots(
                    rows=1, cols=n_attrs, shared_yaxes=True,
                    subplot_titles=attr_choices, horizontal_spacing=0.02,
                )

                attr_fn_map = {
                    "envelope": engine.envelope,
                    "instantaneous_phase": engine.instantaneous_phase,
                    "instantaneous_frequency": engine.instantaneous_frequency,
                    "sweetness": engine.sweetness,
                    "rms_amplitude": lambda d: engine.rms_amplitude(d, window_ms=100.0),
                    "similarity": lambda d: engine.similarity(d, window_samples=9),
                }

                cs_map = {
                    "envelope": "Hot", "instantaneous_phase": "RdBu",
                    "instantaneous_frequency": "Viridis", "sweetness": "YlOrRd",
                    "rms_amplitude": "Plasma", "similarity": "RdYlGn",
                }

                for ci, attr_name in enumerate(attr_choices, 1):
                    fn = attr_fn_map.get(attr_name, engine.envelope)
                    with st.spinner(f"Computing {attr_name}…"):
                        result = fn(section.data)
                    vmax_a = float(np.nanpercentile(np.abs(result.data), 98))
                    cs = cs_map.get(attr_name, "Viridis")
                    fig_cmp.add_trace(go.Heatmap(
                        z=result.data.T,
                        x=section.trace_labels,
                        y=section.time_axis_ms,
                        colorscale=cs,
                        zmin=-vmax_a if attr_name == "instantaneous_phase" else 0,
                        zmax=vmax_a,
                        showscale=True,
                        colorbar=dict(title=result.units, thickness=10, len=0.6,
                                      titlefont=dict(color="#e0e0e0", size=9),
                                      tickfont=dict(color="#e0e0e0", size=8),
                                      x=ci / n_attrs),
                    ), row=1, col=ci)
                    for fname, ftwt in formation_tops.items():
                        fig_cmp.add_hline(y=ftwt,
                                          line=dict(color="#3498db", width=1, dash="dash"),
                                          annotation_text=fname,
                                          annotation_font=dict(color="#3498db", size=8),
                                          row=1, col=ci)

                fig_cmp.update_yaxes(autorange="reversed",
                                      gridcolor="rgba(255,255,255,0.06)",
                                      title_text="TWT (ms)", row=1, col=1)
                fig_cmp.update_layout(
                    height=560, plot_bgcolor="#0d1117", paper_bgcolor="#161b22",
                    font=dict(color="#c9d1d9"),
                    title=f"Attribute Comparison — Inline {int(attr_line)}",
                )
                st.plotly_chart(fig_cmp, use_container_width=True)
                st.session_state["seis_attr_results"] = attr_choices

            except Exception as exc:
                st.error(f"Attribute computation failed: {exc}")


# ============================================================
# TAB — TIME SLICE
# ============================================================
with tab_tslice:
    if dataset.data is None or dataset.geometry.survey_type != "3D":
        st.warning("Time slices require loaded 3D data.")
    else:
        slice_t = st.slider(
            "TWT (ms)", 0.0, float(dataset.record_length_ms),
            float(dataset.record_length_ms) / 3, float(dataset.sample_interval_ms),
        )
        if st.button("⏱️ Extract Slice", type="primary"):
            try:
                from backend.services.seismic.trace_extractor import TraceExtractor
                ext = TraceExtractor(dataset)
                with st.spinner("Extracting slice…"):
                    tslice = ext.extract_time_slice(float(slice_t))
                st.session_state["seis_tslice"] = tslice
            except Exception as exc:
                st.error(f"Slice failed: {exc}")

        tslice = st.session_state.get("seis_tslice")
        if tslice is not None:
            flat = tslice.data[~np.isnan(tslice.data)]
            vmax_ts = float(np.percentile(np.abs(flat), clip_pct)) if len(flat) else 1.0

            fig_ts = go.Figure(go.Heatmap(
                z=tslice.data,
                colorscale=colorscale,
                zmin=-vmax_ts, zmax=vmax_ts,
                colorbar=dict(title="Amplitude",
                              titlefont=dict(color="#c9d1d9", size=10),
                              tickfont=dict(color="#c9d1d9", size=9)),
            ))
            fig_ts.update_layout(
                title=f"Time Slice @ {tslice.line_number:.0f} ms TWT",
                xaxis=dict(title="Crossline", gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(title="Inline", gridcolor="rgba(255,255,255,0.06)"),
                height=520, plot_bgcolor="#0d1117", paper_bgcolor="#161b22",
                font=dict(color="#c9d1d9"),
            )
            st.plotly_chart(fig_ts, use_container_width=True)

            cov = float((~np.isnan(tslice.data)).sum() / tslice.data.size * 100)
            st.caption(f"Coverage: {cov:.1f}% | Size: {tslice.data.shape}")


# ============================================================
# TAB — WELL TIE
# ============================================================
with tab_welltie:
    if not las_key_tie.strip():
        st.info("Enter a LAS cache key in the sidebar to generate a synthetic seismogram.")
    elif dataset.data is None:
        st.warning("Trace data must be loaded for well tie display.")
    else:
        if st.button("🔗 Generate Well Tie", type="primary"):
            with st.spinner("Building synthetic seismogram…"):
                try:
                    from backend.cache.redis_client import get_redis
                    from backend.services.seismic.well_tie import WellTieEngine
                    from backend.services.seismic.trace_extractor import TraceExtractor

                    async def _load_las():
                        r = await get_redis()
                        return await r.get_json("las_datasets", las_key_tie.strip())
                    cached = asyncio.run(_load_las())
                    if not cached:
                        st.error("LAS cache key not found.")
                        st.stop()

                    c_raw = cached.get("curves", {})
                    header_tie = cached.get("header", {})

                    def _cv(n):
                        raw = c_raw.get(n, [])
                        return np.array([float("nan") if v is None else v
                                         for v in raw], dtype=np.float32) if raw else None

                    depth_t = _cv("DEPTH"); dt_t = _cv("DT"); rhob_t = _cv("RHOB")

                    if depth_t is None or dt_t is None or rhob_t is None:
                        st.error("DT and RHOB required for synthetic generation.")
                        st.stop()

                    engine = WellTieEngine(
                        sample_interval_ms=dataset.sample_interval_ms,
                        record_length_ms=dataset.record_length_ms,
                    )
                    synth = engine.generate_synthetic(
                        depth_t, dt_t, rhob_t,
                        well_name=header_tie.get("well_name", "Well"),
                        wavelet_freq_hz=float(wavelet_hz),
                    )

                    # Get nearest seismic trace
                    extractor = TraceExtractor(dataset)
                    section_tie = extractor.extract_inline(
                        int(line_number) if section_type == "Inline" else
                        dataset.geometry.inline_min
                    )
                    # Use centre trace as "real" seismic
                    centre_idx = section_tie.n_traces // 2
                    real_trace = section_tie.data[centre_idx]

                    # Cross-correlate
                    tie_result = engine.cross_correlate_tie(synth, real_trace)

                    # Build viewer with synthetic overlay
                    viewer_tie = SeismicViewer(
                        data=section_tie.data,
                        time_axis_ms=section_tie.time_axis_ms,
                        trace_labels=section_tie.trace_labels,
                        title=f"Well Tie — {synth.well_name} | "
                              f"r={tie_result.correlation:.3f} | "
                              f"shift={tie_result.optimal_shift_ms:+.1f} ms | "
                              f"{tie_result.quality}",
                    )
                    viewer_tie.add_synthetic_overlay(
                        tie_result.shifted_synthetic,
                        trace_index=centre_idx,
                        label=f"Synthetic ({synth.wavelet.name})",
                    )
                    for fname, ftwt in synth.formation_tops_twt.items():
                        viewer_tie.add_formation_top(fname, ftwt)

                    fig_tie = viewer_tie.build(
                        height=640, clip_pct=float(clip_pct), colorscale=colorscale,
                        t_min_ms=float(t_min), t_max_ms=float(t_max_inp),
                    )
                    st.plotly_chart(fig_tie, use_container_width=True)

                    # Tie quality metrics
                    q_badge = {"GOOD": "🟢", "FAIR": "🟡", "POOR": "🔴"}.get(tie_result.quality, "❓")
                    st.info(
                        f"{q_badge} **Tie quality: {tie_result.quality}** | "
                        f"r = {tie_result.correlation:.4f} | "
                        f"Shift = {tie_result.optimal_shift_ms:+.1f} ms | "
                        f"Wavelet: {synth.wavelet.name}"
                    )

                    if synth.formation_tops_twt:
                        st.subheader("Formation Tops (TWT)")
                        import pandas as pd
                        st.dataframe(
                            pd.DataFrame([
                                {"Formation": k, "TWT (ms)": v}
                                for k, v in synth.formation_tops_twt.items()
                            ]),
                            use_container_width=True, hide_index=True,
                        )

                except Exception as exc:
                    st.error(f"Well tie failed: {exc}")
                    import traceback; st.exception(exc)


# ============================================================
# TAB — SURVEY INFO
# ============================================================
with tab_meta:
    if summary:
        import pandas as pd
        meta_rows = [
            ("Filename", summary["filename"]),
            ("Survey type", summary["survey_type"]),
            ("Data format", summary["data_format"]),
            ("Sample interval", f"{summary['sample_interval_ms']} ms"),
            ("Record length", f"{summary['record_length_ms']:.0f} ms"),
            ("Samples per trace", str(summary["sample_count"])),
            ("Total traces", f"{summary['total_traces']:,}"),
            ("Inline range", f"{summary['inline_range'][0]}–{summary['inline_range'][1]}"),
            ("Crossline range", f"{summary['crossline_range'][0]}–{summary['crossline_range'][1]}"),
            ("Bin size IL", f"{summary['bin_size_il_m']:.1f} m"),
            ("Bin size XL", f"{summary['bin_size_xl_m']:.1f} m"),
            ("X range", f"{summary['x_range'][0]:.0f}–{summary['x_range'][1]:.0f}"),
            ("Y range", f"{summary['y_range'][0]:.0f}–{summary['y_range'][1]:.0f}"),
            ("Coordinate units", summary["coordinate_units"]),
        ]
        df_meta = pd.DataFrame(meta_rows, columns=["Property", "Value"])
        st.dataframe(df_meta, use_container_width=True, hide_index=True)

        if summary.get("warnings"):
            st.divider()
            st.subheader("Warnings")
            for w in summary["warnings"]:
                st.warning(w)

        st.divider()
        st.subheader("Text Header")
        st.code(dataset.text_header[:2400] if dataset.text_header else "[No text header]",
                language="text")
