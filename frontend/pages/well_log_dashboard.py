"""
QlSAD Well Log Dashboard — Streamlit Page (Phase 7)
=====================================================
Enterprise well-log interpretation workspace providing:
  - Multi-track log display using the LogTrackBuilder component
  - GR / RHOB+NPHI / RT / Petrophysics track layout
  - Formation top overlay from the database or user input
  - Depth zone annotations and net-pay band highlighting
  - Quick-look statistics panel
  - LAS cache key lookup and direct curve access
  - Export-ready figure download
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import asyncio
from typing import Any

import numpy as np
import streamlit as st

from backend.config.settings import get_settings
from backend.core.logging import get_logger
from frontend.components.log_track import LogTrackBuilder

logger = get_logger(__name__)
settings = get_settings()

st.set_page_config(page_title="Well Log Dashboard — QlSAD", page_icon="📊", layout="wide")

st.markdown("""
## 📊 Well Log Dashboard
##### Enterprise multi-track log viewer with formation top overlay
""")
st.divider()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🗂️ Data Source")
    cache_key = st.text_input(
        "LAS cache key",
        placeholder="las_data:ui_A1_NC174_las",
        help="Cache key returned after parsing a LAS file on the Well Logs page.",
    )
    load_btn = st.button("📂 Load Dataset", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### 🏔️ Formation Tops")
    tops_text = st.text_area(
        "Formation tops (name=depth_m, one per line)",
        placeholder="Top Zelten=2430.0\nBase Zelten=2465.5\nTop Heira=2380.0",
        height=120,
    )
    use_db_tops = st.checkbox("Also load from formation database", value=False)
    basin_tops = st.selectbox("Basin for DB tops", ["SIRTE", "MURZUQ", "GHADAMES"])

    st.divider()
    st.markdown("### 🎛️ Display")
    show_petro = st.checkbox("Show petrophysics track", value=True)
    show_sonic = st.checkbox("Show sonic track", value=False)
    show_caliper = st.checkbox("Show caliper track", value=False)
    depth_min = st.number_input("Depth min (m)", value=0.0, step=100.0)
    depth_max = st.number_input("Depth max (m)", value=5000.0, step=100.0)
    fig_height = st.slider("Figure height (px)", 500, 2000, 900, 50)

    st.divider()
    st.markdown("### 🧮 Run Petrophysics")
    lithology_d = st.radio("Lithology", ["carbonate", "clastic"], horizontal=True)
    run_petro_btn = st.button("▶ Run Petrophysics", use_container_width=True)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "dash_curves" not in st.session_state:
    st.session_state["dash_curves"] = {}
if "dash_header" not in st.session_state:
    st.session_state["dash_header"] = {}
if "dash_petro" not in st.session_state:
    st.session_state["dash_petro"] = {}
if "dash_well_name" not in st.session_state:
    st.session_state["dash_well_name"] = ""


def _arr(name: str, source: dict | None = None) -> np.ndarray | None:
    src = source or st.session_state.get("dash_curves", {})
    raw = src.get(name)
    if not raw:
        return None
    return np.array([float("nan") if v is None else v for v in raw], dtype=np.float32)


# ---------------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------------
if load_btn and cache_key.strip():
    with st.spinner("Loading from cache…"):
        try:
            async def _load():
                from backend.cache.redis_client import get_redis
                redis = await get_redis()
                return await redis.get_json("las_datasets", cache_key.strip())

            cached = asyncio.run(_load())
            if not cached:
                st.error("Cache key not found or expired. Re-parse the LAS file first.")
            else:
                st.session_state["dash_curves"] = cached.get("curves", {})
                st.session_state["dash_header"] = cached.get("header", {})
                st.session_state["dash_petro"] = {}
                st.session_state["dash_well_name"] = cached.get("header", {}).get("well_name", cache_key)
                st.success(f"✅ Loaded **{st.session_state['dash_well_name']}** — "
                           f"{len(st.session_state['dash_curves'])} curves")
        except Exception as exc:
            st.error(f"Load failed: {exc}")

# ---------------------------------------------------------------------------
# Run petrophysics
# ---------------------------------------------------------------------------
if run_petro_btn and st.session_state.get("dash_curves"):
    with st.spinner("Running petrophysics…"):
        try:
            from backend.config.settings import LibyanBasin
            from backend.services.petrophysics.calibration import get_calibration
            from backend.services.petrophysics.carbonate import CarbonateWorkflow
            from backend.services.petrophysics.clastic import ClasticWorkflow
            from backend.services.geology.reservoir import ReservoirCharacteriser

            depth = _arr("DEPTH"); gr = _arr("GR"); rhob = _arr("RHOB")
            nphi = _arr("NPHI")
            rt = _arr("RT") or _arr("ILD")
            pe = _arr("PE"); dt = _arr("DT")

            if depth is None or gr is None or rhob is None or nphi is None or rt is None:
                st.warning("Missing essential curves (GR, RHOB, NPHI, RT). Cannot run petrophysics.")
            else:
                try:
                    basin_enum = LibyanBasin(basin_tops.upper())
                except ValueError:
                    basin_enum = LibyanBasin.SIRTE

                cal = get_calibration(basin_enum)
                if lithology_d == "clastic":
                    wf = ClasticWorkflow(cal)
                    result = wf.run(depth, gr, rhob, nphi, rt)
                else:
                    wf = CarbonateWorkflow(cal)
                    result = wf.run(
                        depth, gr, rhob, nphi, rt,
                        pe=pe if pe is not None and not np.all(np.isnan(pe)) else None,
                        dt=dt if dt is not None and not np.all(np.isnan(dt)) else None,
                    )
                sw = result.sw_archie if hasattr(result, "sw_archie") else result.sw
                st.session_state["dash_petro"] = {
                    "VSH": result.vsh.tolist(), "PHIE": result.phie.tolist(),
                    "SW": sw.tolist(), "PERM": result.perm_md.tolist(),
                    "NET_PAY": result.net_pay_mask.astype(int).tolist(),
                }
                rc = ReservoirCharacteriser()
                res_sum = rc.characterise(result, well_name=st.session_state["dash_well_name"],
                                          formation="Unknown", basin=basin_tops)
                st.success(f"✅ Net pay: **{res_sum.net_pay_m:.1f} m** | "
                           f"N/G: **{res_sum.net_to_gross:.2f}** | "
                           f"Avg PHIE: **{res_sum.average_phie_net*100:.1f}%** | "
                           f"Avg Sw: **{res_sum.average_sw_net*100:.1f}%**")
        except Exception as exc:
            st.error(f"Petrophysics failed: {exc}")

# ---------------------------------------------------------------------------
# Guard — need data
# ---------------------------------------------------------------------------
if not st.session_state.get("dash_curves"):
    st.info("📁 Enter a LAS cache key in the sidebar and click **Load Dataset** to begin.")
    st.stop()

curves = st.session_state["dash_curves"]
petro = st.session_state.get("dash_petro", {})
well_name = st.session_state.get("dash_well_name", "Well")
depth = _arr("DEPTH")

# ---------------------------------------------------------------------------
# Parse formation tops
# ---------------------------------------------------------------------------
formation_tops: dict[str, float] = {}
if tops_text.strip():
    for line in tops_text.strip().splitlines():
        if "=" in line:
            name, val = line.split("=", 1)
            try:
                formation_tops[name.strip()] = float(val.strip())
            except ValueError:
                pass

if use_db_tops:
    try:
        from backend.services.geology.formations import FormationDatabase
        db = FormationDatabase()
        for f in db.list_reservoirs(basin_tops):
            mid_depth = (f.depth_range_m[0] + f.depth_range_m[1]) / 2
            if not formation_tops.get(f.name):
                formation_tops[f"~{f.name}"] = mid_depth
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Build log figure
# ---------------------------------------------------------------------------
depth_arr = depth
gr_arr = _arr("GR"); rhob_arr = _arr("RHOB"); nphi_arr = _arr("NPHI")
rt_arr = _arr("RT") or _arr("ILD")
dt_arr = _arr("DT"); cali_arr = _arr("CALI")
vsh_arr = _arr("VSH", petro); phie_arr = _arr("PHIE", petro)
sw_arr = _arr("SW", petro); net_arr = _arr("NET_PAY", petro)

builder = LogTrackBuilder(depth=depth_arr, well_name=well_name)

if gr_arr is not None:
    builder.add_gr_track(gr_arr, gr_clean=15.0, gr_shale=120.0)
if rhob_arr is not None and nphi_arr is not None:
    builder.add_density_neutron_track(rhob_arr, nphi_arr)
if rt_arr is not None:
    builder.add_resistivity_track(rt_arr)
if show_petro and vsh_arr is not None and phie_arr is not None and sw_arr is not None:
    net_mask = net_arr.astype(bool) if net_arr is not None else None
    builder.add_petrophysics_track(vsh_arr, phie_arr, sw_arr, net_pay_mask=net_mask)
if show_sonic and dt_arr is not None:
    builder.add_sonic_track(dt_arr)
if show_caliper and cali_arr is not None:
    builder.add_caliper_track(cali_arr)

if formation_tops:
    builder.add_formation_tops(formation_tops)

fig = builder.build(
    height=fig_height,
    depth_min=depth_min if depth_min > 0 else None,
    depth_max=depth_max if depth_max < 5000 else None,
    title=f"Well Log Display — {well_name}",
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Export button
# ---------------------------------------------------------------------------
col_dl, col_info = st.columns([1, 3])
with col_dl:
    try:
        import io
        buf = io.StringIO()
        fig.write_html(buf)
        st.download_button(
            "⬇️ Download as HTML",
            data=buf.getvalue().encode(),
            file_name=f"{well_name}_log_display.html",
            mime="text/html",
        )
    except Exception:
        pass

with col_info:
    header = st.session_state.get("dash_header", {})
    if header:
        st.caption(
            f"**Well:** {header.get('well_name', '—')} | "
            f"**UWI:** {header.get('uwi', '—')} | "
            f"**Field:** {header.get('field', '—')} | "
            f"**Depth unit:** {header.get('depth_unit', 'M')}"
        )
