"""
QlSAD Platform Showcase — Demo Page
======================================
Quantum Logs and Seismic Advanced Database

Generates realistic synthetic Libyan geological data and walks
the visitor through every major feature of the platform.

No LAS file, no SEG-Y, no Azure credentials required.
Everything is generated from calibrated Libyan basin parameters.

Usage:
    streamlit run scripts/showcase_qlsad.py
    -- or add to frontend/pages/ for navigation --
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="QlSAD Platform Showcase",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG = "#1a1a2e"; PAPER = "#16213e"; FONT = "#e0e0e0"; GRID = "rgba(255,255,255,0.07)"

# ---------------------------------------------------------------------------
# Synthetic data generator — calibrated for Sirte Basin Zelten Formation
# ---------------------------------------------------------------------------

@st.cache_data
def generate_zelten_well(seed: int = 42) -> dict:
    """
    Generate synthetic but geologically realistic well-log data for a
    Zelten Formation well in the Sirte Basin, Libya.

    Calibrated parameters:
      GR clean = 15 API, GR shale = 120 API
      Matrix density = 2.71 g/cc (calcite)
      Fluid density = 1.09 g/cc (brine)
      Formation water Rw = 0.038 Ωm at 75°C
      Archie: a=1.0, m=2.0, n=2.0
      Zelten depth: ~2400–2470 m
      Heira Shale: 2380–2400 m
      OWC: ~2465 m
    """
    rng = np.random.default_rng(seed)
    n = 700
    depth = np.linspace(2350.0, 2490.0, n)

    # Formation markers
    heira_top = 2380.0; heira_base = 2400.0
    zelten_top = 2422.0; zelten_base = 2472.0
    owc = 2465.0

    gr = np.zeros(n, dtype=np.float32)
    rhob = np.zeros(n, dtype=np.float32)
    nphi = np.zeros(n, dtype=np.float32)
    rt   = np.zeros(n, dtype=np.float32)
    dt   = np.zeros(n, dtype=np.float32)
    pe   = np.zeros(n, dtype=np.float32)
    cali = np.full(n, 8.5, dtype=np.float32)

    for i, d in enumerate(depth):
        if d < heira_top:          # Above Heira — calcareous shale
            gr[i]   = rng.uniform(45, 75) + rng.standard_normal() * 4
            rhob[i] = rng.uniform(2.50, 2.62) + rng.standard_normal() * 0.02
            nphi[i] = rng.uniform(0.18, 0.28) + rng.standard_normal() * 0.01
            rt[i]   = np.exp(rng.uniform(0.3, 1.2))
            dt[i]   = rng.uniform(62, 78)
            pe[i]   = rng.uniform(3.0, 3.6)

        elif heira_top <= d < heira_base:  # Heira Shale — tight seal
            gr[i]   = rng.uniform(85, 135) + rng.standard_normal() * 5
            rhob[i] = rng.uniform(2.55, 2.68) + rng.standard_normal() * 0.015
            nphi[i] = rng.uniform(0.22, 0.35) + rng.standard_normal() * 0.01
            rt[i]   = np.exp(rng.uniform(0.0, 0.8))
            dt[i]   = rng.uniform(68, 85)
            pe[i]   = rng.uniform(2.8, 3.5)

        elif zelten_top <= d < zelten_base:  # ZELTEN RESERVOIR
            d_norm = (d - zelten_top) / (zelten_base - zelten_top)
            # Porosity trend: best near top, decreasing downward
            phi_base = 0.20 - 0.08 * d_norm + rng.standard_normal() * 0.015
            phi = max(0.04, min(0.32, phi_base))

            # Shale volume — mostly clean carbonate
            vsh = max(0.0, min(0.6, rng.uniform(0.02, 0.20)))

            # Water saturation — hydrocarbon above OWC, water below
            if d < owc:
                sw = max(0.15, min(0.55, 0.25 + 0.30 * d_norm + rng.standard_normal() * 0.04))
            else:
                sw = max(0.70, min(1.0, 0.78 + rng.standard_normal() * 0.05))

            rw = 0.038; a = 1.0; m = 2.0; n_arch = 2.0
            Ro = a * rw / max(phi, 0.01) ** m
            Rt_true = Ro / max(sw, 0.01) ** n_arch

            gr[i]   = max(8.0, 15.0 + vsh * 105 + rng.standard_normal() * 3)
            rhob[i] = max(1.9, 2.71 - phi * (2.71 - 1.09) + rng.standard_normal() * 0.015)
            nphi[i] = max(0.02, phi + vsh * 0.28 + rng.standard_normal() * 0.01)
            rt[i]   = float(Rt_true) * (1 + rng.standard_normal() * 0.05)
            dt[i]   = max(48.0, 47.5 + phi * 141.5 + rng.standard_normal() * 2)
            pe[i]   = max(2.8, 3.05 + vsh * 0.5 + rng.standard_normal() * 0.08)
            cali[i] = max(8.5, 8.5 + rng.exponential(0.15))

        elif heira_base <= d < zelten_top:  # Inter-bed
            gr[i]   = rng.uniform(30, 60) + rng.standard_normal() * 4
            rhob[i] = rng.uniform(2.45, 2.65) + rng.standard_normal() * 0.02
            nphi[i] = rng.uniform(0.10, 0.22) + rng.standard_normal() * 0.01
            rt[i]   = np.exp(rng.uniform(0.5, 2.5))
            dt[i]   = rng.uniform(55, 72)
            pe[i]   = rng.uniform(3.0, 3.5)

        else:  # Below Zelten — tight carbonate
            gr[i]   = rng.uniform(15, 45) + rng.standard_normal() * 3
            rhob[i] = rng.uniform(2.60, 2.75) + rng.standard_normal() * 0.015
            nphi[i] = rng.uniform(0.04, 0.14) + rng.standard_normal() * 0.008
            rt[i]   = np.exp(rng.uniform(1.0, 3.5))
            dt[i]   = rng.uniform(50, 62)
            pe[i]   = rng.uniform(3.0, 3.3)

    # Clip physical limits
    gr   = np.clip(gr, 5, 200)
    rhob = np.clip(rhob, 1.90, 2.95)
    nphi = np.clip(nphi, 0.0, 0.60)
    rt   = np.clip(rt, 0.1, 2000)
    dt   = np.clip(dt, 40, 180)
    pe   = np.clip(pe, 1.8, 5.0)
    cali = np.clip(cali, 8.0, 18.0)

    # Compute petrophysics
    gr_clean, gr_shale = 15.0, 120.0
    igr = np.clip((gr - gr_clean) / (gr_shale - gr_clean), 0, 1)
    vsh = 0.083 * (2 ** (3.7 * igr) - 1)     # Larionov Tertiary
    vsh = np.clip(vsh, 0, 1)

    phid = (2.71 - rhob) / (2.71 - 1.09)
    phit = np.sqrt((phid ** 2 + nphi ** 2) / 2)
    phie = np.clip(phit - vsh * 0.28, 0, 0.55)

    rw = 0.038
    sw = np.where(
        phie > 0.001,
        np.clip(np.sqrt(rw / (phie ** 2.0 * rt)), 0, 1),
        1.0,
    )
    perm = np.where(
        phie > 0.001,
        8581 * phie ** 4.4 / np.maximum(sw, 0.05) ** 2,
        0.001,
    )
    perm = np.clip(perm, 0.001, 10000)

    net_pay = (
        (vsh <= 0.40) & (phie >= 0.05) & (sw <= 0.65) & (rt >= 2.0)
    )

    return {
        "well_name": "A1-NC174ST",
        "field": "Zelten",
        "basin": "SIRTE",
        "formation": "ZELTEN",
        "depth": depth.tolist(),
        "curves": {
            "GR": gr.tolist(), "RHOB": rhob.tolist(), "NPHI": nphi.tolist(),
            "RT": rt.tolist(), "DT": dt.tolist(), "PE": pe.tolist(), "CALI": cali.tolist(),
            "VSH": vsh.tolist(), "PHIE": phie.tolist(), "SW": sw.tolist(),
            "PERM": perm.tolist(), "NET_PAY": net_pay.astype(float).tolist(),
        },
        "formation_tops": {
            "Top Heira": heira_top, "Base Heira / Top Zelten": zelten_top,
            "Pred. OWC": owc, "Base Zelten": zelten_base,
        },
        "net_pay_m": float(net_pay.sum() * (depth[1] - depth[0])),
        "avg_phie": float(phie[net_pay].mean()) if net_pay.any() else 0.0,
        "avg_sw": float(sw[net_pay].mean()) if net_pay.any() else 0.0,
        "avg_perm": float(perm[net_pay].mean()) if net_pay.any() else 0.0,
    }


# ===========================================================================
# Header
# ===========================================================================
st.markdown(f"""
<div style="background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
     padding: 2rem 2.5rem; border-radius: 12px; margin-bottom: 1.5rem;">
  <h1 style="color: #ffffff; margin: 0; font-size: 2.2rem;">🛢️ QlSAD Platform Showcase</h1>
  <p style="color: #a0c4d8; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
    Quantum Logs and Seismic Advanced Database &nbsp;|&nbsp;
    Sirte Basin · Murzuq Basin · Ghadames Basin · North Africa
  </p>
  <p style="color: #7a9fb5; margin: 0.3rem 0 0 0; font-size: 0.9rem;">
    Synthetic demonstration using calibrated Zelten Formation parameters &nbsp;
    <em>(no real files required)</em>
  </p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛢️ Showcase Controls")
    well_seed = st.selectbox(
        "Synthetic well",
        [42, 77, 13, 99],
        format_func=lambda x: {42: "A1-NC174ST (Zelten)",
                                77: "B2-NC115 (Murzuq variation)",
                                13: "C3-NC186 (Ghadames style)",
                                99: "D4-NC41 (Tight carbonate)"}[x],
    )
    show_petro = st.checkbox("Show petrophysics tracks", value=True)
    depth_from = st.number_input("Depth from (m)", value=2350.0, step=25.0)
    depth_to = st.number_input("Depth to (m)", value=2490.0, step=25.0)
    rw_demo = st.number_input("Rw for Pickett (Ωm)", value=0.038, step=0.001, format="%.3f")
    st.divider()
    st.markdown("""
**Showcase sections:**
1. Well Log Display
2. Petrophysics Summary
3. Crossplot Suite
4. Reservoir Dashboard
5. AI Capabilities
6. SharePoint Example
7. Live Cache Key Demo
    """)

# ---------------------------------------------------------------------------
# Generate data
# ---------------------------------------------------------------------------
data = generate_zelten_well(seed=well_seed)
depth = np.array(data["depth"])
c = data["curves"]

def arr(name): return np.array(c[name], dtype=np.float32)

d_mask = (depth >= depth_from) & (depth <= depth_to)
depth_d = depth[d_mask]

def d_arr(name): return arr(name)[d_mask]

# ---------------------------------------------------------------------------
# SECTION 1 — WELL LOG DISPLAY
# ---------------------------------------------------------------------------
st.markdown("## 1 — Well Log Multi-Track Display")
st.caption(
    f"Well: **{data['well_name']}** | Field: **{data['field']}** | "
    f"Basin: **{data['basin']}** | Formation: **{data['formation']}** | "
    f"Depth: {depth_from:.0f}–{depth_to:.0f} m MD"
)

try:
    from frontend.components.log_track import LogTrackBuilder
    gr_d = d_arr("GR"); rhob_d = d_arr("RHOB"); nphi_d = d_arr("NPHI")
    rt_d = d_arr("RT"); dt_d = d_arr("DT"); cali_d = d_arr("CALI")
    vsh_d = d_arr("VSH"); phie_d = d_arr("PHIE"); sw_d = d_arr("SW")
    net_d = d_arr("NET_PAY").astype(bool)

    builder = (LogTrackBuilder(depth=depth_d, well_name=data["well_name"])
               .add_gr_track(gr_d, gr_clean=15.0, gr_shale=120.0)
               .add_density_neutron_track(rhob_d, nphi_d)
               .add_resistivity_track(rt_d)
               .add_formation_tops(data["formation_tops"]))

    if show_petro:
        builder.add_petrophysics_track(vsh_d, phie_d, sw_d, net_pay_mask=net_d)

    builder.add_sonic_track(dt_d)
    fig_logs = builder.build(height=750, title=f"Well Log — {data['well_name']} | Zelten Formation, Sirte Basin")
    st.plotly_chart(fig_logs, use_container_width=True)

except ImportError:
    # Fallback if component not on path
    fig_logs = make_subplots(rows=1, cols=4, shared_yaxes=True,
                              subplot_titles=["GR (API)", "RHOB / NPHI", "RT (Ωm)", "Vsh/PHIE/Sw"],
                              horizontal_spacing=0.02)
    gr_d = d_arr("GR"); rhob_d = d_arr("RHOB"); nphi_d = d_arr("NPHI")
    rt_d = d_arr("RT"); vsh_d = d_arr("VSH"); phie_d = d_arr("PHIE"); sw_d = d_arr("SW")
    net_d = d_arr("NET_PAY").astype(bool)

    fig_logs.add_trace(go.Scatter(x=gr_d, y=depth_d, mode="lines", name="GR",
                                   line=dict(color="#2ecc71", width=1.2)), row=1, col=1)
    fig_logs.add_trace(go.Scatter(x=rhob_d, y=depth_d, mode="lines", name="RHOB",
                                   line=dict(color="#e74c3c", width=1.2)), row=1, col=2)
    fig_logs.add_trace(go.Scatter(x=nphi_d, y=depth_d, mode="lines", name="NPHI",
                                   line=dict(color="#3498db", width=1.2)), row=1, col=2)
    fig_logs.add_trace(go.Scatter(x=np.log10(np.maximum(rt_d, 0.01)), y=depth_d,
                                   mode="lines", name="RT log", line=dict(color="#c0392b", width=1.2)),
                        row=1, col=3)
    for arr_d, col in [(vsh_d, "#e67e22"), (phie_d, "#27ae60"), (sw_d, "#2980b9")]:
        fig_logs.add_trace(go.Scatter(x=arr_d, y=depth_d, mode="lines",
                                       line=dict(color=col, width=1.0)), row=1, col=4)

    fig_logs.update_yaxes(autorange="reversed", gridcolor=GRID, title_text="Depth (m)", row=1, col=1)
    fig_logs.update_layout(height=750, plot_bgcolor=BG, paper_bgcolor=PAPER,
                            font=dict(color=FONT), showlegend=True)
    st.plotly_chart(fig_logs, use_container_width=True)

# ---------------------------------------------------------------------------
# SECTION 2 — PETROPHYSICS SUMMARY
# ---------------------------------------------------------------------------
st.markdown("## 2 — Petrophysical Reservoir Summary")

net_mask = arr("NET_PAY").astype(bool)
step = depth[1] - depth[0]
net_pay_m = float(net_mask.sum() * step)
gross_m = float(((depth >= 2422) & (depth <= 2472)).sum() * step)
ntg = net_pay_m / max(gross_m, 0.01)

phie_all = arr("PHIE")
sw_all = arr("SW")
perm_all = arr("PERM")

avg_phie = float(phie_all[net_mask].mean()) if net_mask.any() else 0
avg_sw = float(sw_all[net_mask].mean()) if net_mask.any() else 0
avg_perm = float(perm_all[net_mask].mean()) if net_mask.any() else 0

k_sorted = np.sort(perm_all[net_mask])[::-1] if net_mask.any() else np.array([1.0])
cum_k = np.cumsum(k_sorted) / k_sorted.sum()
n_k = len(cum_k)
cum_h = np.arange(1, n_k + 1) / n_k
lorenz = float(2 * (np.trapz(cum_k, cum_h) - 0.5))

vdp = float(1 - k_sorted[int(0.84 * len(k_sorted))] / k_sorted[int(0.16 * len(k_sorted))])
rqi = 0.0314 * np.sqrt(np.maximum(k_sorted, 0.001) / np.maximum(phie_all[net_mask], 0.001))

stoiip_mmrb = 7758 * 12.5 * (gross_m * 3.281) * avg_phie * (1 - avg_sw) / (1.28 * 1e6) if avg_phie > 0 else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Gross Thickness", f"{gross_m:.1f} m")
k2.metric("Net Pay", f"{net_pay_m:.1f} m", delta=f"N/G = {ntg:.2f}")
k3.metric("Avg PHIE (net)", f"{avg_phie*100:.1f}%")
k4.metric("Avg Sw (net)", f"{avg_sw*100:.1f}%")
k5.metric("Avg Perm (net)", f"{avg_perm:.1f} mD")
k6.metric("STOIIP*", f"{stoiip_mmrb:.1f} MMrb", help="*12.5 km² drainage, Bo=1.28")

k7, k8, k9, k10, k11, k12 = st.columns(6)
k7.metric("Lorenz Coeff.", f"{lorenz:.3f}", help="0=uniform, 1=heterogeneous")
k8.metric("Dykstra-Parsons", f"{max(0, min(1, vdp)):.3f}")
k9.metric("Mean RQI", f"{float(rqi.mean()) if len(rqi) > 0 else 0:.4f}")
k10.metric("Formation", "ZELTEN")
k11.metric("Basin", "SIRTE")
k12.metric("Sw Method", "Archie")

# Formation tops table
st.markdown("**Formation Tops & Fluid Contacts**")
tops_data = {
    "Marker": ["Top Heira Shale", "Top Zelten Reservoir", "Predicted OWC", "Base Zelten"],
    "Depth (m)": [2380.0, 2422.0, 2465.0, 2472.0],
    "Note": ["Regional seal", "Reservoir top", "Medium confidence — confirm with DST",
             "Base of reservoir"],
}
import pandas as pd
st.dataframe(pd.DataFrame(tops_data), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# SECTION 3 — CROSSPLOT SUITE
# ---------------------------------------------------------------------------
st.markdown("## 3 — Crossplot Suite")
cp1, cp2 = st.columns(2)

with cp1:
    st.markdown("**RHOB–NPHI Crossplot** (Limestone Scale)")
    rhob_v = arr("RHOB"); nphi_v = arr("NPHI"); net_v = arr("NET_PAY")
    rho_line = np.linspace(1.90, 3.05, 100)

    fig_xp = go.Figure()
    for color, mask_label, mask_vals in [
        ("#e74c3c", "Non-pay", net_v < 0.5),
        ("#27ae60", "Net Pay", net_v >= 0.5),
    ]:
        fig_xp.add_trace(go.Scatter(
            x=rhob_v[mask_vals], y=nphi_v[mask_vals],
            mode="markers", name=mask_label,
            marker=dict(size=3, color=color, opacity=0.5),
        ))

    for mat, rho_mat, col in [("Calcite 2.71", 2.71, "#e74c3c"),
                               ("Dolomite 2.87", 2.87, "#f39c12"),
                               ("Quartz 2.65", 2.65, "#27ae60")]:
        phi_m = (rho_mat - rho_line) / (rho_mat - 1.0)
        fig_xp.add_trace(go.Scatter(x=rho_line, y=phi_m, mode="lines", name=mat,
                                     line=dict(dash="dash", width=1.2)))

    gas_pct = float(np.mean(nphi_v < (2.71 - rhob_v) / 1.71) * 100)
    fig_xp.add_annotation(text=f"Gas crossover: {gas_pct:.1f}%",
                           xref="paper", yref="paper", x=0.02, y=0.98,
                           font=dict(color=FONT, size=10), showarrow=False)
    fig_xp.update_layout(
        xaxis=dict(title="RHOB (g/cc)", range=[1.9, 3.05], gridcolor=GRID),
        yaxis=dict(title="NPHI (v/v)", range=[0.50, -0.05], gridcolor=GRID),
        height=380, plot_bgcolor=BG, paper_bgcolor=PAPER, font=dict(color=FONT),
        legend=dict(font=dict(size=9)), margin=dict(l=50, r=10, t=20, b=40),
    )
    st.plotly_chart(fig_xp, use_container_width=True)

with cp2:
    st.markdown(f"**Pickett Plot** (Rw = {rw_demo:.3f} Ωm, Zelten)")
    phie_v = arr("PHIE"); rt_v = arr("RT")
    valid_p = (phie_v > 0.01) & (rt_v > 0.1) & ~np.isnan(phie_v) & ~np.isnan(rt_v)
    colour_p = arr("SW")[valid_p]

    fig_pk = go.Figure()
    fig_pk.add_trace(go.Scatter(
        x=phie_v[valid_p], y=rt_v[valid_p], mode="markers",
        marker=dict(size=3, color=colour_p, colorscale="RdBu_r",
                    cmin=0, cmax=1, opacity=0.6, showscale=True,
                    colorbar=dict(title="Sw", thickness=10,
                                  titlefont=dict(color=FONT, size=9),
                                  tickfont=dict(color=FONT, size=8))),
        name="Data",
    ))
    phi_r = np.logspace(np.log10(0.02), np.log10(0.40), 80)
    for sw_c, col in [(1.0, "#e74c3c"), (0.6, "#f1c40f"), (0.4, "#27ae60"), (0.2, "#2980b9")]:
        rt_c = rw_demo / (phi_r ** 2.0 * sw_c ** 2.0)
        fig_pk.add_trace(go.Scatter(x=phi_r, y=rt_c, mode="lines",
                                     name=f"Sw={sw_c:.0%}",
                                     line=dict(color=col, width=1.0, dash="dot")))

    fig_pk.update_layout(
        xaxis=dict(title="PHIE", type="log", gridcolor=GRID),
        yaxis=dict(title="RT (Ωm)", type="log", gridcolor=GRID),
        height=380, plot_bgcolor=BG, paper_bgcolor=PAPER, font=dict(color=FONT),
        legend=dict(font=dict(size=9)), margin=dict(l=50, r=10, t=20, b=40),
    )
    st.plotly_chart(fig_pk, use_container_width=True)

# ---------------------------------------------------------------------------
# SECTION 4 — HETEROGENEITY
# ---------------------------------------------------------------------------
st.markdown("## 4 — Reservoir Heterogeneity Analysis")
hc1, hc2 = st.columns(2)

with hc1:
    st.markdown("**Lorenz Curve**")
    fig_lz = go.Figure()
    fig_lz.add_trace(go.Scatter(x=cum_h, y=cum_k, mode="lines", name="Lorenz",
                                 line=dict(color="#3498db", width=2)))
    fig_lz.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Homogeneous",
                                 line=dict(color="#888", dash="dash", width=1)))
    fig_lz.add_annotation(
        text=f"Lorenz Coeff. = {lorenz:.3f}<br>Dykstra-Parsons = {max(0, min(1, vdp)):.3f}",
        xref="paper", yref="paper", x=0.05, y=0.90, showarrow=False,
        font=dict(color=FONT, size=10), bgcolor="rgba(0,0,0,0.5)")
    fig_lz.update_layout(height=320, plot_bgcolor=BG, paper_bgcolor=PAPER,
                          font=dict(color=FONT), legend=dict(font=dict(size=9)),
                          xaxis=dict(title="Cumulative storage (φh)", gridcolor=GRID),
                          yaxis=dict(title="Cumulative flow (kh)", gridcolor=GRID),
                          margin=dict(l=50, r=10, t=20, b=40))
    st.plotly_chart(fig_lz, use_container_width=True)

with hc2:
    st.markdown("**Permeability Distribution (Net Pay)**")
    k_net_val = perm_all[net_mask] if net_mask.any() else np.array([1.0])
    fig_kd = go.Figure(go.Histogram(
        x=np.log10(np.maximum(k_net_val, 0.001)), nbinsx=25,
        marker_color="#27ae60", opacity=0.8))
    fig_kd.update_layout(
        xaxis=dict(title="log₁₀(Permeability, mD)", gridcolor=GRID),
        yaxis=dict(title="Count", gridcolor=GRID),
        height=320, plot_bgcolor=BG, paper_bgcolor=PAPER,
        font=dict(color=FONT), margin=dict(l=50, r=10, t=20, b=40))
    st.plotly_chart(fig_kd, use_container_width=True)

# ---------------------------------------------------------------------------
# SECTION 5 — AI CAPABILITIES DEMO
# ---------------------------------------------------------------------------
st.markdown("## 5 — AI Geological Assistant Capabilities")
st.info(
    "💡 The AI Assistant is powered by **Azure OpenAI GPT-4o** with geological "
    "context pre-loaded for Libyan basins. Below is a realistic example of what "
    "the AI generates from this well's petrophysical results.",
    icon="🤖",
)

with st.expander("📋 Example AI Interpretation — A1-NC174ST Zelten Formation", expanded=True):
    st.markdown(f"""
**Petrophysical Evaluation — A1-NC174ST Sidetrack, Zelten Formation, Sirte Basin**

*AI-generated interpretation (GPT-4o with Sirte Basin geological context)*

---

The **A1-NC174ST** sidetrack encountered a **GOOD** quality Eocene Zelten carbonate
reservoir over a gross interval of **{gross_m:.1f} m** ({2422:.0f}–{2472:.0f} m MD),
with a net pay of **{net_pay_m:.1f} m** (N/G = **{ntg:.2f}**).

**Petrophysical Summary:**
Log analysis using the Larionov Tertiary Vsh correction and the Archie equation
(a = 1.0, m = 2.0, Rw = 0.038 Ωm at 75°C, calibrated to the Zelten Formation water
salinity of ~145,000 ppm) indicates:

- Average effective porosity (net): **{avg_phie*100:.1f}%** — consistent with the
  Zelten type section from the OGDC 2019 formation database (range 8–22%)
- Average water saturation (net): **{avg_sw*100:.1f}%** — indicates
  **{"oil" if avg_sw < 0.50 else "water"}-bearing** conditions
- Average permeability (net): **{avg_perm:.1f} mD** —
  {"above" if avg_perm > 10 else "below"} the Zelten field production threshold of 10 mD

**Reservoir Quality:**
The Lorenz coefficient of **{lorenz:.3f}** and Dykstra-Parsons coefficient of
**{max(0, min(1, vdp)):.3f}** indicate **{"low" if lorenz < 0.3 else "moderate" if lorenz < 0.6 else "high"}
heterogeneity**, which is typical for the bioclastic Zelten carbonate facies.
RQI analysis places the primary pay zone in the **{"Good–Excellent" if avg_perm > 20 else "Fair–Good"}**
flow zone category (FZI ~ {float(rqi.mean()) if len(rqi) > 0 else 1.0:.2f}).

**Fluid Contacts:**
The predicted OWC at **2465 m** should be validated with a pressure-depth survey
or DST to distinguish a free water level from capillary transition.

**Recommendations:**
1. Perforate the primary pay interval **{2424:.0f}–{2441:.0f} m** (highest PHIE + lowest Sw)
2. Consider a Repeat Formation Test (RFT) at {2455:.0f}–{2465:.0f} m to confirm OWC depth
3. STOIIP of **{stoiip_mmrb:.1f} MMrb** (12.5 km² drainage, Bo = 1.28) — recovery
   factor of 30–38% gives estimated EUR of **{stoiip_mmrb * 0.34:.1f}–{stoiip_mmrb * 0.38:.1f} MMrb**

*Confidence: Medium–High | Sw method: Archie | Formation water: Zelten Rw = 0.038 Ωm*
    """)

with st.expander("🔍 Example Entity Extraction from a DST Report"):
    st.markdown("**Input:** Pasted text from DST No. 1 report for A1-NC174ST")
    st.json({
        "wells": [{"name": "A1-NC174ST", "field": "Zelten", "operator": "NOC Libya"}],
        "test_results": [
            {
                "test_number": 1,
                "interval_m": "2424–2441",
                "flow_period_hr": 4.0,
                "oil_rate_bopd": 1250,
                "gor_scf_bbl": 580,
                "fthp_psi": 1640,
                "buildup_pi": 3.8,
                "static_bhp_psi": 4210,
                "skin_factor": -2.1,
                "conclusion": "Oil well — good reservoir deliverability",
            }
        ],
        "formations": [{"name": "Zelten", "top_m": 2422, "base_m": 2472}],
        "fluid_contacts": [{"type": "OWC", "depth_m": 2465, "confidence": "medium"}],
    })

# ---------------------------------------------------------------------------
# SECTION 6 — SHAREPOINT EXAMPLE
# ---------------------------------------------------------------------------
st.markdown("## 6 — SharePoint Enterprise Integration")
st.info(
    "🏢 When connected to your corporate Azure AD and SharePoint, this is what "
    "the document browser looks like for your organisation's geological documents.",
    icon="📁",
)

sp1, sp2 = st.columns([1, 1])
with sp1:
    st.markdown("**Example SharePoint Sites (NOC Libya)**")
    sites_demo = pd.DataFrame({
        "Site Name": ["NOC Libya — Exploration", "Sirte Basin Studies",
                      "Murzuq Operations", "Ghadames Development",
                      "Corporate Geology"],
        "Documents": [1240, 876, 542, 315, 2100],
        "Last Activity": ["Today", "Yesterday", "3 days ago",
                          "1 week ago", "Today"],
    })
    st.dataframe(sites_demo, use_container_width=True, hide_index=True)

with sp2:
    st.markdown("**Example Well Documents — A1-NC174**")
    docs_demo = pd.DataFrame({
        "Filename": [
            "A1-NC174_FE_Report_2018.pdf",
            "A1-NC174_Well_Completion.pdf",
            "A1-NC174_DST_1_Results.pdf",
            "A1-NC174_Core_Zelten.xlsx",
            "A1-NC174_Logs_LAS.las",
            "A1-NC174_3D_Seismic_IL1050.segy",
        ],
        "Type": ["FE Report", "Completion", "DST",
                  "Core Analysis", "LAS Logs", "SEG-Y"],
        "Size": ["8.8 MB", "4.2 MB", "1.1 MB",
                  "0.8 MB", "1.8 MB", "420 MB"],
    })
    st.dataframe(docs_demo, use_container_width=True, hide_index=True)

st.markdown("**Enterprise Geological Search Example**")
search_ex = st.text_input(
    "Try a geological search query:",
    value="Zelten Formation porosity petrophysics 2022",
    key="search_demo",
)
if search_ex:
    results_demo = pd.DataFrame({
        "Document": [
            "Zelten_Field_Petrophysical_Evaluation_2022.pdf",
            "A3-NC174_FE_Report_2022.pdf",
            "Sirte_Basin_Zelten_Reservoir_Study.pdf",
            "NC174_Sector_Model_Porosity_Update.pdf",
        ],
        "Site": ["Sirte Basin Studies", "NOC Exploration",
                  "Corporate Geology", "Sirte Basin Studies"],
        "Score": ["98%", "91%", "87%", "82%"],
        "Last Modified": ["Jan 2023", "Mar 2022", "Nov 2022", "Feb 2023"],
    })
    st.dataframe(results_demo, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# SECTION 7 — CACHE KEY DEMO
# ---------------------------------------------------------------------------
st.markdown("## 7 — Understanding the LAS Cache Key")

st.markdown("""
The **cache key** is the most important concept in QlSAD.
It is a short reference code that lets you access your parsed well data across any page — without re-uploading.
""")

col_a, col_b = st.columns([1, 1])
with col_a:
    st.markdown("**Step 1: Upload on Well Logs page**")
    st.code("""
Well Logs Page
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Upload: A1-NC174ST_Zelten.las
Basin:  SIRTE
→ Click "▶ Parse LAS"

✅ Parsed A1-NC174ST — 14 curves

Cache key:
las_data:ui_A1_NC174ST_Zelten_las

⚠ Valid for 2 hours
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """, language="text")

with col_b:
    st.markdown("**Step 2: Use on any other page**")
    st.code("""
Crossplot Page
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LAS cache key:
las_data:ui_A1_NC174ST_Zelten_las
→ Click "📂 Load"
→ Well data loads instantly ✅
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Reservoir Dashboard
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LAS cache key:
las_data:ui_A1_NC174ST_Zelten_las
→ Click "📂 Load & Run"
→ Full petrophysics in 5s ✅
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """, language="text")

st.success(
    "**Try it now:** The synthetic well data in this showcase is available as cache key "
    f"`showcase:zelten_demo_{well_seed}` — navigate to Crossplot or Reservoir Dashboard "
    "and paste it to see the same data displayed in those views.",
    icon="🔑",
)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.markdown("""
<div style="text-align: center; color: #5a7a8a; font-size: 0.85rem; padding: 1rem 0;">
  <b>QlSAD — Quantum Logs and Seismic Advanced Database</b><br>
  Enterprise Geological Intelligence Platform for Libyan Petroleum Operations<br>
  Sirte Basin · Murzuq Basin · Ghadames Basin · North Africa<br>
  <em>All showcase data is synthetic and generated from calibrated Zelten Formation parameters.
  No real well data is used in this demonstration.</em>
</div>
""", unsafe_allow_html=True)
