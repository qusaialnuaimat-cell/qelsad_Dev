"""
QlSAD Log Track Component (Phase 7)
======================================
Reusable Plotly figure builder for multi-track well-log display.

Provides a ``LogTrackBuilder`` that assembles publication-quality
multi-track log panels from QlSAD curve arrays.  Used by both the
well-log dashboard and the correlation panel.

Track types:
  GR_TRACK         — Gamma Ray with clean / shale baselines + lithology fill
  DENSITY_NEUTRON  — RHOB (red) + NPHI (blue) overlay with cross-over shading
  RESISTIVITY      — RT/ILD on log scale with hydrocarbon flag shading
  PETROPHYSICS     — Vsh / PHIE / Sw stacked fill tracks
  NET_PAY          — Binary net-pay flag as colour band
  SONIC            — DT with lithology overlays
  CALIPER          — CALI with bit-size reference line
  CUSTOM           — Any single curve with configurable range and colour

Usage::

    from frontend.components.log_track import LogTrackBuilder
    import numpy as np

    builder = LogTrackBuilder(depth=depth_arr, well_name="A1-NC174")
    builder.add_gr_track(gr=gr_arr, gr_clean=15, gr_shale=120)
    builder.add_density_neutron_track(rhob=rhob_arr, nphi=nphi_arr)
    builder.add_resistivity_track(rt=rt_arr)
    builder.add_petrophysics_track(vsh=vsh_arr, phie=phie_arr, sw=sw_arr)
    fig = builder.build(height=800)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

COLOURS = {
    "gr":        "#2ecc71",
    "gr_fill":   "rgba(46,204,113,0.15)",
    "rhob":      "#e74c3c",
    "nphi":      "#3498db",
    "rt":        "#c0392b",
    "vsh":       "#e67e22",
    "vsh_fill":  "rgba(230,126,34,0.20)",
    "phie":      "#27ae60",
    "phie_fill": "rgba(39,174,96,0.25)",
    "sw":        "#2980b9",
    "sw_fill":   "rgba(41,128,185,0.20)",
    "net_pay":   "rgba(255,215,0,0.30)",
    "dt":        "#f39c12",
    "cali":      "#9b59b6",
    "background":"#1a1a2e",
    "paper":     "#16213e",
    "grid":      "rgba(255,255,255,0.07)",
    "axis_line": "rgba(255,255,255,0.20)",
    "font":      "#e0e0e0",
}


@dataclass
class _Track:
    """Internal track descriptor."""
    title: str
    traces: list[Any] = field(default_factory=list)
    x_range: list[float] | None = None
    log_x: bool = False
    x_title: str = ""
    hrects: list[dict] = field(default_factory=list)   # horizontal highlight bands


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class LogTrackBuilder:
    """
    Assembles a multi-track well-log Plotly figure.

    Each ``add_*`` method appends a new vertical track.  Call ``build()``
    to produce the finished ``go.Figure``.

    Args:
        depth:     Depth array in metres (used as Y axis for all tracks).
        well_name: Well identifier used in the figure title.
    """

    def __init__(
        self,
        depth: np.ndarray,
        *,
        well_name: str = "Well",
    ) -> None:
        self._depth = np.asarray(depth, dtype=float)
        self._well_name = well_name
        self._tracks: list[_Track] = []

    # ------------------------------------------------------------------
    # Track builders
    # ------------------------------------------------------------------

    def add_gr_track(
        self,
        gr: np.ndarray,
        *,
        gr_clean: float = 15.0,
        gr_shale: float = 120.0,
        x_min: float = 0.0,
        x_max: float = 150.0,
        vsh: np.ndarray | None = None,
    ) -> "LogTrackBuilder":
        """Add a Gamma Ray track with clean/shale baselines and lithology fill."""
        gr = np.asarray(gr, dtype=float)
        track = _Track(title="GR (API)", x_range=[x_min, x_max], x_title="API")

        # Main GR line
        track.traces.append(go.Scatter(
            x=gr, y=self._depth, mode="lines",
            name="GR", line=dict(color=COLOURS["gr"], width=1.2),
        ))
        # Left fill (shale indicator)
        track.traces.append(go.Scatter(
            x=gr, y=self._depth, fill="tozerox",
            fillcolor=COLOURS["gr_fill"],
            line=dict(width=0), showlegend=False, hoverinfo="skip",
        ))
        # Clean baseline
        track.traces.append(go.Scatter(
            x=np.full_like(self._depth, gr_clean), y=self._depth,
            mode="lines", name="GR_clean",
            line=dict(color=COLOURS["gr"], width=0.7, dash="dot"),
            showlegend=False,
        ))
        # Shale baseline
        track.traces.append(go.Scatter(
            x=np.full_like(self._depth, gr_shale), y=self._depth,
            mode="lines", name="GR_shale",
            line=dict(color="#7f8c8d", width=0.7, dash="dot"),
            showlegend=False,
        ))
        self._tracks.append(track)
        return self

    def add_density_neutron_track(
        self,
        rhob: np.ndarray,
        nphi: np.ndarray,
        *,
        rhob_min: float = 1.95,
        rhob_max: float = 2.95,
        nphi_min: float = 0.45,
        nphi_max: float = -0.05,
    ) -> "LogTrackBuilder":
        """
        Add a density–neutron overlay track.

        RHOB is displayed on the left axis; NPHI on the right (reversed).
        Gas crossover (NPHI < RHOB-derived porosity) is shaded yellow.
        """
        rhob = np.asarray(rhob, dtype=float)
        nphi = np.asarray(nphi, dtype=float)
        track = _Track(title="RHOB / NPHI", x_range=[rhob_min, rhob_max],
                       x_title="g/cc  |  v/v")

        track.traces.append(go.Scatter(
            x=rhob, y=self._depth, mode="lines",
            name="RHOB (g/cc)", line=dict(color=COLOURS["rhob"], width=1.2),
        ))
        # NPHI scaled to RHOB axis for overlay (NPHI 0.45→1.95, -0.05→2.95)
        nphi_scaled = rhob_min + (rhob_max - rhob_min) * (nphi - nphi_min) / (nphi_max - nphi_min)
        track.traces.append(go.Scatter(
            x=nphi_scaled, y=self._depth, mode="lines",
            name="NPHI (v/v)", line=dict(color=COLOURS["nphi"], width=1.2),
        ))
        # Gas crossover shading
        crossover = np.where(nphi_scaled < rhob, rhob, nphi_scaled)
        track.traces.append(go.Scatter(
            x=crossover, y=self._depth,
            fill=None, mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        track.traces.append(go.Scatter(
            x=np.minimum(rhob, nphi_scaled), y=self._depth,
            fill="tonexty",
            fillcolor="rgba(255,200,0,0.25)",
            line=dict(width=0), showlegend=False,
            name="Gas crossover",
        ))
        self._tracks.append(track)
        return self

    def add_resistivity_track(
        self,
        rt: np.ndarray,
        *,
        shallow: np.ndarray | None = None,
        r_min: float = 0.1,
        r_max: float = 1000.0,
    ) -> "LogTrackBuilder":
        """Add a resistivity track on a log scale."""
        rt = np.asarray(rt, dtype=float)
        track = _Track(title="RT (Ωm)", log_x=True,
                       x_range=[np.log10(r_min), np.log10(r_max)],
                       x_title="Ωm (log)")

        rt_log = np.where(rt > 0.001, np.log10(rt), np.nan)
        track.traces.append(go.Scatter(
            x=rt_log, y=self._depth, mode="lines",
            name="RT", line=dict(color=COLOURS["rt"], width=1.2),
        ))
        if shallow is not None:
            sh_log = np.where(np.asarray(shallow) > 0.001,
                              np.log10(np.asarray(shallow)), np.nan)
            track.traces.append(go.Scatter(
                x=sh_log, y=self._depth, mode="lines",
                name="Shallow Res.", line=dict(color="#e67e22", width=0.9, dash="dash"),
            ))
        # Highlight hydrocarbon indicator (RT > 10 Ωm)
        hc_mask = rt > 10.0
        if hc_mask.any():
            d_hc = self._depth[hc_mask]
            if len(d_hc) > 0:
                track.hrects.append({
                    "y0": float(d_hc.min()), "y1": float(d_hc.max()),
                    "fillcolor": "rgba(39,174,96,0.08)", "line_width": 0,
                })
        self._tracks.append(track)
        return self

    def add_petrophysics_track(
        self,
        vsh: np.ndarray,
        phie: np.ndarray,
        sw: np.ndarray,
        *,
        net_pay_mask: np.ndarray | None = None,
    ) -> "LogTrackBuilder":
        """
        Add a petrophysics track showing Vsh / PHIE / Sw fills side by side.
        X axis represents fraction 0–1.
        """
        vsh = np.clip(np.asarray(vsh, dtype=float), 0, 1)
        phie = np.clip(np.asarray(phie, dtype=float), 0, 1)
        sw = np.clip(np.asarray(sw, dtype=float), 0, 1)
        track = _Track(title="Vsh / PHIE / Sw", x_range=[0.0, 1.0], x_title="fraction")

        track.traces.append(go.Scatter(
            x=vsh, y=self._depth, fill="tozerox",
            fillcolor=COLOURS["vsh_fill"],
            line=dict(color=COLOURS["vsh"], width=1.0),
            name="Vsh",
        ))
        track.traces.append(go.Scatter(
            x=phie, y=self._depth, fill="tozerox",
            fillcolor=COLOURS["phie_fill"],
            line=dict(color=COLOURS["phie"], width=1.0),
            name="PHIE",
        ))
        track.traces.append(go.Scatter(
            x=sw, y=self._depth, fill="tozerox",
            fillcolor=COLOURS["sw_fill"],
            line=dict(color=COLOURS["sw"], width=1.0),
            name="Sw",
        ))
        if net_pay_mask is not None:
            net = np.asarray(net_pay_mask, dtype=bool)
            pay_depths = self._depth[net]
            if len(pay_depths) > 1:
                track.hrects.append({
                    "y0": float(pay_depths.min()), "y1": float(pay_depths.max()),
                    "fillcolor": COLOURS["net_pay"], "line_width": 0,
                })
        self._tracks.append(track)
        return self

    def add_sonic_track(
        self,
        dt: np.ndarray,
        *,
        dt_min: float = 40.0,
        dt_max: float = 140.0,
    ) -> "LogTrackBuilder":
        """Add a compressional sonic track."""
        track = _Track(title="DT (µs/ft)", x_range=[dt_min, dt_max], x_title="µs/ft")
        track.traces.append(go.Scatter(
            x=np.asarray(dt, dtype=float), y=self._depth, mode="lines",
            name="DT", line=dict(color=COLOURS["dt"], width=1.2),
        ))
        # Matrix lines
        for label, val, colour in [("Calcite 47.5", 47.5, "#e74c3c"),
                                    ("Quartz 55.5", 55.5, "#f39c12")]:
            track.traces.append(go.Scatter(
                x=np.full_like(self._depth, val), y=self._depth,
                mode="lines", name=label,
                line=dict(color=colour, width=0.6, dash="dot"),
                showlegend=False,
            ))
        self._tracks.append(track)
        return self

    def add_caliper_track(
        self,
        cali: np.ndarray,
        *,
        bit_size_in: float = 8.5,
        x_min: float = 5.0,
        x_max: float = 20.0,
    ) -> "LogTrackBuilder":
        """Add a caliper track with bit-size reference line."""
        track = _Track(title="CALI (in)", x_range=[x_min, x_max], x_title="inches")
        track.traces.append(go.Scatter(
            x=np.asarray(cali, dtype=float), y=self._depth, mode="lines",
            name="CALI", line=dict(color=COLOURS["cali"], width=1.2),
        ))
        track.traces.append(go.Scatter(
            x=np.full_like(self._depth, bit_size_in), y=self._depth,
            mode="lines", name=f"Bit {bit_size_in}\"",
            line=dict(color="#bdc3c7", width=0.7, dash="dash"),
            showlegend=False,
        ))
        self._tracks.append(track)
        return self

    def add_custom_track(
        self,
        curve: np.ndarray,
        *,
        name: str = "Curve",
        colour: str = "#ecf0f1",
        x_min: float | None = None,
        x_max: float | None = None,
        fill: bool = False,
    ) -> "LogTrackBuilder":
        """Add any single curve as a custom track."""
        curve = np.asarray(curve, dtype=float)
        x_range = [x_min or float(np.nanmin(curve)),
                   x_max or float(np.nanmax(curve))]
        track = _Track(title=name, x_range=x_range)
        kwargs: dict[str, Any] = dict(
            x=curve, y=self._depth, mode="lines",
            name=name, line=dict(color=colour, width=1.2),
        )
        if fill:
            kwargs["fill"] = "tozerox"
            kwargs["fillcolor"] = colour.replace(")", ",0.2)").replace("rgb", "rgba") \
                if colour.startswith("rgb") else colour + "33"
        track.traces.append(go.Scatter(**kwargs))
        self._tracks.append(track)
        return self

    def add_formation_tops(
        self,
        tops: dict[str, float],
        *,
        colour: str = "#3498db",
    ) -> "LogTrackBuilder":
        """
        Store formation tops so they are overlaid on every track as
        horizontal dashed lines when ``build()`` is called.
        """
        self._formation_tops = tops
        self._tops_colour = colour
        return self

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(
        self,
        *,
        height: int = 800,
        depth_min: float | None = None,
        depth_max: float | None = None,
        title: str | None = None,
    ) -> go.Figure:
        """
        Assemble and return the finished Plotly figure.

        Args:
            height:    Total figure height in pixels.
            depth_min: Optional depth range minimum (metres).
            depth_max: Optional depth range maximum (metres).
            title:     Optional custom title (defaults to well name).

        Returns:
            A ``plotly.graph_objects.Figure``.
        """
        if not self._tracks:
            # Empty figure
            return go.Figure()

        n_tracks = len(self._tracks)
        fig = make_subplots(
            rows=1,
            cols=n_tracks,
            shared_yaxes=True,
            subplot_titles=[t.title for t in self._tracks],
            horizontal_spacing=0.015,
        )

        for col_i, track in enumerate(self._tracks, start=1):
            for trace in track.traces:
                fig.add_trace(trace, row=1, col=col_i)

            # Horizontal rect highlights
            for rect in track.hrects:
                fig.add_hrect(
                    y0=rect["y0"], y1=rect["y1"],
                    fillcolor=rect["fillcolor"],
                    line_width=rect.get("line_width", 0),
                    row=1, col=col_i,
                )

            # Formation tops across all tracks
            for fname, fdepth in getattr(self, "_formation_tops", {}).items():
                fig.add_hline(
                    y=fdepth,
                    line=dict(color=getattr(self, "_tops_colour", "#3498db"),
                              width=1.0, dash="dash"),
                    annotation_text=fname,
                    annotation_font=dict(color="#3498db", size=9),
                    row=1, col=col_i,
                )

            # X-axis styling
            x_axis_id = f"xaxis{col_i}" if col_i > 1 else "xaxis"
            fig.update_layout(**{
                x_axis_id: dict(
                    range=track.x_range,
                    showgrid=True,
                    gridcolor=COLOURS["grid"],
                    showline=True,
                    linecolor=COLOURS["axis_line"],
                    title_text=track.x_title,
                    title_font=dict(size=9, color=COLOURS["font"]),
                    tickfont=dict(size=8, color=COLOURS["font"]),
                    side="top",
                ),
            })

        # Y-axis (depth) — only on leftmost column
        d_min = depth_min if depth_min is not None else float(self._depth.min())
        d_max = depth_max if depth_max is not None else float(self._depth.max())
        fig.update_yaxes(
            autorange=False,
            range=[d_max, d_min],   # inverted: deeper = lower on page
            title_text="Depth (m MD)",
            gridcolor=COLOURS["grid"],
            showline=True,
            linecolor=COLOURS["axis_line"],
            tickfont=dict(size=9, color=COLOURS["font"]),
            row=1, col=1,
        )

        fig.update_layout(
            title=dict(
                text=title or f"Well Log — {self._well_name}",
                font=dict(color=COLOURS["font"], size=14),
                x=0.5,
            ),
            height=height,
            plot_bgcolor=COLOURS["background"],
            paper_bgcolor=COLOURS["paper"],
            font=dict(color=COLOURS["font"]),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.04,
                font=dict(size=9),
            ),
            margin=dict(l=60, r=10, t=60, b=30),
        )

        return fig
