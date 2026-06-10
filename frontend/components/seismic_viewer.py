"""
QlSAD Seismic Viewer Component (Phase 7)
==========================================
Reusable Plotly figure builder for seismic section display.

Capabilities:
  - Variable-density display (VD) via heatmap
  - Wiggle trace overlay (optional, for printing quality)
  - Formation top annotation (depth or TWT)
  - Well-tie synthetic overlay
  - Horizon annotation polylines
  - Amplitude clip percentile control
  - Colourscale selection with sensible defaults
  - Side-by-side attribute comparison layout

Usage::

    from frontend.components.seismic_viewer import SeismicViewer
    import numpy as np

    viewer = SeismicViewer(
        data=section.data,            # (n_traces, n_samples)
        time_axis_ms=section.time_axis_ms,
        trace_labels=section.trace_labels,
        title="Inline 1050 — Sirte 3D",
    )
    viewer.add_formation_top("Top Zelten", time_ms=1850.0)
    viewer.add_formation_top("Top Beda", time_ms=2240.0)
    fig = viewer.build(height=600, clip_pct=98)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BACKGROUND = "#0d1117"
PAPER_BG   = "#161b22"
FONT_COL   = "#c9d1d9"
GRID_COL   = "rgba(255,255,255,0.06)"


@dataclass
class _Annotation:
    label: str
    time_ms: float
    colour: str = "#3498db"
    dash: str = "dash"


@dataclass
class _Horizon:
    name: str
    times_ms: np.ndarray      # one value per trace
    colour: str = "#f39c12"
    width: float = 1.5


class SeismicViewer:
    """
    Builds a publication-ready seismic section figure.

    Args:
        data:          2D array (n_traces, n_samples) float32.
        time_axis_ms:  1D array of TWT values in milliseconds.
        trace_labels:  1D array of crossline or inline numbers for X axis.
        title:         Figure title string.
    """

    def __init__(
        self,
        data: np.ndarray,
        time_axis_ms: np.ndarray,
        trace_labels: np.ndarray,
        *,
        title: str = "Seismic Section",
    ) -> None:
        self._data = np.asarray(data, dtype=np.float32)
        self._time_ms = np.asarray(time_axis_ms, dtype=float)
        self._labels = np.asarray(trace_labels)
        self._title = title
        self._annotations: list[_Annotation] = []
        self._horizons: list[_Horizon] = []
        self._synthetic: np.ndarray | None = None
        self._synthetic_label: str = "Synthetic"
        self._synthetic_col: int | None = None   # trace index for overlay

    # ------------------------------------------------------------------
    # Annotation API
    # ------------------------------------------------------------------

    def add_formation_top(
        self,
        label: str,
        time_ms: float,
        *,
        colour: str = "#3498db",
        dash: str = "dash",
    ) -> "SeismicViewer":
        """Add a horizontal formation top annotation line."""
        self._annotations.append(_Annotation(label, time_ms, colour, dash))
        return self

    def add_horizon(
        self,
        name: str,
        times_ms: np.ndarray,
        *,
        colour: str = "#f39c12",
        width: float = 1.5,
    ) -> "SeismicViewer":
        """
        Add an interpreted horizon line that follows structure.

        Args:
            name:      Horizon name.
            times_ms:  Array of TWT values (one per trace, same length as trace_labels).
            colour:    Line colour.
            width:     Line width in pixels.
        """
        self._horizons.append(_Horizon(name, np.asarray(times_ms, dtype=float), colour, width))
        return self

    def add_synthetic_overlay(
        self,
        synthetic: np.ndarray,
        *,
        trace_index: int | None = None,
        label: str = "Synthetic",
        colour: str = "#2ecc71",
    ) -> "SeismicViewer":
        """
        Overlay a synthetic seismogram trace on the section.

        The synthetic is displayed as a wiggle trace at ``trace_index`` or
        at the centre of the section if not specified.
        """
        self._synthetic = np.asarray(synthetic, dtype=float)
        self._synthetic_col = trace_index
        self._synthetic_label = label
        self._synthetic_colour = colour
        return self

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(
        self,
        *,
        height: int = 600,
        clip_pct: float = 98.0,
        colorscale: str = "RdBu_r",
        show_wiggle: bool = False,
        wiggle_gain: float = 1.0,
        t_min_ms: float | None = None,
        t_max_ms: float | None = None,
        x_title: str = "Trace",
    ) -> go.Figure:
        """
        Build and return the Plotly figure.

        Args:
            height:     Figure height in pixels.
            clip_pct:   Amplitude clip percentile (e.g. 98 → clip at 98th percentile).
            colorscale: Plotly named colourscale.
            show_wiggle: Overlay individual wiggle traces (slower for large sections).
            wiggle_gain: Amplitude multiplier for wiggle display.
            t_min_ms:   Time window start (ms).
            t_max_ms:   Time window end (ms).
            x_title:    X-axis title string.

        Returns:
            A ``go.Figure``.
        """
        # Time crop
        t = self._time_ms
        t_mask = np.ones(len(t), dtype=bool)
        if t_min_ms is not None:
            t_mask &= t >= t_min_ms
        if t_max_ms is not None:
            t_mask &= t <= t_max_ms
        data_crop = self._data[:, t_mask]
        time_crop = t[t_mask]

        # Amplitude limits
        flat = data_crop.ravel()
        flat_valid = flat[~np.isnan(flat)]
        if len(flat_valid) == 0:
            flat_valid = np.array([0.0, 1.0])
        vmax = float(np.percentile(np.abs(flat_valid), min(clip_pct, 100.0)))
        vmin = -vmax

        fig = go.Figure()

        # Variable-density heatmap
        fig.add_trace(go.Heatmap(
            z=data_crop.T,
            x=self._labels,
            y=time_crop,
            colorscale=colorscale,
            zmin=vmin,
            zmax=vmax,
            showscale=True,
            colorbar=dict(
                title="Amplitude",
                titlefont=dict(color=FONT_COL, size=10),
                tickfont=dict(color=FONT_COL, size=9),
                len=0.8,
                thickness=12,
            ),
            hoverongaps=False,
        ))

        # Wiggle overlays
        if show_wiggle:
            step = max(1, data_crop.shape[0] // 50)
            trace_spacing = float(self._labels[1] - self._labels[0]) if len(self._labels) > 1 else 1.0
            for i in range(0, data_crop.shape[0], step):
                x_vals = self._labels[i] + data_crop[i] * trace_spacing * wiggle_gain * 0.5
                fig.add_trace(go.Scatter(
                    x=x_vals, y=time_crop,
                    mode="lines",
                    line=dict(color="rgba(255,255,255,0.35)", width=0.5),
                    showlegend=False, hoverinfo="skip",
                ))

        # Synthetic overlay
        if self._synthetic is not None:
            synth_t = self._time_ms[:len(self._synthetic)]
            synth_mask = np.ones(len(synth_t), dtype=bool)
            if t_min_ms is not None:
                synth_mask &= synth_t >= t_min_ms
            if t_max_ms is not None:
                synth_mask &= synth_t <= t_max_ms
            centre_x = self._labels[self._synthetic_col or len(self._labels) // 2]
            trace_sp = float(self._labels[1] - self._labels[0]) if len(self._labels) > 1 else 1.0
            synth_x = centre_x + self._synthetic[synth_mask] * trace_sp * 2.0
            fig.add_trace(go.Scatter(
                x=synth_x, y=synth_t[synth_mask],
                mode="lines",
                name=self._synthetic_label,
                line=dict(color=getattr(self, "_synthetic_colour", "#2ecc71"), width=1.5),
            ))
            # Positive fill
            pos_x = np.where(self._synthetic[synth_mask] > 0, synth_x, centre_x)
            fig.add_trace(go.Scatter(
                x=pos_x, y=synth_t[synth_mask],
                fill="toself",
                fillcolor="rgba(46,204,113,0.25)",
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))

        # Horizons
        for hz in self._horizons:
            hz_times = hz.times_ms[:len(self._labels)]
            if t_min_ms is not None:
                hz_times = np.where(hz_times >= t_min_ms, hz_times, np.nan)
            if t_max_ms is not None:
                hz_times = np.where(hz_times <= t_max_ms, hz_times, np.nan)
            fig.add_trace(go.Scatter(
                x=self._labels, y=hz_times,
                mode="lines",
                name=hz.name,
                line=dict(color=hz.colour, width=hz.width),
            ))

        # Formation top lines
        for ann in self._annotations:
            fig.add_hline(
                y=ann.time_ms,
                line=dict(color=ann.colour, width=1.2, dash=ann.dash),
                annotation_text=ann.label,
                annotation_position="top right",
                annotation_font=dict(color=ann.colour, size=10),
            )

        fig.update_yaxes(
            autorange="reversed",
            title_text="TWT (ms)",
            gridcolor=GRID_COL,
            showline=True,
            linecolor="rgba(255,255,255,0.15)",
            tickfont=dict(color=FONT_COL, size=9),
        )
        fig.update_xaxes(
            title_text=x_title,
            gridcolor=GRID_COL,
            showline=True,
            linecolor="rgba(255,255,255,0.15)",
            tickfont=dict(color=FONT_COL, size=9),
        )
        fig.update_layout(
            title=dict(text=self._title, font=dict(color=FONT_COL, size=13), x=0.5),
            height=height,
            plot_bgcolor=BACKGROUND,
            paper_bgcolor=PAPER_BG,
            font=dict(color=FONT_COL),
            legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=55, r=20, t=50, b=40),
        )
        return fig

    # ------------------------------------------------------------------
    # Comparison layout (two sections side-by-side)
    # ------------------------------------------------------------------

    @staticmethod
    def side_by_side(
        viewer_a: "SeismicViewer",
        viewer_b: "SeismicViewer",
        *,
        height: int = 600,
        clip_pct: float = 98.0,
        colorscale: str = "RdBu_r",
    ) -> go.Figure:
        """
        Render two seismic sections side-by-side in one figure.

        Args:
            viewer_a:   Left section viewer.
            viewer_b:   Right section viewer.
            height:     Total figure height.
            clip_pct:   Shared amplitude clip percentile.
            colorscale: Shared colourscale.

        Returns:
            A ``go.Figure`` with two columns.
        """
        fig_a = viewer_a.build(height=height, clip_pct=clip_pct, colorscale=colorscale)
        fig_b = viewer_b.build(height=height, clip_pct=clip_pct, colorscale=colorscale)

        from plotly.subplots import make_subplots
        combined = make_subplots(
            rows=1, cols=2, shared_yaxes=True,
            subplot_titles=[viewer_a._title, viewer_b._title],
            horizontal_spacing=0.03,
        )
        for tr in fig_a.data:
            combined.add_trace(tr, row=1, col=1)
        for tr in fig_b.data:
            combined.add_trace(tr, row=1, col=2)

        combined.update_yaxes(autorange="reversed", title_text="TWT (ms)",
                               gridcolor=GRID_COL, row=1, col=1)
        combined.update_layout(
            height=height, plot_bgcolor=BACKGROUND, paper_bgcolor=PAPER_BG,
            font=dict(color=FONT_COL),
        )
        return combined
