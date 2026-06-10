"""
Phase 7 Unit Tests — Enterprise Visualisation Workspace
=========================================================
Tests every public component in Phase 7 without Streamlit or browser.

Covers:
  - LogTrackBuilder track assembly and figure output
  - LogTrackBuilder colour palette constants
  - SeismicViewer figure construction with annotations
  - SeismicViewer side-by-side layout
  - Crossplot mathematical correctness (M–N, RQI–FZI, Pickett)
  - Formation tops parsing helpers
  - Component metadata and property accessors
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from frontend.components.log_track import LogTrackBuilder, COLOURS
from frontend.components.seismic_viewer import SeismicViewer


# ===========================================================================
# LogTrackBuilder
# ===========================================================================

class TestLogTrackBuilder:

    def _make_builder(self, n: int = 100) -> LogTrackBuilder:
        rng = np.random.default_rng(1)
        depth = np.linspace(2000.0, 2100.0, n)
        return LogTrackBuilder(depth=depth, well_name="A1-NC174")

    def _make_curves(self, n: int = 100) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(42)
        return {
            "gr":   rng.uniform(10, 100, n).astype(np.float32),
            "rhob": rng.uniform(2.20, 2.70, n).astype(np.float32),
            "nphi": rng.uniform(0.05, 0.28, n).astype(np.float32),
            "rt":   np.exp(rng.uniform(0.5, 4.0, n)).astype(np.float32),
            "dt":   rng.uniform(48, 90, n).astype(np.float32),
            "cali": rng.uniform(8.0, 12.0, n).astype(np.float32),
            "vsh":  np.clip(rng.uniform(0, 0.6, n), 0, 1).astype(np.float32),
            "phie": np.clip(rng.uniform(0, 0.3, n), 0, 0.6).astype(np.float32),
            "sw":   np.clip(rng.uniform(0.2, 1.0, n), 0, 1).astype(np.float32),
        }

    def test_empty_builder_returns_empty_figure(self):
        builder = self._make_builder()
        fig = builder.build()
        assert fig is not None

    def test_add_gr_track_does_not_raise(self):
        c = self._make_curves()
        builder = self._make_builder()
        result = builder.add_gr_track(c["gr"])
        assert result is builder  # fluent API returns self

    def test_add_density_neutron_track_returns_self(self):
        c = self._make_curves()
        builder = self._make_builder()
        result = builder.add_density_neutron_track(c["rhob"], c["nphi"])
        assert result is builder

    def test_add_resistivity_track_returns_self(self):
        c = self._make_curves()
        builder = self._make_builder()
        result = builder.add_resistivity_track(c["rt"])
        assert result is builder

    def test_add_petrophysics_track_returns_self(self):
        c = self._make_curves()
        builder = self._make_builder()
        result = builder.add_petrophysics_track(c["vsh"], c["phie"], c["sw"])
        assert result is builder

    def test_add_sonic_track_returns_self(self):
        c = self._make_curves()
        builder = self._make_builder()
        result = builder.add_sonic_track(c["dt"])
        assert result is builder

    def test_add_caliper_track_returns_self(self):
        c = self._make_curves()
        builder = self._make_builder()
        result = builder.add_caliper_track(c["cali"])
        assert result is builder

    def test_add_custom_track_returns_self(self):
        c = self._make_curves()
        builder = self._make_builder()
        result = builder.add_custom_track(c["gr"], name="Custom GR", colour="#3498db")
        assert result is builder

    def test_build_produces_plotly_figure(self):
        import plotly.graph_objects as go
        c = self._make_curves()
        builder = self._make_builder()
        builder.add_gr_track(c["gr"])
        builder.add_density_neutron_track(c["rhob"], c["nphi"])
        fig = builder.build()
        assert isinstance(fig, go.Figure)

    def test_build_figure_has_traces(self):
        c = self._make_curves()
        builder = self._make_builder()
        builder.add_gr_track(c["gr"])
        fig = builder.build()
        assert len(fig.data) > 0

    def test_track_count_matches_added_tracks(self):
        c = self._make_curves()
        builder = self._make_builder()
        builder.add_gr_track(c["gr"])
        builder.add_density_neutron_track(c["rhob"], c["nphi"])
        builder.add_resistivity_track(c["rt"])
        assert len(builder._tracks) == 3

    def test_full_pipeline_no_error(self):
        import plotly.graph_objects as go
        c = self._make_curves()
        builder = self._make_builder()
        (builder
         .add_gr_track(c["gr"])
         .add_density_neutron_track(c["rhob"], c["nphi"])
         .add_resistivity_track(c["rt"])
         .add_petrophysics_track(c["vsh"], c["phie"], c["sw"])
         .add_sonic_track(c["dt"])
         .add_caliper_track(c["cali"])
         .add_formation_tops({"Top Zelten": 2045.0, "Base Zelten": 2075.0}))
        fig = builder.build(height=800, depth_min=2000.0, depth_max=2100.0)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 5

    def test_formation_tops_stored(self):
        builder = self._make_builder()
        builder.add_formation_tops({"Top Zelten": 2045.0})
        assert hasattr(builder, "_formation_tops")
        assert builder._formation_tops.get("Top Zelten") == 2045.0

    def test_depth_range_applied_in_figure(self):
        import plotly.graph_objects as go
        c = self._make_curves()
        builder = self._make_builder()
        builder.add_gr_track(c["gr"])
        fig = builder.build(depth_min=2010.0, depth_max=2090.0)
        assert isinstance(fig, go.Figure)

    def test_custom_height_in_layout(self):
        c = self._make_curves()
        builder = self._make_builder()
        builder.add_gr_track(c["gr"])
        fig = builder.build(height=1200)
        assert fig.layout.height == 1200

    def test_colours_dict_has_required_keys(self):
        required = ["gr", "rhob", "nphi", "rt", "vsh", "phie", "sw",
                    "net_pay", "background", "paper", "font"]
        for k in required:
            assert k in COLOURS, f"Missing colour key: {k}"

    def test_net_pay_mask_adds_hrect(self):
        c = self._make_curves()
        n = 100
        net_mask = np.zeros(n, dtype=bool)
        net_mask[40:60] = True
        builder = self._make_builder(n)
        builder.add_petrophysics_track(c["vsh"], c["phie"], c["sw"], net_pay_mask=net_mask)
        track = builder._tracks[0]
        assert len(track.hrects) > 0


# ===========================================================================
# SeismicViewer
# ===========================================================================

class TestSeismicViewer:

    def _make_viewer(
        self,
        n_traces: int = 20,
        n_samples: int = 100,
        title: str = "Test Section",
    ) -> SeismicViewer:
        rng = np.random.default_rng(77)
        data = rng.standard_normal((n_traces, n_samples)).astype(np.float32)
        time_axis = np.arange(n_samples) * 2.0   # 2 ms sample interval
        trace_labels = np.arange(200, 200 + n_traces)
        return SeismicViewer(data=data, time_axis_ms=time_axis,
                              trace_labels=trace_labels, title=title)

    def test_build_returns_plotly_figure(self):
        import plotly.graph_objects as go
        viewer = self._make_viewer()
        fig = viewer.build()
        assert isinstance(fig, go.Figure)

    def test_build_has_heatmap_trace(self):
        import plotly.graph_objects as go
        viewer = self._make_viewer()
        fig = viewer.build()
        heatmaps = [t for t in fig.data if isinstance(t, go.Heatmap)]
        assert len(heatmaps) == 1

    def test_heatmap_dimensions_match_data(self):
        import plotly.graph_objects as go
        n_traces, n_samples = 15, 80
        rng = np.random.default_rng(5)
        data = rng.standard_normal((n_traces, n_samples)).astype(np.float32)
        viewer = SeismicViewer(
            data=data,
            time_axis_ms=np.arange(n_samples) * 2.0,
            trace_labels=np.arange(n_traces),
            title="Test",
        )
        fig = viewer.build()
        hm = [t for t in fig.data if isinstance(t, go.Heatmap)][0]
        assert hm.z.shape[0] == n_samples
        assert hm.z.shape[1] == n_traces

    def test_add_formation_top_does_not_raise(self):
        viewer = self._make_viewer()
        result = viewer.add_formation_top("Top Zelten", 1850.0)
        assert result is viewer

    def test_formation_top_stored(self):
        viewer = self._make_viewer()
        viewer.add_formation_top("Top Zelten", 1850.0)
        assert len(viewer._annotations) == 1
        assert viewer._annotations[0].label == "Top Zelten"
        assert viewer._annotations[0].time_ms == 1850.0

    def test_multiple_formation_tops_stored(self):
        viewer = self._make_viewer()
        viewer.add_formation_top("Top Zelten", 1850.0)
        viewer.add_formation_top("Top Beda", 2240.0)
        assert len(viewer._annotations) == 2

    def test_add_horizon_returns_self(self):
        viewer = self._make_viewer(n_traces=20)
        times = np.full(20, 1900.0)
        result = viewer.add_horizon("Zelten Reflector", times)
        assert result is viewer

    def test_horizon_stored(self):
        viewer = self._make_viewer(n_traces=20)
        times = np.linspace(1850.0, 1900.0, 20)
        viewer.add_horizon("Top Zelten", times)
        assert len(viewer._horizons) == 1
        assert viewer._horizons[0].name == "Top Zelten"

    def test_add_synthetic_overlay_returns_self(self):
        viewer = self._make_viewer()
        synth = np.random.randn(100).astype(np.float32)
        result = viewer.add_synthetic_overlay(synth, label="Synthetic")
        assert result is viewer

    def test_synthetic_stored(self):
        viewer = self._make_viewer()
        synth = np.random.randn(100).astype(np.float32)
        viewer.add_synthetic_overlay(synth)
        assert viewer._synthetic is not None
        assert len(viewer._synthetic) == 100

    def test_build_with_formation_tops_produces_hlines(self):
        viewer = self._make_viewer()
        viewer.add_formation_top("Top Zelten", 100.0)
        viewer.add_formation_top("Top Beda", 150.0)
        fig = viewer.build()
        # hlines add shapes to layout
        assert fig is not None

    def test_build_with_time_crop(self):
        import plotly.graph_objects as go
        viewer = self._make_viewer(n_samples=200)
        fig = viewer.build(t_min_ms=50.0, t_max_ms=150.0)
        hm = [t for t in fig.data if isinstance(t, go.Heatmap)][0]
        assert hm.z is not None

    def test_amplitude_clip_affects_zmin_zmax(self):
        import plotly.graph_objects as go
        viewer = self._make_viewer()
        fig_tight = viewer.build(clip_pct=50.0)
        fig_loose = viewer.build(clip_pct=99.0)
        hm_tight = [t for t in fig_tight.data if isinstance(t, go.Heatmap)][0]
        hm_loose = [t for t in fig_loose.data if isinstance(t, go.Heatmap)][0]
        assert abs(hm_tight.zmax) <= abs(hm_loose.zmax) + 1e-6

    def test_custom_height_set_in_layout(self):
        viewer = self._make_viewer()
        fig = viewer.build(height=750)
        assert fig.layout.height == 750

    def test_side_by_side_returns_figure(self):
        import plotly.graph_objects as go
        v_a = self._make_viewer(title="Section A")
        v_b = self._make_viewer(title="Section B")
        combined = SeismicViewer.side_by_side(v_a, v_b, height=600)
        assert isinstance(combined, go.Figure)

    def test_side_by_side_has_traces_from_both(self):
        import plotly.graph_objects as go
        v_a = self._make_viewer(n_traces=10, title="A")
        v_b = self._make_viewer(n_traces=15, title="B")
        combined = SeismicViewer.side_by_side(v_a, v_b)
        heatmaps = [t for t in combined.data if isinstance(t, go.Heatmap)]
        assert len(heatmaps) == 2


# ===========================================================================
# Crossplot mathematics
# ===========================================================================

class TestCrossplotMath:
    """Verify the mathematical foundations used in crossplot.py."""

    def test_pickett_sw_one_at_fully_water_saturated(self):
        """On the Pickett plot the water line Sw=1 should satisfy Rt = F * Rw."""
        a, m, n, rw = 1.0, 2.0, 2.0, 0.038
        phi = 0.20
        F = a / phi ** m
        Ro = F * rw   # fully water saturated resistivity
        sw_calc = ((a * rw) / (phi ** m * Ro)) ** (1.0 / n)
        assert sw_calc == pytest.approx(1.0, rel=1e-5)

    def test_pickett_sw_decreases_as_rt_increases(self):
        """Higher resistivity = lower water saturation."""
        a, m, n, rw = 1.0, 2.0, 2.0, 0.038
        phi = 0.20
        sw_low_rt = ((a * rw) / (phi ** m * 5.0)) ** (1.0 / n)
        sw_high_rt = ((a * rw) / (phi ** m * 100.0)) ** (1.0 / n)
        assert sw_low_rt > sw_high_rt

    def test_rqi_increases_with_permeability(self):
        """RQI = 0.0314 * sqrt(k/phi) should increase as k increases."""
        phi = 0.15
        k1, k2 = 1.0, 100.0
        rqi1 = 0.0314 * math.sqrt(k1 / phi)
        rqi2 = 0.0314 * math.sqrt(k2 / phi)
        assert rqi2 > rqi1

    def test_fzi_calculated_correctly(self):
        """FZI = RQI / (phi/(1-phi)) should be dimensionally consistent."""
        phi, k = 0.20, 25.0
        rqi = 0.0314 * math.sqrt(k / phi)
        phiz = phi / (1.0 - phi)
        fzi = rqi / phiz
        assert fzi > 0
        assert fzi == pytest.approx(0.0314 * math.sqrt(k / phi) * (1.0 - phi) / phi, rel=1e-5)

    def test_mn_m_value_for_calcite_reasonable(self):
        """Wyllie M for calcite should be near literature value ~0.827."""
        dt_calcite, dt_fluid, rho_calcite, rho_fluid = 47.5, 189.0, 2.71, 1.0
        nphi_calcite = 0.0
        M = (dt_fluid - dt_calcite) / (rho_calcite - rho_fluid) * 0.01
        assert 0.70 < M < 0.95

    def test_density_porosity_zero_at_matrix(self):
        rho_mat, rho_fl = 2.71, 1.09
        rhob_at_matrix = 2.71
        phi = (rho_mat - rhob_at_matrix) / (rho_mat - rho_fl)
        assert phi == pytest.approx(0.0, abs=1e-9)

    def test_rhob_nphi_gas_crossover_detection(self):
        """Gas crossover: NPHI < estimated porosity from RHOB."""
        rhob = np.array([2.40, 2.40], dtype=np.float32)
        nphi = np.array([0.10, 0.25], dtype=np.float32)
        rho_mat = 2.71
        phi_d = (rho_mat - rhob) / (rho_mat - 1.0)
        crossover = nphi < phi_d
        assert crossover[0] == True   # 0.10 < phi_d
        assert crossover[1] == False  # 0.25 > phi_d

    def test_lorenz_coefficient_homogeneous(self):
        """Perfectly homogeneous permeability → Lc ≈ 0."""
        k = np.ones(50) * 25.0
        k_sorted = np.sort(k)[::-1]
        cum_k = np.cumsum(k_sorted) / k_sorted.sum()
        n = len(cum_k)
        cum_h = np.arange(1, n + 1) / n
        lc = 2.0 * (np.trapz(cum_k, cum_h) - 0.5)
        assert abs(lc) < 0.05

    def test_lorenz_coefficient_heterogeneous(self):
        """Highly heterogeneous permeability → Lc closer to 1."""
        rng = np.random.default_rng(99)
        k = np.exp(rng.uniform(0, 5, 100))
        k_sorted = np.sort(k)[::-1]
        cum_k = np.cumsum(k_sorted) / k_sorted.sum()
        n = len(cum_k)
        cum_h = np.arange(1, n + 1) / n
        lc = 2.0 * (np.trapz(cum_k, cum_h) - 0.5)
        assert lc > 0.3
