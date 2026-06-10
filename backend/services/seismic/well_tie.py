"""
QlSAD Well-to-Seismic Tie Engine
===================================
Generates synthetic seismograms and performs well-to-seismic correlation
for Libyan well-log datasets.

The well tie workflow:
  1. Compute Acoustic Impedance (AI) from Vp (1/DT) × RHOB
  2. Compute Reflection Coefficient series (RC) in depth
  3. Convert RC from depth to two-way time using a T-D relationship
     (from checkshot / VSP, or from sonic integration)
  4. Resample RC to seismic sample rate
  5. Convolve RC with a wavelet (extracted from seismic or synthetic Ricker)
  6. Cross-correlate synthetic with real seismic trace at well location
  7. Apply static shift to minimise time misalignment

Wavelets supported:
  - Ricker (minimum phase, zero phase) — parametric
  - Ormsby (four-corner trapezoidal) — parametric
  - Statistical wavelet extracted from seismic data at well location

Time-depth conversion methods:
  - Checkshot / VSP velocity survey (preferred)
  - Sonic integration (integrate 1/Vp from surface)
  - Constant velocity (fallback)

Libyan context:
  Sirte Basin wells typically have:
    - 2 ms sample rate seismic
    - Dominant frequency 25–45 Hz
    - Ricker wavelets at 30–35 Hz work well for Zelten carbonates
    - OWT to Zelten top ~850–1400 ms depending on structure

Usage::

    from backend.services.seismic.well_tie import WellTieEngine

    engine = WellTieEngine(sample_interval_ms=2.0)

    # Generate synthetic from LAS data
    synthetic = engine.generate_synthetic(
        depth_m=depth, dt_us_ft=dt, rhob_gcc=rhob,
        wavelet_freq_hz=35.0,
    )

    # Tie to real seismic trace
    tie_result = engine.cross_correlate_tie(synthetic, real_trace)
    print(f"Best shift: {tie_result.optimal_shift_ms:.1f} ms")
    print(f"Correlation:  {tie_result.correlation:.3f}")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import correlate, correlation_lags

from backend.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TimeDepthtable:
    """Maps two-way time (ms) to depth (m) for a well."""
    depth_m: np.ndarray       # depth values (m, increasing)
    owt_ms: np.ndarray        # one-way time (ms)

    @property
    def twt_ms(self) -> np.ndarray:
        return self.owt_ms * 2.0

    def depth_to_twt(self, depth_m: float | np.ndarray) -> float | np.ndarray:
        """Convert depth(s) in metres to two-way time in ms."""
        fn = interp1d(
            self.depth_m, self.twt_ms,
            kind="linear", bounds_error=False,
            fill_value=(self.twt_ms[0], self.twt_ms[-1]),
        )
        return fn(depth_m)

    def twt_to_depth(self, twt_ms: float | np.ndarray) -> float | np.ndarray:
        """Convert two-way time(s) in ms to depth in metres."""
        fn = interp1d(
            self.twt_ms, self.depth_m,
            kind="linear", bounds_error=False,
            fill_value=(self.depth_m[0], self.depth_m[-1]),
        )
        return fn(twt_ms)


@dataclass
class Wavelet:
    """A seismic wavelet in time domain."""
    name: str
    data: np.ndarray          # wavelet samples
    sample_interval_ms: float
    dominant_freq_hz: float
    phase_deg: float = 0.0    # 0 = zero-phase, 90 = 90-degree phase

    @property
    def time_axis_ms(self) -> np.ndarray:
        n = len(self.data)
        half = n // 2
        return np.arange(-half, n - half) * self.sample_interval_ms

    @property
    def duration_ms(self) -> float:
        return len(self.data) * self.sample_interval_ms


@dataclass
class SyntheticSeismogram:
    """
    A synthetic seismogram generated from well-log data.

    Aligned to seismic two-way time axis.
    """
    well_name: str
    twt_axis_ms: np.ndarray         # time axis (ms TWT)
    rc_series: np.ndarray           # Reflection coefficients in time
    synthetic: np.ndarray           # Convolved synthetic trace
    ai_depth: np.ndarray            # Acoustic impedance in depth
    ai_time: np.ndarray             # Acoustic impedance resampled to time
    depth_axis_m: np.ndarray        # Depth axis for AI curve
    wavelet: Wavelet
    td_table: TimeDepthtable
    formation_tops_twt: dict[str, float] = field(default_factory=dict)  # formation: TWT ms


@dataclass
class WellTieResult:
    """Result of cross-correlating a synthetic against the real seismic trace."""
    well_name: str
    optimal_shift_ms: float         # Positive = synthetic needs to be shifted later (deeper)
    correlation: float              # Normalised cross-correlation [-1, 1]
    lag_array_ms: np.ndarray
    xcorr_array: np.ndarray
    shifted_synthetic: np.ndarray   # Synthetic after applying the optimal shift
    real_trace: np.ndarray
    time_axis_ms: np.ndarray
    quality: str                    # GOOD (>0.6) | FAIR (0.4-0.6) | POOR (<0.4)


# ---------------------------------------------------------------------------
# Wavelet factory
# ---------------------------------------------------------------------------

class WaveletFactory:
    """Creates standard wavelets for synthetic seismogram generation."""

    @staticmethod
    def ricker(
        freq_hz: float,
        sample_interval_ms: float = 2.0,
        duration_ms: float = 200.0,
        phase_deg: float = 0.0,
    ) -> Wavelet:
        """
        Zero-phase Ricker (Mexican hat) wavelet.

        w(t) = (1 - 2π²f²t²) exp(-π²f²t²)

        Args:
            freq_hz:           Peak frequency in Hz.
            sample_interval_ms: Sample interval in ms.
            duration_ms:       Total wavelet duration in ms.
            phase_deg:         Phase rotation in degrees (0 = zero-phase).
        """
        n_samples = int(duration_ms / sample_interval_ms)
        if n_samples % 2 == 0:
            n_samples += 1  # ensure odd for symmetry
        half = n_samples // 2
        t = np.arange(-half, half + 1) * (sample_interval_ms / 1000.0)  # seconds
        f = freq_hz
        pi2f2t2 = (np.pi * f * t) ** 2
        w = (1.0 - 2.0 * pi2f2t2) * np.exp(-pi2f2t2)

        if phase_deg != 0.0:
            w = WaveletFactory._phase_rotate(w, phase_deg)

        return Wavelet(
            name=f"Ricker_{freq_hz:.0f}Hz",
            data=w.astype(np.float32),
            sample_interval_ms=sample_interval_ms,
            dominant_freq_hz=freq_hz,
            phase_deg=phase_deg,
        )

    @staticmethod
    def ormsby(
        f1: float,
        f2: float,
        f3: float,
        f4: float,
        sample_interval_ms: float = 2.0,
        duration_ms: float = 200.0,
    ) -> Wavelet:
        """
        Ormsby wavelet — trapezoidal spectrum.

        Defined by four corner frequencies [f1, f2, f3, f4] Hz.
        Better high-frequency resolution than Ricker.
        """
        n_samples = int(duration_ms / sample_interval_ms)
        if n_samples % 2 == 0:
            n_samples += 1
        half = n_samples // 2
        t = np.arange(-half, half + 1) * (sample_interval_ms / 1000.0)

        def _sinc2(f: float, t: np.ndarray) -> np.ndarray:
            x = np.pi * f * t
            return (np.pi * f * np.sinc(f * t)) ** 2

        A = (np.pi * (f4 - f3))
        B = (np.pi * (f2 - f1))
        w = (
            (_sinc2(f4, t) - _sinc2(f3, t)) / A
            - (_sinc2(f2, t) - _sinc2(f1, t)) / B
        )
        w /= np.max(np.abs(w) + 1e-12)

        return Wavelet(
            name=f"Ormsby_{f1}-{f2}-{f3}-{f4}Hz",
            data=w.astype(np.float32),
            sample_interval_ms=sample_interval_ms,
            dominant_freq_hz=(f2 + f3) / 2.0,
        )

    @staticmethod
    def extract_from_seismic(
        seismic_traces: np.ndarray,
        time_axis_ms: np.ndarray,
        *,
        window_start_ms: float,
        window_end_ms: float,
        sample_interval_ms: float = 2.0,
    ) -> Wavelet:
        """
        Extract a statistical wavelet from seismic data using
        autocorrelation (Wiener-style extraction).

        Computes the average autocorrelation of traces in the specified
        time window, then takes the minimum-phase solution.

        Args:
            seismic_traces:   (n_traces, n_samples) array.
            time_axis_ms:     Time axis for the seismic data.
            window_start_ms:  Start of extraction window (ms TWT).
            window_end_ms:    End of extraction window (ms TWT).

        Returns:
            An extracted ``Wavelet``.
        """
        i_start = int(np.searchsorted(time_axis_ms, window_start_ms))
        i_end = int(np.searchsorted(time_axis_ms, window_end_ms))
        window_data = seismic_traces[:, i_start:i_end]

        # Average normalised autocorrelation across traces
        n_traces = window_data.shape[0]
        max_lag = 50   # samples
        autocorr = np.zeros(2 * max_lag + 1)

        for i in range(n_traces):
            tr = window_data[i]
            tr = tr / (np.std(tr) + 1e-12)
            ac = np.correlate(tr, tr, mode="full")
            center = len(ac) // 2
            autocorr += ac[center - max_lag: center + max_lag + 1] / n_traces

        # Wavelet is the zero-lag centred autocorrelation windowed by Hamming
        wavelet_data = autocorr * np.hamming(len(autocorr))
        wavelet_data /= np.max(np.abs(wavelet_data) + 1e-12)

        # Estimate dominant frequency from autocorrelation
        fft = np.abs(np.fft.rfft(wavelet_data))
        freqs = np.fft.rfftfreq(len(wavelet_data), d=sample_interval_ms / 1000.0)
        dom_freq = float(freqs[np.argmax(fft)]) if len(freqs) > 1 else 35.0

        return Wavelet(
            name="Extracted_Statistical",
            data=wavelet_data.astype(np.float32),
            sample_interval_ms=sample_interval_ms,
            dominant_freq_hz=dom_freq,
        )

    @staticmethod
    def _phase_rotate(data: np.ndarray, phase_deg: float) -> np.ndarray:
        """Apply a constant phase rotation to a wavelet."""
        from scipy.signal import hilbert
        analytic = hilbert(data.astype(np.float64))
        phase_rad = np.deg2rad(phase_deg)
        rotated = np.real(analytic * np.exp(1j * phase_rad))
        return rotated.astype(np.float32)


# ---------------------------------------------------------------------------
# Well Tie Engine
# ---------------------------------------------------------------------------

class WellTieEngine:
    """
    Generates synthetic seismograms and performs well-to-seismic correlation.

    Args:
        sample_interval_ms: Seismic sample interval in milliseconds.
        record_length_ms:   Seismic record length in milliseconds.
    """

    def __init__(
        self,
        sample_interval_ms: float = 2.0,
        record_length_ms: float = 4000.0,
    ) -> None:
        self.si_ms = sample_interval_ms
        self.record_length_ms = record_length_ms
        self._wavelet_factory = WaveletFactory()

    # ------------------------------------------------------------------
    # Time-depth relationship
    # ------------------------------------------------------------------

    def build_td_from_sonic(
        self,
        depth_m: np.ndarray,
        dt_us_ft: np.ndarray,
        *,
        kb_elevation_m: float = 0.0,
        replacement_velocity_ms: float = 2000.0,
    ) -> TimeDepthtable:
        """
        Build a time-depth table by integrating the sonic log.

        T(d) = ∫ (dt / Vp) dd  from surface to depth d.

        The interval from surface to first log sample uses a replacement
        velocity (typically seismic refraction velocity).

        Args:
            depth_m:         Depth array (m, increasing).
            dt_us_ft:        Compressional slowness (µs/ft).
            kb_elevation_m:  Kelly Bushing elevation (m) for datum correction.
            replacement_velocity_ms: Velocity above first log sample (m/s).
        """
        depth_m = np.asarray(depth_m, dtype=float)
        dt_us_ft = np.asarray(dt_us_ft, dtype=float)

        # Convert DT from µs/ft to s/m
        dt_s_m = dt_us_ft * (1e-6 / 0.3048)

        # Fill NaN with nearest valid value
        valid = ~np.isnan(dt_s_m)
        if not valid.any():
            # Pure constant velocity fallback
            owt_ms = depth_m / replacement_velocity_ms * 1000.0
            return TimeDepthtable(depth_m=depth_m, owt_ms=owt_ms)

        dt_filled = dt_s_m.copy()
        dt_filled[~valid] = np.interp(
            np.where(~valid)[0],
            np.where(valid)[0],
            dt_s_m[valid],
        )

        # OWT from surface (KB) to first log sample using replacement velocity
        first_depth = float(depth_m[0])
        owt_to_first_ms = (first_depth + kb_elevation_m) / replacement_velocity_ms * 1000.0

        # Integrate sonic below first log sample
        delta_depth = np.diff(depth_m, prepend=depth_m[0])
        incremental_owt_ms = dt_filled * delta_depth * 1000.0  # convert to ms
        cumulative_owt_ms = np.cumsum(incremental_owt_ms) + owt_to_first_ms

        logger.debug(
            "td_table_built",
            first_owt_ms=round(owt_to_first_ms, 1),
            last_owt_ms=round(float(cumulative_owt_ms[-1]), 1),
            depth_range=f"{depth_m[0]:.0f}–{depth_m[-1]:.0f}m",
        )

        return TimeDepthtable(depth_m=depth_m, owt_ms=cumulative_owt_ms)

    def build_td_from_checkshot(
        self,
        checkshot_depths_m: np.ndarray,
        checkshot_owt_ms: np.ndarray,
    ) -> TimeDepthtable:
        """
        Build a time-depth table from checkshot / VSP survey data.

        Checkshot-derived T-D relationships are preferred over sonic integration
        because they account for cycle-skipping, drift, and borehole effects.

        Args:
            checkshot_depths_m: Measured depth at each checkshot level (m).
            checkshot_owt_ms:   One-way time at each checkshot level (ms).
        """
        depths = np.asarray(checkshot_depths_m, dtype=float)
        owts = np.asarray(checkshot_owt_ms, dtype=float)
        sort_idx = np.argsort(depths)
        return TimeDepthtable(
            depth_m=depths[sort_idx],
            owt_ms=owts[sort_idx],
        )

    # ------------------------------------------------------------------
    # Acoustic impedance and reflection coefficients
    # ------------------------------------------------------------------

    def compute_acoustic_impedance(
        self,
        depth_m: np.ndarray,
        dt_us_ft: np.ndarray,
        rhob_gcc: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute P-wave acoustic impedance: AI = Vp × RHOB.

        Args:
            depth_m:    Depth array (m).
            dt_us_ft:   P-wave slowness (µs/ft).
            rhob_gcc:   Bulk density (g/cc).

        Returns:
            Tuple of (depth_m, AI) where AI is in (m/s)×(g/cc) = 10³ Rayls.
        """
        dt_safe = np.where(np.isnan(dt_us_ft) | (dt_us_ft <= 0), np.nanmedian(dt_us_ft[dt_us_ft > 0]), dt_us_ft)
        rhob_safe = np.where(np.isnan(rhob_gcc) | (rhob_gcc <= 0), np.nanmedian(rhob_gcc[rhob_gcc > 0]), rhob_gcc)

        # Convert µs/ft → m/s:  Vp(m/s) = 304800 / DT(µs/ft)
        vp_m_s = 304800.0 / dt_safe
        ai = vp_m_s * rhob_safe * 1000.0  # g/cc × m/s = 1000 Rayls

        return np.asarray(depth_m, dtype=float), ai.astype(np.float64)

    def compute_rc_series(self, ai: np.ndarray) -> np.ndarray:
        """
        Compute P-wave reflection coefficient series from acoustic impedance.

        RC(i) = (AI(i+1) - AI(i)) / (AI(i+1) + AI(i))

        Bandlimited earth model: returns RC at layer boundaries.
        """
        ai = np.asarray(ai, dtype=np.float64)
        ai_next = ai[1:]
        ai_curr = ai[:-1]
        denom = ai_next + ai_curr
        rc = np.where(denom > 1.0, (ai_next - ai_curr) / denom, 0.0)
        # Pad to original length
        rc = np.append(rc, 0.0)
        return rc.astype(np.float32)

    # ------------------------------------------------------------------
    # Synthetic seismogram generation
    # ------------------------------------------------------------------

    def generate_synthetic(
        self,
        depth_m: np.ndarray,
        dt_us_ft: np.ndarray,
        rhob_gcc: np.ndarray,
        *,
        well_name: str = "Well",
        wavelet_freq_hz: float = 35.0,
        wavelet_type: str = "ricker",
        wavelet_phase_deg: float = 0.0,
        td_table: TimeDepthtable | None = None,
        formation_tops: dict[str, float] | None = None,
        checkshot_depths: np.ndarray | None = None,
        checkshot_owts: np.ndarray | None = None,
    ) -> SyntheticSeismogram:
        """
        Generate a synthetic seismogram from well-log data.

        Full workflow:
          1. Compute AI(depth)
          2. Compute RC(depth)
          3. Build T-D relationship
          4. Convert RC to time domain
          5. Convolve with wavelet → synthetic

        Args:
            depth_m:           Depth array from LAS (m).
            dt_us_ft:          DT slowness from LAS (µs/ft).
            rhob_gcc:          RHOB density from LAS (g/cc).
            well_name:         Well identifier for labelling.
            wavelet_freq_hz:   Dominant frequency of Ricker wavelet (Hz).
            wavelet_type:      ``"ricker"`` or ``"ormsby"``.
            wavelet_phase_deg: Phase rotation (0 = zero-phase).
            td_table:          Pre-built T-D table (uses sonic if None).
            formation_tops:    Dict of {formation_name: depth_m} for display.
            checkshot_depths:  Checkshot depths (preferred over sonic).
            checkshot_owts:    Checkshot OWTs in ms.

        Returns:
            A fully populated ``SyntheticSeismogram``.
        """
        depth_m = np.asarray(depth_m, dtype=float)

        # Build T-D table
        if checkshot_depths is not None and checkshot_owts is not None:
            td = self.build_td_from_checkshot(checkshot_depths, checkshot_owts)
        elif td_table is not None:
            td = td_table
        else:
            td = self.build_td_from_sonic(depth_m, dt_us_ft)

        # AI and RC in depth
        _, ai_depth = self.compute_acoustic_impedance(depth_m, dt_us_ft, rhob_gcc)
        rc_depth = self.compute_rc_series(ai_depth)

        # Time axis
        t_axis = np.arange(0.0, self.record_length_ms + self.si_ms, self.si_ms)
        n_time = len(t_axis)

        # Convert depth RC to time-domain RC by splatting into time bins
        twt_depth = td.depth_to_twt(depth_m)
        rc_time = np.zeros(n_time, dtype=np.float32)

        for i, (twt, rc) in enumerate(zip(twt_depth, rc_depth)):
            if not np.isnan(twt) and 0 <= twt < self.record_length_ms:
                idx = int(np.round(twt / self.si_ms))
                if 0 <= idx < n_time:
                    rc_time[idx] += float(rc)

        # Build wavelet
        if wavelet_type == "ormsby":
            wavelet = WaveletFactory.ormsby(
                5.0, 10.0, wavelet_freq_hz, wavelet_freq_hz * 1.5,
                sample_interval_ms=self.si_ms,
            )
        else:
            wavelet = WaveletFactory.ricker(
                wavelet_freq_hz,
                sample_interval_ms=self.si_ms,
                phase_deg=wavelet_phase_deg,
            )

        # Convolve RC with wavelet
        synthetic = np.convolve(rc_time, wavelet.data, mode="full")[:n_time].astype(np.float32)

        # AI resampled to time for display
        ai_time_fn = interp1d(
            twt_depth, ai_depth,
            kind="linear", bounds_error=False,
            fill_value=(ai_depth[0], ai_depth[-1]),
        )
        ai_time = ai_time_fn(t_axis).astype(np.float32)

        # Convert formation tops to TWT
        tops_twt: dict[str, float] = {}
        if formation_tops:
            for fname, fdepth in formation_tops.items():
                twt = float(td.depth_to_twt(fdepth))
                if not np.isnan(twt):
                    tops_twt[fname] = round(twt, 1)

        logger.info(
            "synthetic_generated",
            well=well_name,
            wavelet=wavelet.name,
            record_length_ms=self.record_length_ms,
        )

        return SyntheticSeismogram(
            well_name=well_name,
            twt_axis_ms=t_axis,
            rc_series=rc_time,
            synthetic=synthetic,
            ai_depth=ai_depth.astype(np.float32),
            ai_time=ai_time,
            depth_axis_m=depth_m,
            wavelet=wavelet,
            td_table=td,
            formation_tops_twt=tops_twt,
        )

    # ------------------------------------------------------------------
    # Cross-correlation tie
    # ------------------------------------------------------------------

    def cross_correlate_tie(
        self,
        synthetic: SyntheticSeismogram,
        real_trace: np.ndarray,
        *,
        search_window_ms: float = 100.0,
    ) -> WellTieResult:
        """
        Cross-correlate the synthetic against the real seismic trace to
        find the optimal time shift for the well tie.

        Args:
            synthetic:         ``SyntheticSeismogram`` from ``generate_synthetic()``.
            real_trace:        Real seismic trace at the well location (n_samples,).
            search_window_ms:  Search window ±ms for the optimal shift.

        Returns:
            A ``WellTieResult`` with shift, correlation, and quality assessment.
        """
        n = min(len(synthetic.synthetic), len(real_trace))
        syn = synthetic.synthetic[:n].astype(np.float64)
        real = real_trace[:n].astype(np.float64)

        # Normalise
        syn = syn / (np.std(syn) + 1e-12)
        real = real / (np.std(real) + 1e-12)

        # Full cross-correlation
        xcorr = correlate(real, syn, mode="full")
        lags = correlation_lags(len(real), len(syn), mode="full")
        lags_ms = lags * self.si_ms

        # Restrict to search window
        win_mask = np.abs(lags_ms) <= search_window_ms
        lags_win = lags_ms[win_mask]
        xcorr_win = xcorr[win_mask]

        norm = float(np.sqrt(np.sum(real ** 2) * np.sum(syn ** 2))) + 1e-12
        xcorr_norm = xcorr_win / norm

        best_idx = int(np.argmax(xcorr_norm))
        best_shift_ms = float(lags_win[best_idx])
        best_corr = float(xcorr_norm[best_idx])

        # Apply shift to synthetic
        shift_samples = int(np.round(best_shift_ms / self.si_ms))
        shifted = np.roll(synthetic.synthetic, shift_samples)
        if shift_samples > 0:
            shifted[:shift_samples] = 0
        elif shift_samples < 0:
            shifted[shift_samples:] = 0

        quality = "GOOD" if best_corr >= 0.6 else "FAIR" if best_corr >= 0.4 else "POOR"

        logger.info(
            "well_tie_cross_correlation",
            well=synthetic.well_name,
            shift_ms=round(best_shift_ms, 1),
            correlation=round(best_corr, 4),
            quality=quality,
        )

        return WellTieResult(
            well_name=synthetic.well_name,
            optimal_shift_ms=best_shift_ms,
            correlation=best_corr,
            lag_array_ms=lags_win,
            xcorr_array=xcorr_norm,
            shifted_synthetic=shifted[:n].astype(np.float32),
            real_trace=real_trace[:n].astype(np.float32),
            time_axis_ms=synthetic.twt_axis_ms[:n],
            quality=quality,
        )
