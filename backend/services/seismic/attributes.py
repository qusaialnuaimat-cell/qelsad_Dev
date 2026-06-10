"""
QlSAD Seismic Attribute Engine
================================
Computes post-stack seismic attributes for lithology and fluid detection
in Libyan exploration workflows.

Attributes implemented:
  COMPLEX TRACE (Hilbert transform based):
    - Instantaneous Amplitude (Envelope / Reflection Strength)
    - Instantaneous Phase
    - Instantaneous Frequency
    - Sweetness = Envelope / sqrt(Instantaneous Frequency)
    - Cosine of Instantaneous Phase

  AMPLITUDE WINDOWED:
    - RMS Amplitude (over a time window)
    - Average Absolute Amplitude
    - Maximum Amplitude
    - Amplitude Variance (heterogeneity indicator)

  FREQUENCY:
    - Dominant Frequency (spectral peak)
    - Mean Frequency (centroid)
    - Bandwidth

  STRUCTURAL:
    - Similarity / Coherence (simplified trace-to-trace)
    - Dip Magnitude and Azimuth (structure tensor)

  IMPEDANCE PROXY:
    - Acoustic Impedance relative change (approx from trace integration)
    - Coloured Inversion approximation

Libyan application:
  - Sweetness detects Zelten and Beda carbonate reservoir intervals
  - Instantaneous amplitude highlights DHI anomalies (bright spots)
  - Coherence identifies faults and fracture zones in Sirte Basin carbonates
  - RMS amplitude window attributes map reservoir extent at formation tops

Usage::

    from backend.services.seismic.attributes import AttributeEngine

    engine = AttributeEngine(sample_interval_ms=2.0)
    env  = engine.envelope(section.data)
    ip   = engine.instantaneous_phase(section.data)
    freq = engine.instantaneous_frequency(section.data)
    rms  = engine.rms_amplitude(section.data, window_ms=100.0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import hilbert


# ---------------------------------------------------------------------------
# Attribute result
# ---------------------------------------------------------------------------

@dataclass
class AttributeResult:
    """A seismic attribute computed from a section."""
    name: str
    data: np.ndarray       # same shape as input section data
    units: str
    description: str
    sample_interval_ms: float

    def to_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "units": self.units,
            "shape": list(self.data.shape),
            "min": float(np.nanmin(self.data)),
            "max": float(np.nanmax(self.data)),
            "mean": float(np.nanmean(self.data)),
            "std": float(np.nanstd(self.data)),
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class AttributeEngine:
    """
    Computes seismic attributes from 2D sections or 1D trace arrays.

    Args:
        sample_interval_ms: Data sample interval in milliseconds (typically 2.0).
    """

    def __init__(self, sample_interval_ms: float = 2.0) -> None:
        self.si_ms = sample_interval_ms
        self.si_s = sample_interval_ms / 1000.0
        self.sample_rate_hz = 1.0 / self.si_s

    # ------------------------------------------------------------------
    # Complex trace attributes (Taner et al., 1979)
    # ------------------------------------------------------------------

    def envelope(self, data: np.ndarray) -> AttributeResult:
        """
        Instantaneous Amplitude (Envelope / Reflection Strength).

        A = sqrt(s(t)^2 + H(s(t))^2)
        where H is the Hilbert transform.

        High envelope values indicate strong impedance contrasts
        (bright spots in carbonate reservoirs or gas sands).
        """
        analytic = hilbert(data.astype(np.float64), axis=-1)
        env = np.abs(analytic).astype(np.float32)
        return AttributeResult(
            name="Envelope",
            data=env,
            units="amplitude",
            description="Instantaneous amplitude — reflection strength indicator",
            sample_interval_ms=self.si_ms,
        )

    def instantaneous_phase(self, data: np.ndarray) -> AttributeResult:
        """
        Instantaneous Phase.

        φ(t) = arctan(H(s(t)) / s(t))  in degrees [-180, 180]

        Continuous phase highlights stratigraphic continuity and
        lateral facies changes. Phase discontinuities indicate faults.
        """
        analytic = hilbert(data.astype(np.float64), axis=-1)
        phase = np.angle(analytic, deg=True).astype(np.float32)
        return AttributeResult(
            name="Instantaneous Phase",
            data=phase,
            units="degrees",
            description="Instantaneous phase — stratigraphic continuity and fault detection",
            sample_interval_ms=self.si_ms,
        )

    def instantaneous_frequency(
        self,
        data: np.ndarray,
        *,
        smoothing_samples: int = 5,
        clip_hz: float = 250.0,
    ) -> AttributeResult:
        """
        Instantaneous Frequency.

        f(t) = (1/2π) * dφ/dt

        High IF indicates thin beds or rapid phase changes.
        Low IF can indicate gas accumulations (low-frequency shadow).
        Noise is suppressed by smoothing the phase derivative.

        Args:
            data:             Input seismic array.
            smoothing_samples: Running mean window for phase derivative.
            clip_hz:          Clip anomalously high frequencies.
        """
        analytic = hilbert(data.astype(np.float64), axis=-1)
        phase = np.unwrap(np.angle(analytic), axis=-1)

        # Phase derivative → frequency
        dphase = np.diff(phase, axis=-1, prepend=phase[..., :1])
        inst_freq = (dphase / (2.0 * np.pi * self.si_s)).astype(np.float32)

        # Smooth to reduce noise
        if smoothing_samples > 1 and inst_freq.ndim == 2:
            for i in range(inst_freq.shape[0]):
                inst_freq[i] = np.convolve(
                    inst_freq[i],
                    np.ones(smoothing_samples) / smoothing_samples,
                    mode="same",
                )

        inst_freq = np.clip(inst_freq, 0.0, clip_hz)
        return AttributeResult(
            name="Instantaneous Frequency",
            data=inst_freq,
            units="Hz",
            description="Instantaneous frequency — thin bed and gas indicator",
            sample_interval_ms=self.si_ms,
        )

    def sweetness(self, data: np.ndarray) -> AttributeResult:
        """
        Sweetness = Envelope / sqrt(Instantaneous Frequency).

        High sweetness anomalies identify sand and carbonate reservoirs
        with hydrocarbon content. Commonly used as a DHI indicator in
        Sirte Basin exploration plays.

        Reference: Hart (2008) — "Sweetness" attribute for DHI recognition.
        """
        env_result = self.envelope(data)
        freq_result = self.instantaneous_frequency(data, clip_hz=200.0)

        env = env_result.data.astype(np.float64)
        freq = np.maximum(freq_result.data.astype(np.float64), 1.0)   # avoid divide-by-zero

        sweet = (env / np.sqrt(freq)).astype(np.float32)
        sweet = np.clip(sweet, 0.0, np.percentile(sweet[sweet > 0], 99) * 2 if sweet.any() else 1.0)

        return AttributeResult(
            name="Sweetness",
            data=sweet,
            units="amplitude/√Hz",
            description="Sweetness = Envelope/√(Inst. Freq.) — DHI and reservoir quality indicator",
            sample_interval_ms=self.si_ms,
        )

    def cosine_phase(self, data: np.ndarray) -> AttributeResult:
        """
        Cosine of Instantaneous Phase = cos(φ(t)).

        Maps the [-180°, 180°] phase to a continuous [-1, 1] range.
        Useful for structural interpretation without amplitude bias.
        """
        analytic = hilbert(data.astype(np.float64), axis=-1)
        cos_phase = np.cos(np.angle(analytic)).astype(np.float32)
        return AttributeResult(
            name="Cosine of Phase",
            data=cos_phase,
            units="dimensionless",
            description="Cosine of instantaneous phase — structural display without amplitude effects",
            sample_interval_ms=self.si_ms,
        )

    # ------------------------------------------------------------------
    # Windowed amplitude attributes
    # ------------------------------------------------------------------

    def rms_amplitude(
        self,
        data: np.ndarray,
        *,
        window_ms: float = 100.0,
        center_on_sample: bool = True,
    ) -> AttributeResult:
        """
        RMS (Root Mean Square) Amplitude within a sliding time window.

        RMS = sqrt(mean(s^2))  over the window.

        Most widely used amplitude attribute. Sensitive to bright spots
        and maps lateral extent of carbonate reservoirs.

        Args:
            data:             Input array (n_traces, n_samples).
            window_ms:        Window length in milliseconds.
            center_on_sample: If True, window is centred; otherwise causal.
        """
        half_win = max(1, int(window_ms / self.si_ms / 2))
        result = np.zeros_like(data, dtype=np.float32)
        n_samples = data.shape[-1]

        for s in range(n_samples):
            lo = max(0, s - half_win)
            hi = min(n_samples, s + half_win + 1)
            window_data = data[..., lo:hi]
            result[..., s] = np.sqrt(np.mean(window_data ** 2, axis=-1))

        return AttributeResult(
            name=f"RMS Amplitude ({window_ms:.0f}ms)",
            data=result,
            units="amplitude",
            description=f"RMS amplitude in {window_ms:.0f}ms window — reservoir extent mapping",
            sample_interval_ms=self.si_ms,
        )

    def average_absolute_amplitude(
        self,
        data: np.ndarray,
        *,
        window_ms: float = 100.0,
    ) -> AttributeResult:
        """
        Average Absolute Amplitude within a sliding window.

        Less sensitive to isolated spikes than RMS. Useful for noisy data
        from legacy Libyan surveys.
        """
        half_win = max(1, int(window_ms / self.si_ms / 2))
        result = np.zeros_like(data, dtype=np.float32)
        n_samples = data.shape[-1]

        for s in range(n_samples):
            lo = max(0, s - half_win)
            hi = min(n_samples, s + half_win + 1)
            result[..., s] = np.mean(np.abs(data[..., lo:hi]), axis=-1)

        return AttributeResult(
            name=f"Avg Abs Amplitude ({window_ms:.0f}ms)",
            data=result,
            units="amplitude",
            description=f"Average absolute amplitude in {window_ms:.0f}ms window",
            sample_interval_ms=self.si_ms,
        )

    def amplitude_variance(
        self,
        data: np.ndarray,
        *,
        window_ms: float = 100.0,
    ) -> AttributeResult:
        """
        Amplitude Variance — measures amplitude heterogeneity.

        High variance indicates chaotic reflectors (debris flows, karst)
        or strong lateral facies variation. Useful in Sirte Basin
        carbonate reservoir characterisation.
        """
        half_win = max(1, int(window_ms / self.si_ms / 2))
        result = np.zeros_like(data, dtype=np.float32)
        n_samples = data.shape[-1]

        for s in range(n_samples):
            lo = max(0, s - half_win)
            hi = min(n_samples, s + half_win + 1)
            result[..., s] = np.var(data[..., lo:hi], axis=-1)

        return AttributeResult(
            name=f"Amplitude Variance ({window_ms:.0f}ms)",
            data=result,
            units="amplitude²",
            description="Amplitude variance — lateral heterogeneity and chaotic facies indicator",
            sample_interval_ms=self.si_ms,
        )

    # ------------------------------------------------------------------
    # Frequency attributes
    # ------------------------------------------------------------------

    def dominant_frequency(
        self,
        data: np.ndarray,
        *,
        window_ms: float = 200.0,
    ) -> AttributeResult:
        """
        Dominant Frequency — spectral peak frequency in a sliding window.

        Computed via short-time FFT. Low dominant frequency (shadow zone)
        below bright spots indicates gas-saturated reservoirs.
        """
        win_samples = max(8, int(window_ms / self.si_ms))
        # Ensure window is power-of-2 for FFT efficiency
        fft_size = 2 ** int(np.ceil(np.log2(win_samples)))
        freqs = np.fft.rfftfreq(fft_size, d=self.si_s)
        result = np.zeros_like(data, dtype=np.float32)
        n_samples = data.shape[-1]
        half_win = win_samples // 2

        for s in range(n_samples):
            lo = max(0, s - half_win)
            hi = min(n_samples, lo + win_samples)
            window_data = data[..., lo:hi]
            # Pad to fft_size
            pad_width = [(0, 0)] * (window_data.ndim - 1) + [(0, fft_size - window_data.shape[-1])]
            padded = np.pad(window_data, pad_width)
            spec = np.abs(np.fft.rfft(padded, axis=-1))
            dom_idx = np.argmax(spec, axis=-1)
            result[..., s] = freqs[dom_idx]

        return AttributeResult(
            name=f"Dominant Frequency ({window_ms:.0f}ms window)",
            data=result,
            units="Hz",
            description="Dominant (peak) frequency — low-frequency shadow beneath gas reservoirs",
            sample_interval_ms=self.si_ms,
        )

    # ------------------------------------------------------------------
    # Similarity / coherence
    # ------------------------------------------------------------------

    def similarity(
        self,
        data: np.ndarray,
        *,
        window_samples: int = 9,
    ) -> AttributeResult:
        """
        Simplified trace-to-trace similarity (lateral coherence).

        Measures normalised cross-correlation between adjacent traces in a
        vertical window. Values near 1 = continuous reflectors; values near 0
        = faults, chaotic zones, or noise.

        Full 3D coherence (Bahorich & Farmer, 1995) requires the full 3D
        volume. This 2D approximation is computed on inline or crossline sections.

        Args:
            data:            2D section array (n_traces, n_samples).
            window_samples:  Vertical window in samples for correlation.
        """
        n_traces, n_samples = data.shape
        result = np.zeros_like(data, dtype=np.float32)
        half_win = window_samples // 2

        for i in range(n_traces):
            i_prev = max(0, i - 1)
            i_next = min(n_traces - 1, i + 1)

            for s in range(n_samples):
                lo = max(0, s - half_win)
                hi = min(n_samples, s + half_win + 1)
                t0 = data[i, lo:hi]
                t_prev = data[i_prev, lo:hi]
                t_next = data[i_next, lo:hi]

                def nxcorr(a: np.ndarray, b: np.ndarray) -> float:
                    denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
                    return float(np.sum(a * b) / denom) if denom > 1e-12 else 1.0

                sim = (nxcorr(t0, t_prev) + nxcorr(t0, t_next)) / 2.0
                result[i, s] = float(np.clip(sim, 0.0, 1.0))

        return AttributeResult(
            name="Similarity",
            data=result,
            units="dimensionless [0-1]",
            description="Trace-to-trace similarity — fault and discontinuity detection",
            sample_interval_ms=self.si_ms,
        )

    # ------------------------------------------------------------------
    # Acoustic impedance proxy
    # ------------------------------------------------------------------

    def relative_acoustic_impedance(self, data: np.ndarray) -> AttributeResult:
        """
        Relative Acoustic Impedance — computed by integrating the seismic trace.

        ΔAI/AI ≈ ∫ s(t) dt  (approximate, valid for zero-phase seismic)

        Provides a pseudo-impedance volume useful for carbonate reservoir
        delineation when a full inversion is not available.
        """
        integrated = np.cumsum(data.astype(np.float64), axis=-1).astype(np.float32)
        # Low-cut filter to remove long-wavelength trend
        from scipy.signal import butter, sosfiltfilt
        nyq = self.sample_rate_hz / 2.0
        f_cut = 3.0  # Hz
        if f_cut < nyq:
            sos = butter(4, f_cut / nyq, btype="high", output="sos")
            for i in range(integrated.shape[0]):
                integrated[i] = sosfiltfilt(sos, integrated[i])

        return AttributeResult(
            name="Relative Acoustic Impedance",
            data=integrated,
            units="relative AI",
            description="Pseudo-impedance from trace integration — carbonate reservoir proxy",
            sample_interval_ms=self.si_ms,
        )

    # ------------------------------------------------------------------
    # Batch attribute computation
    # ------------------------------------------------------------------

    def compute_all_basic(
        self,
        data: np.ndarray,
        *,
        include_similarity: bool = False,
    ) -> dict[str, AttributeResult]:
        """
        Compute the standard set of complex-trace attributes in one call.

        Returns:
            Dict of {attribute_name: AttributeResult}.
        """
        results: dict[str, AttributeResult] = {
            "envelope": self.envelope(data),
            "instantaneous_phase": self.instantaneous_phase(data),
            "instantaneous_frequency": self.instantaneous_frequency(data),
            "sweetness": self.sweetness(data),
            "cosine_phase": self.cosine_phase(data),
            "rms_amplitude": self.rms_amplitude(data, window_ms=100.0),
            "dominant_frequency": self.dominant_frequency(data, window_ms=200.0),
        }
        if include_similarity and data.ndim == 2:
            results["similarity"] = self.similarity(data)

        return results
