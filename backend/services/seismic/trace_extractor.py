"""
QlSAD Seismic Trace Extractor
================================
Extracts and conditions seismic traces for visualisation and analysis.

Extraction modes:
  - Single inline (constant inline number)
  - Single crossline (constant crossline number)
  - Arbitrary line (user-defined CDP path through 3D volume)
  - Time / depth slice (constant time or depth)
  - Wiggle trace (individual trace for well-tie display)
  - Sub-volume (inline + crossline + time range cropping)

Conditioning (all optional):
  - AGC (Automatic Gain Control) — balances amplitude along traces
  - Bandpass filter (Butterworth zero-phase, frequency defined in Hz)
  - Trace normalisation (RMS or peak amplitude)
  - Mute (zero above mute time)
  - Polarity reversal

Libyan seismic context:
  Sirte Basin 3D surveys typically have:
    - 2 ms sample interval
    - 4000 ms record length (0–4 s TWT)
    - Inline spacing 12.5–25 m, crossline spacing 12.5–25 m
    - Phase: zero-phase Ricker after processing

Usage::

    from backend.services.seismic.trace_extractor import TraceExtractor

    extractor = TraceExtractor(dataset)

    # Extract inline 1050
    section = extractor.extract_inline(1050)
    print(section.data.shape)   # (n_crosslines, n_samples)

    # Extract time slice at 2200 ms
    tslice = extractor.extract_time_slice(2200.0)
    print(tslice.data.shape)    # (n_il, n_xl)

    # AGC + bandpass
    agc_section = extractor.apply_agc(section, window_ms=250.0)
    bp_section  = extractor.apply_bandpass(agc_section, f1=5, f2=10, f3=80, f4=100)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

from backend.core.exceptions import SeismicParseError
from backend.core.logging import get_logger
from backend.services.seismic.parser import SeismicDataset

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class SeismicSection:
    """
    A 2D seismic section (inline, crossline, or arbitrary line).

    ``data`` is (n_traces, n_samples) float32 with traces as rows.
    """
    section_type: str              # INLINE | CROSSLINE | ARBITRARY | TIME_SLICE
    line_number: int | float | None
    data: np.ndarray               # (n_traces, n_samples) or (n_il, n_xl) for time slice
    trace_labels: np.ndarray       # crossline or inline numbers for axis labelling
    time_axis_ms: np.ndarray       # time samples in milliseconds
    x_coords: np.ndarray | None = None
    y_coords: np.ndarray | None = None
    conditioned: list[str] = field(default_factory=list)   # applied operations

    @property
    def n_traces(self) -> int:
        return self.data.shape[0]

    @property
    def n_samples(self) -> int:
        return self.data.shape[1] if self.data.ndim == 2 else 0

    @property
    def amplitude_range(self) -> tuple[float, float]:
        return float(np.nanmin(self.data)), float(np.nanmax(self.data))

    @property
    def rms_amplitude(self) -> float:
        return float(np.sqrt(np.nanmean(self.data ** 2)))

    def to_summary(self) -> dict[str, Any]:
        return {
            "section_type": self.section_type,
            "line_number": self.line_number,
            "n_traces": self.n_traces,
            "n_samples": self.n_samples,
            "time_range_ms": [
                float(self.time_axis_ms[0]),
                float(self.time_axis_ms[-1]),
            ] if len(self.time_axis_ms) > 0 else [0.0, 0.0],
            "amplitude_range": list(self.amplitude_range),
            "rms_amplitude": round(self.rms_amplitude, 6),
            "conditioned": self.conditioned,
        }


@dataclass
class WiggleTrace:
    """A single seismic trace for well-tie display."""
    trace_index: int
    inline: int
    crossline: int
    data: np.ndarray        # (n_samples,) float32
    time_axis_ms: np.ndarray
    x: float = 0.0
    y: float = 0.0


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class TraceExtractor:
    """
    Extracts and conditions seismic traces from a ``SeismicDataset``.

    Args:
        dataset: A parsed ``SeismicDataset`` with data loaded.
    """

    def __init__(self, dataset: SeismicDataset) -> None:
        if dataset.data is None:
            raise SeismicParseError(
                dataset.filename,
                "SeismicDataset has no loaded trace data. "
                "Parse with load_data=True before using TraceExtractor.",
            )
        self._ds = dataset

    # ------------------------------------------------------------------
    # Inline extraction
    # ------------------------------------------------------------------

    def extract_inline(self, inline_number: int) -> SeismicSection:
        """
        Extract all traces belonging to a single inline.

        Args:
            inline_number: The inline number to extract.

        Returns:
            A ``SeismicSection`` with shape (n_crosslines, n_samples).

        Raises:
            SeismicParseError: if the inline is not present in the dataset.
        """
        if self._ds.inline_numbers is None:
            raise SeismicParseError(self._ds.filename, "Inline header array not available.")

        mask = self._ds.inline_numbers == inline_number
        if not mask.any():
            raise SeismicParseError(
                self._ds.filename,
                f"Inline {inline_number} not found. "
                f"Available range: {self._ds.geometry.inline_min}–{self._ds.geometry.inline_max}",
            )

        traces = self._ds.data[mask]
        xl_labels = self._ds.crossline_numbers[mask] if self._ds.crossline_numbers is not None else np.arange(traces.shape[0])
        sort_idx = np.argsort(xl_labels)
        traces = traces[sort_idx]
        xl_labels = xl_labels[sort_idx]

        x = self._ds.cdp_x[mask][sort_idx] if self._ds.cdp_x is not None else None
        y = self._ds.cdp_y[mask][sort_idx] if self._ds.cdp_y is not None else None

        logger.debug("inline_extracted", inline=inline_number, traces=len(traces))
        return SeismicSection(
            section_type="INLINE",
            line_number=inline_number,
            data=traces.astype(np.float32),
            trace_labels=xl_labels,
            time_axis_ms=self._ds.time_axis_ms,
            x_coords=x,
            y_coords=y,
        )

    # ------------------------------------------------------------------
    # Crossline extraction
    # ------------------------------------------------------------------

    def extract_crossline(self, crossline_number: int) -> SeismicSection:
        """
        Extract all traces belonging to a single crossline.

        Args:
            crossline_number: The crossline number to extract.

        Returns:
            A ``SeismicSection`` with shape (n_inlines, n_samples).
        """
        if self._ds.crossline_numbers is None:
            raise SeismicParseError(self._ds.filename, "Crossline header array not available.")

        mask = self._ds.crossline_numbers == crossline_number
        if not mask.any():
            raise SeismicParseError(
                self._ds.filename,
                f"Crossline {crossline_number} not found. "
                f"Available range: {self._ds.geometry.crossline_min}–{self._ds.geometry.crossline_max}",
            )

        traces = self._ds.data[mask]
        il_labels = self._ds.inline_numbers[mask] if self._ds.inline_numbers is not None else np.arange(traces.shape[0])
        sort_idx = np.argsort(il_labels)
        traces = traces[sort_idx]
        il_labels = il_labels[sort_idx]

        x = self._ds.cdp_x[mask][sort_idx] if self._ds.cdp_x is not None else None
        y = self._ds.cdp_y[mask][sort_idx] if self._ds.cdp_y is not None else None

        logger.debug("crossline_extracted", crossline=crossline_number, traces=len(traces))
        return SeismicSection(
            section_type="CROSSLINE",
            line_number=crossline_number,
            data=traces.astype(np.float32),
            trace_labels=il_labels,
            time_axis_ms=self._ds.time_axis_ms,
            x_coords=x,
            y_coords=y,
        )

    # ------------------------------------------------------------------
    # Time / depth slice
    # ------------------------------------------------------------------

    def extract_time_slice(self, time_ms: float) -> SeismicSection:
        """
        Extract a horizontal time slice at a given two-way time.

        The nearest sample is used (no interpolation between samples).

        Args:
            time_ms: Two-way time in milliseconds.

        Returns:
            A ``SeismicSection`` where ``data`` is a 2D amplitude map
            shaped (n_inlines, n_crosslines). Gaps are filled with NaN.
        """
        time_axis = self._ds.time_axis_ms
        sample_idx = int(np.argmin(np.abs(time_axis - time_ms)))
        actual_time = float(time_axis[sample_idx])

        g = self._ds.geometry
        if g.survey_type != "3D":
            raise SeismicParseError(
                self._ds.filename, "Time slices are only available for 3D surveys."
            )

        il_arr = self._ds.inline_numbers
        xl_arr = self._ds.crossline_numbers
        if il_arr is None or xl_arr is None:
            raise SeismicParseError(self._ds.filename, "Inline/crossline arrays not available.")

        unique_il = np.arange(g.inline_min, g.inline_max + 1)
        unique_xl = np.arange(g.crossline_min, g.crossline_max + 1)
        il_map = {v: i for i, v in enumerate(unique_il)}
        xl_map = {v: i for i, v in enumerate(unique_xl)}

        slice_data = np.full((len(unique_il), len(unique_xl)), np.nan, dtype=np.float32)

        for i in range(len(il_arr)):
            il_i = int(il_arr[i])
            xl_i = int(xl_arr[i])
            if il_i in il_map and xl_i in xl_map:
                slice_data[il_map[il_i], xl_map[xl_i]] = self._ds.data[i, sample_idx]

        logger.debug("time_slice_extracted", time_ms=time_ms, actual_ms=actual_time)
        return SeismicSection(
            section_type="TIME_SLICE",
            line_number=actual_time,
            data=slice_data,
            trace_labels=unique_xl,
            time_axis_ms=np.array([actual_time]),
        )

    # ------------------------------------------------------------------
    # Sub-volume extraction
    # ------------------------------------------------------------------

    def extract_subvolume(
        self,
        *,
        il_min: int | None = None,
        il_max: int | None = None,
        xl_min: int | None = None,
        xl_max: int | None = None,
        t_min_ms: float | None = None,
        t_max_ms: float | None = None,
    ) -> SeismicDataset:
        """
        Extract a spatial and temporal sub-volume from the dataset.

        All bounds are inclusive. Returns a new ``SeismicDataset`` containing
        only the traces and samples within the specified ranges.
        """
        from backend.services.seismic.parser import SeismicDataset as SD, SurveyGeometry

        il_arr = self._ds.inline_numbers
        xl_arr = self._ds.crossline_numbers

        # Trace spatial mask
        trace_mask = np.ones(len(self._ds.data), dtype=bool)
        if il_arr is not None:
            if il_min is not None:
                trace_mask &= il_arr >= il_min
            if il_max is not None:
                trace_mask &= il_arr <= il_max
        if xl_arr is not None:
            if xl_min is not None:
                trace_mask &= xl_arr >= xl_min
            if xl_max is not None:
                trace_mask &= xl_arr <= xl_max

        # Time sample mask
        t_axis = self._ds.time_axis_ms
        t_mask = np.ones(len(t_axis), dtype=bool)
        if t_min_ms is not None:
            t_mask &= t_axis >= t_min_ms
        if t_max_ms is not None:
            t_mask &= t_axis <= t_max_ms

        sub_data = self._ds.data[trace_mask][:, t_mask]

        sub_il = il_arr[trace_mask] if il_arr is not None else None
        sub_xl = xl_arr[trace_mask] if xl_arr is not None else None
        sub_x = self._ds.cdp_x[trace_mask] if self._ds.cdp_x is not None else None
        sub_y = self._ds.cdp_y[trace_mask] if self._ds.cdp_y is not None else None

        # Rebuild geometry for sub-volume
        new_g = SurveyGeometry(
            survey_type=self._ds.geometry.survey_type,
            inline_min=int(sub_il.min()) if sub_il is not None and len(sub_il) else 0,
            inline_max=int(sub_il.max()) if sub_il is not None and len(sub_il) else 0,
            crossline_min=int(sub_xl.min()) if sub_xl is not None and len(sub_xl) else 0,
            crossline_max=int(sub_xl.max()) if sub_xl is not None and len(sub_xl) else 0,
            total_traces=int(trace_mask.sum()),
            live_traces=int(trace_mask.sum()),
            coordinate_units=self._ds.geometry.coordinate_units,
        )

        new_si = self._ds.sample_interval_ms
        new_n = int(t_mask.sum())

        logger.info(
            "subvolume_extracted",
            input_traces=len(self._ds.data),
            output_traces=int(trace_mask.sum()),
            output_samples=new_n,
        )

        return SD(
            filename=f"subvol_{self._ds.filename}",
            text_header=self._ds.text_header,
            binary_header=self._ds.binary_header,
            geometry=new_g,
            sample_interval_ms=new_si,
            record_length_ms=new_si * new_n,
            sample_count=new_n,
            data_format=self._ds.data_format,
            data=sub_data,
            inline_numbers=sub_il,
            crossline_numbers=sub_xl,
            cdp_x=sub_x,
            cdp_y=sub_y,
            warnings=[f"Sub-volume extracted from {self._ds.filename}"],
        )

    # ------------------------------------------------------------------
    # Single wiggle trace
    # ------------------------------------------------------------------

    def get_trace(self, trace_index: int) -> WiggleTrace:
        """
        Return a single trace by its flat index.

        Args:
            trace_index: 0-based index into the full trace array.
        """
        n = len(self._ds.data)
        if not (0 <= trace_index < n):
            raise SeismicParseError(
                self._ds.filename,
                f"Trace index {trace_index} out of range [0, {n - 1}].",
            )
        il = int(self._ds.inline_numbers[trace_index]) if self._ds.inline_numbers is not None else 0
        xl = int(self._ds.crossline_numbers[trace_index]) if self._ds.crossline_numbers is not None else 0
        x = float(self._ds.cdp_x[trace_index]) if self._ds.cdp_x is not None else 0.0
        y = float(self._ds.cdp_y[trace_index]) if self._ds.cdp_y is not None else 0.0

        return WiggleTrace(
            trace_index=trace_index,
            inline=il,
            crossline=xl,
            data=self._ds.data[trace_index].copy(),
            time_axis_ms=self._ds.time_axis_ms.copy(),
            x=x, y=y,
        )

    def get_nearest_trace(self, x: float, y: float) -> WiggleTrace:
        """
        Return the trace nearest to a given (X, Y) coordinate.

        Args:
            x: CDP X coordinate.
            y: CDP Y coordinate.
        """
        if self._ds.cdp_x is None or self._ds.cdp_y is None:
            raise SeismicParseError(self._ds.filename, "CDP coordinates not available.")
        dist2 = (self._ds.cdp_x - x) ** 2 + (self._ds.cdp_y - y) ** 2
        idx = int(np.argmin(dist2))
        return self.get_trace(idx)

    # ------------------------------------------------------------------
    # Conditioning operations
    # ------------------------------------------------------------------

    def apply_agc(
        self,
        section: SeismicSection,
        *,
        window_ms: float = 250.0,
        agc_type: str = "rms",
    ) -> SeismicSection:
        """
        Apply Automatic Gain Control to a seismic section.

        Normalises amplitude variations along traces using a sliding window
        operator. Essential for visualising shallow vs deep reflectors together.

        Args:
            section:    Input ``SeismicSection``.
            window_ms:  AGC operator half-width in milliseconds.
            agc_type:   ``"rms"`` (root mean square) or ``"mean"`` (mean absolute).

        Returns:
            A new ``SeismicSection`` with AGC applied.
        """
        si_ms = float(self._ds.sample_interval_ms)
        half_win = max(1, int(window_ms / si_ms / 2))
        data = section.data.copy()

        for i in range(data.shape[0]):
            trace = data[i].copy()
            gain = np.ones_like(trace)
            for s in range(len(trace)):
                lo = max(0, s - half_win)
                hi = min(len(trace), s + half_win + 1)
                window = trace[lo:hi]
                if agc_type == "rms":
                    scale = float(np.sqrt(np.mean(window ** 2)))
                else:
                    scale = float(np.mean(np.abs(window)))
                gain[s] = scale if scale > 1e-12 else 1.0
            data[i] = trace / gain

        result = SeismicSection(
            section_type=section.section_type,
            line_number=section.line_number,
            data=data,
            trace_labels=section.trace_labels.copy(),
            time_axis_ms=section.time_axis_ms.copy(),
            x_coords=section.x_coords,
            y_coords=section.y_coords,
            conditioned=section.conditioned + [f"AGC({agc_type},{window_ms}ms)"],
        )
        return result

    def apply_bandpass(
        self,
        section: SeismicSection,
        *,
        f1: float,
        f2: float,
        f3: float,
        f4: float,
        order: int = 4,
    ) -> SeismicSection:
        """
        Apply a trapezoidal bandpass filter to a seismic section.

        Uses zero-phase Butterworth filters applied in series:
          - High-pass at f2 (roll-off from f1)
          - Low-pass at f3 (roll-off from f4)

        Args:
            section:  Input section.
            f1:       Low-cut taper start (Hz) — must be > 0.
            f2:       Low-cut pass frequency (Hz).
            f3:       High-cut pass frequency (Hz).
            f4:       High-cut taper end (Hz).
            order:    Butterworth filter order (4 is standard).

        Returns:
            New ``SeismicSection`` with bandpass applied.
        """
        si_ms = float(self._ds.sample_interval_ms)
        nyquist = 1000.0 / (2.0 * si_ms)
        data = section.data.copy()

        # Low-pass: prevent aliasing at f4
        if f4 < nyquist:
            sos_lp = butter(order, f3 / nyquist, btype="low", output="sos")
            for i in range(data.shape[0]):
                data[i] = sosfiltfilt(sos_lp, data[i]).astype(np.float32)

        # High-pass: remove low-frequency noise
        if f1 > 0:
            sos_hp = butter(order, f2 / nyquist, btype="high", output="sos")
            for i in range(data.shape[0]):
                data[i] = sosfiltfilt(sos_hp, data[i]).astype(np.float32)

        label = f"BP({f1}-{f2}-{f3}-{f4}Hz)"
        return SeismicSection(
            section_type=section.section_type,
            line_number=section.line_number,
            data=data,
            trace_labels=section.trace_labels.copy(),
            time_axis_ms=section.time_axis_ms.copy(),
            x_coords=section.x_coords,
            y_coords=section.y_coords,
            conditioned=section.conditioned + [label],
        )

    def apply_trace_normalisation(
        self,
        section: SeismicSection,
        *,
        method: str = "rms",
    ) -> SeismicSection:
        """
        Normalise each trace to unit amplitude.

        Args:
            section: Input section.
            method:  ``"rms"`` (divide by RMS), ``"peak"`` (divide by max abs).

        Returns:
            Normalised ``SeismicSection``.
        """
        data = section.data.copy()
        for i in range(data.shape[0]):
            if method == "rms":
                scale = float(np.sqrt(np.mean(data[i] ** 2)))
            else:
                scale = float(np.max(np.abs(data[i])))
            if scale > 1e-12:
                data[i] /= scale

        return SeismicSection(
            section_type=section.section_type,
            line_number=section.line_number,
            data=data,
            trace_labels=section.trace_labels.copy(),
            time_axis_ms=section.time_axis_ms.copy(),
            x_coords=section.x_coords,
            y_coords=section.y_coords,
            conditioned=section.conditioned + [f"Norm({method})"],
        )

    def apply_mute(
        self,
        section: SeismicSection,
        *,
        mute_time_ms: float,
        taper_ms: float = 50.0,
    ) -> SeismicSection:
        """
        Apply a top mute — zeros samples above the mute time with a cosine taper.

        Args:
            section:      Input section.
            mute_time_ms: Time above which to mute (ms TWT).
            taper_ms:     Length of the cosine taper transition zone (ms).

        Returns:
            Muted ``SeismicSection``.
        """
        data = section.data.copy()
        t = section.time_axis_ms
        si = float(self._ds.sample_interval_ms)
        taper_samples = max(1, int(taper_ms / si))

        mute_idx = int(np.searchsorted(t, mute_time_ms))
        taper_start = max(0, mute_idx - taper_samples)

        # Build mute mask with cosine taper
        mask = np.zeros(len(t), dtype=np.float32)
        if mute_idx < len(t):
            mask[mute_idx:] = 1.0
            if taper_start < mute_idx:
                n_taper = mute_idx - taper_start
                taper = np.sin(np.linspace(0, np.pi / 2, n_taper)) ** 2
                mask[taper_start:mute_idx] = taper

        for i in range(data.shape[0]):
            data[i] *= mask

        return SeismicSection(
            section_type=section.section_type,
            line_number=section.line_number,
            data=data,
            trace_labels=section.trace_labels.copy(),
            time_axis_ms=section.time_axis_ms.copy(),
            x_coords=section.x_coords,
            y_coords=section.y_coords,
            conditioned=section.conditioned + [f"Mute({mute_time_ms}ms)"],
        )
