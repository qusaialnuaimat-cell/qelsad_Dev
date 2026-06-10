"""
QlSAD Cross-Well Correlation
================================
Correlates well-log curves across multiple wells using depth registration,
curve similarity metrics, and marker-based alignment.

Capabilities:
  - Curve-to-curve cross-correlation (lag analysis)
  - Dynamic Time Warping (DTW) for flexible depth alignment
  - Formation top propagation between wells
  - Depth shift calculation for structural dip correction
  - Multi-well GR correlation panels

Geological context:
  In the Sirte Basin, marker beds (Heira Shale, top Zelten, top Beda)
  are used as regional correlation datums. The DTW engine allows
  correlating across structural dip and local thickness changes.

Usage::

    from backend.services.geology.correlation import WellCorrelator

    corr = WellCorrelator()

    # Cross-correlate GR curves between two wells
    result = corr.correlate_curves(
        depth_a=depth_a, curve_a=gr_a,
        depth_b=depth_b, curve_b=gr_b,
        window_m=50.0,
    )
    print(result.optimal_shift_m)
    print(result.correlation_coefficient)

    # Propagate a formation top between wells
    top_b = corr.propagate_formation_top(
        source_depth=2450.0,
        depth_a=depth_a, gr_a=gr_a,
        depth_b=depth_b, gr_b=gr_b,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import correlate, correlation_lags
from scipy.spatial.distance import cdist

from backend.core.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class CurveCorrelationResult:
    """Result of a curve cross-correlation between two wells."""
    well_a: str
    well_b: str
    curve: str
    optimal_shift_m: float          # Positive = well B is deeper than A
    correlation_coefficient: float  # –1 to 1
    lag_array_m: np.ndarray
    correlation_array: np.ndarray
    window_m: float
    notes: str = ""


@dataclass
class DTWAlignmentResult:
    """Result of a DTW alignment between two curve sections."""
    path_a: np.ndarray     # Indices into curve A
    path_b: np.ndarray     # Indices into curve B
    total_distance: float
    depth_shifts_m: np.ndarray    # shift at each alignment point
    mean_shift_m: float
    max_shift_m: float


@dataclass
class FormationTopCorrelation:
    """Propagated formation top from a source well to a target well."""
    source_well: str
    target_well: str
    formation_name: str
    source_depth_m: float
    predicted_depth_m: float
    confidence: str            # high | medium | low
    shift_applied_m: float
    method: str                # cross_correlation | dtw | manual


# ---------------------------------------------------------------------------
# Correlator
# ---------------------------------------------------------------------------

class WellCorrelator:
    """
    Correlates well-log curves and propagates formation tops across wells.

    Stateless — create once and call methods for different well pairs.
    """

    # ------------------------------------------------------------------
    # Cross-correlation
    # ------------------------------------------------------------------

    def correlate_curves(
        self,
        depth_a: np.ndarray,
        curve_a: np.ndarray,
        depth_b: np.ndarray,
        curve_b: np.ndarray,
        *,
        well_a: str = "Well_A",
        well_b: str = "Well_B",
        curve_name: str = "GR",
        window_m: float = 100.0,
        resample_step_m: float = 0.5,
    ) -> CurveCorrelationResult:
        """
        Cross-correlate two well-log curves to find the optimal depth shift.

        Both curves are resampled to a common regular grid before correlation.
        The window limits the search range to ±window_m.

        Args:
            depth_a, curve_a: Depth and curve arrays for well A.
            depth_b, curve_b: Depth and curve arrays for well B.
            well_a, well_b:   Well name labels.
            curve_name:       Name of the curve being correlated.
            window_m:         Search window half-width in metres.
            resample_step_m:  Resampling interval for cross-correlation.

        Returns:
            A ``CurveCorrelationResult``.
        """
        # Resample both to common step
        a_rs, b_rs, depths_rs = self._resample_to_common(
            depth_a, curve_a, depth_b, curve_b, step_m=resample_step_m
        )

        # Normalise
        a_norm = self._z_normalise(a_rs)
        b_norm = self._z_normalise(b_rs)

        # Full cross-correlation
        corr_full = correlate(a_norm, b_norm, mode="full")
        lags_full = correlation_lags(len(a_norm), len(b_norm), mode="full")
        lags_m = lags_full * resample_step_m

        # Restrict to window
        mask = np.abs(lags_m) <= window_m
        lags_win = lags_m[mask]
        corr_win = corr_full[mask]

        # Normalise correlation by sequence lengths
        norm_factor = np.sqrt(np.sum(a_norm ** 2) * np.sum(b_norm ** 2))
        corr_norm = corr_win / (norm_factor + 1e-9)

        best_idx = int(np.argmax(corr_norm))
        optimal_shift = float(lags_win[best_idx])
        r = float(corr_norm[best_idx])

        logger.info(
            "cross_correlation_done",
            well_a=well_a,
            well_b=well_b,
            curve=curve_name,
            shift_m=round(optimal_shift, 2),
            r=round(r, 4),
        )

        return CurveCorrelationResult(
            well_a=well_a,
            well_b=well_b,
            curve=curve_name,
            optimal_shift_m=optimal_shift,
            correlation_coefficient=r,
            lag_array_m=lags_win,
            correlation_array=corr_norm,
            window_m=window_m,
        )

    # ------------------------------------------------------------------
    # Dynamic Time Warping
    # ------------------------------------------------------------------

    def dtw_align(
        self,
        curve_a: np.ndarray,
        curve_b: np.ndarray,
        depth_a: np.ndarray,
        depth_b: np.ndarray,
        *,
        max_warp_samples: int = 20,
    ) -> DTWAlignmentResult:
        """
        Align two curves using Dynamic Time Warping.

        DTW allows for local stretching and compression to account for
        thickness variations between wells (e.g. thinning carbonate units).

        Args:
            curve_a, curve_b:  Normalised curve arrays (same physical property).
            depth_a, depth_b:  Corresponding depth arrays.
            max_warp_samples:  Maximum warp constraint (Sakoe–Chiba band).

        Returns:
            ``DTWAlignmentResult`` with the optimal alignment path.
        """
        a = self._z_normalise(np.asarray(curve_a, dtype=float))
        b = self._z_normalise(np.asarray(curve_b, dtype=float))
        n, m = len(a), len(b)

        # Cost matrix (squared Euclidean distance)
        cost = (a[:, None] - b[None, :]) ** 2

        # Accumulated cost matrix with Sakoe–Chiba band
        acc = np.full((n, m), np.inf)
        acc[0, 0] = cost[0, 0]

        for i in range(1, n):
            j_lo = max(0, i - max_warp_samples)
            j_hi = min(m, i + max_warp_samples + 1)
            for j in range(j_lo, j_hi):
                candidates = [
                    acc[i - 1, j],
                    acc[i, j - 1] if j > 0 else np.inf,
                    acc[i - 1, j - 1] if j > 0 else np.inf,
                ]
                acc[i, j] = cost[i, j] + min(candidates)

        # Traceback
        path_a, path_b = [n - 1], [m - 1]
        i, j = n - 1, m - 1
        while i > 0 or j > 0:
            if i == 0:
                j -= 1
            elif j == 0:
                i -= 1
            else:
                opts = {
                    "up": acc[i - 1, j],
                    "left": acc[i, j - 1],
                    "diag": acc[i - 1, j - 1],
                }
                move = min(opts, key=lambda k: opts[k])
                if move == "up":
                    i -= 1
                elif move == "left":
                    j -= 1
                else:
                    i -= 1
                    j -= 1
            path_a.append(i)
            path_b.append(j)

        path_a_arr = np.array(path_a[::-1])
        path_b_arr = np.array(path_b[::-1])

        # Depth shifts along path
        da = np.asarray(depth_a, dtype=float)
        db = np.asarray(depth_b, dtype=float)
        depth_shifts = db[path_b_arr] - da[path_a_arr]

        return DTWAlignmentResult(
            path_a=path_a_arr,
            path_b=path_b_arr,
            total_distance=float(acc[n - 1, m - 1]),
            depth_shifts_m=depth_shifts,
            mean_shift_m=float(np.mean(depth_shifts)),
            max_shift_m=float(np.max(np.abs(depth_shifts))),
        )

    # ------------------------------------------------------------------
    # Formation top propagation
    # ------------------------------------------------------------------

    def propagate_formation_top(
        self,
        source_depth_m: float,
        depth_a: np.ndarray,
        curve_a: np.ndarray,
        depth_b: np.ndarray,
        curve_b: np.ndarray,
        *,
        source_well: str = "Source_Well",
        target_well: str = "Target_Well",
        formation_name: str = "Unknown_Formation",
        window_m: float = 150.0,
        method: str = "cross_correlation",
    ) -> FormationTopCorrelation:
        """
        Propagate a known formation top from a source well to a target well.

        Steps:
          1. Extract a log window around the source top.
          2. Correlate that window against the full target log.
          3. Apply the optimal shift to the source depth.

        Args:
            source_depth_m:  Known top depth in well A (metres).
            depth_a:         Depth array for source well.
            curve_a:         Log curve for source well (typically GR).
            depth_b:         Depth array for target well.
            curve_b:         Log curve for target well.
            window_m:        Correlation search window (±metres).
            method:          ``cross_correlation`` or ``dtw``.

        Returns:
            ``FormationTopCorrelation`` with predicted top in target well.
        """
        if method == "cross_correlation":
            corr_result = self.correlate_curves(
                depth_a, curve_a, depth_b, curve_b,
                well_a=source_well, well_b=target_well,
                curve_name="GR",
                window_m=window_m,
            )
            shift = corr_result.optimal_shift_m
            predicted = source_depth_m + shift
            r = corr_result.correlation_coefficient
            confidence = "high" if r > 0.7 else "medium" if r > 0.4 else "low"

        else:  # DTW
            dtw = self.dtw_align(curve_a, curve_b, depth_a, depth_b)
            shift = dtw.mean_shift_m
            predicted = source_depth_m + shift
            confidence = "medium"

        logger.info(
            "formation_top_propagated",
            source_well=source_well,
            target_well=target_well,
            formation=formation_name,
            source_depth=source_depth_m,
            predicted_depth=round(predicted, 1),
            shift_m=round(shift, 2),
        )

        return FormationTopCorrelation(
            source_well=source_well,
            target_well=target_well,
            formation_name=formation_name,
            source_depth_m=source_depth_m,
            predicted_depth_m=round(predicted, 1),
            confidence=confidence,
            shift_applied_m=round(shift, 2),
            method=method,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resample_to_common(
        self,
        da: np.ndarray,
        ca: np.ndarray,
        db: np.ndarray,
        cb: np.ndarray,
        step_m: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resample both curves to a common regular depth grid."""
        d_lo = max(float(np.nanmin(da)), float(np.nanmin(db)))
        d_hi = min(float(np.nanmax(da)), float(np.nanmax(db)))
        if d_hi <= d_lo:
            raise ValueError("Wells have no overlapping depth range for correlation.")
        depths = np.arange(d_lo, d_hi, step_m)
        fn_a = interp1d(da, ca, kind="linear", bounds_error=False, fill_value=np.nan)
        fn_b = interp1d(db, cb, kind="linear", bounds_error=False, fill_value=np.nan)
        a_rs = fn_a(depths)
        b_rs = fn_b(depths)
        # Fill remaining NaN with median
        a_rs = np.where(np.isnan(a_rs), float(np.nanmedian(a_rs)), a_rs)
        b_rs = np.where(np.isnan(b_rs), float(np.nanmedian(b_rs)), b_rs)
        return a_rs, b_rs, depths

    @staticmethod
    def _z_normalise(arr: np.ndarray) -> np.ndarray:
        """Z-score normalise a 1D array; return zeros if std is near zero."""
        std = float(np.nanstd(arr))
        if std < 1e-9:
            return np.zeros_like(arr, dtype=float)
        return (arr - float(np.nanmean(arr))) / std
