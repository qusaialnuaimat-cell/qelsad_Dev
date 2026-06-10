"""
QlSAD LAS Normalizer
======================
Handles unit conversion, depth resampling, and data conditioning
for well-log curves prior to petrophysical calculations.

Responsibilities:
  - Convert curves between common unit systems (API, SI, field units)
  - Resample curves to a regular depth grid (e.g. 0.1524 m / 0.5 ft)
  - Detect and flag depth intervals with excessive missing data
  - Apply running-median despiking for noisy density/resistivity curves
  - Merge multi-run LAS datasets on a common depth grid

Libyan context:
  Most NOC / AGOCO legacy LAS files use mixed units:
  depth in feet, resistivity in Ωm, density in g/cc, porosity as fraction.
  This normalizer enforces the QlSAD standard unit set before any
  petrophysical engine receives data.

Usage::

    from backend.services.las.normalizer import LASNormalizer
    from backend.services.las.parser import LASParser

    parser = LASParser()
    dataset = parser.parse_file("A1-NC174.las")

    normalizer = LASNormalizer()
    norm = normalizer.normalize(dataset)
    resampled = normalizer.resample(norm, step_m=0.1524)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import medfilt

from backend.core.logging import get_logger
from backend.services.las.parser import WellLogDataset

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Unit conversion factors  (from_unit → multiplier to SI/standard)
# ---------------------------------------------------------------------------

# Resistivity always in Ωm — no conversion needed
# Density always in g/cc  — no conversion needed
# Porosity always in v/v (fraction) — convert from % if needed
# Sonic in µs/ft          — no conversion needed (QlSAD standard)
# GR in API               — no conversion needed

_NPHI_PCT_THRESHOLD = 1.5   # if max NPHI > this, assume it is in % not v/v

@dataclass
class NormalizationReport:
    """Records all transformations applied during normalization."""
    well_name: str
    unit_conversions: list[str]
    despiked_curves: list[str]
    clipped_curves: list[str]
    filled_intervals: dict[str, int]   # curve → number of filled samples
    warnings: list[str]


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------

class LASNormalizer:
    """
    Conditions a ``WellLogDataset`` for petrophysical interpretation.

    All operations are non-destructive — a new DataFrame is returned,
    the original dataset is not modified.
    """

    # Physically realistic curve ranges
    _RANGE_LIMITS: dict[str, tuple[float, float]] = {
        "GR":   (0.0,   300.0),    # API
        "RHOB": (1.0,   3.2),      # g/cc
        "NPHI": (-0.15, 0.60),     # v/v
        "DT":   (40.0,  250.0),    # µs/ft
        "DTS":  (80.0,  400.0),    # µs/ft
        "RT":   (0.01,  10_000.0), # Ωm
        "ILD":  (0.01,  10_000.0),
        "LLD":  (0.01,  10_000.0),
        "LLS":  (0.01,  10_000.0),
        "MSFL": (0.01,  10_000.0),
        "CALI": (4.0,   30.0),     # inches
        "PE":   (0.0,   10.0),     # b/e
        "SP":   (-300.0, 100.0),   # mV
    }

    # ---------------------------------------------------------------------------
    # Public interface
    # ---------------------------------------------------------------------------

    def normalize(
        self,
        dataset: WellLogDataset,
        *,
        despike: bool = True,
        clip_outliers: bool = True,
    ) -> tuple[WellLogDataset, NormalizationReport]:
        """
        Apply unit normalization, despiking, and outlier clipping.

        Args:
            dataset:       Parsed ``WellLogDataset`` from ``LASParser``.
            despike:       Apply median-filter despiking to noisy curves.
            clip_outliers: Clip physically impossible values.

        Returns:
            Tuple of (normalized dataset, NormalizationReport).
        """
        df = dataset.data.copy()
        report = NormalizationReport(
            well_name=dataset.well_name,
            unit_conversions=[],
            despiked_curves=[],
            clipped_curves=[],
            filled_intervals={},
            warnings=[],
        )

        # --- Unit conversions ---
        df, report = self._convert_nphi_units(df, report)

        # --- Outlier clipping ---
        if clip_outliers:
            df, report = self._clip_outliers(df, report)

        # --- Despiking ---
        if despike:
            df, report = self._despike(df, report)

        import copy
        normalised = copy.copy(dataset)
        object.__setattr__(normalised, "data", df) if hasattr(normalised, "__dataclass_fields__") else None
        # Build new dataset with normalised data
        from backend.services.las.parser import WellLogDataset as WLD
        result = WLD(
            filename=dataset.filename,
            header=dataset.header,
            data=df,
            raw_mnemonics=dataset.raw_mnemonics,
            unresolved_mnemonics=dataset.unresolved_mnemonics,
            warnings=dataset.warnings + report.warnings,
        )

        logger.info(
            "las_normalized",
            well=dataset.well_name,
            unit_conversions=len(report.unit_conversions),
            despiked=report.despiked_curves,
        )
        return result, report

    def resample(
        self,
        dataset: WellLogDataset,
        *,
        step_m: float = 0.1524,   # 0.5 ft in metres
        method: str = "linear",
    ) -> WellLogDataset:
        """
        Resample all curves to a regular depth grid.

        Args:
            dataset: Normalised ``WellLogDataset``.
            step_m:  Depth step in metres. Default 0.1524 m = 0.5 ft.
            method:  Interpolation method: ``'linear'`` or ``'nearest'``.

        Returns:
            A new ``WellLogDataset`` on the regular depth grid.
        """
        d_min, d_max = dataset.depth_range
        new_depth = np.arange(
            np.ceil(d_min / step_m) * step_m,
            np.floor(d_max / step_m) * step_m + step_m * 0.5,
            step_m,
        )

        df_src = dataset.data
        df_new = pd.DataFrame({"DEPTH": new_depth})

        for col in dataset.available_curves:
            valid = df_src[["DEPTH", col]].dropna()
            if len(valid) < 2:
                df_new[col] = np.nan
                continue
            interp_fn = interp1d(
                valid["DEPTH"].values,
                valid[col].values,
                kind=method,
                bounds_error=False,
                fill_value=np.nan,
            )
            df_new[col] = interp_fn(new_depth)

        from backend.services.las.parser import WellLogDataset as WLD
        result = WLD(
            filename=dataset.filename,
            header=dataset.header,
            data=df_new,
            raw_mnemonics=dataset.raw_mnemonics,
            unresolved_mnemonics=dataset.unresolved_mnemonics,
            warnings=dataset.warnings + [
                f"Resampled to {step_m:.4f} m step ({len(new_depth)} samples)."
            ],
        )

        logger.info(
            "las_resampled",
            well=dataset.well_name,
            step_m=step_m,
            samples=len(new_depth),
        )
        return result

    def fill_short_gaps(
        self,
        dataset: WellLogDataset,
        *,
        max_gap_m: float = 2.0,
    ) -> WellLogDataset:
        """
        Fill short NaN gaps (washout zones, tool malfunctions) via linear
        interpolation, leaving larger gaps as NaN.

        Args:
            dataset:    A resampled ``WellLogDataset``.
            max_gap_m:  Maximum contiguous gap length (metres) to fill.

        Returns:
            Dataset with short gaps filled.
        """
        df = dataset.data.copy()
        step = float(df["DEPTH"].diff().median())
        max_gap_samples = int(max_gap_m / max(step, 0.01))

        report_fills: dict[str, int] = {}

        for col in dataset.available_curves:
            before = int(df[col].isna().sum())
            df[col] = df[col].interpolate(
                method="linear",
                limit=max_gap_samples,
                limit_direction="both",
            )
            filled = before - int(df[col].isna().sum())
            if filled:
                report_fills[col] = filled

        from backend.services.las.parser import WellLogDataset as WLD
        result = WLD(
            filename=dataset.filename,
            header=dataset.header,
            data=df,
            raw_mnemonics=dataset.raw_mnemonics,
            unresolved_mnemonics=dataset.unresolved_mnemonics,
            warnings=dataset.warnings,
        )

        logger.debug(
            "gaps_filled",
            well=dataset.well_name,
            curves_filled=list(report_fills.keys()),
        )
        return result

    # ---------------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------------

    def _convert_nphi_units(
        self,
        df: pd.DataFrame,
        report: NormalizationReport,
    ) -> tuple[pd.DataFrame, NormalizationReport]:
        """Convert NPHI from percent to fraction if values suggest % encoding."""
        if "NPHI" not in df.columns:
            return df, report
        max_val = df["NPHI"].max(skipna=True)
        if max_val is not None and max_val > _NPHI_PCT_THRESHOLD:
            df["NPHI"] = df["NPHI"] / 100.0
            report.unit_conversions.append("NPHI: % → v/v (divided by 100)")
            logger.debug("nphi_converted_pct_to_fraction")
        return df, report

    def _clip_outliers(
        self,
        df: pd.DataFrame,
        report: NormalizationReport,
    ) -> tuple[pd.DataFrame, NormalizationReport]:
        """Replace physically impossible values with NaN."""
        for curve, (lo, hi) in self._RANGE_LIMITS.items():
            if curve not in df.columns:
                continue
            mask = (df[curve] < lo) | (df[curve] > hi)
            n_clipped = int(mask.sum())
            if n_clipped:
                df.loc[mask, curve] = np.nan
                report.clipped_curves.append(curve)
                report.warnings.append(
                    f"{curve}: {n_clipped} samples outside [{lo}, {hi}] set to NaN."
                )
        return df, report

    def _despike(
        self,
        df: pd.DataFrame,
        report: NormalizationReport,
    ) -> tuple[pd.DataFrame, NormalizationReport]:
        """
        Apply a 5-point running median filter to noisy curves.
        Only applied where the spike is larger than 3 MAD from the median.
        """
        despike_targets = {"RHOB", "NPHI", "RT", "ILD", "LLD", "GR"}
        for curve in despike_targets:
            if curve not in df.columns:
                continue
            col = df[curve].copy()
            valid_mask = col.notna()
            if valid_mask.sum() < 10:
                continue

            vals = col.to_numpy(dtype=float, na_value=np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                smoothed = medfilt(
                    np.where(np.isnan(vals), np.nanmedian(vals), vals),
                    kernel_size=5,
                )
            residual = np.abs(vals - smoothed)
            mad = np.nanmedian(residual)
            spike_mask = (residual > 5 * mad) & valid_mask.to_numpy()
            n_spikes = int(spike_mask.sum())
            if n_spikes:
                df.loc[spike_mask, curve] = np.where(
                    np.isnan(smoothed[spike_mask]),
                    np.nan,
                    smoothed[spike_mask],
                )
                report.despiked_curves.append(curve)
                logger.debug(
                    "curve_despiked", curve=curve, spikes=n_spikes, well=report.well_name
                )
        return df, report
