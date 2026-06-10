"""
QlSAD LAS Parser
==================
Parses LAS well-log files using ``lasio`` and produces a clean,
normalised ``WellLogDataset`` ready for petrophysical calculations.

Handles:
  - LAS 1.2 and LAS 2.0 formats
  - Multiple depth reference frames (DEPT, MD, DEPTH)
  - Missing / null value substitution (LAS NULL replacement)
  - Curve mnemonic normalisation via ``CurveAliasRegistry``
  - Unit detection and validation
  - Metadata extraction (well name, UWI, field, KB elevation)
  - Partial file recovery (best-effort on malformed headers)

Usage::

    from backend.services.las.parser import LASParser

    parser = LASParser()

    # From file path
    dataset = parser.parse_file("/data/wells/A1-NC174.las")

    # From bytes (e.g. downloaded from SharePoint)
    dataset = parser.parse_bytes(content, filename="A1-NC174.las")

    print(dataset.well_name)          # "A1-NC174"
    print(dataset.available_curves)   # ["GR", "RHOB", "NPHI", "RT"]
    gr = dataset.get_curve("GR")      # numpy array
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lasio
import numpy as np
import pandas as pd

from backend.core.exceptions import LASParseError
from backend.core.logging import get_logger
from backend.services.las.curves import CurveAliasRegistry, MINIMUM_PETRO_CURVES

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class WellHeader:
    """Extracted and normalised LAS well header metadata."""
    well_name: str = ""
    uwi: str = ""
    field_name: str = ""
    company: str = ""
    location: str = ""
    country: str = "LY"
    kb_elevation: float | None = None       # Kelly Bushing elevation (m)
    ground_elevation: float | None = None
    lat: float | None = None
    lon: float | None = None
    start_depth: float | None = None
    stop_depth: float | None = None
    step: float | None = None
    null_value: float = -9999.25
    depth_unit: str = "M"
    date: str = ""
    service_company: str = ""


@dataclass
class WellLogDataset:
    """
    Normalised well-log dataset produced by ``LASParser``.

    The internal DataFrame uses QlSAD standard curve names as columns.
    The DEPTH column is always present and in metres.
    """
    filename: str
    header: WellHeader
    data: pd.DataFrame                          # rows = depth samples, cols = curves
    raw_mnemonics: dict[str, str] = field(default_factory=dict)   # raw → standard
    unresolved_mnemonics: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def well_name(self) -> str:
        return self.header.well_name or self.filename

    @property
    def available_curves(self) -> list[str]:
        """Standard curve names present in this dataset (excluding DEPTH)."""
        return [c for c in self.data.columns if c != "DEPTH"]

    @property
    def depth(self) -> np.ndarray:
        return self.data["DEPTH"].to_numpy(dtype=float)

    @property
    def depth_range(self) -> tuple[float, float]:
        d = self.depth
        return float(d.min()), float(d.max())

    @property
    def sample_count(self) -> int:
        return len(self.data)

    def get_curve(self, standard_name: str) -> np.ndarray | None:
        """
        Return a curve array by its QlSAD standard name.

        Returns ``None`` if the curve is not present.
        Missing values (NaN) represent depth intervals with no measurement.
        """
        if standard_name in self.data.columns:
            return self.data[standard_name].to_numpy(dtype=float)
        return None

    def has_curve(self, standard_name: str) -> bool:
        return standard_name in self.data.columns

    def missing_essential_curves(self) -> list[str]:
        """Return which minimum petrophysical curves are absent."""
        registry = CurveAliasRegistry()
        return registry.missing_essential(self.available_curves)

    def coverage(self, curve: str) -> float:
        """
        Return the fraction (0–1) of depth samples with valid data for a curve.
        """
        if curve not in self.data.columns:
            return 0.0
        col = self.data[curve]
        return float((~col.isna()).sum()) / max(len(col), 1)

    def to_summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary dict for API responses."""
        d_min, d_max = self.depth_range
        return {
            "well_name": self.well_name,
            "uwi": self.header.uwi,
            "filename": self.filename,
            "depth_range_m": [round(d_min, 2), round(d_max, 2)],
            "sample_count": self.sample_count,
            "depth_unit": self.header.depth_unit,
            "curves": {
                c: {
                    "min": round(float(np.nanmin(self.data[c])), 4),
                    "max": round(float(np.nanmax(self.data[c])), 4),
                    "mean": round(float(np.nanmean(self.data[c])), 4),
                    "coverage_pct": round(self.coverage(c) * 100, 1),
                    "null_count": int(self.data[c].isna().sum()),
                }
                for c in self.available_curves
            },
            "missing_essential": self.missing_essential_curves(),
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class LASParser:
    """
    Production-grade LAS file parser for Libyan well-log data.

    Instances are stateless — create once and call ``parse_file`` or
    ``parse_bytes`` repeatedly.
    """

    def __init__(self) -> None:
        self._registry = CurveAliasRegistry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_file(self, path: str | Path) -> WellLogDataset:
        """
        Parse a LAS file from disk.

        Args:
            path: Absolute or relative path to the ``.las`` file.

        Returns:
            A normalised ``WellLogDataset``.

        Raises:
            LASParseError: if the file cannot be read or parsed.
        """
        path = Path(path)
        if not path.exists():
            raise LASParseError(path.name, f"File not found: {path}")
        try:
            raw = lasio.read(str(path), ignore_header_errors=True)
        except Exception as exc:
            raise LASParseError(path.name, str(exc)) from exc
        return self._build_dataset(raw, filename=path.name)

    def parse_bytes(
        self,
        content: bytes,
        *,
        filename: str = "unknown.las",
    ) -> WellLogDataset:
        """
        Parse a LAS file from raw bytes (e.g. a SharePoint download).

        Args:
            content:  Raw bytes of the LAS file.
            filename: Original filename (used in error messages and metadata).

        Returns:
            A normalised ``WellLogDataset``.

        Raises:
            LASParseError: if the content cannot be parsed.
        """
        try:
            text = content.decode("utf-8", errors="replace")
            raw = lasio.read(io.StringIO(text), ignore_header_errors=True)
        except Exception as exc:
            raise LASParseError(filename, str(exc)) from exc
        return self._build_dataset(raw, filename=filename)

    # ------------------------------------------------------------------
    # Internal build logic
    # ------------------------------------------------------------------

    def _build_dataset(
        self,
        las: lasio.LASFile,
        *,
        filename: str,
    ) -> WellLogDataset:
        """Convert a raw lasio LASFile into a normalised WellLogDataset."""
        warnings: list[str] = []

        # 1. Header
        header = self._extract_header(las)

        # 2. Build DataFrame with null handling
        df = las.df().copy()
        null_val = header.null_value
        df.replace(null_val, np.nan, inplace=True)
        df.replace(-999.25, np.nan, inplace=True)
        df.replace(-9999.0, np.nan, inplace=True)

        # Promote index (depth) to a column
        df.index.name = df.index.name or "DEPT"
        df = df.reset_index()

        # 3. Normalise depth column → always called "DEPTH"
        depth_col = self._find_depth_column(df)
        if depth_col is None:
            raise LASParseError(filename, "No depth column found in LAS data")
        df.rename(columns={depth_col: "DEPTH"}, inplace=True)

        # Convert depth to metres if needed
        if header.depth_unit.upper() in ("FT", "FEET"):
            df["DEPTH"] = df["DEPTH"] * 0.3048
            header.depth_unit = "M"
            warnings.append("Depth converted from feet to metres.")

        # 4. Normalise curve mnemonics
        raw_cols = [c for c in df.columns if c != "DEPTH"]
        resolved: dict[str, str] = {}
        unresolved: list[str] = []
        rename_map: dict[str, str] = {}

        for mnemonic in raw_cols:
            std = self._registry.resolve(mnemonic)
            if std:
                if std not in rename_map.values():
                    rename_map[mnemonic] = std
                    resolved[mnemonic] = std
                else:
                    # Duplicate standard name — keep first occurrence
                    warnings.append(
                        f"Duplicate curve for '{std}': keeping first, dropping '{mnemonic}'."
                    )
                    df.drop(columns=[mnemonic], inplace=True)
            else:
                unresolved.append(mnemonic)

        df.rename(columns=rename_map, inplace=True)

        # Drop unresolved columns (keep raw data accessible via unresolved_mnemonics)
        df.drop(columns=unresolved, inplace=True, errors="ignore")

        if unresolved:
            warnings.append(
                f"Unrecognised mnemonics dropped: {', '.join(unresolved)}"
            )

        # 5. Sort by depth, drop exact depth duplicates
        df.sort_values("DEPTH", inplace=True)
        dup_count = df.duplicated(subset=["DEPTH"]).sum()
        if dup_count:
            df.drop_duplicates(subset=["DEPTH"], keep="first", inplace=True)
            warnings.append(f"Removed {dup_count} duplicate depth samples.")

        df.reset_index(drop=True, inplace=True)

        logger.info(
            "las_parsed",
            filename=filename,
            well=header.well_name or "unnamed",
            curves=len(resolved),
            samples=len(df),
            depth_range=f"{df['DEPTH'].min():.1f}–{df['DEPTH'].max():.1f} m",
        )

        return WellLogDataset(
            filename=filename,
            header=header,
            data=df,
            raw_mnemonics=resolved,
            unresolved_mnemonics=unresolved,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Header extraction
    # ------------------------------------------------------------------

    def _extract_header(self, las: lasio.LASFile) -> WellHeader:
        """Extract and normalise the LAS well header section."""
        h = WellHeader()

        def _get(section: str, key: str, default: str = "") -> str:
            try:
                return str(las.header[section][key].value or default).strip()
            except (KeyError, AttributeError):
                return default

        h.well_name = _get("Well", "WELL") or _get("Well", "WN")
        h.uwi = _get("Well", "UWI") or _get("Well", "API")
        h.field_name = _get("Well", "FLD") or _get("Well", "FIELD")
        h.company = _get("Well", "COMP") or _get("Well", "COMPANY")
        h.location = _get("Well", "LOC")
        h.country = _get("Well", "CTRY") or "LY"
        h.date = _get("Well", "DATE")
        h.service_company = _get("Well", "SRVC") or _get("Well", "SERVICE")

        # Numeric header fields
        try:
            h.kb_elevation = float(_get("Well", "KB") or _get("Well", "EKB") or "nan")
        except ValueError:
            h.kb_elevation = None

        try:
            h.start_depth = float(las.well["STRT"].value)
            h.stop_depth = float(las.well["STOP"].value)
            h.step = float(las.well["STEP"].value)
            h.null_value = float(las.well["NULL"].value)
        except (KeyError, ValueError, AttributeError):
            h.null_value = -9999.25

        # Depth unit from STRT
        try:
            unit = str(las.well["STRT"].unit or "M").strip().upper()
            h.depth_unit = "FT" if unit in ("FT", "FEET", "FOOT") else "M"
        except (KeyError, AttributeError):
            h.depth_unit = "M"

        return h

    def _find_depth_column(self, df: pd.DataFrame) -> str | None:
        """Identify the depth column from common names."""
        for candidate in ("DEPT", "DEPTH", "MD", "TDEP", "TVD"):
            if candidate in df.columns:
                return candidate
        # Fall back: first column if it looks numeric and monotone
        first = df.columns[0]
        col = pd.to_numeric(df[first], errors="coerce")
        if col.notna().all() and col.is_monotonic_increasing:
            return first
        return None
