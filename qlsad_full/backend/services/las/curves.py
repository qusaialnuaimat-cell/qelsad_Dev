"""
QlSAD Curve Alias Registry
==============================
Normalises the many vendor-specific and tool-specific mnemonics found in
Libyan LAS files onto a consistent set of QlSAD standard curve names.

Libyan wells commonly mix Schlumberger, Halliburton, Baker Atlas,
and locally-formatted LAS files — all using different mnemonics for
the same physical measurement.

Standard curve names used throughout QlSAD:
  GR       — Gamma Ray (API)
  RHOB     — Bulk Density (g/cc)
  NPHI     — Neutron Porosity (v/v, limestone units)
  DT       — Compressional Slowness (µs/ft)
  DTS      — Shear Slowness (µs/ft)
  RT       — True Resistivity (Ωm)
  MSFL     — Micro-Spherically Focused Resistivity (Ωm)
  LLS      — Shallow Laterolog (Ωm)
  LLD      — Deep Laterolog (Ωm)
  ILD      — Deep Induction (Ωm)
  SP       — Spontaneous Potential (mV)
  CALI     — Caliper (in)
  PE       — Photoelectric Factor (barns/electron)
  DRHO     — Density Correction (g/cc)
  DEPTH    — Measured Depth (m or ft)

Usage::

    from backend.services.las.curves import CurveAliasRegistry

    registry = CurveAliasRegistry()
    std = registry.resolve("ROBT")    # → "RHOB"
    std = registry.resolve("GRTO")    # → "GR"
    std = registry.resolve("UNKNOWN") # → None
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Alias table  {vendor_mnemonic: standard_name}
# ---------------------------------------------------------------------------

_ALIAS_TABLE: dict[str, str] = {
    # --- Gamma Ray ---
    "GR": "GR", "GRTO": "GR", "GR_EDTC": "GR", "GRN": "GR", "GRTC": "GR",
    "GRC": "GR", "GRAPI": "GR", "CGRT": "GR", "HGR": "GR", "SGR": "GR",
    "GRRAW": "GR", "GR_RAW": "GR",

    # --- Bulk Density ---
    "RHOB": "RHOB", "RHOZ": "RHOB", "RHO8": "RHOB", "ROBT": "RHOB",
    "DRHB": "RHOB", "RHOC": "RHOB", "RB": "RHOB", "DEN": "RHOB",
    "DENB": "RHOB", "DENSB": "RHOB", "RHOA": "RHOB",

    # --- Neutron Porosity ---
    "NPHI": "NPHI", "TNPH": "NPHI", "CNCF": "NPHI", "NPOR": "NPHI",
    "NEU": "NPHI", "NEUT": "NPHI", "CNL": "NPHI", "HNPHI": "NPHI",
    "NPHI_LS": "NPHI", "SNPHI": "NPHI", "NPHS": "NPHI",

    # --- Compressional Slowness / Sonic ---
    "DT": "DT", "DTC": "DT", "DTCO": "DT", "AC": "DT", "DLTCO": "DT",
    "DT4P": "DT", "SLOWP": "DT", "DTCOMP": "DT", "P_SLOW": "DT",
    "DTP": "DT", "COMP": "DT",

    # --- Shear Slowness ---
    "DTS": "DTS", "DTSH": "DTS", "DTSM": "DTS", "DT4S": "DTS",
    "SLOWS": "DTS", "S_SLOW": "DTS",

    # --- Deep Resistivity ---
    "RT": "RT", "ILD": "ILD", "LLD": "LLD", "AT90": "RT", "HDIL": "RT",
    "RILD": "ILD", "DILT": "ILD", "RD": "ILD", "RL3": "ILD", "AT10": "MSFL",

    # --- Shallow / Medium Resistivity ---
    "LLS": "LLS", "MSFL": "MSFL", "RXO": "MSFL", "RMLL": "MSFL",
    "SFL": "MSFL", "SFLU": "MSFL", "MLL": "MSFL", "ILM": "LLS",
    "RILM": "LLS", "AT30": "LLS", "RM": "LLS",

    # --- SP ---
    "SP": "SP", "SPO": "SP",

    # --- Caliper ---
    "CALI": "CALI", "CAL": "CALI", "C1": "CALI", "C2": "CALI",
    "CALY": "CALI", "CALX": "CALI", "HCALI": "CALI",

    # --- Photoelectric Factor ---
    "PE": "PE", "PEF": "PE", "PEFE": "PE",

    # --- Density Correction ---
    "DRHO": "DRHO", "DRHB": "DRHO", "DRHZ": "DRHO",

    # --- Depth ---
    "DEPT": "DEPTH", "DEPTH": "DEPTH", "MD": "DEPTH", "TDEP": "DEPTH",
}

# All standard names used by QlSAD — defines the controlled vocabulary
STANDARD_CURVES: frozenset[str] = frozenset({
    "GR", "RHOB", "NPHI", "DT", "DTS",
    "RT", "ILD", "LLD", "LLS", "MSFL",
    "SP", "CALI", "PE", "DRHO", "DEPTH",
})

# Minimum curve set required for basic petrophysical interpretation
MINIMUM_PETRO_CURVES: frozenset[str] = frozenset({"GR", "RHOB", "NPHI", "RT"})


class CurveAliasRegistry:
    """
    Resolves vendor/tool LAS mnemonics to QlSAD standard names.

    Instances are stateless — create once and share.
    """

    def resolve(self, mnemonic: str) -> str | None:
        """
        Return the QlSAD standard name for a curve mnemonic.

        The lookup is case-insensitive.

        Args:
            mnemonic: Raw mnemonic from a LAS file header.

        Returns:
            Standard curve name, or ``None`` if no match.
        """
        return _ALIAS_TABLE.get(mnemonic.upper().strip())

    def resolve_bulk(
        self,
        mnemonics: list[str],
    ) -> dict[str, str]:
        """
        Resolve a list of mnemonics.

        Returns:
            Dict mapping each input mnemonic to its standard name.
            Unrecognised mnemonics are omitted from the result.
        """
        result: dict[str, str] = {}
        for m in mnemonics:
            std = self.resolve(m)
            if std:
                result[m] = std
        return result

    def missing_essential(self, available_standard: list[str]) -> list[str]:
        """
        Return which minimum petrophysical curves are absent from a well.

        Args:
            available_standard: Standard names of curves present in the LAS file.

        Returns:
            List of standard names from ``MINIMUM_PETRO_CURVES`` that are missing.
        """
        present = frozenset(available_standard)
        return sorted(MINIMUM_PETRO_CURVES - present)

    def all_aliases_for(self, standard_name: str) -> list[str]:
        """Return all known vendor mnemonics that map to a standard name."""
        return [k for k, v in _ALIAS_TABLE.items() if v == standard_name.upper()]
