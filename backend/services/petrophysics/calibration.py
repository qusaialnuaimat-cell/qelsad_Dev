"""
QlSAD Libya Petrophysical Calibration
========================================
Default parameters, formation water resistivities, matrix properties,
and basin-specific calibration constants for Libyan geological workflows.

Regional context:
  Parameters are derived from published Sirte Basin studies, NOC field
  reports, and standard North African carbonate/clastic literature.

Structure:
  - ``BasinCalibration``    — top-level calibration bundle per basin
  - ``MatrixProperties``    — lithology-specific rock physics
  - ``FormationWater``      — Rw and salinity per formation / field
  - ``CutoffDefaults``      — net-pay cutoff defaults per lithofacies
  - ``get_calibration()``   — factory returning the appropriate calibration

Usage::

    from backend.services.petrophysics.calibration import get_calibration
    from backend.config.settings import LibyanBasin

    cal = get_calibration(LibyanBasin.SIRTE)
    print(cal.archie.m)           # 2.0
    print(cal.matrix.rho_calcite) # 2.71 g/cc
    print(cal.formation_water["ZELTEN"].rw_ohm_m)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.config.settings import LibyanBasin


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatrixProperties:
    """
    Rock matrix densities, sonic velocities, and neutron values.
    Used in porosity calculations.
    """
    # Density matrix values (g/cc)
    rho_calcite: float = 2.710     # Pure calcite limestone
    rho_dolomite: float = 2.870    # Pure dolomite
    rho_anhydrite: float = 2.960   # Anhydrite
    rho_quartz: float = 2.648      # Quartz sandstone
    rho_shale: float = 2.650       # Average shale
    rho_fluid_brine: float = 1.090 # Saline formation water
    rho_fluid_oil: float = 0.800   # Oil
    rho_fluid_gas: float = 0.300   # Gas (approximate)
    rho_fluid_fresh: float = 1.000 # Fresh water / mud filtrate

    # Sonic matrix values (µs/ft)
    dt_calcite: float = 47.5
    dt_dolomite: float = 43.5
    dt_anhydrite: float = 50.0
    dt_quartz: float = 55.5
    dt_fluid: float = 189.0        # Brine

    # Neutron porosity matrix (v/v, limestone units)
    nphi_calcite: float = 0.0
    nphi_dolomite: float = 0.005
    nphi_quartz: float = -0.04     # Negative on limestone scale
    nphi_shale: float = 0.30       # Approximate bound water


@dataclass(frozen=True)
class ArchieParameters:
    """
    Archie's law parameters for water saturation calculation.
    Sw^n = (a * Rw) / (phi^m * Rt)
    """
    a: float = 1.0    # Tortuosity factor
    m: float = 2.0    # Cementation exponent
    n: float = 2.0    # Saturation exponent


@dataclass(frozen=True)
class FormationWater:
    """
    Formation water properties for a specific zone or field.
    """
    formation_name: str
    rw_ohm_m: float               # Resistivity at reservoir temperature (Ωm)
    salinity_ppm: float           # Total dissolved solids (ppm NaCl equivalent)
    temperature_c: float          # Reference temperature (°C)
    notes: str = ""


@dataclass(frozen=True)
class NetPayCutoffs:
    """
    Net pay cutoff defaults for lithofacies screening.
    """
    vsh_max: float = 0.40         # Maximum shale volume (v/v)
    phie_min_carbonate: float = 0.05   # Min effective porosity — carbonate
    phie_min_clastic: float = 0.08     # Min effective porosity — clastic
    sw_max: float = 0.65          # Maximum water saturation
    rt_min: float = 2.0           # Minimum true resistivity (Ωm)


@dataclass
class BasinCalibration:
    """
    Complete petrophysical calibration bundle for a Libyan basin.
    """
    basin: LibyanBasin
    matrix: MatrixProperties
    archie: ArchieParameters
    cutoffs: NetPayCutoffs
    formation_waters: dict[str, FormationWater] = field(default_factory=dict)
    gr_clean: float = 15.0        # Clean sand / carbonate GR baseline (API)
    gr_shale: float = 120.0       # Shale GR (API)
    temperature_gradient_c_per_100m: float = 3.2  # Geothermal gradient
    surface_temperature_c: float = 25.0            # Surface temperature

    def temperature_at_depth(self, depth_m: float) -> float:
        """Estimate reservoir temperature at a given depth (°C)."""
        return self.surface_temperature_c + (
            depth_m / 100.0 * self.temperature_gradient_c_per_100m
        )

    def get_formation_water(self, formation_name: str) -> FormationWater | None:
        """Return formation water properties for a named zone (case-insensitive)."""
        key = formation_name.upper()
        for k, v in self.formation_waters.items():
            if k.upper() == key:
                return v
        return None


# ---------------------------------------------------------------------------
# Sirte Basin calibration (primary Libya basin)
# ---------------------------------------------------------------------------

_SIRTE_FORMATION_WATERS: dict[str, FormationWater] = {
    "ZELTEN": FormationWater(
        formation_name="Zelten",
        rw_ohm_m=0.038,
        salinity_ppm=145_000,
        temperature_c=75.0,
        notes="Zelten field (Intisar A/D), Upper Eocene carbonate",
    ),
    "BEDA": FormationWater(
        formation_name="Beda",
        rw_ohm_m=0.045,
        salinity_ppm=125_000,
        temperature_c=70.0,
        notes="Beda Formation, Upper Cretaceous carbonate",
    ),
    "WAHA": FormationWater(
        formation_name="Waha",
        rw_ohm_m=0.042,
        salinity_ppm=132_000,
        temperature_c=72.0,
        notes="Waha / Hofra field area",
    ),
    "DAHRA": FormationWater(
        formation_name="Dahra",
        rw_ohm_m=0.050,
        salinity_ppm=110_000,
        temperature_c=68.0,
        notes="Dahra Formation",
    ),
    "HEIRA": FormationWater(
        formation_name="Heira",
        rw_ohm_m=0.025,
        salinity_ppm=180_000,
        temperature_c=90.0,
        notes="Heira Shale regional seal",
    ),
    "NUBIAN": FormationWater(
        formation_name="Nubian",
        rw_ohm_m=0.060,
        salinity_ppm=90_000,
        temperature_c=110.0,
        notes="Nubian Sandstone, deep clastic aquifer",
    ),
    "GAHA": FormationWater(
        formation_name="Gaha",
        rw_ohm_m=0.055,
        salinity_ppm=100_000,
        temperature_c=85.0,
        notes="Gaha Member, Sirte Shale section",
    ),
}

SIRTE_CALIBRATION = BasinCalibration(
    basin=LibyanBasin.SIRTE,
    matrix=MatrixProperties(
        rho_calcite=2.710,
        rho_dolomite=2.870,
        rho_quartz=2.648,
        rho_fluid_brine=1.09,
        dt_calcite=47.5,
        dt_dolomite=43.5,
        dt_quartz=55.5,
    ),
    archie=ArchieParameters(a=1.0, m=2.0, n=2.0),
    cutoffs=NetPayCutoffs(
        vsh_max=0.40,
        phie_min_carbonate=0.05,
        phie_min_clastic=0.08,
        sw_max=0.65,
        rt_min=2.0,
    ),
    formation_waters=_SIRTE_FORMATION_WATERS,
    gr_clean=15.0,
    gr_shale=120.0,
    temperature_gradient_c_per_100m=3.2,
    surface_temperature_c=25.0,
)

# ---------------------------------------------------------------------------
# Murzuq Basin calibration (Palaeozoic clastic dominated)
# ---------------------------------------------------------------------------

MURZUQ_CALIBRATION = BasinCalibration(
    basin=LibyanBasin.MURZUQ,
    matrix=MatrixProperties(
        rho_quartz=2.648,
        rho_calcite=2.710,
        rho_fluid_brine=1.05,
        dt_quartz=55.5,
    ),
    archie=ArchieParameters(a=0.81, m=2.0, n=2.0),  # Humble formula variant
    cutoffs=NetPayCutoffs(
        vsh_max=0.35,
        phie_min_carbonate=0.08,
        phie_min_clastic=0.08,
        sw_max=0.60,
        rt_min=3.0,
    ),
    formation_waters={
        "MAMUNIYAT": FormationWater(
            formation_name="Mamuniyat",
            rw_ohm_m=0.080,
            salinity_ppm=70_000,
            temperature_c=85.0,
            notes="Mamuniyat Sandstone, primary Murzuq reservoir",
        ),
        "AKAKUS": FormationWater(
            formation_name="Akakus",
            rw_ohm_m=0.090,
            salinity_ppm=60_000,
            temperature_c=75.0,
            notes="Akakus Sandstone",
        ),
    },
    gr_clean=20.0,
    gr_shale=130.0,
    temperature_gradient_c_per_100m=2.8,
    surface_temperature_c=28.0,
)

# ---------------------------------------------------------------------------
# Ghadames Basin calibration
# ---------------------------------------------------------------------------

GHADAMES_CALIBRATION = BasinCalibration(
    basin=LibyanBasin.GHADAMES,
    matrix=MatrixProperties(
        rho_quartz=2.648,
        rho_calcite=2.710,
        rho_fluid_brine=1.07,
    ),
    archie=ArchieParameters(a=0.81, m=1.95, n=2.0),
    cutoffs=NetPayCutoffs(
        vsh_max=0.40,
        phie_min_clastic=0.08,
        phie_min_carbonate=0.06,
        sw_max=0.65,
        rt_min=2.5,
    ),
    formation_waters={
        "TANEZZUFT": FormationWater(
            formation_name="Tanezzuft",
            rw_ohm_m=0.070,
            salinity_ppm=80_000,
            temperature_c=95.0,
            notes="Tanezzuft Shale — regional Silurian seal/source",
        ),
        "ACACUS": FormationWater(
            formation_name="Acacus",
            rw_ohm_m=0.085,
            salinity_ppm=65_000,
            temperature_c=88.0,
            notes="Acacus Sandstone reservoir",
        ),
    },
    gr_clean=18.0,
    gr_shale=125.0,
    temperature_gradient_c_per_100m=3.0,
    surface_temperature_c=26.0,
)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_CALIBRATIONS: dict[LibyanBasin, BasinCalibration] = {
    LibyanBasin.SIRTE: SIRTE_CALIBRATION,
    LibyanBasin.MURZUQ: MURZUQ_CALIBRATION,
    LibyanBasin.GHADAMES: GHADAMES_CALIBRATION,
}


def get_calibration(basin: LibyanBasin | str) -> BasinCalibration:
    """
    Return the ``BasinCalibration`` for the given Libyan basin.

    Falls back to Sirte Basin defaults for unknown / unspecified basins.

    Args:
        basin: A ``LibyanBasin`` enum value or its string name.

    Returns:
        The matching ``BasinCalibration`` object.
    """
    if isinstance(basin, str):
        try:
            basin = LibyanBasin(basin.upper())
        except ValueError:
            basin = LibyanBasin.SIRTE

    return _CALIBRATIONS.get(basin, SIRTE_CALIBRATION)
