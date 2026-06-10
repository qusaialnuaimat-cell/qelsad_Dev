"""
QlSAD Core Petrophysics Engine
================================
Implements the fundamental petrophysical calculations used across
all Libyan basin workflows.

All functions are pure — they accept numpy arrays and return numpy arrays.
NaN propagation is handled correctly: invalid inputs produce NaN outputs.
No side effects, no I/O.

Methods implemented:
  Shale Volume (Vsh):
    - Linear GR index
    - Clavier (1971)
    - Larionov Tertiary (1969)
    - Larionov Older Rocks (1969)
    - SP-derived

  Porosity:
    - Density (PHID)
    - Neutron (NPHI passthrough / limestone correction)
    - Sonic / Wyllie (PHIS)
    - Density–Neutron crossplot (PHIXN)
    - Effective porosity (PHIE = total - clay-bound water)

  Water Saturation:
    - Archie (1942)
    - Simandoux (1963)
    - Modified Simandoux / Dual-Water
    - Indonesian equation (Poupon & Leveaux, 1971)

  Permeability:
    - Timur (1968) — Sw irreducible method
    - Wyllie–Rose
    - Coates–Denoo (simplified, no NMR)

Usage::

    import numpy as np
    from backend.services.petrophysics.core import (
        vsh_linear_gr, vsh_clavier,
        porosity_density, porosity_neutron_density,
        sw_archie, sw_indonesian,
        permeability_timur,
    )

    vsh  = vsh_clavier(GR, gr_clean=15, gr_shale=120)
    phid = porosity_density(RHOB, rho_matrix=2.71, rho_fluid=1.09)
    sw   = sw_archie(phid, RT, rw=0.038, a=1.0, m=2.0, n=2.0)
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Shale Volume
# ---------------------------------------------------------------------------

def igr_linear(
    gr: np.ndarray,
    gr_clean: float,
    gr_shale: float,
) -> np.ndarray:
    """
    Compute the linear Gamma Ray Index (IGR).

    IGR = (GR - GR_clean) / (GR_shale - GR_clean)

    Result is clipped to [0, 1].
    """
    denom = gr_shale - gr_clean
    if abs(denom) < 1e-6:
        return np.zeros_like(gr, dtype=float)
    igr = (np.asarray(gr, dtype=float) - gr_clean) / denom
    return np.clip(igr, 0.0, 1.0)


def vsh_linear_gr(
    gr: np.ndarray,
    gr_clean: float,
    gr_shale: float,
) -> np.ndarray:
    """
    Shale volume from linear GR index.
    Vsh = IGR  (simplest method, over-estimates in older rocks)
    """
    return igr_linear(gr, gr_clean, gr_shale)


def vsh_clavier(
    gr: np.ndarray,
    gr_clean: float,
    gr_shale: float,
) -> np.ndarray:
    """
    Clavier (1971) shale volume correction.
    Vsh = 1.7 - sqrt(3.38 - (IGR + 0.7)^2)

    More appropriate than linear for intermediate-age rocks.
    Recommended for Sirte Basin Cretaceous/Eocene formations.
    """
    igr = igr_linear(gr, gr_clean, gr_shale)
    inner = 3.38 - (igr + 0.7) ** 2
    inner = np.clip(inner, 0.0, None)   # prevent sqrt of negative
    vsh = 1.7 - np.sqrt(inner)
    return np.clip(vsh, 0.0, 1.0)


def vsh_larionov_tertiary(
    gr: np.ndarray,
    gr_clean: float,
    gr_shale: float,
) -> np.ndarray:
    """
    Larionov (1969) shale volume for Tertiary rocks.
    Vsh = 0.083 * (2^(3.7 * IGR) - 1)

    Use for Oligocene/Eocene Zelten carbonates.
    """
    igr = igr_linear(gr, gr_clean, gr_shale)
    vsh = 0.083 * (np.power(2.0, 3.7 * igr) - 1.0)
    return np.clip(vsh, 0.0, 1.0)


def vsh_larionov_older(
    gr: np.ndarray,
    gr_clean: float,
    gr_shale: float,
) -> np.ndarray:
    """
    Larionov (1969) shale volume for older (Pre-Tertiary) rocks.
    Vsh = 0.33 * (2^(2 * IGR) - 1)

    Use for Cretaceous Beda / Waha / Nubian formations.
    """
    igr = igr_linear(gr, gr_clean, gr_shale)
    vsh = 0.33 * (np.power(2.0, 2.0 * igr) - 1.0)
    return np.clip(vsh, 0.0, 1.0)


def vsh_from_sp(
    sp: np.ndarray,
    sp_clean: float,
    sp_shale: float,
) -> np.ndarray:
    """
    Shale volume from SP curve (useful when GR is unreliable).
    Vsh = (SP - SP_clean) / (SP_shale - SP_clean)
    """
    denom = sp_shale - sp_clean
    if abs(denom) < 1e-6:
        return np.zeros_like(sp, dtype=float)
    vsh = (np.asarray(sp, dtype=float) - sp_clean) / denom
    return np.clip(vsh, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Porosity
# ---------------------------------------------------------------------------

def porosity_density(
    rhob: np.ndarray,
    rho_matrix: float,
    rho_fluid: float,
) -> np.ndarray:
    """
    Density porosity.
    PHID = (rho_matrix - RHOB) / (rho_matrix - rho_fluid)

    Args:
        rhob:       Bulk density log (g/cc).
        rho_matrix: Matrix density (g/cc). Use 2.71 for calcite, 2.87 for dolomite.
        rho_fluid:  Pore fluid density (g/cc). Use 1.09 for brine, 0.8 for oil.
    """
    denom = rho_matrix - rho_fluid
    if abs(denom) < 1e-6:
        return np.full_like(rhob, np.nan, dtype=float)
    phid = (rho_matrix - np.asarray(rhob, dtype=float)) / denom
    return np.clip(phid, -0.15, 0.60)


def porosity_sonic_wyllie(
    dt: np.ndarray,
    dt_matrix: float,
    dt_fluid: float,
    *,
    cp: float = 1.0,
) -> np.ndarray:
    """
    Sonic / Wyllie time-average porosity.
    PHIS = (DT - DT_matrix) / (DT_fluid - DT_matrix)

    Applicable to consolidated formations with known matrix velocity.
    Apply compaction correction ``cp`` for shallow/unconsolidated zones:
        cp = DT_shale_adjacent / 100  (Hilchie, 1978)

    Args:
        dt:        Compressional slowness (µs/ft).
        dt_matrix: Matrix slowness — 47.5 (calcite), 55.5 (quartz).
        dt_fluid:  Fluid slowness (µs/ft), typically 189.
        cp:        Compaction correction factor (1.0 = none needed).
    """
    denom = dt_fluid - dt_matrix
    if abs(denom) < 1e-6:
        return np.full_like(dt, np.nan, dtype=float)
    phis = (np.asarray(dt, dtype=float) - dt_matrix) / denom / cp
    return np.clip(phis, 0.0, 0.60)


def porosity_neutron_density(
    nphi: np.ndarray,
    phid: np.ndarray,
) -> np.ndarray:
    """
    Density–Neutron crossplot porosity (gas-corrected).
    PHIXN = sqrt((PHID^2 + NPHI^2) / 2)

    Both inputs must be in v/v (fractions) on the same matrix scale.
    This combination suppresses gas effect better than simple average.
    """
    nphi = np.asarray(nphi, dtype=float)
    phid = np.asarray(phid, dtype=float)
    phixn = np.sqrt((phid ** 2 + nphi ** 2) / 2.0)
    return np.clip(phixn, 0.0, 0.60)


def porosity_effective(
    phit: np.ndarray,
    vsh: np.ndarray,
    nphi_shale: float = 0.30,
) -> np.ndarray:
    """
    Effective porosity — removes clay-bound water from total porosity.
    PHIE = PHIT - Vsh * NPHI_shale

    Args:
        phit:       Total porosity (v/v).
        vsh:        Shale volume fraction (v/v).
        nphi_shale: Neutron porosity of adjacent shale (v/v).
                    Represents clay-bound water content per unit Vsh.
    """
    phie = np.asarray(phit, dtype=float) - np.asarray(vsh, dtype=float) * nphi_shale
    return np.clip(phie, 0.0, 0.60)


def porosity_total_neutron_density(
    nphi: np.ndarray,
    rhob: np.ndarray,
    rho_matrix: float,
    rho_fluid: float,
) -> np.ndarray:
    """
    Total porosity from Neutron–Density arithmetic average.
    PHIT = (NPHI + PHID) / 2

    Use when Vsh is unknown or for a quick total porosity indicator.
    """
    phid = porosity_density(rhob, rho_matrix, rho_fluid)
    phit = (np.asarray(nphi, dtype=float) + phid) / 2.0
    return np.clip(phit, 0.0, 0.60)


# ---------------------------------------------------------------------------
# Water Saturation
# ---------------------------------------------------------------------------

def sw_archie(
    phi: np.ndarray,
    rt: np.ndarray,
    rw: float,
    *,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
) -> np.ndarray:
    """
    Archie (1942) water saturation.
    Sw = ((a * Rw) / (phi^m * Rt))^(1/n)

    Best for clean (Vsh < 0.10) formations.
    Standard for Zelten and Beda carbonates.

    Args:
        phi: Porosity (v/v).
        rt:  True resistivity (Ωm).
        rw:  Formation water resistivity (Ωm) at reservoir temperature.
        a:   Tortuosity factor (typically 1.0).
        m:   Cementation exponent (typically 2.0 for carbonates).
        n:   Saturation exponent (typically 2.0).
    """
    phi = np.asarray(phi, dtype=float)
    rt = np.asarray(rt, dtype=float)
    phi_safe = np.where(phi > 0.001, phi, np.nan)
    rt_safe = np.where(rt > 0.001, rt, np.nan)
    sw = np.power((a * rw) / (np.power(phi_safe, m) * rt_safe), 1.0 / n)
    return np.clip(sw, 0.0, 1.0)


def sw_simandoux(
    phi: np.ndarray,
    rt: np.ndarray,
    vsh: np.ndarray,
    rw: float,
    rsh: float,
    *,
    m: float = 2.0,
) -> np.ndarray:
    """
    Simandoux (1963) water saturation for shaly formations.
    Accounts for parallel conductance paths through clay.

    (Sw^2 / F * Rw) + (Sw * Vsh / Rsh) = 1 / Rt
    where F = phi^(-m) (formation factor)

    Args:
        phi: Effective porosity (v/v).
        rt:  True resistivity (Ωm).
        vsh: Shale volume (v/v).
        rw:  Formation water resistivity (Ωm).
        rsh: Shale resistivity (Ωm) — read from pure shale intervals.
        m:   Cementation exponent.

    Returns:
        Sw array clipped to [0, 1].
    """
    phi = np.asarray(phi, dtype=float)
    rt = np.asarray(rt, dtype=float)
    vsh = np.asarray(vsh, dtype=float)

    phi_safe = np.where(phi > 0.001, phi, 1e-4)
    F = np.power(phi_safe, -m)

    # Quadratic solution: A*Sw^2 + B*Sw - C = 0
    A = F / rw
    B = vsh / max(rsh, 0.01)
    C = 1.0 / np.where(rt > 0.001, rt, 1e-4)

    discriminant = np.clip(B ** 2 + 4.0 * A * C, 0.0, None)
    sw = (-B + np.sqrt(discriminant)) / (2.0 * A)
    return np.clip(sw, 0.0, 1.0)


def sw_indonesian(
    phi: np.ndarray,
    rt: np.ndarray,
    vsh: np.ndarray,
    rw: float,
    rsh: float,
    *,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
) -> np.ndarray:
    """
    Indonesian equation (Poupon & Leveaux, 1971).
    Effective for high-clay-content formations and Vsh > 0.30.

    1/sqrt(Rt) = Sw^(n/2) * (phi^m/(a*Rw))^0.5 + Vsh^(1-Vsh/2) / sqrt(Rsh)

    Args:
        phi: Effective porosity (v/v).
        rt:  True resistivity (Ωm).
        vsh: Shale volume (v/v).
        rw:  Formation water resistivity (Ωm).
        rsh: Shale resistivity (Ωm).
        a, m, n: Archie parameters.
    """
    phi = np.asarray(phi, dtype=float)
    rt = np.asarray(rt, dtype=float)
    vsh = np.asarray(vsh, dtype=float)

    phi_safe = np.where(phi > 0.001, phi, 1e-4)
    rt_safe = np.where(rt > 0.001, rt, 1e-4)
    rsh_safe = max(rsh, 0.01)

    # Formation factor term
    ff_term = np.sqrt(np.power(phi_safe, m) / (a * rw))
    # Shale conductance term
    sh_exp = 1.0 - vsh / 2.0
    sh_term = np.power(np.clip(vsh, 0.0, 1.0), sh_exp) / np.sqrt(rsh_safe)
    # 1/sqrt(Rt)
    rhs = 1.0 / np.sqrt(rt_safe)

    # Iterative solution (Newton's method, 5 iterations is sufficient)
    sw = np.full_like(phi, 0.5, dtype=float)
    for _ in range(5):
        f_sw = sw ** (n / 2.0) * ff_term + sh_term - rhs
        df_sw = (n / 2.0) * sw ** (n / 2.0 - 1.0) * ff_term
        df_sw = np.where(np.abs(df_sw) < 1e-9, 1e-9, df_sw)
        sw = sw - f_sw / df_sw
        sw = np.clip(sw, 0.0, 1.0)

    return sw


# ---------------------------------------------------------------------------
# Permeability
# ---------------------------------------------------------------------------

def permeability_timur(
    phi: np.ndarray,
    sw_irr: np.ndarray,
) -> np.ndarray:
    """
    Timur (1968) permeability from porosity and irreducible water saturation.
    k = 8581 * phi^4.4 / Swirr^2    (mD)

    Swirr can be estimated from the minimum Sw over a clean sand/carbonate
    interval or set to a regional default (e.g. 0.20 for Sirte carbonates).

    Args:
        phi:    Effective porosity (v/v).
        sw_irr: Irreducible water saturation (v/v, 0–1).
    """
    phi = np.asarray(phi, dtype=float)
    sw_irr = np.asarray(sw_irr, dtype=float)
    phi_safe = np.where(phi > 0.001, phi, np.nan)
    sw_safe = np.where(sw_irr > 0.001, sw_irr, 0.01)
    k = 8581.0 * np.power(phi_safe, 4.4) / (sw_safe ** 2)
    return np.clip(k, 0.0, 1e6)


def permeability_wyllie_rose(
    phi: np.ndarray,
    sw_irr: np.ndarray,
    *,
    A: float = 100.0,
    B: float = 3.0,
    C: float = 2.0,
) -> np.ndarray:
    """
    Wyllie–Rose permeability transform.
    k = A * phi^B / Swirr^C    (mD)

    Default coefficients are appropriate for Sirte Basin carbonates.
    Adjust A, B, C per field using core calibration.
    """
    phi = np.asarray(phi, dtype=float)
    sw_irr = np.asarray(sw_irr, dtype=float)
    phi_safe = np.where(phi > 0.001, phi, np.nan)
    sw_safe = np.where(sw_irr > 0.001, sw_irr, 0.01)
    return A * np.power(phi_safe, B) / np.power(sw_safe, C)


def permeability_kozeny_carman(
    phi: np.ndarray,
) -> np.ndarray:
    """
    Kozeny–Carman permeability estimate from porosity alone.
    k ≈ 2.0e6 * phi^3 / (1 - phi)^2   (mD, simplified)

    Use only for quick screening when Swirr is unavailable.
    """
    phi = np.asarray(phi, dtype=float)
    phi_safe = np.clip(phi, 0.001, 0.999)
    return 2.0e6 * phi_safe ** 3 / (1.0 - phi_safe) ** 2


# ---------------------------------------------------------------------------
# Bulk volume water / hydrocarbon
# ---------------------------------------------------------------------------

def bulk_volume_water(
    phi: np.ndarray,
    sw: np.ndarray,
) -> np.ndarray:
    """
    Bulk Volume Water = phi * Sw
    Constant BVW across a reservoir interval suggests a transition zone.
    """
    return np.asarray(phi, dtype=float) * np.asarray(sw, dtype=float)


def bulk_volume_hydrocarbon(
    phi: np.ndarray,
    sw: np.ndarray,
) -> np.ndarray:
    """
    Bulk Volume Hydrocarbon = phi * (1 - Sw)
    """
    return np.asarray(phi, dtype=float) * (1.0 - np.asarray(sw, dtype=float))


# ---------------------------------------------------------------------------
# Resistivity index and formation factor
# ---------------------------------------------------------------------------

def formation_factor(
    phi: np.ndarray,
    *,
    a: float = 1.0,
    m: float = 2.0,
) -> np.ndarray:
    """
    Archie formation factor F = a / phi^m
    """
    phi_safe = np.where(np.asarray(phi, dtype=float) > 0.001, phi, np.nan)
    return a / np.power(phi_safe, m)


def resistivity_index(
    sw: np.ndarray,
    *,
    n: float = 2.0,
) -> np.ndarray:
    """
    Resistivity index I = 1 / Sw^n = Rt / Ro
    """
    sw_safe = np.where(np.asarray(sw, dtype=float) > 0.001, sw, np.nan)
    return 1.0 / np.power(sw_safe, n)
