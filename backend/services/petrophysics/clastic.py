"""
QlSAD Clastic Petrophysics — Murzuq / Ghadames / Nubian
==========================================================
Sandstone-specific workflows calibrated for Libyan Palaeozoic
and Mesozoic clastic reservoir systems:
  - Mamuniyat Sandstone (Murzuq Basin)
  - Akakus / Acacus Sandstone (Ghadames Basin)
  - Nubian Sandstone (Sirte Basin basement / regional)
  - Tanezzuft Shale (regional seal / source rock context)

Clastic reservoirs in Libya differ from carbonates in:
  - Strong SP deflections (fresh formation water in some Murzuq fields)
  - GR-dominated Vsh (few radioactive cements)
  - Humble formula (a = 0.81) for cemented sandstones
  - Higher irreducible water saturation in fine-grained facies
  - Tight/low-permeability streaks common in Akakus

This module provides:
  - Sand/shale facies classification
  - Clastic net-pay evaluation with grain-size proxy
  - SP-derived Rw estimation (Murzuq fresh-water zones)
  - Shaly sand porosity corrections
  - Permeability–porosity transforms for Libyan clastics

Usage::

    from backend.services.petrophysics.clastic import ClasticWorkflow
    from backend.services.petrophysics.calibration import get_calibration
    from backend.config.settings import LibyanBasin

    cal = get_calibration(LibyanBasin.MURZUQ)
    workflow = ClasticWorkflow(calibration=cal, formation="MAMUNIYAT")
    result = workflow.run(
        depth=depth, gr=gr, rhob=rhob, nphi=nphi, rt=rt, sp=sp,
    )
    print(result.to_summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.core.logging import get_logger
from backend.services.petrophysics.calibration import BasinCalibration
from backend.services.petrophysics.core import (
    bulk_volume_hydrocarbon,
    bulk_volume_water,
    permeability_timur,
    permeability_wyllie_rose,
    porosity_density,
    porosity_effective,
    porosity_neutron_density,
    porosity_sonic_wyllie,
    sw_archie,
    sw_indonesian,
    sw_simandoux,
    vsh_larionov_older,
    vsh_linear_gr,
    vsh_from_sp,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Facies labels
# ---------------------------------------------------------------------------

FACIES_CLEAN_SAND = "CLEAN_SAND"
FACIES_SHALY_SAND = "SHALY_SAND"
FACIES_SANDY_SHALE = "SANDY_SHALE"
FACIES_SHALE = "SHALE"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ClasticResult:
    """Output of the clastic petrophysical workflow."""
    depth: np.ndarray
    vsh: np.ndarray
    phid: np.ndarray
    phit: np.ndarray
    phie: np.ndarray
    sw: np.ndarray
    sw_method: str
    bvw: np.ndarray
    bvhc: np.ndarray
    perm_md: np.ndarray
    facies: np.ndarray             # string labels per sample
    net_pay_mask: np.ndarray
    rw_estimated: float
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def gross_thickness_m(self) -> float:
        if len(self.depth) < 2:
            return 0.0
        return float(self.depth[-1] - self.depth[0])

    @property
    def net_pay_m(self) -> float:
        if len(self.depth) < 2:
            return 0.0
        step = float(np.median(np.diff(self.depth)))
        return float(self.net_pay_mask.sum() * step)

    @property
    def net_to_gross(self) -> float:
        gross = self.gross_thickness_m
        return self.net_pay_m / gross if gross > 0 else 0.0

    def to_summary(self) -> dict[str, Any]:
        net = self.net_pay_mask
        return {
            "gross_thickness_m": round(self.gross_thickness_m, 2),
            "net_pay_m": round(self.net_pay_m, 2),
            "net_to_gross": round(self.net_to_gross, 3),
            "avg_phie_net": round(float(np.nanmean(self.phie[net])) if net.any() else 0.0, 4),
            "avg_sw_net": round(float(np.nanmean(self.sw[net])) if net.any() else 1.0, 4),
            "avg_perm_net_md": round(float(np.nanmean(self.perm_md[net])) if net.any() else 0.0, 3),
            "sw_method": self.sw_method,
            "rw_used_ohm_m": round(self.rw_estimated, 4),
            "facies_counts": {
                label: int((self.facies == label).sum())
                for label in [FACIES_CLEAN_SAND, FACIES_SHALY_SAND,
                               FACIES_SANDY_SHALE, FACIES_SHALE]
            },
        }


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

class ClasticWorkflow:
    """
    Full clastic petrophysical workflow for Libyan sandstone reservoirs.

    Args:
        calibration: Basin calibration from ``get_calibration()``.
        formation:   Optional formation name for formation-specific Rw lookup.
    """

    def __init__(
        self,
        calibration: BasinCalibration,
        *,
        formation: str | None = None,
    ) -> None:
        self._cal = calibration
        self._formation = formation

    def run(
        self,
        depth: np.ndarray,
        gr: np.ndarray,
        rhob: np.ndarray,
        nphi: np.ndarray,
        rt: np.ndarray,
        *,
        sp: np.ndarray | None = None,
        dt: np.ndarray | None = None,
        rsh: float = 2.5,
        sw_irr: float = 0.25,
        vsh_method: str = "larionov_older",
        sp_baseline_clean: float | None = None,
        sp_baseline_shale: float | None = None,
    ) -> ClasticResult:
        """
        Execute the full clastic interpretation workflow.

        Args:
            depth:      Depth array (m), regularly sampled.
            gr:         Gamma Ray (API).
            rhob:       Bulk Density (g/cc).
            nphi:       Neutron Porosity (v/v, limestone units).
            rt:         True Resistivity (Ωm).
            sp:         Spontaneous Potential (mV) — optional.
            dt:         Compressional Slowness (µs/ft) — optional.
            rsh:        Shale resistivity (Ωm).
            sw_irr:     Irreducible water saturation.
            vsh_method: Shale volume method — larionov_older, linear, sp.
            sp_baseline_clean: SP value of clean sand (mV) — needed if vsh_method='sp'.
            sp_baseline_shale: SP value of shale (mV) — needed if vsh_method='sp'.
        """
        cal = self._cal
        mat = cal.matrix
        archie = cal.archie

        # Rw estimation
        rw = self._get_rw(depth, sp=sp, rt_clean=rt,
                          sp_clean=sp_baseline_clean, sp_shale=sp_baseline_shale)

        # 1. Shale Volume
        vsh = self._compute_vsh(
            gr, sp=sp, method=vsh_method,
            sp_clean=sp_baseline_clean, sp_shale=sp_baseline_shale,
        )

        # 2. Porosity (quartz matrix for clastics)
        phid = porosity_density(rhob, mat.rho_quartz, mat.rho_fluid_brine)

        if dt is not None:
            phis = porosity_sonic_wyllie(dt, mat.dt_quartz, mat.dt_fluid)
            phit = (phid + phis) / 2.0   # average density and sonic
        else:
            phit = porosity_neutron_density(
                np.asarray(nphi, dtype=float), phid
            )

        phie = porosity_effective(phit, vsh, nphi_shale=mat.nphi_shale)

        # 3. Facies classification
        facies = self._classify_facies(vsh, phie)

        # 4. Water Saturation
        sw, sw_method = self._compute_sw(
            phie, rt, vsh, rw=rw, rsh=rsh,
            archie_a=archie.a, archie_m=archie.m, archie_n=archie.n,
        )

        # 5. Derived volumes
        bvw = bulk_volume_water(phie, sw)
        bvhc = bulk_volume_hydrocarbon(phie, sw)

        # 6. Permeability (Timur is better for clastics)
        sw_irr_arr = np.full_like(phie, sw_irr)
        perm = permeability_timur(phie, sw_irr_arr)

        # 7. Net pay
        co = cal.cutoffs
        net_pay = (
            (vsh <= co.vsh_max) &
            (phie >= co.phie_min_clastic) &
            (sw <= co.sw_max) &
            (rt >= co.rt_min) &
            ~np.isnan(phie) &
            ~np.isnan(sw)
        )

        logger.info(
            "clastic_workflow_complete",
            formation=self._formation or "unknown",
            basin=cal.basin.value,
            samples=len(depth),
        )

        return ClasticResult(
            depth=np.asarray(depth, dtype=float),
            vsh=vsh,
            phid=phid,
            phit=phit,
            phie=phie,
            sw=sw,
            sw_method=sw_method,
            bvw=bvw,
            bvhc=bvhc,
            perm_md=perm,
            facies=facies,
            net_pay_mask=net_pay,
            rw_estimated=rw,
            flags={"rw_used": rw},
        )

    # ------------------------------------------------------------------
    # Rw estimation
    # ------------------------------------------------------------------

    def _get_rw(
        self,
        depth: np.ndarray,
        *,
        sp: np.ndarray | None,
        rt_clean: np.ndarray,
        sp_clean: float | None,
        sp_shale: float | None,
    ) -> float:
        """
        Estimate Rw:
          1. Formation database lookup (preferred)
          2. SP method (if SP and baselines provided)
          3. Arp's temperature-corrected default
        """
        # 1. Formation DB
        if self._formation:
            fw = self._cal.get_formation_water(self._formation)
            if fw:
                return fw.rw_ohm_m

        # 2. SP method: SSP = -K * log(Rmf / Rw)
        # K ≈ 71 + 0.133 * T(°F)
        if sp is not None and sp_clean is not None and sp_shale is not None:
            ssp = abs(sp_clean - sp_shale)
            if ssp > 5.0:
                mean_depth = float(np.nanmean(depth))
                temp_c = self._cal.temperature_at_depth(mean_depth)
                temp_f = temp_c * 9.0 / 5.0 + 32.0
                K = 71.0 + 0.133 * temp_f
                # Rmf from NaCl mud filtrate — assume 0.4 Ωm as regional default
                rmf = 0.40
                import math
                try:
                    rw = rmf / (10 ** (ssp / K))
                    logger.info("rw_from_sp", rw=round(rw, 4), ssp=round(ssp, 1))
                    return float(np.clip(rw, 0.01, 2.0))
                except Exception:
                    pass

        # 3. Temperature-corrected default
        mean_depth = float(np.nanmean(depth))
        temp = self._cal.temperature_at_depth(mean_depth)
        rw_ref = 0.070   # Murzuq/Ghadames average at 85°C
        return float(rw_ref * (85.0 + 21.5) / (temp + 21.5))

    # ------------------------------------------------------------------
    # Vsh dispatch
    # ------------------------------------------------------------------

    def _compute_vsh(
        self,
        gr: np.ndarray,
        *,
        sp: np.ndarray | None,
        method: str,
        sp_clean: float | None,
        sp_shale: float | None,
    ) -> np.ndarray:
        gr_c = self._cal.gr_clean
        gr_s = self._cal.gr_shale
        if method == "linear":
            return vsh_linear_gr(gr, gr_c, gr_s)
        if method == "sp" and sp is not None and sp_clean is not None and sp_shale is not None:
            return vsh_from_sp(sp, sp_clean, sp_shale)
        # Default: Larionov older rocks (Pre-Tertiary clastics)
        return vsh_larionov_older(gr, gr_c, gr_s)

    # ------------------------------------------------------------------
    # Facies
    # ------------------------------------------------------------------

    def _classify_facies(
        self,
        vsh: np.ndarray,
        phie: np.ndarray,
    ) -> np.ndarray:
        """
        Classify each depth sample into a clastic facies using
        Vsh and PHIE thresholds.
        """
        co = self._cal.cutoffs
        n = len(vsh)
        facies = np.full(n, FACIES_SHALE, dtype=object)
        facies[vsh <= 0.15] = FACIES_CLEAN_SAND
        mask_shaly = (vsh > 0.15) & (vsh <= co.vsh_max)
        facies[mask_shaly] = FACIES_SHALY_SAND
        mask_sandy_sh = (vsh > co.vsh_max) & (vsh <= 0.65)
        facies[mask_sandy_sh] = FACIES_SANDY_SHALE
        return facies

    # ------------------------------------------------------------------
    # Sw dispatch
    # ------------------------------------------------------------------

    def _compute_sw(
        self,
        phie: np.ndarray,
        rt: np.ndarray,
        vsh: np.ndarray,
        *,
        rw: float,
        rsh: float,
        archie_a: float,
        archie_m: float,
        archie_n: float,
    ) -> tuple[np.ndarray, str]:
        mean_vsh = float(np.nanmean(vsh))
        if mean_vsh < 0.10:
            return sw_archie(phie, rt, rw, a=archie_a, m=archie_m, n=archie_n), "Archie"
        elif mean_vsh < 0.30:
            return sw_simandoux(phie, rt, vsh, rw, rsh, m=archie_m), "Simandoux"
        else:
            return sw_indonesian(phie, rt, vsh, rw, rsh, a=archie_a, m=archie_m, n=archie_n), "Indonesian"
