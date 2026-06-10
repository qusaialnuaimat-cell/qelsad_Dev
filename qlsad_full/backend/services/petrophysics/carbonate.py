"""
QlSAD Carbonate Petrophysics — Sirte Basin
============================================
Carbonate-specific workflows calibrated for Libyan Sirte Basin reservoirs:
  Zelten (Intisar), Beda, Waha, Dahra, and associated formations.

Carbonate reservoirs in the Sirte Basin are characterised by:
  - Dual porosity (matrix + fractures)
  - Variable diagenesis (dolomitisation, calcite cementation)
  - Strong PE-RHOB lithology discrimination
  - Archie m exponents ranging 1.8–2.2 depending on vuggy vs. intercrystalline pore space
  - Low matrix permeability with fracture-dominated flow

This module implements:
  - Lithology mixing (calcite, dolomite, anhydrite)
  - PE-based lithology solver
  - Dual-porosity characterisation
  - Secondary porosity index
  - Fracture porosity estimation
  - Dolomite correction for density and neutron
  - Carbonate net pay evaluation

Usage::

    from backend.services.petrophysics.carbonate import CarbonateWorkflow
    from backend.services.petrophysics.calibration import get_calibration
    from backend.config.settings import LibyanBasin

    cal = get_calibration(LibyanBasin.SIRTE)
    workflow = CarbonateWorkflow(calibration=cal)

    result = workflow.run(
        depth=depth_arr,
        gr=gr_arr, rhob=rhob_arr, nphi=nphi_arr,
        rt=rt_arr, pe=pe_arr,
    )
    print(result.phie)
    print(result.sw_archie)
    print(result.net_pay_mask)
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
    sw_archie,
    sw_indonesian,
    sw_simandoux,
    vsh_clavier,
    vsh_larionov_tertiary,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Photoelectric factor end-members
# ---------------------------------------------------------------------------
PE_CALCITE = 5.084
PE_DOLOMITE = 3.142
PE_ANHYDRITE = 5.055
PE_QUARTZ = 1.806
PE_SHALE_AVG = 3.45    # average — varies widely with clay type

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class CarbonateResult:
    """
    Output of a carbonate petrophysical workflow run.
    All arrays are aligned to the same depth vector.
    """
    depth: np.ndarray
    vsh: np.ndarray
    phid: np.ndarray           # Density porosity
    phit: np.ndarray           # Total porosity (density–neutron)
    phie: np.ndarray           # Effective porosity
    phi_secondary: np.ndarray  # Secondary (vuggy / fracture) porosity index
    sw_archie: np.ndarray
    sw_method: str             # Which Sw method was used
    bvw: np.ndarray            # Bulk Volume Water
    bvhc: np.ndarray           # Bulk Volume Hydrocarbon
    perm_md: np.ndarray        # Permeability (mD)
    lithology: np.ndarray      # Estimated calcite fraction (0–1)
    net_pay_mask: np.ndarray   # Boolean mask of net pay intervals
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

    @property
    def average_phie_net(self) -> float:
        net = self.phie[self.net_pay_mask]
        return float(np.nanmean(net)) if net.size else 0.0

    @property
    def average_sw_net(self) -> float:
        sw = self.sw_archie[self.net_pay_mask]
        return float(np.nanmean(sw)) if sw.size else 1.0

    def to_summary(self) -> dict[str, Any]:
        return {
            "gross_thickness_m": round(self.gross_thickness_m, 2),
            "net_pay_m": round(self.net_pay_m, 2),
            "net_to_gross": round(self.net_to_gross, 3),
            "avg_phie_net": round(self.average_phie_net, 4),
            "avg_sw_net": round(self.average_sw_net, 4),
            "avg_perm_net_md": round(
                float(np.nanmean(self.perm_md[self.net_pay_mask]))
                if self.net_pay_mask.any() else 0.0, 3
            ),
            "sw_method": self.sw_method,
        }


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

class CarbonateWorkflow:
    """
    Full carbonate petrophysical workflow for Sirte Basin formations.

    Applies lithology discrimination, dual-porosity assessment,
    water saturation, and net pay evaluation.

    Args:
        calibration: Basin calibration from ``get_calibration()``.
        formation:   Optional formation name (e.g. ``"ZELTEN"``) for
                     formation-specific Rw and Archie parameters.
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
        pe: np.ndarray | None = None,
        dt: np.ndarray | None = None,
        rsh: float = 2.0,
        sw_irr: float = 0.20,
        vsh_method: str = "larionov_tertiary",
    ) -> CarbonateResult:
        """
        Execute the full carbonate interpretation workflow.

        Args:
            depth:       Depth array (m), regularly sampled.
            gr:          Gamma Ray (API).
            rhob:        Bulk Density (g/cc).
            nphi:        Neutron Porosity (v/v, limestone scale).
            rt:          True Resistivity (Ωm).
            pe:          Photoelectric Factor (b/e) — optional.
            dt:          Sonic slowness (µs/ft) — optional.
            rsh:         Shale resistivity (Ωm) for Simandoux/Indonesian.
            sw_irr:      Irreducible water saturation (v/v) for permeability.
            vsh_method:  One of: linear, clavier, larionov_tertiary, larionov_older.

        Returns:
            ``CarbonateResult`` with all computed curves and summary statistics.
        """
        cal = self._cal
        mat = cal.matrix
        archie = cal.archie

        # Retrieve formation water Rw
        rw = self._get_rw(depth)

        # 1. Shale Volume
        vsh = self._compute_vsh(gr, method=vsh_method)

        # 2. Matrix density — adjust for dolomite when PE available
        rho_matrix = self._estimate_matrix_density(rhob, nphi, pe)

        # 3. Porosity
        phid = porosity_density(rhob, rho_matrix, mat.rho_fluid_brine)
        nphi_clean = np.asarray(nphi, dtype=float)
        phit = porosity_neutron_density(nphi_clean, phid)
        phie = porosity_effective(phit, vsh, nphi_shale=mat.nphi_shale)

        # 4. Secondary / fracture porosity index
        phi_secondary = self._secondary_porosity_index(phit, dt, mat)

        # 5. Water Saturation
        sw, sw_method = self._compute_sw(
            phie, rt, vsh, rw=rw, rsh=rsh,
            archie_a=archie.a, archie_m=archie.m, archie_n=archie.n,
        )

        # 6. Derived volumes
        bvw = bulk_volume_water(phie, sw)
        bvhc = bulk_volume_hydrocarbon(phie, sw)

        # 7. Permeability
        sw_irr_arr = np.full_like(phie, sw_irr)
        perm = permeability_wyllie_rose(phie, sw_irr_arr, A=100.0, B=3.0, C=2.0)

        # 8. Lithology (calcite fraction from PE)
        lithology = self._pe_lithology(pe, rhob) if pe is not None else np.full_like(depth, np.nan)

        # 9. Net pay mask
        co = cal.cutoffs
        net_pay = (
            (vsh <= co.vsh_max) &
            (phie >= co.phie_min_carbonate) &
            (sw <= co.sw_max) &
            (rt >= co.rt_min) &
            ~np.isnan(phie) &
            ~np.isnan(sw)
        )

        logger.info(
            "carbonate_workflow_complete",
            formation=self._formation or "unknown",
            basin=cal.basin.value,
            samples=len(depth),
            net_pay_m=round(float(net_pay.sum() * float(np.median(np.diff(depth)))), 2) if len(depth) > 1 else 0.0,
        )

        return CarbonateResult(
            depth=np.asarray(depth, dtype=float),
            vsh=vsh,
            phid=phid,
            phit=phit,
            phie=phie,
            phi_secondary=phi_secondary,
            sw_archie=sw,
            sw_method=sw_method,
            bvw=bvw,
            bvhc=bvhc,
            perm_md=perm,
            lithology=lithology,
            net_pay_mask=net_pay,
            flags={"rw_used": rw, "rho_matrix": float(np.nanmedian(rho_matrix))},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_rw(self, depth: np.ndarray) -> float:
        """Retrieve Rw from formation water database or derive from temperature."""
        if self._formation:
            fw = self._cal.get_formation_water(self._formation)
            if fw:
                return fw.rw_ohm_m
        # Default Sirte Basin Rw at mean depth
        mean_depth = float(np.nanmean(depth))
        temp = self._cal.temperature_at_depth(mean_depth)
        # Arp's formula: Rw(T) ≈ Rw(75°C) * (75 + 21.5) / (T + 21.5)
        rw_ref = 0.040   # Sirte average at 75°C
        return rw_ref * (75.0 + 21.5) / (temp + 21.5)

    def _compute_vsh(
        self,
        gr: np.ndarray,
        method: str,
    ) -> np.ndarray:
        """Dispatch shale volume calculation to the requested method."""
        gr_c = self._cal.gr_clean
        gr_s = self._cal.gr_shale
        if method == "clavier":
            return vsh_clavier(gr, gr_c, gr_s)
        if method == "larionov_older":
            from backend.services.petrophysics.core import vsh_larionov_older
            return vsh_larionov_older(gr, gr_c, gr_s)
        # Default: larionov_tertiary (appropriate for Sirte Eocene/Cretaceous)
        return vsh_larionov_tertiary(gr, gr_c, gr_s)

    def _estimate_matrix_density(
        self,
        rhob: np.ndarray,
        nphi: np.ndarray,
        pe: np.ndarray | None,
    ) -> np.ndarray:
        """
        Estimate matrix density depth-by-depth.
        Uses PE to distinguish calcite (2.71) from dolomite (2.87).
        Falls back to calcite when PE is absent.
        """
        if pe is None:
            return np.full_like(rhob, self._cal.matrix.rho_calcite)
        pe = np.asarray(pe, dtype=float)
        # Simple two-mineral PE mixing: calcite PE=5.08, dolomite PE=3.14
        dol_frac = np.clip(
            (PE_CALCITE - pe) / (PE_CALCITE - PE_DOLOMITE), 0.0, 1.0
        )
        rho_mat = (
            (1.0 - dol_frac) * self._cal.matrix.rho_calcite
            + dol_frac * self._cal.matrix.rho_dolomite
        )
        return rho_mat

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
        """
        Select and apply the appropriate Sw method based on Vsh distribution.
        Returns (sw_array, method_name_string).
        """
        mean_vsh = float(np.nanmean(vsh))
        if mean_vsh < 0.15:
            return (
                sw_archie(phie, rt, rw, a=archie_a, m=archie_m, n=archie_n),
                "Archie",
            )
        elif mean_vsh < 0.35:
            return (
                sw_simandoux(phie, rt, vsh, rw, rsh, m=archie_m),
                "Simandoux",
            )
        else:
            return (
                sw_indonesian(phie, rt, vsh, rw, rsh, a=archie_a, m=archie_m, n=archie_n),
                "Indonesian",
            )

    def _secondary_porosity_index(
        self,
        phit: np.ndarray,
        dt: np.ndarray | None,
        mat: Any,
    ) -> np.ndarray:
        """
        Secondary Porosity Index (SPI) = PHIt - PHIsonicWyllie.
        Positive SPI indicates vuggy or fracture porosity.
        Requires sonic log.
        """
        if dt is None:
            return np.zeros_like(phit)
        from backend.services.petrophysics.core import porosity_sonic_wyllie
        phis = porosity_sonic_wyllie(dt, mat.dt_calcite, mat.dt_fluid)
        spi = phit - phis
        return np.clip(spi, 0.0, 0.30)

    def _pe_lithology(
        self,
        pe: np.ndarray,
        rhob: np.ndarray,
    ) -> np.ndarray:
        """
        Estimate calcite volume fraction from PE and RHOB.
        Simple two-mineral (calcite + dolomite) linear solution.
        """
        pe = np.asarray(pe, dtype=float)
        calcite_frac = np.clip(
            (pe - PE_DOLOMITE) / (PE_CALCITE - PE_DOLOMITE), 0.0, 1.0
        )
        return calcite_frac
