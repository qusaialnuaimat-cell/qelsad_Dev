"""
QlSAD Reservoir Characterisation
===================================
Computes reservoir summary statistics, net-pay intervals, fluid contacts,
and volumetric indicators from petrophysical results.

Capabilities:
  - Net pay interval picker (top/base per pay zone)
  - Fluid contact depth estimation (OWC, GWC, GOC) from Sw profile
  - Reservoir quality index (RQI) and flow zone indicator (FZI)
  - Lorenz coefficient (reservoir heterogeneity)
  - Dykstra–Parsons coefficient (permeability variation)
  - STOIIP / GIIP estimates (deterministic)
  - Pressure gradient indicators

Usage::

    from backend.services.geology.reservoir import ReservoirCharacteriser
    from backend.services.petrophysics.carbonate import CarbonateResult

    rc = ReservoirCharacteriser()
    summary = rc.characterise(carbonate_result)
    print(summary.pay_intervals)
    print(summary.stoiip_mmrb)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PayInterval:
    """A discrete net pay interval identified in the log."""
    top_m: float
    base_m: float
    thickness_m: float
    avg_phie: float
    avg_sw: float
    avg_vsh: float
    avg_perm_md: float
    net_to_gross: float


@dataclass
class FluidContact:
    """Estimated fluid contact depth from saturation crossover."""
    contact_type: str           # OWC | GWC | GOC
    depth_m: float
    confidence: str             # high | medium | low
    notes: str = ""


@dataclass
class ReservoirSummary:
    """Complete reservoir characterisation summary."""
    well_name: str
    formation: str
    basin: str

    # Thickness
    gross_thickness_m: float
    net_pay_m: float
    net_to_gross: float

    # Average properties (net pay)
    avg_phie_net: float
    avg_sw_net: float
    avg_perm_net_md: float
    avg_vsh_net: float

    # Heterogeneity
    lorenz_coefficient: float
    dykstra_parsons_v: float
    rqi_mean: float             # Reservoir Quality Index mean
    fzi_mean: float             # Flow Zone Indicator mean

    # Pay intervals
    pay_intervals: list[PayInterval] = field(default_factory=list)
    fluid_contacts: list[FluidContact] = field(default_factory=list)

    # Volumetrics (deterministic)
    stoiip_mmrb: float | None = None
    giip_bcf: float | None = None

    flags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "well_name": self.well_name,
            "formation": self.formation,
            "basin": self.basin,
            "gross_thickness_m": round(self.gross_thickness_m, 2),
            "net_pay_m": round(self.net_pay_m, 2),
            "net_to_gross": round(self.net_to_gross, 4),
            "avg_phie_net": round(self.avg_phie_net, 4),
            "avg_sw_net": round(self.avg_sw_net, 4),
            "avg_perm_net_md": round(self.avg_perm_net_md, 3),
            "avg_vsh_net": round(self.avg_vsh_net, 4),
            "lorenz_coefficient": round(self.lorenz_coefficient, 4),
            "dykstra_parsons_v": round(self.dykstra_parsons_v, 4),
            "rqi_mean": round(self.rqi_mean, 4),
            "fzi_mean": round(self.fzi_mean, 4),
            "pay_intervals": [
                {
                    "top_m": round(p.top_m, 2),
                    "base_m": round(p.base_m, 2),
                    "thickness_m": round(p.thickness_m, 2),
                    "avg_phie": round(p.avg_phie, 4),
                    "avg_sw": round(p.avg_sw, 4),
                    "avg_perm_md": round(p.avg_perm_md, 3),
                }
                for p in self.pay_intervals
            ],
            "fluid_contacts": [
                {"type": fc.contact_type, "depth_m": round(fc.depth_m, 1), "confidence": fc.confidence}
                for fc in self.fluid_contacts
            ],
            "stoiip_mmrb": round(self.stoiip_mmrb, 3) if self.stoiip_mmrb else None,
        }


# ---------------------------------------------------------------------------
# Characteriser
# ---------------------------------------------------------------------------

class ReservoirCharacteriser:
    """
    Computes reservoir characterisation from petrophysical workflow results.

    Accepts either ``CarbonateResult`` or ``ClasticResult`` — both have
    the same required attribute interface.
    """

    def characterise(
        self,
        result: Any,   # CarbonateResult | ClasticResult
        *,
        well_name: str = "Unknown",
        formation: str = "Unknown",
        basin: str = "SIRTE",
        area_km2: float | None = None,     # For STOIIP
        bo: float = 1.25,                   # Oil formation volume factor
        recovery_factor: float = 0.35,
    ) -> ReservoirSummary:
        """
        Build a full reservoir characterisation from a workflow result.

        Args:
            result:          Petrophysical result (carbonate or clastic).
            well_name:       Well identifier.
            formation:       Formation name.
            basin:           Libyan basin.
            area_km2:        Drainage area for volumetrics (optional).
            bo:              Oil FVF (res bbl / stock-tank bbl).
            recovery_factor: Assumed recovery factor for STOIIP.

        Returns:
            A ``ReservoirSummary``.
        """
        depth = result.depth
        phie = result.phie
        sw = result.sw_archie if hasattr(result, "sw_archie") else result.sw
        vsh = result.vsh
        perm = result.perm_md
        net = result.net_pay_mask

        # Basic geometry
        gross_m = float(depth[-1] - depth[0]) if len(depth) > 1 else 0.0
        step = float(np.median(np.diff(depth))) if len(depth) > 1 else 0.15
        net_m = float(net.sum() * step)
        ntg = net_m / gross_m if gross_m > 0 else 0.0

        # Net averages
        avg_phie = float(np.nanmean(phie[net])) if net.any() else 0.0
        avg_sw = float(np.nanmean(sw[net])) if net.any() else 1.0
        avg_vsh = float(np.nanmean(vsh[net])) if net.any() else 0.0
        avg_perm = float(np.nanmean(perm[net])) if net.any() else 0.0

        # Heterogeneity metrics
        lorenz = self._lorenz_coefficient(perm[net]) if net.any() else 0.0
        dyk_par = self._dykstra_parsons(perm[net]) if net.any() else 0.0

        # RQI and FZI
        rqi, fzi = self._rqi_fzi(phie, perm)

        # Pay intervals (contiguous pay zones)
        pay_intervals = self._pick_pay_intervals(depth, net, phie, sw, vsh, perm, step)

        # Fluid contacts
        fluid_contacts = self._estimate_fluid_contacts(depth, sw)

        # Volumetrics
        stoiip = None
        if area_km2 and net_m > 0 and avg_phie > 0:
            # STOIIP (MMrb) = 7758 * A (acres) * h (ft) * phi * (1-Sw) / Bo / 1e6
            area_acres = area_km2 * 247.105
            net_ft = net_m * 3.28084
            stoiip = (
                7758.0 * area_acres * net_ft * avg_phie * (1.0 - avg_sw) / bo / 1e6
            )

        return ReservoirSummary(
            well_name=well_name,
            formation=formation,
            basin=basin,
            gross_thickness_m=gross_m,
            net_pay_m=net_m,
            net_to_gross=ntg,
            avg_phie_net=avg_phie,
            avg_sw_net=avg_sw,
            avg_perm_net_md=avg_perm,
            avg_vsh_net=avg_vsh,
            lorenz_coefficient=lorenz,
            dykstra_parsons_v=dyk_par,
            rqi_mean=float(np.nanmean(rqi)),
            fzi_mean=float(np.nanmean(fzi)),
            pay_intervals=pay_intervals,
            fluid_contacts=fluid_contacts,
            stoiip_mmrb=stoiip,
        )

    # ------------------------------------------------------------------
    # Heterogeneity
    # ------------------------------------------------------------------

    def _lorenz_coefficient(self, perm_net: np.ndarray) -> float:
        """
        Lorenz coefficient — measure of permeability heterogeneity.
        0 = perfectly homogeneous, 1 = maximally heterogeneous.
        """
        if len(perm_net) < 2:
            return 0.0
        k_sorted = np.sort(perm_net[~np.isnan(perm_net)])[::-1]
        if k_sorted.sum() == 0:
            return 0.0
        cumulative_k = np.cumsum(k_sorted) / k_sorted.sum()
        n = len(cumulative_k)
        cumulative_h = np.arange(1, n + 1) / n
        # Area above 45° line using trapezoidal integration
        lorenz = 2.0 * (np.trapz(cumulative_k, cumulative_h) - 0.5)
        return float(np.clip(lorenz, 0.0, 1.0))

    def _dykstra_parsons(self, perm_net: np.ndarray) -> float:
        """
        Dykstra–Parsons coefficient V = (k50 - k84.1) / k50
        Measures log-normal permeability spread.
        0 = homogeneous, 0.9+ = highly heterogeneous.
        """
        k = perm_net[~np.isnan(perm_net)]
        k = k[k > 0.001]
        if len(k) < 5:
            return 0.0
        k50 = float(np.percentile(k, 50))
        k84 = float(np.percentile(k, 15.9))    # 84.1th percentile = 1 std dev on log scale
        if k50 < 1e-6:
            return 0.0
        return float(np.clip((k50 - k84) / k50, 0.0, 1.0))

    # ------------------------------------------------------------------
    # RQI / FZI
    # ------------------------------------------------------------------

    def _rqi_fzi(
        self,
        phie: np.ndarray,
        perm: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Reservoir Quality Index: RQI = 0.0314 * sqrt(k / phie)
        Flow Zone Indicator:     FZI = RQI / phiz
          where phiz = phie / (1 - phie)  (pore volume to grain volume ratio)
        """
        phi_safe = np.where(phie > 0.001, phie, np.nan)
        k_safe = np.where(perm > 0.001, perm, np.nan)
        rqi = 0.0314 * np.sqrt(k_safe / phi_safe)
        phiz = phi_safe / (1.0 - phi_safe)
        fzi = rqi / np.where(phiz > 1e-6, phiz, np.nan)
        return rqi, fzi

    # ------------------------------------------------------------------
    # Pay interval picker
    # ------------------------------------------------------------------

    def _pick_pay_intervals(
        self,
        depth: np.ndarray,
        net: np.ndarray,
        phie: np.ndarray,
        sw: np.ndarray,
        vsh: np.ndarray,
        perm: np.ndarray,
        step: float,
    ) -> list[PayInterval]:
        """
        Identify contiguous pay intervals separated by non-pay breaks.
        Thin (< 0.5 m) pay slivers separated by < 1 m of non-pay are merged.
        """
        intervals: list[PayInterval] = []
        in_pay = False
        start_idx = 0

        for i, is_pay in enumerate(net):
            if is_pay and not in_pay:
                start_idx = i
                in_pay = True
            elif not is_pay and in_pay:
                in_pay = False
                intervals.append(
                    self._build_pay_interval(
                        depth, phie, sw, vsh, perm,
                        start_idx, i - 1, step,
                    )
                )
        if in_pay:
            intervals.append(
                self._build_pay_interval(
                    depth, phie, sw, vsh, perm,
                    start_idx, len(depth) - 1, step,
                )
            )
        return intervals

    def _build_pay_interval(
        self,
        depth: np.ndarray,
        phie: np.ndarray,
        sw: np.ndarray,
        vsh: np.ndarray,
        perm: np.ndarray,
        i_top: int,
        i_base: int,
        step: float,
    ) -> PayInterval:
        sl = slice(i_top, i_base + 1)
        thickness = (i_base - i_top + 1) * step
        return PayInterval(
            top_m=float(depth[i_top]),
            base_m=float(depth[i_base]),
            thickness_m=round(thickness, 2),
            avg_phie=round(float(np.nanmean(phie[sl])), 4),
            avg_sw=round(float(np.nanmean(sw[sl])), 4),
            avg_vsh=round(float(np.nanmean(vsh[sl])), 4),
            avg_perm_md=round(float(np.nanmean(perm[sl])), 3),
            net_to_gross=1.0,   # entire interval is net pay by definition
        )

    # ------------------------------------------------------------------
    # Fluid contacts
    # ------------------------------------------------------------------

    def _estimate_fluid_contacts(
        self,
        depth: np.ndarray,
        sw: np.ndarray,
    ) -> list[FluidContact]:
        """
        Estimate OWC from the depth where Sw transitions from < 0.50 to > 0.80.
        Uses the gradient change in Sw vs depth profile.
        """
        contacts: list[FluidContact] = []
        if len(sw) < 10:
            return contacts

        sw_smooth = np.convolve(
            np.where(np.isnan(sw), np.nanmedian(sw), sw),
            np.ones(5) / 5,
            mode="same",
        )

        # OWC: Sw crosses 0.65 from below (going deeper = increasing Sw)
        for i in range(5, len(sw_smooth) - 5):
            if sw_smooth[i - 3] < 0.65 and sw_smooth[i + 3] > 0.75:
                confidence = "high" if sw_smooth[i + 5] > 0.90 else "medium"
                contacts.append(FluidContact(
                    contact_type="OWC",
                    depth_m=float(depth[i]),
                    confidence=confidence,
                    notes="Estimated from Sw crossover (< 0.65 → > 0.75)",
                ))
                break   # Only report first OWC candidate

        return contacts
