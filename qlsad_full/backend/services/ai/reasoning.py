"""
QlSAD AI Geological Reasoning Workflows
==========================================
High-level AI reasoning workflows that combine petrophysical results,
formation knowledge, and LLM interpretation into structured geological
intelligence outputs.

Workflows:
  ``PetrophysicalInterpreter``  — Interprets computed Vsh/PHIE/Sw results
  ``CrossplotInterpreter``      — Analyses RHOB–NPHI crossplot statistics
  ``FormationReviewer``         — Generates formation-specific commentary
  ``WellLogSummariser``         — Produces well summary narratives
  ``ReservoirQualityAdvisor``   — Classifies reservoir quality with reasoning

All workflows use the Azure OpenAI client with geological prompt templates
and return structured Python dicts ready for API serialisation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.core.logging import get_logger
from backend.services.ai.client import AzureOpenAIClient
from backend.services.ai.prompts import (
    INTERPRET_PETROPHYSICS_SYSTEM,
    INTERPRET_CROSSPLOT_SYSTEM,
    SYSTEM_PETROPHYSICIST,
    build_petro_interpretation_prompt,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class InterpretationResult:
    """Structured output from an AI geological reasoning workflow."""
    workflow: str
    well_name: str
    formation: str
    basin: str
    narrative: str                          # Free-text interpretation
    classifications: dict[str, str] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    confidence: str = "medium"              # high | medium | low
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow": self.workflow,
            "well_name": self.well_name,
            "formation": self.formation,
            "basin": self.basin,
            "narrative": self.narrative,
            "classifications": self.classifications,
            "recommendations": self.recommendations,
            "flags": self.flags,
            "confidence": self.confidence,
            "tokens": self.prompt_tokens + self.completion_tokens,
        }


# ---------------------------------------------------------------------------
# Petrophysical interpreter
# ---------------------------------------------------------------------------

class PetrophysicalInterpreter:
    """
    AI-assisted petrophysical interpretation.

    Given numerical petrophysical results (Vsh, PHIE, Sw, permeability)
    this workflow asks the LLM to classify lithofacies, assess reservoir
    quality, and provide a geological narrative.
    """

    def __init__(self, client: AzureOpenAIClient) -> None:
        self._client = client

    async def interpret(
        self,
        well_name: str,
        formation: str,
        basin: str,
        reservoir_summary: dict[str, Any],
        pay_intervals: list[dict[str, Any]] | None = None,
        depth_range_m: tuple[float, float] | None = None,
    ) -> InterpretationResult:
        """
        Generate an AI petrophysical interpretation narrative.

        Args:
            well_name:         Well identifier.
            formation:         Formation being interpreted.
            basin:             Libyan basin.
            reservoir_summary: Dict from ``ReservoirCharacteriser.to_dict()``.
            pay_intervals:     Optional list of pay interval dicts.
            depth_range_m:     Depth range of the interpreted interval.

        Returns:
            An ``InterpretationResult`` with narrative and classifications.
        """
        # Build structured JSON for the prompt
        petro_data: dict[str, Any] = {
            "well_name": well_name,
            "formation": formation,
            "basin": basin,
            "depth_range_m": list(depth_range_m) if depth_range_m else [],
            "gross_thickness_m": reservoir_summary.get("gross_thickness_m"),
            "net_pay_m": reservoir_summary.get("net_pay_m"),
            "net_to_gross": reservoir_summary.get("net_to_gross"),
            "avg_phie": reservoir_summary.get("avg_phie_net"),
            "avg_sw": reservoir_summary.get("avg_sw_net"),
            "avg_perm_md": reservoir_summary.get("avg_perm_net_md"),
            "avg_vsh": reservoir_summary.get("avg_vsh_net"),
            "lorenz_coefficient": reservoir_summary.get("lorenz_coefficient"),
            "dykstra_parsons_v": reservoir_summary.get("dykstra_parsons_v"),
            "sw_method": reservoir_summary.get("sw_method"),
            "lithology": reservoir_summary.get("lithology", "carbonate"),
            "pay_count": len(pay_intervals or []),
        }

        if pay_intervals:
            petro_data["pay_intervals"] = pay_intervals[:5]  # send first 5 only

        user_prompt = build_petro_interpretation_prompt(
            well_name, formation, basin, json.dumps(petro_data, indent=2)
        )

        response = await self._client.chat(
            messages=[{"role": "user", "content": user_prompt}],
            system=INTERPRET_PETROPHYSICS_SYSTEM,
            temperature=0.3,
            max_tokens=1200,
        )

        # Parse structured output from the narrative
        classifications, flags, recommendations = self._parse_narrative(response.content)

        logger.info(
            "petro_interpretation_done",
            well=well_name, formation=formation,
            tokens=response.total_tokens,
        )

        return InterpretationResult(
            workflow="petrophysical_interpretation",
            well_name=well_name,
            formation=formation,
            basin=basin,
            narrative=response.content,
            classifications=classifications,
            recommendations=recommendations,
            flags=flags,
            confidence=self._assess_confidence(reservoir_summary),
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )

    def _assess_confidence(self, summary: dict[str, Any]) -> str:
        """Assign confidence based on data completeness."""
        phie = summary.get("avg_phie_net") or 0
        sw = summary.get("avg_sw_net") or 1
        ntg = summary.get("net_to_gross") or 0
        if phie > 0.05 and sw < 0.9 and ntg > 0:
            return "high"
        if phie > 0:
            return "medium"
        return "low"

    def _parse_narrative(
        self, text: str
    ) -> tuple[dict[str, str], list[str], list[str]]:
        """Extract structured elements from the free-text narrative."""
        classifications: dict[str, str] = {}
        flags: list[str] = []
        recommendations: list[str] = []

        lower = text.lower()

        # Reservoir quality classification
        if any(w in lower for w in ["excellent", "very good"]):
            classifications["reservoir_quality"] = "EXCELLENT"
        elif "good" in lower:
            classifications["reservoir_quality"] = "GOOD"
        elif "fair" in lower:
            classifications["reservoir_quality"] = "FAIR"
        elif "poor" in lower or "tight" in lower:
            classifications["reservoir_quality"] = "POOR"

        # Fluid type
        if "gas" in lower and "oil" not in lower[:lower.find("gas")+20]:
            classifications["fluid_type"] = "GAS"
        elif "oil" in lower or "hydrocarbon" in lower:
            classifications["fluid_type"] = "OIL"
        elif "water" in lower and "hydrocarbon" not in lower:
            classifications["fluid_type"] = "WATER"

        # Flags
        if "washout" in lower or "caliper" in lower:
            flags.append("Possible washout zones — verify with caliper")
        if "gas effect" in lower or "gas crossover" in lower:
            flags.append("Gas effect detected on neutron-density crossplot")
        if "transition zone" in lower:
            flags.append("Transition zone — OWC proximity likely")
        if "uncertainty" in lower or "uncertain" in lower:
            flags.append("Model uncertainty flagged — consider core calibration")

        # Recommendations (extract lines starting with numbered list or bullets)
        import re
        rec_matches = re.findall(r"(?:recommend|suggest|consider|should)[^\.\n]{10,100}", lower)
        recommendations = [r.capitalize() for r in rec_matches[:5]]

        return classifications, flags, recommendations


# ---------------------------------------------------------------------------
# Crossplot interpreter
# ---------------------------------------------------------------------------

class CrossplotInterpreter:
    """
    AI interpretation of RHOB–NPHI crossplot statistics for lithology
    and fluid identification in Libyan carbonate and clastic reservoirs.
    """

    def __init__(self, client: AzureOpenAIClient) -> None:
        self._client = client

    async def interpret_rho_nphi(
        self,
        rhob: np.ndarray,
        nphi: np.ndarray,
        *,
        well_name: str = "Well",
        formation: str = "Unknown",
        basin: str = "SIRTE",
        depth_min_m: float | None = None,
        depth_max_m: float | None = None,
    ) -> InterpretationResult:
        """
        Compute RHOB–NPHI crossplot statistics and request AI interpretation.
        """
        # Filter NaN
        valid = ~(np.isnan(rhob) | np.isnan(nphi))
        rho_v = rhob[valid]
        nphi_v = nphi[valid]

        if len(rho_v) < 10:
            return InterpretationResult(
                workflow="crossplot_rhob_nphi",
                well_name=well_name, formation=formation, basin=basin,
                narrative="Insufficient data for crossplot interpretation (< 10 valid samples).",
                confidence="low",
            )

        stats = {
            "well_name": well_name,
            "formation": formation,
            "basin": basin,
            "depth_range_m": [depth_min_m, depth_max_m],
            "n_points": int(len(rho_v)),
            "rhob": {
                "mean": round(float(np.mean(rho_v)), 4),
                "std": round(float(np.std(rho_v)), 4),
                "p10": round(float(np.percentile(rho_v, 10)), 4),
                "p50": round(float(np.percentile(rho_v, 50)), 4),
                "p90": round(float(np.percentile(rho_v, 90)), 4),
            },
            "nphi": {
                "mean": round(float(np.mean(nphi_v)), 4),
                "std": round(float(np.std(nphi_v)), 4),
                "p10": round(float(np.percentile(nphi_v, 10)), 4),
                "p50": round(float(np.percentile(nphi_v, 50)), 4),
                "p90": round(float(np.percentile(nphi_v, 90)), 4),
            },
            "nphi_rhob_separation": round(float(np.mean(nphi_v) - np.mean(rho_v - 2.71) / 1.6), 4),
            "gas_crossover_pct": round(
                float(np.mean(nphi_v < (2.71 - rho_v) / 1.6 - 0.02) * 100), 1
            ),
        }

        user_prompt = (
            f"Interpret this RHOB–NPHI crossplot for well {well_name}, "
            f"formation {formation}, {basin} Basin:\n\n{json.dumps(stats, indent=2)}"
        )

        response = await self._client.chat(
            messages=[{"role": "user", "content": user_prompt}],
            system=INTERPRET_CROSSPLOT_SYSTEM,
            temperature=0.3,
            max_tokens=800,
        )

        # Quick lithology guess from density
        rho_mean = stats["rhob"]["mean"]
        if rho_mean < 2.40:
            dominant_lith = "HIGH_POROSITY_CARBONATE"
        elif rho_mean < 2.60:
            dominant_lith = "LIMESTONE"
        elif rho_mean < 2.75:
            dominant_lith = "DOLOMITE_LIMESTONE_MIX"
        else:
            dominant_lith = "DENSE_CARBONATE_OR_ANHYDRITE"

        gas_flag = stats["gas_crossover_pct"] > 10.0

        return InterpretationResult(
            workflow="crossplot_rhob_nphi",
            well_name=well_name, formation=formation, basin=basin,
            narrative=response.content,
            classifications={"dominant_lithology": dominant_lith},
            flags=["Gas crossover detected — possible gas effect"] if gas_flag else [],
            confidence="high" if len(rho_v) > 100 else "medium",
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )


# ---------------------------------------------------------------------------
# Well log summariser
# ---------------------------------------------------------------------------

class WellLogSummariser:
    """
    Generates a concise AI narrative summary for a parsed LAS well-log dataset.
    """

    def __init__(self, client: AzureOpenAIClient) -> None:
        self._client = client

    async def summarise(
        self,
        las_summary: dict[str, Any],
        reservoir_summary: dict[str, Any] | None = None,
    ) -> InterpretationResult:
        """
        Build and send a well-log summary prompt.

        Args:
            las_summary:      Dict from ``WellLogDataset.to_summary()``.
            reservoir_summary: Optional petrophysical results dict.
        """
        from backend.services.ai.prompts import SUMMARISE_LAS_WELLLOG_SYSTEM

        data = {"las_dataset": las_summary}
        if reservoir_summary:
            data["reservoir_summary"] = reservoir_summary

        response = await self._client.chat(
            messages=[{
                "role": "user",
                "content": f"Summarise this well-log dataset:\n\n{json.dumps(data, indent=2)}",
            }],
            system=SUMMARISE_LAS_WELLLOG_SYSTEM,
            temperature=0.3,
            max_tokens=1500,
        )

        return InterpretationResult(
            workflow="well_log_summary",
            well_name=las_summary.get("well_name", "Unknown"),
            formation="Multiple",
            basin=las_summary.get("basin", "SIRTE"),
            narrative=response.content,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )
