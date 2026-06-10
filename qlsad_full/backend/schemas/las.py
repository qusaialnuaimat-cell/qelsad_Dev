"""QlSAD LAS & Petrophysics Pydantic Schemas."""

from __future__ import annotations
from typing import Any
from pydantic import Field
from backend.schemas.base import RequestSchema, ResponseSchema, PaginatedResponse


class CurveStats(ResponseSchema):
    min: float; max: float; mean: float
    coverage_pct: float; null_count: int


class LASHeaderResponse(ResponseSchema):
    well_name: str = ""; uwi: str = ""; field_name: str = ""
    company: str = ""; depth_unit: str = "M"; null_value: float = -9999.25
    start_depth: float | None = None; stop_depth: float | None = None


class LASDatasetSummary(ResponseSchema):
    well_name: str; uwi: str = ""; filename: str
    depth_range_m: list[float]; sample_count: int
    depth_unit: str = "M"
    curves: dict[str, CurveStats]
    missing_essential: list[str] = []
    warnings: list[str] = []
    basin: str = "SIRTE"
    task_id: str | None = None


class PayIntervalResponse(ResponseSchema):
    top_m: float; base_m: float; thickness_m: float
    avg_phie: float; avg_sw: float; avg_vsh: float; avg_perm_md: float


class FluidContactResponse(ResponseSchema):
    type: str; depth_m: float; confidence: str


class ReservoirSummaryResponse(ResponseSchema):
    well_name: str; formation: str; basin: str
    gross_thickness_m: float; net_pay_m: float; net_to_gross: float
    avg_phie_net: float; avg_sw_net: float; avg_perm_net_md: float
    avg_vsh_net: float; lorenz_coefficient: float
    dykstra_parsons_v: float; rqi_mean: float; fzi_mean: float
    sw_method: str = ""; lithology: str = "carbonate"
    pay_intervals: list[PayIntervalResponse] = []
    fluid_contacts: list[FluidContactResponse] = []
    stoiip_mmrb: float | None = None


class PetrophysicsRequest(RequestSchema):
    las_cache_key: str = Field(description="Cache key from a prior LAS parse job")
    basin: str = "SIRTE"
    formation: str | None = None
    lithology: str = Field(default="carbonate", description="carbonate | clastic")
    vsh_method: str = Field(default="larionov_tertiary",
                             description="linear | clavier | larionov_tertiary | larionov_older")
    sw_irr: float = Field(default=0.20, ge=0.0, le=1.0)
    rsh: float = Field(default=2.0, ge=0.01, description="Shale resistivity (Ωm)")


class LASParseRequest(RequestSchema):
    filename: str = Field(min_length=1, max_length=512)
    basin: str = "SIRTE"
    normalize: bool = True
    resample_step_m: float = Field(default=0.1524, gt=0.01, le=2.0)
    despike: bool = True


class CurveDataResponse(ResponseSchema):
    well_name: str; curve: str; unit: str = ""
    depth: list[float]; values: list[float | None]
    depth_range_m: list[float]
