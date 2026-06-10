"""QlSAD Seismic Pydantic Schemas."""

from __future__ import annotations
from typing import Any
from pydantic import Field
from backend.schemas.base import RequestSchema, ResponseSchema


class BinaryHeaderResponse(ResponseSchema):
    sample_interval_us: int = 2000
    samples_per_trace: int = 0
    data_format_code: int = 1
    ensemble_fold: int = 0
    measurement_system: int = 1
    segy_revision: int = 0


class SurveyGeometryResponse(ResponseSchema):
    survey_type: str = "3D"
    inline_min: int = 0; inline_max: int = 0
    crossline_min: int = 0; crossline_max: int = 0
    inline_count: int = 0; crossline_count: int = 0
    total_traces: int = 0; live_traces: int = 0
    x_min: float = 0.0; x_max: float = 0.0
    y_min: float = 0.0; y_max: float = 0.0
    bin_size_il_m: float = 0.0; bin_size_xl_m: float = 0.0
    coordinate_units: str = "metres"


class SeismicDatasetSummary(ResponseSchema):
    filename: str; survey_type: str
    sample_interval_ms: float; record_length_ms: float; sample_count: int
    data_format: str; total_traces: int; live_traces: int
    inline_range: list[int]; crossline_range: list[int]
    inline_count: int = 0; crossline_count: int = 0
    bin_size_il_m: float = 0.0; bin_size_xl_m: float = 0.0
    x_range: list[float]; y_range: list[float]
    coordinate_units: str = "metres"
    text_header_preview: str = ""; warnings: list[str] = []
    binary_header: BinaryHeaderResponse | None = None
    geometry: SurveyGeometryResponse | None = None


class SeismicSectionResponse(ResponseSchema):
    section_type: str; line_number: int | float | None
    n_traces: int; n_samples: int
    time_range_ms: list[float]
    amplitude_min: float; amplitude_max: float; rms_amplitude: float
    conditioned: list[str] = []
    trace_labels: list[int]
    # data excluded from default response — fetched separately for performance


class AttributeResultResponse(ResponseSchema):
    name: str; units: str; description: str
    shape: list[int]
    min: float; max: float; mean: float; std: float


class WellTieResultResponse(ResponseSchema):
    well_name: str
    optimal_shift_ms: float; correlation: float; quality: str
    synthetic: list[float]; real_trace: list[float]; time_axis_ms: list[float]


class InlineRequest(RequestSchema):
    inline_number: int
    apply_agc: bool = True; agc_window_ms: float = 250.0
    apply_bandpass: bool = False
    f1: float = 5.0; f2: float = 10.0; f3: float = 80.0; f4: float = 100.0


class CrosslineRequest(RequestSchema):
    crossline_number: int
    apply_agc: bool = True; agc_window_ms: float = 250.0


class TimeSliceRequest(RequestSchema):
    time_ms: float = Field(ge=0.0, le=15_000.0)


class AttributeRequest(RequestSchema):
    attribute: str = Field(description="envelope|instantaneous_phase|instantaneous_frequency|sweetness|rms_amplitude|similarity")
    window_ms: float = Field(default=100.0, ge=10.0, le=2000.0)


class WellTieRequest(RequestSchema):
    las_cache_key: str
    wavelet_freq_hz: float = Field(default=35.0, ge=5.0, le=150.0)
    wavelet_type: str = Field(default="ricker", description="ricker | ormsby")
    wavelet_phase_deg: float = 0.0
    formation_tops: dict[str, float] = {}
