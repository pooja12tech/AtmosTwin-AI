"""Pydantic v2 request and response schemas for the AtmosTwin AI FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PolicyInput(BaseModel):
    """Policy intervention sliders for What-If simulation."""

    traffic_reduction_pct: float = Field(0.0, ge=0.0, le=50.0)
    ev_adoption_pct: float = Field(0.0, ge=0.0, le=80.0)
    diesel_restriction_pct: float = Field(0.0, ge=0.0, le=100.0)
    building_efficiency_pct: float = Field(0.0, ge=0.0, le=45.0)
    solar_grid_shift_pct: float = Field(0.0, ge=0.0, le=75.0)
    urban_trees_thousands: float = Field(0.0, ge=0.0, le=500.0)


class OptimizeRequest(BaseModel):
    """Constraint inputs for NSGA-II policy optimization."""

    max_budget_inr_crore: float = Field(4500.0, ge=200.0, le=15000.0)
    max_mobility_loss_pct: float = Field(20.0, ge=1.0, le=60.0)
    pop_size: int = Field(70, ge=20, le=200)
    n_gen: int = Field(80, ge=20, le=200)


class RefreshDataRequest(BaseModel):
    """Optional parameters for refreshing Open-Meteo ingestion + spatial wind graph."""

    past_days: int = Field(90, ge=7, le=92)
    forecast_days: int = Field(3, ge=1, le=5)


class ChatMessageItem(BaseModel):
    """Single message turn for multi-turn grounded AI chat."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2500)


class ChatRequest(BaseModel):
    """Request payload for the tool-grounded AI reasoning assistant."""

    message: str = Field(..., min_length=1, max_length=2000)
    station_id: str | None = Field(default="DL_ANAND_VIHAR")
    policy: PolicyInput | None = None
    max_budget_inr_crore: float | None = Field(default=None, ge=200.0, le=15000.0)
    max_mobility_loss_pct: float | None = Field(default=None, ge=1.0, le=60.0)
    history: list[ChatMessageItem] = Field(default_factory=list, max_length=20)


class PolicyBriefRequest(BaseModel):
    """Request payload for generating a downloadable HTML/Markdown/JSON policy brief."""

    policy: PolicyInput = Field(default_factory=PolicyInput)
    max_budget_inr_crore: float = Field(4500.0, ge=200.0, le=15000.0)
    max_mobility_loss_pct: float = Field(20.0, ge=1.0, le=60.0)
    station_id: str | None = Field(default="DL_ANAND_VIHAR")
    format: Literal["html", "markdown", "json"] = Field(default="html")


class HealthResponse(BaseModel):
    status: str
    service: str
    stations_count: int
    duckdb_hourly_rows: int
    latest_observed_ts: str
    models_loaded: dict[str, bool]
    llm_provider: str
    openaq_matched_hubs: int = 0
    data_source_summary: dict[str, Any] = Field(default_factory=dict)


class StationsResponse(BaseModel):
    latest_observed_ts: str
    city_summary: dict[str, Any]
    stations: list[dict[str, Any]]
    wind_edges: list[dict[str, Any]]
    openaq_matched_hubs: int = 0
    data_source_summary: dict[str, Any] = Field(default_factory=dict)


class ForecastResponse(BaseModel):
    station: dict[str, Any]
    origin_ts: str
    pollutant: str = "pm2_5"
    pollutant_label: str = "PM2.5"
    unit: str = "µg/m³"
    current_value: float | None = None
    cpcb_category: str | None = None
    dominant_pollutant: str | None = None
    sub_indices: dict[str, float] | None = None
    primary_model: str
    uncertainty_method: str
    key_horizons: list[dict[str, Any]]
    hourly_series: list[dict[str, Any]]
    benchmark_reference: dict[str, Any]


class ExplainResponse(BaseModel):
    station: dict[str, Any]
    origin_ts: str
    global_top_drivers: dict[str, list[dict[str, Any]]]
    local_shap_by_horizon: dict[str, dict[str, Any]]
    upwind_contributors: list[dict[str, Any]]


class RefreshDataResponse(BaseModel):
    status: str
    total_rows: int
    stations_count: int
    edges_count: int
    latest_observed_ts: str
    historical_mean_pm25: float


class VegetationResponse(BaseModel):
    city_mean_ndvi: float | None
    city_mean_green_cover_pct: float | None
    station_summary: list[dict[str, Any]]
    geojson: dict[str, Any]


class UhiResponse(BaseModel):
    metadata: dict[str, Any]
    hottest_station: dict[str, Any]
    coolest_station: dict[str, Any]
    ndvi_uhi_correlation: float | None
    stations: list[dict[str, Any]]
    grid_points: list[dict[str, Any]]


class CityGeometryResponse(BaseModel):
    boundary: dict[str, Any]
    roads: dict[str, Any]
    buildings_3d: dict[str, Any] | None
    stats: dict[str, Any]


class GrapAlertsResponse(BaseModel):
    current_grap_stage: str
    current_stage_num: int
    city_mean_current_aqi: float
    forecast_peak_grap_stage: str
    forecast_peak_stage_num: int
    city_peak_expected_aqi: float
    forecast_upper_grap_stage: str
    forecast_upper_stage_num: int
    city_peak_upper_90_aqi: float
    early_warning_count: int
    uncertainty_escalated_count: int
    total_exposed_schools_2_5km: int
    total_exposed_hospitals_2_5km: int
    recommended_preset_id: str
    recommended_interventions: list[str]
    alerts: list[dict[str, Any]]
    presets: list[dict[str, Any]]


class CounterfactualEpisodesResponse(BaseModel):
    episodes: list[dict[str, Any]]


class CounterfactualReplayRequest(BaseModel):
    episode_start_ts: str
    hours: int = Field(72, ge=12, le=168)
    policy: PolicyInput = Field(default_factory=PolicyInput)
    station_id: str = Field(default="DL_ANAND_VIHAR")


class CounterfactualReplayResponse(BaseModel):
    episode_start_ts: str
    episode_end_ts: str
    hours: int
    station_id: str
    station_name: str
    policy: dict[str, float]
    summary: dict[str, Any]
    hourly_series: list[dict[str, Any]]
    frames: list[dict[str, Any]]


class HistoryTrendsResponse(BaseModel):
    station_id: str | None
    station_name: str
    days: int
    granularity: str
    series: list[dict[str, Any]]
    diurnal_profile: list[dict[str, Any]]
    zone_breakdown: list[dict[str, Any]]
    aqi_distribution: list[dict[str, Any]]
    correlations: dict[str, float]


class ChatResponse(BaseModel):
    reply: str
    provider: str
    station_id: str | None
    tool_calls_used: list[str]
    grounded_facts: dict[str, Any]
