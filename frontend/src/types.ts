export interface Station {
  station_id: string;
  name: string;
  latitude: number;
  longitude: number;
  zone_type: string;
  district: string;
  pop_density_per_km2: number;
  traffic_intensity_index: number;
  schools_within_2_5km: number;
  hospitals_within_2_5km: number;
  equity_weight: number;
  latest_pm25: number | null;
  latest_pm10: number | null;
  latest_no2: number | null;
  latest_cpcb_aqi: number | null;
  wind_speed_10m: number | null;
  wind_direction_10m: number | null;
  boundary_layer_height: number | null;
  ventilation_index: number | null;
}

export interface WindEdge {
  source_id: string;
  target_id: string;
  distance_km: number;
  bearing_deg: number;
  spatial_decay: number;
  wind_alignment: number;
  wind_edge_weight: number;
}

export interface CitySummary {
  mean_pm25: number;
  max_pm25: number;
  hotspot_station: string;
  baseline_co2e_tonnes_day: number;
  baseline_annualized_mt_co2e: number;
  equity_weighted_pm25: number;
}

export interface StationsResponse {
  latest_observed_ts: string;
  city_summary: CitySummary;
  stations: Station[];
  wind_edges: WindEdge[];
}

export interface HourlyForecastPoint {
  horizon_hour: number;
  timestamp: string;
  pm25_forecast: number;
  lgbm_pm25: number;
  stgnn_pm25: number;
  lower_90: number;
  upper_90: number;
  persistence_pm25: number;
  cpcb_aqi_forecast: number;
  wind_speed_10m: number;
  boundary_layer_height: number;
}

export interface BenchmarkRow {
  model: string;
  horizon: string;
  rmse: number;
  mae: number;
  r2: number;
  coverage_pct: number;
  mpiw: number;
  winkler_score: number;
}

export interface ForecastResponse {
  station: Station;
  origin_ts: string;
  primary_model: string;
  uncertainty_method: string;
  key_horizons: Array<{
    horizon: string;
    timestamp: string;
    persistence_pm25: number;
    lgbm_cqr: { pm25?: number; lower_90?: number; upper_90?: number };
    wind_stgnn: { pm25?: number; lower_90?: number; upper_90?: number };
    ensemble_pm25: number;
    lower_90: number;
    upper_90: number;
  }>;
  hourly_series: HourlyForecastPoint[];
  benchmark_reference: {
    mean_24_72h: BenchmarkRow[];
    all_horizons?: BenchmarkRow[];
    splits?: Record<string, string | number>;
  };
}

export interface ShapDriver {
  feature: string;
  label: string;
  feature_value?: number;
  shap_value?: number;
  mean_abs_shap?: number;
}

export interface UpwindContributor {
  source_id: string;
  source_name: string;
  zone_type: string;
  distance_km: number;
  bearing_deg: number;
  wind_alignment: number;
  wind_edge_weight: number;
  source_pm25: number | null;
}

export interface ExplainResponse {
  station: Station;
  origin_ts: string;
  global_top_drivers: Record<string, ShapDriver[]>;
  local_shap_by_horizon: Record<
    string,
    {
      origin_ts: string;
      target_ts: string;
      base_value: number;
      predicted_pm25: number;
      top_drivers: ShapDriver[];
    }
  >;
  upwind_contributors: UpwindContributor[];
}

export interface PolicyInput {
  traffic_reduction_pct: number;
  ev_adoption_pct: number;
  diesel_restriction_pct: number;
  building_efficiency_pct: number;
  solar_grid_shift_pct: number;
  urban_trees_thousands: number;
}

export interface SectoralEmissions {
  transport_tonnes_day: number;
  power_buildings_tonnes_day: number;
  industry_tonnes_day: number;
  tree_sequestration_tonnes_day: number;
  net_total_tonnes_day: number;
  annualized_mt_co2e: number;
}

export interface StationImpact {
  station_id: string;
  name: string;
  zone_type: string;
  equity_weight: number;
  schools_within_2_5km: number;
  hospitals_within_2_5km: number;
  baseline_pm25: number;
  simulated_pm25: number;
  pm25_delta: number;
  baseline_aqi: number;
  simulated_aqi: number;
  net_co2e_delta_t_day: number;
}

export interface SimulateResponse {
  label?: string;
  policy: PolicyInput;
  baseline_co2e: SectoralEmissions;
  simulated_co2e: SectoralEmissions;
  co2e_reduction_tonnes_day: number;
  co2e_reduction_pct: number;
  baseline_pm25_mean: number;
  simulated_pm25_mean: number;
  pm25_delta_mean: number;
  baseline_pop_weighted_pm25: number;
  simulated_pop_weighted_pm25: number;
  pop_weighted_pm25_delta: number;
  baseline_equity_weighted_pm25: number;
  simulated_equity_weighted_pm25: number;
  equity_weighted_pm25_delta: number;
  annual_cost_inr_crore: number;
  mobility_loss_pct: number;
  station_impacts: StationImpact[];
}

export interface ParetoPoint {
  policy: PolicyInput;
  co2e_tonnes_day: number;
  equity_weighted_pm25: number;
  pop_weighted_pm25: number;
  annual_cost_inr_crore: number;
  mobility_loss_pct: number;
}

export interface OptimizeResponse {
  constraints: {
    max_budget_inr_crore: number;
    max_mobility_loss_pct: number;
  };
  baseline: {
    co2e_tonnes_day: number;
    pm25_mean: number;
    pop_weighted_pm25: number;
    equity_weighted_pm25: number;
  };
  pareto_count: number;
  pareto_front: ParetoPoint[];
  bundles: Record<string, SimulateResponse>;
}

export interface ChatResponse {
  reply: string;
  provider: string;
  station_id: string | null;
  tool_calls_used: string[];
  grounded_facts: Record<string, unknown>;
}
