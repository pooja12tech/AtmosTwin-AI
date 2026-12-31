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
  green_cover_pct?: number | null;
  ndvi_score?: number | null;
  surface_temp_c?: number | null;
  uhi_intensity_c?: number | null;
  heat_risk_tier?: string | null;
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
  mean_ndvi?: number | null;
  mean_green_cover_pct?: number | null;
  mean_surface_temp_c?: number | null;
  mean_uhi_intensity_c?: number | null;
  mean_cpcb_aqi?: number | null;
  grap_stage?: string | null;
  grap_stage_num?: number | null;
}

export interface DataSourceSummary {
  air_quality: string;
  meteorology: string;
  openaq_enabled: boolean;
  openaq_matched_hubs: number;
  blended_rows: number;
  blend_weights: string;
}

export interface StationsResponse {
  latest_observed_ts: string;
  city_summary: CitySummary;
  stations: Station[];
  wind_edges: WindEdge[];
  openaq_matched_hubs?: number;
  data_source_summary?: DataSourceSummary;
}

export type PollutantKey =
  | "pm2_5"
  | "pm10"
  | "nitrogen_dioxide"
  | "ozone"
  | "sulphur_dioxide"
  | "cpcb_aqi";

export interface HourlyForecastPoint {
  horizon_hour: number;
  timestamp: string;
  pm25_forecast: number;
  forecast_value?: number;
  lgbm_pm25: number;
  stgnn_pm25: number;
  lower_90: number;
  upper_90: number;
  persistence_pm25: number;
  persistence_value?: number;
  cpcb_aqi_forecast: number;
  cpcb_category?: string;
  dominant_pollutant?: string;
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
  pollutant?: PollutantKey;
  pollutant_label?: string;
  unit?: string;
  current_value?: number | null;
  cpcb_category?: string | null;
  dominant_pollutant?: string | null;
  sub_indices?: Record<string, number> | null;
  primary_model: string;
  uncertainty_method: string;
  key_horizons: Array<{
    horizon: string;
    timestamp: string;
    persistence_pm25: number;
    persistence_value?: number;
    lgbm_cqr: { pm25?: number; lower_90?: number; upper_90?: number };
    wind_stgnn: { pm25?: number; lower_90?: number; upper_90?: number };
    ensemble_pm25: number;
    predicted_value?: number;
    lower_90: number;
    upper_90: number;
    cpcb_category?: string;
    dominant_pollutant?: string;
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
  ndvi_delta?: number;
  green_cover_gain_pct?: number;
  uhi_cooling_c?: number;
  simulated_surface_temp_c?: number | null;
  simulated_uhi_c?: number | null;
}

export interface HealthEquityImpact {
  residents_moved_cleaner_tier: number;
  schools_moved_below_poor: number;
  hospitals_moved_below_poor: number;
  equity_benefit_ratio: number;
  clean_air_person_days_gained_yr: number;
  estimated_avoided_acute_er_visits_yr: number;
  methodology_note: string;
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
  baseline_ndvi_mean?: number | null;
  simulated_ndvi_mean?: number | null;
  ndvi_delta?: number;
  baseline_green_cover_pct?: number | null;
  simulated_green_cover_pct?: number | null;
  green_cover_gain_pct?: number;
  baseline_uhi_mean_c?: number | null;
  simulated_uhi_mean_c?: number | null;
  uhi_cooling_c?: number;
  annual_cost_inr_crore: number;
  mobility_loss_pct: number;
  health_equity_impact?: HealthEquityImpact;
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

export interface GreenZoneProperties {
  osm_id: string;
  name: string;
  category: string;
  area_ha: number;
  ndvi_score: number;
  is_key_lung: boolean;
  centroid: [number, number];
}

export interface GreenZoneFeature {
  type: "Feature";
  properties: GreenZoneProperties;
  geometry: {
    type: "Polygon" | "MultiPolygon";
    coordinates: unknown;
  };
}

export interface GreenZonesGeoJSON {
  type: "FeatureCollection";
  metadata?: {
    source?: string;
    feature_count?: number;
    total_green_area_ha?: number;
    key_lungs_count?: number;
    city_mean_green_cover_pct?: number;
    city_mean_ndvi?: number;
  };
  features: GreenZoneFeature[];
}

export interface StationVegetationSummary {
  station_id: string;
  name: string;
  zone_type: string;
  green_cover_pct: number | null;
  ndvi_score: number | null;
}

export interface VegetationResponse {
  city_mean_ndvi: number | null;
  city_mean_green_cover_pct: number | null;
  station_summary: StationVegetationSummary[];
  geojson: GreenZonesGeoJSON;
}

export interface UhiGridPoint {
  lat: number;
  lon: number;
  surface_temp_c: number;
  uhi_intensity_c: number;
}

export interface UhiStationSummary {
  station_id: string;
  name: string;
  zone_type: string;
  latitude: number;
  longitude: number;
  ndvi_score: number | null;
  green_cover_pct: number | null;
  surface_temp_c: number;
  uhi_intensity_c: number;
  heat_risk_tier: string;
}

export interface UhiResponse {
  metadata: {
    source?: string;
    baseline_stations?: string[];
    baseline_lst_c?: number;
    mean_surface_temp_c?: number;
    mean_uhi_intensity_c?: number;
    ndvi_uhi_correlation?: number;
    tier_counts?: Record<string, number>;
  };
  hottest_station: {
    station_id: string;
    name: string;
    surface_temp_c: number;
    uhi_intensity_c: number;
    heat_risk_tier: string;
  };
  coolest_station: {
    station_id: string;
    name: string;
    surface_temp_c: number;
    uhi_intensity_c: number;
    heat_risk_tier: string;
  };
  ndvi_uhi_correlation: number | null;
  stations: UhiStationSummary[];
  grid_points: UhiGridPoint[];
}

export interface BoundaryFeatureProperties {
  name: string;
  admin_level: string;
  role: "nct_boundary" | "district";
}

export interface RoadFeatureProperties {
  osm_id: string;
  name: string;
  highway: "motorway" | "trunk" | "primary";
  traffic_load: number;
  nearest_station_id: string;
}

export interface BuildingFeatureProperties {
  osm_id: string;
  hub_id: string;
  zone_type: string;
  height_m: number;
  levels: number | null;
}

export interface CityGeometryResponse {
  boundary: {
    type: "FeatureCollection";
    metadata?: Record<string, unknown>;
    features: Array<{ type: "Feature"; properties: BoundaryFeatureProperties; geometry: unknown }>;
  };
  roads: {
    type: "FeatureCollection";
    metadata?: Record<string, unknown>;
    features: Array<{ type: "Feature"; properties: RoadFeatureProperties; geometry: unknown }>;
  };
  buildings_3d: {
    type: "FeatureCollection";
    metadata?: Record<string, unknown>;
    features: Array<{ type: "Feature"; properties: BuildingFeatureProperties; geometry: unknown }>;
  } | null;
  stats: {
    boundary_features: number;
    road_segments: number;
    mean_road_traffic_load: number | null;
    buildings_count: number;
    mean_building_height_m: number | null;
  };
}

export interface GrapPreset {
  id: string;
  label: string;
  short_label: string;
  target_stage: number;
  summary: string;
  policy: PolicyInput;
}

export interface GrapStationAlert {
  station_id: string;
  name: string;
  zone_type: string;
  equity_weight: number;
  schools_within_2_5km: number;
  hospitals_within_2_5km: number;
  current_aqi: number;
  current_stage: string;
  current_stage_num: number;
  expected_peak_aqi: number;
  expected_peak_hour: string;
  expected_stage: string;
  upper_90_peak_aqi: number;
  upper_90_stage: string;
  upper_90_stage_num: number;
  trigger_horizon: string;
  uncertainty_escalated: boolean;
  recommended_preset_id: string;
  recommended_interventions: string[];
}

export interface GrapAlertsResponse {
  current_grap_stage: string;
  current_stage_num: number;
  city_mean_current_aqi: number;
  forecast_peak_grap_stage: string;
  forecast_peak_stage_num: number;
  city_peak_expected_aqi: number;
  forecast_upper_grap_stage: string;
  forecast_upper_stage_num: number;
  city_peak_upper_90_aqi: number;
  early_warning_count: number;
  uncertainty_escalated_count: number;
  total_exposed_schools_2_5km: number;
  total_exposed_hospitals_2_5km: number;
  recommended_preset_id: string;
  recommended_interventions: string[];
  alerts: GrapStationAlert[];
  presets: GrapPreset[];
}

export interface CounterfactualEpisode {
  episode_id: string;
  title: string;
  tag: string;
  start_ts: string;
  end_ts: string;
  hours: number;
  city_mean_pm25: number;
  city_peak_pm25: number;
  peak_station_id: string;
  peak_station_name: string;
  peak_station_pm25: number;
  mean_wind_speed_10m: number;
  mean_blh: number;
  severe_hours: number;
  poor_or_worse_hours: number;
}

export interface CounterfactualHourlyPoint {
  hour_index: number;
  label: string;
  timestamp: string;
  city_observed_pm25: number;
  city_counterfactual_pm25: number;
  city_delta_pm25: number;
  station_observed_pm25: number;
  station_counterfactual_pm25: number;
  station_delta_pm25: number;
  wind_speed_10m: number;
  wind_direction_10m: number;
  boundary_layer_height: number;
  ventilation_index: number;
}

export interface ReplayStationFrame {
  station_id: string;
  observed_pm25: number;
  counterfactual_pm25: number;
  pm25_delta: number;
  wind_speed_10m: number;
  wind_direction_10m: number;
}

export interface CounterfactualReplayFrame {
  hour_index: number;
  timestamp: string;
  wind_speed_10m: number;
  boundary_layer_height: number;
  stations: ReplayStationFrame[];
}

export interface CounterfactualReplayResponse {
  episode_start_ts: string;
  episode_end_ts: string;
  hours: number;
  station_id: string;
  station_name: string;
  policy: PolicyInput;
  summary: {
    observed_peak_pm25: number;
    counterfactual_peak_pm25: number;
    peak_reduction_pm25: number;
    station_observed_peak_pm25: number;
    station_counterfactual_peak_pm25: number;
    observed_mean_pm25: number;
    counterfactual_mean_pm25: number;
    avoided_severe_hours: number;
    station_avoided_severe_hours: number;
    avoided_poor_hours: number;
    equity_exposure_reduction_pct: number;
    cumulative_co2e_avoided_tonnes: number;
  };
  hourly_series: CounterfactualHourlyPoint[];
  frames: CounterfactualReplayFrame[];
}

export interface HistoryTrendPoint {
  timestamp: string;
  pm2_5: number;
  city_mean_pm25: number;
  city_max_pm25?: number;
  equity_weighted_pm25?: number;
  pm10: number;
  nitrogen_dioxide: number;
  cpcb_aqi_pm25: number;
  wind_speed_10m: number;
  boundary_layer_height: number;
  ventilation_index: number;
  temperature_2m: number;
}

export interface DiurnalProfilePoint {
  hour: number;
  label: string;
  pm2_5: number;
  boundary_layer_height: number;
  wind_speed_10m: number;
}

export interface ZoneBreakdownRow {
  zone_type: string;
  station_count: number;
  pm2_5: number;
  pm10: number;
  nitrogen_dioxide: number;
  equity_weight: number;
}

export interface AqiDistributionRow {
  category: string;
  count: number;
  pct: number;
}

export interface HistoryTrendsResponse {
  station_id: string | null;
  station_name: string;
  days: number;
  granularity: "daily" | "hourly";
  series: HistoryTrendPoint[];
  diurnal_profile: DiurnalProfilePoint[];
  zone_breakdown: ZoneBreakdownRow[];
  aqi_distribution: AqiDistributionRow[];
  correlations: {
    boundary_layer_height: number;
    wind_speed_10m: number;
    ventilation_index: number;
    relative_humidity_2m: number;
  };
}

export interface ChatResponse {
  reply: string;
  provider: string;
  station_id: string | null;
  tool_calls_used: string[];
  grounded_facts: Record<string, unknown>;
}
