"""What-If Policy Simulation Engine for AtmosTwin AI (Delhi NCT).

Evaluates urban decarbonization and clean-air interventions across:
  - CO2e sectoral emissions (via `carbon_inventory.py`, strictly separate)
  - Station-level PM2.5 dispersion delta with wind-directed upwind spillover
  - Population-weighted and Environmental Equity-weighted PM2.5 exposure
  - Implementation cost (INR Crore/year) and citizen mobility loss (%)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ml.optimization.carbon_inventory import (
    DELHI_DAILY_BUILDING_GWH,
    DELHI_DAILY_DG_DIESEL_ML,
    DELHI_DAILY_INDUSTRY_FUEL_TCO2E,
    DELHI_DAILY_INDUSTRY_GWH,
    DELHI_DAILY_VKT_MILLION,
    EMISSION_FACTORS,
    EV_KWH_PER_KM,
    FLEET_SHARES,
    compute_sectoral_co2e,
)
from ml.optimization.health_impact import compute_health_equity_impact
from ml.pipelines.fetch_delhi_data import compute_indian_aqi_pm25

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DELHI_TOTAL_AREA_M2 = 1_484_000_000.0  # Delhi NCT official area: 1,484 km^2
CANOPY_AREA_M2_PER_TREE = 30.0         # Mature urban shade tree crown (~6.2m diameter)
TREE_CANOPY_NDVI_CONTRAST = 0.55       # Mature canopy (~0.68) minus impervious background (~0.13)

POLICY_BOUNDS: dict[str, tuple[float, float]] = {
    "traffic_reduction_pct": (0.0, 50.0),
    "ev_adoption_pct": (0.0, 80.0),
    "diesel_restriction_pct": (0.0, 100.0),
    "building_efficiency_pct": (0.0, 45.0),
    "solar_grid_shift_pct": (0.0, 75.0),
    "urban_trees_thousands": (0.0, 500.0),
}

POLICY_KEYS: tuple[str, ...] = tuple(POLICY_BOUNDS.keys())

ZONE_IND_PM_SHARE = {
    "industrial": 0.26,
    "commercial": 0.18,
    "traffic_hub": 0.17,
    "residential": 0.13,
    "background": 0.08,
}


@dataclass(frozen=True)
class PolicyPortfolio:
    """Six urban policy levers for Delhi NCT What-If simulation."""

    traffic_reduction_pct: float = 0.0
    ev_adoption_pct: float = 0.0
    diesel_restriction_pct: float = 0.0
    building_efficiency_pct: float = 0.0
    solar_grid_shift_pct: float = 0.0
    urban_trees_thousands: float = 0.0

    def clipped(self) -> "PolicyPortfolio":
        vals = {
            k: float(np.clip(getattr(self, k), POLICY_BOUNDS[k][0], POLICY_BOUNDS[k][1]))
            for k in POLICY_KEYS
        }
        return PolicyPortfolio(**vals)

    def to_vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in POLICY_KEYS], dtype=float)

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(getattr(self, k)), 2) for k in POLICY_KEYS}


@dataclass
class SimulationContext:
    """Pre-aligned station, baseline PM2.5, and wind-advection arrays for fast evaluation."""

    stations_df: pd.DataFrame
    baseline_pm25: np.ndarray  # (N,)
    wind_matrix: np.ndarray    # (N, N) row-normalized incoming upwind weights
    pop_weights: np.ndarray    # (N,) normalized population density weights
    equity_weights: np.ndarray # (N,) normalized equity weights
    raw_equity: np.ndarray     # (N,) raw equity_weight in [0.25, 1.0]
    transport_share: np.ndarray
    industry_dg_share: np.ndarray
    baseline_co2e_t_day: float
    baseline_pm25_mean: float
    baseline_pop_pm25: float
    baseline_equity_pm25: float


def load_simulation_context(baseline_pm25_override: np.ndarray | None = None) -> SimulationContext:
    """Load Delhi stations, latest observed PM2.5 baseline, and wind advection matrix."""
    stations_df = pd.read_parquet(PROCESSED_DIR / "delhi_stations.parquet")
    stations_df = stations_df.sort_values("station_id").reset_index(drop=True)
    station_ids = stations_df["station_id"].tolist()
    n = len(station_ids)

    if baseline_pm25_override is not None:
        baseline_pm25 = np.asarray(baseline_pm25_override, dtype=float)
    else:
        env_df = pd.read_parquet(PROCESSED_DIR / "delhi_hourly_env.parquet")
        hist = env_df[env_df["is_forecast_horizon"] == 0]
        latest_ts = hist["timestamp"].max()
        latest_df = hist[hist["timestamp"] == latest_ts].set_index("station_id").reindex(station_ids)
        baseline_pm25 = latest_df["pm2_5"].to_numpy(dtype=float)

    edges_path = PROCESSED_DIR / "delhi_latest_wind_edges.parquet"
    wind_mat = np.zeros((n, n), dtype=float)
    if edges_path.exists():
        edges_df = pd.read_parquet(edges_path)
        idx_map = {sid: i for i, sid in enumerate(station_ids)}
        for row in edges_df.itertuples():
            i = idx_map.get(row.source_id)
            j = idx_map.get(row.target_id)
            if i is not None and j is not None:
                wind_mat[j, i] = float(row.wind_edge_weight)
        row_sums = wind_mat.sum(axis=1, keepdims=True)
        wind_mat = np.divide(wind_mat, np.maximum(row_sums, 1e-6), out=np.zeros_like(wind_mat), where=row_sums > 1e-6)
    else:
        np.fill_diagonal(wind_mat, 1.0)

    pop = stations_df["pop_density_per_km2"].to_numpy(dtype=float)
    pop_weights = pop / pop.sum()
    raw_equity = stations_df["equity_weight"].to_numpy(dtype=float)
    equity_weights = raw_equity / raw_equity.sum()

    traffic_idx = stations_df["traffic_intensity_index"].to_numpy(dtype=float)
    transport_share = 0.18 + 0.16 * traffic_idx
    industry_dg_share = stations_df["zone_type"].map(ZONE_IND_PM_SHARE).fillna(0.15).to_numpy(dtype=float)

    base_co2e, _ = compute_sectoral_co2e(stations_df)

    return SimulationContext(
        stations_df=stations_df,
        baseline_pm25=baseline_pm25,
        wind_matrix=wind_mat,
        pop_weights=pop_weights,
        equity_weights=equity_weights,
        raw_equity=raw_equity,
        transport_share=transport_share,
        industry_dg_share=industry_dg_share,
        baseline_co2e_t_day=base_co2e.net_total_tonnes_day,
        baseline_pm25_mean=float(np.mean(baseline_pm25)),
        baseline_pop_pm25=float(np.sum(pop_weights * baseline_pm25)),
        baseline_equity_pm25=float(np.sum(equity_weights * baseline_pm25)),
    )


def evaluate_policy_batch(X: np.ndarray, ctx: SimulationContext) -> dict[str, np.ndarray]:
    """Vectorized evaluation of (M, 6) policy matrix for fast NSGA-II optimization.

    Returns dict of 1D arrays of length M:
      co2e_tonnes_day, equity_pm25, pop_pm25, mean_pm25, cost_inr_crore, mobility_loss_pct
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    traf_pct = np.clip(X[:, 0], *POLICY_BOUNDS["traffic_reduction_pct"])
    ev_pct = np.clip(X[:, 1], *POLICY_BOUNDS["ev_adoption_pct"])
    diesel_pct = np.clip(X[:, 2], *POLICY_BOUNDS["diesel_restriction_pct"])
    bldg_pct = np.clip(X[:, 3], *POLICY_BOUNDS["building_efficiency_pct"])
    solar_pct = np.clip(X[:, 4], *POLICY_BOUNDS["solar_grid_shift_pct"])
    trees_k = np.clip(X[:, 5], *POLICY_BOUNDS["urban_trees_thousands"])

    t = traf_pct / 100.0
    ev = ev_pct / 100.0
    d = diesel_pct / 100.0
    b = bldg_pct / 100.0
    s = solar_pct / 100.0
    tr = trees_k / 500.0

    # --- 1. CO2e Inventory (vectorized matching carbon_inventory.py exactly) ---
    cea_ef = float(EMISSION_FACTORS["cea_india_grid_kg_per_kwh"]["value"])
    solar_ef = float(EMISSION_FACTORS["solar_lifecycle_kg_per_kwh"]["value"])
    grid_ef = (1.0 - s) * cea_ef + s * solar_ef

    total_vkt = DELHI_DAILY_VKT_MILLION * 1e6
    pass_scale = 1.0 - t

    vkt_2w = total_vkt * FLEET_SHARES["two_wheeler_petrol"] * pass_scale * (1.0 - ev)
    vkt_car_p = total_vkt * FLEET_SHARES["car_petrol"] * pass_scale * (1.0 - ev)
    vkt_car_cng = total_vkt * FLEET_SHARES["car_cng"] * pass_scale * (1.0 - 0.50 * ev)
    vkt_dsl = total_vkt * FLEET_SHARES["diesel_commercial_hdv"] * (1.0 - 0.70 * d)
    vkt_ev_new = (
        total_vkt * FLEET_SHARES["two_wheeler_petrol"] * pass_scale * ev
        + total_vkt * FLEET_SHARES["car_petrol"] * pass_scale * ev
        + total_vkt * FLEET_SHARES["car_cng"] * pass_scale * (0.50 * ev)
        + total_vkt * FLEET_SHARES["diesel_commercial_hdv"] * (0.20 * d)
    )
    vkt_ev_tot = total_vkt * FLEET_SHARES["ev_existing"] * (1.0 - 0.35 * t) + vkt_ev_new

    co2_tr = (
        vkt_2w * float(EMISSION_FACTORS["ara_2w_petrol_g_per_km"]["value"]) / 1e6
        + vkt_car_p * float(EMISSION_FACTORS["arai_car_petrol_g_per_km"]["value"]) / 1e6
        + vkt_car_cng * float(EMISSION_FACTORS["arai_car_cng_g_per_km"]["value"]) / 1e6
        + vkt_dsl * float(EMISSION_FACTORS["arai_diesel_lcv_hdv_g_per_km"]["value"]) / 1e6
        + (vkt_ev_tot * EV_KWH_PER_KM * grid_ef) / 1000.0
    )

    co2_bldg = (DELHI_DAILY_BUILDING_GWH * 1e6 * (1.0 - b) * grid_ef) / 1000.0 + (
        DELHI_DAILY_DG_DIESEL_ML * 1e6 * (1.0 - 0.75 * d) * (1.0 - 0.30 * b)
        * float(EMISSION_FACTORS["ipcc_diesel_litre_kg_co2e"]["value"])
    ) / 1000.0

    co2_ind = (DELHI_DAILY_INDUSTRY_GWH * 1e6 * (1.0 - 0.30 * b) * grid_ef) / 1000.0 + (
        DELHI_DAILY_INDUSTRY_FUEL_TCO2E * (1.0 - 0.25 * d - 0.10 * s)
    )
    tree_seq = (trees_k * 1000.0 * float(EMISSION_FACTORS["urban_tree_seq_tonnes_per_year"]["value"])) / 365.0
    co2e_total = np.maximum(0.0, co2_tr + co2_bldg + co2_ind - tree_seq)

    # --- 2. Station-level PM2.5 dispersion response + wind-graph spillover ---
    tr_survival = (1.0 - 0.85 * t) * (1.0 - 0.52 * ev) * (1.0 - 0.38 * d)
    tr_cut = 1.0 - tr_survival

    ind_survival = (1.0 - 0.55 * d) * np.maximum(0.0, 1.0 - 0.22 * b - 0.12 * s)
    ind_cut = 1.0 - ind_survival

    # (M, N)
    local_rel_cut = tr_cut[:, None] * ctx.transport_share[None, :] + ind_cut[:, None] * ctx.industry_dg_share[None, :]
    upwind_rel_cut = local_rel_cut @ ctx.wind_matrix.T
    eff_rel_cut = 0.78 * local_rel_cut + 0.22 * upwind_rel_cut

    tree_cut = np.minimum(0.055, 0.045 * tr[:, None] * (0.60 + 0.40 * ctx.raw_equity[None, :]))
    pm25_sim = ctx.baseline_pm25[None, :] * (1.0 - eff_rel_cut) * (1.0 - tree_cut)

    # Urban canopy & NDVI gain (strictly physical area fraction over Delhi NCT)
    green_cover_gain_frac = (trees_k * 1000.0 * CANOPY_AREA_M2_PER_TREE) / DELHI_TOTAL_AREA_M2
    green_cover_gain_pct = green_cover_gain_frac * 100.0
    ndvi_delta = green_cover_gain_frac * TREE_CANOPY_NDVI_CONTRAST

    # Urban Heat Island cooling (deg C): trees (shade + evapotranspiration),
    # building efficiency (cool roofs / less AC waste heat), traffic reduction (less engine heat)
    uhi_cooling_c = 1.35 * tr + 1.89 * b + 1.30 * t

    equity_pm25 = pm25_sim @ ctx.equity_weights
    pop_pm25 = pm25_sim @ ctx.pop_weights
    mean_pm25 = pm25_sim.mean(axis=1)

    # --- 3. Annual Cost (INR Crore / year) & Mobility Loss (%) ---
    cost_inr = (
        (1400.0 * t + 1200.0 * (t**2))
        + (2400.0 * ev + 1600.0 * (ev**2))
        + (1100.0 * d + 900.0 * (d**2))
        + (1800.0 * b + 1400.0 * (b**2))
        + (2100.0 * s + 1500.0 * (s**2))
        + (300.0 * tr)
    )
    mobility_loss = np.maximum(0.0, 0.65 * traf_pct + 0.16 * diesel_pct - 0.10 * ev_pct)

    return {
        "co2e_tonnes_day": co2e_total,
        "equity_pm25": equity_pm25,
        "pop_pm25": pop_pm25,
        "mean_pm25": mean_pm25,
        "cost_inr_crore": cost_inr,
        "mobility_loss_pct": mobility_loss,
        "green_cover_gain_pct": green_cover_gain_pct,
        "ndvi_delta": ndvi_delta,
        "uhi_cooling_c": uhi_cooling_c,
        "pm25_sim_matrix": pm25_sim,
    }


def simulate_what_if(
    policy: PolicyPortfolio,
    ctx: SimulationContext | None = None,
) -> dict:
    """Run a full What-If simulation comparing Baseline vs. Simulated outcomes."""
    if ctx is None:
        ctx = load_simulation_context()

    pol = policy.clipped()
    base_co2e, base_zone_df = compute_sectoral_co2e(ctx.stations_df)
    sim_co2e, sim_zone_df = compute_sectoral_co2e(
        ctx.stations_df,
        traffic_reduction_pct=pol.traffic_reduction_pct,
        ev_adoption_pct=pol.ev_adoption_pct,
        diesel_restriction_pct=pol.diesel_restriction_pct,
        building_efficiency_pct=pol.building_efficiency_pct,
        solar_grid_shift_pct=pol.solar_grid_shift_pct,
        urban_trees_thousands=pol.urban_trees_thousands,
    )

    batch_res = evaluate_policy_batch(pol.to_vector()[None, :], ctx)
    pm25_sim = batch_res["pm25_sim_matrix"][0]
    sim_eq_pm25 = float(batch_res["equity_pm25"][0])
    sim_pop_pm25 = float(batch_res["pop_pm25"][0])
    sim_mean_pm25 = float(batch_res["mean_pm25"][0])
    cost_inr = float(batch_res["cost_inr_crore"][0])
    mob_loss = float(batch_res["mobility_loss_pct"][0])
    green_gain_pct = float(batch_res["green_cover_gain_pct"][0])
    ndvi_delta_mean = float(batch_res["ndvi_delta"][0])
    uhi_cooling_mean = float(batch_res["uhi_cooling_c"][0])

    has_veg = {"green_cover_pct", "ndvi_score"}.issubset(ctx.stations_df.columns)
    has_uhi = {"surface_temp_c", "uhi_intensity_c"}.issubset(ctx.stations_df.columns)
    base_green_arr = (
        ctx.stations_df["green_cover_pct"].fillna(0.0).to_numpy(dtype=float)
        if has_veg
        else np.zeros(len(ctx.stations_df), dtype=float)
    )
    base_ndvi_arr = (
        ctx.stations_df["ndvi_score"].fillna(0.0).to_numpy(dtype=float)
        if has_veg
        else np.zeros(len(ctx.stations_df), dtype=float)
    )
    base_lst_arr = (
        ctx.stations_df["surface_temp_c"].fillna(0.0).to_numpy(dtype=float)
        if has_uhi
        else np.zeros(len(ctx.stations_df), dtype=float)
    )
    base_uhi_arr = (
        ctx.stations_df["uhi_intensity_c"].fillna(0.0).to_numpy(dtype=float)
        if has_uhi
        else np.zeros(len(ctx.stations_df), dtype=float)
    )
    # Prioritize afforestation slightly in higher-equity/vulnerable zones (mean weight = 1.0)
    eq_priority = ctx.raw_equity / max(float(ctx.raw_equity.mean()), 1e-6)
    st_green_gain = green_gain_pct * eq_priority
    st_ndvi_delta = ndvi_delta_mean * eq_priority
    # Impervious, hotter zones capture slightly stronger UHI cooling from urban interventions
    raw_imp = np.clip(1.0 - base_ndvi_arr, 0.25, 0.92) if has_veg else np.ones(len(ctx.stations_df), dtype=float)
    heat_mult = (0.55 * (raw_imp / max(float(raw_imp.mean()), 1e-6)) + 0.45 * eq_priority)
    heat_mult = heat_mult / max(float(heat_mult.mean()), 1e-6)
    st_uhi_cooling = uhi_cooling_mean * heat_mult
    base_green_mean = float(base_green_arr.mean())
    base_ndvi_mean = float(base_ndvi_arr.mean())
    sim_green_mean = float(np.clip(base_green_arr + st_green_gain, 0.0, 100.0).mean()) if has_veg else green_gain_pct
    sim_ndvi_mean = float(np.clip(base_ndvi_arr + st_ndvi_delta, 0.08, 0.78).mean()) if has_veg else ndvi_delta_mean
    base_uhi_mean = float(base_uhi_arr.mean())
    sim_uhi_mean = float((base_uhi_arr - st_uhi_cooling).mean()) if has_uhi else -uhi_cooling_mean

    base_aqi = compute_indian_aqi_pm25(pd.Series(ctx.baseline_pm25)).to_numpy()
    sim_aqi = compute_indian_aqi_pm25(pd.Series(pm25_sim)).to_numpy()

    co2_delta = sim_co2e.net_total_tonnes_day - base_co2e.net_total_tonnes_day
    co2_pct = (-co2_delta / max(base_co2e.net_total_tonnes_day, 1e-6)) * 100.0

    station_impacts = []
    for idx, row in ctx.stations_df.iterrows():
        b_pm = float(ctx.baseline_pm25[idx])
        s_pm = float(pm25_sim[idx])
        co2_d = float(sim_zone_df["net_co2e_t_day"].iloc[idx] - base_zone_df["net_co2e_t_day"].iloc[idx])
        station_impacts.append(
            {
                "station_id": row["station_id"],
                "name": row["name"],
                "zone_type": row["zone_type"],
                "equity_weight": round(float(row["equity_weight"]), 4),
                "schools_within_2_5km": int(row["schools_within_2_5km"]),
                "hospitals_within_2_5km": int(row["hospitals_within_2_5km"]),
                "baseline_pm25": round(b_pm, 2),
                "simulated_pm25": round(s_pm, 2),
                "pm25_delta": round(s_pm - b_pm, 2),
                "baseline_aqi": round(float(base_aqi[idx]), 1),
                "simulated_aqi": round(float(sim_aqi[idx]), 1),
                "net_co2e_delta_t_day": round(co2_d, 2),
                "ndvi_delta": round(float(st_ndvi_delta[idx]), 4),
                "green_cover_gain_pct": round(float(st_green_gain[idx]), 3),
                "uhi_cooling_c": round(float(st_uhi_cooling[idx]), 3),
                "simulated_surface_temp_c": round(float(base_lst_arr[idx] - st_uhi_cooling[idx]), 2) if has_uhi else None,
                "simulated_uhi_c": round(float(base_uhi_arr[idx] - st_uhi_cooling[idx]), 2) if has_uhi else None,
            }
        )

    health_equity_impact = compute_health_equity_impact(
        station_impacts=station_impacts,
        pop_densities=ctx.stations_df["pop_density_per_km2"].to_numpy(dtype=float),
    )

    return {
        "policy": pol.to_dict(),
        "baseline_co2e": base_co2e.to_dict(),
        "simulated_co2e": sim_co2e.to_dict(),
        "co2e_reduction_tonnes_day": round(-co2_delta, 2),
        "co2e_reduction_pct": round(co2_pct, 2),
        "baseline_pm25_mean": round(ctx.baseline_pm25_mean, 2),
        "simulated_pm25_mean": round(sim_mean_pm25, 2),
        "pm25_delta_mean": round(sim_mean_pm25 - ctx.baseline_pm25_mean, 2),
        "baseline_pop_weighted_pm25": round(ctx.baseline_pop_pm25, 2),
        "simulated_pop_weighted_pm25": round(sim_pop_pm25, 2),
        "pop_weighted_pm25_delta": round(sim_pop_pm25 - ctx.baseline_pop_pm25, 2),
        "baseline_equity_weighted_pm25": round(ctx.baseline_equity_pm25, 2),
        "simulated_equity_weighted_pm25": round(sim_eq_pm25, 2),
        "equity_weighted_pm25_delta": round(sim_eq_pm25 - ctx.baseline_equity_pm25, 2),
        "baseline_ndvi_mean": round(base_ndvi_mean, 4) if has_veg else None,
        "simulated_ndvi_mean": round(sim_ndvi_mean, 4) if has_veg else None,
        "ndvi_delta": round(ndvi_delta_mean, 4),
        "baseline_green_cover_pct": round(base_green_mean, 2) if has_veg else None,
        "simulated_green_cover_pct": round(sim_green_mean, 2) if has_veg else None,
        "green_cover_gain_pct": round(green_gain_pct, 3),
        "baseline_uhi_mean_c": round(base_uhi_mean, 2) if has_uhi else None,
        "simulated_uhi_mean_c": round(sim_uhi_mean, 2) if has_uhi else None,
        "uhi_cooling_c": round(uhi_cooling_mean, 3),
        "annual_cost_inr_crore": round(cost_inr, 2),
        "mobility_loss_pct": round(mob_loss, 2),
        "health_equity_impact": health_equity_impact,
        "station_impacts": station_impacts,
    }
