"""Verification tests for Phase 3: Carbon Inventory, What-If Simulator, and NSGA-II Optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.optimization.carbon_inventory import compute_sectoral_co2e
from ml.optimization.policy_optimizer import optimize_policy_portfolios
from ml.optimization.what_if_simulator import (
    PolicyPortfolio,
    evaluate_policy_batch,
    load_simulation_context,
    simulate_what_if,
)


def test_carbon_inventory_baseline_and_separation() -> None:
    ctx = load_simulation_context()
    base_summary, base_zones = compute_sectoral_co2e(ctx.stations_df)

    # Physical sanity for Delhi NCT daily GHG scale (~100k - 180k tCO2e/day)
    assert 100_000.0 <= base_summary.net_total_tonnes_day <= 180_000.0
    assert 35.0 <= base_summary.annualized_mt_co2e <= 66.0
    assert base_summary.tree_sequestration_tonnes_day == 0.0
    assert len(base_zones) == 22
    assert np.isclose(base_zones["net_co2e_t_day"].sum(), base_summary.net_total_tonnes_day, atol=2.0)

    # Strict separation: scaling PM2.5 does not alter CO2e inventory
    ctx_high_pm = load_simulation_context(baseline_pm25_override=ctx.baseline_pm25 * 2.0)
    assert np.isclose(ctx_high_pm.baseline_co2e_t_day, ctx.baseline_co2e_t_day, atol=1e-6)

    # EV + solar grid coupling saves more CO2e than EV alone + solar alone overlap check
    s_ev, _ = compute_sectoral_co2e(ctx.stations_df, ev_adoption_pct=50.0)
    s_sol, _ = compute_sectoral_co2e(ctx.stations_df, solar_grid_shift_pct=60.0)
    s_both, _ = compute_sectoral_co2e(ctx.stations_df, ev_adoption_pct=50.0, solar_grid_shift_pct=60.0)
    assert s_both.net_total_tonnes_day < s_ev.net_total_tonnes_day
    assert s_both.net_total_tonnes_day < s_sol.net_total_tonnes_day


def test_what_if_simulator_zero_and_max_sanity() -> None:
    ctx = load_simulation_context()

    # Zero intervention -> exact zero deltas
    zero_res = simulate_what_if(PolicyPortfolio(), ctx=ctx)
    assert zero_res["co2e_reduction_tonnes_day"] == 0.0
    assert zero_res["pm25_delta_mean"] == 0.0
    assert zero_res["equity_weighted_pm25_delta"] == 0.0
    assert zero_res["annual_cost_inr_crore"] == 0.0
    assert zero_res["mobility_loss_pct"] == 0.0
    assert zero_res["ndvi_delta"] == 0.0
    assert zero_res["green_cover_gain_pct"] == 0.0
    assert zero_res["uhi_cooling_c"] == 0.0
    he0 = zero_res["health_equity_impact"]
    assert he0["residents_moved_cleaner_tier"] == 0
    assert he0["schools_moved_below_poor"] == 0
    assert he0["estimated_avoided_acute_er_visits_yr"] == 0
    assert len(zero_res["station_impacts"]) == 22

    # Maximum intervention -> realistic reduction bounded by regional background floor
    max_pol = PolicyPortfolio(
        traffic_reduction_pct=50.0,
        ev_adoption_pct=80.0,
        diesel_restriction_pct=100.0,
        building_efficiency_pct=45.0,
        solar_grid_shift_pct=75.0,
        urban_trees_thousands=500.0,
    )
    max_res = simulate_what_if(max_pol, ctx=ctx)
    assert max_res["co2e_reduction_pct"] > 40.0
    assert max_res["pm25_delta_mean"] < -10.0
    # Regional NCR background keeps ambient PM2.5 physically > 40% of baseline
    assert max_res["simulated_pm25_mean"] > 0.40 * max_res["baseline_pm25_mean"]
    assert max_res["simulated_equity_weighted_pm25"] < max_res["baseline_equity_weighted_pm25"]
    assert max_res["ndvi_delta"] > 0.0
    assert max_res["green_cover_gain_pct"] > 0.0
    assert max_res["uhi_cooling_c"] > 0.0

    # Pure tree-planting monotonicity: 250k vs 500k trees
    trees_mid = simulate_what_if(PolicyPortfolio(urban_trees_thousands=250.0), ctx=ctx)
    trees_hi = simulate_what_if(PolicyPortfolio(urban_trees_thousands=500.0), ctx=ctx)
    assert 0.0 < trees_mid["ndvi_delta"] < max_res["ndvi_delta"]
    assert 0.0 < trees_mid["green_cover_gain_pct"] < max_res["green_cover_gain_pct"]
    assert 0.0 < trees_mid["uhi_cooling_c"] < trees_hi["uhi_cooling_c"] < max_res["uhi_cooling_c"]

    # Building efficiency and traffic reduction UHI cooling monotonicity
    bldg_mid = simulate_what_if(PolicyPortfolio(building_efficiency_pct=20.0), ctx=ctx)
    bldg_hi = simulate_what_if(PolicyPortfolio(building_efficiency_pct=45.0), ctx=ctx)
    traf_mid = simulate_what_if(PolicyPortfolio(traffic_reduction_pct=20.0), ctx=ctx)
    traf_hi = simulate_what_if(PolicyPortfolio(traffic_reduction_pct=50.0), ctx=ctx)
    assert 0.0 < bldg_mid["uhi_cooling_c"] < bldg_hi["uhi_cooling_c"]
    assert 0.0 < traf_mid["uhi_cooling_c"] < traf_hi["uhi_cooling_c"]

    # Batch evaluator matches single-policy simulate_what_if
    batch = evaluate_policy_batch(max_pol.to_vector()[None, :], ctx)
    assert np.isclose(batch["co2e_tonnes_day"][0], max_res["simulated_co2e"]["net_total_tonnes_day"], atol=0.1)
    assert np.isclose(batch["equity_pm25"][0], max_res["simulated_equity_weighted_pm25"], atol=0.05)
    assert np.isclose(batch["cost_inr_crore"][0], max_res["annual_cost_inr_crore"], atol=0.05)
    assert np.isclose(batch["ndvi_delta"][0], max_res["ndvi_delta"], atol=1e-4)
    assert np.isclose(batch["uhi_cooling_c"][0], max_res["uhi_cooling_c"], atol=1e-3)


def test_nsga2_pareto_bundles_and_constraints() -> None:
    ctx = load_simulation_context()
    max_budget = 4500.0
    max_mob = 20.0

    opt = optimize_policy_portfolios(
        max_budget_inr_crore=max_budget,
        max_mobility_loss_pct=max_mob,
        pop_size=70,
        n_gen=80,
        seed=42,
        ctx=ctx,
    )

    assert opt["pareto_count"] >= 10
    for pt in opt["pareto_front"]:
        assert pt["annual_cost_inr_crore"] <= max_budget + 1e-4
        assert pt["mobility_loss_pct"] <= max_mob + 1e-4

    bundles = opt["bundles"]
    assert set(bundles.keys()) == {"Low-Cost", "Balanced", "Max-Equity"}

    low = bundles["Low-Cost"]
    bal = bundles["Balanced"]
    eq = bundles["Max-Equity"]

    for b in (low, bal, eq):
        assert b["annual_cost_inr_crore"] <= max_budget + 1e-4
        assert b["mobility_loss_pct"] <= max_mob + 1e-4
        assert b["co2e_reduction_tonnes_day"] > 1000.0
        assert b["equity_weighted_pm25_delta"] < -0.5

    # Non-trivial Pareto ordering across Cost vs. Equity Exposure
    assert low["annual_cost_inr_crore"] < bal["annual_cost_inr_crore"]
    assert bal["annual_cost_inr_crore"] <= eq["annual_cost_inr_crore"] + 1e-4
    assert eq["simulated_equity_weighted_pm25"] < low["simulated_equity_weighted_pm25"]
    assert low["policy"] != bal["policy"]
    assert bal["policy"] != eq["policy"]


def test_nsga2_tight_budget_feasibility() -> None:
    opt_tight = optimize_policy_portfolios(
        max_budget_inr_crore=1800.0,
        max_mobility_loss_pct=12.0,
        pop_size=60,
        n_gen=60,
        seed=7,
    )
    assert opt_tight["pareto_count"] >= 5
    for b in opt_tight["bundles"].values():
        assert b["annual_cost_inr_crore"] <= 1800.0 + 1e-4
        assert b["mobility_loss_pct"] <= 12.0 + 1e-4


def test_grap_stage_thresholds_and_uncertainty_escalation() -> None:
    from ml.optimization.grap_alerts import classify_grap_stage, evaluate_grap_alerts

    assert classify_grap_stage(150)["stage_num"] == 0
    assert classify_grap_stage(200)["label"] == "Normal / Watch"
    assert classify_grap_stage(201)["label"] == "Stage I - Poor"
    assert classify_grap_stage(300)["stage_num"] == 1
    assert classify_grap_stage(301)["label"] == "Stage II - Very Poor"
    assert classify_grap_stage(400)["stage_num"] == 2
    assert classify_grap_stage(401)["label"] == "Stage III - Severe"
    assert classify_grap_stage(450)["stage_num"] == 3
    assert classify_grap_stage(451)["label"] == "Stage IV - Severe+"

    # Uncertainty-aware escalation: current AQI=180 (Normal), expected peak=280 (Stage I),
    # upper_90 PM2.5=260 -> AQI > 400 (Stage III/IV) -> must flag uncertainty_escalated=True
    mock_stations = [
        {
            "station_id": "DL_TEST",
            "name": "Test Hub",
            "zone_type": "traffic_hub",
            "equity_weight": 0.9,
            "schools_within_2_5km": 12,
            "hospitals_within_2_5km": 4,
            "latest_cpcb_aqi": 180.0,
            "latest_pm25": 84.0,
        }
    ]
    mock_fc = {
        "DL_TEST": {
            "hourly_series": [
                {
                    "horizon_hour": 12,
                    "pm25_forecast": 114.0,
                    "cpcb_aqi_forecast": 280.0,
                    "upper_90": 260.0,
                }
            ]
        }
    }
    res = evaluate_grap_alerts(mock_stations, mock_fc)
    assert res["current_stage_num"] == 0
    assert res["early_warning_count"] == 1
    assert res["uncertainty_escalated_count"] == 1
    al = res["alerts"][0]
    assert al["uncertainty_escalated"] is True
    assert al["trigger_horizon"] == "+12h"
    assert al["upper_90_stage_num"] >= 3
    assert al["schools_within_2_5km"] == 12
    assert al["hospitals_within_2_5km"] == 4
    assert len(res["presets"]) == 4


def test_counterfactual_replay_zero_exact_and_monotonic() -> None:
    from ml.optimization.counterfactual_replay import detect_historical_episodes, run_counterfactual_replay

    episodes = detect_historical_episodes(hours=72)
    assert len(episodes) >= 2
    ep = episodes[0]

    # Zero policy -> exact observed historical match
    zero_rep = run_counterfactual_replay(
        episode_start_ts=ep["start_ts"],
        hours=72,
        policy=PolicyPortfolio(),
        station_id="DL_ANAND_VIHAR",
    )
    for pt in zero_rep["hourly_series"]:
        assert np.isclose(pt["city_counterfactual_pm25"], pt["city_observed_pm25"], atol=1e-4)
        assert np.isclose(pt["station_counterfactual_pm25"], pt["station_observed_pm25"], atol=1e-4)
    assert zero_rep["summary"]["avoided_severe_hours"] == 0
    assert zero_rep["summary"]["peak_reduction_pm25"] == 0.0

    # Moderate vs Strong policy -> monotonically lower PM2.5, never negative, avoided_severe_hours >= 0
    mod_pol = PolicyPortfolio(traffic_reduction_pct=15.0, ev_adoption_pct=20.0, diesel_restriction_pct=40.0)
    hi_pol = PolicyPortfolio(
        traffic_reduction_pct=45.0,
        ev_adoption_pct=70.0,
        diesel_restriction_pct=95.0,
        building_efficiency_pct=35.0,
        solar_grid_shift_pct=60.0,
        urban_trees_thousands=400.0,
    )
    mod_rep = run_counterfactual_replay(ep["start_ts"], hours=72, policy=mod_pol, station_id="DL_ANAND_VIHAR")
    hi_rep = run_counterfactual_replay(ep["start_ts"], hours=72, policy=hi_pol, station_id="DL_ANAND_VIHAR")

    assert mod_rep["summary"]["counterfactual_mean_pm25"] < zero_rep["summary"]["observed_mean_pm25"]
    assert hi_rep["summary"]["counterfactual_mean_pm25"] < mod_rep["summary"]["counterfactual_mean_pm25"]
    assert hi_rep["summary"]["avoided_severe_hours"] >= 0
    for pt in hi_rep["hourly_series"]:
        assert pt["city_counterfactual_pm25"] >= 0.0
        assert pt["station_counterfactual_pm25"] >= 0.0


def test_health_impact_and_openaq_blend() -> None:
    from ml.optimization.health_impact import compute_health_equity_impact
    from ml.pipelines.openaq_blend import blend_ground_readings_into_env

    # Health impact proxy sanity
    sample_impacts = [
        {
            "station_id": "DL_A",
            "equity_weight": 0.95,
            "schools_within_2_5km": 10,
            "hospitals_within_2_5km": 3,
            "baseline_pm25": 110.0,
            "simulated_pm25": 75.0,
            "baseline_aqi": 267.0,
            "simulated_aqi": 150.0,
        },
        {
            "station_id": "DL_B",
            "equity_weight": 0.40,
            "schools_within_2_5km": 4,
            "hospitals_within_2_5km": 1,
            "baseline_pm25": 70.0,
            "simulated_pm25": 58.0,
            "baseline_aqi": 134.0,
            "simulated_aqi": 97.0,
        },
    ]
    he = compute_health_equity_impact(sample_impacts, pop_densities=np.array([25000.0, 12000.0]))
    assert he["residents_moved_cleaner_tier"] > 0
    assert he["schools_moved_below_poor"] == 10
    assert he["hospitals_moved_below_poor"] == 3
    assert he["equity_benefit_ratio"] > 1.0
    assert he["clean_air_person_days_gained_yr"] > 0
    assert he["estimated_avoided_acute_er_visits_yr"] > 0

    # Mocked OpenAQ v3 blending (0.7 * ground + 0.3 * CAMS)
    stations_df = pd.DataFrame([
        {"station_id": "DL_ANAND_VIHAR", "latitude": 28.6468, "longitude": 77.3164},
    ])
    ts_list = pd.date_range("2026-12-27 00:00", periods=8, freq="h")
    env_df = pd.DataFrame({
        "station_id": ["DL_ANAND_VIHAR"] * 8,
        "timestamp": ts_list,
        "pm2_5": [100.0] * 8,
        "pm10": [150.0] * 8,
        "is_forecast_horizon": [0] * 8,
    })
    mock_ground = [{
        "openaq_id": 999,
        "name": "Anand Vihar Ground",
        "latitude": 28.6475,
        "longitude": 77.3170,
        "readings": {"pm2_5": 200.0, "pm10": 250.0},
    }]
    blended, summary = blend_ground_readings_into_env(env_df, stations_df, mock_ground, max_match_km=6.0, blend_hours=6)
    assert summary["openaq_matched_hubs"] == 1
    assert summary["source"] == "openaq_v3_blended"
    # Older hours remain untouched (100.0); recent 6 hours blended to 0.7*200 + 0.3*100 = 170.0
    assert np.isclose(blended.iloc[0]["pm2_5"], 100.0)
    assert np.isclose(blended.iloc[-1]["pm2_5"], 170.0)
    assert np.isclose(blended.iloc[-1]["pm10"], 220.0)
