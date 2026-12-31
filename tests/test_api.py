"""Integration tests for all AtmosTwin AI FastAPI endpoints."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["stations_count"] == 22
    assert data["duckdb_hourly_rows"] > 40_000
    assert data["models_loaded"]["lgbm_quantile_cqr"] is True
    assert data["models_loaded"]["wind_aware_stgnn"] is True
    assert "openaq_matched_hubs" in data
    assert "data_source_summary" in data


def test_stations_endpoint(client: TestClient) -> None:
    resp = client.get("/stations")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["stations"]) == 22
    assert len(data["wind_edges"]) == 300
    assert "mean_pm25" in data["city_summary"]
    assert "baseline_co2e_tonnes_day" in data["city_summary"]
    assert "grap_stage" in data["city_summary"]
    assert "grap_stage_num" in data["city_summary"]

    sample = data["stations"][0]
    for key in (
        "station_id",
        "latitude",
        "longitude",
        "equity_weight",
        "green_cover_pct",
        "ndvi_score",
        "surface_temp_c",
        "uhi_intensity_c",
        "heat_risk_tier",
        "latest_pm25",
        "latest_cpcb_aqi",
    ):
        assert key in sample
    assert sample["ndvi_score"] is not None
    assert 0.08 <= sample["ndvi_score"] <= 0.78
    assert sample["green_cover_pct"] is not None
    assert 0.0 <= sample["green_cover_pct"] <= 100.0
    assert sample["surface_temp_c"] is not None
    assert sample["heat_risk_tier"] in {"Cool", "Moderate", "Elevated", "Severe UHI"}


def test_satellite_vegetation_endpoint(client: TestClient) -> None:
    resp = client.get("/satellite/vegetation")
    assert resp.status_code == 200
    data = resp.json()
    assert data["city_mean_ndvi"] is not None
    assert 0.08 <= data["city_mean_ndvi"] <= 0.78
    assert data["city_mean_green_cover_pct"] is not None
    assert 0.0 <= data["city_mean_green_cover_pct"] <= 100.0
    assert len(data["station_summary"]) == 22

    gj = data["geojson"]
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) > 0
    props = gj["features"][0]["properties"]
    for key in ("name", "category", "area_ha", "ndvi_score", "is_key_lung"):
        assert key in props


def test_satellite_uhi_endpoint(client: TestClient) -> None:
    resp = client.get("/satellite/uhi")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["stations"]) == 22
    assert len(data["grid_points"]) >= 400
    assert "station_id" in data["hottest_station"]
    assert "station_id" in data["coolest_station"]
    assert data["hottest_station"]["uhi_intensity_c"] > data["coolest_station"]["uhi_intensity_c"]
    assert data["ndvi_uhi_correlation"] is not None
    assert -1.0 <= data["ndvi_uhi_correlation"] < 0.0


def test_city_geometry_endpoint(client: TestClient) -> None:
    resp = client.get("/city/geometry")
    assert resp.status_code == 200
    data = resp.json()
    assert data["boundary"]["type"] == "FeatureCollection"
    assert len(data["boundary"]["features"]) >= 1
    assert data["roads"]["type"] == "FeatureCollection"
    assert len(data["roads"]["features"]) >= 5
    road_props = data["roads"]["features"][0]["properties"]
    assert 0.2 <= road_props["traffic_load"] <= 1.0
    assert data["buildings_3d"]["type"] == "FeatureCollection"
    assert len(data["buildings_3d"]["features"]) >= 20
    assert data["buildings_3d"]["features"][0]["properties"]["height_m"] > 0
    assert data["stats"]["road_segments"] == len(data["roads"]["features"])
    assert data["stats"]["buildings_count"] == len(data["buildings_3d"]["features"])

    no_bldg = client.get("/city/geometry?include_buildings=false")
    assert no_bldg.status_code == 200
    assert no_bldg.json()["buildings_3d"] is None


def test_forecast_endpoint_and_404(client: TestClient) -> None:
    resp = client.get("/forecast/DL_ANAND_VIHAR")
    assert resp.status_code == 200
    data = resp.json()
    assert data["station"]["station_id"] == "DL_ANAND_VIHAR"
    assert len(data["hourly_series"]) == 72
    assert len(data["key_horizons"]) == 3

    for pt in data["hourly_series"]:
        assert 0.0 <= pt["lower_90"] <= pt["pm25_forecast"] <= pt["upper_90"]

    bad = client.get("/forecast/DL_DOES_NOT_EXIST")
    assert bad.status_code == 404


@pytest.mark.parametrize(
    "pollutant,expected_unit",
    [
        ("pm10", "µg/m³"),
        ("nitrogen_dioxide", "µg/m³"),
        ("ozone", "µg/m³"),
        ("sulphur_dioxide", "µg/m³"),
        ("cpcb_aqi", "AQI"),
    ],
)
def test_forecast_multi_pollutant_and_validation(
    client: TestClient, pollutant: str, expected_unit: str
) -> None:
    resp = client.get(f"/forecast/DL_ANAND_VIHAR?pollutant={pollutant}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["pollutant"] == pollutant
    assert data["unit"] == expected_unit
    assert data["cpcb_category"] in {"Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"}
    assert len(data["hourly_series"]) == 72
    assert len(data["key_horizons"]) == 3
    for pt in data["hourly_series"]:
        assert 0.0 <= pt["lower_90"] <= pt["forecast_value"] <= pt["upper_90"]
    if pollutant == "cpcb_aqi":
        assert data["dominant_pollutant"] in {"pm2_5", "pm10", "nitrogen_dioxide", "ozone", "sulphur_dioxide"}
        assert data["sub_indices"] is not None
        assert data["hourly_series"][0]["forecast_value"] <= 500.0


def test_forecast_invalid_pollutant_422(client: TestClient) -> None:
    bad = client.get("/forecast/DL_ANAND_VIHAR?pollutant=benzene_invalid")
    assert bad.status_code == 422


def test_explain_endpoint(client: TestClient) -> None:
    resp = client.get("/explain/DL_PATPARGANJ")
    assert resp.status_code == 200
    data = resp.json()
    assert data["station"]["station_id"] == "DL_PATPARGANJ"
    assert "+24h" in data["local_shap_by_horizon"]
    assert len(data["local_shap_by_horizon"]["+24h"]["top_drivers"]) >= 5
    assert len(data["upwind_contributors"]) > 0
    weights = [u["wind_edge_weight"] for u in data["upwind_contributors"]]
    assert weights == sorted(weights, reverse=True)


def test_simulate_endpoint(client: TestClient) -> None:
    payload = {
        "traffic_reduction_pct": 25.0,
        "ev_adoption_pct": 45.0,
        "diesel_restriction_pct": 70.0,
        "building_efficiency_pct": 20.0,
        "solar_grid_shift_pct": 35.0,
        "urban_trees_thousands": 250.0,
    }
    resp = client.post("/simulate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["co2e_reduction_tonnes_day"] > 0.0
    assert data["equity_weighted_pm25_delta"] < 0.0
    assert data["annual_cost_inr_crore"] > 0.0
    assert data["ndvi_delta"] > 0.0
    assert data["green_cover_gain_pct"] > 0.0
    assert data["uhi_cooling_c"] > 0.0
    assert "health_equity_impact" in data
    assert data["health_equity_impact"]["estimated_avoided_acute_er_visits_yr"] > 0
    assert len(data["station_impacts"]) == 22


def test_policy_brief_report_endpoint(client: TestClient) -> None:
    base_req = {
        "policy": {
            "traffic_reduction_pct": 25.0,
            "ev_adoption_pct": 40.0,
            "diesel_restriction_pct": 70.0,
            "building_efficiency_pct": 20.0,
            "solar_grid_shift_pct": 30.0,
            "urban_trees_thousands": 200.0,
        },
        "max_budget_inr_crore": 4500.0,
        "max_mobility_loss_pct": 20.0,
        "station_id": "DL_ANAND_VIHAR",
    }
    html_r = client.post("/reports/policy-brief", json={**base_req, "format": "html"})
    assert html_r.status_code == 200
    assert "text/html" in html_r.headers["content-type"]
    assert "attachment" in html_r.headers["content-disposition"]
    assert "@media print" in html_r.text

    md_r = client.post("/reports/policy-brief", json={**base_req, "format": "markdown"})
    assert md_r.status_code == 200
    assert "text/markdown" in md_r.headers["content-type"]
    assert "Public-Health" in md_r.text

    json_r = client.post("/reports/policy-brief", json={**base_req, "format": "json"})
    assert json_r.status_code == 200
    j_data = json_r.json()
    assert "health_equity_impact" in j_data
    assert "pareto_bundles" in j_data


def test_optimize_endpoint(client: TestClient) -> None:
    payload = {
        "max_budget_inr_crore": 4500.0,
        "max_mobility_loss_pct": 20.0,
        "pop_size": 50,
        "n_gen": 50,
    }
    resp = client.post("/optimize", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["pareto_count"] >= 5
    assert set(data["bundles"].keys()) == {"Low-Cost", "Balanced", "Max-Equity"}
    for bundle in data["bundles"].values():
        assert bundle["annual_cost_inr_crore"] <= 4500.0 + 1e-4
        assert bundle["mobility_loss_pct"] <= 20.0 + 1e-4


def test_grap_alerts_endpoint(client: TestClient) -> None:
    resp = client.get("/alerts/grap")
    assert resp.status_code == 200
    data = resp.json()
    assert data["current_grap_stage"] in {
        "Normal / Watch",
        "Stage I - Poor",
        "Stage II - Very Poor",
        "Stage III - Severe",
        "Stage IV - Severe+",
    }
    assert data["forecast_peak_grap_stage"] in {
        "Normal / Watch",
        "Stage I - Poor",
        "Stage II - Very Poor",
        "Stage III - Severe",
        "Stage IV - Severe+",
    }
    assert data["early_warning_count"] == len(data["alerts"])
    assert len(data["presets"]) == 4
    preset_labels = {p["label"] for p in data["presets"]}
    assert {"GRAP Stage II", "GRAP Stage III", "GRAP Stage IV", "Net-Zero 2035"}.issubset(preset_labels)


def test_chat_endpoint_grounded(client: TestClient) -> None:
    payload = {
        "message": "What GRAP stage alerts are active at Anand Vihar and what balanced policy bundle do you recommend within 4500 Cr?",
        "station_id": "DL_ANAND_VIHAR",
        "max_budget_inr_crore": 4500.0,
        "max_mobility_loss_pct": 20.0,
    }
    resp = client.post("/chat", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["reply"]) > 50
    assert "get_forecast" in data["tool_calls_used"]
    assert "get_explain" in data["tool_calls_used"]
    assert "get_grap_alerts" in data["tool_calls_used"]
    assert "optimize_policy_portfolios" in data["tool_calls_used"]
    assert "city_summary" in data["grounded_facts"]
    assert "grap_alerts" in data["grounded_facts"]


def test_chat_multi_turn_station_switch_and_trends(client: TestClient) -> None:
    resp = client.post(
        "/chat",
        json={
            "message": "What about Mundka and its 30-day trend correlations with BLH?",
            "station_id": "DL_ANAND_VIHAR",
            "history": [
                {"role": "user", "content": "Show GRAP alerts and health impact at Anand Vihar."},
                {"role": "assistant", "content": "Current GRAP stage reported."},
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["station_id"] == "DL_MUNDKA"
    assert "get_history_trends" in data["tool_calls_used"]
    assert "get_grap_alerts" in data["tool_calls_used"]
    assert data["grounded_facts"]["history_turns_used"] == 2
    assert "trends_summary" in data["grounded_facts"]


def test_counterfactual_episodes_and_replay_endpoints(client: TestClient) -> None:
    ep_resp = client.get("/counterfactual/episodes")
    assert ep_resp.status_code == 200
    episodes = ep_resp.json()["episodes"]
    assert len(episodes) >= 2
    ep = episodes[0]
    for key in ("episode_id", "title", "start_ts", "end_ts", "city_peak_pm25", "mean_wind_speed_10m", "mean_blh"):
        assert key in ep

    replay_resp = client.post(
        "/counterfactual/replay",
        json={
            "episode_start_ts": ep["start_ts"],
            "hours": 72,
            "station_id": "DL_ANAND_VIHAR",
            "policy": {
                "traffic_reduction_pct": 35.0,
                "ev_adoption_pct": 40.0,
                "diesel_restriction_pct": 80.0,
                "building_efficiency_pct": 25.0,
                "solar_grid_shift_pct": 30.0,
                "urban_trees_thousands": 150.0,
            },
        },
    )
    assert replay_resp.status_code == 200
    data = replay_resp.json()
    assert len(data["hourly_series"]) == 72
    assert len(data["frames"]) == 72
    assert len(data["frames"][0]["stations"]) == 22
    assert data["summary"]["counterfactual_peak_pm25"] < data["summary"]["observed_peak_pm25"]
    assert data["summary"]["avoided_severe_hours"] >= 0
    assert data["summary"]["cumulative_co2e_avoided_tonnes"] > 0


def test_history_trends_endpoint(client: TestClient) -> None:
    # City-wide daily across 90d, 30d, 7d
    for days in (90, 30, 7):
        resp = client.get(f"/history/trends?days={days}&granularity=daily")
        assert resp.status_code == 200
        data = resp.json()
        assert data["station_id"] is None
        assert data["granularity"] == "daily"
        assert len(data["series"]) >= days - 2
        assert len(data["diurnal_profile"]) == 24
        assert len(data["zone_breakdown"]) == 5
        assert len(data["aqi_distribution"]) == 6
        pct_sum = sum(r["pct"] for r in data["aqi_distribution"])
        assert abs(pct_sum - 100.0) <= 0.25
        for key in ("boundary_layer_height", "wind_speed_10m", "ventilation_index", "relative_humidity_2m"):
            assert -1.0 <= data["correlations"][key] <= 1.0

    # Station-specific hourly over 7d
    st_resp = client.get("/history/trends?station_id=DL_ANAND_VIHAR&days=7&granularity=hourly")
    assert st_resp.status_code == 200
    st_data = st_resp.json()
    assert st_data["station_id"] == "DL_ANAND_VIHAR"
    assert st_data["granularity"] == "hourly"
    assert len(st_data["series"]) >= 160
    assert len(st_data["diurnal_profile"]) == 24
    assert "city_mean_pm25" in st_data["series"][0]

    # Unknown station -> 404
    bad = client.get("/history/trends?station_id=DL_DOES_NOT_EXIST")
    assert bad.status_code == 404


def test_refresh_data_endpoint(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # Use existing processed tables as mock Open-Meteo payload so test is deterministic & fast
    import backend.app.services as svc_mod
    from ml.pipelines.fetch_delhi_data import AQ_VARS, WEATHER_VARS

    env_df = pd.read_parquet("data/processed/delhi_hourly_env.parquet")
    aq_cols = ["station_id", "timestamp"] + AQ_VARS
    w_cols = ["station_id", "timestamp"] + WEATHER_VARS

    monkeypatch.setattr(
        svc_mod,
        "fetch_open_meteo_series",
        lambda past_days=90, forecast_days=3: (env_df[aq_cols].copy(), env_df[w_cols].copy()),
    )
    monkeypatch.setattr(svc_mod, "fetch_openaq_snapshot", lambda api_key: None)

    resp = client.post("/refresh-data", json={"past_days": 90, "forecast_days": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "refreshed"
    assert data["stations_count"] == 22
    assert data["edges_count"] == 300
    assert data["total_rows"] == len(env_df)

    # Confirm vegetation & UHI columns are preserved across /refresh-data
    st_resp = client.get("/stations")
    assert st_resp.status_code == 200
    for s in st_resp.json()["stations"]:
        assert s["ndvi_score"] is not None
        assert s["green_cover_pct"] is not None
        assert s["surface_temp_c"] is not None
        assert s["uhi_intensity_c"] is not None
        assert s["heat_risk_tier"] in {"Cool", "Moderate", "Elevated", "Severe UHI"}
