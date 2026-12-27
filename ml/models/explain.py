"""SHAP Explainability for AtmosTwin AI forecasting models.

Computes global driver importance across Delhi and local per-station SHAP
attributions for +24h, +48h, and +72h PM2.5 forecasts using TreeExplainer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from ml.models.dataset import HORIZONS, AtmosDataBundle, build_tabular_horizon_frame
from ml.models.lgbm_quantile import HorizonLGBMModels

FEATURE_LABELS: dict[str, str] = {
    "pm25_lag_0": "Current PM2.5 (t)",
    "pm25_lag_1": "PM2.5 (t-1h)",
    "pm25_lag_2": "PM2.5 (t-2h)",
    "pm25_lag_3": "PM2.5 (t-3h)",
    "pm25_lag_6": "PM2.5 (t-6h)",
    "pm25_lag_12": "PM2.5 (t-12h)",
    "pm25_lag_24": "PM2.5 (t-24h)",
    "pm25_lag_48": "PM2.5 (t-48h)",
    "pm25_lag_72": "PM2.5 (t-72h)",
    "pm25_roll24_mean": "24h Rolling Mean PM2.5",
    "pm25_roll24_std": "24h Rolling Std PM2.5",
    "pm25_roll24_max": "24h Rolling Peak PM2.5",
    "pm25_roll72_mean": "72h Rolling Mean PM2.5",
    "pm25_roll72_std": "72h Rolling Std PM2.5",
    "pm25_diff_1h": "1h PM2.5 Momentum",
    "pm25_diff_3h": "3h PM2.5 Momentum",
    "pm25_diff_24h": "24h PM2.5 Change",
    "upwind_pm25_t0": "Upwind Neighbor PM2.5 (t)",
    "upwind_pm25_diff_t0": "Upwind vs Local PM2.5 Gradient",
    "upwind_pm25_lag24": "Upwind Neighbor PM2.5 (t-24h)",
    "city_mean_pm25_t0": "Delhi City-Wide Mean PM2.5 (t)",
    "city_std_pm25_t0": "Delhi Spatial Spread PM2.5 (t)",
    "station_minus_city_t0": "Local Hotspot Excess vs City",
    "fut_boundary_layer_height": "Forecast Boundary Layer Height (m)",
    "fut_ventilation_index": "Forecast Ventilation Index",
    "fut_wind_speed_10m": "Forecast Wind Speed (10m)",
    "fut_wind_u": "Forecast Zonal Wind (u)",
    "fut_wind_v": "Forecast Meridional Wind (v)",
    "fut_relative_humidity_2m": "Forecast Relative Humidity (%)",
    "fut_temperature_2m": "Forecast Temperature (°C)",
    "fut_surface_pressure": "Forecast Surface Pressure (hPa)",
    "fut_precipitation": "Forecast Precipitation (mm)",
    "fut_upwind_ventilation": "Forecast Upwind Ventilation",
    "fut24_mean_wind_speed_10m": "24h Mean Forecast Wind Speed",
    "fut24_mean_boundary_layer_height": "24h Mean Forecast BLH (m)",
    "fut24_mean_ventilation_index": "24h Mean Forecast Ventilation",
    "fut24_mean_precipitation": "24h Mean Forecast Precipitation",
    "fut24_mean_relative_humidity_2m": "24h Mean Forecast Humidity (%)",
    "orig_boundary_layer_height": "Origin Boundary Layer Height (m)",
    "orig_ventilation_index": "Origin Ventilation Index",
    "orig_wind_speed_10m": "Origin Wind Speed (10m)",
    "orig_wind_u": "Origin Zonal Wind (u)",
    "orig_wind_v": "Origin Meridional Wind (v)",
    "orig_relative_humidity_2m": "Origin Relative Humidity (%)",
    "orig_temperature_2m": "Origin Temperature (°C)",
    "pm10_t0": "Origin PM10 (t)",
    "nitrogen_dioxide_t0": "Origin NO2 (t)",
    "sulphur_dioxide_t0": "Origin SO2 (t)",
    "carbon_monoxide_t0": "Origin CO (t)",
    "ozone_t0": "Origin O3 (t)",
    "ozone_lag24": "Origin O3 (t-24h)",
    "fut_hour_sin": "Diurnal Cycle (sin)",
    "fut_hour_cos": "Diurnal Cycle (cos)",
    "fut_dow_sin": "Weekly Cycle (sin)",
    "fut_dow_cos": "Weekly Cycle (cos)",
    "fut_is_weekend": "Weekend Flag",
    "traffic_intensity_index": "Local Traffic Intensity",
    "pop_density_per_km2": "Ward Population Density",
    "equity_weight": "Environmental Equity Weight",
}


def humanize_feature(name: str) -> str:
    """Return a clean human-readable label for a model feature."""
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


def compute_shap_report(
    suite: dict[int, HorizonLGBMModels],
    bundle: AtmosDataBundle,
    max_global_origins: int = 60,
) -> dict:
    """Compute global test-set SHAP rankings and latest-origin station waterfalls."""
    test_idx = bundle.splits.test_idx
    step = max(1, len(test_idx) // max_global_origins)
    sample_origins = test_idx[::step]
    latest_test_origin = np.array([test_idx[-1]], dtype=int)

    global_by_horizon: dict[str, list[dict]] = {}
    station_explanations: dict[str, dict[str, dict]] = {sid: {} for sid in bundle.station_ids}

    for h in HORIZONS:
        h_model = suite[h]
        explainer = shap.TreeExplainer(h_model.model_q50)

        X_sample, _, _ = build_tabular_horizon_frame(bundle, sample_origins, h)
        shap_vals = np.asarray(explainer.shap_values(X_sample))
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        order = np.argsort(mean_abs)[::-1][:15]

        global_by_horizon[f"+{h}h"] = [
            {
                "feature": h_model.feature_names[i],
                "label": humanize_feature(h_model.feature_names[i]),
                "mean_abs_shap": round(float(mean_abs[i]), 3),
            }
            for i in order
        ]

        # Local per-station waterfall for the latest test origin
        X_lat, y_lat, meta_lat = build_tabular_horizon_frame(bundle, latest_test_origin, h)
        lat_shap = np.asarray(explainer.shap_values(X_lat))
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        preds = np.clip(h_model.model_q50.predict(X_lat), 0.0, None)

        for row_i, sid in enumerate(meta_lat["station_id"].tolist()):
            row_shap = lat_shap[row_i]
            top_idx = np.argsort(np.abs(row_shap))[::-1][:10]
            drivers = [
                {
                    "feature": h_model.feature_names[j],
                    "label": humanize_feature(h_model.feature_names[j]),
                    "feature_value": round(float(X_lat.iloc[row_i, j]), 3),
                    "shap_value": round(float(row_shap[j]), 3),
                }
                for j in top_idx
            ]
            station_explanations[sid][f"+{h}h"] = {
                "origin_ts": str(meta_lat["origin_ts"].iloc[row_i]),
                "target_ts": str(meta_lat["target_ts"].iloc[row_i]),
                "base_value": round(base_val, 2),
                "predicted_pm25": round(float(preds[row_i]), 2),
                "actual_pm25": round(float(y_lat[row_i]), 2),
                "top_drivers": drivers,
            }

    return {
        "global_importance": global_by_horizon,
        "station_explanations": station_explanations,
    }
