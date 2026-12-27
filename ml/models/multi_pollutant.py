"""Multi-Pollutant Forecasting Suite & Authentic Indian CPCB Composite AQI (Module 2).

Trains LightGBM Quantile (q10, q50, q90) + Split Conformal Prediction models
at +24h, +48h, and +72h for:
  - pm10
  - nitrogen_dioxide (NO2)
  - ozone (O3)
  - sulphur_dioxide (SO2)

using the exact strict chronological train/calibration/test split with 72-hour
embargo gaps from `ml/models/dataset.py`. Primary `pm2_5` continues to use the
LightGBM Quantile + CQR / Wind-Aware ST-GNN ensemble.

Also provides `compute_cpcb_composite_aqi` implementing the official multi-pollutant
Indian CPCB National AQI max-sub-index formula across PM2.5, PM10, NO2, SO2, and O3.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from ml.models.conformal import SplitConformalCalibrator, compute_interval_metrics
from ml.models.dataset import (
    CALENDAR_COLS,
    EMBARGO_HOURS,
    HORIZONS,
    MET_COLS,
    POLLUTANT_COLS,
    STATIC_COLS,
    AtmosDataBundle,
    load_data_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"

MULTI_POLLUTANT_MODEL_PATH = ARTIFACTS_DIR / "multi_pollutant_suite.pkl"
MULTI_POLLUTANT_BENCH_PATH = DOCS_DIR / "multi_pollutant_benchmarks.json"

TARGET_POLLUTANTS: tuple[str, ...] = ("pm10", "nitrogen_dioxide", "ozone", "sulphur_dioxide")

POLLUTANT_DISPLAY_LABELS: dict[str, str] = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "nitrogen_dioxide": "NO₂",
    "ozone": "O₃",
    "sulphur_dioxide": "SO₂",
    "cpcb_aqi": "CPCB AQI",
}

# Official Indian National AQI (CPCB) breakpoints in ug/m3: (bp_lo, bp_hi, i_lo, i_hi)
CPCB_BREAKPOINTS: dict[str, list[tuple[float, float, float, float]]] = {
    "pm2_5": [
        (0.0, 30.0, 0.0, 50.0),
        (30.0, 60.0, 51.0, 100.0),
        (60.0, 90.0, 101.0, 200.0),
        (90.0, 120.0, 201.0, 300.0),
        (120.0, 250.0, 301.0, 400.0),
        (250.0, 500.0, 401.0, 500.0),
    ],
    "pm10": [
        (0.0, 50.0, 0.0, 50.0),
        (50.0, 100.0, 51.0, 100.0),
        (100.0, 250.0, 101.0, 200.0),
        (250.0, 350.0, 201.0, 300.0),
        (350.0, 430.0, 301.0, 400.0),
        (430.0, 600.0, 401.0, 500.0),
    ],
    "nitrogen_dioxide": [
        (0.0, 40.0, 0.0, 50.0),
        (40.0, 80.0, 51.0, 100.0),
        (80.0, 180.0, 101.0, 200.0),
        (180.0, 280.0, 201.0, 300.0),
        (280.0, 400.0, 301.0, 400.0),
        (400.0, 600.0, 401.0, 500.0),
    ],
    "sulphur_dioxide": [
        (0.0, 40.0, 0.0, 50.0),
        (40.0, 80.0, 51.0, 100.0),
        (80.0, 380.0, 101.0, 200.0),
        (380.0, 800.0, 201.0, 300.0),
        (800.0, 1600.0, 301.0, 400.0),
        (1600.0, 2400.0, 401.0, 500.0),
    ],
    "ozone": [
        (0.0, 50.0, 0.0, 50.0),
        (50.0, 100.0, 51.0, 100.0),
        (100.0, 168.0, 101.0, 200.0),
        (168.0, 208.0, 201.0, 300.0),
        (208.0, 748.0, 301.0, 400.0),
        (748.0, 1000.0, 401.0, 500.0),
    ],
}


def compute_cpcb_subindex(pollutant: str, value: float) -> float:
    """Compute Indian CPCB sub-index [0, 500] for a single pollutant concentration (ug/m3)."""
    bps = CPCB_BREAKPOINTS.get(pollutant)
    if not bps:
        raise ValueError(f"Unsupported CPCB pollutant: {pollutant}")
    c = float(max(0.0, value))
    if c >= bps[-1][1]:
        return 500.0
    for bp_lo, bp_hi, i_lo, i_hi in bps:
        if bp_lo <= c <= bp_hi:
            return round(((i_hi - i_lo) / (bp_hi - bp_lo)) * (c - bp_lo) + i_lo, 1)
    return 0.0


def cpcb_category(aqi_value: float) -> str:
    """Map numeric CPCB AQI [0, 500] to official Indian AQI health category."""
    v = float(aqi_value)
    if v <= 50.0:
        return "Good"
    if v <= 100.0:
        return "Satisfactory"
    if v <= 200.0:
        return "Moderate"
    if v <= 300.0:
        return "Poor"
    if v <= 400.0:
        return "Very Poor"
    return "Severe"


def compute_cpcb_composite_aqi(concentrations: dict[str, float]) -> dict[str, Any]:
    """Compute multi-pollutant Indian CPCB National AQI as max sub-index across criteria pollutants."""
    sub_indices: dict[str, float] = {}
    for pol in ("pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "ozone"):
        if pol in concentrations and concentrations[pol] is not None:
            sub_indices[pol] = compute_cpcb_subindex(pol, float(concentrations[pol]))
    if not sub_indices:
        return {
            "aqi": 0.0,
            "dominant_pollutant": "pm2_5",
            "category": "Good",
            "sub_indices": {},
        }
    dom_pol = max(sub_indices, key=lambda k: sub_indices[k])
    aqi_val = round(float(sub_indices[dom_pol]), 1)
    return {
        "aqi": aqi_val,
        "dominant_pollutant": dom_pol,
        "category": cpcb_category(aqi_val),
        "sub_indices": sub_indices,
    }


@dataclass
class PollutantHorizonModels:
    """Trained LightGBM quantile (q10, q50, q90) + Split Conformal calibrator."""

    pollutant: str
    horizon: int
    feature_names: list[str]
    model_q10: lgb.LGBMRegressor
    model_q50: lgb.LGBMRegressor
    model_q90: lgb.LGBMRegressor
    conformal: SplitConformalCalibrator


def build_pollutant_horizon_frame(
    bundle: AtmosDataBundle,
    origin_indices: np.ndarray,
    horizon: int,
    target_pollutant: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build strictly causal tabular feature frame for any pollutant in POLLUTANT_COLS."""
    if target_pollutant not in POLLUTANT_COLS:
        raise ValueError(f"Unknown pollutant '{target_pollutant}'. Expected one of {POLLUTANT_COLS}.")
    p_idx = POLLUTANT_COLS.index(target_pollutant)
    n_orig = len(origin_indices)
    n_stations = len(bundle.station_ids)
    t_orig = origin_indices
    t_targ = origin_indices + horizon

    poll = bundle.pollutant_grid  # (T, N, P)
    target_grid = poll[:, :, p_idx]  # (T, N)
    met = bundle.met_grid
    cal = bundle.cal_grid
    adj_ns = bundle.wind_adj_no_self

    upwind_t0 = np.einsum("tij,tj->ti", adj_ns[t_orig], target_grid[t_orig])
    upwind_lag24 = np.einsum("tij,tj->ti", adj_ns[t_orig - 24], target_grid[t_orig - 24])
    city_mean_t0 = np.repeat(target_grid[t_orig].mean(axis=1, keepdims=True), n_stations, axis=1)
    city_std_t0 = np.repeat(target_grid[t_orig].std(axis=1, keepdims=True), n_stations, axis=1)

    win24 = np.stack([target_grid[t_orig - k] for k in range(24)], axis=1)
    win72 = np.stack([target_grid[t_orig - k] for k in range(72)], axis=1)

    features: dict[str, np.ndarray] = {}
    for lag in (0, 1, 2, 3, 6, 12, 24, 48, 72):
        features[f"tgt_lag_{lag}"] = target_grid[t_orig - lag].reshape(-1)

    features["tgt_roll24_mean"] = win24.mean(axis=1).reshape(-1)
    features["tgt_roll24_std"] = win24.std(axis=1).reshape(-1)
    features["tgt_roll24_max"] = win24.max(axis=1).reshape(-1)
    features["tgt_roll72_mean"] = win72.mean(axis=1).reshape(-1)
    features["tgt_roll72_std"] = win72.std(axis=1).reshape(-1)
    features["tgt_diff_1h"] = (target_grid[t_orig] - target_grid[t_orig - 1]).reshape(-1)
    features["tgt_diff_3h"] = (target_grid[t_orig] - target_grid[t_orig - 3]).reshape(-1)
    features["tgt_diff_24h"] = (target_grid[t_orig] - target_grid[t_orig - 24]).reshape(-1)

    for idx, col in enumerate(POLLUTANT_COLS):
        if idx == p_idx:
            continue
        features[f"{col}_t0"] = poll[t_orig, :, idx].reshape(-1)
        features[f"{col}_lag24"] = poll[t_orig - 24, :, idx].reshape(-1)

    features["upwind_tgt_t0"] = upwind_t0.reshape(-1)
    features["upwind_tgt_diff_t0"] = (upwind_t0 - target_grid[t_orig]).reshape(-1)
    features["upwind_tgt_lag24"] = upwind_lag24.reshape(-1)
    features["city_mean_tgt_t0"] = city_mean_t0.reshape(-1)
    features["city_std_tgt_t0"] = city_std_t0.reshape(-1)
    features["station_minus_city_t0"] = (target_grid[t_orig] - city_mean_t0).reshape(-1)

    for idx, col in enumerate(MET_COLS):
        features[f"orig_{col}"] = met[t_orig, :, idx].reshape(-1)
        features[f"fut_{col}"] = met[t_targ, :, idx].reshape(-1)

    met_lead24 = np.stack([met[t_targ - k] for k in range(24)], axis=1).mean(axis=1)
    for col_name in ("wind_speed_10m", "boundary_layer_height", "ventilation_index", "precipitation", "relative_humidity_2m"):
        m_idx = MET_COLS.index(col_name)
        features[f"fut24_mean_{col_name}"] = met_lead24[:, :, m_idx].reshape(-1)

    vent_idx = MET_COLS.index("ventilation_index")
    features["fut_upwind_ventilation"] = np.einsum("tij,tj->ti", adj_ns[t_targ], met[t_targ, :, vent_idx]).reshape(-1)

    for idx, col in enumerate(CALENDAR_COLS):
        features[f"fut_{col}"] = cal[t_targ, :, idx].reshape(-1)

    for idx, col in enumerate(STATIC_COLS):
        features[col] = np.repeat(bundle.static_feats[None, :, idx], n_orig, axis=0).reshape(-1)

    zone_map = {"background": 0, "residential": 1, "commercial": 2, "industrial": 3, "traffic_hub": 4}
    zone_codes = bundle.stations_df["zone_type"].map(zone_map).fillna(1).to_numpy(dtype=np.float32)
    features["zone_type_code"] = np.repeat(zone_codes[None, :], n_orig, axis=0).reshape(-1)

    X = pd.DataFrame(features)
    y = target_grid[t_targ].reshape(-1).astype(np.float32)
    return X, y


def _fit_quantile_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_es: pd.DataFrame,
    y_es: np.ndarray,
    alpha: float,
    seed: int = 42,
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=360,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_X=X_es,
        eval_y=y_es,
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    return model


def predict_pollutant_horizon(models: PollutantHorizonModels, X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict q10, q50 (point), q90, and Split Conformal 90% prediction intervals.

    Models predict residual delta (y_{t+h} - y_t) for regime-shift invariance across
    seasonal pollution drops (e.g. post-monsoon PM10 spike to winter levels).
    """
    anchor = X["tgt_lag_0"].to_numpy(dtype=np.float32)
    q10 = np.clip(anchor + models.model_q10.predict(X), 0.0, None).astype(np.float32)
    q50 = np.clip(anchor + models.model_q50.predict(X), 0.0, None).astype(np.float32)
    q90 = np.clip(anchor + models.model_q90.predict(X), 0.0, None).astype(np.float32)
    q10 = np.minimum(q10, q50)
    q90 = np.maximum(q90, q50)
    lower_90, upper_90 = models.conformal.predict_intervals(q50)
    return {
        "y_pred": q50,
        "q10": q10,
        "q90": q90,
        "lower_90": lower_90,
        "upper_90": upper_90,
    }


def train_and_evaluate(seed: int = 42) -> tuple[dict[str, dict[int, PollutantHorizonModels]], dict[str, Any]]:
    """Train & benchmark multi-pollutant LightGBM Quantile + Split Conformal suite."""
    bundle = load_data_bundle()
    train_idx = bundle.splits.train_idx
    val_idx = bundle.splits.val_idx
    test_idx = bundle.splits.test_idx

    n_es = max(72, int(len(train_idx) * 0.12))
    tr_sub_idx = train_idx[: -(n_es + EMBARGO_HOURS)]
    es_sub_idx = train_idx[-n_es:]

    suite: dict[str, dict[int, PollutantHorizonModels]] = {}
    bench_rows: list[dict[str, Any]] = []

    for pol in TARGET_POLLUTANTS:
        suite[pol] = {}
        print(f"[train] Pollutant: {pol} ({POLLUTANT_DISPLAY_LABELS[pol]})")
        for h in HORIZONS:
            X_tr, y_tr = build_pollutant_horizon_frame(bundle, tr_sub_idx, h, pol)
            X_es, y_es = build_pollutant_horizon_frame(bundle, es_sub_idx, h, pol)
            X_cal, y_cal = build_pollutant_horizon_frame(bundle, val_idx, h, pol)
            X_test, y_test = build_pollutant_horizon_frame(bundle, test_idx, h, pol)

            d_tr = y_tr - X_tr["tgt_lag_0"].to_numpy(dtype=np.float32)
            d_es = y_es - X_es["tgt_lag_0"].to_numpy(dtype=np.float32)

            m10 = _fit_quantile_lgbm(X_tr, d_tr, X_es, d_es, alpha=0.10, seed=seed)
            m50 = _fit_quantile_lgbm(X_tr, d_tr, X_es, d_es, alpha=0.50, seed=seed)
            m90 = _fit_quantile_lgbm(X_tr, d_tr, X_es, d_es, alpha=0.90, seed=seed)

            pred_cal = np.clip(X_cal["tgt_lag_0"].to_numpy(dtype=np.float32) + m50.predict(X_cal), 0.0, None)
            conf = SplitConformalCalibrator.fit(y_cal=y_cal, y_pred_cal=pred_cal, alpha=0.10)

            hm = PollutantHorizonModels(
                pollutant=pol,
                horizon=h,
                feature_names=list(X_tr.columns),
                model_q10=m10,
                model_q50=m50,
                model_q90=m90,
                conformal=conf,
            )
            suite[pol][h] = hm

            test_preds = predict_pollutant_horizon(hm, X_test)
            rmse = float(root_mean_squared_error(y_test, test_preds["y_pred"]))
            mae = float(mean_absolute_error(y_test, test_preds["y_pred"]))
            r2 = float(r2_score(y_test, test_preds["y_pred"]))
            iv = compute_interval_metrics(y_test, test_preds["lower_90"], test_preds["upper_90"], alpha=0.10)

            row = {
                "pollutant": pol,
                "label": POLLUTANT_DISPLAY_LABELS[pol],
                "horizon": f"+{h}h",
                "rmse": round(rmse, 3),
                "mae": round(mae, 3),
                "r2": round(r2, 4),
                "coverage_pct": round(iv["coverage_pct"], 2),
                "mpiw": round(iv["mpiw"], 2),
                "winkler_score": round(iv["winkler_score"], 2),
                "q_hat": round(conf.q_hat, 3),
            }
            bench_rows.append(row)
            print(
                f"        +{h}h -> RMSE={rmse:.2f} | MAE={mae:.2f} | R2={r2:.3f} | "
                f"90% Cov={iv['coverage_pct']:.1f}% | MPIW={iv['mpiw']:.2f}"
            )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model": "LightGBM Quantile (q10/q50/q90) + Split Conformal (90% Target Coverage)",
        "embargo_hours": EMBARGO_HOURS,
        "splits": {
            "train_origins": int(len(train_idx)),
            "calibration_origins": int(len(val_idx)),
            "test_origins": int(len(test_idx)),
            "train_range": f"{bundle.timestamps[train_idx[0]]} -> {bundle.timestamps[train_idx[-1]]}",
            "test_range": f"{bundle.timestamps[test_idx[0]]} -> {bundle.timestamps[test_idx[-1]]}",
        },
        "results": bench_rows,
    }
    return suite, summary


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure pickle stores canonical module path even when invoked via `python -m`
    if __name__ == "__main__":
        import ml.models.multi_pollutant as mp_mod

        suite, summary = mp_mod.train_and_evaluate(seed=42)
    else:
        suite, summary = train_and_evaluate(seed=42)
    with open(MULTI_POLLUTANT_MODEL_PATH, "wb") as f:
        pickle.dump(suite, f)
    MULTI_POLLUTANT_BENCH_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved multi-pollutant models to {MULTI_POLLUTANT_MODEL_PATH}")
    print(f"Saved held-out benchmarks to {MULTI_POLLUTANT_BENCH_PATH}")


if __name__ == "__main__":
    main()
