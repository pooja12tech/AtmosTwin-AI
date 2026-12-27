"""LightGBM Quantile Forecaster (+24h, +48h, +72h) with CQR Conformal Calibration."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.models.conformal import CQRCalibrator
from ml.models.dataset import EMBARGO_HOURS, HORIZONS, AtmosDataBundle, build_tabular_horizon_frame


@dataclass
class HorizonLGBMModels:
    """Trained quantile models (q05, q50, q95) and CQR calibrator for one horizon."""

    horizon: int
    feature_names: list[str]
    model_q05: lgb.LGBMRegressor
    model_q50: lgb.LGBMRegressor
    model_q95: lgb.LGBMRegressor
    cqr: CQRCalibrator


def _fit_quantile_regressor(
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
        n_estimators=700,
        learning_rate=0.04,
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
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def train_lgbm_quantile_suite(
    bundle: AtmosDataBundle,
    horizons: tuple[int, ...] = HORIZONS,
    alpha_conf: float = 0.10,
    seed: int = 42,
) -> dict[int, HorizonLGBMModels]:
    """Train LightGBM quantile models (0.05, 0.50, 0.95) for each horizon and fit CQR.

    Early stopping uses the tail of `train_idx` (separated by an internal embargo)
    so `val_idx` remains strictly untouched for split conformal calibration.
    """
    train_idx = bundle.splits.train_idx
    val_idx = bundle.splits.val_idx

    n_es = max(72, int(len(train_idx) * 0.12))
    tr_sub_idx = train_idx[: -(n_es + EMBARGO_HOURS)]
    es_sub_idx = train_idx[-n_es:]

    suite: dict[int, HorizonLGBMModels] = {}

    for h in horizons:
        X_tr, y_tr, _ = build_tabular_horizon_frame(bundle, tr_sub_idx, h)
        X_es, y_es, _ = build_tabular_horizon_frame(bundle, es_sub_idx, h)
        X_cal, y_cal, _ = build_tabular_horizon_frame(bundle, val_idx, h)

        m05 = _fit_quantile_regressor(X_tr, y_tr, X_es, y_es, alpha=0.05, seed=seed)
        m50 = _fit_quantile_regressor(X_tr, y_tr, X_es, y_es, alpha=0.50, seed=seed)
        m95 = _fit_quantile_regressor(X_tr, y_tr, X_es, y_es, alpha=0.95, seed=seed)

        q05_cal = np.clip(m05.predict(X_cal), 0.0, None)
        q50_cal = np.clip(m50.predict(X_cal), 0.0, None)
        q95_cal = np.clip(m95.predict(X_cal), 0.0, None)
        # Enforce non-crossing quantiles
        q05_cal = np.minimum(q05_cal, q50_cal)
        q95_cal = np.maximum(q95_cal, q50_cal)

        cqr = CQRCalibrator.fit(y_cal=y_cal, q_low_cal=q05_cal, q_high_cal=q95_cal, alpha=alpha_conf)

        suite[h] = HorizonLGBMModels(
            horizon=h,
            feature_names=list(X_tr.columns),
            model_q05=m05,
            model_q50=m50,
            model_q95=m95,
            cqr=cqr,
        )

    return suite


def predict_lgbm_quantile(
    models: HorizonLGBMModels,
    X: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Predict median point estimate, raw quantiles, and calibrated 90% conformal bounds."""
    q05 = np.clip(models.model_q05.predict(X), 0.0, None).astype(np.float32)
    q50 = np.clip(models.model_q50.predict(X), 0.0, None).astype(np.float32)
    q95 = np.clip(models.model_q95.predict(X), 0.0, None).astype(np.float32)

    q05 = np.minimum(q05, q50)
    q95 = np.maximum(q95, q50)
    lower_90, upper_90 = models.cqr.predict_intervals(q05, q95)

    return {
        "y_pred": q50,
        "q05": q05,
        "q95": q95,
        "lower_90": lower_90,
        "upper_90": upper_90,
    }
