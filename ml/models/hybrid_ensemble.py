"""Hybrid Stacked Ensemble (LightGBM Quantile + Wind-Aware ST-GNN).

Learns optimal convex per-horizon blend weights (w_lgbm, w_gnn) strictly on
the validation/calibration split (minimizing validation RMSE, zero test
leakage) and wraps the blended point forecast with Split Conformal calibration.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from ml.models.conformal import SplitConformalCalibrator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HYBRID_ARTIFACT_PATH = PROJECT_ROOT / "ml" / "artifacts" / "hybrid_ensemble.pkl"


@dataclass
class HybridHorizonConfig:
    """Learned blend weights and Split Conformal calibrator for one horizon."""

    horizon: int
    w_lgbm: float
    w_gnn: float
    conformal: SplitConformalCalibrator


def fit_hybrid_weights(
    y_cal: np.ndarray,
    lgbm_cal: np.ndarray,
    gnn_cal: np.ndarray,
    horizon: int,
    alpha_conf: float = 0.10,
) -> HybridHorizonConfig:
    """Find optimal w_lgbm in [0, 1] minimizing RMSE on validation/calibration split."""
    y = np.asarray(y_cal, dtype=np.float64)
    p_lg = np.asarray(lgbm_cal, dtype=np.float64)
    p_gn = np.asarray(gnn_cal, dtype=np.float64)

    def _mse(w_lg: float) -> float:
        blend = w_lg * p_lg + (1.0 - w_lg) * p_gn
        return float(np.mean((y - blend) ** 2))

    res = minimize_scalar(_mse, bounds=(0.0, 1.0), method="bounded")
    w_lgbm = float(np.clip(res.x, 0.0, 1.0))
    w_gnn = 1.0 - w_lgbm

    blend_cal = np.clip(w_lgbm * p_lg + w_gnn * p_gn, 0.0, None)
    conf = SplitConformalCalibrator.fit(y_cal=y, y_pred_cal=blend_cal, alpha=alpha_conf)
    return HybridHorizonConfig(
        horizon=horizon,
        w_lgbm=round(w_lgbm, 4),
        w_gnn=round(w_gnn, 4),
        conformal=conf,
    )


def save_hybrid_artifact(configs: dict[int, HybridHorizonConfig], path: Path = HYBRID_ARTIFACT_PATH) -> None:
    """Persist hybrid ensemble weights as plain dicts for safe cross-entrypoint unpickling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[int, dict[str, Any]] = {}
    for h, cfg in configs.items():
        payload[int(h)] = {
            "horizon": int(cfg.horizon),
            "w_lgbm": float(cfg.w_lgbm),
            "w_gnn": float(cfg.w_gnn),
            "q_hat": float(cfg.conformal.q_hat),
            "alpha": float(cfg.conformal.alpha),
            "n_cal": int(cfg.conformal.n_cal),
        }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_hybrid_artifact(path: Path = HYBRID_ARTIFACT_PATH) -> dict[int, HybridHorizonConfig] | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        raw = pickle.load(f)
    out: dict[int, HybridHorizonConfig] = {}
    for h, d in raw.items():
        if isinstance(d, HybridHorizonConfig):
            out[int(h)] = d
        else:
            out[int(h)] = HybridHorizonConfig(
                horizon=int(d["horizon"]),
                w_lgbm=float(d["w_lgbm"]),
                w_gnn=float(d["w_gnn"]),
                conformal=SplitConformalCalibrator(
                    alpha=float(d["alpha"]),
                    q_hat=float(d["q_hat"]),
                    n_cal=int(d["n_cal"]),
                ),
            )
    return out
