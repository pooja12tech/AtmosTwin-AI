"""Conformal Prediction uncertainty calibration (Split Conformal & CQR).

Provides finite-sample distribution-free 90% prediction intervals:
- Split Conformal Prediction for point forecasters (Persistence, Wind-Aware ST-GNN)
- Conformalized Quantile Regression (CQR, Romano et al. 2019) for LightGBM Quantile
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SplitConformalCalibrator:
    """Horizon-specific Split Conformal Prediction interval calibrator."""

    alpha: float
    q_hat: float
    n_cal: int

    @classmethod
    def fit(cls, y_cal: np.ndarray, y_pred_cal: np.ndarray, alpha: float = 0.10) -> "SplitConformalCalibrator":
        scores = np.abs(y_cal - y_pred_cal).astype(np.float64)
        n = len(scores)
        level = min(max((1.0 - alpha) * (1.0 + 1.0 / n), 0.0), 1.0)
        q_hat = float(np.quantile(scores, level, method="higher"))
        return cls(alpha=alpha, q_hat=q_hat, n_cal=n)

    def predict_intervals(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lower = np.maximum(0.0, y_pred - self.q_hat)
        upper = y_pred + self.q_hat
        return lower.astype(np.float32), upper.astype(np.float32)


@dataclass
class LocallyAdaptiveSplitConformal:
    """Split Conformal with horizon-wise scale normalization by rolling/predicted magnitude."""

    alpha: float
    q_hat: float
    scale_floor: float
    n_cal: int

    @classmethod
    def fit(
        cls,
        y_cal: np.ndarray,
        y_pred_cal: np.ndarray,
        scale_cal: np.ndarray,
        alpha: float = 0.10,
        scale_floor: float = 20.0,
    ) -> "LocallyAdaptiveSplitConformal":
        denom = np.maximum(scale_cal, scale_floor)
        scores = (np.abs(y_cal - y_pred_cal) / denom).astype(np.float64)
        n = len(scores)
        level = min(max((1.0 - alpha) * (1.0 + 1.0 / n), 0.0), 1.0)
        q_hat = float(np.quantile(scores, level, method="higher"))
        return cls(alpha=alpha, q_hat=q_hat, scale_floor=scale_floor, n_cal=n)

    def predict_intervals(self, y_pred: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        half_width = self.q_hat * np.maximum(scale, self.scale_floor)
        lower = np.maximum(0.0, y_pred - half_width)
        upper = y_pred + half_width
        return lower.astype(np.float32), upper.astype(np.float32)


@dataclass
class CQRCalibrator:
    """Conformalized Quantile Regression (CQR) calibrator for [q_low, q_high]."""

    alpha: float
    tau: float
    n_cal: int

    @classmethod
    def fit(
        cls,
        y_cal: np.ndarray,
        q_low_cal: np.ndarray,
        q_high_cal: np.ndarray,
        alpha: float = 0.10,
    ) -> "CQRCalibrator":
        scores = np.maximum(q_low_cal - y_cal, y_cal - q_high_cal).astype(np.float64)
        n = len(scores)
        level = min(max((1.0 - alpha) * (1.0 + 1.0 / n), 0.0), 1.0)
        tau = float(np.quantile(scores, level, method="higher"))
        return cls(alpha=alpha, tau=tau, n_cal=n)

    def predict_intervals(
        self,
        q_low: np.ndarray,
        q_high: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        lower = np.maximum(0.0, q_low - self.tau)
        upper = np.maximum(lower, q_high + self.tau)
        return lower.astype(np.float32), upper.astype(np.float32)


def compute_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Compute empirical coverage %, mean prediction interval width, and Winkler score."""
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower
    penalty_low = np.where(y_true < lower, (2.0 / alpha) * (lower - y_true), 0.0)
    penalty_high = np.where(y_true > upper, (2.0 / alpha) * (y_true - upper), 0.0)
    winkler = width + penalty_low + penalty_high
    return {
        "coverage_pct": float(np.mean(covered) * 100.0),
        "mpiw": float(np.mean(width)),
        "winkler_score": float(np.mean(winkler)),
    }


def apply_causal_aci_calibration(
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    cal_residuals: np.ndarray,
    horizon_hours: int,
    n_stations: int = 22,
    alpha: float = 0.10,
    gamma: float = 0.005,
    window_origins: int = 960,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal Rolling Split Conformal + Adaptive Conformal Inference (Gibbs & Candes 2021).

    Strictly causal: at test origin `t`, only residuals from targets observed at or
    before `t` (i.e. origins `<= t - horizon_hours`) are added to the rolling window
    and used to update the adaptive miscoverage rate `alpha_t`. Zero test leakage.
    """
    t_total = len(y_true_test) // n_stations
    y_mat = y_true_test.reshape(t_total, n_stations).astype(np.float64)
    p_mat = y_pred_test.reshape(t_total, n_stations).astype(np.float64)
    err_mat = np.abs(y_mat - p_mat)

    cal_err = np.asarray(cal_residuals, dtype=np.float64).reshape(-1)
    max_buf = window_origins * n_stations
    if len(cal_err) > max_buf:
        cal_err = cal_err[-max_buf:]

    buf = list(cal_err)
    alpha_t = alpha
    lo_mat = np.empty_like(p_mat)
    hi_mat = np.empty_like(p_mat)

    for t in range(t_total):
        # Strictly reveal residuals only after their target timestamp (t_obs = t - h) has passed
        reveal_idx = t - horizon_hours
        if reveal_idx >= 0:
            obs_errs = err_mat[reveal_idx]
            prev_lo = lo_mat[reveal_idx]
            prev_hi = hi_mat[reveal_idx]
            miss_rate = float(np.mean((y_mat[reveal_idx] < prev_lo) | (y_mat[reveal_idx] > prev_hi)))
            alpha_t = float(np.clip(alpha_t + gamma * (alpha - miss_rate), 0.01, 0.35))
            buf.extend(obs_errs.tolist())
            if len(buf) > max_buf:
                buf = buf[-max_buf:]

        level = float(np.clip((1.0 - alpha_t) * (1.0 + 1.0 / max(len(buf), 1)), 0.05, 0.999))
        q_t = float(np.quantile(buf, level, method="higher"))
        lo_mat[t] = np.maximum(0.0, p_mat[t] - q_t)
        hi_mat[t] = p_mat[t] + q_t

    return lo_mat.reshape(-1).astype(np.float32), hi_mat.reshape(-1).astype(np.float32)
