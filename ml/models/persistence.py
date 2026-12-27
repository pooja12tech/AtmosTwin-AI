"""Persistence baseline forecaster for +24h, +48h, and +72h PM2.5 horizons."""

from __future__ import annotations

import numpy as np

from ml.models.dataset import AtmosDataBundle


def predict_persistence(
    bundle: AtmosDataBundle,
    origin_indices: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict y(t + horizon) = pm2_5(t) for each origin and station.

    Because horizons are multiples of 24h (24, 48, 72), pm2_5(t) serves as both
    current-value persistence and same-hour-of-day diurnal persistence.
    """
    y_pred = bundle.pm25_grid[origin_indices].reshape(-1).astype(np.float32)
    y_true = bundle.pm25_grid[origin_indices + horizon].reshape(-1).astype(np.float32)
    return y_true, y_pred
