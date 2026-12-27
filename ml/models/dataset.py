"""Shared dataset loading, strict chronological splitting, and wind-graph builders.

Ensures zero temporal leakage via explicit 72-hour embargo gaps between Train,
Validation/Calibration, and Test splits over historical observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

HORIZONS: tuple[int, ...] = (24, 48, 72)
LOOKBACK_HOURS: int = 72
EMBARGO_HOURS: int = 72

POLLUTANT_COLS: tuple[str, ...] = (
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
)

MET_COLS: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_u",
    "wind_v",
    "boundary_layer_height",
    "ventilation_index",
)

CALENDAR_COLS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
)

STATIC_COLS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "pop_density_per_km2",
    "traffic_intensity_index",
    "equity_weight",
)


@dataclass
class TimeSplits:
    """Origin timestamp indices (into the historical time axis) for each split."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    timestamps: pd.DatetimeIndex


@dataclass
class AtmosDataBundle:
    """Aligned station/time tensors and metadata for tabular and GNN models."""

    env_df: pd.DataFrame
    hist_df: pd.DataFrame
    stations_df: pd.DataFrame
    edges_df: pd.DataFrame
    station_ids: list[str]
    timestamps: pd.DatetimeIndex  # Historical timestamps (T_hist,)
    all_timestamps: pd.DatetimeIndex  # Historical + forecast horizon (T_all,)
    pm25_grid: np.ndarray  # (T_all, N)
    pollutant_grid: np.ndarray  # (T_all, N, P)
    met_grid: np.ndarray  # (T_all, N, M)
    cal_grid: np.ndarray  # (T_all, N, C)
    static_feats: np.ndarray  # (N, S)
    wind_adj: np.ndarray  # (T_all, N, N) normalized incoming wind-directed weights (self+neighbors)
    wind_adj_no_self: np.ndarray  # (T_all, N, N) row-normalized incoming weights (neighbors only)
    splits: TimeSplits


def load_raw_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed hourly env, stations, and static spatial graph edges."""
    env_df = pd.read_parquet(PROCESSED_DIR / "delhi_hourly_env.parquet")
    stations_df = pd.read_parquet(PROCESSED_DIR / "delhi_stations.parquet")
    edges_df = pd.read_parquet(PROCESSED_DIR / "delhi_graph_edges.parquet")
    env_df["timestamp"] = pd.to_datetime(env_df["timestamp"])
    return env_df, stations_df, edges_df


def build_dynamic_wind_adjacency(
    station_ids: list[str],
    edges_df: pd.DataFrame,
    wind_dir_grid: np.ndarray,
    wind_speed_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized dynamic wind-directed adjacency matrices A[t, target, source].

    Matches the physical advection formula from `build_spatial_graph.py`:
      wind_toward = (wind_direction_10m + 180) % 360
      alignment = max(0, cos(bearing - wind_toward))
      advection = 0.25 + 0.75 * alignment * tanh(wind_speed / 8.0)
      weight = spatial_decay * advection
    """
    t_len, n_nodes = wind_dir_grid.shape
    idx_map = {sid: i for i, sid in enumerate(station_ids)}

    src_idx = edges_df["source_id"].map(idx_map).to_numpy(dtype=int)
    tgt_idx = edges_df["target_id"].map(idx_map).to_numpy(dtype=int)
    bearing = edges_df["bearing_deg"].to_numpy(dtype=np.float32)
    spatial_decay = edges_df["spatial_decay"].to_numpy(dtype=np.float32)

    # (T, E)
    src_dir = wind_dir_grid[:, src_idx].astype(np.float32)
    src_spd = wind_speed_grid[:, src_idx].astype(np.float32)
    wind_toward = (src_dir + 180.0) % 360.0
    angle_diff = np.deg2rad(bearing[None, :] - wind_toward)
    alignment = np.maximum(0.0, np.cos(angle_diff))
    advection = 0.25 + 0.75 * alignment * np.tanh(src_spd / 8.0)
    edge_weights = spatial_decay[None, :] * advection

    adj_no_self = np.zeros((t_len, n_nodes, n_nodes), dtype=np.float32)
    adj_no_self[:, tgt_idx, src_idx] = edge_weights

    # Row-normalize incoming neighbor weights per target station j
    row_sums = adj_no_self.sum(axis=2, keepdims=True)
    adj_no_self_norm = np.divide(
        adj_no_self,
        np.maximum(row_sums, 1e-6),
        out=np.zeros_like(adj_no_self),
        where=row_sums > 1e-6,
    )

    # With self-loops (weight = 1.0) for GNN message passing
    adj_with_self = adj_no_self.copy()
    eye = np.eye(n_nodes, dtype=np.float32)[None, :, :]
    adj_with_self = adj_with_self + eye
    row_sums_self = adj_with_self.sum(axis=2, keepdims=True)
    adj_with_self_norm = adj_with_self / np.maximum(row_sums_self, 1e-6)

    return adj_with_self_norm, adj_no_self_norm


def make_time_splits(
    hist_timestamps: pd.DatetimeIndex,
    lookback_hours: int = LOOKBACK_HOURS,
    max_horizon: int = max(HORIZONS),
    embargo_hours: int = EMBARGO_HOURS,
    train_frac: float = 0.72,
    val_frac: float = 0.14,
) -> TimeSplits:
    """Create strict chronological origin splits with embargo gaps to prevent leakage."""
    t_hist = len(hist_timestamps)
    first_origin = lookback_hours
    last_origin = t_hist - 1 - max_horizon
    total_valid = last_origin - first_origin + 1
    if total_valid < 200:
        raise ValueError(f"Insufficient historical timestamps ({t_hist}) for lookback+horizon.")

    usable_after_embargo = total_valid - 2 * embargo_hours
    n_train = int(round(usable_after_embargo * train_frac))
    n_val = int(round(usable_after_embargo * val_frac))
    n_test = usable_after_embargo - n_train - n_val

    train_start = first_origin
    train_end = train_start + n_train  # exclusive
    val_start = train_end + embargo_hours
    val_end = val_start + n_val
    test_start = val_end + embargo_hours
    test_end = test_start + n_test

    return TimeSplits(
        train_idx=np.arange(train_start, train_end, dtype=int),
        val_idx=np.arange(val_start, val_end, dtype=int),
        test_idx=np.arange(test_start, test_end, dtype=int),
        timestamps=hist_timestamps,
    )


def load_data_bundle() -> AtmosDataBundle:
    """Load and align all Delhi station/time grids and dynamic wind graphs."""
    env_df, stations_df, edges_df = load_raw_tables()
    stations_df = stations_df.sort_values("station_id").reset_index(drop=True)
    station_ids = stations_df["station_id"].tolist()

    # Ensure deterministic sort order
    env_df = env_df.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
    all_timestamps = pd.DatetimeIndex(sorted(env_df["timestamp"].unique()))
    hist_df = env_df[env_df["is_forecast_horizon"] == 0].copy()
    hist_timestamps = pd.DatetimeIndex(sorted(hist_df["timestamp"].unique()))

    def _pivot_cols(cols: tuple[str, ...]) -> np.ndarray:
        arrays = []
        for col in cols:
            piv = env_df.pivot(index="timestamp", columns="station_id", values=col)
            piv = piv.reindex(index=all_timestamps, columns=station_ids)
            arrays.append(piv.to_numpy(dtype=np.float32))
        return np.stack(arrays, axis=-1)

    pollutant_grid = _pivot_cols(POLLUTANT_COLS)
    pm25_grid = pollutant_grid[:, :, 0]
    met_grid = _pivot_cols(MET_COLS)
    cal_grid = _pivot_cols(CALENDAR_COLS)

    wind_dir_piv = (
        env_df.pivot(index="timestamp", columns="station_id", values="wind_direction_10m")
        .reindex(index=all_timestamps, columns=station_ids)
        .to_numpy(dtype=np.float32)
    )
    wind_spd_piv = (
        env_df.pivot(index="timestamp", columns="station_id", values="wind_speed_10m")
        .reindex(index=all_timestamps, columns=station_ids)
        .to_numpy(dtype=np.float32)
    )

    wind_adj, wind_adj_no_self = build_dynamic_wind_adjacency(
        station_ids=station_ids,
        edges_df=edges_df,
        wind_dir_grid=wind_dir_piv,
        wind_speed_grid=wind_spd_piv,
    )

    static_feats = stations_df[list(STATIC_COLS)].to_numpy(dtype=np.float32)
    splits = make_time_splits(hist_timestamps)

    return AtmosDataBundle(
        env_df=env_df,
        hist_df=hist_df,
        stations_df=stations_df,
        edges_df=edges_df,
        station_ids=station_ids,
        timestamps=hist_timestamps,
        all_timestamps=all_timestamps,
        pm25_grid=pm25_grid,
        pollutant_grid=pollutant_grid,
        met_grid=met_grid,
        cal_grid=cal_grid,
        static_feats=static_feats,
        wind_adj=wind_adj,
        wind_adj_no_self=wind_adj_no_self,
        splits=splits,
    )


def build_tabular_horizon_frame(
    bundle: AtmosDataBundle,
    origin_indices: np.ndarray,
    horizon: int,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Build leakage-free tabular features for a given set of origin indices and horizon h.

    Returns:
        X: Feature DataFrame of shape (len(origin_indices) * N, F)
        y: Target PM2.5 array at t + horizon of shape (len(origin_indices) * N,)
        meta: Metadata DataFrame with ['origin_idx', 'origin_ts', 'target_ts', 'station_id']
    """
    n_orig = len(origin_indices)
    n_stations = len(bundle.station_ids)
    t_orig = origin_indices
    t_targ = origin_indices + horizon

    # Grids: pollutant_grid (T, N, P), met_grid (T, N, M), cal_grid (T, N, C)
    pm25 = bundle.pm25_grid  # (T, N)
    poll = bundle.pollutant_grid  # (T, N, P)
    met = bundle.met_grid  # (T, N, M)
    cal = bundle.cal_grid  # (T, N, C)

    # Upwind weighted PM2.5 at origin t and t-24 (no future pollutant!)
    adj_ns = bundle.wind_adj_no_self  # (T, N, N)
    upwind_pm25_t0 = np.einsum("tij,tj->ti", adj_ns[t_orig], pm25[t_orig])
    upwind_pm25_lag24 = np.einsum("tij,tj->ti", adj_ns[t_orig - 24], pm25[t_orig - 24])
    city_mean_t0 = np.repeat(pm25[t_orig].mean(axis=1, keepdims=True), n_stations, axis=1)
    city_std_t0 = np.repeat(pm25[t_orig].std(axis=1, keepdims=True), n_stations, axis=1)

    # Rolling origin-window PM2.5 statistics (causal: <= t_orig)
    pm25_win24 = np.stack([pm25[t_orig - k] for k in range(24)], axis=1)  # (T_o, 24, N)
    pm25_win72 = np.stack([pm25[t_orig - k] for k in range(72)], axis=1)  # (T_o, 72, N)

    features: dict[str, np.ndarray] = {}

    # Origin pollutant lags (strictly <= t_orig)
    for lag in (0, 1, 2, 3, 6, 12, 24, 48, 72):
        features[f"pm25_lag_{lag}"] = pm25[t_orig - lag].reshape(-1)

    features["pm25_roll24_mean"] = pm25_win24.mean(axis=1).reshape(-1)
    features["pm25_roll24_std"] = pm25_win24.std(axis=1).reshape(-1)
    features["pm25_roll24_max"] = pm25_win24.max(axis=1).reshape(-1)
    features["pm25_roll72_mean"] = pm25_win72.mean(axis=1).reshape(-1)
    features["pm25_roll72_std"] = pm25_win72.std(axis=1).reshape(-1)
    features["pm25_diff_1h"] = (pm25[t_orig] - pm25[t_orig - 1]).reshape(-1)
    features["pm25_diff_3h"] = (pm25[t_orig] - pm25[t_orig - 3]).reshape(-1)
    features["pm25_diff_24h"] = (pm25[t_orig] - pm25[t_orig - 24]).reshape(-1)

    # Co-pollutants at origin t
    for idx, col in enumerate(POLLUTANT_COLS[1:], start=1):
        features[f"{col}_t0"] = poll[t_orig, :, idx].reshape(-1)
        features[f"{col}_lag24"] = poll[t_orig - 24, :, idx].reshape(-1)

    # Spatial / wind-advected origin features
    features["upwind_pm25_t0"] = upwind_pm25_t0.reshape(-1)
    features["upwind_pm25_diff_t0"] = (upwind_pm25_t0 - pm25[t_orig]).reshape(-1)
    features["upwind_pm25_lag24"] = upwind_pm25_lag24.reshape(-1)
    features["city_mean_pm25_t0"] = city_mean_t0.reshape(-1)
    features["city_std_pm25_t0"] = city_std_t0.reshape(-1)
    features["station_minus_city_t0"] = (pm25[t_orig] - city_mean_t0).reshape(-1)

    # Origin meteorology & target-time NWP meteorology
    for idx, col in enumerate(MET_COLS):
        features[f"orig_{col}"] = met[t_orig, :, idx].reshape(-1)
        features[f"fut_{col}"] = met[t_targ, :, idx].reshape(-1)

    # Future 24h mean meteorology leading up to target_ts (captures stagnation/flushing over last 24h before t+h)
    met_lead24 = np.stack([met[t_targ - k] for k in range(24)], axis=1).mean(axis=1)  # (T_o, N, M)
    for col_name in ("wind_speed_10m", "boundary_layer_height", "ventilation_index", "precipitation", "relative_humidity_2m"):
        m_idx = MET_COLS.index(col_name)
        features[f"fut24_mean_{col_name}"] = met_lead24[:, :, m_idx].reshape(-1)

    # Wind-advected incoming ventilation at target time
    vent_idx = MET_COLS.index("ventilation_index")
    upwind_vent_fut = np.einsum("tij,tj->ti", adj_ns[t_targ], met[t_targ, :, vent_idx])
    features["fut_upwind_ventilation"] = upwind_vent_fut.reshape(-1)

    # Target-time calendar features
    for idx, col in enumerate(CALENDAR_COLS):
        features[f"fut_{col}"] = cal[t_targ, :, idx].reshape(-1)

    # Static station features
    for idx, col in enumerate(STATIC_COLS):
        vals = np.repeat(bundle.static_feats[None, :, idx], n_orig, axis=0)
        features[col] = vals.reshape(-1)

    # Station zone_type ordinal for tree splits (avoid raw station_idx memorization)
    zone_map = {"background": 0, "residential": 1, "commercial": 2, "industrial": 3, "traffic_hub": 4}
    zone_codes = bundle.stations_df["zone_type"].map(zone_map).fillna(1).to_numpy(dtype=np.float32)
    features["zone_type_code"] = np.repeat(zone_codes[None, :], n_orig, axis=0).reshape(-1)

    X = pd.DataFrame(features)
    y = pm25[t_targ].reshape(-1).astype(np.float32)

    orig_rep = np.repeat(origin_indices, n_stations)
    orig_ts_rep = np.repeat(bundle.all_timestamps[t_orig].to_numpy(), n_stations)
    targ_ts_rep = np.repeat(bundle.all_timestamps[t_targ].to_numpy(), n_stations)
    st_rep = np.tile(np.array(bundle.station_ids), n_orig)
    meta = pd.DataFrame(
        {
            "origin_idx": orig_rep,
            "origin_ts": orig_ts_rep,
            "target_ts": targ_ts_rep,
            "station_id": st_rep,
        }
    )
    return X, y, meta
