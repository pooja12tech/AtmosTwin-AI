"""Counterfactual "Time-Travel" Historical Smog Replay Engine (Innovation 4).

1. Automatically detects notable 72-hour historical Delhi NCT episodes from
   `delhi_hourly_env.parquet` (`is_forecast_horizon = 0`):
     - Peak Severe Smog Episode (highest city-mean 72h rolling PM2.5)
     - Moderate Buildup Episode (distinct non-overlapping ~60th-75th percentile buildup)
     - Latest Observed 72h Window (most recent historical observations)
2. Replays any 72h historical window hour-by-hour using the ACTUAL historical
   meteorology (wind_u, wind_v, wind_speed_10m, wind_direction_10m, BLH,
   ventilation index) and dynamic wind-directed spatial graph edges at hour `t`.
3. Computes Observed PM2.5 vs. Counterfactual Twin PM2.5 under a chosen
   `PolicyPortfolio` with multi-hour atmospheric residence/accumulation smoothing
   (`tau` governed by hourly ventilation index), upwind advection spillover, and
   regional NCR background floor preservation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.optimization.carbon_inventory import compute_sectoral_co2e
from ml.optimization.what_if_simulator import (
    POLICY_BOUNDS,
    PolicyPortfolio,
    ZONE_IND_PM_SHARE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ENV_PATH = PROCESSED_DIR / "delhi_hourly_env.parquet"
STATIONS_PATH = PROCESSED_DIR / "delhi_stations.parquet"
EDGES_PATH = PROCESSED_DIR / "delhi_graph_edges.parquet"


def _load_replay_tables(
    env_df: pd.DataFrame | None = None,
    stations_df: pd.DataFrame | None = None,
    edges_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    e_df = env_df.copy() if env_df is not None else pd.read_parquet(ENV_PATH)
    e_df["timestamp"] = pd.to_datetime(e_df["timestamp"])
    s_df = (stations_df.copy() if stations_df is not None else pd.read_parquet(STATIONS_PATH))
    s_df = s_df.sort_values("station_id").reset_index(drop=True)
    g_df = edges_df.copy() if edges_df is not None else pd.read_parquet(EDGES_PATH)
    return e_df, s_df, g_df


def _episode_summary(
    episode_id: str,
    title: str,
    tag: str,
    win_df: pd.DataFrame,
    station_name_map: dict[str, str],
) -> dict[str, Any]:
    start_ts = win_df["timestamp"].min()
    end_ts = win_df["timestamp"].max()
    city_hourly = win_df.groupby("timestamp")["pm2_5"].mean()
    peak_idx = win_df["pm2_5"].idxmax()
    peak_row = win_df.loc[peak_idx]
    severe_hours = int((city_hourly > 250.0).sum())
    poor_hours = int((city_hourly > 120.0).sum())
    return {
        "episode_id": episode_id,
        "title": title,
        "tag": tag,
        "start_ts": str(start_ts),
        "end_ts": str(end_ts),
        "hours": int(win_df["timestamp"].nunique()),
        "city_mean_pm25": round(float(win_df["pm2_5"].mean()), 2),
        "city_peak_pm25": round(float(city_hourly.max()), 2),
        "peak_station_id": str(peak_row["station_id"]),
        "peak_station_name": station_name_map.get(str(peak_row["station_id"]), str(peak_row["station_id"])),
        "peak_station_pm25": round(float(peak_row["pm2_5"]), 2),
        "mean_wind_speed_10m": round(float(win_df["wind_speed_10m"].mean()), 2),
        "mean_blh": round(float(win_df["boundary_layer_height"].mean()), 1),
        "severe_hours": severe_hours,
        "poor_or_worse_hours": poor_hours,
    }


def detect_historical_episodes(
    hours: int = 72,
    env_df: pd.DataFrame | None = None,
    stations_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Detect notable non-overlapping 72h historical Delhi smog episodes."""
    e_df, s_df, _ = _load_replay_tables(env_df=env_df, stations_df=stations_df)
    hist = e_df[e_df["is_forecast_horizon"] == 0].copy()
    if hist.empty:
        return []

    st_name_map = dict(zip(s_df["station_id"], s_df["name"]))
    city_series = hist.groupby("timestamp")["pm2_5"].mean().sort_index()
    timestamps = city_series.index
    if len(timestamps) < hours:
        return [_episode_summary("latest_window", "Latest Observed Window", "Latest", hist, st_name_map)]

    roll = city_series.rolling(window=hours, min_periods=hours).mean().dropna()

    # 1. Peak Severe Smog Episode
    sev_end = roll.idxmax()
    sev_end_pos = int(timestamps.get_loc(sev_end))
    sev_start = timestamps[sev_end_pos - hours + 1]
    sev_win = hist[(hist["timestamp"] >= sev_start) & (hist["timestamp"] <= sev_end)]
    episodes = [
        _episode_summary(
            "peak_smog",
            "Peak Severe Smog Episode",
            "Severe Peak",
            sev_win,
            st_name_map,
        )
    ]

    # 2. Latest Observed 72h Window
    lat_end = timestamps[-1]
    lat_start = timestamps[-hours]
    lat_win = hist[(hist["timestamp"] >= lat_start) & (hist["timestamp"] <= lat_end)]

    # 3. Moderate Buildup Episode (non-overlapping with severe & latest, closest to ~60th percentile)
    def _non_overlapping(end_ts: pd.Timestamp, ref_start: pd.Timestamp, ref_end: pd.Timestamp) -> bool:
        e_pos = int(timestamps.get_loc(end_ts))
        s_ts = timestamps[e_pos - hours + 1]
        return (end_ts < ref_start) or (s_ts > ref_end)

    candidates = [
        ts for ts in roll.index
        if _non_overlapping(ts, sev_start, sev_end) and _non_overlapping(ts, lat_start, lat_end)
    ]
    if candidates:
        cand_vals = roll.loc[candidates]
        target_val = float(np.percentile(cand_vals.to_numpy(dtype=float), 60))
        mod_end = (cand_vals - target_val).abs().idxmin()
        mod_end_pos = int(timestamps.get_loc(mod_end))
        mod_start = timestamps[mod_end_pos - hours + 1]
        mod_win = hist[(hist["timestamp"] >= mod_start) & (hist["timestamp"] <= mod_end)]
        episodes.append(
            _episode_summary(
                "moderate_buildup",
                "Moderate Pollution Buildup",
                "Buildup",
                mod_win,
                st_name_map,
            )
        )

    # Secondary peak if latest overlaps peak_smog heavily
    if _non_overlapping(lat_end, sev_start, sev_end) or len(episodes) < 3:
        episodes.append(
            _episode_summary(
                "latest_window",
                "Latest Observed 72h Window",
                "Latest",
                lat_win,
                st_name_map,
            )
        )

    return episodes


def _build_hourly_wind_matrix(
    station_ids: list[str],
    edges_df: pd.DataFrame,
    wind_dir_arr: np.ndarray,
    wind_spd_arr: np.ndarray,
) -> np.ndarray:
    """Build row-normalized incoming upwind matrix W (N, N) for a single historical hour."""
    n = len(station_ids)
    w_mat = np.zeros((n, n), dtype=float)
    if edges_df.empty:
        np.fill_diagonal(w_mat, 1.0)
        return w_mat

    idx_map = {sid: i for i, sid in enumerate(station_ids)}
    src_idx = edges_df["source_id"].map(idx_map).to_numpy(dtype=int)
    tgt_idx = edges_df["target_id"].map(idx_map).to_numpy(dtype=int)
    bearing = edges_df["bearing_deg"].to_numpy(dtype=float)
    decay = edges_df["spatial_decay"].to_numpy(dtype=float)

    src_wind_from = wind_dir_arr[src_idx]
    src_wind_speed = wind_spd_arr[src_idx]
    wind_toward = (src_wind_from + 180.0) % 360.0
    align = np.maximum(0.0, np.cos(np.deg2rad(bearing - wind_toward)))
    advection = 0.25 + 0.75 * align * np.tanh(src_wind_speed / 8.0)
    weights = decay * advection

    w_mat[tgt_idx, src_idx] = weights
    row_sums = w_mat.sum(axis=1, keepdims=True)
    w_mat = np.divide(w_mat, np.maximum(row_sums, 1e-6), out=np.zeros_like(w_mat), where=row_sums > 1e-6)
    return w_mat


def run_counterfactual_replay(
    episode_start_ts: str,
    hours: int = 72,
    policy: PolicyPortfolio | None = None,
    station_id: str = "DL_ANAND_VIHAR",
    env_df: pd.DataFrame | None = None,
    stations_df: pd.DataFrame | None = None,
    edges_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Replay a historical episode comparing Observed vs. Counterfactual Twin PM2.5."""
    e_df, s_df, g_df = _load_replay_tables(env_df=env_df, stations_df=stations_df, edges_df=edges_df)
    hist = e_df[e_df["is_forecast_horizon"] == 0].copy()
    station_ids = s_df["station_id"].tolist()
    if station_id not in station_ids:
        station_id = station_ids[0]
    sel_idx = station_ids.index(station_id)
    n_stations = len(station_ids)

    all_ts = sorted(hist["timestamp"].unique())
    target_start = pd.to_datetime(episode_start_ts)
    # Match exact or nearest available historical timestamp
    start_pos = int(np.argmin([abs((pd.Timestamp(t) - target_start).total_seconds()) for t in all_ts]))
    end_pos = min(len(all_ts), start_pos + max(1, int(hours)))
    win_ts = all_ts[start_pos:end_pos]
    win_df = hist[hist["timestamp"].isin(win_ts)].sort_values(["timestamp", "station_id"])
    t_len = len(win_ts)

    pol = (policy or PolicyPortfolio()).clipped()
    t_frac = float(np.clip(pol.traffic_reduction_pct, *POLICY_BOUNDS["traffic_reduction_pct"])) / 100.0
    ev_frac = float(np.clip(pol.ev_adoption_pct, *POLICY_BOUNDS["ev_adoption_pct"])) / 100.0
    d_frac = float(np.clip(pol.diesel_restriction_pct, *POLICY_BOUNDS["diesel_restriction_pct"])) / 100.0
    b_frac = float(np.clip(pol.building_efficiency_pct, *POLICY_BOUNDS["building_efficiency_pct"])) / 100.0
    s_frac = float(np.clip(pol.solar_grid_shift_pct, *POLICY_BOUNDS["solar_grid_shift_pct"])) / 100.0
    tr_frac = float(np.clip(pol.urban_trees_thousands, *POLICY_BOUNDS["urban_trees_thousands"])) / 500.0

    is_zero_policy = (t_frac + ev_frac + d_frac + b_frac + s_frac + tr_frac) <= 1e-12

    # Local source shares matching what_if_simulator.py
    traffic_idx = s_df["traffic_intensity_index"].to_numpy(dtype=float)
    transport_share = 0.18 + 0.16 * traffic_idx
    ind_dg_share = s_df["zone_type"].map(ZONE_IND_PM_SHARE).fillna(0.15).to_numpy(dtype=float)
    raw_equity = s_df["equity_weight"].to_numpy(dtype=float)
    eq_weights = raw_equity / max(float(raw_equity.sum()), 1e-6)

    tr_cut = 1.0 - (1.0 - 0.85 * t_frac) * (1.0 - 0.52 * ev_frac) * (1.0 - 0.38 * d_frac)
    ind_cut = 1.0 - (1.0 - 0.55 * d_frac) * max(0.0, 1.0 - 0.22 * b_frac - 0.12 * s_frac)
    local_rel_cut = tr_cut * transport_share + ind_cut * ind_dg_share
    tree_cut = np.minimum(0.055, 0.045 * tr_frac * (0.60 + 0.40 * raw_equity))

    # Avoided CO2e across the episode duration
    base_co2, _ = compute_sectoral_co2e(s_df)
    sim_co2, _ = compute_sectoral_co2e(
        s_df,
        traffic_reduction_pct=pol.traffic_reduction_pct,
        ev_adoption_pct=pol.ev_adoption_pct,
        diesel_restriction_pct=pol.diesel_restriction_pct,
        building_efficiency_pct=pol.building_efficiency_pct,
        solar_grid_shift_pct=pol.solar_grid_shift_pct,
        urban_trees_thousands=pol.urban_trees_thousands,
    )
    co2_avoided_t_per_hr = max(0.0, (base_co2.net_total_tonnes_day - sim_co2.net_total_tonnes_day) / 24.0)

    # Pivoted (T, N) historical grids
    def _mat(col: str) -> np.ndarray:
        return (
            win_df.pivot(index="timestamp", columns="station_id", values=col)
            .reindex(index=win_ts, columns=station_ids)
            .to_numpy(dtype=float)
        )

    obs_pm = _mat("pm2_5")
    wind_spd = _mat("wind_speed_10m")
    wind_dir = _mat("wind_direction_10m")
    blh = _mat("boundary_layer_height")
    vent = _mat("ventilation_index")

    # Multi-hour atmospheric residence/accumulation smoothing of fractional reduction
    # Higher ventilation -> faster flushing (shorter tau); stagnant winter air -> slower accumulation (longer tau)
    prev_eff_cut = np.zeros(n_stations, dtype=float)
    cf_pm = np.empty_like(obs_pm)
    hourly_series: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []

    for h_i in range(t_len):
        ts_val = pd.Timestamp(win_ts[h_i])
        obs_row = obs_pm[h_i]
        w_mat = _build_hourly_wind_matrix(station_ids, g_df, wind_dir[h_i], wind_spd[h_i])

        if is_zero_policy:
            cf_row = obs_row.copy()
        else:
            upwind_cut = w_mat @ local_rel_cut
            inst_cut = 0.78 * local_rel_cut + 0.22 * upwind_cut
            # Residence time tau in [2.5h, 9.0h] driven inversely by ventilation index
            mean_vent = float(np.nanmean(vent[h_i]))
            tau_h = float(np.clip(8.5 - (mean_vent / 1200.0), 2.5, 9.0))
            alpha_t = 1.0 - float(np.exp(-1.0 / tau_h))
            # Stagnation slightly amplifies local emission abatement benefit (bounded)
            stagnation_boost = float(np.clip(1.0 + 0.18 * (1.0 - np.tanh(mean_vent / 2500.0)), 0.95, 1.18))
            eff_cut = prev_eff_cut + alpha_t * (inst_cut - prev_eff_cut)
            prev_eff_cut = eff_cut

            total_frac_cut = np.clip(1.0 - (1.0 - eff_cut * stagnation_boost) * (1.0 - tree_cut), 0.0, 0.58)
            # Preserve realistic NCR regional background floor (>= 40% of observed)
            cf_row = np.maximum(0.40 * obs_row, obs_row * (1.0 - total_frac_cut))
            cf_row = np.clip(cf_row, 0.0, obs_row)

        cf_pm[h_i] = cf_row
        city_obs = float(np.mean(obs_row))
        city_cf = float(np.mean(cf_row))
        st_obs = float(obs_row[sel_idx])
        st_cf = float(cf_row[sel_idx])

        hourly_series.append(
            {
                "hour_index": h_i,
                "label": f"+{h_i}h",
                "timestamp": str(ts_val),
                "city_observed_pm25": round(city_obs, 2),
                "city_counterfactual_pm25": round(city_cf, 2),
                "city_delta_pm25": round(city_cf - city_obs, 2),
                "station_observed_pm25": round(st_obs, 2),
                "station_counterfactual_pm25": round(st_cf, 2),
                "station_delta_pm25": round(st_cf - st_obs, 2),
                "wind_speed_10m": round(float(np.mean(wind_spd[h_i])), 2),
                "wind_direction_10m": round(float(np.mean(wind_dir[h_i])), 0),
                "boundary_layer_height": round(float(np.mean(blh[h_i])), 1),
                "ventilation_index": round(float(np.mean(vent[h_i])), 1),
            }
        )

        # Compact 22-station frame for Deck.gl map playback
        frames.append(
            {
                "hour_index": h_i,
                "timestamp": str(ts_val),
                "wind_speed_10m": round(float(np.mean(wind_spd[h_i])), 2),
                "boundary_layer_height": round(float(np.mean(blh[h_i])), 1),
                "stations": [
                    {
                        "station_id": station_ids[j],
                        "observed_pm25": round(float(obs_row[j]), 2),
                        "counterfactual_pm25": round(float(cf_row[j]), 2),
                        "pm25_delta": round(float(cf_row[j] - obs_row[j]), 2),
                        "wind_speed_10m": round(float(wind_spd[h_i, j]), 2),
                        "wind_direction_10m": int(round(float(wind_dir[h_i, j]))),
                    }
                    for j in range(n_stations)
                ],
            }
        )

    city_obs_arr = obs_pm.mean(axis=1)
    city_cf_arr = cf_pm.mean(axis=1)
    eq_obs_mean = float((obs_pm @ eq_weights).mean())
    eq_cf_mean = float((cf_pm @ eq_weights).mean())
    eq_red_pct = ((eq_obs_mean - eq_cf_mean) / max(eq_obs_mean, 1e-6)) * 100.0

    obs_severe_hrs = int(np.sum(city_obs_arr > 250.0))
    cf_severe_hrs = int(np.sum(city_cf_arr > 250.0))
    obs_poor_hrs = int(np.sum(city_obs_arr > 120.0))
    cf_poor_hrs = int(np.sum(city_cf_arr > 120.0))

    # Also compute station-level avoided severe hours if higher than city-wide
    st_avoided_sev = max(0, int(np.sum(obs_pm[:, sel_idx] > 250.0) - np.sum(cf_pm[:, sel_idx] > 250.0)))
    avoided_sev = max(0, obs_severe_hrs - cf_severe_hrs)
    avoided_poor = max(0, obs_poor_hrs - cf_poor_hrs)

    return {
        "episode_start_ts": str(win_ts[0]),
        "episode_end_ts": str(win_ts[-1]),
        "hours": t_len,
        "station_id": station_id,
        "station_name": str(s_df.loc[sel_idx, "name"]),
        "policy": pol.to_dict(),
        "summary": {
            "observed_peak_pm25": round(float(city_obs_arr.max()), 2),
            "counterfactual_peak_pm25": round(float(city_cf_arr.max()), 2),
            "peak_reduction_pm25": round(float(city_obs_arr.max() - city_cf_arr.max()), 2),
            "station_observed_peak_pm25": round(float(obs_pm[:, sel_idx].max()), 2),
            "station_counterfactual_peak_pm25": round(float(cf_pm[:, sel_idx].max()), 2),
            "observed_mean_pm25": round(float(city_obs_arr.mean()), 2),
            "counterfactual_mean_pm25": round(float(city_cf_arr.mean()), 2),
            "avoided_severe_hours": avoided_sev,
            "station_avoided_severe_hours": st_avoided_sev,
            "avoided_poor_hours": avoided_poor,
            "equity_exposure_reduction_pct": round(max(0.0, eq_red_pct), 2),
            "cumulative_co2e_avoided_tonnes": round(co2_avoided_t_per_hr * t_len, 2),
        },
        "hourly_series": hourly_series,
        "frames": frames,
    }
