"""Service layer for AtmosTwin AI FastAPI backend.

Loads DuckDB/Parquet state, Phase 2 LightGBM Quantile + Wind-Aware ST-GNN + SHAP
artifacts, Phase 3 What-If/NSGA-II optimizer, and provides tool-grounded AI chat.
"""

from __future__ import annotations

import json
import os
import pickle
import threading
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np
import pandas as pd
import shap
import torch
from dotenv import load_dotenv

from ml.models.dataset import (
    CALENDAR_COLS,
    HORIZONS,
    MET_COLS,
    POLLUTANT_COLS,
    STATIC_COLS,
    AtmosDataBundle,
    build_dynamic_wind_adjacency,
    build_tabular_horizon_frame,
    make_time_splits,
)
from ml.models.explain import humanize_feature
from ml.models.hybrid_ensemble import load_hybrid_artifact
from ml.models.lgbm_quantile import predict_lgbm_quantile
from ml.models.multi_pollutant import (
    MULTI_POLLUTANT_BENCH_PATH,
    MULTI_POLLUTANT_MODEL_PATH,
    POLLUTANT_DISPLAY_LABELS,
    TARGET_POLLUTANTS,
    build_pollutant_horizon_frame,
    compute_cpcb_composite_aqi,
    compute_cpcb_subindex,
    cpcb_category,
    predict_pollutant_horizon,
)
from ml.models.stgnn import DECODER_HORIZONS, STGNNArtifacts, WindAwareSTGNN, predict_stgnn_for_origins
from ml.optimization.carbon_inventory import compute_sectoral_co2e
from ml.optimization.counterfactual_replay import detect_historical_episodes, run_counterfactual_replay
from ml.optimization.grap_alerts import classify_grap_stage, evaluate_grap_alerts
from ml.optimization.policy_optimizer import optimize_policy_portfolios
from ml.optimization.report_generator import build_policy_brief_payload, render_policy_brief
from ml.optimization.what_if_simulator import PolicyPortfolio, SimulationContext, load_simulation_context, simulate_what_if
from ml.pipelines.build_spatial_graph import (
    build_static_edges,
    compute_equity_weights,
    compute_latest_wind_edges,
    fetch_osm_sensitive_pois,
    haversine_matrix,
)
from ml.pipelines.build_vegetation_layer import GEOJSON_OUT_PATH as VEGETATION_GEOJSON_PATH, preserve_vegetation_columns
from ml.pipelines.build_city_geometry import (
    BOUNDARY_OUT_PATH,
    BUILDINGS_OUT_PATH,
    ROADS_OUT_PATH,
)
from ml.pipelines.build_uhi_layer import UHI_GRID_OUT_PATH, preserve_uhi_columns
from ml.pipelines.delhi_stations import get_stations_records
from ml.pipelines.openaq_blend import apply_openaq_blend_if_configured, load_openaq_blend_summary
from ml.pipelines.fetch_delhi_data import (
    clean_and_engineer,
    compute_indian_aqi_pm25,
    fetch_open_meteo_series,
    fetch_openaq_snapshot,
    persist_outputs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"
DUCKDB_PATH = PROCESSED_DIR / "atmostwin.duckdb"


def _extend_bundle_for_72h(bundle: AtmosDataBundle, origin_idx: int) -> AtmosDataBundle:
    """Pad meteorology/calendar/wind grids with 24h diurnal persistence if < 72h ahead exist."""
    needed_len = origin_idx + 73
    curr_len = len(bundle.all_timestamps)
    if curr_len >= needed_len:
        return bundle

    extra = needed_len - curr_len
    n_stations = len(bundle.station_ids)
    last_ts = bundle.all_timestamps[-1]
    extra_ts = pd.DatetimeIndex([last_ts + pd.Timedelta(hours=k) for k in range(1, extra + 1)])
    all_ts = bundle.all_timestamps.append(extra_ts)

    pm25_pad = np.empty((extra, n_stations), dtype=np.float32)
    poll_pad = np.empty((extra, n_stations, bundle.pollutant_grid.shape[-1]), dtype=np.float32)
    met_pad = np.empty((extra, n_stations, bundle.met_grid.shape[-1]), dtype=np.float32)
    cal_pad = np.empty((extra, n_stations, bundle.cal_grid.shape[-1]), dtype=np.float32)
    adj_pad = np.empty((extra, n_stations, n_stations), dtype=np.float32)
    adj_ns_pad = np.empty((extra, n_stations, n_stations), dtype=np.float32)

    pm25_full = np.concatenate([bundle.pm25_grid, pm25_pad], axis=0)
    poll_full = np.concatenate([bundle.pollutant_grid, poll_pad], axis=0)
    met_full = np.concatenate([bundle.met_grid, met_pad], axis=0)
    cal_full = np.concatenate([bundle.cal_grid, cal_pad], axis=0)
    adj_full = np.concatenate([bundle.wind_adj, adj_pad], axis=0)
    adj_ns_full = np.concatenate([bundle.wind_adj_no_self, adj_ns_pad], axis=0)

    for k in range(extra):
        t_dst = curr_len + k
        t_src = max(0, t_dst - 24)
        pm25_full[t_dst] = pm25_full[t_src]
        poll_full[t_dst] = poll_full[t_src]
        met_full[t_dst] = met_full[t_src]
        adj_full[t_dst] = adj_full[t_src]
        adj_ns_full[t_dst] = adj_ns_full[t_src]

        ts_k = extra_ts[k]
        hr = ts_k.hour
        dow = ts_k.day_of_week
        cal_vec = np.array(
            [
                np.sin(2.0 * np.pi * hr / 24.0),
                np.cos(2.0 * np.pi * hr / 24.0),
                np.sin(2.0 * np.pi * dow / 7.0),
                np.cos(2.0 * np.pi * dow / 7.0),
                float(dow >= 5),
            ],
            dtype=np.float32,
        )
        cal_full[t_dst] = np.repeat(cal_vec[None, :], n_stations, axis=0)

    return AtmosDataBundle(
        env_df=bundle.env_df,
        hist_df=bundle.hist_df,
        stations_df=bundle.stations_df,
        edges_df=bundle.edges_df,
        station_ids=bundle.station_ids,
        timestamps=bundle.timestamps,
        all_timestamps=all_ts,
        pm25_grid=pm25_full,
        pollutant_grid=poll_full,
        met_grid=met_full,
        cal_grid=cal_full,
        static_feats=bundle.static_feats,
        wind_adj=adj_full,
        wind_adj_no_self=adj_ns_full,
        splits=bundle.splits,
    )


class AtmosTwinService:
    """Thread-safe service managing data, ML models, optimization, and grounded chat."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        load_dotenv(PROJECT_ROOT / ".env")
        self.reload()

    def reload(self) -> None:
        """Load DuckDB/Parquet tables, Phase 2 artifacts, and Phase 3 simulation context."""
        with self._lock:
            con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
            try:
                self.stations_df = con.execute("SELECT * FROM stations ORDER BY station_id").df()
                self.env_df = con.execute("SELECT * FROM hourly_env ORDER BY timestamp, station_id").df()
                self.edges_df = con.execute("SELECT * FROM graph_edges").df()
                self.latest_wind_edges_df = con.execute("SELECT * FROM latest_wind_edges").df()
                meta_rows = con.execute("SELECT * FROM ingestion_metadata").fetchall()
                self.duckdb_rows = int(con.execute("SELECT COUNT(*) FROM hourly_env").fetchone()[0])
            finally:
                con.close()

            self.env_df["timestamp"] = pd.to_datetime(self.env_df["timestamp"])
            self.latest_wind_edges_df["timestamp"] = pd.to_datetime(self.latest_wind_edges_df["timestamp"])
            self.ingestion_updated_utc = str(meta_rows[0][0]) if meta_rows else ""

            self.station_ids = self.stations_df["station_id"].tolist()
            self.station_lookup = self.stations_df.set_index("station_id").to_dict(orient="index")

            hist_df = self.env_df[self.env_df["is_forecast_horizon"] == 0].copy()
            hist_ts = pd.DatetimeIndex(sorted(hist_df["timestamp"].unique()))
            all_ts = pd.DatetimeIndex(sorted(self.env_df["timestamp"].unique()))
            self.latest_observed_ts = hist_ts[-1]

            def _pivot(cols: tuple[str, ...]) -> np.ndarray:
                arrs = []
                for c in cols:
                    p = self.env_df.pivot(index="timestamp", columns="station_id", values=c)
                    p = p.reindex(index=all_ts, columns=self.station_ids)
                    arrs.append(p.to_numpy(dtype=np.float32))
                return np.stack(arrs, axis=-1)

            pollutant_grid = _pivot(POLLUTANT_COLS)
            met_grid = _pivot(MET_COLS)
            cal_grid = _pivot(CALENDAR_COLS)
            wind_dir = (
                self.env_df.pivot(index="timestamp", columns="station_id", values="wind_direction_10m")
                .reindex(index=all_ts, columns=self.station_ids)
                .to_numpy(dtype=np.float32)
            )
            wind_spd = (
                self.env_df.pivot(index="timestamp", columns="station_id", values="wind_speed_10m")
                .reindex(index=all_ts, columns=self.station_ids)
                .to_numpy(dtype=np.float32)
            )
            wind_adj, wind_adj_no_self = build_dynamic_wind_adjacency(
                self.station_ids, self.edges_df, wind_dir, wind_spd
            )
            static_feats = self.stations_df[list(STATIC_COLS)].to_numpy(dtype=np.float32)
            splits = make_time_splits(hist_ts)

            base_bundle = AtmosDataBundle(
                env_df=self.env_df,
                hist_df=hist_df,
                stations_df=self.stations_df,
                edges_df=self.edges_df,
                station_ids=self.station_ids,
                timestamps=hist_ts,
                all_timestamps=all_ts,
                pm25_grid=pollutant_grid[:, :, 0],
                pollutant_grid=pollutant_grid,
                met_grid=met_grid,
                cal_grid=cal_grid,
                static_feats=static_feats,
                wind_adj=wind_adj,
                wind_adj_no_self=wind_adj_no_self,
                splits=splits,
            )
            self.origin_idx = len(hist_ts) - 1
            self.bundle = _extend_bundle_for_72h(base_bundle, self.origin_idx)

            # Load Phase 2 LightGBM Quantile + CQR suite
            lgbm_path = ARTIFACTS_DIR / "lgbm_quantile_suite.pkl"
            self.lgbm_suite = None
            if lgbm_path.exists():
                with open(lgbm_path, "rb") as f:
                    self.lgbm_suite = pickle.load(f)
            self.hybrid_configs = load_hybrid_artifact()

            # Load Phase 2 PyTorch Wind-Aware ST-GNN artifacts
            stgnn_path = ARTIFACTS_DIR / "stgnn_artifacts.pt"
            self.stgnn_artifacts: STGNNArtifacts | None = None
            if stgnn_path.exists():
                ckpt = torch.load(stgnn_path, map_location="cpu", weights_only=False)
                model = WindAwareSTGNN(
                    num_nodes=int(ckpt["num_nodes"]),
                    orig_dim=int(ckpt["orig_dim"]),
                    fut_dim=int(ckpt["fut_dim"]),
                    static_dim=int(ckpt["static_dim"]),
                    hidden_dim=int(ckpt["hidden_dim"]),
                    dropout=0.30,
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self.stgnn_artifacts = STGNNArtifacts(
                    model=model,
                    orig_mean=ckpt["orig_mean"],
                    orig_std=ckpt["orig_std"],
                    fut_mean=ckpt["fut_mean"],
                    fut_std=ckpt["fut_std"],
                    static_mean=ckpt["static_mean"],
                    static_std=ckpt["static_std"],
                    pm25_mean=float(ckpt["pm25_mean"]),
                    pm25_std=float(ckpt["pm25_std"]),
                    conformal_by_horizon=ckpt["conformal_by_horizon"],
                    adaptive_conformal_by_horizon=ckpt["adaptive_conformal_by_horizon"],
                    train_history=ckpt.get("train_history", []),
                )

            # Load benchmarks, SHAP summary & Module 7 vegetation GeoJSON
            bench_path = DOCS_DIR / "benchmarks.json"
            self.benchmarks = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}
            self.multi_pollutant_suite = None
            if MULTI_POLLUTANT_MODEL_PATH.exists():
                with open(MULTI_POLLUTANT_MODEL_PATH, "rb") as f:
                    self.multi_pollutant_suite = pickle.load(f)
            self.multi_pollutant_benchmarks = (
                json.loads(MULTI_POLLUTANT_BENCH_PATH.read_text(encoding="utf-8"))
                if MULTI_POLLUTANT_BENCH_PATH.exists()
                else {}
            )
            shap_path = PROCESSED_DIR / "shap_summary.json"
            self.shap_summary = json.loads(shap_path.read_text(encoding="utf-8")) if shap_path.exists() else {}
            self.vegetation_geojson: dict[str, Any] | None = (
                json.loads(VEGETATION_GEOJSON_PATH.read_text(encoding="utf-8"))
                if VEGETATION_GEOJSON_PATH.exists()
                else None
            )
            self.uhi_payload: dict[str, Any] | None = (
                json.loads(UHI_GRID_OUT_PATH.read_text(encoding="utf-8"))
                if UHI_GRID_OUT_PATH.exists()
                else None
            )
            self.boundary_geojson: dict[str, Any] = self._load_geojson_or_empty(BOUNDARY_OUT_PATH)
            self.roads_geojson: dict[str, Any] = self._load_geojson_or_empty(ROADS_OUT_PATH)
            self.buildings_geojson: dict[str, Any] = self._load_geojson_or_empty(BUILDINGS_OUT_PATH)

            # Load Phase 3 simulation context, OpenAQ blend metadata & invalidate caches
            self.openaq_blend_summary: dict[str, Any] = load_openaq_blend_summary()
            self.sim_ctx: SimulationContext = load_simulation_context()
            self._forecast_cache: dict[str, dict] = {}
            self._live_shap_cache: dict[str, dict[str, dict]] | None = None

    def _detect_llm_provider(self) -> str:
        if os.getenv("GEMINI_API_KEY", "").strip():
            return "gemini"
        if os.getenv("GROQ_API_KEY", "").strip():
            return "groq"
        return "deterministic_fallback"

    def get_health(self) -> dict[str, Any]:
        blend = self.openaq_blend_summary or {}
        return {
            "status": "ok",
            "service": "AtmosTwin AI Backend",
            "stations_count": len(self.station_ids),
            "duckdb_hourly_rows": self.duckdb_rows,
            "latest_observed_ts": str(self.latest_observed_ts),
            "models_loaded": {
                "lgbm_quantile_cqr": self.lgbm_suite is not None,
                "wind_aware_stgnn": self.stgnn_artifacts is not None,
                "shap_explainer": self.lgbm_suite is not None,
                "nsga2_optimizer": True,
            },
            "llm_provider": self._detect_llm_provider(),
            "openaq_matched_hubs": int(blend.get("openaq_matched_hubs", 0)),
            "data_source_summary": self._get_data_source_summary(),
        }

    def _get_data_source_summary(self) -> dict[str, Any]:
        blend = self.openaq_blend_summary or {}
        return {
            "air_quality": blend.get("source", "open_meteo_cams_only"),
            "meteorology": "open_meteo_era5_archive_and_forecast",
            "openaq_enabled": bool(blend.get("enabled", False)),
            "openaq_matched_hubs": int(blend.get("openaq_matched_hubs", 0)),
            "blended_rows": int(blend.get("blended_rows", 0)),
            "blend_weights": f"{int(round(float(blend.get('ground_weight', 0.7)) * 100))}% ground / {int(round(float(blend.get('cams_weight', 0.3)) * 100))}% CAMS",
        }

    def get_stations(self) -> dict[str, Any]:
        latest = self.env_df[self.env_df["timestamp"] == self.latest_observed_ts].set_index("station_id")
        stations_out: list[dict[str, Any]] = []

        for row in self.stations_df.itertuples():
            sid = row.station_id
            obs = latest.loc[sid] if sid in latest.index else None
            stations_out.append(
                {
                    "station_id": sid,
                    "name": row.name,
                    "latitude": float(row.latitude),
                    "longitude": float(row.longitude),
                    "zone_type": row.zone_type,
                    "district": row.district,
                    "pop_density_per_km2": int(row.pop_density_per_km2),
                    "traffic_intensity_index": float(row.traffic_intensity_index),
                    "schools_within_2_5km": int(row.schools_within_2_5km),
                    "hospitals_within_2_5km": int(row.hospitals_within_2_5km),
                    "equity_weight": float(row.equity_weight),
                    "green_cover_pct": (
                        round(float(row.green_cover_pct), 2)
                        if hasattr(row, "green_cover_pct") and pd.notna(row.green_cover_pct)
                        else None
                    ),
                    "ndvi_score": (
                        round(float(row.ndvi_score), 3)
                        if hasattr(row, "ndvi_score") and pd.notna(row.ndvi_score)
                        else None
                    ),
                    "surface_temp_c": (
                        round(float(row.surface_temp_c), 2)
                        if hasattr(row, "surface_temp_c") and pd.notna(row.surface_temp_c)
                        else None
                    ),
                    "uhi_intensity_c": (
                        round(float(row.uhi_intensity_c), 2)
                        if hasattr(row, "uhi_intensity_c") and pd.notna(row.uhi_intensity_c)
                        else None
                    ),
                    "heat_risk_tier": (
                        str(row.heat_risk_tier)
                        if hasattr(row, "heat_risk_tier") and pd.notna(row.heat_risk_tier)
                        else None
                    ),
                    "latest_pm25": round(float(obs["pm2_5"]), 2) if obs is not None else None,
                    "latest_pm10": round(float(obs["pm10"]), 2) if obs is not None else None,
                    "latest_no2": round(float(obs["nitrogen_dioxide"]), 2) if obs is not None else None,
                    "latest_cpcb_aqi": round(float(obs["cpcb_aqi_pm25"]), 1) if obs is not None else None,
                    "wind_speed_10m": round(float(obs["wind_speed_10m"]), 2) if obs is not None else None,
                    "wind_direction_10m": int(obs["wind_direction_10m"]) if obs is not None else None,
                    "boundary_layer_height": round(float(obs["boundary_layer_height"]), 1) if obs is not None else None,
                    "ventilation_index": round(float(obs["ventilation_index"]), 1) if obs is not None else None,
                }
            )

        edges_out = [
            {
                "source_id": r.source_id,
                "target_id": r.target_id,
                "distance_km": float(r.distance_km),
                "bearing_deg": float(r.bearing_deg),
                "spatial_decay": float(r.spatial_decay),
                "wind_alignment": float(r.wind_alignment),
                "wind_edge_weight": float(r.wind_edge_weight),
            }
            for r in self.latest_wind_edges_df.itertuples()
        ]

        base_co2e, _ = compute_sectoral_co2e(self.stations_df)
        pm25_vals = [s["latest_pm25"] for s in stations_out if s["latest_pm25"] is not None]
        ndvi_vals = [s["ndvi_score"] for s in stations_out if s["ndvi_score"] is not None]
        green_vals = [s["green_cover_pct"] for s in stations_out if s["green_cover_pct"] is not None]
        lst_vals = [s["surface_temp_c"] for s in stations_out if s["surface_temp_c"] is not None]
        uhi_vals = [s["uhi_intensity_c"] for s in stations_out if s["uhi_intensity_c"] is not None]
        aqi_vals = [s["latest_cpcb_aqi"] for s in stations_out if s["latest_cpcb_aqi"] is not None]
        mean_aqi = float(np.mean(aqi_vals)) if aqi_vals else 0.0
        grap_stage = classify_grap_stage(mean_aqi)
        top_station = max(stations_out, key=lambda s: s["latest_pm25"] or 0.0)

        return {
            "latest_observed_ts": str(self.latest_observed_ts),
            "city_summary": {
                "mean_pm25": round(float(np.mean(pm25_vals)), 2),
                "max_pm25": top_station["latest_pm25"],
                "hotspot_station": top_station["name"],
                "baseline_co2e_tonnes_day": round(base_co2e.net_total_tonnes_day, 2),
                "baseline_annualized_mt_co2e": round(base_co2e.annualized_mt_co2e, 2),
                "equity_weighted_pm25": round(self.sim_ctx.baseline_equity_pm25, 2),
                "mean_ndvi": round(float(np.mean(ndvi_vals)), 3) if ndvi_vals else None,
                "mean_green_cover_pct": round(float(np.mean(green_vals)), 2) if green_vals else None,
                "mean_surface_temp_c": round(float(np.mean(lst_vals)), 2) if lst_vals else None,
                "mean_uhi_intensity_c": round(float(np.mean(uhi_vals)), 2) if uhi_vals else None,
                "mean_cpcb_aqi": round(mean_aqi, 1),
                "grap_stage": grap_stage["label"],
                "grap_stage_num": grap_stage["stage_num"],
            },
            "stations": stations_out,
            "wind_edges": edges_out,
            "openaq_matched_hubs": int((self.openaq_blend_summary or {}).get("openaq_matched_hubs", 0)),
            "data_source_summary": self._get_data_source_summary(),
        }

    def get_vegetation(self) -> dict[str, Any]:
        """Return Module 7 Delhi green-space GeoJSON, station NDVI summary, and city-wide means."""
        if self.vegetation_geojson is None and VEGETATION_GEOJSON_PATH.exists():
            self.vegetation_geojson = json.loads(VEGETATION_GEOJSON_PATH.read_text(encoding="utf-8"))
        if self.vegetation_geojson is None:
            raise FileNotFoundError(
                "Vegetation layer not found. Run `python -m ml.pipelines.build_vegetation_layer` first."
            )

        has_veg = {"green_cover_pct", "ndvi_score"}.issubset(self.stations_df.columns)
        if has_veg:
            station_summary = [
                {
                    "station_id": r.station_id,
                    "name": r.name,
                    "zone_type": r.zone_type,
                    "green_cover_pct": round(float(r.green_cover_pct), 2) if pd.notna(r.green_cover_pct) else None,
                    "ndvi_score": round(float(r.ndvi_score), 3) if pd.notna(r.ndvi_score) else None,
                }
                for r in self.stations_df.sort_values("ndvi_score", ascending=False).itertuples()
            ]
            ndvi_vals = [s["ndvi_score"] for s in station_summary if s["ndvi_score"] is not None]
            green_vals = [s["green_cover_pct"] for s in station_summary if s["green_cover_pct"] is not None]
            mean_ndvi = round(float(np.mean(ndvi_vals)), 3) if ndvi_vals else None
            mean_green = round(float(np.mean(green_vals)), 2) if green_vals else None
        else:
            meta = self.vegetation_geojson.get("metadata") or {}
            station_summary = meta.get("station_summary", [])
            mean_ndvi = meta.get("city_mean_ndvi")
            mean_green = meta.get("city_mean_green_cover_pct")

        return {
            "city_mean_ndvi": mean_ndvi,
            "city_mean_green_cover_pct": mean_green,
            "station_summary": station_summary,
            "geojson": self.vegetation_geojson,
        }

    @staticmethod
    def _load_geojson_or_empty(path: Path) -> dict[str, Any]:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {"type": "FeatureCollection", "metadata": {"source": "missing"}, "features": []}

    def get_city_geometry(self, include_buildings: bool = True) -> dict[str, Any]:
        """Return Module 1 offline Delhi boundary, arterial road traffic, and 3D buildings."""
        if not self.boundary_geojson.get("features") and BOUNDARY_OUT_PATH.exists():
            self.boundary_geojson = self._load_geojson_or_empty(BOUNDARY_OUT_PATH)
        if not self.roads_geojson.get("features") and ROADS_OUT_PATH.exists():
            self.roads_geojson = self._load_geojson_or_empty(ROADS_OUT_PATH)
        if include_buildings and not self.buildings_geojson.get("features") and BUILDINGS_OUT_PATH.exists():
            self.buildings_geojson = self._load_geojson_or_empty(BUILDINGS_OUT_PATH)

        b_feats = self.boundary_geojson.get("features") or []
        r_feats = self.roads_geojson.get("features") or []
        bl_feats = self.buildings_geojson.get("features") or []

        heights = [float(f["properties"].get("height_m", 0.0)) for f in bl_feats if f.get("properties")]
        loads = [float(f["properties"].get("traffic_load", 0.0)) for f in r_feats if f.get("properties")]

        return {
            "boundary": self.boundary_geojson,
            "roads": self.roads_geojson,
            "buildings_3d": self.buildings_geojson if include_buildings else None,
            "stats": {
                "boundary_features": len(b_feats),
                "boundary_source": (self.boundary_geojson.get("metadata") or {}).get("source", "unknown"),
                "road_segments": len(r_feats),
                "mean_road_traffic_load": round(float(np.mean(loads)), 3) if loads else None,
                "roads_source": (self.roads_geojson.get("metadata") or {}).get("source", "unknown"),
                "buildings_count": len(bl_feats),
                "mean_building_height_m": round(float(np.mean(heights)), 1) if heights else None,
                "buildings_source": (self.buildings_geojson.get("metadata") or {}).get("source", "unknown"),
            },
        }

    def get_uhi(self) -> dict[str, Any]:
        """Return Module 7 Urban Heat Island station metrics, IDW grid, extrema, and NDVI correlation."""
        if self.uhi_payload is None and UHI_GRID_OUT_PATH.exists():
            self.uhi_payload = json.loads(UHI_GRID_OUT_PATH.read_text(encoding="utf-8"))
        if self.uhi_payload is None:
            raise FileNotFoundError(
                "UHI layer not found. Run `python -m ml.pipelines.build_uhi_layer` first."
            )
        meta = self.uhi_payload.get("metadata") or {}
        return {
            "metadata": meta,
            "hottest_station": self.uhi_payload.get("hottest_station") or {},
            "coolest_station": self.uhi_payload.get("coolest_station") or {},
            "ndvi_uhi_correlation": meta.get("ndvi_uhi_correlation"),
            "stations": self.uhi_payload.get("stations") or [],
            "grid_points": self.uhi_payload.get("grid_points") or [],
        }

    def _validate_station(self, station_id: str) -> dict[str, Any]:
        if station_id not in self.station_lookup:
            raise KeyError(f"Unknown station_id '{station_id}'. Valid IDs: {', '.join(self.station_ids[:5])}...")
        return {"station_id": station_id, **self.station_lookup[station_id]}

    def _forecast_pm25_core(self, station_id: str, station_info: dict[str, Any]) -> dict[str, Any]:
        s_idx = self.station_ids.index(station_id)
        origin_arr = np.array([self.origin_idx], dtype=int)
        current_pm25 = float(self.bundle.pm25_grid[self.origin_idx, s_idx])

        # LightGBM Quantile + CQR at +24h, +48h, +72h
        lgbm_by_h: dict[int, dict[str, float]] = {}
        if self.lgbm_suite is not None:
            for h in HORIZONS:
                X_h, _, _ = build_tabular_horizon_frame(self.bundle, origin_arr, h)
                pred_dict = predict_lgbm_quantile(self.lgbm_suite[h], X_h)
                lgbm_by_h[h] = {
                    "pm25": round(float(pred_dict["y_pred"][s_idx]), 2),
                    "lower_90": round(float(pred_dict["lower_90"][s_idx]), 2),
                    "upper_90": round(float(pred_dict["upper_90"][s_idx]), 2),
                }

        # Wind-Aware ST-GNN across DECODER_HORIZONS (12, 24, 36, 48, 60, 72)
        stgnn_ticks: dict[int, dict[str, float]] = {}
        if self.stgnn_artifacts is not None:
            st_preds = predict_stgnn_for_origins(self.stgnn_artifacts, self.bundle, origin_arr)[0]  # (6, N)
            for idx, h in enumerate(DECODER_HORIZONS):
                val = float(st_preds[idx, s_idx])
                cal_h = 24 if h <= 24 else (48 if h <= 48 else 72)
                lo, hi = self.stgnn_artifacts.conformal_by_horizon[cal_h].predict_intervals(np.array([val]))
                stgnn_ticks[h] = {
                    "pm25": round(val, 2),
                    "lower_90": round(float(lo[0]), 2),
                    "upper_90": round(float(hi[0]), 2),
                }

        anchor_h = np.array([0, 24, 48, 72], dtype=float)
        if lgbm_by_h:
            lg_pts = np.array([current_pm25, lgbm_by_h[24]["pm25"], lgbm_by_h[48]["pm25"], lgbm_by_h[72]["pm25"]])
            lg_lo = np.array([current_pm25, lgbm_by_h[24]["lower_90"], lgbm_by_h[48]["lower_90"], lgbm_by_h[72]["lower_90"]])
            lg_hi = np.array([current_pm25, lgbm_by_h[24]["upper_90"], lgbm_by_h[48]["upper_90"], lgbm_by_h[72]["upper_90"]])
        else:
            lg_pts = np.full(4, current_pm25)
            lg_lo = np.maximum(0.0, lg_pts - 25.0)
            lg_hi = lg_pts + 25.0

        if stgnn_ticks:
            st_x = np.array([0] + list(DECODER_HORIZONS), dtype=float)
            st_y = np.array([current_pm25] + [stgnn_ticks[h]["pm25"] for h in DECODER_HORIZONS], dtype=float)
            st_lo_pts = np.array([current_pm25] + [stgnn_ticks[h]["lower_90"] for h in DECODER_HORIZONS], dtype=float)
            st_hi_pts = np.array([current_pm25] + [stgnn_ticks[h]["upper_90"] for h in DECODER_HORIZONS], dtype=float)
        else:
            st_x = anchor_h
            st_y = lg_pts
            st_lo_pts = lg_lo
            st_hi_pts = lg_hi

        hours = np.arange(1, 73, dtype=float)
        lg_hourly = np.interp(hours, anchor_h, lg_pts)
        lg_lo_hourly = np.interp(hours, anchor_h, lg_lo)
        lg_hi_hourly = np.interp(hours, anchor_h, lg_hi)
        st_hourly = np.interp(hours, st_x, st_y)
        st_lo_hourly = np.interp(hours, st_x, st_lo_pts)
        st_hi_hourly = np.interp(hours, st_x, st_hi_pts)

        # Learned validation-optimal Hybrid Ensemble weights (fallback 0.60 / 0.40)
        if self.hybrid_configs:
            w_lg_pts = np.array([
                1.0,
                self.hybrid_configs[24].w_lgbm,
                self.hybrid_configs[48].w_lgbm,
                self.hybrid_configs[72].w_lgbm,
            ])
            w_lg_hr = np.interp(hours, anchor_h, w_lg_pts)
        else:
            w_lg_hr = np.full_like(hours, 0.60)
        w_gn_hr = 1.0 - w_lg_hr

        pm25_hourly = w_lg_hr * lg_hourly + w_gn_hr * st_hourly
        lo_hourly = np.minimum(pm25_hourly, w_lg_hr * lg_lo_hourly + w_gn_hr * st_lo_hourly)
        hi_hourly = np.maximum(pm25_hourly, w_lg_hr * lg_hi_hourly + w_gn_hr * st_hi_hourly)
        aqi_hourly = compute_indian_aqi_pm25(pd.Series(pm25_hourly)).to_numpy()

        hourly_series: list[dict[str, Any]] = []
        wind_spd_idx = MET_COLS.index("wind_speed_10m")
        blh_idx = MET_COLS.index("boundary_layer_height")
        for i, h_int in enumerate(range(1, 73)):
            t_idx = self.origin_idx + h_int
            ts_str = str(self.bundle.all_timestamps[t_idx])
            v = round(float(pm25_hourly[i]), 2)
            lo_v = round(float(max(0.0, lo_hourly[i])), 2)
            hi_v = round(float(max(v, hi_hourly[i])), 2)
            sub_aqi = round(float(aqi_hourly[i]), 1)
            hourly_series.append(
                {
                    "horizon_hour": h_int,
                    "timestamp": ts_str,
                    "pm25_forecast": v,
                    "forecast_value": v,
                    "lgbm_pm25": round(float(lg_hourly[i]), 2),
                    "stgnn_pm25": round(float(st_hourly[i]), 2),
                    "lower_90": lo_v,
                    "upper_90": hi_v,
                    "persistence_pm25": round(current_pm25, 2),
                    "persistence_value": round(current_pm25, 2),
                    "cpcb_aqi_forecast": sub_aqi,
                    "cpcb_category": cpcb_category(sub_aqi),
                    "wind_speed_10m": round(float(self.bundle.met_grid[t_idx, s_idx, wind_spd_idx]), 2),
                    "boundary_layer_height": round(float(self.bundle.met_grid[t_idx, s_idx, blh_idx]), 1),
                }
            )

        key_horizons = []
        for h in HORIZONS:
            row_h = hourly_series[h - 1]
            key_horizons.append(
                {
                    "horizon": f"+{h}h",
                    "timestamp": row_h["timestamp"],
                    "persistence_pm25": round(current_pm25, 2),
                    "persistence_value": round(current_pm25, 2),
                    "lgbm_cqr": lgbm_by_h.get(h, {}),
                    "wind_stgnn": stgnn_ticks.get(h, {}),
                    "ensemble_pm25": row_h["pm25_forecast"],
                    "predicted_value": row_h["pm25_forecast"],
                    "lower_90": row_h["lower_90"],
                    "upper_90": row_h["upper_90"],
                    "cpcb_category": row_h["cpcb_category"],
                }
            )

        bench_rows = [
            r for r in self.benchmarks.get("results", []) if r.get("horizon") == "Mean (24-72h)"
        ]
        cur_sub = compute_cpcb_subindex("pm2_5", current_pm25)
        return {
            "station": station_info,
            "origin_ts": str(self.latest_observed_ts),
            "pollutant": "pm2_5",
            "pollutant_label": POLLUTANT_DISPLAY_LABELS["pm2_5"],
            "unit": "µg/m³",
            "current_value": round(current_pm25, 2),
            "cpcb_category": cpcb_category(cur_sub),
            "dominant_pollutant": None,
            "sub_indices": None,
            "primary_model": "Hybrid Ensemble (LightGBM + Wind-Aware ST-GNN)",
            "uncertainty_method": "Causal Adaptive Conformal + CQR (90% Target Coverage)",
            "key_horizons": key_horizons,
            "hourly_series": hourly_series,
            "benchmark_reference": {
                "mean_24_72h": bench_rows,
                "all_horizons": self.benchmarks.get("results", []),
                "splits": self.benchmarks.get("splits", {}),
            },
        }

    def _forecast_auxiliary_pollutant(
        self,
        station_id: str,
        station_info: dict[str, Any],
        pollutant: str,
    ) -> dict[str, Any]:
        s_idx = self.station_ids.index(station_id)
        p_idx = POLLUTANT_COLS.index(pollutant)
        origin_arr = np.array([self.origin_idx], dtype=int)
        current_val = float(self.bundle.pollutant_grid[self.origin_idx, s_idx, p_idx])

        by_h: dict[int, dict[str, float]] = {}
        if self.multi_pollutant_suite is not None and pollutant in self.multi_pollutant_suite:
            for h in HORIZONS:
                hm = self.multi_pollutant_suite[pollutant][h]
                X_h, _ = build_pollutant_horizon_frame(self.bundle, origin_arr, h, pollutant)
                preds = predict_pollutant_horizon(hm, X_h)
                by_h[h] = {
                    "pred": round(float(preds["y_pred"][s_idx]), 2),
                    "lower_90": round(float(preds["lower_90"][s_idx]), 2),
                    "upper_90": round(float(preds["upper_90"][s_idx]), 2),
                }
        else:
            for h in HORIZONS:
                by_h[h] = {
                    "pred": round(current_val, 2),
                    "lower_90": round(max(0.0, current_val * 0.8), 2),
                    "upper_90": round(current_val * 1.2, 2),
                }

        anchor_h = np.array([0, 24, 48, 72], dtype=float)
        pts = np.array([current_val, by_h[24]["pred"], by_h[48]["pred"], by_h[72]["pred"]])
        lo_pts = np.array([current_val, by_h[24]["lower_90"], by_h[48]["lower_90"], by_h[72]["lower_90"]])
        hi_pts = np.array([current_val, by_h[24]["upper_90"], by_h[48]["upper_90"], by_h[72]["upper_90"]])

        hours = np.arange(1, 73, dtype=float)
        y_hr = np.interp(hours, anchor_h, pts)
        lo_hr = np.minimum(y_hr, np.interp(hours, anchor_h, lo_pts))
        hi_hr = np.maximum(y_hr, np.interp(hours, anchor_h, hi_pts))

        wind_spd_idx = MET_COLS.index("wind_speed_10m")
        blh_idx = MET_COLS.index("boundary_layer_height")
        hourly_series: list[dict[str, Any]] = []
        for i, h_int in enumerate(range(1, 73)):
            t_idx = self.origin_idx + h_int
            v = round(float(max(0.0, y_hr[i])), 2)
            lo_v = round(float(max(0.0, lo_hr[i])), 2)
            hi_v = round(float(max(v, hi_hr[i])), 2)
            sub_idx = compute_cpcb_subindex(pollutant, v)
            hourly_series.append(
                {
                    "horizon_hour": h_int,
                    "timestamp": str(self.bundle.all_timestamps[t_idx]),
                    "pm25_forecast": v,
                    "forecast_value": v,
                    "lgbm_pm25": v,
                    "stgnn_pm25": v,
                    "lower_90": lo_v,
                    "upper_90": hi_v,
                    "persistence_pm25": round(current_val, 2),
                    "persistence_value": round(current_val, 2),
                    "cpcb_aqi_forecast": sub_idx,
                    "cpcb_category": cpcb_category(sub_idx),
                    "wind_speed_10m": round(float(self.bundle.met_grid[t_idx, s_idx, wind_spd_idx]), 2),
                    "boundary_layer_height": round(float(self.bundle.met_grid[t_idx, s_idx, blh_idx]), 1),
                }
            )

        key_horizons = []
        for h in HORIZONS:
            row_h = hourly_series[h - 1]
            key_horizons.append(
                {
                    "horizon": f"+{h}h",
                    "timestamp": row_h["timestamp"],
                    "persistence_pm25": round(current_val, 2),
                    "persistence_value": round(current_val, 2),
                    "lgbm_cqr": {
                        "pm25": by_h[h]["pred"],
                        "lower_90": by_h[h]["lower_90"],
                        "upper_90": by_h[h]["upper_90"],
                    },
                    "wind_stgnn": {},
                    "ensemble_pm25": row_h["forecast_value"],
                    "predicted_value": row_h["forecast_value"],
                    "lower_90": row_h["lower_90"],
                    "upper_90": row_h["upper_90"],
                    "cpcb_category": row_h["cpcb_category"],
                }
            )

        mp_rows = [
            r for r in self.multi_pollutant_benchmarks.get("results", [])
            if r.get("pollutant") == pollutant
        ]
        cur_sub = compute_cpcb_subindex(pollutant, current_val)
        return {
            "station": station_info,
            "origin_ts": str(self.latest_observed_ts),
            "pollutant": pollutant,
            "pollutant_label": POLLUTANT_DISPLAY_LABELS.get(pollutant, pollutant),
            "unit": "µg/m³",
            "current_value": round(current_val, 2),
            "cpcb_category": cpcb_category(cur_sub),
            "dominant_pollutant": None,
            "sub_indices": None,
            "primary_model": f"LightGBM Quantile (q10/q50/q90) — {POLLUTANT_DISPLAY_LABELS.get(pollutant, pollutant)}",
            "uncertainty_method": "Split Conformal Prediction (90% Target Coverage)",
            "key_horizons": key_horizons,
            "hourly_series": hourly_series,
            "benchmark_reference": {
                "mean_24_72h": mp_rows,
                "all_horizons": self.multi_pollutant_benchmarks.get("results", []),
                "splits": self.multi_pollutant_benchmarks.get("splits", {}),
            },
        }

    def _forecast_composite_aqi(self, station_id: str, station_info: dict[str, Any]) -> dict[str, Any]:
        # Gather 72h forecasts for all 5 CPCB criteria pollutants
        all_pols = ("pm2_5", *TARGET_POLLUTANTS)
        fc_map = {p: self.get_forecast(station_id, pollutant=p) for p in all_pols}

        cur_conc = {p: float(fc_map[p]["current_value"] or 0.0) for p in all_pols}
        cur_comp = compute_cpcb_composite_aqi(cur_conc)
        cur_aqi = float(cur_comp["aqi"])

        hourly_series: list[dict[str, Any]] = []
        for i in range(72):
            base_pt = fc_map["pm2_5"]["hourly_series"][i]
            conc_mid = {p: float(fc_map[p]["hourly_series"][i]["forecast_value"]) for p in all_pols}
            conc_lo = {p: float(fc_map[p]["hourly_series"][i]["lower_90"]) for p in all_pols}
            conc_hi = {p: float(fc_map[p]["hourly_series"][i]["upper_90"]) for p in all_pols}

            mid_comp = compute_cpcb_composite_aqi(conc_mid)
            lo_comp = compute_cpcb_composite_aqi(conc_lo)
            hi_comp = compute_cpcb_composite_aqi(conc_hi)

            val = float(mid_comp["aqi"])
            lo_v = float(min(val, max(0.0, lo_comp["aqi"])))
            hi_v = float(max(val, min(500.0, hi_comp["aqi"])))
            hourly_series.append(
                {
                    "horizon_hour": base_pt["horizon_hour"],
                    "timestamp": base_pt["timestamp"],
                    "pm25_forecast": round(val, 1),
                    "forecast_value": round(val, 1),
                    "lgbm_pm25": round(val, 1),
                    "stgnn_pm25": round(val, 1),
                    "lower_90": round(lo_v, 1),
                    "upper_90": round(hi_v, 1),
                    "persistence_pm25": round(cur_aqi, 1),
                    "persistence_value": round(cur_aqi, 1),
                    "cpcb_aqi_forecast": round(val, 1),
                    "cpcb_category": mid_comp["category"],
                    "dominant_pollutant": mid_comp["dominant_pollutant"],
                    "wind_speed_10m": base_pt["wind_speed_10m"],
                    "boundary_layer_height": base_pt["boundary_layer_height"],
                }
            )

        key_horizons = []
        for h in HORIZONS:
            row_h = hourly_series[h - 1]
            key_horizons.append(
                {
                    "horizon": f"+{h}h",
                    "timestamp": row_h["timestamp"],
                    "persistence_pm25": round(cur_aqi, 1),
                    "persistence_value": round(cur_aqi, 1),
                    "lgbm_cqr": {},
                    "wind_stgnn": {},
                    "ensemble_pm25": row_h["forecast_value"],
                    "predicted_value": row_h["forecast_value"],
                    "lower_90": row_h["lower_90"],
                    "upper_90": row_h["upper_90"],
                    "cpcb_category": row_h["cpcb_category"],
                    "dominant_pollutant": row_h["dominant_pollutant"],
                }
            )

        return {
            "station": station_info,
            "origin_ts": str(self.latest_observed_ts),
            "pollutant": "cpcb_aqi",
            "pollutant_label": POLLUTANT_DISPLAY_LABELS["cpcb_aqi"],
            "unit": "AQI",
            "current_value": round(cur_aqi, 1),
            "cpcb_category": cur_comp["category"],
            "dominant_pollutant": cur_comp["dominant_pollutant"],
            "sub_indices": cur_comp["sub_indices"],
            "primary_model": "Multi-Pollutant Indian CPCB Composite AQI (Max Sub-Index)",
            "uncertainty_method": "Propagated 90% Conformal Bounds across PM2.5, PM10, NO₂, SO₂, O₃",
            "key_horizons": key_horizons,
            "hourly_series": hourly_series,
            "benchmark_reference": {
                "mean_24_72h": self.multi_pollutant_benchmarks.get("results", []),
                "all_horizons": self.multi_pollutant_benchmarks.get("results", []),
                "splits": self.multi_pollutant_benchmarks.get("splits", {}),
            },
        }

    def get_forecast(self, station_id: str, pollutant: str = "pm2_5") -> dict[str, Any]:
        station_info = self._validate_station(station_id)
        cache_key = f"{station_id}:{pollutant}"
        if cache_key in self._forecast_cache:
            return self._forecast_cache[cache_key]

        if pollutant == "pm2_5":
            result = self._forecast_pm25_core(station_id, station_info)
        elif pollutant == "cpcb_aqi":
            result = self._forecast_composite_aqi(station_id, station_info)
        else:
            result = self._forecast_auxiliary_pollutant(station_id, station_info, pollutant)

        self._forecast_cache[cache_key] = result
        return result

    def _compute_live_shap(self) -> dict[str, dict[str, dict]]:
        """Compute live SHAP waterfalls at current origin_idx for all 22 stations."""
        if self._live_shap_cache is not None:
            return self._live_shap_cache

        if self.lgbm_suite is None:
            return self.shap_summary.get("station_explanations", {})

        out: dict[str, dict[str, dict]] = {sid: {} for sid in self.station_ids}
        origin_arr = np.array([self.origin_idx], dtype=int)

        for h in HORIZONS:
            hm = self.lgbm_suite[h]
            explainer = shap.TreeExplainer(hm.model_q50)
            X_lat, _, meta_lat = build_tabular_horizon_frame(self.bundle, origin_arr, h)
            shap_vals = np.asarray(explainer.shap_values(X_lat))
            base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            preds = np.clip(hm.model_q50.predict(X_lat), 0.0, None)

            for row_i, sid in enumerate(meta_lat["station_id"].tolist()):
                row_s = shap_vals[row_i]
                top_idx = np.argsort(np.abs(row_s))[::-1][:10]
                out[sid][f"+{h}h"] = {
                    "origin_ts": str(meta_lat["origin_ts"].iloc[row_i]),
                    "target_ts": str(meta_lat["target_ts"].iloc[row_i]),
                    "base_value": round(base_val, 2),
                    "predicted_pm25": round(float(preds[row_i]), 2),
                    "top_drivers": [
                        {
                            "feature": hm.feature_names[j],
                            "label": humanize_feature(hm.feature_names[j]),
                            "feature_value": round(float(X_lat.iloc[row_i, j]), 3),
                            "shap_value": round(float(row_s[j]), 3),
                        }
                        for j in top_idx
                    ],
                }

        self._live_shap_cache = out
        return out

    def get_explain(self, station_id: str) -> dict[str, Any]:
        station_info = self._validate_station(station_id)
        local_shap = self._compute_live_shap().get(station_id, {})

        latest = self.env_df[self.env_df["timestamp"] == self.latest_observed_ts].set_index("station_id")
        incoming = (
            self.latest_wind_edges_df[self.latest_wind_edges_df["target_id"] == station_id]
            .sort_values("wind_edge_weight", ascending=False)
            .head(8)
        )
        upwind_contributors = []
        for edge in incoming.itertuples():
            src = edge.source_id
            src_meta = self.station_lookup.get(src, {})
            src_pm = float(latest.loc[src, "pm2_5"]) if src in latest.index else None
            upwind_contributors.append(
                {
                    "source_id": src,
                    "source_name": src_meta.get("name", src),
                    "zone_type": src_meta.get("zone_type", "unknown"),
                    "distance_km": float(edge.distance_km),
                    "bearing_deg": float(edge.bearing_deg),
                    "wind_alignment": float(edge.wind_alignment),
                    "wind_edge_weight": float(edge.wind_edge_weight),
                    "source_pm25": round(src_pm, 2) if src_pm is not None else None,
                }
            )

        return {
            "station": station_info,
            "origin_ts": str(self.latest_observed_ts),
            "global_top_drivers": self.shap_summary.get("global_importance", {}),
            "local_shap_by_horizon": local_shap,
            "upwind_contributors": upwind_contributors,
        }

    def simulate(self, policy: PolicyPortfolio) -> dict[str, Any]:
        return simulate_what_if(policy, ctx=self.sim_ctx)

    def get_grap_alerts(self) -> dict[str, Any]:
        """Evaluate CAQM GRAP Stage I-IV alerts across all 22 stations and 72h conformal forecasts."""
        stations_payload = self.get_stations()
        fc_map = {sid: self.get_forecast(sid, pollutant="pm2_5") for sid in self.station_ids}
        return evaluate_grap_alerts(stations_payload["stations"], fc_map)

    def get_counterfactual_episodes(self, hours: int = 72) -> dict[str, Any]:
        episodes = detect_historical_episodes(
            hours=hours,
            env_df=self.env_df,
            stations_df=self.stations_df,
        )
        return {"episodes": episodes}

    def run_counterfactual(
        self,
        episode_start_ts: str,
        hours: int = 72,
        policy: PolicyPortfolio | None = None,
        station_id: str = "DL_ANAND_VIHAR",
    ) -> dict[str, Any]:
        return run_counterfactual_replay(
            episode_start_ts=episode_start_ts,
            hours=hours,
            policy=policy,
            station_id=station_id,
            env_df=self.env_df,
            stations_df=self.stations_df,
            edges_df=self.edges_df,
        )

    def get_history_trends(
        self,
        station_id: str | None = None,
        days: int = 90,
        granularity: str = "daily",
    ) -> dict[str, Any]:
        """Query DuckDB for historical air-quality trends, diurnal cycle, zones, AQI dist, and correlations."""
        station_name = "All Delhi NCT"
        if station_id is not None and station_id != "":
            st_info = self._validate_station(station_id)
            station_name = str(st_info.get("name", station_id))
        else:
            station_id = None

        cutoff_ts = pd.Timestamp(self.latest_observed_ts) - pd.Timedelta(days=int(days))
        cutoff_str = cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")
        bucket_sql = "date_trunc('day', e.timestamp)" if granularity == "daily" else "e.timestamp"

        con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
        try:
            # 1. City-wide baseline series (mean, max, equity-weighted)
            city_sql = f"""
                SELECT
                    {bucket_sql} AS ts,
                    AVG(e.pm2_5) AS city_mean_pm25,
                    MAX(e.pm2_5) AS city_max_pm25,
                    SUM(e.pm2_5 * s.equity_weight) / NULLIF(SUM(s.equity_weight), 0) AS equity_weighted_pm25,
                    AVG(e.pm10) AS pm10,
                    AVG(e.nitrogen_dioxide) AS nitrogen_dioxide,
                    AVG(e.cpcb_aqi_pm25) AS cpcb_aqi_pm25,
                    AVG(e.wind_speed_10m) AS wind_speed_10m,
                    AVG(e.boundary_layer_height) AS boundary_layer_height,
                    AVG(e.ventilation_index) AS ventilation_index,
                    AVG(e.temperature_2m) AS temperature_2m
                FROM hourly_env e
                JOIN stations s ON e.station_id = s.station_id
                WHERE e.is_forecast_horizon = 0 AND e.timestamp >= CAST(? AS TIMESTAMP)
                GROUP BY 1
                ORDER BY 1
            """
            city_df = con.execute(city_sql, [cutoff_str]).df()

            if station_id is not None:
                st_sql = f"""
                    SELECT
                        {bucket_sql} AS ts,
                        AVG(e.pm2_5) AS pm2_5,
                        AVG(e.pm10) AS pm10,
                        AVG(e.nitrogen_dioxide) AS nitrogen_dioxide,
                        AVG(e.cpcb_aqi_pm25) AS cpcb_aqi_pm25,
                        AVG(e.wind_speed_10m) AS wind_speed_10m,
                        AVG(e.boundary_layer_height) AS boundary_layer_height,
                        AVG(e.ventilation_index) AS ventilation_index,
                        AVG(e.temperature_2m) AS temperature_2m
                    FROM hourly_env e
                    WHERE e.is_forecast_horizon = 0
                      AND e.timestamp >= CAST(? AS TIMESTAMP)
                      AND e.station_id = ?
                    GROUP BY 1
                    ORDER BY 1
                """
                st_df = con.execute(st_sql, [cutoff_str, station_id]).df()
                merged = st_df.merge(city_df[["ts", "city_mean_pm25"]], on="ts", how="left")
                series_out = [
                    {
                        "timestamp": str(r.ts),
                        "pm2_5": round(float(r.pm2_5), 2),
                        "city_mean_pm25": round(float(r.city_mean_pm25), 2),
                        "pm10": round(float(r.pm10), 2),
                        "nitrogen_dioxide": round(float(r.nitrogen_dioxide), 2),
                        "cpcb_aqi_pm25": round(float(r.cpcb_aqi_pm25), 1),
                        "wind_speed_10m": round(float(r.wind_speed_10m), 2),
                        "boundary_layer_height": round(float(r.boundary_layer_height), 1),
                        "ventilation_index": round(float(r.ventilation_index), 1),
                        "temperature_2m": round(float(r.temperature_2m), 2),
                    }
                    for r in merged.itertuples()
                ]
                filter_sql = "AND e.station_id = ?"
                filter_params: list[Any] = [cutoff_str, station_id]
            else:
                series_out = [
                    {
                        "timestamp": str(r.ts),
                        "pm2_5": round(float(r.city_mean_pm25), 2),
                        "city_mean_pm25": round(float(r.city_mean_pm25), 2),
                        "city_max_pm25": round(float(r.city_max_pm25), 2),
                        "equity_weighted_pm25": round(float(r.equity_weighted_pm25), 2),
                        "pm10": round(float(r.pm10), 2),
                        "nitrogen_dioxide": round(float(r.nitrogen_dioxide), 2),
                        "cpcb_aqi_pm25": round(float(r.cpcb_aqi_pm25), 1),
                        "wind_speed_10m": round(float(r.wind_speed_10m), 2),
                        "boundary_layer_height": round(float(r.boundary_layer_height), 1),
                        "ventilation_index": round(float(r.ventilation_index), 1),
                        "temperature_2m": round(float(r.temperature_2m), 2),
                    }
                    for r in city_df.itertuples()
                ]
                filter_sql = ""
                filter_params = [cutoff_str]

            # 2. 24-hour diurnal inversion profile
            diurnal_sql = f"""
                SELECT
                    CAST(EXTRACT(hour FROM e.timestamp) AS INTEGER) AS hour,
                    AVG(e.pm2_5) AS pm2_5,
                    AVG(e.boundary_layer_height) AS boundary_layer_height,
                    AVG(e.wind_speed_10m) AS wind_speed_10m
                FROM hourly_env e
                WHERE e.is_forecast_horizon = 0
                  AND e.timestamp >= CAST(? AS TIMESTAMP)
                  {filter_sql}
                GROUP BY 1
                ORDER BY 1
            """
            diurnal_df = con.execute(diurnal_sql, filter_params).df()
            diurnal_out = [
                {
                    "hour": int(r.hour),
                    "label": f"{int(r.hour):02d}:00",
                    "pm2_5": round(float(r.pm2_5), 2),
                    "boundary_layer_height": round(float(r.boundary_layer_height), 1),
                    "wind_speed_10m": round(float(r.wind_speed_10m), 2),
                }
                for r in diurnal_df.itertuples()
            ]

            # 3. Zone breakdown across all 5 Delhi zone types
            zone_sql = """
                SELECT
                    s.zone_type,
                    COUNT(DISTINCT s.station_id) AS station_count,
                    AVG(e.pm2_5) AS pm2_5,
                    AVG(e.pm10) AS pm10,
                    AVG(e.nitrogen_dioxide) AS nitrogen_dioxide,
                    AVG(s.equity_weight) AS equity_weight
                FROM hourly_env e
                JOIN stations s ON e.station_id = s.station_id
                WHERE e.is_forecast_horizon = 0
                  AND e.timestamp >= CAST(? AS TIMESTAMP)
                GROUP BY 1
                ORDER BY pm2_5 DESC
            """
            zone_df = con.execute(zone_sql, [cutoff_str]).df()
            zone_out = [
                {
                    "zone_type": str(r.zone_type),
                    "station_count": int(r.station_count),
                    "pm2_5": round(float(r.pm2_5), 2),
                    "pm10": round(float(r.pm10), 2),
                    "nitrogen_dioxide": round(float(r.nitrogen_dioxide), 2),
                    "equity_weight": round(float(r.equity_weight), 3),
                }
                for r in zone_df.itertuples()
            ]

            # 4. Pearson correlations on raw hourly window
            corr_sql = f"""
                SELECT
                    CORR(e.pm2_5, e.boundary_layer_height) AS blh,
                    CORR(e.pm2_5, e.wind_speed_10m) AS wind,
                    CORR(e.pm2_5, e.ventilation_index) AS vent,
                    CORR(e.pm2_5, e.relative_humidity_2m) AS rh
                FROM hourly_env e
                WHERE e.is_forecast_horizon = 0
                  AND e.timestamp >= CAST(? AS TIMESTAMP)
                  {filter_sql}
            """
            corr_row = con.execute(corr_sql, filter_params).fetchone()
            correlations = {
                "boundary_layer_height": round(float(corr_row[0] or 0.0), 4),
                "wind_speed_10m": round(float(corr_row[1] or 0.0), 4),
                "ventilation_index": round(float(corr_row[2] or 0.0), 4),
                "relative_humidity_2m": round(float(corr_row[3] or 0.0), 4),
            }
        finally:
            con.close()

        # 5. CPCB AQI distribution over the returned chronological series
        cats = ("Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe")
        counts = {c: 0 for c in cats}
        for pt in series_out:
            counts[cpcb_category(float(pt["cpcb_aqi_pm25"]))] += 1
        total_pts = max(len(series_out), 1)
        aqi_dist = [
            {
                "category": c,
                "count": counts[c],
                "pct": round(100.0 * counts[c] / total_pts, 2),
            }
            for c in cats
        ]

        return {
            "station_id": station_id,
            "station_name": station_name,
            "days": int(days),
            "granularity": granularity,
            "series": series_out,
            "diurnal_profile": diurnal_out,
            "zone_breakdown": zone_out,
            "aqi_distribution": aqi_dist,
            "correlations": correlations,
        }

    def optimize(
        self,
        max_budget_inr_crore: float,
        max_mobility_loss_pct: float,
        pop_size: int = 70,
        n_gen: int = 80,
    ) -> dict[str, Any]:
        return optimize_policy_portfolios(
            max_budget_inr_crore=max_budget_inr_crore,
            max_mobility_loss_pct=max_mobility_loss_pct,
            pop_size=pop_size,
            n_gen=n_gen,
            ctx=self.sim_ctx,
        )

    def generate_policy_brief(
        self,
        policy: PolicyPortfolio,
        max_budget_inr_crore: float = 4500.0,
        max_mobility_loss_pct: float = 20.0,
        station_id: str | None = "DL_ANAND_VIHAR",
        fmt: str = "html",
    ) -> tuple[str, str, str]:
        sim = self.simulate(policy)
        opt = self.optimize(
            max_budget_inr_crore=max_budget_inr_crore,
            max_mobility_loss_pct=max_mobility_loss_pct,
            pop_size=50,
            n_gen=50,
        )
        grap = self.get_grap_alerts()
        target_sid = station_id if (station_id and station_id in self.station_lookup) else "DL_ANAND_VIHAR"
        fc = self.get_forecast(target_sid, pollutant="pm2_5")
        ex = self.get_explain(target_sid)
        brief = build_policy_brief_payload(
            simulation=sim,
            optimization=opt,
            grap_alerts=grap,
            station_forecast=fc,
            station_explain=ex,
            data_source_summary=self._get_data_source_summary(),
        )
        return render_policy_brief(brief, fmt=fmt)

    def refresh_data(self, past_days: int = 90, forecast_days: int = 3) -> dict[str, Any]:
        """Re-run Week 1 Open-Meteo ingestion + optional OpenAQ v3 blend + spatial wind-graph update."""
        with self._lock:
            api_key = os.getenv("OPENAQ_API_KEY", "").strip()
            aq_df, weather_df = fetch_open_meteo_series(past_days=past_days, forecast_days=forecast_days)
            openaq_df = fetch_openaq_snapshot(api_key)
            stations_df = pd.DataFrame(get_stations_records())
            env_df = clean_and_engineer(aq_df, weather_df)
            env_df, blend_summary = apply_openaq_blend_if_configured(env_df, stations_df, api_key)
            self.openaq_blend_summary = blend_summary
            persist_outputs(stations_df, env_df, openaq_df)

            dist_km, bearing_deg = haversine_matrix(
                stations_df["latitude"].to_numpy(),
                stations_df["longitude"].to_numpy(),
            )
            pois_df = fetch_osm_sensitive_pois()
            enriched_stations = compute_equity_weights(stations_df, pois_df)
            enriched_stations = preserve_vegetation_columns(enriched_stations, PROCESSED_DIR / "delhi_stations.parquet")
            enriched_stations = preserve_uhi_columns(enriched_stations, PROCESSED_DIR / "delhi_stations.parquet")
            static_edges = build_static_edges(enriched_stations, dist_km, bearing_deg)
            latest_edges = compute_latest_wind_edges(static_edges, env_df)

            stations_path = PROCESSED_DIR / "delhi_stations.parquet"
            enriched_stations.to_parquet(stations_path, index=False)
            static_edges.to_parquet(PROCESSED_DIR / "delhi_graph_edges.parquet", index=False)
            latest_edges.to_parquet(PROCESSED_DIR / "delhi_latest_wind_edges.parquet", index=False)

            con = duckdb.connect(str(DUCKDB_PATH))
            try:
                con.execute("CREATE OR REPLACE TABLE stations AS SELECT * FROM read_parquet(?)", [str(stations_path)])
                con.execute("CREATE OR REPLACE TABLE graph_edges AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "delhi_graph_edges.parquet")])
                con.execute("CREATE OR REPLACE TABLE latest_wind_edges AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "delhi_latest_wind_edges.parquet")])
            finally:
                con.close()

            self.reload()
            hist = env_df[env_df["is_forecast_horizon"] == 0]
            return {
                "status": "refreshed",
                "total_rows": int(len(env_df)),
                "stations_count": int(len(enriched_stations)),
                "edges_count": int(len(static_edges)),
                "latest_observed_ts": str(self.latest_observed_ts),
                "historical_mean_pm25": round(float(hist["pm2_5"].mean()), 2),
            }

    def _deterministic_grounded_reply(self, message: str, facts: dict[str, Any]) -> str:
        """Synthesize a structured, zero-hallucination answer strictly from tool outputs."""
        city = facts["city_summary"]
        parts = [
            f"Delhi NCT Snapshot ({facts['latest_observed_ts']}): "
            f"city mean PM2.5 is {city['mean_pm25']} ug/m3 (hotspot: {city['hotspot_station']} at {city['max_pm25']} ug/m3), "
            f"equity-weighted exposure is {city['equity_weighted_pm25']} ug/m3, "
            f"and baseline sectoral GHG emissions are {city['baseline_co2e_tonnes_day']} tonnes CO2e/day "
            f"({city['baseline_annualized_mt_co2e']} MtCO2e/yr)."
        ]

        if "station_forecast" in facts:
            fc = facts["station_forecast"]
            st = fc["station"]
            h24, h48, h72 = fc["key_horizons"]
            parts.append(
                f"\n\nForecast for {st['name']} ({st['zone_type']}, equity_weight={st['equity_weight']}, "
                f"schools_2.5km={st['schools_within_2_5km']}, hospitals_2.5km={st['hospitals_within_2_5km']}): "
                f"+24h={h24['ensemble_pm25']} ug/m3 (90% CI [{h24['lower_90']}, {h24['upper_90']}]), "
                f"+48h={h48['ensemble_pm25']} [{h48['lower_90']}, {h48['upper_90']}], "
                f"+72h={h72['ensemble_pm25']} [{h72['lower_90']}, {h72['upper_90']}] "
                f"vs Persistence={h24['persistence_pm25']} ug/m3."
            )

        if "station_explain" in facts:
            ex = facts["station_explain"]
            d24 = ex.get("local_shap_by_horizon", {}).get("+24h", {}).get("top_drivers", [])[:3]
            if d24:
                drv_txt = ", ".join(f"{d['label']} ({d['shap_value']:+.2f} ug/m3)" for d in d24)
                parts.append(f"\n\nTop +24h SHAP drivers: {drv_txt}.")
            upw = ex.get("upwind_contributors", [])[:3]
            if upw:
                upw_txt = ", ".join(
                    f"{u['source_name']} (PM2.5={u['source_pm25']}, weight={u['wind_edge_weight']:.3f})"
                    for u in upw
                )
                parts.append(f" Top upwind contributors: {upw_txt}.")

        if "simulation" in facts:
            sim = facts["simulation"]
            parts.append(
                f"\n\nWhat-If Simulation: CO2e drops by {sim['co2e_reduction_tonnes_day']} t/day "
                f"({sim['co2e_reduction_pct']}%), equity-weighted PM2.5 shifts by {sim['equity_weighted_pm25_delta']:+.2f} ug/m3 "
                f"(to {sim['simulated_equity_weighted_pm25']} ug/m3), UHI cools by -{sim.get('uhi_cooling_c', 0):.2f} C, "
                f"at INR {sim['annual_cost_inr_crore']} Cr/yr and {sim['mobility_loss_pct']}% mobility impact."
            )
            he = sim.get("health_equity_impact")
            if he:
                parts.append(
                    f" Public-Health Proxy: {he['residents_moved_cleaner_tier']:,} residents move to a cleaner AQI tier, "
                    f"{he['schools_moved_below_poor']} schools & {he['hospitals_moved_below_poor']} hospitals drop <=200 AQI, "
                    f"equity benefit ratio {he['equity_benefit_ratio']:.2f}x, "
                    f"and ~{he['estimated_avoided_acute_er_visits_yr']:,} avoided acute ER visits/yr."
                )

        if "trends_summary" in facts:
            tr = facts["trends_summary"]
            corr = tr["correlations"]
            parts.append(
                f"\n\nHistorical Trends ({tr['station_name']}, {tr['days']}d): "
                f"PM2.5 correlates with BLH (r={corr['boundary_layer_height']:.3f}), "
                f"wind speed (r={corr['wind_speed_10m']:.3f}), and ventilation index (r={corr['ventilation_index']:.3f})."
            )

        if "grap_alerts" in facts:
            ga = facts["grap_alerts"]
            parts.append(
                f"\n\nCAQM GRAP Early Warning: current stage is {ga['current_grap_stage']} "
                f"(city mean AQI {ga['city_mean_current_aqi']}), 72h expected peak is {ga['forecast_peak_grap_stage']} "
                f"({ga['city_peak_expected_aqi']}), 90% upper-bound trigger is {ga['forecast_upper_grap_stage']} "
                f"({ga['city_peak_upper_90_aqi']}). {ga['early_warning_count']} stations carry active/early-warning alerts "
                f"({ga['uncertainty_escalated_count']} escalated by conformal uncertainty), exposing "
                f"{ga['total_exposed_schools_2_5km']} schools and {ga['total_exposed_hospitals_2_5km']} hospitals."
            )

        if "optimization" in facts:
            opt = facts["optimization"]
            b = opt["bundles"]
            bal = b["Balanced"]
            eq = b["Max-Equity"]
            parts.append(
                f"\n\nNSGA-II Pareto Recommendations (budget <= INR {opt['constraints']['max_budget_inr_crore']} Cr, "
                f"mobility <= {opt['constraints']['max_mobility_loss_pct']}%): "
                f"Balanced cuts CO2e by {bal['co2e_reduction_pct']}% and equity PM2.5 by {bal['equity_weighted_pm25_delta']} ug/m3 "
                f"(INR {bal['annual_cost_inr_crore']} Cr); Max-Equity cuts equity PM2.5 by {eq['equity_weighted_pm25_delta']} ug/m3 "
                f"and CO2e by {eq['co2e_reduction_pct']}% (INR {eq['annual_cost_inr_crore']} Cr)."
            )

        return "".join(parts)

    def _call_external_llm(
        self,
        message: str,
        facts: dict[str, Any],
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, str] | None:
        system_prompt = (
            "You are AtmosTwin AI's grounded urban environmental policy assistant for Delhi NCT. "
            "Answer concisely using ONLY the verified numbers in the JSON tool context below. "
            "Never invent, extrapolate, or modify any metric, station value, CO2e figure, or SHAP score. "
            "Keep PM2.5 (ug/m3) and CO2e (tonnes/day) scientifically separate."
        )
        user_content = f"Question: {message}\n\nVerified Tool Context JSON:\n{json.dumps(facts, indent=2)}"
        trimmed_hist = (history or [])[-8:]

        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"
                contents = [
                    {
                        "role": "model" if h.get("role") == "assistant" else "user",
                        "parts": [{"text": str(h.get("content", ""))}],
                    }
                    for h in trimmed_hist
                ]
                contents.append({"role": "user", "parts": [{"text": user_content}]})
                payload = {
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents,
                    "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700},
                }
                with httpx.Client(timeout=25.0) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                return text.strip(), "gemini"
            except Exception:
                pass

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key:
            try:
                url = "https://api.groq.com/openai/v1/chat/completions"
                headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
                messages = [{"role": "system", "content": system_prompt}]
                for h in trimmed_hist:
                    role = "assistant" if h.get("role") == "assistant" else "user"
                    messages.append({"role": role, "content": str(h.get("content", ""))})
                messages.append({"role": "user", "content": user_content})
                payload = {
                    "model": "llama-3.3-70b-versatile",
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": 700,
                }
                with httpx.Client(timeout=25.0) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
                return text.strip(), "groq"
            except Exception:
                pass

        return None

    def _detect_mentioned_station(self, text_lower: str, fallback_sid: str) -> str:
        for sid, meta in self.station_lookup.items():
            nm = str(meta.get("name", "")).lower()
            if nm and nm in text_lower:
                return sid
            if sid.lower() in text_lower:
                return sid
        return fallback_sid

    def chat(
        self,
        message: str,
        station_id: str | None = "DL_ANAND_VIHAR",
        policy: PolicyPortfolio | None = None,
        max_budget_inr_crore: float | None = None,
        max_mobility_loss_pct: float | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        stations_payload = self.get_stations()
        tool_calls = ["get_stations"]
        hist_list = list(history or [])
        facts: dict[str, Any] = {
            "latest_observed_ts": stations_payload["latest_observed_ts"],
            "city_summary": stations_payload["city_summary"],
            "data_source_summary": stations_payload.get("data_source_summary", {}),
            "history_turns_used": len(hist_list),
        }

        q_lower = message.lower()
        combined_lower = " ".join([h.get("content", "") for h in hist_list[-4:]] + [message]).lower()
        base_sid = station_id if (station_id and station_id in self.station_lookup) else "DL_ANAND_VIHAR"
        target_sid = self._detect_mentioned_station(q_lower, base_sid)

        if target_sid:
            fc = self.get_forecast(target_sid)
            ex = self.get_explain(target_sid)
            tool_calls.extend(["get_forecast", "get_explain"])
            facts["station_forecast"] = {
                "station": fc["station"],
                "origin_ts": fc["origin_ts"],
                "key_horizons": fc["key_horizons"],
            }
            facts["station_explain"] = {
                "local_shap_by_horizon": ex["local_shap_by_horizon"],
                "upwind_contributors": ex["upwind_contributors"][:4],
            }

        if policy is not None or any(
            kw in combined_lower for kw in ("simulat", "what-if", "what if", "tree", "ev ", "diesel", "solar", "health", "er visit", "uhi", "ndvi")
        ):
            sim = self.simulate(policy or PolicyPortfolio())
            tool_calls.append("simulate_what_if")
            facts["simulation"] = {k: v for k, v in sim.items() if k != "station_impacts"}

        if any(kw in combined_lower for kw in ("grap", "alert", "warning", "caqm", "severe", "stage", "school", "hospital")):
            ga = self.get_grap_alerts()
            tool_calls.append("get_grap_alerts")
            facts["grap_alerts"] = {
                k: v for k, v in ga.items() if k not in ("alerts", "presets")
            }
            facts["grap_alerts"]["top_alerts"] = ga["alerts"][:5]

        if any(kw in combined_lower for kw in ("trend", "history", "historical", "season", "diurnal", "inversion", "month", "correlation", "blh", "past")):
            tr = self.get_history_trends(station_id=target_sid, days=30, granularity="daily")
            tool_calls.append("get_history_trends")
            facts["trends_summary"] = {
                "station_name": tr["station_name"],
                "days": tr["days"],
                "correlations": tr["correlations"],
                "zone_breakdown": tr["zone_breakdown"],
                "aqi_distribution": tr["aqi_distribution"],
            }

        if max_budget_inr_crore is not None or max_mobility_loss_pct is not None or any(
            kw in combined_lower for kw in ("optim", "pareto", "budget", "bundle", "equity", "policy", "recommend", "cost", "mobility", "brief", "report")
        ):
            opt = self.optimize(
                max_budget_inr_crore=max_budget_inr_crore or 4500.0,
                max_mobility_loss_pct=max_mobility_loss_pct or 20.0,
                pop_size=50,
                n_gen=50,
            )
            tool_calls.append("optimize_policy_portfolios")
            facts["optimization"] = {
                "constraints": opt["constraints"],
                "bundles": {
                    name: {k: v for k, v in b.items() if k != "station_impacts"}
                    for name, b in opt["bundles"].items()
                },
            }

        llm_res = self._call_external_llm(message, facts, history=hist_list)
        if llm_res is not None:
            reply, provider = llm_res
        else:
            reply = self._deterministic_grounded_reply(message, facts)
            provider = "deterministic_fallback"

        return {
            "reply": reply,
            "provider": provider,
            "station_id": target_sid,
            "tool_calls_used": tool_calls,
            "grounded_facts": facts,
        }
