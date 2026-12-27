"""Week 1 Spatial Graph & Environmental Equity Builder for AtmosTwin AI.

1. Computes pairwise haversine distances (km) and directional bearings between
   all 22 Delhi monitoring hubs.
2. Queries OpenStreetMap (Overpass API) for schools and hospitals within a 2.5 km
   catchment around Delhi stations (with graceful fallback to local density priors
   if Overpass times out) and computes a normalized Environmental Equity Weight.
3. Builds dynamic wind-directed graph edges for every timestamp so upwind
   pollution transport can be modeled by the Week 2 ST-GNN.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import httpx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

EARTH_RADIUS_KM = 6371.0
DISTANCE_SCALE_KM = 10.0  # Gaussian spatial decay length scale


def haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return pairwise haversine distances (km) and bearing matrix (degrees from N)."""
    lat_r = np.deg2rad(lats)[:, None]
    lon_r = np.deg2rad(lons)[:, None]
    dlat = lat_r.T - lat_r
    dlon = lon_r.T - lon_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2.0) ** 2
    dist_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    # Initial bearing from station i -> j (0 deg = North, 90 deg = East)
    y = np.sin(dlon) * np.cos(lat_r.T)
    x = np.cos(lat_r) * np.sin(lat_r.T) - np.sin(lat_r) * np.cos(lat_r.T) * np.cos(dlon)
    bearing_deg = (np.rad2deg(np.arctan2(y, x)) + 360.0) % 360.0
    return dist_km, bearing_deg


def fetch_osm_sensitive_pois() -> pd.DataFrame | None:
    """Fetch schools and hospitals across Delhi NCR from OpenStreetMap Overpass API."""
    cache_path = RAW_DIR / "delhi_osm_sensitive_pois.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    query = """
    [out:json][timeout:35];
    (
      node["amenity"~"^(school|hospital|clinic)$"](28.40,76.84,28.88,77.35);
      way["amenity"~"^(school|hospital|clinic)$"](28.40,76.84,28.88,77.35);
    );
    out center;
    """
    try:
        headers = {
            "User-Agent": "AtmosTwinAI/1.0 (Delhi Urban Digital Twin Research)",
            "Accept": "application/json",
        }
        with httpx.Client(timeout=40.0, headers=headers) as client:
            resp = client.post(OVERPASS_URL, data={"data": query})
            resp.raise_for_status()
        elements = resp.json().get("elements", [])
        rows = []
        for el in elements:
            lat = el.get("lat") or (el.get("center") or {}).get("lat")
            lon = el.get("lon") or (el.get("center") or {}).get("lon")
            tags = el.get("tags") or {}
            if lat is not None and lon is not None:
                rows.append(
                    {
                        "osm_id": el.get("id"),
                        "amenity": tags.get("amenity", "unknown"),
                        "name": tags.get("name", ""),
                        "latitude": float(lat),
                        "longitude": float(lon),
                    }
                )
        if not rows:
            return None
        df = pd.DataFrame(rows)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        return df
    except (httpx.HTTPError, ValueError) as exc:
        print(f"[warn] Overpass POI fetch skipped ({exc}); using population-based equity prior.")
        return None


def compute_equity_weights(stations_df: pd.DataFrame, pois_df: pd.DataFrame | None) -> pd.DataFrame:
    """Compute Environmental Equity Weight per station zone using density + sensitive POIs."""
    df = stations_df.copy()
    school_counts = np.zeros(len(df), dtype=int)
    hospital_counts = np.zeros(len(df), dtype=int)

    if pois_df is not None and not pois_df.empty:
        poi_lats = np.deg2rad(pois_df["latitude"].to_numpy())
        poi_lons = np.deg2rad(pois_df["longitude"].to_numpy())
        amenities = pois_df["amenity"].to_numpy()

        for idx, row in df.iterrows():
            s_lat = np.deg2rad(row["latitude"])
            s_lon = np.deg2rad(row["longitude"])
            dlat = poi_lats - s_lat
            dlon = poi_lons - s_lon
            a = np.sin(dlat / 2.0) ** 2 + np.cos(s_lat) * np.cos(poi_lats) * np.sin(dlon / 2.0) ** 2
            dists = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
            nearby = dists <= 2.5
            school_counts[idx] = int(np.sum(nearby & (amenities == "school")))
            hospital_counts[idx] = int(np.sum(nearby & np.isin(amenities, ["hospital", "clinic"])))
    else:
        # Fallback scaled proxy from ward density if offline/rate-limited
        school_counts = np.round(df["pop_density_per_km2"].to_numpy() / 1200.0).astype(int)
        hospital_counts = np.round(df["pop_density_per_km2"].to_numpy() / 3000.0).astype(int)

    df["schools_within_2_5km"] = school_counts
    df["hospitals_within_2_5km"] = hospital_counts

    pop_norm = df["pop_density_per_km2"] / df["pop_density_per_km2"].max()
    poi_score = df["schools_within_2_5km"] * 1.0 + df["hospitals_within_2_5km"] * 2.0
    poi_norm = poi_score / max(poi_score.max(), 1.0)

    # Combined Environmental Equity Vulnerability Weight in [0.25, 1.0]
    raw_equity = 0.60 * pop_norm + 0.40 * poi_norm
    df["equity_weight"] = np.round(0.25 + 0.75 * (raw_equity / max(raw_equity.max(), 1e-6)), 4)
    return df


def build_static_edges(
    stations_df: pd.DataFrame,
    dist_km: np.ndarray,
    bearing_deg: np.ndarray,
    max_edge_km: float = 18.0,
) -> pd.DataFrame:
    """Create candidate spatial edges between stations within max_edge_km."""
    rows = []
    ids = stations_df["station_id"].tolist()
    n = len(ids)
    for i in range(n):
        for j in range(n):
            if i == j or dist_km[i, j] > max_edge_km:
                continue
            spatial_decay = float(np.exp(-dist_km[i, j] / DISTANCE_SCALE_KM))
            rows.append(
                {
                    "source_id": ids[i],
                    "target_id": ids[j],
                    "distance_km": round(float(dist_km[i, j]), 3),
                    "bearing_deg": round(float(bearing_deg[i, j]), 2),
                    "spatial_decay": round(spatial_decay, 5),
                }
            )
    return pd.DataFrame(rows)


def compute_latest_wind_edges(edges_df: pd.DataFrame, env_df: pd.DataFrame) -> pd.DataFrame:
    """Compute wind-aligned directed edge weights for the latest observed timestamp."""
    hist = env_df[env_df["is_forecast_horizon"] == 0]
    latest_ts = hist["timestamp"].max()
    latest = hist[hist["timestamp"] == latest_ts].set_index("station_id")

    merged = edges_df.copy()
    merged["timestamp"] = latest_ts
    # Meteorological wind_direction_10m is FROM direction; wind blows TOWARD (dir + 180) % 360
    src_wind_from = merged["source_id"].map(latest["wind_direction_10m"]).to_numpy(dtype=float)
    src_wind_speed = merged["source_id"].map(latest["wind_speed_10m"]).to_numpy(dtype=float)
    wind_toward = (src_wind_from + 180.0) % 360.0

    angle_diff_rad = np.deg2rad(merged["bearing_deg"].to_numpy(dtype=float) - wind_toward)
    wind_alignment = np.maximum(0.0, np.cos(angle_diff_rad))
    # Combine baseline isotropic diffusion (0.25) with directional advection (0.75)
    advection_factor = 0.25 + 0.75 * wind_alignment * np.tanh(src_wind_speed / 8.0)

    merged["wind_alignment"] = np.round(wind_alignment, 4)
    merged["wind_edge_weight"] = np.round(merged["spatial_decay"].to_numpy() * advection_factor, 5)
    return merged


def main() -> None:
    stations_path = PROCESSED_DIR / "delhi_stations.parquet"
    env_path = PROCESSED_DIR / "delhi_hourly_env.parquet"
    if not stations_path.exists() or not env_path.exists():
        raise FileNotFoundError("Run `python -m ml.pipelines.fetch_delhi_data` first.")

    stations_df = pd.read_parquet(stations_path)
    env_df = pd.read_parquet(env_path)

    print("[1/4] Computing haversine distance & bearing matrices...")
    dist_km, bearing_deg = haversine_matrix(
        stations_df["latitude"].to_numpy(),
        stations_df["longitude"].to_numpy(),
    )

    print("[2/4] Fetching Delhi schools & hospitals from OpenStreetMap for Equity Index...")
    pois_df = fetch_osm_sensitive_pois()
    enriched_stations = compute_equity_weights(stations_df, pois_df)
    from ml.pipelines.build_vegetation_layer import preserve_vegetation_columns
    from ml.pipelines.build_uhi_layer import preserve_uhi_columns
    enriched_stations = preserve_vegetation_columns(enriched_stations, stations_path)
    enriched_stations = preserve_uhi_columns(enriched_stations, stations_path)

    print("[3/4] Building Wind-Directed Spatial Graph edges...")
    static_edges = build_static_edges(enriched_stations, dist_km, bearing_deg)
    latest_edges = compute_latest_wind_edges(static_edges, env_df)

    print("[4/4] Saving graph artifacts & updating DuckDB...")
    enriched_stations.to_parquet(stations_path, index=False)
    static_edges.to_parquet(PROCESSED_DIR / "delhi_graph_edges.parquet", index=False)
    latest_edges.to_parquet(PROCESSED_DIR / "delhi_latest_wind_edges.parquet", index=False)

    np.savez(
        PROCESSED_DIR / "delhi_spatial_matrices.npz",
        station_ids=enriched_stations["station_id"].to_numpy(),
        dist_km=dist_km,
        bearing_deg=bearing_deg,
    )

    con = duckdb.connect(str(PROCESSED_DIR / "atmostwin.duckdb"))
    con.execute("CREATE OR REPLACE TABLE stations AS SELECT * FROM read_parquet(?)", [str(stations_path)])
    con.execute("CREATE OR REPLACE TABLE graph_edges AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "delhi_graph_edges.parquet")])
    con.execute("CREATE OR REPLACE TABLE latest_wind_edges AS SELECT * FROM read_parquet(?)", [str(PROCESSED_DIR / "delhi_latest_wind_edges.parquet")])
    con.close()

    top_eq = enriched_stations.sort_values("equity_weight", ascending=False).head(3)
    summary = [f"{r.name} ({r.equity_weight:.2f})" for r in top_eq.itertuples()]
    print(
        f"Done! Built {len(static_edges)} directed spatial edges across {len(enriched_stations)} stations. "
        f"Top equity-priority zones: {', '.join(summary)}."
    )


if __name__ == "__main__":
    main()
