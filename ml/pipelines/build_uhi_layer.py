"""Urban Heat Island (Surface Temperature / LST) Layer Builder (Module 7).

1. Fetches real Delhi hourly `soil_temperature_0cm`, `temperature_2m`, and
   `shortwave_radiation` across all 22 monitoring hubs from Open-Meteo
   (with clean fallback to `temperature_2m` in `delhi_hourly_env.parquet`).
2. Computes calibrated daytime Land Surface Temperature (`surface_temp_c`) and
   Urban Heat Island intensity (`uhi_intensity_c`, delta-T in deg C relative to
   rural/background baseline hubs `DL_NAJAFGARH` and `DL_MANDIR_MARG`), using
   each hub's imperviousness (`1 - ndvi_score`), `traffic_intensity_index`,
   and `zone_type`.
3. Classifies `heat_risk_tier` (`Cool`, `Moderate`, `Elevated`, `Severe UHI`),
   computes empirical Pearson correlation between `ndvi_score` and
   `uhi_intensity_c`, and builds an IDW-interpolated spatial grid saved to
   `data/processed/delhi_uhi_grid.json`.
4. Enriches `data/processed/delhi_stations.parquet` and `atmostwin.duckdb`
   (`stations` table) with `surface_temp_c`, `uhi_intensity_c`, and
   `heat_risk_tier`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np
import pandas as pd

from ml.pipelines.delhi_stations import DELHI_STATIONS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STATIONS_PATH = PROCESSED_DIR / "delhi_stations.parquet"
ENV_PATH = PROCESSED_DIR / "delhi_hourly_env.parquet"
DUCKDB_PATH = PROCESSED_DIR / "atmostwin.duckdb"
UHI_GRID_OUT_PATH = PROCESSED_DIR / "delhi_uhi_grid.json"

OPEN_METEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
UHI_WEATHER_VARS = ["soil_temperature_0cm", "temperature_2m", "shortwave_radiation"]
BASELINE_STATION_IDS = ("DL_NAJAFGARH", "DL_MANDIR_MARG")

# Anthropogenic heat + urban canyon LST offset (deg C) by zone type
ZONE_HEAT_OFFSET_C: dict[str, float] = {
    "background": 0.00,
    "residential": 0.75,
    "commercial": 1.45,
    "traffic_hub": 1.65,
    "industrial": 2.10,
}


def classify_heat_risk_tier(uhi_c: float) -> str:
    if uhi_c < 0.75:
        return "Cool"
    if uhi_c < 2.0:
        return "Moderate"
    if uhi_c < 3.5:
        return "Elevated"
    return "Severe UHI"


def fetch_open_meteo_surface_temps(past_days: int = 14) -> tuple[pd.DataFrame | None, str]:
    """Fetch hourly soil_temperature_0cm, temperature_2m, shortwave_radiation for Delhi hubs."""
    latitudes = ",".join(f"{s.latitude:.4f}" for s in DELHI_STATIONS)
    longitudes = ",".join(f"{s.longitude:.4f}" for s in DELHI_STATIONS)
    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "hourly": ",".join(UHI_WEATHER_VARS),
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "Asia/Kolkata",
    }
    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.get(OPEN_METEO_WEATHER_URL, params=params)
            resp.raise_for_status()
        payload = resp.json()
        records = payload if isinstance(payload, list) else [payload]

        rows: list[dict[str, Any]] = []
        for station, item in zip(DELHI_STATIONS, records):
            hourly = item.get("hourly") or {}
            timestamps = hourly.get("time") or []
            if not timestamps:
                continue
            df_st = pd.DataFrame(
                {
                    "station_id": station.station_id,
                    "timestamp": pd.to_datetime(timestamps),
                    "soil_temperature_0cm": pd.to_numeric(hourly.get("soil_temperature_0cm"), errors="coerce"),
                    "temperature_2m": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
                    "shortwave_radiation": pd.to_numeric(hourly.get("shortwave_radiation"), errors="coerce"),
                }
            )
            # Use daytime peak overpass hours (12:00-16:00 IST) for LST/UHI thermal contrast
            daytime = df_st[df_st["timestamp"].dt.hour.between(12, 16)]
            if daytime.empty:
                daytime = df_st
            rows.append(
                {
                    "station_id": station.station_id,
                    "soil_temp_0cm_c": float(daytime["soil_temperature_0cm"].mean()),
                    "air_temp_2m_c": float(daytime["temperature_2m"].mean()),
                    "shortwave_radiation_wm2": float(daytime["shortwave_radiation"].mean()),
                }
            )
        if len(rows) == len(DELHI_STATIONS):
            out = pd.DataFrame(rows)
            if out["soil_temp_0cm_c"].notna().all():
                return out, "open_meteo_lst_live"
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        print(f"[warn] Open-Meteo surface temp fetch skipped ({exc}); using delhi_hourly_env.parquet fallback.")

    return None, "env_parquet_fallback"


def _fallback_temps_from_env(stations_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daytime peak air temp baseline from existing delhi_hourly_env.parquet."""
    if not ENV_PATH.exists():
        raise FileNotFoundError("Missing delhi_hourly_env.parquet for UHI fallback.")
    env_df = pd.read_parquet(ENV_PATH)
    env_df["timestamp"] = pd.to_datetime(env_df["timestamp"])
    hist = env_df[env_df["is_forecast_horizon"] == 0]
    daytime = hist[hist["timestamp"].dt.hour.between(12, 16)]
    if daytime.empty:
        daytime = hist
    grp = daytime.groupby("station_id")["temperature_2m"].mean().reindex(stations_df["station_id"])
    air_vals = grp.fillna(grp.median()).to_numpy(dtype=float)
    # Typical midday clear-sky skin-air difference over Delhi soils (~+4.5 C)
    return pd.DataFrame(
        {
            "station_id": stations_df["station_id"].to_numpy(),
            "soil_temp_0cm_c": air_vals + 4.5,
            "air_temp_2m_c": air_vals,
            "shortwave_radiation_wm2": np.full(len(stations_df), 450.0, dtype=float),
        }
    )


def compute_station_uhi(stations_df: pd.DataFrame, temp_df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Compute surface_temp_c, uhi_intensity_c, heat_risk_tier, baseline LST, and NDVI-UHI r."""
    df = stations_df.copy()
    merged = df.merge(temp_df, on="station_id", how="left")

    if "ndvi_score" in merged.columns and merged["ndvi_score"].notna().all():
        ndvi = merged["ndvi_score"].to_numpy(dtype=float)
    else:
        ndvi = np.full(len(merged), 0.15, dtype=float)

    imperviousness = np.clip(1.0 - ndvi, 0.22, 0.92)
    traffic_idx = merged["traffic_intensity_index"].to_numpy(dtype=float)
    zone_offset = merged["zone_type"].map(ZONE_HEAT_OFFSET_C).fillna(0.8).to_numpy(dtype=float)

    soil_temp = merged["soil_temp_0cm_c"].to_numpy(dtype=float)
    air_temp = merged["air_temp_2m_c"].to_numpy(dtype=float)
    rad = merged["shortwave_radiation_wm2"].fillna(450.0).to_numpy(dtype=float)
    rad_scale = np.clip(rad / 450.0, 0.75, 1.35)

    # Blend 75% soil skin temp + 25% 2m air temp to stabilize gridcell outliers, then add sub-grid urban skin heating
    skin_base = np.where(np.isfinite(soil_temp), 0.75 * soil_temp + 0.25 * air_temp, air_temp + 3.5)
    urban_delta = rad_scale * (
        3.2 * (imperviousness - 0.68)
        + 1.45 * traffic_idx
        + zone_offset
    )
    surface_temp = skin_base + urban_delta

    # Baseline rural/background reference from DL_NAJAFGARH and DL_MANDIR_MARG
    base_mask = merged["station_id"].isin(BASELINE_STATION_IDS).to_numpy()
    baseline_lst_c = float(surface_temp[base_mask].mean()) if np.any(base_mask) else float(np.percentile(surface_temp, 10))
    uhi_intensity = surface_temp - baseline_lst_c

    df["surface_temp_c"] = np.round(surface_temp, 2)
    df["uhi_intensity_c"] = np.round(uhi_intensity, 2)
    df["heat_risk_tier"] = [classify_heat_risk_tier(float(u)) for u in df["uhi_intensity_c"]]

    if np.std(ndvi) > 1e-6 and np.std(df["uhi_intensity_c"]) > 1e-6:
        corr = float(np.corrcoef(ndvi, df["uhi_intensity_c"].to_numpy(dtype=float))[0, 1])
    else:
        corr = 0.0
    return df, round(baseline_lst_c, 2), round(corr, 4)


def build_interpolated_uhi_grid(
    enriched_df: pd.DataFrame,
    grid_rows: int = 24,
    grid_cols: int = 24,
    power: float = 2.2,
    smoothing_deg: float = 0.015,
) -> list[dict[str, float]]:
    """IDW-interpolate surface_temp_c and uhi_intensity_c across Delhi NCR bounding box."""
    lats = np.linspace(28.48, 28.85, grid_rows)
    lons = np.linspace(76.91, 77.34, grid_cols)

    s_lat = enriched_df["latitude"].to_numpy(dtype=float)
    s_lon = enriched_df["longitude"].to_numpy(dtype=float)
    s_lst = enriched_df["surface_temp_c"].to_numpy(dtype=float)
    s_uhi = enriched_df["uhi_intensity_c"].to_numpy(dtype=float)

    points: list[dict[str, float]] = []
    for lat in lats:
        for lon in lons:
            dlat = (s_lat - lat)
            dlon = (s_lon - lon) * np.cos(np.deg2rad(lat))
            dist = np.sqrt(dlat * dlat + dlon * dlon + smoothing_deg * smoothing_deg)
            w = 1.0 / np.power(dist, power)
            w_sum = float(w.sum())
            points.append(
                {
                    "lat": round(float(lat), 5),
                    "lon": round(float(lon), 5),
                    "surface_temp_c": round(float(np.dot(w, s_lst) / w_sum), 2),
                    "uhi_intensity_c": round(float(np.dot(w, s_uhi) / w_sum), 2),
                }
            )
    return points


def preserve_uhi_columns(
    stations_df: pd.DataFrame,
    existing_stations_path: Path = STATIONS_PATH,
) -> pd.DataFrame:
    """Preserve `surface_temp_c`, `uhi_intensity_c`, and `heat_risk_tier` on refresh."""
    cols = ("surface_temp_c", "uhi_intensity_c", "heat_risk_tier")
    df = stations_df.copy()
    if all(c in df.columns for c in cols) and all(df[c].notna().all() for c in cols):
        return df

    uhi_map: pd.DataFrame | None = None
    if existing_stations_path.exists():
        prev = pd.read_parquet(existing_stations_path)
        if {"station_id", *cols}.issubset(prev.columns):
            uhi_map = prev[["station_id", *cols]].drop_duplicates("station_id")

    if uhi_map is None and UHI_GRID_OUT_PATH.exists():
        try:
            payload = json.loads(UHI_GRID_OUT_PATH.read_text(encoding="utf-8"))
            st_list = payload.get("stations") or []
            if st_list:
                uhi_map = pd.DataFrame(st_list)[["station_id", *cols]]
        except (OSError, ValueError, KeyError):
            pass

    if uhi_map is not None:
        df = df.drop(columns=[c for c in cols if c in df.columns])
        df = df.merge(uhi_map, on="station_id", how="left")
    return df


def main() -> None:
    if not STATIONS_PATH.exists():
        raise FileNotFoundError("Run `python -m ml.pipelines.fetch_delhi_data` first.")

    stations_df = pd.read_parquet(STATIONS_PATH)

    print("[1/4] Fetching Delhi surface temperature (soil_temperature_0cm, temp_2m, radiation) from Open-Meteo...")
    temp_df, source = fetch_open_meteo_surface_temps(past_days=14)
    if temp_df is None:
        temp_df = _fallback_temps_from_env(stations_df)
    print(f"      Source: {source}")

    print("[2/4] Computing calibrated Land Surface Temperature (LST), UHI delta-T & risk tiers...")
    enriched, baseline_lst_c, ndvi_uhi_corr = compute_station_uhi(stations_df, temp_df)

    print("[3/4] Interpolating Delhi spatial UHI thermal grid (24x24 IDW)...")
    grid_points = build_interpolated_uhi_grid(enriched)

    hottest_row = enriched.sort_values("uhi_intensity_c", ascending=False).iloc[0]
    coolest_row = enriched.sort_values("uhi_intensity_c", ascending=True).iloc[0]
    tier_counts = enriched["heat_risk_tier"].value_counts().to_dict()

    station_records = [
        {
            "station_id": r.station_id,
            "name": r.name,
            "zone_type": r.zone_type,
            "latitude": float(r.latitude),
            "longitude": float(r.longitude),
            "ndvi_score": round(float(r.ndvi_score), 3) if hasattr(r, "ndvi_score") and pd.notna(r.ndvi_score) else None,
            "green_cover_pct": round(float(r.green_cover_pct), 2) if hasattr(r, "green_cover_pct") and pd.notna(r.green_cover_pct) else None,
            "surface_temp_c": float(r.surface_temp_c),
            "uhi_intensity_c": float(r.uhi_intensity_c),
            "heat_risk_tier": str(r.heat_risk_tier),
        }
        for r in enriched.sort_values("uhi_intensity_c", ascending=False).itertuples()
    ]

    uhi_payload = {
        "metadata": {
            "source": source,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "baseline_stations": list(BASELINE_STATION_IDS),
            "baseline_lst_c": baseline_lst_c,
            "mean_surface_temp_c": round(float(enriched["surface_temp_c"].mean()), 2),
            "mean_uhi_intensity_c": round(float(enriched["uhi_intensity_c"].mean()), 2),
            "ndvi_uhi_correlation": ndvi_uhi_corr,
            "tier_counts": tier_counts,
            "grid_rows": 24,
            "grid_cols": 24,
            "grid_point_count": len(grid_points),
        },
        "hottest_station": {
            "station_id": hottest_row["station_id"],
            "name": hottest_row["name"],
            "surface_temp_c": float(hottest_row["surface_temp_c"]),
            "uhi_intensity_c": float(hottest_row["uhi_intensity_c"]),
            "heat_risk_tier": str(hottest_row["heat_risk_tier"]),
        },
        "coolest_station": {
            "station_id": coolest_row["station_id"],
            "name": coolest_row["name"],
            "surface_temp_c": float(coolest_row["surface_temp_c"]),
            "uhi_intensity_c": float(coolest_row["uhi_intensity_c"]),
            "heat_risk_tier": str(coolest_row["heat_risk_tier"]),
        },
        "stations": station_records,
        "grid_points": grid_points,
    }

    print("[4/4] Saving delhi_uhi_grid.json, enriching Parquet & updating DuckDB...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    UHI_GRID_OUT_PATH.write_text(json.dumps(uhi_payload), encoding="utf-8")
    enriched.to_parquet(STATIONS_PATH, index=False)

    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        con.execute("CREATE OR REPLACE TABLE stations AS SELECT * FROM read_parquet(?)", [str(STATIONS_PATH)])
    finally:
        con.close()

    print(
        f"Done! Saved {len(grid_points)} IDW grid points to {UHI_GRID_OUT_PATH.name} "
        f"({UHI_GRID_OUT_PATH.stat().st_size / 1024:.1f} KB)."
    )
    print(
        f"Baseline LST ({'/'.join(BASELINE_STATION_IDS)}): {baseline_lst_c:.2f} C | "
        f"NDVI-UHI Pearson r = {ndvi_uhi_corr:+.3f}"
    )
    print(
        f"Hottest: {hottest_row['name']} ({hottest_row['surface_temp_c']:.2f} C, "
        f"+{hottest_row['uhi_intensity_c']:.2f} C, {hottest_row['heat_risk_tier']}) | "
        f"Coolest: {coolest_row['name']} ({coolest_row['surface_temp_c']:.2f} C, "
        f"{coolest_row['uhi_intensity_c']:+.2f} C, {coolest_row['heat_risk_tier']})"
    )
    print(f"Tier counts: {tier_counts}")


if __name__ == "__main__":
    main()
