"""Week 1 Data Ingestion Pipeline for AtmosTwin AI (Delhi NCT).

Fetches multi-station hourly air quality (PM2.5, PM10, NO2, SO2, CO, O3, AQI)
and meteorology (temperature, RH, wind speed/direction, boundary layer height,
surface pressure, precipitation) from Open-Meteo APIs, optionally blends
ground-station readings from OpenAQ v3 if OPENAQ_API_KEY is configured,
engineers physical dispersion features, and persists Parquet + DuckDB outputs.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from ml.pipelines.delhi_stations import DELHI_STATIONS, get_stations_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENAQ_V3_LOCATIONS_URL = "https://api.openaq.org/v3/locations"

AQ_VARS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
    "european_aqi",
]

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
]


def _extract_multi_location_df(
    payload: list[dict] | dict,
    stations: tuple,
    value_keys: list[str],
) -> pd.DataFrame:
    """Parse Open-Meteo multi-coordinate JSON response into a tidy DataFrame."""
    records = payload if isinstance(payload, list) else [payload]
    frames: list[pd.DataFrame] = []

    for station, item in zip(stations, records):
        hourly = item.get("hourly", {})
        timestamps = hourly.get("time", [])
        if not timestamps:
            continue
        frame_data: dict[str, object] = {
            "station_id": station.station_id,
            "timestamp": pd.to_datetime(timestamps),
        }
        for key in value_keys:
            frame_data[key] = hourly.get(key, [np.nan] * len(timestamps))
        frames.append(pd.DataFrame(frame_data))

    if not frames:
        raise RuntimeError("Open-Meteo returned empty hourly series.")
    return pd.concat(frames, ignore_index=True)


def fetch_open_meteo_series(past_days: int = 90, forecast_days: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch batched hourly air quality and weather series for all Delhi stations."""
    latitudes = ",".join(f"{s.latitude:.4f}" for s in DELHI_STATIONS)
    longitudes = ",".join(f"{s.longitude:.4f}" for s in DELHI_STATIONS)

    aq_params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "hourly": ",".join(AQ_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "Asia/Kolkata",
    }
    weather_params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "hourly": ",".join(WEATHER_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "Asia/Kolkata",
    }

    with httpx.Client(timeout=60.0) as client:
        aq_resp = client.get(OPEN_METEO_AQ_URL, params=aq_params)
        aq_resp.raise_for_status()
        weather_resp = client.get(OPEN_METEO_WEATHER_URL, params=weather_params)
        weather_resp.raise_for_status()

    aq_df = _extract_multi_location_df(aq_resp.json(), DELHI_STATIONS, AQ_VARS)
    weather_df = _extract_multi_location_df(weather_resp.json(), DELHI_STATIONS, WEATHER_VARS)
    return aq_df, weather_df


def fetch_open_meteo_archive_series(
    days: int = 365,
    forecast_days: int = 3,
    chunk_days: int = 90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch multi-season historical AQ (CAMS) + weather (ERA5 archive, incl. BLH) in 90-day chunks.

    Stitches the most recent 7 days + forecast horizon from the forecast API so ERA5's
    ~2-5 day publication lag leaves zero gaps at the live edge.
    """
    latitudes = ",".join(f"{s.latitude:.4f}" for s in DELHI_STATIONS)
    longitudes = ",".join(f"{s.longitude:.4f}" for s in DELHI_STATIONS)

    today_ist = pd.Timestamp.now(tz="Asia/Kolkata").date()
    archive_end = today_ist - timedelta(days=5)
    archive_start = today_ist - timedelta(days=int(days))

    aq_chunks: list[pd.DataFrame] = []
    w_chunks: list[pd.DataFrame] = []

    cur_start = archive_start
    with httpx.Client(timeout=90.0) as client:
        while cur_start <= archive_end:
            cur_end = min(cur_start + timedelta(days=chunk_days - 1), archive_end)
            s_str = cur_start.isoformat()
            e_str = cur_end.isoformat()
            print(f"      Fetching chunk {s_str} -> {e_str}...", flush=True)

            aq_params = {
                "latitude": latitudes,
                "longitude": longitudes,
                "hourly": ",".join(AQ_VARS),
                "start_date": s_str,
                "end_date": e_str,
                "timezone": "Asia/Kolkata",
            }
            w_params = {
                "latitude": latitudes,
                "longitude": longitudes,
                "hourly": ",".join(WEATHER_VARS),
                "start_date": s_str,
                "end_date": e_str,
                "timezone": "Asia/Kolkata",
            }
            aq_resp = client.get(OPEN_METEO_AQ_URL, params=aq_params)
            aq_resp.raise_for_status()
            w_resp = client.get(OPEN_METEO_ARCHIVE_URL, params=w_params)
            w_resp.raise_for_status()

            aq_chunks.append(_extract_multi_location_df(aq_resp.json(), DELHI_STATIONS, AQ_VARS))
            w_chunks.append(_extract_multi_location_df(w_resp.json(), DELHI_STATIONS, WEATHER_VARS))
            cur_start = cur_end + timedelta(days=1)

    print(f"      Stitching recent 7d + {forecast_days}d forecast horizon...", flush=True)
    aq_recent, w_recent = fetch_open_meteo_series(past_days=7, forecast_days=forecast_days)
    aq_chunks.append(aq_recent)
    w_chunks.append(w_recent)

    aq_all = pd.concat(aq_chunks, ignore_index=True)
    aq_all = aq_all.drop_duplicates(subset=["station_id", "timestamp"], keep="last").sort_values(
        ["station_id", "timestamp"]
    ).reset_index(drop=True)

    w_all = pd.concat(w_chunks, ignore_index=True)
    w_all = w_all.drop_duplicates(subset=["station_id", "timestamp"], keep="last").sort_values(
        ["station_id", "timestamp"]
    ).reset_index(drop=True)
    return aq_all, w_all


def fetch_openaq_snapshot(api_key: str) -> pd.DataFrame | None:
    """Optionally fetch live Delhi ground station metadata/sensors from OpenAQ v3."""
    if not api_key:
        return None
    headers = {"X-API-Key": api_key}
    params = {"coordinates": "28.6139,77.2090", "radius": 25000, "limit": 60}
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(OPENAQ_V3_LOCATIONS_URL, headers=headers, params=params)
            resp.raise_for_status()
        results = resp.json().get("results", [])
        if not results:
            return None
        rows = [
            {
                "openaq_id": loc.get("id"),
                "name": loc.get("name"),
                "latitude": (loc.get("coordinates") or {}).get("latitude"),
                "longitude": (loc.get("coordinates") or {}).get("longitude"),
                "datetime_last": (loc.get("datetimeLast") or {}).get("utc"),
            }
            for loc in results
        ]
        return pd.DataFrame(rows)
    except httpx.HTTPError as exc:
        print(f"[warn] OpenAQ v3 snapshot skipped ({exc}); continuing with Open-Meteo data.")
        return None


def compute_indian_aqi_pm25(pm25: pd.Series) -> pd.Series:
    """Compute Indian National AQI (CPCB) sub-index from 24h/hourly PM2.5 (ug/m3)."""
    breakpoints = [
        (0.0, 30.0, 0.0, 50.0),
        (30.0, 60.0, 51.0, 100.0),
        (60.0, 90.0, 101.0, 200.0),
        (90.0, 120.0, 201.0, 300.0),
        (120.0, 250.0, 301.0, 400.0),
        (250.0, 500.0, 401.0, 500.0),
    ]
    vals = pm25.clip(lower=0.0, upper=500.0).to_numpy(dtype=float)
    aqi = np.zeros_like(vals)
    for bp_lo, bp_hi, i_lo, i_hi in breakpoints:
        mask = (vals >= bp_lo) & (vals <= bp_hi)
        aqi[mask] = ((i_hi - i_lo) / (bp_hi - bp_lo)) * (vals[mask] - bp_lo) + i_lo
    return pd.Series(np.round(aqi, 1), index=pm25.index)


def clean_and_engineer(aq_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Merge AQ + meteorology, impute gaps, and compute physical dispersion features."""
    df = pd.merge(aq_df, weather_df, on=["station_id", "timestamp"], how="inner")
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    numeric_cols = AQ_VARS + WEATHER_VARS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Station-wise temporal interpolation then cross-station timestamp median fallback
    df[numeric_cols] = (
        df.groupby("station_id", group_keys=False)[numeric_cols]
        .apply(lambda g: g.interpolate(method="linear", limit_direction="both"))
    )
    df[numeric_cols] = df[numeric_cols].fillna(df.groupby("timestamp")[numeric_cols].transform("median"))
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Physical wind vectors (meteorological direction = direction wind blows FROM)
    wind_rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_u"] = -df["wind_speed_10m"] * np.sin(wind_rad)
    df["wind_v"] = -df["wind_speed_10m"] * np.cos(wind_rad)

    # Ventilation coefficient (higher = better atmospheric dispersion)
    df["ventilation_index"] = df["wind_speed_10m"] * df["boundary_layer_height"].clip(lower=50.0)

    # Cyclical calendar features
    hour = df["timestamp"].dt.hour
    dow = df["timestamp"].dt.day_of_week
    month = df["timestamp"].dt.month
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["month"] = month
    df["is_weekend"] = (dow >= 5).astype(int)

    # Indian CPCB PM2.5 AQI sub-index + forecast flag
    df["cpcb_aqi_pm25"] = compute_indian_aqi_pm25(df["pm2_5"])
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    df["is_forecast_horizon"] = (df["timestamp"] > now_ist).astype(int)
    return df


def persist_outputs(stations_df: pd.DataFrame, env_df: pd.DataFrame, openaq_df: pd.DataFrame | None) -> None:
    """Save Parquet artifacts and populate DuckDB analytical database."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    stations_path = PROCESSED_DIR / "delhi_stations.parquet"
    env_path = PROCESSED_DIR / "delhi_hourly_env.parquet"
    db_path = PROCESSED_DIR / "atmostwin.duckdb"

    # Preserve existing spatial/equity/NDVI/UHI enrichment columns on stations refresh
    preserve_cols = (
        "schools_within_2_5km",
        "hospitals_within_2_5km",
        "equity_weight",
        "green_cover_pct",
        "ndvi_score",
        "surface_temp_c",
        "uhi_intensity_c",
        "heat_risk_tier",
    )
    out_stations = stations_df.copy()
    if stations_path.exists():
        prev_st = pd.read_parquet(stations_path)
        missing = [c for c in preserve_cols if c in prev_st.columns and c not in out_stations.columns]
        if missing:
            out_stations = out_stations.merge(
                prev_st[["station_id", *missing]].drop_duplicates("station_id"),
                on="station_id",
                how="left",
            )

    out_stations.to_parquet(stations_path, index=False)
    env_df.to_parquet(env_path, index=False)

    if openaq_df is not None:
        openaq_df.to_parquet(RAW_DIR / "openaq_delhi_locations.parquet", index=False)

    con = duckdb.connect(str(db_path))
    con.execute("CREATE OR REPLACE TABLE stations AS SELECT * FROM read_parquet(?)", [str(stations_path)])
    con.execute("CREATE OR REPLACE TABLE hourly_env AS SELECT * FROM read_parquet(?)", [str(env_path)])
    con.execute(
        """
        CREATE OR REPLACE TABLE ingestion_metadata AS
        SELECT ? AS updated_utc, COUNT(*) AS total_rows,
               MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts
        FROM hourly_env
        """,
        [datetime.now(timezone.utc).isoformat()],
    )
    con.execute("VACUUM")
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Delhi AQ and meteorology data for AtmosTwin AI.")
    parser.add_argument("--days", type=int, default=365, help="Historical days to fetch via chunked archive API (default: 365).")
    parser.add_argument("--past-days", type=int, default=None, help="Fast recent-only window (<=92d) overriding --days.")
    parser.add_argument("--forecast-days", type=int, default=3, help="Forecast horizon days (1-5).")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    if args.past_days is not None:
        past_days = min(max(args.past_days, 7), 92)
        print(f"[1/4] Fetching {past_days}d past + {args.forecast_days}d forecast for {len(DELHI_STATIONS)} Delhi hubs...")
        aq_df, weather_df = fetch_open_meteo_series(past_days=past_days, forecast_days=args.forecast_days)
    elif args.days > 92:
        print(f"[1/4] Fetching {args.days}d archive (90d chunks) + {args.forecast_days}d forecast for {len(DELHI_STATIONS)} Delhi hubs...")
        aq_df, weather_df = fetch_open_meteo_archive_series(days=args.days, forecast_days=args.forecast_days)
    else:
        past_days = min(max(args.days, 7), 92)
        print(f"[1/4] Fetching {past_days}d past + {args.forecast_days}d forecast for {len(DELHI_STATIONS)} Delhi hubs...")
        aq_df, weather_df = fetch_open_meteo_series(past_days=past_days, forecast_days=args.forecast_days)

    print("[2/4] Checking optional OpenAQ v3 live ground stations...")
    openaq_df = fetch_openaq_snapshot(os.getenv("OPENAQ_API_KEY", "").strip())

    print("[3/4] Cleaning gaps, blending live OpenAQ v3 (if configured) & engineering features...")
    stations_df = pd.DataFrame(get_stations_records())
    env_df = clean_and_engineer(aq_df, weather_df)
    from ml.pipelines.openaq_blend import apply_openaq_blend_if_configured
    env_df, blend_summary = apply_openaq_blend_if_configured(
        env_df, stations_df, os.getenv("OPENAQ_API_KEY", "").strip()
    )
    if blend_summary.get("openaq_matched_hubs", 0) > 0:
        print(f"      Blended OpenAQ v3 ground readings into {blend_summary['openaq_matched_hubs']} hubs.")

    print("[4/4] Persisting Parquet & DuckDB artifacts...")
    persist_outputs(stations_df, env_df, openaq_df)

    hist_df = env_df[env_df["is_forecast_horizon"] == 0]
    print(
        f"Done! Saved {len(env_df):,} hourly rows across {env_df['station_id'].nunique()} stations "
        f"({env_df['timestamp'].min()} -> {env_df['timestamp'].max()}). "
        f"Historical mean PM2.5 = {hist_df['pm2_5'].mean():.1f} ug/m3."
    )


if __name__ == "__main__":
    main()
