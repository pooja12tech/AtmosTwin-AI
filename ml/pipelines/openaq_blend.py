"""True OpenAQ v3 Live Ground-Sensor Blending Module (Feature #10).

When `OPENAQ_API_KEY` is configured in `.env`:
  1. Queries `/v3/locations` around central Delhi NCT (25 km radius).
  2. Matches active stations within `max_match_km=6.0` to the 22 AtmosTwin hubs.
  3. Queries `/v3/locations/{id}/latest` for each matched location and extracts
     valid PM2.5 / PM10 / NO2 / SO2 / O3 readings.
  4. Blends recent observed hours (`blend_hours=6`) as:
        blended = 0.70 * ground_reading + 0.30 * cams_reading
     and recomputes `cpcb_aqi_pm25`.
  5. Persists summary metadata to `data/raw/openaq_blend_summary.json`.

Fails gracefully when `OPENAQ_API_KEY` is unset or API requests fail, leaving
Open-Meteo CAMS/ERA5 data untouched.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
BLEND_SUMMARY_PATH = RAW_DIR / "openaq_blend_summary.json"

OPENAQ_BASE_URL = "https://api.openaq.org/v3"

PARAM_MAP = {
    "pm25": "pm2_5",
    "pm2.5": "pm2_5",
    "pm10": "pm10",
    "no2": "nitrogen_dioxide",
    "so2": "sulphur_dioxide",
    "o3": "ozone",
}

VALID_RANGES = {
    "pm2_5": (0.5, 1000.0),
    "pm10": (1.0, 1500.0),
    "nitrogen_dioxide": (0.5, 600.0),
    "sulphur_dioxide": (0.5, 600.0),
    "ozone": (0.5, 600.0),
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def fetch_openaq_latest_by_location(
    api_key: str,
    max_locations: int = 25,
    timeout_s: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch Delhi OpenAQ v3 locations + latest sensor readings."""
    if not api_key:
        return []
    headers = {"X-API-Key": api_key, "Accept": "application/json"}
    params = {"coordinates": "28.6139,77.2090", "radius": 25000, "limit": 60}
    out: list[dict[str, Any]] = []
    with httpx.Client(timeout=timeout_s, headers=headers) as client:
        loc_resp = client.get(f"{OPENAQ_BASE_URL}/locations", params=params)
        loc_resp.raise_for_status()
        locations = loc_resp.json().get("results") or []

        for loc in locations[:max_locations]:
            loc_id = loc.get("id")
            coords = loc.get("coordinates") or {}
            lat, lon = coords.get("latitude"), coords.get("longitude")
            if loc_id is None or lat is None or lon is None:
                continue
            sensors_map: dict[int, str] = {}
            for s in loc.get("sensors") or []:
                s_id = s.get("id")
                p_name = str(((s.get("parameter") or {}).get("name")) or "").lower().strip()
                mapped = PARAM_MAP.get(p_name)
                if s_id is not None and mapped:
                    sensors_map[int(s_id)] = mapped
            if not sensors_map:
                continue

            try:
                lat_resp = client.get(f"{OPENAQ_BASE_URL}/locations/{loc_id}/latest")
                lat_resp.raise_for_status()
                results = lat_resp.json().get("results") or []
            except httpx.HTTPError:
                continue

            readings: dict[str, float] = {}
            for item in results:
                s_id = item.get("sensorsId")
                val = item.get("value")
                if s_id is None or val is None:
                    continue
                col = sensors_map.get(int(s_id))
                if not col:
                    continue
                lo, hi = VALID_RANGES[col]
                fval = float(val)
                if lo <= fval <= hi:
                    readings[col] = fval
            if readings:
                out.append(
                    {
                        "openaq_id": int(loc_id),
                        "name": str(loc.get("name") or loc_id),
                        "latitude": float(lat),
                        "longitude": float(lon),
                        "readings": readings,
                    }
                )
    return out


def blend_ground_readings_into_env(
    env_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    ground_locations: list[dict[str, Any]],
    max_match_km: float = 6.0,
    ground_weight: float = 0.70,
    blend_hours: int = 6,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Match OpenAQ ground sensors within max_match_km to Delhi hubs and blend recent hours."""
    if not ground_locations:
        summary = {
            "enabled": False,
            "source": "open_meteo_cams_only",
            "openaq_matched_hubs": 0,
            "blended_rows": 0,
            "ground_weight": ground_weight,
            "cams_weight": round(1.0 - ground_weight, 2),
            "matched_pairs": [],
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        return env_df, summary

    # Match each hub to its closest OpenAQ sensor within max_match_km
    hub_matches: dict[str, dict[str, Any]] = {}
    for row in stations_df.itertuples():
        best_loc = None
        best_dist = float("inf")
        for loc in ground_locations:
            d = _haversine_km(float(row.latitude), float(row.longitude), loc["latitude"], loc["longitude"])
            if d <= max_match_km and d < best_dist:
                best_dist = d
                best_loc = loc
        if best_loc is not None:
            hub_matches[str(row.station_id)] = {
                "openaq_id": best_loc["openaq_id"],
                "openaq_name": best_loc["name"],
                "distance_km": round(best_dist, 2),
                "readings": best_loc["readings"],
            }

    if not hub_matches:
        summary = {
            "enabled": True,
            "source": "open_meteo_cams_only",
            "openaq_matched_hubs": 0,
            "blended_rows": 0,
            "ground_weight": ground_weight,
            "cams_weight": round(1.0 - ground_weight, 2),
            "matched_pairs": [],
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        return env_df, summary

    df = env_df.copy()
    cams_weight = 1.0 - ground_weight
    obs_ts = sorted(df.loc[df["is_forecast_horizon"] == 0, "timestamp"].unique())
    recent_ts = set(obs_ts[-blend_hours:]) if obs_ts else set()

    blended_rows = 0
    matched_pairs: list[dict[str, Any]] = []
    for sid, match in hub_matches.items():
        mask = (df["station_id"] == sid) & (df["timestamp"].isin(recent_ts))
        if not mask.any():
            continue
        for col, g_val in match["readings"].items():
            if col in df.columns:
                df.loc[mask, col] = ground_weight * float(g_val) + cams_weight * df.loc[mask, col].astype(float)
        blended_rows += int(mask.sum())
        matched_pairs.append(
            {
                "station_id": sid,
                "openaq_id": match["openaq_id"],
                "openaq_name": match["openaq_name"],
                "distance_km": match["distance_km"],
                "pollutants": sorted(match["readings"].keys()),
            }
        )

    # Recompute CPCB PM2.5 AQI on blended rows
    if blended_rows > 0:
        from ml.pipelines.fetch_delhi_data import compute_indian_aqi_pm25

        df["cpcb_aqi_pm25"] = compute_indian_aqi_pm25(df["pm2_5"])

    summary = {
        "enabled": True,
        "source": "openaq_v3_blended" if matched_pairs else "open_meteo_cams_only",
        "openaq_matched_hubs": len(matched_pairs),
        "blended_rows": blended_rows,
        "ground_weight": ground_weight,
        "cams_weight": round(cams_weight, 2),
        "blend_hours": blend_hours,
        "matched_pairs": matched_pairs,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    return df, summary


def apply_openaq_blend_if_configured(
    env_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    api_key: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Safe wrapper called by ingestion pipeline: blends OpenAQ v3 if key set, else no-op."""
    if not api_key:
        df_out, summary = blend_ground_readings_into_env(env_df, stations_df, [])
    else:
        try:
            locs = fetch_openaq_latest_by_location(api_key=api_key)
            df_out, summary = blend_ground_readings_into_env(env_df, stations_df, locs)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            print(f"[warn] OpenAQ v3 ground-sensor blend skipped ({exc}); using CAMS/ERA5 only.")
            df_out, summary = blend_ground_readings_into_env(env_df, stations_df, [])
            summary["error"] = str(exc)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BLEND_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return df_out, summary


def load_openaq_blend_summary() -> dict[str, Any]:
    if BLEND_SUMMARY_PATH.exists():
        try:
            return json.loads(BLEND_SUMMARY_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {
        "enabled": False,
        "source": "open_meteo_cams_only",
        "openaq_matched_hubs": 0,
        "blended_rows": 0,
        "ground_weight": 0.70,
        "cams_weight": 0.30,
        "matched_pairs": [],
    }
