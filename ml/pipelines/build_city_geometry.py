"""City Geometry GIS Pipeline for AtmosTwin AI (Module 1).

Generates three lightweight, browser-fast GeoJSON artifacts in `data/processed/`
from OpenStreetMap Overpass API (with raw caching in `data/raw/`, mirror
fallback, and clean deterministic offline fallbacks):
  1. `delhi_boundary.geojson`     - Delhi NCT outer boundary & district outlines
                                    so the city silhouette renders offline.
  2. `delhi_roads.geojson`        - Simplified motorway/trunk/primary arterial
                                    roads (< 2 MB) tagged with `traffic_load`
                                    in [0.2, 1.0] from nearest hub traffic index
                                    + road class.
  3. `delhi_buildings_3d.geojson` - Representative 3D building footprints within
                                    ~500 m of key dense hubs (capped ~2,200
                                    polygons for 60 FPS Deck.gl extrusion), with
                                    `height_m` from OSM height / levels * 3.5 /
                                    zone-type fallback.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STATIONS_PATH = PROCESSED_DIR / "delhi_stations.parquet"
BOUNDARY_OUT_PATH = PROCESSED_DIR / "delhi_boundary.geojson"
ROADS_OUT_PATH = PROCESSED_DIR / "delhi_roads.geojson"
BUILDINGS_OUT_PATH = PROCESSED_DIR / "delhi_buildings_3d.geojson"

RAW_BOUNDARY_CACHE = RAW_DIR / "delhi_osm_boundary.json"
RAW_ROADS_CACHE = RAW_DIR / "delhi_osm_roads.json"
RAW_BUILDINGS_CACHE = RAW_DIR / "delhi_osm_buildings.json"

OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
OVERPASS_HEADERS = {
    "User-Agent": "AtmosTwinAI/1.0 (Delhi Urban Digital Twin Research)",
    "Accept": "application/json",
}

DELHI_BBOX = (28.40, 76.84, 28.88, 77.35)  # (south, west, north, east)

KEY_BUILDING_HUB_IDS = (
    "DL_ITO",
    "DL_ANAND_VIHAR",
    "DL_NEHRU_NAGAR",
    "DL_PUNJABI_BAGH",
    "DL_OKHLA_P2",
    "DL_SHADIPUR",
    "DL_MANDIR_MARG",
)
MAX_BUILDINGS_TOTAL = 2200
BUILDING_RADIUS_M = 500

ROAD_CLASS_WEIGHT = {
    "motorway": 1.00,
    "trunk": 0.90,
    "primary": 0.78,
}

ZONE_DEFAULT_HEIGHT_M = {
    "commercial": 21.0,
    "traffic_hub": 18.0,
    "residential": 13.5,
    "industrial": 12.0,
    "background": 10.0,
}

# Deterministic simplified Delhi NCT silhouette fallback (real lat/lon contour)
FALLBACK_DELHI_BOUNDARY = [[
    [76.838, 28.572], [76.872, 28.625], [76.915, 28.688], [76.958, 28.755],
    [76.992, 28.832], [77.055, 28.881], [77.125, 28.876], [77.196, 28.842],
    [77.224, 28.782], [77.258, 28.732], [77.314, 28.698], [77.345, 28.645],
    [77.342, 28.594], [77.326, 28.532], [77.284, 28.485], [77.232, 28.414],
    [77.175, 28.405], [77.118, 28.468], [77.052, 28.508], [76.968, 28.522],
    [76.895, 28.545], [76.838, 28.572],
]]

FALLBACK_ROADS: list[dict[str, Any]] = [
    {"name": "Inner Ring Road", "highway": "trunk", "coords": [[77.131, 28.674], [77.166, 28.698], [77.216, 28.688], [77.241, 28.629], [77.251, 28.568], [77.187, 28.563], [77.147, 28.618], [77.131, 28.674]]},
    {"name": "Outer Ring Road", "highway": "trunk", "coords": [[77.077, 28.685], [77.120, 28.733], [77.171, 28.733], [77.249, 28.711], [77.287, 28.624], [77.271, 28.531], [77.216, 28.550], [77.118, 28.563], [77.077, 28.685]]},
    {"name": "NH-44 (GT Karnal Road)", "highway": "motorway", "coords": [[77.102, 28.823], [77.152, 28.770], [77.171, 28.733], [77.215, 28.680]]},
    {"name": "NH-48 (Delhi-Gurugram Expressway)", "highway": "motorway", "coords": [[77.080, 28.510], [77.118, 28.563], [77.162, 28.590], [77.215, 28.618]]},
    {"name": "NH-9 / Vikas Marg Corridor", "highway": "trunk", "coords": [[77.241, 28.629], [77.287, 28.624], [77.316, 28.647], [77.345, 28.636]]},
    {"name": "Rohtak Road (NH-9 West)", "highway": "primary", "coords": [[76.970, 28.684], [77.077, 28.685], [77.131, 28.674], [77.195, 28.650]]},
    {"name": "Mathura Road (NH-19)", "highway": "trunk", "coords": [[77.241, 28.629], [77.251, 28.568], [77.271, 28.531], [77.305, 28.485]]},
    {"name": "Dwarka Expressway / Najafgarh Road", "highway": "primary", "coords": [[76.934, 28.570], [77.020, 28.580], [77.072, 28.571], [77.118, 28.563]]},
]


def _query_overpass(query: str, cache_path: Path, timeout_s: float = 65.0) -> tuple[dict[str, Any] | None, str]:
    """Run an Overpass query with local raw cache and endpoint mirror fallback."""
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("elements"):
                return payload, "osm_overpass_cached"
        except (OSError, ValueError):
            pass

    for endpoint in OVERPASS_ENDPOINTS:
        try:
            with httpx.Client(timeout=timeout_s, headers=OVERPASS_HEADERS) as client:
                resp = client.post(endpoint, data={"data": query})
                resp.raise_for_status()
            payload = resp.json()
            if payload.get("elements"):
                RAW_DIR.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(payload), encoding="utf-8")
                return payload, f"osm_overpass ({endpoint})"
        except (httpx.HTTPError, ValueError) as exc:
            print(f"[warn] Overpass endpoint {endpoint} failed for {cache_path.name}: {exc}")

    return None, "deterministic_fallback"


def _stitch_segments(segments: list[list[list[float]]], tol: float = 2e-4) -> list[list[list[float]]]:
    """Stitch split OSM boundary way segments into closed rings."""
    def near(a: list[float], b: list[float]) -> bool:
        return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol

    remaining = [s for s in segments if len(s) >= 2]
    rings: list[list[list[float]]] = []
    while remaining:
        curr = list(remaining.pop(0))
        changed = True
        while changed and not near(curr[0], curr[-1]):
            changed = False
            for idx, seg in enumerate(remaining):
                if near(curr[-1], seg[0]):
                    curr.extend(seg[1:])
                    remaining.pop(idx)
                    changed = True
                    break
                if near(curr[-1], seg[-1]):
                    curr.extend(reversed(seg[:-1]))
                    remaining.pop(idx)
                    changed = True
                    break
                if near(curr[0], seg[-1]):
                    curr = seg[:-1] + curr
                    remaining.pop(idx)
                    changed = True
                    break
                if near(curr[0], seg[0]):
                    curr = list(reversed(seg[1:])) + curr
                    remaining.pop(idx)
                    changed = True
                    break
        if len(curr) >= 4 and near(curr[0], curr[-1]):
            if curr[0] != curr[-1]:
                curr.append(curr[0])
            rings.append(curr)
    return rings


def _dp_simplify(coords: list[list[float]], tol: float) -> list[list[float]]:
    """Iterative Ramer-Douglas-Peucker simplification for lightweight GeoJSON."""
    if len(coords) <= 3:
        return [[round(p[0], 5), round(p[1], 5)] for p in coords]
    pts = np.asarray(coords, dtype=float)
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        s_idx, e_idx = stack.pop()
        if e_idx <= s_idx + 1:
            continue
        seg = pts[e_idx] - pts[s_idx]
        seg_len_sq = float(seg[0] * seg[0] + seg[1] * seg[1])
        sub = pts[s_idx + 1 : e_idx] - pts[s_idx]
        if seg_len_sq < 1e-16:
            dists = np.hypot(sub[:, 0], sub[:, 1])
        else:
            t = np.clip((sub[:, 0] * seg[0] + sub[:, 1] * seg[1]) / seg_len_sq, 0.0, 1.0)
            proj_x = t * seg[0]
            proj_y = t * seg[1]
            dists = np.hypot(sub[:, 0] - proj_x, sub[:, 1] - proj_y)
        max_i = int(np.argmax(dists))
        if dists[max_i] > tol:
            split = s_idx + 1 + max_i
            keep[split] = True
            stack.append((s_idx, split))
            stack.append((split, e_idx))
    out = pts[keep]
    return [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in out]


def _ring_area_m2(ring: list[list[float]]) -> float:
    if len(ring) < 4:
        return 0.0
    arr = np.asarray(ring, dtype=float)
    lat0 = float(arr[:, 1].mean())
    x = (arr[:, 0] - arr[:, 0].mean()) * (111_320.0 * math.cos(math.radians(lat0)))
    y = (arr[:, 1] - lat0) * 110_574.0
    return 0.5 * float(abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))


def _parse_height_m(tags: dict[str, Any], zone_type: str, area_m2: float) -> tuple[float, int | None]:
    """Compute building height (m) from OSM height / building:levels * 3.5 / zone fallback."""
    levels: int | None = None
    raw_levels = str(tags.get("building:levels") or "").strip()
    if raw_levels:
        m = re.search(r"(\d+(?:\.\d+)?)", raw_levels)
        if m:
            levels = max(1, int(round(float(m.group(1)))))

    raw_height = str(tags.get("height") or "").strip().lower()
    if raw_height:
        m = re.search(r"(\d+(?:\.\d+)?)", raw_height)
        if m:
            h_val = float(m.group(1))
            if "ft" in raw_height or "'" in raw_height:
                h_val *= 0.3048
            return round(float(np.clip(h_val, 4.0, 120.0)), 1), levels

    if levels is not None:
        return round(float(np.clip(levels * 3.5, 4.0, 110.0)), 1), levels

    base = ZONE_DEFAULT_HEIGHT_M.get(zone_type, 13.0)
    size_bonus = min(8.0, 2.0 * math.log1p(max(area_m2, 0.0) / 500.0))
    return round(base + size_bonus, 1), None


def build_boundary_geojson() -> tuple[dict[str, Any], str]:
    """Build Delhi NCT outer boundary + district outlines GeoJSON."""
    s, w, n, e = DELHI_BBOX
    query = f"""
    [out:json][timeout:45];
    (
      relation["boundary"="administrative"]["admin_level"="4"]["name"~"^(Delhi|NCT of Delhi|National Capital Territory of Delhi)$"]({s},{w},{n},{e});
      relation["boundary"="administrative"]["admin_level"="5"]({s},{w},{n},{e});
    );
    out geom;
    """
    payload, source = _query_overpass(query, RAW_BOUNDARY_CACHE, timeout_s=50.0)
    features: list[dict[str, Any]] = []

    if payload is not None:
        for el in payload.get("elements", []):
            if el.get("type") != "relation":
                continue
            tags = el.get("tags") or {}
            name = (tags.get("name") or tags.get("name:en") or "").strip()
            admin_level = str(tags.get("admin_level", ""))
            # Keep NCT boundary and Delhi districts (avoid neighboring UP/Haryana districts outside Delhi)
            if admin_level == "5":
                is_in = (tags.get("is_in") or tags.get("is_in:state") or "").lower()
                if "haryana" in is_in or "uttar pradesh" in is_in:
                    continue
            outer_segs = []
            for mem in el.get("members") or []:
                if mem.get("type") == "way" and mem.get("role", "outer") == "outer":
                    geom = mem.get("geometry") or []
                    coords = [[pt["lon"], pt["lat"]] for pt in geom if "lat" in pt and "lon" in pt]
                    if len(coords) >= 2:
                        outer_segs.append(coords)
            rings = _stitch_segments(outer_segs)
            if not rings:
                continue
            # Keep rings whose centroid is inside Delhi bbox
            kept_rings = []
            for r in rings:
                arr = np.asarray(r, dtype=float)
                c_lon, c_lat = float(arr[:, 0].mean()), float(arr[:, 1].mean())
                if 28.40 <= c_lat <= 28.89 and 76.83 <= c_lon <= 77.36:
                    simp = _dp_simplify(r, tol=0.0012 if admin_level == "4" else 0.0018)
                    if len(simp) >= 4:
                        if simp[0] != simp[-1]:
                            simp.append(simp[0])
                        kept_rings.append(simp)
            if not kept_rings:
                continue
            role = "nct_boundary" if admin_level == "4" else "district"
            geom = (
                {"type": "Polygon", "coordinates": [kept_rings[0]]}
                if len(kept_rings) == 1
                else {"type": "MultiPolygon", "coordinates": [[r] for r in kept_rings]}
            )
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "name": name or f"Delhi Admin {admin_level}",
                        "admin_level": admin_level,
                        "role": role,
                    },
                    "geometry": geom,
                }
            )

    if not features:
        source = "deterministic_fallback"
        features = [
            {
                "type": "Feature",
                "properties": {"name": "Delhi NCT", "admin_level": "4", "role": "nct_boundary"},
                "geometry": {"type": "Polygon", "coordinates": FALLBACK_DELHI_BOUNDARY},
            }
        ]

    # Put outer NCT boundary first so strokes layer nicely
    features.sort(key=lambda f: 0 if f["properties"]["role"] == "nct_boundary" else 1)
    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "source": source,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "feature_count": len(features),
        },
        "features": features,
    }
    return geojson, source


def build_roads_geojson(stations_df: pd.DataFrame) -> tuple[dict[str, Any], str]:
    """Build simplified arterial roads GeoJSON (< 2 MB) tagged with traffic_load in [0.2, 1.0]."""
    s, w, n, e = DELHI_BBOX
    query = f"""
    [out:json][timeout:60];
    way["highway"~"^(motorway|trunk|primary)$"]({s},{w},{n},{e});
    out geom;
    """
    payload, source = _query_overpass(query, RAW_ROADS_CACHE, timeout_s=65.0)

    s_lat = stations_df["latitude"].to_numpy(dtype=float)
    s_lon = stations_df["longitude"].to_numpy(dtype=float)
    s_ids = stations_df["station_id"].to_numpy()
    s_traf = stations_df["traffic_intensity_index"].to_numpy(dtype=float)

    def tag_road(coords: list[list[float]], highway: str, name: str, osm_id: str) -> dict[str, Any]:
        arr = np.asarray(coords, dtype=float)
        m_lon, m_lat = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        cos_lat = math.cos(math.radians(m_lat))
        d2 = (s_lat - m_lat) ** 2 + ((s_lon - m_lon) * cos_lat) ** 2
        idx = int(np.argmin(d2))
        class_w = ROAD_CLASS_WEIGHT.get(highway, 0.72)
        traffic_load = float(np.clip(0.55 * s_traf[idx] + 0.45 * class_w, 0.20, 1.00))
        return {
            "type": "Feature",
            "properties": {
                "osm_id": osm_id,
                "name": name or highway.title(),
                "highway": highway,
                "traffic_load": round(traffic_load, 3),
                "nearest_station_id": str(s_ids[idx]),
            },
            "geometry": {"type": "LineString", "coordinates": coords},
        }

    features: list[dict[str, Any]] = []
    if payload is not None:
        raw_elems = []
        for el in payload.get("elements", []):
            if el.get("type") != "way":
                continue
            geom = el.get("geometry") or []
            if len(geom) < 2:
                continue
            tags = el.get("tags") or {}
            hw = tags.get("highway", "")
            if hw not in ROAD_CLASS_WEIGHT:
                continue
            coords = [[pt["lon"], pt["lat"]] for pt in geom if "lat" in pt and "lon" in pt]
            simp = _dp_simplify(coords, tol=0.0005)
            if len(simp) < 2:
                continue
            # Rough span in degrees; skip ultra-short < ~100m connector stubs to keep payload fast
            span = math.hypot(simp[-1][0] - simp[0][0], simp[-1][1] - simp[0][1])
            if len(simp) == 2 and span < 0.0012:
                continue
            raw_elems.append((ROAD_CLASS_WEIGHT[hw], span, f"way/{el.get('id')}", hw, (tags.get("name") or "").strip(), simp))

        # Keep highest-class and longest arterials if huge so GeoJSON stays well under 2 MB
        raw_elems.sort(key=lambda x: (-x[0], -x[1]))
        for _, _, osm_id, hw, name, simp in raw_elems[:3500]:
            features.append(tag_road(simp, hw, name, osm_id))

    if not features:
        source = "deterministic_fallback"
        for i, r in enumerate(FALLBACK_ROADS):
            features.append(tag_road(r["coords"], r["highway"], r["name"], f"fallback_road_{i + 1}"))

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "source": source,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "feature_count": len(features),
        },
        "features": features,
    }
    return geojson, source


def _fallback_buildings_for_hubs(hubs_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Deterministic representative building block grid around each dense hub."""
    feats: list[dict[str, Any]] = []
    offsets = np.linspace(-360.0, 360.0, 7)
    for hub in hubs_df.itertuples():
        cos_lat = math.cos(math.radians(float(hub.latitude)))
        base_h = ZONE_DEFAULT_HEIGHT_M.get(str(hub.zone_type), 14.0)
        for ix, dx in enumerate(offsets):
            for iy, dy in enumerate(offsets):
                if dx * dx + dy * dy > 440.0 * 440.0:
                    continue
                if abs(dx) < 30 and abs(dy) < 30:
                    continue
                half_w = 24.0 + ((ix + iy) % 3) * 8.0
                half_h = 18.0 + ((ix * 2 + iy) % 3) * 7.0
                c_lon = float(hub.longitude) + dx / (111_320.0 * cos_lat)
                c_lat = float(hub.latitude) + dy / 110_574.0
                dlon = half_w / (111_320.0 * cos_lat)
                dlat = half_h / 110_574.0
                ring = [
                    [round(c_lon - dlon, 5), round(c_lat - dlat, 5)],
                    [round(c_lon + dlon, 5), round(c_lat - dlat, 5)],
                    [round(c_lon + dlon, 5), round(c_lat + dlat, 5)],
                    [round(c_lon - dlon, 5), round(c_lat + dlat, 5)],
                    [round(c_lon - dlon, 5), round(c_lat - dlat, 5)],
                ]
                h_m = round(base_h + ((ix + 2 * iy) % 5) * 4.5, 1)
                feats.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "osm_id": f"fallback_bldg_{hub.station_id}_{ix}_{iy}",
                            "hub_id": hub.station_id,
                            "zone_type": hub.zone_type,
                            "height_m": h_m,
                            "levels": int(round(h_m / 3.5)),
                        },
                        "geometry": {"type": "Polygon", "coordinates": [ring]},
                    }
                )
    return feats


def build_buildings_geojson(stations_df: pd.DataFrame) -> tuple[dict[str, Any], str]:
    """Build representative 3D building footprints (~500 m around key dense hubs)."""
    hubs_df = stations_df[stations_df["station_id"].isin(KEY_BUILDING_HUB_IDS)].copy()
    if hubs_df.empty:
        hubs_df = stations_df.head(7).copy()

    clauses = "\n".join(
        f'  way["building"](around:{BUILDING_RADIUS_M},{row.latitude:.4f},{row.longitude:.4f});'
        for row in hubs_df.itertuples()
    )
    query = f"""
    [out:json][timeout:60];
    (
    {clauses}
    );
    out geom;
    """
    payload, source = _query_overpass(query, RAW_BUILDINGS_CACHE, timeout_s=65.0)

    h_lat = hubs_df["latitude"].to_numpy(dtype=float)
    h_lon = hubs_df["longitude"].to_numpy(dtype=float)
    h_ids = hubs_df["station_id"].to_numpy()
    h_zones = hubs_df["zone_type"].to_numpy()

    by_hub: dict[str, list[dict[str, Any]]] = {str(hid): [] for hid in h_ids}
    if payload is not None:
        seen: set[int] = set()
        for el in payload.get("elements", []):
            if el.get("type") != "way":
                continue
            eid = int(el.get("id", -1))
            if eid in seen:
                continue
            geom = el.get("geometry") or []
            if len(geom) < 4:
                continue
            ring = [[round(pt["lon"], 5), round(pt["lat"], 5)] for pt in geom if "lat" in pt and "lon" in pt]
            if len(ring) < 4:
                continue
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            area_m2 = _ring_area_m2(ring)
            if area_m2 < 45.0:
                continue
            arr = np.asarray(ring[:-1], dtype=float)
            c_lon, c_lat = float(arr[:, 0].mean()), float(arr[:, 1].mean())
            cos_lat = math.cos(math.radians(c_lat))
            d2 = (h_lat - c_lat) ** 2 + ((h_lon - c_lon) * cos_lat) ** 2
            idx = int(np.argmin(d2))
            hub_id = str(h_ids[idx])
            zone = str(h_zones[idx])
            tags = el.get("tags") or {}
            height_m, levels = _parse_height_m(tags, zone, area_m2)

            seen.add(eid)
            by_hub[hub_id].append(
                {
                    "type": "Feature",
                    "properties": {
                        "osm_id": f"way/{eid}",
                        "hub_id": hub_id,
                        "zone_type": zone,
                        "height_m": height_m,
                        "levels": levels,
                        "_sort_area": area_m2,
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )

    # Balanced cap per hub so all 7 dense hubs get rich 3D extrusions at 60 FPS
    per_hub_cap = max(120, MAX_BUILDINGS_TOTAL // max(len(h_ids), 1))
    features: list[dict[str, Any]] = []
    for hid, items in by_hub.items():
        items.sort(key=lambda f: (-f["properties"]["height_m"], -f["properties"]["_sort_area"]))
        for f in items[:per_hub_cap]:
            f["properties"].pop("_sort_area", None)
            features.append(f)

    if not features:
        source = "deterministic_fallback"
        features = _fallback_buildings_for_hubs(hubs_df)

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "source": source,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "hub_ids": [str(h) for h in h_ids],
            "radius_m": BUILDING_RADIUS_M,
            "feature_count": len(features),
        },
        "features": features,
    }
    return geojson, source


def main() -> None:
    if not STATIONS_PATH.exists():
        raise FileNotFoundError("Run `python -m ml.pipelines.fetch_delhi_data` first.")
    stations_df = pd.read_parquet(STATIONS_PATH)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Building Delhi NCT boundary & district outlines...")
    boundary_gj, b_src = build_boundary_geojson()
    BOUNDARY_OUT_PATH.write_text(json.dumps(boundary_gj), encoding="utf-8")
    print(f"      {BOUNDARY_OUT_PATH.name}: {boundary_gj['metadata']['feature_count']} features, {BOUNDARY_OUT_PATH.stat().st_size / 1024:.1f} KB ({b_src})")

    print("[2/3] Building major arterial road traffic corridors...")
    roads_gj, r_src = build_roads_geojson(stations_df)
    ROADS_OUT_PATH.write_text(json.dumps(roads_gj), encoding="utf-8")
    print(f"      {ROADS_OUT_PATH.name}: {roads_gj['metadata']['feature_count']} segments, {ROADS_OUT_PATH.stat().st_size / 1024:.1f} KB ({r_src})")

    print("[3/3] Building extruded 3D building footprints around key dense hubs...")
    bldgs_gj, bl_src = build_buildings_geojson(stations_df)
    BUILDINGS_OUT_PATH.write_text(json.dumps(bldgs_gj), encoding="utf-8")
    print(f"      {BUILDINGS_OUT_PATH.name}: {bldgs_gj['metadata']['feature_count']} polygons, {BUILDINGS_OUT_PATH.stat().st_size / 1024:.1f} KB ({bl_src})")


if __name__ == "__main__":
    main()
