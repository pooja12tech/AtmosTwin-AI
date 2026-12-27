"""Automated Delhi CAQM GRAP (Stage I-IV) Early-Warning Engine & Policy Presets (Module 8).

Evaluates current observations AND 72-hour conformal forecast bands (expected AQI
plus 90% conformal upper bound `upper_90` as an uncertainty-aware early-warning
trigger) against official Delhi NCR CAQM GRAP thresholds:
  - Normal / Watch      : AQI <= 200
  - Stage I - Poor      : 201 <= AQI <= 300
  - Stage II - Very Poor: 301 <= AQI <= 400
  - Stage III - Severe  : 401 <= AQI <= 450
  - Stage IV - Severe+  : AQI > 450

Also provides 4 realistic 1-click `PolicyPortfolio` presets:
  - GRAP Stage II
  - GRAP Stage III
  - GRAP Stage IV
  - Net-Zero 2035
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.models.multi_pollutant import compute_cpcb_subindex
from ml.optimization.what_if_simulator import PolicyPortfolio

GRAP_INTERVENTIONS: dict[int, list[str]] = {
    0: [
        "Continue routine dust monitoring and water sprinkling on arterial corridors.",
        "Maintain baseline public transit schedules and automated hotspot alerts.",
    ],
    1: [
        "Enforce mechanized road sweeping and anti-smog gun deployment.",
        "Strict dust-control audits at C&D sites > 500 sq m; ban open waste burning.",
        "Intensify PUC checks and traffic signal optimization at congestion hubs.",
    ],
    2: [
        "Ban coal/firewood use in hotels & open eateries; restrict DG sets except emergency.",
        "Increase metro/bus frequency and raise parking fees to curb private vehicle use.",
        "Targeted dust suppression around industrial estates and unpaved roads.",
    ],
    3: [
        "Halt non-essential construction & demolition; restrict BS-III petrol / BS-IV diesel LMVs.",
        "Transition primary schools (up to Class V) to hybrid/online mode in hotspots.",
        "Mandatory electric/CNG switch for inter-state buses and strict industrial fuel checks.",
    ],
    4: [
        "Ban entry of non-essential diesel trucks & heavy goods vehicles into Delhi NCT.",
        "Shift schools & offices to 50% WFH / hybrid operations during peak inversion hours.",
        "Emergency closure of non-compliant brick kilns, hot-mix plants, and stone crushers.",
    ],
}

GRAP_POLICY_PRESETS: list[dict[str, Any]] = [
    {
        "id": "grap_stage_2",
        "label": "GRAP Stage II",
        "short_label": "GRAP II",
        "target_stage": 2,
        "summary": "DG-set curbs, higher parking fees, transit boost, and targeted dust/urban-greening relief.",
        "policy": PolicyPortfolio(
            traffic_reduction_pct=12.0,
            ev_adoption_pct=15.0,
            diesel_restriction_pct=35.0,
            building_efficiency_pct=15.0,
            solar_grid_shift_pct=15.0,
            urban_trees_thousands=50.0,
        ).to_dict(),
    },
    {
        "id": "grap_stage_3",
        "label": "GRAP Stage III",
        "short_label": "GRAP III",
        "target_stage": 3,
        "summary": "BS-III/IV curbs, strict diesel DG & freight bans, hybrid schools, and rapid building/grid shifts.",
        "policy": PolicyPortfolio(
            traffic_reduction_pct=25.0,
            ev_adoption_pct=30.0,
            diesel_restriction_pct=70.0,
            building_efficiency_pct=20.0,
            solar_grid_shift_pct=25.0,
            urban_trees_thousands=100.0,
        ).to_dict(),
    },
    {
        "id": "grap_stage_4",
        "label": "GRAP Stage IV",
        "short_label": "GRAP IV",
        "target_stage": 4,
        "summary": "Emergency truck ban, 50% WFH/school closure, near-complete diesel restriction & peak mitigation.",
        "policy": PolicyPortfolio(
            traffic_reduction_pct=45.0,
            ev_adoption_pct=45.0,
            diesel_restriction_pct=95.0,
            building_efficiency_pct=30.0,
            solar_grid_shift_pct=35.0,
            urban_trees_thousands=150.0,
        ).to_dict(),
    },
    {
        "id": "net_zero_2035",
        "label": "Net-Zero 2035",
        "short_label": "Net-Zero 2035",
        "target_stage": 0,
        "summary": "Structural decarbonization: 80% EVs, 75% solar grid, deep building efficiency & 500k urban trees.",
        "policy": PolicyPortfolio(
            traffic_reduction_pct=40.0,
            ev_adoption_pct=80.0,
            diesel_restriction_pct=95.0,
            building_efficiency_pct=45.0,
            solar_grid_shift_pct=75.0,
            urban_trees_thousands=500.0,
        ).to_dict(),
    },
]


def classify_grap_stage(aqi: float) -> dict[str, Any]:
    """Classify numeric CPCB AQI into official Delhi CAQM GRAP Stage (0..4)."""
    val = float(max(0.0, aqi))
    if val <= 200.0:
        return {"stage_num": 0, "label": "Normal / Watch", "short_label": "Normal", "severity": "normal"}
    if val <= 300.0:
        return {"stage_num": 1, "label": "Stage I - Poor", "short_label": "Stage I", "severity": "poor"}
    if val <= 400.0:
        return {"stage_num": 2, "label": "Stage II - Very Poor", "short_label": "Stage II", "severity": "very_poor"}
    if val <= 450.0:
        return {"stage_num": 3, "label": "Stage III - Severe", "short_label": "Stage III", "severity": "severe"}
    return {"stage_num": 4, "label": "Stage IV - Severe+", "short_label": "Stage IV", "severity": "severe_plus"}


def _preset_id_for_stage(stage_num: int) -> str:
    if stage_num >= 4:
        return "grap_stage_4"
    if stage_num == 3:
        return "grap_stage_3"
    if stage_num >= 1:
        return "grap_stage_2"
    return "net_zero_2035"


def evaluate_grap_alerts(
    stations: list[dict[str, Any]],
    forecasts_by_station: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Scan all 22 stations' current AQI and 72h conformal forecasts for CAQM GRAP triggers."""
    current_aqis: list[float] = []
    hourly_expected_city: list[list[float]] = [[] for _ in range(72)]
    hourly_upper_city: list[list[float]] = [[] for _ in range(72)]
    alerts: list[dict[str, Any]] = []

    for st in stations:
        sid = str(st["station_id"])
        cur_aqi = float(st.get("latest_cpcb_aqi") or 0.0)
        if cur_aqi == 0.0 and st.get("latest_pm25") is not None:
            cur_aqi = compute_cpcb_subindex("pm2_5", float(st["latest_pm25"]))
        current_aqis.append(cur_aqi)
        cur_stage = classify_grap_stage(cur_aqi)

        fc = forecasts_by_station.get(sid) or {}
        series = fc.get("hourly_series") or []

        peak_exp_aqi = cur_aqi
        peak_up_aqi = cur_aqi
        peak_exp_hour = 0
        peak_up_hour = 0
        first_trigger_hour: int | None = None

        for i, pt in enumerate(series[:72]):
            h_hr = int(pt.get("horizon_hour", i + 1))
            exp_aqi = float(pt.get("cpcb_aqi_forecast") or compute_cpcb_subindex("pm2_5", float(pt.get("pm25_forecast", 0.0))))
            up_pm25 = float(pt.get("upper_90", pt.get("pm25_forecast", 0.0)))
            up_aqi = max(exp_aqi, compute_cpcb_subindex("pm2_5", up_pm25))

            hourly_expected_city[i].append(exp_aqi)
            hourly_upper_city[i].append(up_aqi)

            if exp_aqi > peak_exp_aqi:
                peak_exp_aqi = exp_aqi
                peak_exp_hour = h_hr
            if up_aqi > peak_up_aqi:
                peak_up_aqi = up_aqi
                peak_up_hour = h_hr
            if first_trigger_hour is None and up_aqi > 200.0:
                first_trigger_hour = h_hr

        exp_stage = classify_grap_stage(peak_exp_aqi)
        up_stage = classify_grap_stage(peak_up_aqi)
        uncertainty_escalated = up_stage["stage_num"] > exp_stage["stage_num"]
        is_alert = cur_stage["stage_num"] >= 1 or up_stage["stage_num"] >= 1

        if is_alert:
            rec_stage = max(cur_stage["stage_num"], up_stage["stage_num"])
            trigger_hr = 0 if cur_stage["stage_num"] >= up_stage["stage_num"] else (first_trigger_hour or peak_up_hour)
            alerts.append(
                {
                    "station_id": sid,
                    "name": st.get("name", sid),
                    "zone_type": st.get("zone_type", "unknown"),
                    "equity_weight": round(float(st.get("equity_weight", 0.5)), 4),
                    "schools_within_2_5km": int(st.get("schools_within_2_5km", 0)),
                    "hospitals_within_2_5km": int(st.get("hospitals_within_2_5km", 0)),
                    "current_aqi": round(cur_aqi, 1),
                    "current_stage": cur_stage["label"],
                    "current_stage_num": cur_stage["stage_num"],
                    "expected_peak_aqi": round(peak_exp_aqi, 1),
                    "expected_peak_hour": f"+{peak_exp_hour}h" if peak_exp_hour > 0 else "Now",
                    "expected_stage": exp_stage["label"],
                    "upper_90_peak_aqi": round(peak_up_aqi, 1),
                    "upper_90_stage": up_stage["label"],
                    "upper_90_stage_num": up_stage["stage_num"],
                    "trigger_horizon": f"+{trigger_hr}h" if trigger_hr > 0 else "Now",
                    "uncertainty_escalated": bool(uncertainty_escalated),
                    "recommended_preset_id": _preset_id_for_stage(rec_stage),
                    "recommended_interventions": GRAP_INTERVENTIONS[rec_stage],
                }
            )

    alerts.sort(
        key=lambda a: (
            -a["upper_90_stage_num"],
            -a["current_stage_num"],
            -a["equity_weight"],
            -a["upper_90_peak_aqi"],
        )
    )

    city_cur_aqi = float(np.mean(current_aqis)) if current_aqis else 0.0
    city_exp_means = [float(np.mean(vals)) for vals in hourly_expected_city if vals]
    city_up_means = [float(np.mean(vals)) for vals in hourly_upper_city if vals]
    city_peak_exp_aqi = max([city_cur_aqi] + city_exp_means)
    city_peak_up_aqi = max([city_cur_aqi] + city_up_means)

    cur_city_stage = classify_grap_stage(city_cur_aqi)
    peak_exp_stage = classify_grap_stage(city_peak_exp_aqi)
    peak_up_stage = classify_grap_stage(city_peak_up_aqi)

    early_warning_count = len(alerts)
    uncertainty_escalated_count = sum(1 for a in alerts if a["uncertainty_escalated"])
    total_schools = sum(a["schools_within_2_5km"] for a in alerts)
    total_hospitals = sum(a["hospitals_within_2_5km"] for a in alerts)

    peak_action_stage = max(cur_city_stage["stage_num"], peak_exp_stage["stage_num"], peak_up_stage["stage_num"])
    return {
        "current_grap_stage": cur_city_stage["label"],
        "current_stage_num": cur_city_stage["stage_num"],
        "city_mean_current_aqi": round(city_cur_aqi, 1),
        "forecast_peak_grap_stage": peak_exp_stage["label"],
        "forecast_peak_stage_num": peak_exp_stage["stage_num"],
        "city_peak_expected_aqi": round(city_peak_exp_aqi, 1),
        "forecast_upper_grap_stage": peak_up_stage["label"],
        "forecast_upper_stage_num": peak_up_stage["stage_num"],
        "city_peak_upper_90_aqi": round(city_peak_up_aqi, 1),
        "early_warning_count": early_warning_count,
        "uncertainty_escalated_count": uncertainty_escalated_count,
        "total_exposed_schools_2_5km": total_schools,
        "total_exposed_hospitals_2_5km": total_hospitals,
        "recommended_preset_id": _preset_id_for_stage(peak_action_stage),
        "recommended_interventions": GRAP_INTERVENTIONS[peak_action_stage],
        "alerts": alerts,
        "presets": GRAP_POLICY_PRESETS,
    }
