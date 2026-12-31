"""Public-Health & Environmental Equity Impact Estimator (Module 8).

Quantifies actionable human-health and vulnerable-population co-benefits for any
What-If policy simulation relative to baseline Delhi NCT air quality:
  - `residents_moved_cleaner_tier`: normalized catchment population shifted to a
    strictly cleaner CPCB AQI category.
  - `schools_moved_below_poor` / `hospitals_moved_below_poor`: sensitive POIs
    within 2.5 km shifted from AQI > 200 (Poor/Very Poor/Severe) to <= 200.
  - `equity_benefit_ratio`: mean PM2.5 reduction at top-quartile equity hubs
    divided by mean PM2.5 reduction at bottom-quartile equity hubs.
  - `clean_air_person_days_gained_yr`: population-weighted annual person-days
    progressed toward India NAAQS 24h PM2.5 standard (60 ug/m3).
  - `estimated_avoided_acute_er_visits_yr`: transparent WHO HRAPIE-style
    log-linear short-term respiratory ER visit proxy
    (RR = 1.012 per 10 ug/m3 PM2.5; beta = ln(1.012)/10 = 0.001193).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Official Delhi NCT approximate population (prevents overlapping 2.5 km double-counting)
DELHI_TOTAL_POPULATION = 20_500_000.0
CATCHMENT_AREA_KM2 = math.pi * (2.5 ** 2)

# Transparent WHO HRAPIE-calibrated acute respiratory ER visit concentration-response proxy
WHO_RR_PER_10UG = 1.012
WHO_BETA_PER_UG = math.log(WHO_RR_PER_10UG) / 10.0
BASELINE_ACUTE_ER_RATE_PER_PERSON_YR = 0.0018  # 1.8 visits per 1,000 residents / yr

NAAQS_PM25_TARGET = 60.0  # India CPCB 24h satisfactory threshold (ug/m3)


def _aqi_tier_index(aqi: float) -> int:
    if aqi <= 50.0:
        return 0  # Good
    if aqi <= 100.0:
        return 1  # Satisfactory
    if aqi <= 200.0:
        return 2  # Moderate
    if aqi <= 300.0:
        return 3  # Poor
    if aqi <= 400.0:
        return 4  # Very Poor
    return 5      # Severe


def compute_health_equity_impact(
    station_impacts: list[dict[str, Any]],
    pop_densities: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute public-health and equity co-benefits from per-station simulation impacts."""
    if not station_impacts:
        return {
            "residents_moved_cleaner_tier": 0,
            "schools_moved_below_poor": 0,
            "hospitals_moved_below_poor": 0,
            "equity_benefit_ratio": 0.0,
            "clean_air_person_days_gained_yr": 0,
            "estimated_avoided_acute_er_visits_yr": 0,
            "methodology_note": "No station impacts provided.",
        }

    n = len(station_impacts)
    if pop_densities is not None and len(pop_densities) == n:
        raw_pop = np.maximum(np.asarray(pop_densities, dtype=float), 100.0) * CATCHMENT_AREA_KM2
    else:
        # Fallback proportional to equity weight if pop density omitted
        raw_pop = np.array([max(float(s.get("equity_weight", 0.5)), 0.1) for s in station_impacts], dtype=float)

    norm_pop = raw_pop * (DELHI_TOTAL_POPULATION / max(float(raw_pop.sum()), 1e-6))

    residents_cleaner = 0.0
    schools_below_poor = 0
    hospitals_below_poor = 0
    person_days_gained = 0.0
    avoided_er_visits = 0.0

    deltas: list[float] = []
    equities: list[float] = []

    for i, st in enumerate(station_impacts):
        base_pm = float(st.get("baseline_pm25", 0.0))
        sim_pm = float(st.get("simulated_pm25", base_pm))
        base_aqi = float(st.get("baseline_aqi", 0.0))
        sim_aqi = float(st.get("simulated_aqi", base_aqi))
        drop_pm = max(0.0, base_pm - sim_pm)

        deltas.append(drop_pm)
        equities.append(float(st.get("equity_weight", 0.5)))

        if _aqi_tier_index(sim_aqi) < _aqi_tier_index(base_aqi):
            residents_cleaner += float(norm_pop[i])

        if base_aqi > 200.0 and sim_aqi <= 200.0:
            schools_below_poor += int(st.get("schools_within_2_5km", 0))
            hospitals_below_poor += int(st.get("hospitals_within_2_5km", 0))

        # Clean-air person-days gained/yr toward NAAQS 60 ug/m3 standard
        if base_pm > NAAQS_PM25_TARGET and drop_pm > 0.0:
            progress_frac = min(1.0, drop_pm / max(base_pm - NAAQS_PM25_TARGET, 30.0))
            person_days_gained += float(norm_pop[i]) * 365.0 * progress_frac

        # Transparent WHO short-term concentration-response proxy for acute respiratory ER visits
        if drop_pm > 0.0:
            rel_reduction = 1.0 - math.exp(-WHO_BETA_PER_UG * drop_pm)
            avoided_er_visits += float(norm_pop[i]) * BASELINE_ACUTE_ER_RATE_PER_PERSON_YR * rel_reduction

    eq_arr = np.asarray(equities, dtype=float)
    d_arr = np.asarray(deltas, dtype=float)
    if float(d_arr.sum()) <= 1e-6:
        equity_benefit_ratio = 0.0
    else:
        q75 = float(np.percentile(eq_arr, 75))
        q25 = float(np.percentile(eq_arr, 25))
        top_drop = float(d_arr[eq_arr >= q75].mean())
        bot_drop = float(d_arr[eq_arr <= q25].mean())
        equity_benefit_ratio = round(top_drop / max(bot_drop, 0.05), 2)

    return {
        "residents_moved_cleaner_tier": int(round(residents_cleaner)),
        "schools_moved_below_poor": int(schools_below_poor),
        "hospitals_moved_below_poor": int(hospitals_below_poor),
        "equity_benefit_ratio": float(equity_benefit_ratio),
        "clean_air_person_days_gained_yr": int(round(person_days_gained)),
        "estimated_avoided_acute_er_visits_yr": int(round(avoided_er_visits)),
        "methodology_note": (
            "Proxy estimate using normalized Delhi NCT population (20.5M, non-overlapping catchments), "
            "India NAAQS 60 ug/m3 standard, and WHO HRAPIE-style log-linear acute respiratory ER "
            "response (RR=1.012 per 10 ug/m3 PM2.5, baseline 1.8 visits/1,000 residents/yr). "
            "For policy comparison only; not a clinical epidemiological forecast."
        ),
    }
