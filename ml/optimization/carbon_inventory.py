"""Calibrated Delhi NCT Sectoral CO2e Inventory (ARAI / CEA / IPCC Factors).

Maintains strict scientific separation between local atmospheric pollutant
concentrations (PM2.5/PM10/NO2 in ug/m3) and greenhouse gas mass inventories
(tonnes CO2e/day and annualized MtCO2e/year) across three urban sectors:
  1. Transportation (ARAI tailpipe + well-to-wheel EV grid coupling)
  2. Power / Buildings (CEA India grid factor + backup diesel gensets)
  3. Industry (IPCC/MoEFCC industrial fuel + industrial power)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

# Published Indian / IPCC emission factors used for inventory calibration
EMISSION_FACTORS: dict[str, dict[str, object]] = {
    "ara_2w_petrol_g_per_km": {
        "value": 35.4,
        "unit": "g CO2e / km",
        "source": "ARAI India Emission Factor Repository (Two-Wheelers)",
    },
    "arai_car_petrol_g_per_km": {
        "value": 138.0,
        "unit": "g CO2e / km",
        "source": "ARAI / ICCT India Passenger Car Benchmark",
    },
    "arai_car_cng_g_per_km": {
        "value": 118.0,
        "unit": "g CO2e / km",
        "source": "ARAI CNG Passenger Fleet Factor",
    },
    "arai_diesel_lcv_hdv_g_per_km": {
        "value": 685.0,
        "unit": "g CO2e / km",
        "source": "ARAI / IPCC Diesel Commercial & Heavy Duty",
    },
    "cea_india_grid_kg_per_kwh": {
        "value": 0.716,
        "unit": "kg CO2e / kWh",
        "source": "CEA CO2 Baseline Database for the Indian Power Sector (v19)",
    },
    "solar_lifecycle_kg_per_kwh": {
        "value": 0.045,
        "unit": "kg CO2e / kWh",
        "source": "IPCC AR6 Utility/Rooftop Solar PV Median Lifecycle",
    },
    "ipcc_diesel_litre_kg_co2e": {
        "value": 2.68,
        "unit": "kg CO2e / litre",
        "source": "IPCC 2006 Guidelines Stationary/Mobile Diesel Combustion",
    },
    "ipcc_industrial_png_kg_per_m3": {
        "value": 2.02,
        "unit": "kg CO2e / m3",
        "source": "IPCC Natural Gas / PNG Industrial Combustion",
    },
    "urban_tree_seq_tonnes_per_year": {
        "value": 0.022,
        "unit": "tonnes CO2e / tree / year",
        "source": "TERI / IPCC Urban Forestry Carbon Sequestration Factor",
    },
}

# Calibrated Delhi NCT daily activity baselines (allocated across 22 hubs)
DELHI_DAILY_VKT_MILLION = 178.0          # Million vehicle-km / day across NCT
DELHI_DAILY_BUILDING_GWH = 92.0          # GWh / day residential & commercial electricity
DELHI_DAILY_DG_DIESEL_ML = 1.45          # Million litres / day backup & off-grid diesel
DELHI_DAILY_INDUSTRY_GWH = 24.0          # GWh / day industrial electricity
DELHI_DAILY_INDUSTRY_FUEL_TCO2E = 11200.0  # Direct industrial thermal combustion (PNG/furnace fuels)

# Fleet VKT shares & average EV energy consumption
FLEET_SHARES = {
    "two_wheeler_petrol": 0.36,
    "car_petrol": 0.24,
    "car_cng": 0.16,
    "diesel_commercial_hdv": 0.18,
    "ev_existing": 0.06,
}
EV_KWH_PER_KM = 0.155  # Fleet-weighted (2W/3W/4W/e-bus) charging efficiency

ZONE_BUILDING_MULTIPLIER = {
    "commercial": 1.35,
    "residential": 1.15,
    "traffic_hub": 1.00,
    "industrial": 0.80,
    "background": 0.65,
}

ZONE_INDUSTRY_MULTIPLIER = {
    "industrial": 2.40,
    "traffic_hub": 0.65,
    "commercial": 0.55,
    "residential": 0.35,
    "background": 0.20,
}


@dataclass(frozen=True)
class SectoralEmissions:
    """Daily and annualized CO2e emissions by urban sector."""

    transport_tonnes_day: float
    power_buildings_tonnes_day: float
    industry_tonnes_day: float
    tree_sequestration_tonnes_day: float
    net_total_tonnes_day: float
    annualized_mt_co2e: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 2) for k, v in asdict(self).items()}


def _zone_weights(stations_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized (transport, building, industry) allocation weights across 22 hubs."""
    traffic_w = stations_df["traffic_intensity_index"].to_numpy(dtype=float)
    traffic_w = traffic_w / traffic_w.sum()

    pop = stations_df["pop_density_per_km2"].to_numpy(dtype=float)
    bldg_mult = stations_df["zone_type"].map(ZONE_BUILDING_MULTIPLIER).fillna(1.0).to_numpy(dtype=float)
    bldg_w = pop * bldg_mult
    bldg_w = bldg_w / bldg_w.sum()

    ind_mult = stations_df["zone_type"].map(ZONE_INDUSTRY_MULTIPLIER).fillna(0.5).to_numpy(dtype=float)
    ind_w = ind_mult / ind_mult.sum()

    return traffic_w, bldg_w, ind_w


def compute_sectoral_co2e(
    stations_df: pd.DataFrame,
    traffic_reduction_pct: float = 0.0,
    ev_adoption_pct: float = 0.0,
    diesel_restriction_pct: float = 0.0,
    building_efficiency_pct: float = 0.0,
    solar_grid_shift_pct: float = 0.0,
    urban_trees_thousands: float = 0.0,
) -> tuple[SectoralEmissions, pd.DataFrame]:
    """Compute Delhi NCT sectoral CO2e inventory and per-zone breakdown.

    Strictly models greenhouse gas mass (tonnes CO2e/day) from activity data and
    ARAI/CEA/IPCC factors; does not mix with PM2.5 atmospheric concentrations.
    """
    traf_red = np.clip(traffic_reduction_pct / 100.0, 0.0, 0.80)
    ev_shift = np.clip(ev_adoption_pct / 100.0, 0.0, 1.0)
    diesel_cut = np.clip(diesel_restriction_pct / 100.0, 0.0, 1.0)
    bldg_eff = np.clip(building_efficiency_pct / 100.0, 0.0, 0.80)
    solar_shift = np.clip(solar_grid_shift_pct / 100.0, 0.0, 1.0)
    trees_k = max(float(urban_trees_thousands), 0.0)

    # Effective grid emission factor (kg CO2e / kWh) after solar/renewable shift
    cea_ef = float(EMISSION_FACTORS["cea_india_grid_kg_per_kwh"]["value"])
    solar_ef = float(EMISSION_FACTORS["solar_lifecycle_kg_per_kwh"]["value"])
    grid_ef_kg_per_kwh = (1.0 - solar_shift) * cea_ef + solar_shift * solar_ef

    # 1. Transportation CO2e (ARAI tailpipe + well-to-wheel EV charging)
    # Traffic cut reduces non-freight passenger VKT proportionally; diesel restriction
    # curtails legacy diesel commercial/HDV VKT (65% shifted/curtailed, 35% cleaner CNG/EV)
    total_vkt = DELHI_DAILY_VKT_MILLION * 1e6  # km/day
    pass_scale = 1.0 - traf_red

    vkt_2w_ice = total_vkt * FLEET_SHARES["two_wheeler_petrol"] * pass_scale * (1.0 - ev_shift)
    vkt_car_pet_ice = total_vkt * FLEET_SHARES["car_petrol"] * pass_scale * (1.0 - ev_shift)
    vkt_car_cng = total_vkt * FLEET_SHARES["car_cng"] * pass_scale * (1.0 - 0.50 * ev_shift)
    vkt_diesel = total_vkt * FLEET_SHARES["diesel_commercial_hdv"] * (1.0 - 0.70 * diesel_cut)

    # Displaced ICE VKT becomes EV VKT (paired with existing EV fleet)
    vkt_ev_new = (
        total_vkt * FLEET_SHARES["two_wheeler_petrol"] * pass_scale * ev_shift
        + total_vkt * FLEET_SHARES["car_petrol"] * pass_scale * ev_shift
        + total_vkt * FLEET_SHARES["car_cng"] * pass_scale * (0.50 * ev_shift)
        + total_vkt * FLEET_SHARES["diesel_commercial_hdv"] * (0.20 * diesel_cut)
    )
    vkt_ev_total = total_vkt * FLEET_SHARES["ev_existing"] * (1.0 - 0.35 * traf_red) + vkt_ev_new

    co2_2w = vkt_2w_ice * float(EMISSION_FACTORS["ara_2w_petrol_g_per_km"]["value"]) / 1e6
    co2_car_pet = vkt_car_pet_ice * float(EMISSION_FACTORS["arai_car_petrol_g_per_km"]["value"]) / 1e6
    co2_car_cng = vkt_car_cng * float(EMISSION_FACTORS["arai_car_cng_g_per_km"]["value"]) / 1e6
    co2_diesel_hdv = vkt_diesel * float(EMISSION_FACTORS["arai_diesel_lcv_hdv_g_per_km"]["value"]) / 1e6
    co2_ev_grid = (vkt_ev_total * EV_KWH_PER_KM * grid_ef_kg_per_kwh) / 1000.0
    transport_t_day = float(co2_2w + co2_car_pet + co2_car_cng + co2_diesel_hdv + co2_ev_grid)

    # 2. Power / Buildings CO2e (electricity + backup DG diesel)
    bldg_kwh = DELHI_DAILY_BUILDING_GWH * 1e6 * (1.0 - bldg_eff)
    co2_bldg_elec = (bldg_kwh * grid_ef_kg_per_kwh) / 1000.0
    dg_litres = DELHI_DAILY_DG_DIESEL_ML * 1e6 * (1.0 - 0.75 * diesel_cut) * (1.0 - 0.30 * bldg_eff)
    co2_dg = (dg_litres * float(EMISSION_FACTORS["ipcc_diesel_litre_kg_co2e"]["value"])) / 1000.0
    power_buildings_t_day = float(co2_bldg_elec + co2_dg)

    # 3. Industry CO2e (industrial grid power + process fuel)
    ind_kwh = DELHI_DAILY_INDUSTRY_GWH * 1e6 * (1.0 - 0.30 * bldg_eff)
    co2_ind_elec = (ind_kwh * grid_ef_kg_per_kwh) / 1000.0
    co2_ind_fuel = DELHI_DAILY_INDUSTRY_FUEL_TCO2E * (1.0 - 0.25 * diesel_cut - 0.10 * solar_shift)
    industry_t_day = float(co2_ind_elec + co2_ind_fuel)

    # 4. Urban Tree Carbon Sequestration
    tree_seq_t_yr = float(EMISSION_FACTORS["urban_tree_seq_tonnes_per_year"]["value"])
    tree_seq_t_day = float((trees_k * 1000.0 * tree_seq_t_yr) / 365.0)

    net_total = max(0.0, transport_t_day + power_buildings_t_day + industry_t_day - tree_seq_t_day)
    annualized_mt = (net_total * 365.0) / 1e6

    summary = SectoralEmissions(
        transport_tonnes_day=transport_t_day,
        power_buildings_tonnes_day=power_buildings_t_day,
        industry_tonnes_day=industry_t_day,
        tree_sequestration_tonnes_day=tree_seq_t_day,
        net_total_tonnes_day=net_total,
        annualized_mt_co2e=annualized_mt,
    )

    # Allocate across the 22 station catchments
    traf_w, bldg_w, ind_w = _zone_weights(stations_df)
    eq_w = stations_df["equity_weight"].to_numpy(dtype=float)
    eq_w_norm = eq_w / eq_w.sum()

    zone_df = pd.DataFrame(
        {
            "station_id": stations_df["station_id"],
            "name": stations_df["name"],
            "zone_type": stations_df["zone_type"],
            "transport_co2e_t_day": np.round(transport_t_day * traf_w, 2),
            "power_buildings_co2e_t_day": np.round(power_buildings_t_day * bldg_w, 2),
            "industry_co2e_t_day": np.round(industry_t_day * ind_w, 2),
            "tree_offset_t_day": np.round(tree_seq_t_day * eq_w_norm, 2),
        }
    )
    zone_df["net_co2e_t_day"] = np.round(
        zone_df["transport_co2e_t_day"]
        + zone_df["power_buildings_co2e_t_day"]
        + zone_df["industry_co2e_t_day"]
        - zone_df["tree_offset_t_day"],
        2,
    )

    return summary, zone_df
