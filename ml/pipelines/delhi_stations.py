"""Registry of 22 representative Delhi NCT air quality monitoring hubs.

Coordinates correspond to real CPCB/DPCC/IMD CAAQMS station locations across
industrial, traffic-heavy, residential, commercial, and background zones.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DelhiStation:
    """Metadata for a Delhi monitoring hub and its surrounding catchment."""

    station_id: str
    name: str
    latitude: float
    longitude: float
    zone_type: str  # traffic_hub | industrial | residential | commercial | background
    district: str
    pop_density_per_km2: int  # Approximate ward/catchment density (WorldPop/Census scale)
    traffic_intensity_index: float  # Normalized [0, 1] local road traffic load


DELHI_STATIONS: tuple[DelhiStation, ...] = (
    DelhiStation("DL_ANAND_VIHAR", "Anand Vihar", 28.6468, 77.3164, "traffic_hub", "Shahdara", 34500, 0.96),
    DelhiStation("DL_ITO", "ITO", 28.6286, 77.2410, "traffic_hub", "Central Delhi", 24000, 0.95),
    DelhiStation("DL_RK_PURAM", "RK Puram", 28.5633, 77.1869, "residential", "South West Delhi", 21500, 0.65),
    DelhiStation("DL_PUNJABI_BAGH", "Punjabi Bagh", 28.6740, 77.1310, "traffic_hub", "West Delhi", 29000, 0.88),
    DelhiStation("DL_DWARKA_S8", "Dwarka Sector 8", 28.5710, 77.0719, "residential", "South West Delhi", 23000, 0.62),
    DelhiStation("DL_ROHINI", "Rohini", 28.7325, 77.1199, "residential", "North West Delhi", 31000, 0.72),
    DelhiStation("DL_BAWANA", "Bawana", 28.7762, 77.0511, "industrial", "North Delhi", 12500, 0.58),
    DelhiStation("DL_OKHLA_P2", "Okhla Phase 2", 28.5308, 77.2713, "industrial", "South East Delhi", 27500, 0.84),
    DelhiStation("DL_MANDIR_MARG", "Mandir Marg", 28.6364, 77.2011, "background", "New Delhi", 11000, 0.45),
    DelhiStation("DL_IGI_T3", "IGI Airport T3", 28.5628, 77.1180, "traffic_hub", "South West Delhi", 8500, 0.82),
    DelhiStation("DL_PATPARGANJ", "Patparganj", 28.6238, 77.2872, "industrial", "East Delhi", 32000, 0.79),
    DelhiStation("DL_VIVEK_VIHAR", "Vivek Vihar", 28.6723, 77.3153, "residential", "Shahdara", 35500, 0.74),
    DelhiStation("DL_ASHOK_VIHAR", "Ashok Vihar", 28.6954, 77.1817, "residential", "North West Delhi", 28500, 0.70),
    DelhiStation("DL_JAHANGIRPURI", "Jahangirpuri", 28.7328, 77.1706, "traffic_hub", "North West Delhi", 36000, 0.89),
    DelhiStation("DL_NAJAFGARH", "Najafgarh", 28.5702, 76.9338, "background", "South West Delhi", 9500, 0.42),
    DelhiStation("DL_NARELA", "Narela", 28.8228, 77.1020, "industrial", "North Delhi", 11500, 0.55),
    DelhiStation("DL_MUNDKA", "Mundka", 28.6847, 77.0766, "industrial", "West Delhi", 22000, 0.83),
    DelhiStation("DL_NEHRU_NAGAR", "Nehru Nagar", 28.5679, 77.2505, "commercial", "South East Delhi", 30000, 0.80),
    DelhiStation("DL_SIRIFORT", "Siri Fort", 28.5504, 77.2159, "residential", "South Delhi", 19500, 0.56),
    DelhiStation("DL_SHADIPUR", "Shadipur", 28.6515, 77.1473, "commercial", "West Delhi", 33500, 0.86),
    DelhiStation("DL_WAZIRPUR", "Wazirpur", 28.6998, 77.1655, "industrial", "North West Delhi", 31500, 0.85),
    DelhiStation("DL_SONIA_VIHAR", "Sonia Vihar", 28.7105, 77.2495, "residential", "North East Delhi", 38000, 0.68),
)


def get_stations_records() -> list[dict]:
    """Return station metadata as a list of dictionaries."""
    return [asdict(station) for station in DELHI_STATIONS]
