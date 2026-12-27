# AtmosTwin AI — Week 2 Forecasting, Uncertainty & XAI Benchmarks

**Generated UTC:** `2026-12-27T15:43:49.210229+00:00`  
**Target:** Station-level hourly $\text{PM}_{2.5}$ ($\mu\text{g/m}^3$) across 22 Delhi NCT hubs  
**Uncertainty Target:** 90% finite-sample coverage ($\alpha = 0.10$)

## 1. Strict Time-Based Split (72-Hour Embargo, Zero Leakage)

| Split | Origin Count | Station-Samples / Horizon | Origin Window |
| :--- | :---: | :---: | :--- |
| **Train** | 6116 | 134,552 | `2025-12-30 00:00:00` → `2026-09-10 19:00:00` |
| **Validation / Calibration** | 1189 | 26,158 | `2026-09-13 20:00:00` → `2026-11-02 08:00:00` |
| **Held-Out Test** | 1189 | 26,158 | `2026-11-05 09:00:00` → `2026-12-24 21:00:00` |

## 2. Multi-Horizon Forecast Benchmark (Held-Out Test Set)

| Model | Horizon | RMSE ↓ | MAE ↓ | R² ↑ | 90% Coverage % | Mean Width (MPIW) ↓ | Winkler Score ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | +24h | 54.08 | 40.03 | 0.320 | 68.8% | 93.8 | 317.4 |
| Persistence | +48h | 71.86 | 53.34 | -0.203 | 68.5% | 118.6 | 431.1 |
| Persistence | +72h | 80.83 | 61.81 | -0.530 | 62.9% | 129.1 | 498.7 |
| LightGBM Quantile + CQR | +24h | 40.55 | 29.68 | 0.617 | 86.8% | 120.0 | 194.8 |
| LightGBM Quantile + CQR | +48h | 43.88 | 32.41 | 0.552 | 83.8% | 124.4 | 228.2 |
| LightGBM Quantile + CQR | +72h | 46.02 | 33.78 | 0.504 | 84.3% | 129.4 | 244.7 |
| Wind-Aware ST-GNN (Split Conf) | +24h | 41.72 | 30.94 | 0.595 | 70.7% | 75.9 | 229.0 |
| Wind-Aware ST-GNN (Causal ACI) | +24h | 41.72 | 30.94 | 0.595 | 86.8% | 118.8 | 188.0 |
| Wind-Aware ST-GNN (Split Conf) | +48h | 47.64 | 35.56 | 0.471 | 70.3% | 89.7 | 260.6 |
| Wind-Aware ST-GNN (Causal ACI) | +48h | 47.64 | 35.56 | 0.471 | 85.5% | 135.5 | 228.6 |
| Wind-Aware ST-GNN (Split Conf) | +72h | 48.72 | 34.82 | 0.444 | 75.0% | 94.7 | 261.2 |
| Wind-Aware ST-GNN (Causal ACI) | +72h | 48.72 | 34.82 | 0.444 | 86.9% | 145.4 | 253.8 |
| Hybrid Ensemble (LightGBM + ST-GNN) | +24h | 39.76 | 29.37 | 0.632 | 87.6% | 112.8 | 177.1 |
| Hybrid Ensemble (Static Split Conf) | +24h | 39.76 | 29.37 | 0.632 | 71.7% | 74.2 | 214.0 |
| Hybrid Ensemble (LightGBM + ST-GNN) | +48h | 44.44 | 33.01 | 0.540 | 86.1% | 129.4 | 208.1 |
| Hybrid Ensemble (Static Split Conf) | +48h | 44.44 | 33.01 | 0.540 | 71.8% | 85.7 | 237.9 |
| Hybrid Ensemble (LightGBM + ST-GNN) | +72h | 45.58 | 32.70 | 0.513 | 87.4% | 134.7 | 226.1 |
| Hybrid Ensemble (Static Split Conf) | +72h | 45.58 | 32.70 | 0.513 | 74.7% | 90.2 | 238.6 |
| Persistence | Mean (24-72h) | 68.92 | 51.73 | -0.138 | 66.7% | 113.8 | 415.8 |
| LightGBM Quantile + CQR | Mean (24-72h) | 43.48 | 31.96 | 0.558 | 84.9% | 124.6 | 222.6 |
| Wind-Aware ST-GNN (Split Conf) | Mean (24-72h) | 46.03 | 33.77 | 0.504 | 72.0% | 86.8 | 250.3 |
| Wind-Aware ST-GNN (Causal ACI) | Mean (24-72h) | 46.03 | 33.77 | 0.504 | 86.4% | 133.2 | 223.5 |
| Hybrid Ensemble (LightGBM + ST-GNN) | Mean (24-72h) | 43.26 | 31.69 | 0.562 | 87.0% | 125.6 | 203.8 |
| Hybrid Ensemble (Static Split Conf) | Mean (24-72h) | 43.26 | 31.69 | 0.562 | 72.7% | 83.3 | 230.2 |

## 3. Global SHAP Driver Rankings (+24h / +48h / +72h)

| Rank | +24h Top Driver (mean \|SHAP\|) | +48h Top Driver (mean \|SHAP\|) | +72h Top Driver (mean \|SHAP\|) |
| :---: | :--- | :--- | :--- |
| 1 | Current PM2.5 (t) (`16.02`) | 24h Mean Forecast Ventilation (`19.32`) | 24h Mean Forecast Ventilation (`16.97`) |
| 2 | 24h Mean Forecast Ventilation (`13.82`) | Current PM2.5 (t) (`9.65`) | Current PM2.5 (t) (`6.32`) |
| 3 | PM2.5 (t-1h) (`4.65`) | PM2.5 (t-72h) (`5.25`) | PM2.5 (t-48h) (`5.58`) |
| 4 | Forecast Upwind Ventilation (`4.45`) | Forecast Upwind Ventilation (`4.16`) | 24h Mean Forecast Precipitation (`4.63`) |
| 5 | PM2.5 (t-24h) (`3.36`) | PM2.5 (t-1h) (`3.77`) | Forecast Upwind Ventilation (`4.17`) |
| 6 | 24h Mean Forecast Wind Speed (`2.57`) | 24h Mean Forecast Precipitation (`2.89`) | Origin O3 (t) (`3.10`) |
| 7 | 24h Mean Forecast BLH (m) (`2.26`) | Origin O3 (t-24h) (`2.39`) | 24h Mean Forecast Humidity (%) (`3.00`) |
| 8 | Carbon Monoxide Lag24 (`2.10`) | 24h Mean Forecast Wind Speed (`2.35`) | 24h Mean Forecast BLH (m) (`2.78`) |
| 9 | 24h Mean Forecast Precipitation (`1.89`) | 24h Mean Forecast Humidity (%) (`2.31`) | PM2.5 (t-72h) (`2.53`) |
| 10 | Forecast Boundary Layer Height (m) (`1.72`) | Forecast Boundary Layer Height (m) (`1.94`) | Origin Temperature (°C) (`2.25`) |
