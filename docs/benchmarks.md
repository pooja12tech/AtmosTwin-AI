# AtmosTwin AI — Week 2 Forecasting, Uncertainty & XAI Benchmarks

**Generated UTC:** `2026-12-17T10:17:38.798169+00:00`  
**Target:** Station-level hourly $\text{PM}_{2.5}$ ($\mu\text{g/m}^3$) across 22 Delhi NCT hubs  
**Uncertainty Target:** 90% finite-sample coverage ($\alpha = 0.10$)

## 1. Strict Time-Based Split (72-Hour Embargo, Zero Leakage)

| Split | Origin Count | Station-Samples / Horizon | Origin Window |
| :--- | :---: | :---: | :--- |
| **Train** | 1359 | 29,898 | `2026-09-21 00:00:00` → `2026-11-16 14:00:00` |
| **Validation / Calibration** | 264 | 5,808 | `2026-11-19 15:00:00` → `2026-11-30 14:00:00` |
| **Held-Out Test** | 264 | 5,808 | `2026-12-03 15:00:00` → `2026-12-14 14:00:00` |

## 2. Multi-Horizon Forecast Benchmark (Held-Out Test Set)

| Model | Horizon | RMSE ↓ | MAE ↓ | R² ↑ | 90% Coverage % | Mean Width (MPIW) ↓ | Winkler Score ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence | +24h | 46.16 | 33.47 | 0.126 | 82.3% | 121.7 | 215.8 |
| Persistence | +48h | 62.16 | 48.43 | -0.848 | 87.2% | 155.0 | 258.4 |
| Persistence | +72h | 77.40 | 61.75 | -1.925 | 83.0% | 184.1 | 314.9 |
| LightGBM Quantile + CQR | +24h | 40.56 | 31.75 | 0.325 | 97.2% | 181.2 | 194.4 |
| LightGBM Quantile + CQR | +48h | 41.73 | 32.82 | 0.167 | 97.7% | 203.5 | 212.7 |
| LightGBM Quantile + CQR | +72h | 40.46 | 31.17 | 0.201 | 96.2% | 200.1 | 213.3 |
| Wind-Aware ST-GNN (Split Conf) | +24h | 51.99 | 38.60 | -0.109 | 95.2% | 190.6 | 218.3 |
| Wind-Aware ST-GNN (Adaptive Conf) | +24h | 51.99 | 38.60 | -0.109 | 90.2% | 204.1 | 264.5 |
| Wind-Aware ST-GNN (Split Conf) | +48h | 54.28 | 41.33 | -0.409 | 95.3% | 203.0 | 233.3 |
| Wind-Aware ST-GNN (Adaptive Conf) | +48h | 54.28 | 41.33 | -0.409 | 94.1% | 235.1 | 304.3 |
| Wind-Aware ST-GNN (Split Conf) | +72h | 39.46 | 32.10 | 0.240 | 100.0% | 204.6 | 204.6 |
| Wind-Aware ST-GNN (Adaptive Conf) | +72h | 39.46 | 32.10 | 0.240 | 99.3% | 228.2 | 229.8 |
| Persistence | Mean (24-72h) | 61.91 | 47.88 | -0.882 | 84.2% | 153.6 | 263.1 |
| LightGBM Quantile + CQR | Mean (24-72h) | 40.92 | 31.91 | 0.231 | 97.0% | 194.9 | 206.8 |
| Wind-Aware ST-GNN (Split Conf) | Mean (24-72h) | 48.58 | 37.34 | -0.093 | 96.8% | 199.4 | 218.7 |
| Wind-Aware ST-GNN (Adaptive Conf) | Mean (24-72h) | 48.58 | 37.34 | -0.093 | 94.5% | 222.5 | 266.2 |

## 3. Global SHAP Driver Rankings (+24h / +48h / +72h)

| Rank | +24h Top Driver (mean \|SHAP\|) | +48h Top Driver (mean \|SHAP\|) | +72h Top Driver (mean \|SHAP\|) |
| :---: | :--- | :--- | :--- |
| 1 | Current PM2.5 (t) (`7.53`) | Forecast Boundary Layer Height (m) (`7.22`) | Forecast Boundary Layer Height (m) (`8.39`) |
| 2 | 24h Mean Forecast BLH (m) (`4.99`) | 24h Mean Forecast BLH (m) (`4.33`) | 24h Mean Forecast Humidity (%) (`3.10`) |
| 3 | Origin Zonal Wind (u) (`4.09`) | 24h Mean Forecast Precipitation (`3.85`) | 24h Mean Forecast Precipitation (`2.85`) |
| 4 | Forecast Boundary Layer Height (m) (`3.40`) | Forecast Upwind Ventilation (`2.97`) | Forecast Upwind Ventilation (`1.87`) |
| 5 | 24h Mean Forecast Precipitation (`3.13`) | 24h Rolling Std PM2.5 (`2.81`) | 24h Mean Forecast BLH (m) (`1.84`) |
| 6 | Forecast Upwind Ventilation (`2.71`) | Origin Zonal Wind (u) (`2.57`) | 72h Rolling Std PM2.5 (`1.75`) |
| 7 | PM2.5 (t-1h) (`2.56`) | Current PM2.5 (t) (`2.41`) | Origin Temperature (°C) (`1.53`) |
| 8 | 24h Rolling Mean PM2.5 (`2.39`) | 24h Rolling Mean PM2.5 (`1.93`) | Forecast Ventilation Index (`1.05`) |
| 9 | 72h Rolling Std PM2.5 (`2.36`) | Origin Boundary Layer Height (m) (`1.77`) | Origin Zonal Wind (u) (`0.89`) |
| 10 | 24h Rolling Std PM2.5 (`2.29`) | Weekly Cycle (sin) (`1.75`) | Origin O3 (t) (`0.82`) |
