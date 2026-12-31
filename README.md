# AtmosTwin AI

**An Equity-Aware Spatio-Temporal Digital Twin for Urban Air Quality Forecasting and Constrained Decarbonization Policy Optimization (Delhi NCT)**

> **Live Demo:** `<Add Vercel URL after deployment>` · **API Docs:** `<Add Render URL>/docs`

AtmosTwin AI models Delhi's **22 air quality monitoring hubs** as a dynamic wind-directed spatial graph—combining multi-horizon $\text{PM}_{2.5}$ forecasting, **90% conformal uncertainty intervals**, **SHAP explainability**, a strictly decoupled sectoral **$\text{CO}_2\text{e}$ inventory**, and **NSGA-II equity-aware policy optimization** inside an interactive 2.5D web digital twin.

---

## Why AtmosTwin AI? (Gap Matrix)

| Capability | Govt. Systems (e.g., Delhi IITM DSS) | Carbon Trackers (e.g., Google EIE / Climate TRACE) | Typical Student ML Projects | **AtmosTwin AI** |
| :--- | :---: | :---: | :---: | :---: |
| **72h Air Quality Forecast** | Numerical Physics | ❌ None | Basic LSTM / RF | **Wind-Directed ST-GNN + LightGBM** |
| **Calibrated Uncertainty** | ❌ Deterministic | ❌ None | ❌ Point estimates | **90% Conformal Intervals (CQR + Split)** |
| **Separate $\text{PM}_{2.5}$ & $\text{CO}_2\text{e}$** | Air quality only | Carbon only | Mixed / confused | **Dual Scientific Twin** |
| **Budget-Constrained Optimizer** | Manual "What-If" | ❌ None | ❌ None | **NSGA-II Pareto Optimizer** |
| **Environmental Equity** | ❌ City averages | ❌ None | ❌ None | **Population + School/Hospital Weighted** |
| **XAI + Grounded Assistant** | Closed / expert-only | Static charts | Unconnected chatbot | **SHAP + Tool-Grounded LLM** |

---

## Core Architecture (11 Integrated Modules)

1. **Dynamic Data, OpenAQ v3 Live Blending & Wind-Directed Spatial Graph (`ml/pipelines/`)**
   - Ingests 12 months of hourly Open-Meteo air quality (CAMS: PM2.5, PM10, NO₂, SO₂, CO, O₃) & ERA5 archive meteorology (incl. boundary layer height, wind vectors, temperature, RH, pressure) across 22 Delhi hubs (`194,304` hourly rows, `15.76 MB` in `data/processed/atmostwin.duckdb`).
   - Optionally blends live **OpenAQ v3** ground-station readings within `6 km` (`0.70 * ground + 0.30 * CAMS`) when `OPENAQ_API_KEY` is configured (`openaq_blend.py`), surfacing `openaq_matched_hubs` and `data_source_summary`.
   - Builds `300` directed spatial edges weighted by Gaussian distance decay and wind-vector alignment, plus ward `equity_weight` (`[0.3820, 1.0000]`) from population density and OSM school/hospital counts within `2.5 km`.
2. **Offline City Geometry, 3D Buildings & Arterial Road Traffic (`ml/pipelines/build_city_geometry.py`)**
   - Simplified Delhi NCT outer boundary & districts (`14` features), arterial road traffic corridors (`2,304` segments tagged with `traffic_load` easing dynamically under policy cuts), and extruded 3D buildings (`1,746` polygons) around dense hubs.
3. **Satellite Vegetation (NDVI) & Urban Heat Island / LST Layers (`ml/pipelines/`)**
   - OpenStreetMap green-cover polygons (`4,769` analyzed, `646` exported, `38` key lungs incl. Central Ridge, Sanjay Van, Asola, Yamuna floodplains) with calibrated station `ndvi_score` & `green_cover_pct`.
   - Live Open-Meteo daytime LST/UHI grid (`576` IDW points, empirical NDVI–UHI Pearson `r = -0.897`), heat-risk tiers, and simulated tree/building/traffic UHI cooling (`uhi_cooling_c`).
4. **Multi-Horizon Hybrid Forecasting, Causal ACI & Multi-Pollutant AQI (`ml/models/`, `ml/evaluation/`)**
   - Strict chronological split with 72-hour embargo (`6,116` train / `1,189` calibration / `1,189` test origins across all 4 Delhi seasons).
   - **Hybrid Stacked Ensemble (LightGBM + residual-skip Wind-Aware ST-GNN)** with validation-learned per-horizon weights and **Causal Adaptive Conformal Inference (ACI)** 90% uncertainty bands.
   - Residual-delta LightGBM + Split Conformal multi-pollutant suite for **PM10, NO₂, O₃, SO₂**, plus authentic max-sub-index **Indian CPCB Composite AQI** with dominant-pollutant reporting.
5. **Explainable AI (`ml/models/explain.py`)**
   - Global & station-level `shap.TreeExplainer` attributions (`data/processed/shap_summary.json`) plus ranked upwind wind-graph contributors.
6. **Carbon Twin, What-If Simulator & NSGA-II Optimizer (`ml/optimization/`)**
   - Calibrated Delhi sectoral CO₂e inventory (Transport, Power/Buildings, Industry) using ARAI, CEA (`0.716 kg CO2e/kWh`), and IPCC factors—strictly separated from PM2.5 dispersion.
   - 6-lever What-If simulator (with NDVI gain & UHI cooling) and `pymoo` NSGA-II constrained optimizer returning `Low-Cost`, `Balanced`, and `Max-Equity` Pareto bundles.
7. **Automated CAQM GRAP Early-Warning Alerts & Presets (`ml/optimization/grap_alerts.py`)**
   - Scans all 22 stations' current AQI and 72h conformal upper bounds (`upper_90`) against official GRAP Stage I–IV thresholds, with 1-click `GRAP II`, `GRAP III`, `GRAP IV`, and `Net-Zero 2035` presets.
8. **Counterfactual "Time-Travel" Historical Smog Replay (`ml/optimization/counterfactual_replay.py`)**
   - Replays notable 72h Delhi smog episodes using actual historical wind/BLH meteorology and accumulation dynamics, computing avoided severe/poor hours and syncing playback directly to the 2.5D map.
9. **Historical Trend & Meteorology Explorer (`GET /history/trends`)**
   - Fast DuckDB SQL analytics over 7/30/90-day daily or hourly windows: dual-axis PM2.5 vs. meteorology charts, 24h diurnal inversion profile, zone breakdown, CPCB AQI distribution, and Pearson correlations.
10. **Public-Health Impact Estimator & Downloadable Policy Brief (`health_impact.py`, `report_generator.py`)**
    - Estimates residents moved to cleaner AQI tiers, schools/hospitals ≤ 200 AQI, equity benefit ratio, clean-air person-days gained, and a transparent WHO concentration-response proxy (`RR = 1.012 / 10 µg/m³`), with 1-click **HTML Print-to-PDF**, **Markdown**, and **JSON** export (`POST /reports/policy-brief`).
11. **Multi-Turn Tool-Grounded AI Assistant & Cloud-Ready Stack (`backend/`, `frontend/`)**
    - FastAPI backend exposing all 16+ REST endpoints and multi-turn `/chat` (`history` + automatic intent routing across forecasts, SHAP, GRAP, trends, simulation/health, and NSGA-II optimization; Gemini/Groq via `.env` with deterministic zero-hallucination fallback).
    - React + TypeScript + Vite + Tailwind + MapLibre GL + Deck.gl 2.5D UI across 5 tabs (`2.5D Map & XAI`, `Policy & NSGA-II Lab`, `Time-Travel`, `Trends`, `Benchmarks`).

---

## Verified Held-Out Test Benchmarks (`docs/benchmarks.md`)

| Model | Horizon | RMSE ↓ | MAE ↓ | R² ↑ | 90% Coverage % | Mean Width ↓ | Winkler ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence (Split Conf) | Mean (24–72h) | 68.92 | 51.73 | -0.138 | 66.7% | 113.8 | 415.8 |
| Wind-Aware ST-GNN (Causal ACI) | Mean (24–72h) | 46.03 | 33.77 | 0.504 | 86.4% | 133.2 | 223.5 |
| LightGBM Quantile + CQR | Mean (24–72h) | 43.48 | 31.96 | 0.558 | 84.9% | 124.6 | 222.6 |
| **Hybrid Ensemble (LightGBM + ST-GNN)** | **Mean (24–72h)** | **43.26** | **31.69** | **0.562** | **87.0%** | **125.6** | **203.8** |
| **Hybrid Ensemble (LightGBM + ST-GNN)** | **+24h** | **39.76** | **29.37** | **0.632** | **87.6%** | **112.8** | **177.1** |
| Hybrid Ensemble (LightGBM + ST-GNN) | +48h | 44.44 | 33.01 | 0.540 | 86.1% | 129.4 | 208.1 |
| Hybrid Ensemble (LightGBM + ST-GNN) | +72h | 45.58 | 32.70 | 0.513 | 87.4% | 134.7 | 226.1 |

### Visual Results & Thesis Figures (`docs/figures/`)

| Model Benchmarks | 72h Conformal Forecast |
| :---: | :---: |
| ![Model Benchmark Comparison](docs/figures/fig1_model_benchmark_comparison.png) | ![72h Conformal Forecast](docs/figures/fig2_72h_conformal_forecast.png) |

| Environmental Equity Impact | NSGA-II Pareto Front |
| :---: | :---: |
| ![Equity Exposure Before vs After](docs/figures/fig3_equity_exposure_before_after.png) | ![NSGA-II Pareto Front](docs/figures/fig4_nsga2_pareto_front.png) |

---

## Tech Stack & Data Sources

* **Frontend:** React, TypeScript, Vite, Tailwind CSS, MapLibre GL JS, Deck.gl, Recharts
* **Backend & Storage:** FastAPI, Pydantic v2, Uvicorn, DuckDB, Apache Parquet
* **ML, XAI & Optimization:** PyTorch, LightGBM, Scikit-Learn, SHAP, PyMOO (NSGA-II)
* **Free Data Sources:** Open-Meteo Air Quality & Weather APIs, OpenAQ v3 (optional), OpenStreetMap Overpass API, ARAI / CEA / IPCC emission factors

## Project Structure

```text
AtmosTwin-AI/
├── backend/app/          # FastAPI server (main.py, schemas.py, services.py)
├── data/processed/       # DuckDB database, Parquet time-series, spatial graph & SHAP summary
├── docs/                 # Project overview, benchmark tables, and 300 DPI thesis figures
├── frontend/             # React + TypeScript + MapLibre GL + Deck.gl 2.5D web UI
├── ml/
│   ├── artifacts/        # Trained LightGBM Quantile & Wind-Aware ST-GNN weights
│   ├── evaluation/       # Benchmark suite & thesis figure exporter
│   ├── models/           # Dataset splits, Persistence, LightGBM, ST-GNN, Conformal, SHAP
│   ├── optimization/     # Sectoral CO2e inventory, What-If simulator, NSGA-II optimizer
│   └── pipelines/        # Open-Meteo/OpenAQ ingestion & OSM spatial graph builder
└── tests/                # Pytest verification suites (test_optimization.py, test_api.py)
```

---

## Quick Start (Local & Offline Viva Demo)

### 1. One-Click Windows Viva Demo
Double-click or run `start-atmostwin.bat` to launch FastAPI (`http://127.0.0.1:8000`) and the frontend (`http://127.0.0.1:5173`) locally—works cleanly offline using stored DuckDB & ML artifacts.

### 2. Manual Development Commands
```powershell
# Optional on Windows: keep pip/npm/torch caches inside ./.cache
. .\use-d-drive.ps1

# Backend
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000

# Frontend
cd frontend
npm run dev

# Regenerate Benchmarks & 300 DPI Thesis Figures
.\.venv\Scripts\python.exe -u -m ml.evaluation.benchmark
.\.venv\Scripts\python.exe -m ml.evaluation.generate_thesis_plots

# Run All Tests
.\.venv\Scripts\python.exe -m pytest -v tests/
```

---

## Deployment

### Docker Compose (Full Stack)
```bash
docker compose up --build
```
* **Backend API:** `http://localhost:8000`
* **Frontend UI:** `http://localhost:5173`

### Cloud Deployment (Render + Vercel)
1. **Backend (Render):** Deploy this repository using [`render.yaml`](render.yaml) (`Dockerfile`, health check `/health`). Optionally set `OPENAQ_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY` in Render environment variables.
2. **Frontend (Vercel):** Import `frontend/` in Vercel using [`frontend/vercel.json`](frontend/vercel.json), and set `VITE_API_BASE_URL` to your deployed Render backend URL (e.g., `https://atmostwin-ai-backend.onrender.com`).

---

## Author & License
* **Project Type:** Final Year Major Project (B.Tech / AI & Data Science)
* **License:** MIT License *(add via GitHub or `LICENSE` file)*
