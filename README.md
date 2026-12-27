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

## Core Architecture

1. **Dynamic Data & Wind-Directed Spatial Graph (`ml/pipelines/`)**
   - Ingests hourly Open-Meteo air quality ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{CO}, \text{O}_3$) & meteorology (wind vectors, boundary layer height, temperature, RH, pressure) plus optional OpenAQ v3 ground readings across 22 Delhi hubs (`194,304` hourly rows spanning 12 months in `data/processed/atmostwin.duckdb`).
   - Builds `300` directed spatial edges weighted by Gaussian distance decay and wind-vector alignment (`wind_u`, `wind_v`).
   - Computes an Environmental Equity Weight (`equity_weight` in `[0.3820, 1.0000]`) from ward population density and OpenStreetMap school/hospital counts within `2.5 km`.
2. **Multi-Horizon Forecasting, Conformal Uncertainty & SHAP (`ml/models/`, `ml/evaluation/`)**
   - **Persistence Baseline**, **LightGBM Quantile (`+24h/+48h/+72h`) + CQR**, **PyTorch Wind-Aware ST-GNN**, and **Hybrid Stacked Ensemble (LightGBM + Wind-Aware ST-GNN)** with **Causal ACI** 90% conformal calibration.
   - Strict chronological split with 72-hour embargo gaps (`6,116` train / `1,189` calibration / `1,189` test origins across all 4 Delhi seasons).
   - Global & station-level `shap.TreeExplainer` attributions saved to `data/processed/shap_summary.json`.
3. **Carbon Twin, What-If Simulator & NSGA-II Optimizer (`ml/optimization/`)**
   - Calibrated Delhi sectoral $\text{CO}_2\text{e}$ inventory (Transportation, Power/Buildings, Industry) using ARAI, CEA (`0.716 kg CO2e/kWh`), and IPCC factors—strictly separated from $\text{PM}_{2.5}$ dispersion.
   - 6-lever What-If simulator with wind-directed upwind spillover and regional NCR background preservation.
   - `pymoo` NSGA-II constrained optimizer minimizing $\text{CO}_2\text{e}$, `equity_weighted_pm25`, and annual INR cost under budget and mobility-loss caps, returning `Low-Cost`, `Balanced`, and `Max-Equity` bundles.
4. **FastAPI Backend & 2.5D Digital Twin UI (`backend/`, `frontend/`)**
   - FastAPI server exposing `/health`, `/stations`, `/forecast/{station_id}`, `/explain/{station_id}`, `/simulate`, `/optimize`, `/refresh-data`, and tool-grounded `/chat` (Gemini/Groq via `.env` with deterministic zero-hallucination fallback).
   - React + TypeScript + Vite + Tailwind CSS + MapLibre GL + Deck.gl 2.5D interactive map, Recharts 72h uncertainty & SHAP charts, Policy Lab, and Benchmarks dashboard.

---

## Verified Held-Out Test Benchmarks (`docs/benchmarks.md`)

| Model | Horizon | RMSE ↓ | MAE ↓ | R² ↑ | 90% Coverage % | Mean Width ↓ | Winkler ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence (Split Conf) | Mean (24–72h) | 68.92 | 51.73 | -0.138 | 66.7% | 113.8 | 415.8 |
| Wind-Aware ST-GNN (Causal ACI) | Mean (24–72h) | 46.03 | 33.77 | 0.504 | 86.4% | 133.2 | 223.5 |
| LightGBM Quantile + CQR | Mean (24–72h) | 43.48 | 31.96 | 0.558 | 84.9% | 124.6 | 222.6 |
| **Hybrid Ensemble (LightGBM + ST-GNN)** | **Mean (24–72h)** | **43.26** | **31.69** | **0.562** | **87.0%** | **125.6** | **203.8** |
| **Hybrid Ensemble (LightGBM + ST-GNN)** | **+24h** | **39.76** | **29.37** | **0.632** | **87.6%** | **112.8** | **177.1** |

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
