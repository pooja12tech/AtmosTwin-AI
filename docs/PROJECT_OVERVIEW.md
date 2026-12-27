# AtmosTwin AI — Project Overview & Master Blueprint

**Full Academic Title:**  
*AtmosTwin AI: An Equity-Aware Spatio-Temporal Digital Twin for Urban Air Quality Forecasting and Constrained Decarbonization Policy Optimization*

**Target Region:** National Capital Territory (NCT) of Delhi (22 monitoring hubs)  
**Workspace Path:** `D:\Atmos twin AI`  
**Timeline:** 6-Week Sprint (Major Final-Year Project)

---

## 1. Executive Summary & Core Idea
**AtmosTwin AI** is an interactive urban environmental digital twin that combines real-time/historical air quality and weather data, geospatial modeling, deep learning, explainable AI, and multi-objective optimization. Instead of only displaying static pollution readings, it allows policymakers and planners to:
1. **Forecast** urban air quality ($\text{PM}_{2.5}$ / CPCB AQI) 24–72 hours ahead with calibrated uncertainty intervals.
2. **Track** local air pollutants ($\mu\text{g/m}^3$) separately from greenhouse gas emissions ($\text{tonnes }\text{CO}_2\text{e}$).
3. **Simulate** "What-If" interventions (traffic cuts, EV adoption, diesel restrictions, building energy savings, urban greening).
4. **Optimize** intervention mixes automatically under strict financial budget and mobility constraints while prioritizing **Environmental Equity** (protecting densely populated wards, schools, and hospitals).
5. **Explain** predictions and policy trade-offs using SHAP attribution and a tool-grounded AI reasoning assistant.

---

## 2. Why It Stands Out (Gaps Filled vs. Existing Systems)

| Capability | Govt. Systems (e.g., Delhi IITM DSS) | Carbon Trackers (e.g., Google EIE / Climate TRACE) | Typical Student ML Projects | **AtmosTwin AI** |
| :--- | :---: | :---: | :---: | :---: |
| **72h Air Quality Forecast** | Numerical Physics | ❌ None | Basic LSTM / RF | **Wind-Directed ST-GNN** |
| **Calibrated Uncertainty** | ❌ Deterministic | ❌ None | ❌ Point estimates | **90% Conformal Intervals** |
| **Separate $\text{PM}_{2.5}$ & $\text{CO}_2\text{e}$** | Air quality only | Carbon only | Mixed/confused | **Dual Scientific Twin** |
| **Budget-Constrained Optimizer** | Manual "What-If" | ❌ None | ❌ None | **NSGA-II Pareto Optimizer** |
| **Environmental Equity** | ❌ City averages | ❌ None | ❌ None | **Population + School/Hospital Weighted** |
| **XAI + Grounded Assistant** | Closed / expert-only | Static charts | Unconnected chatbot | **SHAP + Tool-Grounded LLM** |

### Five Key Technical Differentiators
1. **Wind-Directed Spatio-Temporal Graph:** Models Delhi's 22 hubs as a directed graph where edge weights combine spatial decay and wind-vector alignment (`wind_u`, `wind_v`), capturing upwind-to-downwind pollutant transport.
2. **Strict Scientific Separation ($\text{PM}_{2.5}$ vs. $\text{CO}_2\text{e}$):** Models local atmospheric dispersion ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2$) independently from sectoral greenhouse gas inventories (Transport, Power/Buildings, Industry).
3. **Calibrated Uncertainty Quantification:** Wraps forecasts with Split Conformal Prediction / Quantile intervals so every prediction reports a verified confidence band alongside empirical coverage %.
4. **Environmental Equity Objective:** Uses OpenStreetMap school/hospital proximity counts and ward population density to compute an `equity_weight` per hub, preventing optimization from shifting pollution toward vulnerable communities.
5. **Constrained Multi-Objective Optimization (NSGA-II):** Replaces unstable RL training with `pymoo` NSGA-II to produce Pareto-optimal policy portfolios under explicit ₹ budget and mobility limits.

---

## 3. Tech Stack & Machine Environment

* **Hardware & Runtime:** Windows, NVIDIA GeForce RTX 2050 (4 GB VRAM), Python `3.13.2` (`.venv`), Node `v24.20.0`, Git `2.55.0`.
* **Storage & Drive Policy:** All virtual environments, package caches, temp directories, and ML caches are locked to `D:\Atmos twin AI\.cache` via `use-d-drive.ps1` and `.venv\pip.ini` to keep `C:\` free.
* **Data & Backend:** `httpx`, `pandas`, `numpy`, `pyarrow`, `duckdb`, `fastapi`, `uvicorn`, `pydantic`.
* **ML, XAI & Optimization:** `torch`, `lightgbm`, `scikit-learn`, `scipy`, `shap`, `pymoo`.
* **Frontend (Weeks 4–5):** React + TypeScript + Vite + Tailwind CSS + MapLibre GL JS + Deck.gl + Recharts.
* **Free Data Sources:**
  * **Open-Meteo Air Quality & Weather APIs** (hourly pollutants, wind vectors, temperature, RH, surface pressure, boundary layer height — zero API key required).
  * **Optional OpenAQ v3 API** (ground CAAQMS stations when `OPENAQ_API_KEY` is provided).
  * **OpenStreetMap Overpass API** (real Delhi schools, hospitals, and road context).
  * **ARAI / IPCC Emission Factors** (calibrated Indian transport & energy $\text{CO}_2\text{e}$ factors).

---

## 4. Current Repository Status (Week 1 Completed)

### Already Built & Verified
* `ml/pipelines/delhi_stations.py` — Registry of 22 representative Delhi CAAQMS hubs (`traffic_hub`, `industrial`, `residential`, `commercial`, `background`) with district and population density metadata.
* `ml/pipelines/fetch_delhi_data.py` — Ingested `49,104` hourly rows (`47,850` historical rows from `2026-09-18` to `2026-12-19` + 3-day horizon; historical $\text{PM}_{2.5}$ range `9.6`–`295.2` µg/m³, mean `96.4` µg/m³), engineered `wind_u`, `wind_v`, `ventilation_index`, cyclical calendar features, and CPCB $\text{PM}_{2.5}$ AQI (`cpcb_aqi_pm25`).
* `ml/pipelines/build_spatial_graph.py` — Computed haversine distances/bearings, built **300 directed spatial/wind edges**, and fetched real OpenStreetMap school/hospital counts to score `equity_weight` (top zones: `Patparganj 1.0000`, `Jahangirpuri 0.9543`, `Wazirpur 0.9317`, `Anand Vihar 0.9095`).
* `data/processed/atmostwin.duckdb` & Parquet artifacts (`delhi_stations.parquet`, `delhi_hourly_env.parquet`, `delhi_graph_edges.parquet`, `delhi_latest_wind_edges.parquet`, `delhi_spatial_matrices.npz`).

---

## 5. Remaining Build Roadmap (Weeks 2–6)

* **Week 2 — Forecasting, Uncertainty & Benchmarks (`ml/models/`, `ml/evaluation/`):**
  * Strict time-based train/val/test split (no leakage).
  * Train Persistence baseline, LightGBM Quantile (+24h/+48h/+72h), and PyTorch Wind-Aware ST-GNN.
  * Add Split Conformal Prediction (90% coverage) + SHAP explainability.
  * Save benchmark table (`RMSE`, `MAE`, `R²`, `Coverage %`) to `docs/benchmarks.md` and `docs/benchmarks.json`.
* **Week 3 — Carbon Inventory, What-If Simulator & Equity Optimizer (`ml/optimization/`):**
  * Implement calibrated Delhi sectoral $\text{CO}_2\text{e}$ inventory + What-If policy simulation equations.
  * Implement `pymoo` NSGA-II optimizer minimizing $\text{CO}_2\text{e}$, equity-weighted $\text{PM}_{2.5}$ exposure, and cost under budget/congestion constraints.
* **Week 4 — FastAPI Backend & 2.5D Digital Twin Map (`backend/`, `frontend/`):**
  * Expose `/stations`, `/forecast/{station_id}`, `/simulate`, `/optimize`, `/explain/{station_id}`, `/chat`.
  * Build MapLibre GL + Deck.gl interactive Delhi map with pollution heatmap, wind-graph edges, equity overlay, and 72h uncertainty charts.
* **Week 5 — Policy Lab UI, XAI Panel & Grounded AI Assistant:**
  * Interactive What-If sliders, NSGA-II Pareto policy recommender cards, SHAP driver waterfall, and tool-calling LLM assistant.
* **Week 6 — Testing, Thesis Figures & Viva Defense:**
  * Export publication-quality architecture & ablation plots, finalize documentation, and record a 3-minute backup demo video.
