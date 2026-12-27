# AtmosTwin AI — Antigravity IDE Execution Playbook (Phase 2 to Deployment)

Follow these steps **in order** inside **`D:\Atmos twin AI`**. Finish and verify each prompt before pasting the next one.

---

## Step 0: Open the Workspace in Antigravity IDE
1. Click **File → Open Folder…** and select **`D:\Atmos twin AI`**.
2. Open a **new chat** in Antigravity IDE.
3. Run **Prompts 1 through 5** sequentially.

---

## Prompt 1 — Phase 2 (Week 2): Forecasting, ST-GNN, Uncertainty & SHAP Benchmarks
```text
Read docs/PROJECT_OVERVIEW.md and .venv/pip.ini. Always run `. .\use-d-drive.ps1` before any pip/python/ml command so all caches and temp files stay on D:\, and use .\.venv\Scripts\python.exe.

Execute Phase 2 (Forecasting, Uncertainty & XAI):
1. Install `lightgbm`, `shap`, `torch`, `pymoo`, `fastapi`, `uvicorn[standard]`, and `pydantic` into `.venv` (check RTX 2050 CUDA availability).
2. Create `ml/models/dataset.py` with a strict chronological train/val/test split (no data leakage) on `data/processed/delhi_hourly_env.parquet` and `delhi_graph_edges.parquet`.
3. Train and evaluate 3 models for +24h, +48h, and +72h PM2.5 forecasting:
   - `ml/models/baselines.py`: Persistence (24h lag) and LightGBM Quantile forecaster.
   - `ml/models/st_gnn.py`: Wind-Aware Spatio-Temporal GNN in PyTorch using the 300 wind-directed edges + GRU temporal encoder.
4. Add Split Conformal Prediction for calibrated 90% prediction intervals and SHAP feature attribution (`ml/models/explainability.py`).
5. Run `ml/evaluation/benchmark_models.py`, save trained model artifacts under `ml/models/artifacts/`, and write a verified comparison table (RMSE, MAE, R², and 90% Interval Coverage %) to `docs/benchmarks.md` and `docs/benchmarks.json`. Verify all scripts run cleanly with zero errors.
```

---

## Prompt 2 — Phase 3 (Week 3): Carbon Inventory, What-If Simulator & Equity Optimizer
```text
Read docs/PROJECT_OVERVIEW.md and docs/benchmarks.md. Keep following the D:\ cache rule (`. .\use-d-drive.ps1`).

Execute Phase 3 (Carbon Twin, What-If Engine & Equity-Aware Policy Optimization):
1. Create `ml/optimization/carbon_inventory.py` implementing a calibrated Delhi Sectoral CO2e Inventory (Transportation, Power/Buildings, Industry) using published Indian/ARAI emission factors—strictly separated from PM2.5/AQI dispersion.
2. Create `ml/optimization/what_if_simulator.py` simulating interventions (traffic reduction %, EV adoption %, diesel vehicle restriction %, building energy efficiency %, solar/grid shift %, urban tree plantation) and comparing Baseline vs. Simulated CO2e, PM2.5 delta, and population-weighted exposure using `equity_weight` from `delhi_stations.parquet`.
3. Create `ml/optimization/policy_optimizer.py` using `pymoo` (NSGA-II) to solve constrained multi-objective policy optimization: minimize CO2e emissions, minimize equity-weighted PM2.5 exposure, and minimize implementation cost under explicit INR budget and maximum mobility-loss constraints. Return 3 labeled Pareto bundles (Low-Cost, Balanced, Max-Equity).
4. Add pytest verification (`tests/test_optimization.py`) and run it to verify non-trivial Pareto trade-offs and physical sanity checks.
```

---

## Prompt 3 — Phase 4A (Week 4): FastAPI Backend & Grounded AI Endpoints
```text
Read docs/PROJECT_OVERVIEW.md. Keep following the D:\ cache rule (`. .\use-d-drive.ps1`).

Execute Phase 4A (FastAPI Backend):
1. Build a modular FastAPI backend in `backend/app/` (`main.py`, `schemas.py`, `services.py`) loading DuckDB/Parquet data, trained Phase 2 forecasting/SHAP artifacts, and Phase 3 simulator/optimizer modules.
2. Implement and test these endpoints:
   - `GET /health`
   - `GET /stations` (all 22 Delhi hubs, latest PM2.5/AQI, equity weights, and wind-directed graph edges)
   - `GET /forecast/{station_id}` (72h hourly forecast with 90% conformal uncertainty bands + baseline comparison)
   - `GET /explain/{station_id}` (SHAP feature drivers + upwind contributing stations)
   - `POST /simulate` (What-If policy simulation vs. baseline)
   - `POST /optimize` (NSGA-II Pareto-optimal policy bundles for given budget & mobility constraint)
   - `POST /refresh-data` (triggers Week 1 Open-Meteo ingestion + graph update)
   - `POST /chat` (Tool-grounded AI reasoning assistant using Gemini/Groq if key is in `.env`, with a deterministic structured-data fallback if no API key is set—never hallucinate numbers).
3. Write API integration tests in `tests/test_api.py`, start the server, and verify every endpoint returns valid JSON with 200 OK.
```

---

## Prompt 4 — Phase 4B (Weeks 4–5): React + MapLibre + Deck.gl 2.5D Digital Twin Frontend
```text
Read docs/PROJECT_OVERVIEW.md and backend/app/main.py. Always run `. .\use-d-drive.ps1` before any `npm` command so npm caches stay on D:\.

Execute Phase 4B (Interactive 2.5D Digital Twin Frontend):
1. Scaffold a React + TypeScript + Vite + Tailwind CSS app inside `frontend/` and install `maplibre-gl`, `deck.gl`, `@deck.gl/react`, `@deck.gl/layers`, `recharts`, and `lucide-react`.
2. Build a clean, modern dark/environmental command-center UI with 4 main views/panels connected live to FastAPI (`http://localhost:8000`):
   - **Dynamic Virtual Delhi Map:** MapLibre GL + Deck.gl 2.5D map showing 22 Delhi hubs, toggleable PM2.5 heatmap/columns, animated wind-transport graph arcs, and Environmental Equity hotspot overlays.
   - **Forecast & XAI Drawer:** Clicking any station opens its 72h PM2.5 forecast chart with shaded 90% conformal uncertainty intervals, SHAP driver bar chart, and upwind contributor list.
   - **Policy Simulator & NSGA-II Optimizer Lab:** Interactive sliders for What-If simulation (Baseline vs. Simulated CO2e, PM2.5, and people protected) plus a Budget/Mobility Optimizer panel showing Pareto trade-off curves and ranked policy bundles.
   - **Model Benchmarks & AI Assistant:** Displays verified model comparison metrics (`RMSE`, `MAE`, `R²`, `Coverage %`) and a chat drawer connected to `/chat`.
3. Run `npm run build` and verify the live frontend + backend together in the browser with zero console or network errors.
```

---

## Prompt 5 — Phase 4C (Week 6): Thesis Figures, Containerization & Live Deployment
```text
Read docs/PROJECT_OVERVIEW.md. Keep following the D:\ cache rule (`. .\use-d-drive.ps1`).

Execute Phase 4C (Testing, Thesis Assets & Deployment):
1. Create `ml/evaluation/generate_thesis_plots.py` to export high-res (300 DPI) PNG charts into `docs/figures/`:
   - Model Benchmark Comparison (Persistence vs. LightGBM vs. Wind-Aware ST-GNN)
   - 72h Forecast with 90% Conformal Uncertainty Calibration
   - Environmental Equity Exposure Before vs. After Policy Optimization
   - NSGA-II Cost vs. CO2e vs. Equity Pareto Front
2. Add `Dockerfile` (backend), `frontend/Dockerfile`, `docker-compose.yml`, and a one-click `start-atmostwin.bat` launcher for offline-safe local viva demos.
3. Add deployment configs (`render.yaml` for FastAPI backend + `frontend/vercel.json` for React frontend) and update `README.md` with setup, architecture, benchmark results, and live deployment steps.
4. Run all backend tests, frontend production build, and verify the complete app end-to-end.
```
