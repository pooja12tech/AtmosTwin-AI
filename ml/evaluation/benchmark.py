"""Week 2 End-to-End Training, Conformal Calibration, SHAP & Benchmarking Pipeline.

Evaluates on strict chronological Test split (with 72h embargo gaps):
  1. Persistence Baseline (+ Split Conformal 90%)
  2. LightGBM Quantile (+24h / +48h / +72h + CQR 90%)
  3. PyTorch Wind-Aware ST-GNN (+ Split Conformal 90%)

Persists trained artifacts to `ml/artifacts/`, SHAP summary to
`data/processed/shap_summary.json`, and benchmark tables to
`docs/benchmarks.md` and `docs/benchmarks.json`.
"""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from ml.models.conformal import SplitConformalCalibrator, compute_interval_metrics
from ml.models.dataset import HORIZONS, AtmosDataBundle, build_tabular_horizon_frame, load_data_bundle
from ml.models.explain import compute_shap_report
from ml.models.lgbm_quantile import predict_lgbm_quantile, train_lgbm_quantile_suite
from ml.models.persistence import predict_persistence
from ml.models.stgnn import DECODER_HORIZONS, predict_stgnn_for_origins, train_wind_aware_stgnn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _evaluate_persistence(bundle: AtmosDataBundle) -> list[dict]:
    rows: list[dict] = []
    val_idx = bundle.splits.val_idx
    test_idx = bundle.splits.test_idx

    for h in HORIZONS:
        y_cal, p_cal = predict_persistence(bundle, val_idx, h)
        cal = SplitConformalCalibrator.fit(y_cal, p_cal, alpha=0.10)

        y_test, p_test = predict_persistence(bundle, test_idx, h)
        lo, hi = cal.predict_intervals(p_test)
        pt = _point_metrics(y_test, p_test)
        iv = compute_interval_metrics(y_test, lo, hi, alpha=0.10)
        rows.append({"model": "Persistence", "horizon": f"+{h}h", **pt, **iv})

    return rows


def _evaluate_lgbm(bundle: AtmosDataBundle, suite: dict) -> list[dict]:
    rows: list[dict] = []
    test_idx = bundle.splits.test_idx

    for h in HORIZONS:
        X_test, y_test, _ = build_tabular_horizon_frame(bundle, test_idx, h)
        out = predict_lgbm_quantile(suite[h], X_test)
        pt = _point_metrics(y_test, out["y_pred"])
        iv = compute_interval_metrics(y_test, out["lower_90"], out["upper_90"], alpha=0.10)
        rows.append({"model": "LightGBM Quantile + CQR", "horizon": f"+{h}h", **pt, **iv})

    return rows


def _evaluate_stgnn(bundle: AtmosDataBundle, stgnn_art) -> list[dict]:
    rows: list[dict] = []
    test_idx = bundle.splits.test_idx
    preds_grid = predict_stgnn_for_origins(stgnn_art, bundle, test_idx)  # (T_test, 12, N)

    for h in HORIZONS:
        step_idx = DECODER_HORIZONS.index(h)
        y_test = bundle.pm25_grid[test_idx + h].reshape(-1)
        p_test = preds_grid[:, step_idx, :].reshape(-1)

        # Standard Split Conformal
        lo_sc, hi_sc = stgnn_art.conformal_by_horizon[h].predict_intervals(p_test)
        pt = _point_metrics(y_test, p_test)
        iv_sc = compute_interval_metrics(y_test, lo_sc, hi_sc, alpha=0.10)
        rows.append({"model": "Wind-Aware ST-GNN (Split Conf)", "horizon": f"+{h}h", **pt, **iv_sc})

        # Locally Adaptive Split Conformal
        lo_ac, hi_ac = stgnn_art.adaptive_conformal_by_horizon[h].predict_intervals(p_test, scale=p_test)
        iv_ac = compute_interval_metrics(y_test, lo_ac, hi_ac, alpha=0.10)
        rows.append({"model": "Wind-Aware ST-GNN (Adaptive Conf)", "horizon": f"+{h}h", **pt, **iv_ac})

    return rows


def _add_overall_rows(rows: list[dict]) -> list[dict]:
    models_order = []
    for r in rows:
        if r["model"] not in models_order:
            models_order.append(r["model"])

    overall_rows: list[dict] = []
    metric_keys = ("rmse", "mae", "r2", "coverage_pct", "mpiw", "winkler_score")
    for m in models_order:
        sub = [r for r in rows if r["model"] == m]
        avg = {k: float(np.mean([r[k] for r in sub])) for k in metric_keys}
        overall_rows.append({"model": m, "horizon": "Mean (24-72h)", **avg})
    return rows + overall_rows


def _render_markdown(payload: dict) -> str:
    splits = payload["splits"]
    rows = payload["results"]
    shap_global = payload["shap_global"]

    lines = [
        "# AtmosTwin AI — Week 2 Forecasting, Uncertainty & XAI Benchmarks",
        "",
        f"**Generated UTC:** `{payload['generated_utc']}`  ",
        f"**Target:** Station-level hourly $\\text{{PM}}_{{2.5}}$ ($\\mu\\text{{g/m}}^3$) across 22 Delhi NCT hubs  ",
        f"**Uncertainty Target:** 90% finite-sample coverage ($\\alpha = 0.10$)",
        "",
        "## 1. Strict Time-Based Split (72-Hour Embargo, Zero Leakage)",
        "",
        "| Split | Origin Count | Station-Samples / Horizon | Origin Window |",
        "| :--- | :---: | :---: | :--- |",
        f"| **Train** | {splits['train_origins']} | {splits['train_origins'] * 22:,} | `{splits['train_start']}` → `{splits['train_end']}` |",
        f"| **Validation / Calibration** | {splits['val_origins']} | {splits['val_origins'] * 22:,} | `{splits['val_start']}` → `{splits['val_end']}` |",
        f"| **Held-Out Test** | {splits['test_origins']} | {splits['test_origins'] * 22:,} | `{splits['test_start']}` → `{splits['test_end']}` |",
        "",
        "## 2. Multi-Horizon Forecast Benchmark (Held-Out Test Set)",
        "",
        "| Model | Horizon | RMSE ↓ | MAE ↓ | R² ↑ | 90% Coverage % | Mean Width (MPIW) ↓ | Winkler Score ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        lines.append(
            f"| {r['model']} | {r['horizon']} | {r['rmse']:.2f} | {r['mae']:.2f} | "
            f"{r['r2']:.3f} | {r['coverage_pct']:.1f}% | {r['mpiw']:.1f} | {r['winkler_score']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Global SHAP Driver Rankings (+24h / +48h / +72h)",
            "",
            "| Rank | +24h Top Driver (mean \\|SHAP\\|) | +48h Top Driver (mean \\|SHAP\\|) | +72h Top Driver (mean \\|SHAP\\|) |",
            "| :---: | :--- | :--- | :--- |",
        ]
    )

    h24 = shap_global.get("+24h", [])
    h48 = shap_global.get("+48h", [])
    h72 = shap_global.get("+72h", [])
    for idx in range(min(10, len(h24), len(h48), len(h72))):
        lines.append(
            f"| {idx + 1} | {h24[idx]['label']} (`{h24[idx]['mean_abs_shap']:.2f}`) | "
            f"{h48[idx]['label']} (`{h48[idx]['mean_abs_shap']:.2f}`) | "
            f"{h72[idx]['label']} (`{h72[idx]['mean_abs_shap']:.2f}`) |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Delhi hourly dataset & building dynamic wind-directed graphs...", flush=True)
    bundle = load_data_bundle()
    sp = bundle.splits
    print(
        f"      Train origins: {len(sp.train_idx)} | Val/Cal origins: {len(sp.val_idx)} | "
        f"Test origins: {len(sp.test_idx)} (72h embargo enforced)",
        flush=True,
    )

    print("[2/5] Evaluating Persistence baseline (+24h/+48h/+72h) + Split Conformal...", flush=True)
    pers_rows = _evaluate_persistence(bundle)

    print("[3/5] Training LightGBM Quantile (q05/q50/q95) + CQR (90%)...", flush=True)
    lgbm_suite = train_lgbm_quantile_suite(bundle)
    lgbm_rows = _evaluate_lgbm(bundle, lgbm_suite)

    print("[4/5] Training PyTorch Wind-Aware ST-GNN + Split Conformal (90%)...", flush=True)
    stgnn_art = train_wind_aware_stgnn(bundle, epochs=50, batch_size=96, lr=2e-3, hidden_dim=48)
    stgnn_rows = _evaluate_stgnn(bundle, stgnn_art)

    print("[5/5] Computing SHAP global & station-level explanations and saving artifacts...", flush=True)
    shap_report = compute_shap_report(lgbm_suite, bundle)

    with open(ARTIFACTS_DIR / "lgbm_quantile_suite.pkl", "wb") as f:
        pickle.dump(lgbm_suite, f)

    torch.save(
        {
            "state_dict": stgnn_art.model.state_dict(),
            "num_nodes": stgnn_art.model.num_nodes,
            "orig_dim": int(stgnn_art.orig_mean.shape[-1]),
            "fut_dim": int(stgnn_art.fut_mean.shape[-1]),
            "static_dim": int(stgnn_art.static_mean.shape[-1]),
            "hidden_dim": stgnn_art.model.hidden_dim,
            "decoder_horizons": DECODER_HORIZONS,
            "orig_mean": stgnn_art.orig_mean,
            "orig_std": stgnn_art.orig_std,
            "fut_mean": stgnn_art.fut_mean,
            "fut_std": stgnn_art.fut_std,
            "static_mean": stgnn_art.static_mean,
            "static_std": stgnn_art.static_std,
            "pm25_mean": stgnn_art.pm25_mean,
            "pm25_std": stgnn_art.pm25_std,
            "conformal_by_horizon": stgnn_art.conformal_by_horizon,
            "adaptive_conformal_by_horizon": stgnn_art.adaptive_conformal_by_horizon,
            "train_history": stgnn_art.train_history,
        },
        ARTIFACTS_DIR / "stgnn_artifacts.pt",
    )

    with open(PROCESSED_DIR / "shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(shap_report, f, indent=2)

    all_rows = _add_overall_rows(pers_rows + lgbm_rows + stgnn_rows)
    rounded_rows = [
        {
            "model": r["model"],
            "horizon": r["horizon"],
            "rmse": round(r["rmse"], 3),
            "mae": round(r["mae"], 3),
            "r2": round(r["r2"], 4),
            "coverage_pct": round(r["coverage_pct"], 2),
            "mpiw": round(r["mpiw"], 2),
            "winkler_score": round(r["winkler_score"], 2),
        }
        for r in all_rows
    ]

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "splits": {
            "train_origins": int(len(sp.train_idx)),
            "val_origins": int(len(sp.val_idx)),
            "test_origins": int(len(sp.test_idx)),
            "train_start": str(sp.timestamps[sp.train_idx[0]]),
            "train_end": str(sp.timestamps[sp.train_idx[-1]]),
            "val_start": str(sp.timestamps[sp.val_idx[0]]),
            "val_end": str(sp.timestamps[sp.val_idx[-1]]),
            "test_start": str(sp.timestamps[sp.test_idx[0]]),
            "test_end": str(sp.timestamps[sp.test_idx[-1]]),
        },
        "results": rounded_rows,
        "shap_global": shap_report["global_importance"],
    }

    with open(DOCS_DIR / "benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md_text = _render_markdown(payload)
    with open(DOCS_DIR / "benchmarks.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    print("\n=== Benchmark Summary (Mean 24-72h) ===")
    for r in rounded_rows:
        if r["horizon"] == "Mean (24-72h)":
            print(
                f"  {r['model']:<36} | RMSE={r['rmse']:>6.2f} | MAE={r['mae']:>5.2f} | "
                f"R2={r['r2']:>6.3f} | Cov={r['coverage_pct']:>5.1f}% | Width={r['mpiw']:>5.1f}"
            )
    print(f"\nCompleted in {payload['elapsed_seconds']}s -> saved docs/benchmarks.md & docs/benchmarks.json")


if __name__ == "__main__":
    main()
