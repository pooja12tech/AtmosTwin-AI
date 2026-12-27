"""Generate publication-quality (300 DPI) thesis & viva figures in `docs/figures/`.

Figures exported:
  1. fig1_model_benchmark_comparison.png — Persistence vs. LightGBM + CQR vs. Wind-Aware ST-GNN
  2. fig2_72h_conformal_forecast.png     — 72h Forecast with 90% Conformal Calibration & Test Episode
  3. fig3_equity_exposure_before_after.png — Environmental Equity Exposure Before vs. After Optimization
  4. fig4_nsga2_pareto_front.png         — NSGA-II Cost vs. CO2e vs. Equity Pareto Front
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.app.services import _extend_bundle_for_72h
from ml.models.dataset import HORIZONS, build_tabular_horizon_frame, load_data_bundle
from ml.models.lgbm_quantile import predict_lgbm_quantile
from ml.optimization.policy_optimizer import optimize_policy_portfolios
from ml.optimization.what_if_simulator import load_simulation_context

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def plot_fig1_benchmarks(bench: dict) -> Path:
    rows = bench["results"]
    horizons = ["+24h", "+48h", "+72h", "Mean (24-72h)"]
    models = [
        ("Persistence", "Persistence", "#64748b"),
        ("Wind-Aware ST-GNN (Causal ACI)", "Wind-Aware ST-GNN", "#7c3aed"),
        ("LightGBM Quantile + CQR", "LightGBM + CQR", "#0ea5e9"),
        ("Hybrid Ensemble (LightGBM + ST-GNN)", "Hybrid Ensemble", "#059669"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    x = np.arange(len(horizons))
    width = 0.20

    max_rmse = 0.0
    for idx, (model_key, label, color) in enumerate(models):
        rmses = [
            next(r["rmse"] for r in rows if r["model"] == model_key and r["horizon"] == h)
            for h in horizons
        ]
        max_rmse = max(max_rmse, max(rmses))
        bars = ax1.bar(x + (idx - 1.5) * width, rmses, width, label=label, color=color, edgecolor="white", linewidth=0.6)
        for b in bars:
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.8,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["+24h", "+48h", "+72h", "Mean (24-72h)"])
    ax1.set_ylabel("RMSE (ug/m3) [Lower is Better]")
    ax1.set_title("A. Multi-Horizon Forecast Accuracy (12-Mo Held-Out Test)")
    ax1.set_ylim(0, max_rmse * 1.18)
    ax1.grid(axis="y", alpha=0.8)
    ax1.legend(frameon=True, fontsize=8.0)

    for idx, (model_key, label, color) in enumerate(models):
        covs = [
            next(r["coverage_pct"] for r in rows if r["model"] == model_key and r["horizon"] == h)
            for h in horizons
        ]
        bars = ax2.bar(x + (idx - 1.5) * width, covs, width, label=label, color=color, edgecolor="white", linewidth=0.6)
        for b in bars:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.8,
                f"{b.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    ax2.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.4, label="90% Target Coverage")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["+24h", "+48h", "+72h", "Mean (24-72h)"])
    ax2.set_ylabel("Empirical Coverage (%)")
    ax2.set_title("B. 90% Conformal Uncertainty Calibration")
    ax2.set_ylim(65, 108)
    ax2.grid(axis="y", alpha=0.8)
    ax2.legend(frameon=True, loc="lower right", fontsize=8.5)

    fig.suptitle("AtmosTwin AI — Multi-Horizon Forecasting & Conformal Uncertainty Benchmark (22 Delhi Hubs)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = FIG_DIR / "fig1_model_benchmark_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_conformal_forecast() -> Path:
    bundle = load_data_bundle()
    with open(ARTIFACTS_DIR / "lgbm_quantile_suite.pkl", "rb") as f:
        lgbm_suite = pickle.load(f)

    target_sid = "DL_ANAND_VIHAR"
    s_idx = bundle.station_ids.index(target_sid)

    # Panel A: Held-out Test window (+24h LightGBM + CQR vs Observed)
    test_idx = bundle.splits.test_idx
    X_te, y_te, meta_te = build_tabular_horizon_frame(bundle, test_idx, 24)
    out_te = predict_lgbm_quantile(lgbm_suite[24], X_te)
    mask = (meta_te["station_id"] == target_sid).to_numpy()
    ts_te = meta_te.loc[mask, "target_ts"].to_numpy()
    y_obs = y_te[mask]
    y_pred = out_te["y_pred"][mask]
    lo_90 = out_te["lower_90"][mask]
    hi_90 = out_te["upper_90"][mask]
    cov_anand = float(np.mean((y_obs >= lo_90) & (y_obs <= hi_90)) * 100.0)

    # Panel B: Live 72h Forecast Trajectory (+0h..+72h) from latest observed timestamp
    origin_idx = len(bundle.timestamps) - 1
    ext_bundle = _extend_bundle_for_72h(bundle, origin_idx)
    origin_arr = np.array([origin_idx], dtype=int)
    curr_pm = float(ext_bundle.pm25_grid[origin_idx, s_idx])

    h_pts = [0, 24, 48, 72]
    pred_pts = [curr_pm]
    lo_pts = [curr_pm]
    hi_pts = [curr_pm]
    for h in HORIZONS:
        X_h, _, _ = build_tabular_horizon_frame(ext_bundle, origin_arr, h)
        p_h = predict_lgbm_quantile(lgbm_suite[h], X_h)
        pred_pts.append(float(p_h["y_pred"][s_idx]))
        lo_pts.append(float(p_h["lower_90"][s_idx]))
        hi_pts.append(float(p_h["upper_90"][s_idx]))

    hours = np.arange(0, 73)
    pred_curve = np.interp(hours, h_pts, pred_pts)
    lo_curve = np.interp(hours, h_pts, lo_pts)
    hi_curve = np.interp(hours, h_pts, hi_pts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    ax1.fill_between(ts_te, lo_90, hi_90, color="#10b981", alpha=0.22, label=f"90% CQR Band (Anand Vihar Cov={cov_anand:.1f}%)")
    ax1.plot(ts_te, y_obs, color="#0f172a", linewidth=1.6, label="Observed PM2.5")
    ax1.plot(ts_te, y_pred, color="#059669", linewidth=1.5, linestyle="--", label="LightGBM +24h Median")
    ax1.set_title("A. Held-Out Test Episode (+24h): Anand Vihar")
    ax1.set_ylabel("PM2.5 (ug/m3)")
    ax1.tick_params(axis="x", rotation=25)
    ax1.grid(alpha=0.75)
    ax1.legend(frameon=True, fontsize=8.3)

    ax2.fill_between(hours, lo_curve, hi_curve, color="#0ea5e9", alpha=0.22, label="90% Conformal Uncertainty Band")
    ax2.plot(hours, pred_curve, color="#0284c7", linewidth=2.2, label="LightGBM + CQR Forecast")
    ax2.axhline(curr_pm, color="#64748b", linestyle=":", linewidth=1.5, label=f"Persistence Baseline ({curr_pm:.1f} ug/m3)")
    ax2.scatter(h_pts[1:], pred_pts[1:], color="#0369a1", zorder=5, s=42)
    for h_val, p_val in zip(h_pts[1:], pred_pts[1:]):
        ax2.annotate(f"+{h_val}h\n{p_val:.1f}", (h_val, p_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, fontweight="bold")
    ax2.set_title(f"B. Operational 72h Forecast Fan (Origin {bundle.timestamps[-1]})")
    ax2.set_xlabel("Forecast Horizon (Hours Ahead)")
    ax2.set_ylabel("PM2.5 (ug/m3)")
    ax2.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax2.grid(alpha=0.75)
    ax2.legend(frameon=True, fontsize=8.3)

    fig.suptitle("AtmosTwin AI — 72h Forecasting & Split/CQR 90% Uncertainty Calibration", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = FIG_DIR / "fig2_72h_conformal_forecast.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_and_fig4_optimization() -> tuple[Path, Path]:
    ctx = load_simulation_context()
    opt = optimize_policy_portfolios(
        max_budget_inr_crore=4500.0,
        max_mobility_loss_pct=20.0,
        pop_size=80,
        n_gen=90,
        seed=42,
        ctx=ctx,
    )

    # --- Fig 3: Environmental Equity Exposure Before vs. After Policy Optimization ---
    bal = opt["bundles"]["Balanced"]
    max_eq = opt["bundles"]["Max-Equity"]

    bal_map = {s["station_id"]: s for s in bal["station_impacts"]}
    eq_map = {s["station_id"]: s for s in max_eq["station_impacts"]}

    top_stations = sorted(bal["station_impacts"], key=lambda s: s["equity_weight"], reverse=True)[:12]
    names = [f"{s['name']}\n(eq={s['equity_weight']:.2f})" for s in top_stations]
    base_vals = [s["baseline_pm25"] for s in top_stations]
    bal_vals = [bal_map[s["station_id"]]["simulated_pm25"] for s in top_stations]
    eq_vals = [eq_map[s["station_id"]]["simulated_pm25"] for s in top_stations]

    fig3, ax = plt.subplots(figsize=(13.5, 5.4))
    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, base_vals, w, label=f"Baseline (Eq-Weighted={opt['baseline']['equity_weighted_pm25']:.1f} ug/m3)", color="#64748b")
    ax.bar(x, bal_vals, w, label=f"NSGA-II Balanced (Eq-Weighted={bal['simulated_equity_weighted_pm25']:.1f} ug/m3)", color="#0ea5e9")
    ax.bar(x + w, eq_vals, w, label=f"NSGA-II Max-Equity (Eq-Weighted={max_eq['simulated_equity_weighted_pm25']:.1f} ug/m3)", color="#7c3aed")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("PM2.5 Concentration (ug/m3)")
    ax.set_title(
        "Environmental Equity Exposure Before vs. After NSGA-II Optimization (Top-12 High-Vulnerability Delhi Hubs)"
    )
    ax.grid(axis="y", alpha=0.8)
    ax.legend(frameon=True, fontsize=9)
    fig3.tight_layout()
    fig3_path = FIG_DIR / "fig3_equity_exposure_before_after.png"
    fig3.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig3)

    # --- Fig 4: NSGA-II Cost vs. CO2e vs. Equity Pareto Front ---
    pf = opt["pareto_front"]
    costs = np.array([p["annual_cost_inr_crore"] for p in pf])
    eq_pm = np.array([p["equity_weighted_pm25"] for p in pf])
    co2_kt = np.array([p["co2e_tonnes_day"] / 1000.0 for p in pf])
    co2_cut_pct = ((opt["baseline"]["co2e_tonnes_day"] - np.array([p["co2e_tonnes_day"] for p in pf])) / opt["baseline"]["co2e_tonnes_day"]) * 100.0

    fig4 = plt.figure(figsize=(13.6, 5.4))
    ax_2d = fig4.add_subplot(1, 2, 1)
    sc = ax_2d.scatter(costs, eq_pm, c=co2_cut_pct, cmap="viridis", s=55, alpha=0.85, edgecolors="white", linewidth=0.5)
    cbar = fig4.colorbar(sc, ax=ax_2d)
    cbar.set_label("CO2e Reduction (%)")

    bundle_styles = [
        ("Low-Cost", "#0284c7", "^"),
        ("Balanced", "#059669", "s"),
        ("Max-Equity", "#dc2626", "*"),
    ]
    for b_name, b_col, marker in bundle_styles:
        b = opt["bundles"][b_name]
        ax_2d.scatter(
            [b["annual_cost_inr_crore"]],
            [b["simulated_equity_weighted_pm25"]],
            color=b_col,
            marker=marker,
            s=170 if marker == "*" else 110,
            edgecolors="black",
            linewidth=0.8,
            zorder=6,
            label=f"{b_name} (INR {b['annual_cost_inr_crore']:.0f} Cr)",
        )

    ax_2d.set_xlabel("Annual Implementation Cost (INR Crore / yr)")
    ax_2d.set_ylabel("Equity-Weighted PM2.5 Exposure (ug/m3)")
    ax_2d.set_title("A. 2D Pareto Frontier (Budget <= INR 4,500 Cr, Mobility <= 20%)")
    ax_2d.grid(alpha=0.75)
    ax_2d.legend(frameon=True, fontsize=8.5)

    ax_3d = fig4.add_subplot(1, 2, 2, projection="3d")
    ax_3d.scatter(costs, co2_kt, eq_pm, c=co2_cut_pct, cmap="viridis", s=45, alpha=0.85)
    for b_name, b_col, marker in bundle_styles:
        b = opt["bundles"][b_name]
        ax_3d.scatter(
            [b["annual_cost_inr_crore"]],
            [b["simulated_co2e"]["net_total_tonnes_day"] / 1000.0],
            [b["simulated_equity_weighted_pm25"]],
            color=b_col,
            marker=marker,
            s=160 if marker == "*" else 100,
            edgecolors="black",
            label=b_name,
        )
    ax_3d.set_xlabel("Cost (INR Cr)", labelpad=8)
    ax_3d.set_ylabel("CO2e (kt/day)", labelpad=8)
    ax_3d.set_zlabel("Equity PM2.5", labelpad=8)
    ax_3d.set_title("B. 3-Objective Trade-off Surface (Cost vs. CO2e vs. Equity)")
    ax_3d.view_init(elev=22, azim=132)

    fig4.suptitle("AtmosTwin AI — NSGA-II Constrained Multi-Objective Policy Optimization", fontsize=13, fontweight="bold", y=1.01)
    fig4.tight_layout()
    fig4_path = FIG_DIR / "fig4_nsga2_pareto_front.png"
    fig4.savefig(fig4_path, bbox_inches="tight")
    plt.close(fig4)

    return fig3_path, fig4_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _apply_pub_style()
    bench = json.loads((DOCS_DIR / "benchmarks.json").read_text(encoding="utf-8"))

    p1 = plot_fig1_benchmarks(bench)
    p2 = plot_fig2_conformal_forecast()
    p3, p4 = plot_fig3_and_fig4_optimization()

    for p in (p1, p2, p3, p4):
        print(f"Exported {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
