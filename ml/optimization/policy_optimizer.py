"""Constrained Multi-Objective Policy Optimizer (NSGA-II via pymoo).

Simultaneously minimizes:
  1. City-wide CO2e emissions (tonnes / day)
  2. Equity-weighted PM2.5 exposure across 22 Delhi hubs (ug / m3)
  3. Annual implementation cost (INR Crore / year)

Subject to explicit constraints:
  - Annual implementation budget <= max_budget_inr_crore
  - Citizen/freight mobility loss <= max_mobility_loss_pct

Returns the feasible Pareto front and three labeled policy bundles:
  - Low-Cost
  - Balanced
  - Max-Equity
"""

from __future__ import annotations

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize

from ml.optimization.what_if_simulator import (
    POLICY_BOUNDS,
    POLICY_KEYS,
    PolicyPortfolio,
    SimulationContext,
    evaluate_policy_batch,
    load_simulation_context,
    simulate_what_if,
)


class DelhiPolicyProblem(Problem):
    """Vectorized pymoo Problem for constrained Delhi decarbonization & air quality."""

    def __init__(
        self,
        ctx: SimulationContext,
        max_budget_inr_crore: float,
        max_mobility_loss_pct: float,
    ) -> None:
        xl = np.array([POLICY_BOUNDS[k][0] for k in POLICY_KEYS], dtype=float)
        xu = np.array([POLICY_BOUNDS[k][1] for k in POLICY_KEYS], dtype=float)
        super().__init__(n_var=6, n_obj=3, n_ieq_constr=2, xl=xl, xu=xu)
        self.ctx = ctx
        self.max_budget = float(max_budget_inr_crore)
        self.max_mobility_loss = float(max_mobility_loss_pct)

    def _evaluate(self, X: np.ndarray, out: dict, *args, **kwargs) -> None:
        res = evaluate_policy_batch(X, self.ctx)
        out["F"] = np.column_stack(
            [
                res["co2e_tonnes_day"],
                res["equity_pm25"],
                res["cost_inr_crore"],
            ]
        )
        out["G"] = np.column_stack(
            [
                res["cost_inr_crore"] - self.max_budget,
                res["mobility_loss_pct"] - self.max_mobility_loss,
            ]
        )


def _select_three_bundles(
    X_pareto: np.ndarray,
    F_pareto: np.ndarray,
    ctx: SimulationContext,
    max_budget: float,
) -> dict[str, PolicyPortfolio]:
    """Select Low-Cost, Balanced, and Max-Equity bundles from feasible Pareto points."""
    # Filter out trivial near-zero action unless no active feasible point exists
    costs = F_pareto[:, 2]
    min_active_cost = min(max(200.0, 0.12 * max_budget), float(costs.max()))
    active_mask = costs >= min_active_cost
    if np.sum(active_mask) >= 3:
        X_cand = X_pareto[active_mask]
        F_cand = F_pareto[active_mask]
    else:
        X_cand = X_pareto
        F_cand = F_pareto

    # Sort by cost ascending for deterministic selection
    order = np.argsort(F_cand[:, 2])
    X_cand = X_cand[order]
    F_cand = F_cand[order]

    low_idx = 0
    eq_idx = int(np.argmin(F_cand[:, 1]))

    # Balanced: knee point closest to normalized utopia (0, 0, 0)
    f_min = F_cand.min(axis=0)
    f_span = np.maximum(F_cand.max(axis=0) - f_min, 1e-6)
    f_norm = (F_cand - f_min) / f_span
    utopia_dist = np.linalg.norm(f_norm, axis=1)

    # Prefer an interior point distinct from low_idx and eq_idx when >= 3 points exist
    if len(X_cand) >= 3:
        ranked = np.argsort(utopia_dist)
        bal_idx = int(ranked[0])
        for idx in ranked:
            if int(idx) not in (low_idx, eq_idx):
                bal_idx = int(idx)
                break
    else:
        bal_idx = int(np.argmin(utopia_dist))

    def _to_portfolio(vec: np.ndarray) -> PolicyPortfolio:
        return PolicyPortfolio(**{k: float(vec[i]) for i, k in enumerate(POLICY_KEYS)}).clipped()

    return {
        "Low-Cost": _to_portfolio(X_cand[low_idx]),
        "Balanced": _to_portfolio(X_cand[bal_idx]),
        "Max-Equity": _to_portfolio(X_cand[eq_idx]),
    }


def optimize_policy_portfolios(
    max_budget_inr_crore: float = 4500.0,
    max_mobility_loss_pct: float = 20.0,
    pop_size: int = 80,
    n_gen: int = 90,
    seed: int = 42,
    ctx: SimulationContext | None = None,
) -> dict:
    """Run constrained NSGA-II optimization and return Pareto front + 3 labeled bundles."""
    if ctx is None:
        ctx = load_simulation_context()

    problem = DelhiPolicyProblem(
        ctx=ctx,
        max_budget_inr_crore=max_budget_inr_crore,
        max_mobility_loss_pct=max_mobility_loss_pct,
    )

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )

    res = minimize(
        problem,
        algorithm,
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
    )

    # Extract feasible solutions from final population / Pareto archive
    pop_X = res.pop.get("X")
    pop_F = res.pop.get("F")
    pop_G = res.pop.get("G")
    feasible_mask = np.all(pop_G <= 1e-6, axis=1)

    if res.X is not None and len(np.atleast_2d(res.X)) > 0:
        cand_X = np.atleast_2d(res.X)
        cand_F = np.atleast_2d(res.F)
        cand_eval = evaluate_policy_batch(cand_X, ctx)
        cand_feasible = (
            (cand_eval["cost_inr_crore"] <= max_budget_inr_crore + 1e-6)
            & (cand_eval["mobility_loss_pct"] <= max_mobility_loss_pct + 1e-6)
        )
        if np.any(cand_feasible):
            X_feas = cand_X[cand_feasible]
            F_feas = cand_F[cand_feasible]
        elif np.any(feasible_mask):
            X_feas = pop_X[feasible_mask]
            F_feas = pop_F[feasible_mask]
        else:
            X_feas = np.zeros((1, 6), dtype=float)
            F_feas = evaluate_policy_batch(X_feas, ctx)
            F_feas = np.column_stack([F_feas["co2e_tonnes_day"], F_feas["equity_pm25"], F_feas["cost_inr_crore"]])
    elif np.any(feasible_mask):
        X_feas = pop_X[feasible_mask]
        F_feas = pop_F[feasible_mask]
    else:
        X_feas = np.zeros((1, 6), dtype=float)
        ev = evaluate_policy_batch(X_feas, ctx)
        F_feas = np.column_stack([ev["co2e_tonnes_day"], ev["equity_pm25"], ev["cost_inr_crore"]])

    bundles_raw = _select_three_bundles(X_feas, F_feas, ctx, max_budget=max_budget_inr_crore)
    bundles = {
        label: {
            "label": label,
            **simulate_what_if(portfolio, ctx=ctx),
        }
        for label, portfolio in bundles_raw.items()
    }

    batch_pareto = evaluate_policy_batch(X_feas, ctx)
    order = np.argsort(batch_pareto["cost_inr_crore"])
    pareto_front = [
        {
            "policy": {k: round(float(X_feas[i, j]), 2) for j, k in enumerate(POLICY_KEYS)},
            "co2e_tonnes_day": round(float(batch_pareto["co2e_tonnes_day"][i]), 2),
            "equity_weighted_pm25": round(float(batch_pareto["equity_pm25"][i]), 2),
            "pop_weighted_pm25": round(float(batch_pareto["pop_pm25"][i]), 2),
            "annual_cost_inr_crore": round(float(batch_pareto["cost_inr_crore"][i]), 2),
            "mobility_loss_pct": round(float(batch_pareto["mobility_loss_pct"][i]), 2),
        }
        for i in order
    ]

    return {
        "constraints": {
            "max_budget_inr_crore": float(max_budget_inr_crore),
            "max_mobility_loss_pct": float(max_mobility_loss_pct),
        },
        "baseline": {
            "co2e_tonnes_day": round(ctx.baseline_co2e_t_day, 2),
            "pm25_mean": round(ctx.baseline_pm25_mean, 2),
            "pop_weighted_pm25": round(ctx.baseline_pop_pm25, 2),
            "equity_weighted_pm25": round(ctx.baseline_equity_pm25, 2),
        },
        "pareto_count": len(pareto_front),
        "pareto_front": pareto_front,
        "bundles": bundles,
    }
