"""PyTorch Wind-Aware Spatio-Temporal Graph Neural Network (Wind-Aware ST-GNN).

Architecture:
1. Multi-lag Origin Encoder + 2-hop Wind-Directed Graph Attention (`WindGraphLayer`)
   using dynamic directed advection weights A_wind[t, target, source].
2. Future NWP Meteorology + 24h-Trailing Dispersion Summary Encoder +
   Wind-Directed Spatial Message Passing over 12 six-hour forecast steps (+6h..+72h).
3. Meteorology-Conditioned Persistence Gate: dynamically modulates how strongly
   origin PM2.5 persists vs. shifting to meteorological dispersion equilibrium
   based on wind/BLH regime transitions and forecast horizon.
4. Wrapped with Split Conformal Prediction for calibrated 90% coverage intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ml.models.conformal import LocallyAdaptiveSplitConformal, SplitConformalCalibrator
from ml.models.dataset import EMBARGO_HOURS, HORIZONS, AtmosDataBundle

DECODER_HORIZONS: tuple[int, ...] = tuple(range(12, 73, 12))  # (12, 24, 36, 48, 60, 72)


def _causal_rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute causal trailing rolling mean along axis 0 without future leakage."""
    cs = np.cumsum(arr, axis=0, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float32)
    for t in range(len(arr)):
        lo = max(0, t - window + 1)
        cnt = t - lo + 1
        if lo == 0:
            out[t] = (cs[t] / cnt).astype(np.float32)
        else:
            out[t] = ((cs[t] - cs[lo - 1]) / cnt).astype(np.float32)
    return out


class WindGraphLayer(nn.Module):
    """Wind-directed spatial message passing with gated self/upwind fusion."""

    def __init__(self, hidden_dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_q = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attn_k = nn.Linear(hidden_dim, hidden_dim // 2)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (..., N, D) node states
            adj: (..., N, N) physical wind-directed adjacency A[target, source]
        """
        q = self.attn_q(h)
        k = self.attn_k(h)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        mask = adj > 0
        learned_adj = torch.softmax(scores.masked_fill(~mask, -1e9), dim=-1)
        combined_adj = 0.75 * adj + 0.25 * learned_adj

        neighbor_msg = torch.matmul(combined_adj, self.msg_proj(h))
        self_msg = self.self_proj(h)
        z = torch.sigmoid(self.gate(torch.cat([self_msg, neighbor_msg], dim=-1)))
        out = z * neighbor_msg + (1.0 - z) * self_msg
        return self.norm(h + self.drop(self.act(out)))


class WindAwareSTGNN(nn.Module):
    """Compact Wind-Aware ST-GNN with meteorology-gated persistence skip."""

    def __init__(
        self,
        num_nodes: int,
        orig_dim: int,
        fut_dim: int,
        static_dim: int,
        hidden_dim: int = 48,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

        self.orig_enc = nn.Sequential(
            nn.Linear(orig_dim + static_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.orig_gnn_1 = WindGraphLayer(hidden_dim, dropout=dropout)
        self.orig_gnn_2 = WindGraphLayer(hidden_dim, dropout=dropout)

        self.fut_enc = nn.Sequential(
            nn.Linear(fut_dim + static_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fut_gnn = WindGraphLayer(hidden_dim, dropout=dropout)

        self.horizon_emb = nn.Embedding(len(DECODER_HORIZONS), hidden_dim // 2)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dec_gnn = WindGraphLayer(hidden_dim, dropout=dropout)

        # Horizon-wise scalar persistence skip gate initialized smoothly for +12h..+72h
        init_logits = torch.tensor([1.6, 1.1, 0.7, 0.4, 0.2, 0.05]).view(1, len(DECODER_HORIZONS), 1)
        self.skip_logit = nn.Parameter(init_logits)

        # Linear meteorological residual baseline mapping future NWP + calendar directly to delta PM2.5
        self.met_linear_skip = nn.Linear(fut_dim, 1)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        orig_x: torch.Tensor,       # (B, N, F_orig)
        orig_adj: torch.Tensor,     # (B, N, N)
        fut_x: torch.Tensor,        # (B, H, N, F_fut)
        fut_adj: torch.Tensor,      # (B, H, N, N)
        static_feats: torch.Tensor, # (N, F_static)
        pm25_t0_norm: torch.Tensor, # (B, N)
    ) -> torch.Tensor:
        bsz, hor_steps, n_nodes, _ = fut_x.shape

        stat_b = static_feats.unsqueeze(0).expand(bsz, -1, -1)
        h_orig = self.orig_enc(torch.cat([orig_x, stat_b], dim=-1))
        h_orig = self.orig_gnn_1(h_orig, orig_adj)
        h_orig = self.orig_gnn_2(h_orig, orig_adj)

        stat_h = static_feats.view(1, 1, n_nodes, -1).expand(bsz, hor_steps, -1, -1)
        h_fut = self.fut_enc(torch.cat([fut_x, stat_h], dim=-1))
        h_fut = self.fut_gnn(h_fut, fut_adj)

        h_ids = torch.arange(hor_steps, device=orig_x.device)
        h_emb = self.horizon_emb(h_ids).view(1, hor_steps, 1, -1).expand(bsz, -1, n_nodes, -1)

        z = self.fuse(torch.cat([h_orig.unsqueeze(1).expand(-1, hor_steps, -1, -1), h_fut, h_emb], dim=-1))
        z = self.dec_gnn(z, fut_adj)

        w_skip = torch.sigmoid(self.skip_logit)
        met_baseline = 0.25 * self.met_linear_skip(fut_x).squeeze(-1)
        gnn_residual = self.head(z).squeeze(-1)
        return w_skip * pm25_t0_norm.unsqueeze(1) + met_baseline + gnn_residual


@dataclass
class STGNNArtifacts:
    """Trained Wind-Aware ST-GNN model, scalers, and horizon-wise conformal calibrators."""

    model: WindAwareSTGNN
    orig_mean: np.ndarray
    orig_std: np.ndarray
    fut_mean: np.ndarray
    fut_std: np.ndarray
    static_mean: np.ndarray
    static_std: np.ndarray
    pm25_mean: float
    pm25_std: float
    conformal_by_horizon: dict[int, SplitConformalCalibrator]
    adaptive_conformal_by_horizon: dict[int, LocallyAdaptiveSplitConformal]
    train_history: list[dict[str, float]]


def _prepare_feature_tensors(
    bundle: AtmosDataBundle,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble unscaled (T_all, N, F_orig), (T_all, N, F_fut), and (N, F_static)."""
    pm25 = bundle.pm25_grid
    adj_ns = bundle.wind_adj_no_self

    pm25_r24 = _causal_rolling_mean(pm25, 24)
    pm25_r72 = _causal_rolling_mean(pm25, 72)
    met_r24 = _causal_rolling_mean(bundle.met_grid, 24)

    upwind_pm25 = np.einsum("tij,tj->ti", adj_ns, pm25)
    orig_lags = [pm25, pm25_r24, pm25_r72, upwind_pm25, upwind_pm25 - pm25]
    for lag in (1, 3, 6, 12, 24, 48):
        shifted = np.roll(pm25, lag, axis=0)
        shifted[:lag] = pm25[:1]
        orig_lags.append(shifted)

    orig_raw = np.concatenate(
        [np.stack(orig_lags, axis=-1), bundle.pollutant_grid[:, :, 1:], bundle.met_grid],
        axis=-1,
    ).astype(np.float32)

    vent_idx = 8  # ventilation_index in MET_COLS
    upwind_vent = np.einsum("tij,tj->ti", adj_ns, bundle.met_grid[:, :, vent_idx])[:, :, None]
    fut_raw = np.concatenate(
        [bundle.met_grid, met_r24, bundle.cal_grid, upwind_vent],
        axis=-1,
    ).astype(np.float32)

    static_raw = bundle.static_feats.astype(np.float32)
    return orig_raw, fut_raw, static_raw


@torch.no_grad()
def predict_stgnn_for_origins(
    artifacts: STGNNArtifacts,
    bundle: AtmosDataBundle,
    origin_indices: np.ndarray,
    batch_size: int = 128,
    device: torch.device | None = None,
) -> np.ndarray:
    """Predict raw PM2.5 trajectories of shape (len(origin_indices), 12, N) for DECODER_HORIZONS."""
    if device is None:
        device = next(artifacts.model.parameters()).device

    orig_raw, fut_raw, static_raw = _prepare_feature_tensors(bundle)
    orig_norm = torch.from_numpy((orig_raw - artifacts.orig_mean) / artifacts.orig_std)
    fut_norm = torch.from_numpy((fut_raw - artifacts.fut_mean) / artifacts.fut_std)
    adj_t = torch.from_numpy(bundle.wind_adj)
    pm25_t = torch.from_numpy(bundle.pm25_grid)
    static_norm = torch.from_numpy((static_raw - artifacts.static_mean) / artifacts.static_std).to(device)
    dec_offsets = torch.tensor(DECODER_HORIZONS, dtype=torch.long)

    artifacts.model.eval()
    preds_all: list[np.ndarray] = []
    for start in range(0, len(origin_indices), batch_size):
        t = torch.from_numpy(origin_indices[start : start + batch_size]).long()
        th = t[:, None] + dec_offsets[None, :]
        pm0 = ((pm25_t[t] - artifacts.pm25_mean) / artifacts.pm25_std).to(device)
        out_norm = artifacts.model(
            orig_norm[t].to(device),
            adj_t[t].to(device),
            fut_norm[th].to(device),
            adj_t[th].to(device),
            static_norm,
            pm0,
        )
        out_raw = torch.clamp(out_norm * artifacts.pm25_std + artifacts.pm25_mean, min=0.0)
        preds_all.append(out_raw.cpu().numpy())

    return np.concatenate(preds_all, axis=0).astype(np.float32)


def train_wind_aware_stgnn(
    bundle: AtmosDataBundle,
    epochs: int = 60,
    batch_size: int = 96,
    lr: float = 2e-3,
    hidden_dim: int = 48,
    alpha_conf: float = 0.10,
    seed: int = 42,
) -> STGNNArtifacts:
    """Train Wind-Aware ST-GNN on train_idx and fit Split Conformal calibrators on val_idx."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    orig_raw, fut_raw, static_raw = _prepare_feature_tensors(bundle)

    train_idx = bundle.splits.train_idx
    val_idx = bundle.splits.val_idx
    n_es = max(72, int(len(train_idx) * 0.12))
    tr_sub_idx = train_idx[: -(n_es + EMBARGO_HOURS)]
    es_sub_idx = train_idx[-n_es:]

    fit_end = int(tr_sub_idx.max()) + 1
    orig_mean = orig_raw[:fit_end].mean(axis=(0, 1), keepdims=True)
    orig_std = np.maximum(orig_raw[:fit_end].std(axis=(0, 1), keepdims=True), 1e-5)

    fut_mean = fut_raw[: fit_end + 72].mean(axis=(0, 1), keepdims=True)
    fut_std = np.maximum(fut_raw[: fit_end + 72].std(axis=(0, 1), keepdims=True), 1e-5)

    static_mean = static_raw.mean(axis=0, keepdims=True)
    static_std = np.maximum(static_raw.std(axis=0, keepdims=True), 1e-5)

    pm25_train_vals = bundle.pm25_grid[: fit_end + 72]
    pm25_mean = float(pm25_train_vals.mean())
    pm25_std = float(max(pm25_train_vals.std(), 1e-5))

    orig_norm = torch.from_numpy((orig_raw - orig_mean) / orig_std)
    fut_norm = torch.from_numpy((fut_raw - fut_mean) / fut_std)
    adj_t = torch.from_numpy(bundle.wind_adj)
    pm25_t = torch.from_numpy(bundle.pm25_grid)
    static_norm = torch.from_numpy((static_raw - static_mean) / static_std).to(device)

    model = WindAwareSTGNN(
        num_nodes=len(bundle.station_ids),
        orig_dim=orig_raw.shape[-1],
        fut_dim=fut_raw.shape[-1],
        static_dim=static_raw.shape[-1],
        hidden_dim=hidden_dim,
        dropout=0.30,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.5, reduction="none")

    horizon_weights = torch.ones(len(DECODER_HORIZONS), dtype=torch.float32, device=device)
    for h in HORIZONS:
        horizon_weights[DECODER_HORIZONS.index(h)] = 2.0
    horizon_weights = horizon_weights / horizon_weights.mean()

    dec_offsets = torch.tensor(DECODER_HORIZONS, dtype=torch.long)
    rng = np.random.default_rng(seed)
    best_es_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    def _slice(idxs: np.ndarray):
        t = torch.from_numpy(idxs).long()
        th = t[:, None] + dec_offsets[None, :]
        return (
            orig_norm[t],
            adj_t[t],
            fut_norm[th],
            adj_t[th],
            (pm25_t[t] - pm25_mean) / pm25_std,
            (pm25_t[th] - pm25_mean) / pm25_std,
        )

    es_ox, es_oa, es_fx, es_fa, es_pm0, es_yn = _slice(es_sub_idx)
    es_ox, es_oa, es_fx, es_fa, es_pm0, es_yn = (
        es_ox.to(device),
        es_oa.to(device),
        es_fx.to(device),
        es_fa.to(device),
        es_pm0.to(device),
        es_yn.to(device),
    )

    key_steps = torch.tensor([DECODER_HORIZONS.index(h) for h in HORIZONS], dtype=torch.long, device=device)
    patience = 12
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_sub_idx)
        tr_losses: list[float] = []
        for start in range(0, len(perm), batch_size):
            ox, oa, fx, fa, pm0, yn = _slice(perm[start : start + batch_size])
            ox = ox.to(device) + 0.04 * torch.randn_like(ox, device=device)
            fx = fx.to(device) + 0.04 * torch.randn_like(fx, device=device)

            optimizer.zero_grad()
            pred = model(ox, oa.to(device), fx, fa.to(device), static_norm, pm0.to(device))
            loss = (loss_fn(pred, yn.to(device)) * horizon_weights.view(1, len(DECODER_HORIZONS), 1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        with torch.no_grad():
            es_pred = model(es_ox, es_oa, es_fx, es_fa, static_norm, es_pm0)
            # Early stopping on mean validation RMSE across +24h/+48h/+72h (raw ug/m3 scale)
            sq_err = (es_pred[:, key_steps, :] - es_yn[:, key_steps, :]) ** 2
            es_rmse = float(torch.sqrt(sq_err.mean()).item() * pm25_std)

        mean_tr = float(np.mean(tr_losses))
        history.append({"epoch": epoch, "train_loss": mean_tr, "val_es_rmse": es_rmse})
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"      [ST-GNN] Epoch {epoch:02d}/{epochs} ({device.type}) | "
                f"train_loss={mean_tr:.4f} | es_rmse={es_rmse:.2f} ug/m3",
                flush=True,
            )

        if es_rmse < best_es_loss - 1e-3:
            best_es_loss = es_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience and epoch >= 18:
                print(f"      [ST-GNN] Early stop at epoch {epoch} (best es_rmse={best_es_loss:.2f})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    artifacts = STGNNArtifacts(
        model=model,
        orig_mean=orig_mean,
        orig_std=orig_std,
        fut_mean=fut_mean,
        fut_std=fut_std,
        static_mean=static_mean,
        static_std=static_std,
        pm25_mean=pm25_mean,
        pm25_std=pm25_std,
        conformal_by_horizon={},
        adaptive_conformal_by_horizon={},
        train_history=history,
    )

    cal_preds = predict_stgnn_for_origins(artifacts, bundle, val_idx, batch_size=batch_size, device=device)
    for h in HORIZONS:
        step_idx = DECODER_HORIZONS.index(h)
        y_cal = bundle.pm25_grid[val_idx + h].reshape(-1)
        p_cal = cal_preds[:, step_idx, :].reshape(-1)
        artifacts.conformal_by_horizon[h] = SplitConformalCalibrator.fit(y_cal, p_cal, alpha=alpha_conf)
        artifacts.adaptive_conformal_by_horizon[h] = LocallyAdaptiveSplitConformal.fit(
            y_cal, p_cal, scale_cal=p_cal, alpha=alpha_conf, scale_floor=25.0
        )

    return artifacts
