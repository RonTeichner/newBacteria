#!/usr/bin/env python3
"""train_fptd_real_data.py

Train a neural network to predict generalized gamma distribution parameters
(a, c, scale) from real observed biological data via pure NLL minimisation.

The trained model is saved in a format compatible with SurrogateGengamma
in ml_estimation_dataset.py so it can be plugged directly into the
existing inference pipeline.

Each cell is represented by 8 features:
    [f, xb_norm, alpha, log_f, log_xb_norm, log_alpha,
     xb_prev_norm, log_xb_prev_norm]
where xb_prev_norm is the previous (mother) cell's normalized birth size.
Generation-0 cells (no predecessor) are excluded from training.

Usage example
-------------
python train_fptd_real_data.py \\
    --data path/to/dataset1.csv path/to/dataset2.pt \\
    --outdir results/fptd_net \\
    --epochs 1000 \\
    --lr 1e-3 \\
    --batch_size 64 \\
    --hidden 128 128 64 \\
    --dropout 0.0 \\
    --patience 200 \\
    --alpha_cap 50.0 \\
    --val_frac 0.2 \\
    --trim_keep_frac 0.85 \\
    --seed 42
"""

import argparse
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Data loading — mirrors load_observations_and_gt in ml_estimation_dataset.py
# ---------------------------------------------------------------------------

def load_observations_and_gt(path: str):
    """
    Returns:
      obs: np.ndarray shape (L, Gmax, 4) = [f, xb, xd, T]
      gt_theta_u_list: list of dicts or None
      lineage_ids: list of original lineage ids
    """
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".csv":
        df = pd.read_csv(path)
        required = {"time", "Id", "l0.0D", "l1.0D", "D"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")

        for c in ["time", "Id", "l0.0D", "l1.0D", "D"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["time", "Id", "l0.0D", "l1.0D", "D"]).copy()
        df = df.sort_values(["Id", "time"])

        lineage_ids = sorted(df["Id"].unique().tolist())
        seqs = []
        has_f = "f" in df.columns
        if has_f:
            df["f"] = pd.to_numeric(df["f"], errors="coerce")

        for lid in lineage_ids:
            sub = df[df["Id"] == lid].sort_values("time")
            xb = sub["l0.0D"].to_numpy(dtype=float)
            xd = sub["l1.0D"].to_numpy(dtype=float)
            T = sub["D"].to_numpy(dtype=float)
            if has_f:
                f = sub["f"].to_numpy(dtype=float)
            else:
                f = np.full_like(xb, np.nan, dtype=float)
            arr = np.stack([f, xb, xd, T], axis=1)  # (Gi, 4)
            seqs.append(arr)

        if len(seqs) == 0:
            raise ValueError(f"{path}: no valid lineages after cleaning.")
        Gmax = max(a.shape[0] for a in seqs)
        obs = np.full((len(seqs), Gmax, 4), np.nan, dtype=float)
        for i, a in enumerate(seqs):
            obs[i, : a.shape[0], :] = a
        return obs, None, lineage_ids

    if ext not in {".pt", ".pkl", ".pickle"}:
        raise ValueError(f"Unsupported file extension: {ext}")

    with open(path, "rb") as fh:
        try:
            obj = pickle.load(fh)
        except Exception:
            fh.seek(0)
            obj = torch.load(fh, map_location="cpu")

    if not isinstance(obj, dict) or "observations" not in obj:
        raise ValueError(f"{path} does not contain a dict with key 'observations'.")

    obs = np.asarray(obj["observations"], dtype=float)
    if obs.ndim != 3 or obs.shape[2] != 4:
        raise ValueError(
            f"'observations' must have shape (L, G, 4), got {obs.shape}"
        )

    gt = obj.get("gt_theta_u_list", None)
    lineage_ids = list(range(obs.shape[0]))
    if gt is not None and len(gt) != obs.shape[0]:
        raise ValueError(
            f"gt_theta_u_list length {len(gt)} != n_lineages {obs.shape[0]}"
        )
    return obs, gt, lineage_ids


# ---------------------------------------------------------------------------
# Normalisation — mirrors normalize_dataset in ml_estimation_dataset.py
# ---------------------------------------------------------------------------

def normalize_dataset(obs: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Normalize xb, xd by U0=median(xd), and T by T0=median(T) over full dataset."""
    xd = obs[..., 2].reshape(-1)
    T = obs[..., 3].reshape(-1)
    xd_pos = xd[np.isfinite(xd) & (xd > 0)]
    T_pos = T[np.isfinite(T) & (T > 0)]
    if xd_pos.size == 0 or T_pos.size == 0:
        raise ValueError(
            "Cannot compute normalization constants (no positive xd or T)."
        )
    U0 = float(np.median(xd_pos))
    T0 = float(np.median(T_pos))
    out = obs.copy().astype(float)
    out[..., 1] = out[..., 1] / U0
    out[..., 2] = out[..., 2] / U0
    out[..., 3] = out[..., 3] / T0
    return out, U0, T0


# ---------------------------------------------------------------------------
# Per-cell feature extraction
# ---------------------------------------------------------------------------

def extract_cells(
    obs_n: np.ndarray, alpha_cap: float = 50.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten obs_n (L, Gmax, 4) into per-cell arrays.

    Returns
    -------
    X : (N, 8)  feature matrix
          [f, xb_norm, alpha, log_f, log_xb_norm, log_alpha,
           xb_prev_norm, log_xb_prev_norm]
    T_target : (N,)  dimensionless inter-division times

    Notes
    -----
    Cells at generation 0 (no previous cell) are excluded because
    xb_prev is unavailable.  NaN-padded slots are also excluded.
    """
    L, Gmax, _ = obs_n.shape

    X_parts: List[np.ndarray] = []
    T_parts: List[np.ndarray] = []

    for i in range(L):
        lin = obs_n[i]  # (Gmax, 4)

        f_lin   = lin[:, 0].astype(float)
        xb_lin  = lin[:, 1].astype(float)
        xd_lin  = lin[:, 2].astype(float)
        T_lin   = lin[:, 3].astype(float)

        # previous birth size: shift xb by one generation
        xb_prev_lin = np.empty_like(xb_lin)
        xb_prev_lin[0]  = np.nan        # no predecessor for gen 0
        xb_prev_lin[1:] = xb_lin[:-1]

        # valid mask: all fields finite/positive AND xb_prev valid
        valid = (
            np.isfinite(f_lin)      & (f_lin   > 0)
            & np.isfinite(xb_lin)   & (xb_lin  >= 0)
            & np.isfinite(xd_lin)   & (xd_lin  > 0)
            & np.isfinite(T_lin)    & (T_lin   > 0)
            & np.isfinite(xb_prev_lin) & (xb_prev_lin > 0)
        )

        if not valid.any():
            continue

        f        = f_lin[valid]
        xb       = xb_lin[valid]
        xd       = xd_lin[valid]
        T        = T_lin[valid]
        xb_prev  = xb_prev_lin[valid]

        xb_safe      = np.maximum(xb,      1e-8)
        xb_prev_safe = np.maximum(xb_prev, 1e-8)
        alpha = np.log(xd / xb_safe) / T
        alpha = np.clip(alpha, 1e-8, alpha_cap)

        log_f          = np.log(f)
        log_xb         = np.log(xb_safe)
        log_alpha      = np.log(alpha)
        log_xb_prev    = np.log(xb_prev_safe)

        X_lin = np.stack(
            [f, xb, alpha, log_f, log_xb, log_alpha, xb_prev, log_xb_prev],
            axis=1,
        )
        X_parts.append(X_lin.astype(np.float32))
        T_parts.append(T.astype(np.float32))

    if not X_parts:
        return np.empty((0, 8), dtype=np.float32), np.empty((0,), dtype=np.float32)

    return np.concatenate(X_parts, axis=0), np.concatenate(T_parts, axis=0)


# ---------------------------------------------------------------------------
# Per-cell log-likelihood computation (inference only, best model)
# ---------------------------------------------------------------------------

def compute_per_cell_ll(
    obs_n: np.ndarray,
    dataset_name: str,
    model: "MLP",
    x_mean_t: "torch.Tensor",
    x_std_t: "torch.Tensor",
    y_mean_t: "torch.Tensor",
    y_scale_t: "torch.Tensor",
    device: "torch.device",
    alpha_cap: float = 50.0,
) -> List[dict]:
    """
    Compute per-cell log-likelihoods for every real cell in obs_n.

    NaN-padded slots (beyond the actual lineage length) are skipped entirely.
    Generation-0 cells and cells that fail the validity mask receive NaN.
    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx, ll_cell_fptd.
    """
    L, Gmax, _ = obs_n.shape

    rows: List[dict] = []

    with torch.no_grad():
        for i in range(L):
            lin = obs_n[i]  # (Gmax, 4)

            f_lin   = lin[:, 0].astype(float)
            xb_lin  = lin[:, 1].astype(float)
            xd_lin  = lin[:, 2].astype(float)
            T_lin   = lin[:, 3].astype(float)

            xb_prev_lin = np.empty_like(xb_lin)
            xb_prev_lin[0]  = np.nan
            xb_prev_lin[1:] = xb_lin[:-1]

            for k in range(Gmax):
                # Skip NaN-padded slots (beyond actual lineage length)
                if not np.isfinite(xb_lin[k]) and not np.isfinite(T_lin[k]):
                    continue

                # Generation-0 cells always get NaN
                if k == 0:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_fptd": float("nan")})
                    continue

                valid = (
                    np.isfinite(f_lin[k])        and f_lin[k]        >  0
                    and np.isfinite(xb_lin[k])   and xb_lin[k]       >= 0
                    and np.isfinite(xd_lin[k])   and xd_lin[k]       >  0
                    and np.isfinite(T_lin[k])    and T_lin[k]         >  0
                    and np.isfinite(xb_prev_lin[k]) and xb_prev_lin[k] > 0
                )
                if not valid:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_fptd": float("nan")})
                    continue

                xb_safe      = max(float(xb_lin[k]),      1e-8)
                xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
                alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
                alpha = float(np.clip(alpha, 1e-8, alpha_cap))

                feat = np.array([
                    f_lin[k], xb_lin[k], alpha,
                    np.log(max(float(f_lin[k]), 1e-12)),
                    np.log(xb_safe),
                    np.log(max(alpha, 1e-12)),
                    xb_prev_lin[k],
                    np.log(xb_prev_safe),
                ], dtype=np.float32)

                feat_t = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
                Xs = (feat_t - x_mean_t) / x_std_t
                yhat = model(Xs)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                a_p = torch.exp(log_params[0, 0])
                c_p = torch.exp(log_params[0, 1])
                s_p = torch.exp(log_params[0, 2])
                T_t = torch.tensor([float(T_lin[k])], dtype=torch.float32, device=device)
                ll_val = float(gengamma_logpdf(T_t, a_p.unsqueeze(0), c_p.unsqueeze(0), s_p.unsqueeze(0))[0].item())

                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_fptd": ll_val})

    return rows


# ---------------------------------------------------------------------------
# MLP architecture — identical to MLP in ml_estimation_dataset.py
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_sizes: tuple = (64, 64),
        head_hidden: int = 32,
        dropout: float = 0.0,
        out_dim: int = 3,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.LeakyReLU()]
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        self.trunk = nn.Sequential(*layers)

        def head():
            return nn.Sequential(
                nn.Linear(d, head_hidden),
                nn.LeakyReLU(),
                nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity(),
                nn.Linear(head_hidden, head_hidden),
                nn.LeakyReLU(),
                nn.Linear(head_hidden, 1),
            )

        self.head_a = head()
        self.head_c = head()
        self.head_s = head()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)


# ---------------------------------------------------------------------------
# Generalized-gamma log-pdf — mirrors gengamma_logpdf in ml_estimation_dataset.py
# ---------------------------------------------------------------------------

def gengamma_logpdf(
    T: torch.Tensor,
    a: torch.Tensor,
    c: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    a = torch.clamp(a, min=eps)
    c = torch.clamp(c, min=eps)
    scale = torch.clamp(scale, min=eps)

    x_over_s = torch.clamp(T / scale, min=eps, max=1e12)
    log_x_over_s = torch.log(x_over_s)
    pow_term = torch.clamp(torch.pow(x_over_s, c), max=1e12)

    logpdf = torch.log(c) - torch.log(scale) - torch.lgamma(a)
    logpdf = logpdf + (a * c - 1.0) * log_x_over_s - pow_term
    return logpdf


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(args):
    rng = np.random.default_rng()
    #torch.manual_seed()

    os.makedirs(args.outdir, exist_ok=True)

    model_path  = os.path.join(args.outdir, "fptd_real_model.pt")
    scaler_path = os.path.join(args.outdir, "fptd_real_scalers.npz")

    # ------------------------------------------------------------------
    # 0.  If a trained model already exists, skip training and only
    #     (re-)generate the per-cell log-likelihood CSV.
    # ------------------------------------------------------------------
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        print(f"Model checkpoint found at {model_path}; skipping training.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(model_path, map_location=device)
        model = MLP(
            in_dim=ckpt.get("in_dim", 8),
            hidden_sizes=ckpt.get("hidden_sizes", tuple(args.hidden)),
            head_hidden=ckpt.get("head_hidden", 32),
            dropout=ckpt.get("dropout", float(args.dropout)),
            out_dim=3,
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        scalers = np.load(scaler_path)
        x_mean_t  = torch.tensor(scalers["x_mean"],  dtype=torch.float32, device=device)
        x_std_t   = torch.tensor(scalers["x_scale"], dtype=torch.float32, device=device)
        y_mean_t  = torch.tensor(scalers["y_mean"],  dtype=torch.float32, device=device)
        y_scale_t = torch.tensor(scalers["y_scale"], dtype=torch.float32, device=device)

        cell_ll_rows = []
        if args.names is not None and len(args.names) == len(args.datasets):
            ds_names = list(args.names)
        else:
            if args.names is not None:
                print(
                    f"[WARN] --names has {len(args.names)} entries but --data has "
                    f"{len(args.datasets)}; falling back to file paths."
                )
            ds_names = list(args.datasets)
        for i, path in enumerate(args.datasets):
            ds_display = ds_names[i]
            obs, _gt, _ids = load_observations_and_gt(path)
            obs_n, _U0, _T0 = normalize_dataset(obs)
            rows = compute_per_cell_ll(obs_n, ds_display, model, x_mean_t, x_std_t, y_mean_t, y_scale_t, device, alpha_cap=args.alpha_cap)
            cell_ll_rows.extend(rows)

        cell_ll_csv = os.path.join(args.outdir, "cell_ll_fptd.csv")
        pd.DataFrame(cell_ll_rows).to_csv(cell_ll_csv, index=False)
        print(f"Per-cell LL CSV saved to {cell_ll_csv} ({len(cell_ll_rows)} rows)")
        return None

    # ------------------------------------------------------------------
    # 1.  Load and normalise all datasets, extract per-cell features
    # ------------------------------------------------------------------
    X_parts = []
    T_parts = []
    for path in args.datasets:
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        X_i, T_i = extract_cells(obs_n, alpha_cap=args.alpha_cap)
        if X_i.shape[0] == 0:
            print(f"[WARN] No valid cells after cleaning for {path}, skipping.")
            continue
        X_parts.append(X_i)
        T_parts.append(T_i)
        print(f"  {path}: {X_i.shape[0]} valid cells")

    if not X_parts:
        raise RuntimeError("No valid cells found in any dataset.")

    X = np.concatenate(X_parts, axis=0)  # (N, 8)
    T_obs = np.concatenate(T_parts, axis=0)  # (N,)
    N = X.shape[0]
    print(f"Total cells: {N}")

    # ------------------------------------------------------------------
    # 2.  Train / validation split
    # ------------------------------------------------------------------
    idx = rng.permutation(N)
    n_val = max(1, int(N * args.val_frac))
    idx_val = idx[:n_val]
    idx_tr = idx[n_val:]

    # ------------------------------------------------------------------
    # 3.  Standardise inputs using training-set statistics
    # ------------------------------------------------------------------
    x_scaler = StandardScaler()
    x_scaler.fit(X[idx_tr])
    x_mean = x_scaler.mean_.astype(np.float32)
    x_std  = x_scaler.scale_.astype(np.float32)

    # Compute log-space targets on training set and fit a StandardScaler on them.
    # The network outputs standardised log-params; we inverse-transform before exp().
    log_T_tr = np.log(T_obs[idx_tr]).reshape(-1, 1)  # (N_tr, 1) — used to fit Y scaler
    # Build log-space Y proxy: we scale the T targets in log space as a proxy
    # for the gen-gamma log-params so the output head has zero-mean unit-variance targets.
    # In practice we fit on log(T) repeated 3 times as a reasonable prior.
    _log_T_rep = np.concatenate([log_T_tr, log_T_tr, log_T_tr], axis=1)  # (N_tr, 3)
    y_scaler = StandardScaler()
    y_scaler.fit(_log_T_rep)
    y_mean  = y_scaler.mean_.astype(np.float32)
    y_scale = y_scaler.scale_.astype(np.float32)

    Xtr = x_scaler.transform(X[idx_tr]).astype(np.float32)
    Xva = x_scaler.transform(X[idx_val]).astype(np.float32)
    Ttr = T_obs[idx_tr].astype(np.float32)
    Tva = T_obs[idx_val].astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    Ttr_t = torch.tensor(Ttr, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
    Tva_t = torch.tensor(Tva, dtype=torch.float32, device=device)

    train_ds = TensorDataset(Xtr_t, Ttr_t)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    val_ds = TensorDataset(Xva_t, Tva_t)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False
    )

    # ------------------------------------------------------------------
    # 4.  Build model
    # ------------------------------------------------------------------
    head_hidden = 32
    model = MLP(
        in_dim=8,
        hidden_sizes=tuple(args.hidden),
        head_hidden=head_hidden,
        dropout=args.dropout,
        out_dim=3,
    ).to(device)

    # y_mean / y_scale tensors (identity here, but kept for SurrogateGengamma compat)
    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # 5.  Training loop — pure NLL from scratch
    # ------------------------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=0.0
    )

    best_val_nll = float("inf")
    best_state = None
    patience_wait = 0

    train_nll_history = []
    val_nll_history = []

    for epoch in range(1, args.epochs + 1):
        # ---- training ----
        model.train()
        tr_nll_sum = 0.0
        tr_n = 0
        for xb, tb in train_loader:
            optimizer.zero_grad()
            yhat = model(xb)  # (B, 3) in standardised log-space
            # inverse-standardise then exponentiate  (clamp prevents float32 exp() overflow → NaN)
            log_params = yhat * y_scale_t + y_mean_t
            log_params = torch.clamp(log_params, min=-10.0, max=10.0)
            a_p = torch.exp(log_params[:, 0])
            c_p = torch.exp(log_params[:, 1])
            s_p = torch.exp(log_params[:, 2])

            per_sample_nll = -gengamma_logpdf(tb, a_p, c_p, s_p)  # (B,)
            k_keep = max(1, int(per_sample_nll.shape[0] * args.trim_keep_frac))
            nll_sorted, _ = torch.sort(per_sample_nll)
            nll = nll_sorted[:k_keep].mean()
            nll.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_nll_sum += nll.item() * k_keep
            tr_n += k_keep

        scheduler.step()

        # ---- validation ----
        model.eval()
        va_nll_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for xb, tb in val_loader:
                yhat = model(xb)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                a_p = torch.exp(log_params[:, 0])
                c_p = torch.exp(log_params[:, 1])
                s_p = torch.exp(log_params[:, 2])
                per_sample_nll_v = -gengamma_logpdf(tb, a_p, c_p, s_p)  # (B,)
                k_keep_v = max(1, int(per_sample_nll_v.shape[0] * args.trim_keep_frac))
                nll_v_sorted, _ = torch.sort(per_sample_nll_v)
                nll_v = nll_v_sorted[:k_keep_v].mean()
                va_nll_sum += nll_v.item() * k_keep_v
                va_n += k_keep_v

        train_nll = tr_nll_sum / max(1, tr_n)
        val_nll = va_nll_sum / max(1, va_n)
        train_nll_history.append(train_nll)
        val_nll_history.append(val_nll)

        if np.isfinite(val_nll) and val_nll < best_val_nll - 1e-6:
            best_val_nll = val_nll
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience_wait = 0
        else:
            patience_wait += 1
            if patience_wait >= args.patience:
                print(f"Early stopping at epoch {epoch} (patience={args.patience}).")
                break

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train_nll={train_nll:.6g}, val_nll={val_nll:.6g}, "
            f"best_val_nll={best_val_nll:.6g}, lr={current_lr:.3e}, "
            f"patience={patience_wait}/{args.patience}"
        )

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # ------------------------------------------------------------------
    # 6.  Save outputs
    # ------------------------------------------------------------------

    # Model checkpoint compatible with SurrogateGengamma
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": 8,
            "hidden_sizes": tuple(args.hidden),
            "dropout": float(args.dropout),
            "head_hidden": head_hidden,
        },
        model_path,
    )
    print(f"Model saved to {model_path}")

    # Scalers compatible with SurrogateGengamma (.npz with x_mean, x_scale, y_mean, y_scale)
    np.savez(
        scaler_path,
        x_mean=x_mean,
        x_scale=x_std,
        y_mean=y_mean,
        y_scale=y_scale,
        feature_names=np.array(
            ["f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
             "xb_prev_norm", "log_xb_prev_norm"],
            dtype=object,
        ),
        target_names=np.array(["log_a", "log_c", "log_scale"], dtype=object),
    )
    print(f"Scalers saved to {scaler_path}")

    # Training curve CSV
    curve_csv = os.path.join(args.outdir, "training_curve.csv")
    pd.DataFrame(
        {
            "epoch": np.arange(1, len(train_nll_history) + 1),
            "train_nll": train_nll_history,
            "val_nll": val_nll_history,
        }
    ).to_csv(curve_csv, index=False)
    print(f"Training curve CSV saved to {curve_csv}")

    # Training curve plot
    curve_png = os.path.join(args.outdir, "training_curve.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    epochs_x = np.arange(1, len(train_nll_history) + 1)
    ax.plot(epochs_x, train_nll_history, label="train NLL")
    ax.plot(epochs_x, val_nll_history, label="val NLL")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("NLL")
    ax.set_title("Training curve — pure NLL on real data")
    ax.legend()
    fig.tight_layout()
    fig.savefig(curve_png, dpi=120)
    plt.close(fig)
    print(f"Training curve plot saved to {curve_png}")

    # ------------------------------------------------------------------
    # 7.  Per-cell log-likelihood CSV (full dataset, best model)
    # ------------------------------------------------------------------
    cell_ll_rows = []
    model.eval()
    x_mean_t = torch.tensor(x_mean, dtype=torch.float32, device=device)
    x_std_t  = torch.tensor(x_std,  dtype=torch.float32, device=device)
    y_mean_t_ev = torch.tensor(y_mean, dtype=torch.float32, device=device)
    y_scale_t_ev = torch.tensor(y_scale, dtype=torch.float32, device=device)

    if args.names is not None and len(args.names) == len(args.datasets):
        ds_names = list(args.names)
    else:
        if args.names is not None:
            print(
                f"[WARN] --names has {len(args.names)} entries but --data has "
                f"{len(args.datasets)}; falling back to file paths."
            )
        ds_names = list(args.datasets)

    for i, path in enumerate(args.datasets):
        ds_display = ds_names[i]
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        rows = compute_per_cell_ll(obs_n, ds_display, model, x_mean_t, x_std_t, y_mean_t_ev, y_scale_t_ev, device, alpha_cap=args.alpha_cap)
        cell_ll_rows.extend(rows)

    cell_ll_csv = os.path.join(args.outdir, "cell_ll_fptd.csv")
    pd.DataFrame(cell_ll_rows).to_csv(cell_ll_csv, index=False)
    print(f"Per-cell LL CSV saved to {cell_ll_csv} ({len(cell_ll_rows)} rows)")

    return best_val_nll


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train FPTD gengamma predictor on real biological data (pure NLL)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Paths to dataset files (.csv, .pt, or .pkl).",
    )
    parser.add_argument(
        "--names",
        nargs="+",
        default=None,
        help=(
            "Optional display names aligned with --data. "
            "If provided, used as the 'dataset' column in cell_ll_fptd.csv "
            "instead of the file path."
        ),
    )
    parser.add_argument(
        "--outdir",
        default="distribution_analysis_results/fptd_net",
        help="Output directory for model, scalers, and plots.",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--hidden",
        type=int,
        nargs="+",
        default=[64, 32, 32],
        help="Hidden layer sizes (e.g. --hidden 128 128 64).",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--alpha_cap", type=float, default=50.0)
    parser.add_argument("--val_frac", type=float, default=0.25)
    parser.add_argument(
        "--trim_keep_frac",
        type=float,
        default=0.85,
        help=(
            "Fraction of per-sample NLLs to keep (lowest) per batch for the "
            "robust trimmed-NLL objective. E.g. 0.85 discards the top 15%% "
            "highest NLLs. Must be in (0, 1]. Default: 0.85"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
