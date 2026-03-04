#!/usr/bin/env python3
"""train_fptd_real_data.py

Train three neural networks to predict distribution parameters from real
observed biological data via pure NLL minimisation:

1. **Generalized-gamma network** (3 outputs: log_a, log_c, log_scale) —
   saved as ``fptd_real_model.pt`` / ``fptd_real_scalers.npz``.
2. **Gamma network** (2 outputs: log_k, log_theta) —
   saved as ``fptd_real_model_gamma.pt`` / ``fptd_real_scalers_gamma.npz``.
3. **Gaussian network** (2 outputs: mu, log_sigma) —
   saved as ``fptd_real_model_gaussian.pt`` / ``fptd_real_scalers_gaussian.npz``.
4. **Log-normal network** (2 outputs: mu_ln, log_sigma_ln) —
   saved as ``fptd_real_model_lognormal.pt`` / ``fptd_real_scalers_lognormal.npz``.

The gengamma model is saved in a format compatible with SurrogateGengamma
in ml_estimation_dataset.py so it can be plugged directly into the
existing inference pipeline.

Each cell is represented by 14 features:
    [f, xb_norm, alpha, log_f, log_xb_norm, log_alpha,
     xb_prev_norm, log_xb_prev_norm,
     xd_prev_norm, log_xd_prev_norm, alpha_prev, log_alpha_prev,
     T_prev, log_T_prev]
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
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression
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
    X : (N, 14)  feature matrix
          [f, xb_norm, alpha, log_f, log_xb_norm, log_alpha,
           xb_prev_norm, log_xb_prev_norm,
           xd_prev_norm, log_xd_prev_norm, alpha_prev, log_alpha_prev,
           T_prev, log_T_prev]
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

        xd_prev_lin = np.empty_like(xd_lin)
        xd_prev_lin[0]  = np.nan
        xd_prev_lin[1:] = xd_lin[:-1]

        T_prev_lin = np.empty_like(T_lin)
        T_prev_lin[0]  = np.nan
        T_prev_lin[1:] = T_lin[:-1]

        # valid mask: all fields finite/positive AND xb_prev, xd_prev, T_prev valid
        valid = (
            np.isfinite(f_lin)      & (f_lin   > 0)
            & np.isfinite(xb_lin)   & (xb_lin  >= 0)
            & np.isfinite(xd_lin)   & (xd_lin  > 0)
            & np.isfinite(T_lin)    & (T_lin   > 0)
            & np.isfinite(xb_prev_lin) & (xb_prev_lin > 0)
            & np.isfinite(xd_prev_lin) & (xd_prev_lin > 0)
            & np.isfinite(T_prev_lin)  & (T_prev_lin  > 0)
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

        xd_prev  = xd_prev_lin[valid]
        T_prev_v = T_prev_lin[valid]

        xd_prev_safe   = np.maximum(xd_prev,   1e-8)
        T_prev_safe    = np.maximum(T_prev_v,  1e-8)
        xb_prev_safe_a = np.maximum(xb_prev,   1e-8)

        alpha_prev = np.log(xd_prev_safe / xb_prev_safe_a) / T_prev_safe
        alpha_prev = np.clip(alpha_prev, 1e-8, alpha_cap)

        log_xd_prev    = np.log(xd_prev_safe)
        log_alpha_prev = np.log(alpha_prev)
        log_T_prev     = np.log(T_prev_safe)

        X_lin = np.stack(
            [f, xb, alpha, log_f, log_xb, log_alpha,
             xb_prev, log_xb_prev,
             xd_prev, log_xd_prev, alpha_prev, log_alpha_prev,
             T_prev_v, log_T_prev],
            axis=1,
        )
        X_parts.append(X_lin.astype(np.float32))
        T_parts.append(T.astype(np.float32))

    if not X_parts:
        return np.empty((0, 14), dtype=np.float32), np.empty((0,), dtype=np.float32)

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

            xd_prev_lin = np.empty_like(xd_lin)
            xd_prev_lin[0]  = np.nan
            xd_prev_lin[1:] = xd_lin[:-1]

            T_prev_lin = np.empty_like(T_lin)
            T_prev_lin[0]  = np.nan
            T_prev_lin[1:] = T_lin[:-1]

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
                    and np.isfinite(xd_prev_lin[k]) and xd_prev_lin[k] > 0
                    and np.isfinite(T_prev_lin[k])  and T_prev_lin[k]  > 0
                )
                if not valid:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_fptd": float("nan")})
                    continue

                xb_safe      = max(float(xb_lin[k]),      1e-8)
                xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
                alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
                alpha = float(np.clip(alpha, 1e-8, alpha_cap))

                xd_prev_safe = max(float(xd_prev_lin[k]), 1e-8)
                T_prev_safe  = max(float(T_prev_lin[k]),  1e-8)
                alpha_prev = float(np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe)
                alpha_prev = float(np.clip(alpha_prev, 1e-8, alpha_cap))

                feat = np.array([
                    f_lin[k], xb_lin[k], alpha,
                    np.log(max(float(f_lin[k]), 1e-12)),
                    np.log(xb_safe),
                    np.log(max(alpha, 1e-12)),
                    xb_prev_lin[k],
                    np.log(xb_prev_safe),
                    xd_prev_lin[k],
                    np.log(xd_prev_safe),
                    alpha_prev,
                    np.log(max(alpha_prev, 1e-12)),
                    T_prev_lin[k],
                    np.log(T_prev_safe),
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


def compute_per_cell_ll_gamma(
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
    Compute per-cell log-likelihoods using the Gamma model.

    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx, ll_cell_gamma.
    """
    L, Gmax, _ = obs_n.shape
    rows: List[dict] = []

    with torch.no_grad():
        for i in range(L):
            lin = obs_n[i]

            f_lin   = lin[:, 0].astype(float)
            xb_lin  = lin[:, 1].astype(float)
            xd_lin  = lin[:, 2].astype(float)
            T_lin   = lin[:, 3].astype(float)

            xb_prev_lin = np.empty_like(xb_lin)
            xb_prev_lin[0]  = np.nan
            xb_prev_lin[1:] = xb_lin[:-1]

            xd_prev_lin = np.empty_like(xd_lin)
            xd_prev_lin[0]  = np.nan
            xd_prev_lin[1:] = xd_lin[:-1]

            T_prev_lin = np.empty_like(T_lin)
            T_prev_lin[0]  = np.nan
            T_prev_lin[1:] = T_lin[:-1]

            for k in range(Gmax):
                if not np.isfinite(xb_lin[k]) and not np.isfinite(T_lin[k]):
                    continue
                if k == 0:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_gamma": float("nan")})
                    continue
                valid = (
                    np.isfinite(f_lin[k])        and f_lin[k]        >  0
                    and np.isfinite(xb_lin[k])   and xb_lin[k]       >= 0
                    and np.isfinite(xd_lin[k])   and xd_lin[k]       >  0
                    and np.isfinite(T_lin[k])    and T_lin[k]         >  0
                    and np.isfinite(xb_prev_lin[k]) and xb_prev_lin[k] > 0
                    and np.isfinite(xd_prev_lin[k]) and xd_prev_lin[k] > 0
                    and np.isfinite(T_prev_lin[k])  and T_prev_lin[k]  > 0
                )
                if not valid:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_gamma": float("nan")})
                    continue

                xb_safe      = max(float(xb_lin[k]),      1e-8)
                xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
                alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
                alpha = float(np.clip(alpha, 1e-8, alpha_cap))

                xd_prev_safe = max(float(xd_prev_lin[k]), 1e-8)
                T_prev_safe  = max(float(T_prev_lin[k]),  1e-8)
                alpha_prev = float(np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe)
                alpha_prev = float(np.clip(alpha_prev, 1e-8, alpha_cap))

                feat = np.array([
                    f_lin[k], xb_lin[k], alpha,
                    np.log(max(float(f_lin[k]), 1e-12)),
                    np.log(xb_safe),
                    np.log(max(alpha, 1e-12)),
                    xb_prev_lin[k],
                    np.log(xb_prev_safe),
                    xd_prev_lin[k],
                    np.log(xd_prev_safe),
                    alpha_prev,
                    np.log(max(alpha_prev, 1e-12)),
                    T_prev_lin[k],
                    np.log(T_prev_safe),
                ], dtype=np.float32)

                feat_t = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
                Xs = (feat_t - x_mean_t) / x_std_t
                yhat = model(Xs)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                k_p     = torch.exp(log_params[0, 0])
                theta_p = torch.exp(log_params[0, 1])
                T_t = torch.tensor([float(T_lin[k])], dtype=torch.float32, device=device)
                ll_val = float(gamma_logpdf(T_t, k_p.unsqueeze(0), theta_p.unsqueeze(0))[0].item())
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_gamma": ll_val})

    return rows


def compute_per_cell_ll_gaussian(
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
    Compute per-cell log-likelihoods using the Gaussian model.

    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx, ll_cell_gaussian.
    """
    L, Gmax, _ = obs_n.shape
    rows: List[dict] = []

    with torch.no_grad():
        for i in range(L):
            lin = obs_n[i]

            f_lin   = lin[:, 0].astype(float)
            xb_lin  = lin[:, 1].astype(float)
            xd_lin  = lin[:, 2].astype(float)
            T_lin   = lin[:, 3].astype(float)

            xb_prev_lin = np.empty_like(xb_lin)
            xb_prev_lin[0]  = np.nan
            xb_prev_lin[1:] = xb_lin[:-1]

            xd_prev_lin = np.empty_like(xd_lin)
            xd_prev_lin[0]  = np.nan
            xd_prev_lin[1:] = xd_lin[:-1]

            T_prev_lin = np.empty_like(T_lin)
            T_prev_lin[0]  = np.nan
            T_prev_lin[1:] = T_lin[:-1]

            for k in range(Gmax):
                if not np.isfinite(xb_lin[k]) and not np.isfinite(T_lin[k]):
                    continue
                if k == 0:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_gaussian": float("nan")})
                    continue
                valid = (
                    np.isfinite(f_lin[k])        and f_lin[k]        >  0
                    and np.isfinite(xb_lin[k])   and xb_lin[k]       >= 0
                    and np.isfinite(xd_lin[k])   and xd_lin[k]       >  0
                    and np.isfinite(T_lin[k])    and T_lin[k]         >  0
                    and np.isfinite(xb_prev_lin[k]) and xb_prev_lin[k] > 0
                    and np.isfinite(xd_prev_lin[k]) and xd_prev_lin[k] > 0
                    and np.isfinite(T_prev_lin[k])  and T_prev_lin[k]  > 0
                )
                if not valid:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_gaussian": float("nan")})
                    continue

                xb_safe      = max(float(xb_lin[k]),      1e-8)
                xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
                alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
                alpha = float(np.clip(alpha, 1e-8, alpha_cap))

                xd_prev_safe = max(float(xd_prev_lin[k]), 1e-8)
                T_prev_safe  = max(float(T_prev_lin[k]),  1e-8)
                alpha_prev = float(np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe)
                alpha_prev = float(np.clip(alpha_prev, 1e-8, alpha_cap))

                feat = np.array([
                    f_lin[k], xb_lin[k], alpha,
                    np.log(max(float(f_lin[k]), 1e-12)),
                    np.log(xb_safe),
                    np.log(max(alpha, 1e-12)),
                    xb_prev_lin[k],
                    np.log(xb_prev_safe),
                    xd_prev_lin[k],
                    np.log(xd_prev_safe),
                    alpha_prev,
                    np.log(max(alpha_prev, 1e-12)),
                    T_prev_lin[k],
                    np.log(T_prev_safe),
                ], dtype=np.float32)

                feat_t = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
                Xs = (feat_t - x_mean_t) / x_std_t
                yhat = model(Xs)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                mu_p    = log_params[0, 0]
                sigma_p = torch.exp(log_params[0, 1])
                T_t = torch.tensor([float(T_lin[k])], dtype=torch.float32, device=device)
                ll_val = float(gaussian_logpdf(T_t, mu_p.unsqueeze(0), sigma_p.unsqueeze(0))[0].item())
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_gaussian": ll_val})

    return rows


def compute_per_cell_ll_lognormal(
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
    Compute per-cell log-likelihoods using the Log-normal model.

    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx, ll_cell_lognormal.
    """
    L, Gmax, _ = obs_n.shape
    rows: List[dict] = []

    with torch.no_grad():
        for i in range(L):
            lin = obs_n[i]

            f_lin   = lin[:, 0].astype(float)
            xb_lin  = lin[:, 1].astype(float)
            xd_lin  = lin[:, 2].astype(float)
            T_lin   = lin[:, 3].astype(float)

            xb_prev_lin = np.empty_like(xb_lin)
            xb_prev_lin[0]  = np.nan
            xb_prev_lin[1:] = xb_lin[:-1]

            xd_prev_lin = np.empty_like(xd_lin)
            xd_prev_lin[0]  = np.nan
            xd_prev_lin[1:] = xd_lin[:-1]

            T_prev_lin = np.empty_like(T_lin)
            T_prev_lin[0]  = np.nan
            T_prev_lin[1:] = T_lin[:-1]

            for k in range(Gmax):
                if not np.isfinite(xb_lin[k]) and not np.isfinite(T_lin[k]):
                    continue
                if k == 0:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_lognormal": float("nan")})
                    continue
                valid = (
                    np.isfinite(f_lin[k])        and f_lin[k]        >  0
                    and np.isfinite(xb_lin[k])   and xb_lin[k]       >= 0
                    and np.isfinite(xd_lin[k])   and xd_lin[k]       >  0
                    and np.isfinite(T_lin[k])    and T_lin[k]         >  0
                    and np.isfinite(xb_prev_lin[k]) and xb_prev_lin[k] > 0
                    and np.isfinite(xd_prev_lin[k]) and xd_prev_lin[k] > 0
                    and np.isfinite(T_prev_lin[k])  and T_prev_lin[k]  > 0
                )
                if not valid:
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_lognormal": float("nan")})
                    continue

                xb_safe      = max(float(xb_lin[k]),      1e-8)
                xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
                alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
                alpha = float(np.clip(alpha, 1e-8, alpha_cap))

                xd_prev_safe = max(float(xd_prev_lin[k]), 1e-8)
                T_prev_safe  = max(float(T_prev_lin[k]),  1e-8)
                alpha_prev = float(np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe)
                alpha_prev = float(np.clip(alpha_prev, 1e-8, alpha_cap))

                feat = np.array([
                    f_lin[k], xb_lin[k], alpha,
                    np.log(max(float(f_lin[k]), 1e-12)),
                    np.log(xb_safe),
                    np.log(max(alpha, 1e-12)),
                    xb_prev_lin[k],
                    np.log(xb_prev_safe),
                    xd_prev_lin[k],
                    np.log(xd_prev_safe),
                    alpha_prev,
                    np.log(max(alpha_prev, 1e-12)),
                    T_prev_lin[k],
                    np.log(T_prev_safe),
                ], dtype=np.float32)

                feat_t = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
                Xs = (feat_t - x_mean_t) / x_std_t
                yhat = model(Xs)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                mu_ln_p    = log_params[0, 0]
                sigma_ln_p = torch.exp(log_params[0, 1])
                T_t = torch.tensor([float(T_lin[k])], dtype=torch.float32, device=device)
                ll_val = float(lognormal_logpdf(T_t, mu_ln_p.unsqueeze(0), sigma_ln_p.unsqueeze(0))[0].item())
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, "ll_cell_lognormal": ll_val})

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

        self.heads = nn.ModuleList([head() for _ in range(out_dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([h(z) for h in self.heads], dim=-1)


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


def gamma_logpdf(
    T: torch.Tensor,
    k: torch.Tensor,
    theta: torch.Tensor,
) -> torch.Tensor:
    """Log-PDF of Gamma(k, theta) where theta is the scale parameter.

    log p(T) = (k-1)*log(T) - T/theta - k*log(theta) - lgamma(k)
    """
    eps = 1e-12
    T     = torch.clamp(T,     min=eps)
    k     = torch.clamp(k,     min=eps)
    theta = torch.clamp(theta, min=eps)
    return (k - 1.0) * torch.log(T) - T / theta - k * torch.log(theta) - torch.lgamma(k)


_LOG_2PI = float(np.log(2.0 * np.pi))


def gaussian_logpdf(
    T: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Log-PDF of Normal(mu, sigma).

    log p(T) = -0.5*log(2*pi) - log(sigma) - 0.5*((T - mu)/sigma)^2
    """
    eps = 1e-12
    sigma = torch.clamp(sigma, min=eps)
    return (
        -0.5 * _LOG_2PI
        - torch.log(sigma)
        - 0.5 * ((T - mu) / sigma) ** 2
    )


def lognormal_logpdf(
    T: torch.Tensor,
    mu_ln: torch.Tensor,
    sigma_ln: torch.Tensor,
) -> torch.Tensor:
    """Log-PDF of LogNormal(mu_ln, sigma_ln) for T > 0.

    log p(T) = -log(T) - 0.5*log(2*pi) - log(sigma_ln) - 0.5*((log(T) - mu_ln)/sigma_ln)^2
    """
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    sigma_ln = torch.clamp(sigma_ln, min=eps)
    log_T = torch.log(T)
    return (
        -log_T
        - 0.5 * _LOG_2PI
        - torch.log(sigma_ln)
        - 0.5 * ((log_T - mu_ln) / sigma_ln) ** 2
    )


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(args):
    rng = np.random.default_rng()
    #torch.manual_seed()

    os.makedirs(args.outdir, exist_ok=True)

    model_path           = os.path.join(args.outdir, "fptd_real_model.pt")
    scaler_path          = os.path.join(args.outdir, "fptd_real_scalers.npz")
    model_path_gamma     = os.path.join(args.outdir, "fptd_real_model_gamma.pt")
    scaler_path_gamma    = os.path.join(args.outdir, "fptd_real_scalers_gamma.npz")
    model_path_gaussian  = os.path.join(args.outdir, "fptd_real_model_gaussian.pt")
    scaler_path_gaussian = os.path.join(args.outdir, "fptd_real_scalers_gaussian.npz")
    model_path_lognormal  = os.path.join(args.outdir, "fptd_real_model_lognormal.pt")
    scaler_path_lognormal = os.path.join(args.outdir, "fptd_real_scalers_lognormal.npz")

    gengamma_exists = os.path.exists(model_path)     and os.path.exists(scaler_path)
    gamma_exists    = os.path.exists(model_path_gamma)    and os.path.exists(scaler_path_gamma)
    gaussian_exists = os.path.exists(model_path_gaussian) and os.path.exists(scaler_path_gaussian)
    lognormal_exists = os.path.exists(model_path_lognormal) and os.path.exists(scaler_path_lognormal)

    head_hidden = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve display names once
    if args.names is not None and len(args.names) == len(args.datasets):
        ds_names = list(args.names)
    else:
        if args.names is not None:
            print(
                f"[WARN] --names has {len(args.names)} entries but --data has "
                f"{len(args.datasets)}; falling back to file paths."
            )
        ds_names = list(args.datasets)

    # ------------------------------------------------------------------
    # 1.  Load and normalise all datasets — only if at least one model
    #     needs training.
    # ------------------------------------------------------------------
    need_training = not (gengamma_exists and gamma_exists and gaussian_exists and lognormal_exists)

    if need_training:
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

        # Record dataset membership for balanced sampling
        dataset_cell_counts = [part.shape[0] for part in X_parts]
        dataset_labels = np.concatenate([
            np.full(n, i, dtype=np.int64) for i, n in enumerate(dataset_cell_counts)
        ])  # shape (N,) — dataset index for each cell

        X = np.concatenate(X_parts, axis=0)   # (N, 14)
        T_obs = np.concatenate(T_parts, axis=0)  # (N,)
        N = X.shape[0]
        print(f"Total cells: {N}")

        # ------------------------------------------------------------------
        # 2.  Train / validation split
        # ------------------------------------------------------------------
        idx = rng.permutation(N)
        n_val = max(1, int(N * args.val_frac))
        idx_val = idx[:n_val]
        idx_tr  = idx[n_val:]

        # ------------------------------------------------------------------
        # 3.  Standardise inputs using training-set statistics
        # ------------------------------------------------------------------
        x_scaler = StandardScaler()
        x_scaler.fit(X[idx_tr])
        x_mean = x_scaler.mean_.astype(np.float32)
        x_std  = x_scaler.scale_.astype(np.float32)

        log_T_tr = np.log(T_obs[idx_tr]).reshape(-1, 1)  # (N_tr, 1)

        # 3-col Y scaler for gengamma
        _log_T_rep3 = np.concatenate([log_T_tr, log_T_tr, log_T_tr], axis=1)  # (N_tr, 3)
        y_scaler3 = StandardScaler()
        y_scaler3.fit(_log_T_rep3)
        y_mean3  = y_scaler3.mean_.astype(np.float32)
        y_scale3 = y_scaler3.scale_.astype(np.float32)

        # 2-col Y scaler for gamma and gaussian
        _log_T_rep2 = np.concatenate([log_T_tr, log_T_tr], axis=1)  # (N_tr, 2)
        y_scaler2 = StandardScaler()
        y_scaler2.fit(_log_T_rep2)
        y_mean2  = y_scaler2.mean_.astype(np.float32)
        y_scale2 = y_scaler2.scale_.astype(np.float32)

        Xtr = x_scaler.transform(X[idx_tr]).astype(np.float32)
        Xva = x_scaler.transform(X[idx_val]).astype(np.float32)
        Ttr = T_obs[idx_tr].astype(np.float32)
        Tva = T_obs[idx_val].astype(np.float32)

        # Fit linear regression once on normalized training data (for Stage 1 warm-up)
        lr_model = LinearRegression()
        lr_model.fit(Xtr, Ttr)

        Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
        Ttr_t = torch.tensor(Ttr, dtype=torch.float32, device=device)
        Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
        Tva_t = torch.tensor(Tva, dtype=torch.float32, device=device)

        # Precompute LR predictions for the entire training set to avoid
        # repeated CPU-GPU transfers during Stage 1 warm-up.
        T_hat_tr = torch.tensor(
            lr_model.predict(Xtr).astype(np.float32),
            dtype=torch.float32, device=device,
        )

        train_ds = TensorDataset(Xtr_t, Ttr_t)
        # Warmup DataLoader carries precomputed T_hat as a 3rd element so that
        # _warmup_loop does not need to call lr_model.predict() per batch.
        warmup_ds = TensorDataset(Xtr_t, Ttr_t, T_hat_tr)
        val_ds = TensorDataset(Xva_t, Tva_t)

        n_datasets = len(dataset_cell_counts)
        if args.balanced_sampling and n_datasets > 1:
            print(f"Balanced sampling enabled: {n_datasets} datasets, each weighted equally.")
            for i, (path, n) in enumerate(zip(args.datasets, dataset_cell_counts)):
                print(f"  Dataset {i}: {path} — {n} cells (weight per cell: {1.0/n:.4e})")

            # Training sampler
            cell_weights_tr = np.zeros(len(idx_tr), dtype=np.float64)
            for ds_idx in range(n_datasets):
                mask = (dataset_labels[idx_tr] == ds_idx)
                if mask.sum() > 0:
                    cell_weights_tr[mask] = 1.0 / mask.sum()
            cell_weights_tr = cell_weights_tr / cell_weights_tr.sum() if cell_weights_tr.sum() > 0 else cell_weights_tr

            sampler_tr = torch.utils.data.WeightedRandomSampler(
                weights=torch.tensor(cell_weights_tr, dtype=torch.float64),
                num_samples=len(idx_tr),
                replacement=True,
            )
            train_loader = DataLoader(
                train_ds, batch_size=args.batch_size, sampler=sampler_tr, drop_last=False
            )
            warmup_loader = DataLoader(
                warmup_ds, batch_size=args.batch_size, sampler=sampler_tr, drop_last=False
            )

            # Validation sampler
            cell_weights_va = np.zeros(len(idx_val), dtype=np.float64)
            for ds_idx in range(n_datasets):
                mask = (dataset_labels[idx_val] == ds_idx)
                if mask.sum() > 0:
                    cell_weights_va[mask] = 1.0 / mask.sum()
            cell_weights_va = cell_weights_va / cell_weights_va.sum() if cell_weights_va.sum() > 0 else cell_weights_va

            sampler_va = torch.utils.data.WeightedRandomSampler(
                weights=torch.tensor(cell_weights_va, dtype=torch.float64),
                num_samples=len(idx_val),
                replacement=True,
            )
            val_loader = DataLoader(
                val_ds, batch_size=args.batch_size, sampler=sampler_va, drop_last=False
            )
        else:
            print("Balanced sampling disabled (or only one dataset): using pooled uniform sampling.")
            train_loader = DataLoader(
                train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False
            )
            warmup_loader = DataLoader(
                warmup_ds, batch_size=args.batch_size, shuffle=True, drop_last=False
            )
            val_loader = DataLoader(
                val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False
            )

    # ------------------------------------------------------------------
    # Helper: run one training loop and return (best_model, history)
    # ------------------------------------------------------------------
    def _train_loop(net, y_mean_t, y_scale_t, nll_fn, optimizer=None):
        """Generic training loop; nll_fn(tb, log_params) -> per-sample NLL tensor."""
        if optimizer is None:
            optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=0.0
        )
        best_val = float("inf")
        best_state = None
        patience_wait = 0
        train_hist = []
        val_hist = []

        for epoch in range(1, args.epochs + 1):
            net.train()
            tr_nll_sum = 0.0
            tr_n = 0
            for xb, tb in train_loader:
                optimizer.zero_grad()
                yhat = net(xb)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                per_sample_nll = nll_fn(tb, log_params)
                k_keep = max(1, int(per_sample_nll.shape[0] * args.trim_keep_frac))
                nll_sorted, _ = torch.sort(per_sample_nll)
                nll = nll_sorted[:k_keep].mean()
                nll.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                tr_nll_sum += nll.item() * k_keep
                tr_n += k_keep

            scheduler.step()

            net.eval()
            va_nll_sum = 0.0
            va_n = 0
            with torch.no_grad():
                for xb, tb in val_loader:
                    yhat = net(xb)
                    log_params = yhat * y_scale_t + y_mean_t
                    log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                    per_sample_nll_v = nll_fn(tb, log_params)
                    k_keep_v = max(1, int(per_sample_nll_v.shape[0] * args.trim_keep_frac))
                    nll_v_sorted, _ = torch.sort(per_sample_nll_v)
                    nll_v = nll_v_sorted[:k_keep_v].mean()
                    va_nll_sum += nll_v.item() * k_keep_v
                    va_n += k_keep_v

            train_nll = tr_nll_sum / max(1, tr_n)
            val_nll   = va_nll_sum  / max(1, va_n)
            train_hist.append(train_nll)
            val_hist.append(val_nll)

            if np.isfinite(val_nll) and val_nll < best_val - 1e-6:
                best_val = val_nll
                best_state = {
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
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
                f"best_val_nll={best_val:.6g}, lr={current_lr:.3e}, "
                f"patience={patience_wait}/{args.patience}"
            )

        if best_state is not None:
            net.load_state_dict(best_state)
        return net, train_hist, val_hist, best_val

    # ------------------------------------------------------------------
    # Helper: save training curve
    # ------------------------------------------------------------------
    def _save_curve(train_hist, val_hist, csv_path, png_path, title, ylabel="NLL"):
        col = ylabel.lower().replace(" ", "_")
        df_dict = {
            "epoch": np.arange(1, len(train_hist) + 1),
            f"train_{col}": train_hist,
        }
        if val_hist:
            df_dict[f"val_{col}"] = val_hist
        pd.DataFrame(df_dict).to_csv(csv_path, index=False)
        print(f"Training curve CSV saved to {csv_path}")

        fig, ax = plt.subplots(figsize=(8, 4))
        epochs_x = np.arange(1, len(train_hist) + 1)
        ax.plot(epochs_x, train_hist, label=f"train {ylabel}")
        if val_hist:
            ax.plot(epochs_x, val_hist, label=f"val {ylabel}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        print(f"Training curve plot saved to {png_path}")

    # ------------------------------------------------------------------
    # Helper: MSE warm-up loop (Stage 1)
    # ------------------------------------------------------------------
    def _warmup_loop(net, optimizer, loader, n_epochs, dist_type, y_mean, y_scale, device):
        """Stage 1: MSE warm-up to anchor mu/sigma to linear-regression predictions.

        ``loader`` must yield ``(x_batch, t_batch, T_hat_batch)`` where
        ``T_hat_batch`` is the precomputed linear-regression prediction.
        """
        net.train()
        warmup_hist = []
        for epoch in range(1, n_epochs + 1):
            epoch_loss = 0.0
            n_batches = 0
            for xb, _tb, T_hat in loader:
                optimizer.zero_grad()
                # sigma_target = |1 - T_hat|: the linear-regression prediction is
                # an estimate of the normalised division time, which is close to 1
                # on average, so |1 - T_hat| gives a reasonable initial scale for
                # the spread around the mean.
                sigma_target = torch.clamp(torch.abs(1.0 - T_hat), min=1e-3)

                output = net(xb)
                output_denorm = output * y_scale + y_mean

                if dist_type == "gengamma":
                    log_a, _log_c, log_scale = output_denorm[:, 0], output_denorm[:, 1], output_denorm[:, 2]
                    mu_pred = torch.exp(log_scale) * torch.exp(log_a)
                    sigma_pred = torch.exp(log_scale) * torch.sqrt(torch.exp(log_a))
                elif dist_type == "gamma":
                    log_k, log_theta = output_denorm[:, 0], output_denorm[:, 1]
                    mu_pred = torch.exp(log_k) * torch.exp(log_theta)
                    sigma_pred = torch.sqrt(torch.exp(log_k)) * torch.exp(log_theta)
                elif dist_type == "gaussian":
                    mu_out, log_sigma = output_denorm[:, 0], output_denorm[:, 1]
                    mu_pred = mu_out
                    sigma_pred = torch.exp(log_sigma)
                elif dist_type == "lognormal":
                    mu_ln_out, log_sigma_ln = output_denorm[:, 0], output_denorm[:, 1]
                    # Warmup approximation: use exp(mu_ln) as a proxy for E[T] = exp(mu_ln + sigma_ln^2/2).
                    # The full formula is more complex; this simplified form is stable during early training.
                    mu_pred = torch.exp(mu_ln_out)
                    sigma_pred = torch.exp(log_sigma_ln)
                else:
                    raise ValueError(f"Unknown dist_type: {dist_type!r}")

                # Clamp to [0.01, 100] to prevent exploding gradients from
                # unbounded exponentials during early training.
                mu_pred = torch.clamp(mu_pred, 0.01, 100.0)
                sigma_pred = torch.clamp(sigma_pred, 0.01, 100.0)

                loss = F.mse_loss(mu_pred, T_hat) + F.mse_loss(sigma_pred, sigma_target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(1, n_batches)
            warmup_hist.append(avg_loss)
            print(f"[Stage 1 - Warmup] Epoch {epoch}/{n_epochs}: loss={avg_loss:.6g}")

        return warmup_hist

    # ==================================================================
    # 4a.  Gengamma model
    # ==================================================================
    if gengamma_exists:
        print(f"Model checkpoint found at {model_path}; skipping gengamma training.")
        ckpt = torch.load(model_path, map_location=device)
        model_gg = MLP(
            in_dim=ckpt.get("in_dim", 8),
            hidden_sizes=ckpt.get("hidden_sizes", tuple(args.hidden)),
            head_hidden=ckpt.get("head_hidden", 32),
            dropout=ckpt.get("dropout", float(args.dropout)),
            out_dim=ckpt.get("out_dim", 3),
        ).to(device)
        model_gg.load_state_dict(ckpt["state_dict"])
        model_gg.eval()
        scalers_gg  = np.load(scaler_path)
        x_mean_gg   = scalers_gg["x_mean"].astype(np.float32)
        x_std_gg    = scalers_gg["x_scale"].astype(np.float32)
        y_mean_gg   = scalers_gg["y_mean"].astype(np.float32)
        y_scale_gg  = scalers_gg["y_scale"].astype(np.float32)
        best_val_nll_gg = None
    else:
        def _gg_nll(tb, lp):
            a_p = torch.exp(lp[:, 0])
            c_p = torch.exp(lp[:, 1])
            s_p = torch.exp(lp[:, 2])
            return -gengamma_logpdf(tb, a_p, c_p, s_p)

        y_mean_t3  = torch.tensor(y_mean3, dtype=torch.float32, device=device)
        y_scale_t3 = torch.tensor(y_scale3, dtype=torch.float32, device=device)

        model_gg = MLP(
            in_dim=14,
            hidden_sizes=tuple(args.hidden),
            head_hidden=head_hidden,
            dropout=args.dropout,
            out_dim=3,
        ).to(device)
        optimizer_gg = torch.optim.Adam(model_gg.parameters(), lr=args.lr)
        if not args.no_warmup and args.warmup_epochs > 0:
            print(f"[Stage 1 - Warmup] MSE warm-up for {args.warmup_epochs} epochs (gengamma) ...")
            warmup_hist_gg = _warmup_loop(
                model_gg, optimizer_gg, warmup_loader,
                n_epochs=args.warmup_epochs, dist_type="gengamma",
                y_mean=y_mean_t3, y_scale=y_scale_t3, device=device,
            )
            _save_curve(
                warmup_hist_gg, [],
                os.path.join(args.outdir, "warmup_curve_gengamma.csv"),
                os.path.join(args.outdir, "warmup_curve_gengamma.png"),
                "Warm-up MSE curve — Gengamma",
                ylabel="MSE Loss",
            )
            print("Stage 1 complete. Proceeding to Stage 2 (NLL training)...")
        print("[Stage 2 - NLL] Training gengamma model ...")
        model_gg, train_hist_gg, val_hist_gg, best_val_nll_gg = _train_loop(
            model_gg, y_mean_t3, y_scale_t3, _gg_nll, optimizer=optimizer_gg
        )

        torch.save(
            {
                "state_dict": model_gg.state_dict(),
                "in_dim": 14,
                "hidden_sizes": tuple(args.hidden),
                "dropout": float(args.dropout),
                "head_hidden": head_hidden,
                "out_dim": 3,
            },
            model_path,
        )
        print(f"Model saved to {model_path}")

        np.savez(
            scaler_path,
            x_mean=x_mean,
            x_scale=x_std,
            y_mean=y_mean3,
            y_scale=y_scale3,
            feature_names=np.array(
                ["f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
                 "xb_prev_norm", "log_xb_prev_norm",
                 "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
                 "T_prev", "log_T_prev"],
                dtype=object,
            ),
            target_names=np.array(["log_a", "log_c", "log_scale"], dtype=object),
        )
        print(f"Scalers saved to {scaler_path}")

        _save_curve(
            train_hist_gg, val_hist_gg,
            os.path.join(args.outdir, "training_curve.csv"),
            os.path.join(args.outdir, "training_curve.png"),
            "Training curve — gengamma NLL on real data",
        )

        x_mean_gg  = x_mean
        x_std_gg   = x_std
        y_mean_gg  = y_mean3
        y_scale_gg = y_scale3
        model_gg.eval()

    x_mean_t_gg  = torch.tensor(x_mean_gg,  dtype=torch.float32, device=device)
    x_std_t_gg   = torch.tensor(x_std_gg,   dtype=torch.float32, device=device)
    y_mean_t_gg  = torch.tensor(y_mean_gg,  dtype=torch.float32, device=device)
    y_scale_t_gg = torch.tensor(y_scale_gg, dtype=torch.float32, device=device)

    # ==================================================================
    # 4b.  Gamma model
    # ==================================================================
    if gamma_exists:
        print(f"Gamma model checkpoint found at {model_path_gamma}; skipping gamma training.")
        ckpt_g = torch.load(model_path_gamma, map_location=device)
        model_gamma = MLP(
            in_dim=ckpt_g.get("in_dim", 8),
            hidden_sizes=ckpt_g.get("hidden_sizes", tuple(args.hidden)),
            head_hidden=ckpt_g.get("head_hidden", 32),
            dropout=ckpt_g.get("dropout", float(args.dropout)),
            out_dim=ckpt_g.get("out_dim", 2),
        ).to(device)
        model_gamma.load_state_dict(ckpt_g["state_dict"])
        model_gamma.eval()
        scalers_g  = np.load(scaler_path_gamma)
        x_mean_g   = scalers_g["x_mean"].astype(np.float32)
        x_std_g    = scalers_g["x_scale"].astype(np.float32)
        y_mean_g   = scalers_g["y_mean"].astype(np.float32)
        y_scale_g  = scalers_g["y_scale"].astype(np.float32)
    else:
        def _gamma_nll(tb, lp):
            k_p     = torch.exp(lp[:, 0])
            theta_p = torch.exp(lp[:, 1])
            return -gamma_logpdf(tb, k_p, theta_p)

        y_mean_t2  = torch.tensor(y_mean2, dtype=torch.float32, device=device)
        y_scale_t2 = torch.tensor(y_scale2, dtype=torch.float32, device=device)

        model_gamma = MLP(
            in_dim=14,
            hidden_sizes=tuple(args.hidden),
            head_hidden=head_hidden,
            dropout=args.dropout,
            out_dim=2,
        ).to(device)
        optimizer_gamma = torch.optim.Adam(model_gamma.parameters(), lr=args.lr)
        if not args.no_warmup and args.warmup_epochs > 0:
            print(f"[Stage 1 - Warmup] MSE warm-up for {args.warmup_epochs} epochs (gamma) ...")
            warmup_hist_g = _warmup_loop(
                model_gamma, optimizer_gamma, warmup_loader,
                n_epochs=args.warmup_epochs, dist_type="gamma",
                y_mean=y_mean_t2, y_scale=y_scale_t2, device=device,
            )
            _save_curve(
                warmup_hist_g, [],
                os.path.join(args.outdir, "warmup_curve_gamma.csv"),
                os.path.join(args.outdir, "warmup_curve_gamma.png"),
                "Warm-up MSE curve — Gamma",
                ylabel="MSE Loss",
            )
            print("Stage 1 complete. Proceeding to Stage 2 (NLL training)...")
        print("[Stage 2 - NLL] Training gamma model ...")
        model_gamma, train_hist_g, val_hist_g, _ = _train_loop(
            model_gamma, y_mean_t2, y_scale_t2, _gamma_nll, optimizer=optimizer_gamma
        )

        torch.save(
            {
                "state_dict": model_gamma.state_dict(),
                "in_dim": 14,
                "hidden_sizes": tuple(args.hidden),
                "dropout": float(args.dropout),
                "head_hidden": head_hidden,
                "out_dim": 2,
            },
            model_path_gamma,
        )
        print(f"Gamma model saved to {model_path_gamma}")

        np.savez(
            scaler_path_gamma,
            x_mean=x_mean,
            x_scale=x_std,
            y_mean=y_mean2,
            y_scale=y_scale2,
            feature_names=np.array(
                ["f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
                 "xb_prev_norm", "log_xb_prev_norm",
                 "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
                 "T_prev", "log_T_prev"],
                dtype=object,
            ),
            target_names=np.array(["log_k", "log_theta"], dtype=object),
        )
        print(f"Gamma scalers saved to {scaler_path_gamma}")

        _save_curve(
            train_hist_g, val_hist_g,
            os.path.join(args.outdir, "training_curve_gamma.csv"),
            os.path.join(args.outdir, "training_curve_gamma.png"),
            "Training curve — Gamma NLL on real data",
        )

        x_mean_g  = x_mean
        x_std_g   = x_std
        y_mean_g  = y_mean2
        y_scale_g = y_scale2
        model_gamma.eval()

    x_mean_t_g  = torch.tensor(x_mean_g,  dtype=torch.float32, device=device)
    x_std_t_g   = torch.tensor(x_std_g,   dtype=torch.float32, device=device)
    y_mean_t_g  = torch.tensor(y_mean_g,  dtype=torch.float32, device=device)
    y_scale_t_g = torch.tensor(y_scale_g, dtype=torch.float32, device=device)

    # ==================================================================
    # 4c.  Gaussian model
    # ==================================================================
    if gaussian_exists:
        print(f"Gaussian model checkpoint found at {model_path_gaussian}; skipping gaussian training.")
        ckpt_gs = torch.load(model_path_gaussian, map_location=device)
        model_gaussian = MLP(
            in_dim=ckpt_gs.get("in_dim", 8),
            hidden_sizes=ckpt_gs.get("hidden_sizes", tuple(args.hidden)),
            head_hidden=ckpt_gs.get("head_hidden", 32),
            dropout=ckpt_gs.get("dropout", float(args.dropout)),
            out_dim=ckpt_gs.get("out_dim", 2),
        ).to(device)
        model_gaussian.load_state_dict(ckpt_gs["state_dict"])
        model_gaussian.eval()
        scalers_gs  = np.load(scaler_path_gaussian)
        x_mean_gs   = scalers_gs["x_mean"].astype(np.float32)
        x_std_gs    = scalers_gs["x_scale"].astype(np.float32)
        y_mean_gs   = scalers_gs["y_mean"].astype(np.float32)
        y_scale_gs  = scalers_gs["y_scale"].astype(np.float32)
    else:
        def _gaussian_nll(tb, lp):
            mu_p    = lp[:, 0]
            sigma_p = torch.exp(lp[:, 1])
            return -gaussian_logpdf(tb, mu_p, sigma_p)

        y_mean_t2  = torch.tensor(y_mean2, dtype=torch.float32, device=device)
        y_scale_t2 = torch.tensor(y_scale2, dtype=torch.float32, device=device)

        model_gaussian = MLP(
            in_dim=14,
            hidden_sizes=tuple(args.hidden),
            head_hidden=head_hidden,
            dropout=args.dropout,
            out_dim=2,
        ).to(device)
        optimizer_gaussian = torch.optim.Adam(model_gaussian.parameters(), lr=args.lr)
        if not args.no_warmup and args.warmup_epochs > 0:
            print(f"[Stage 1 - Warmup] MSE warm-up for {args.warmup_epochs} epochs (gaussian) ...")
            warmup_hist_gs = _warmup_loop(
                model_gaussian, optimizer_gaussian, warmup_loader,
                n_epochs=args.warmup_epochs, dist_type="gaussian",
                y_mean=y_mean_t2, y_scale=y_scale_t2, device=device,
            )
            _save_curve(
                warmup_hist_gs, [],
                os.path.join(args.outdir, "warmup_curve_gaussian.csv"),
                os.path.join(args.outdir, "warmup_curve_gaussian.png"),
                "Warm-up MSE curve — Gaussian",
                ylabel="MSE Loss",
            )
            print("Stage 1 complete. Proceeding to Stage 2 (NLL training)...")
        print("[Stage 2 - NLL] Training gaussian model ...")
        model_gaussian, train_hist_gs, val_hist_gs, _ = _train_loop(
            model_gaussian, y_mean_t2, y_scale_t2, _gaussian_nll, optimizer=optimizer_gaussian
        )

        torch.save(
            {
                "state_dict": model_gaussian.state_dict(),
                "in_dim": 14,
                "hidden_sizes": tuple(args.hidden),
                "dropout": float(args.dropout),
                "head_hidden": head_hidden,
                "out_dim": 2,
            },
            model_path_gaussian,
        )
        print(f"Gaussian model saved to {model_path_gaussian}")

        np.savez(
            scaler_path_gaussian,
            x_mean=x_mean,
            x_scale=x_std,
            y_mean=y_mean2,
            y_scale=y_scale2,
            feature_names=np.array(
                ["f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
                 "xb_prev_norm", "log_xb_prev_norm",
                 "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
                 "T_prev", "log_T_prev"],
                dtype=object,
            ),
            target_names=np.array(["mu", "log_sigma"], dtype=object),
        )
        print(f"Gaussian scalers saved to {scaler_path_gaussian}")

        _save_curve(
            train_hist_gs, val_hist_gs,
            os.path.join(args.outdir, "training_curve_gaussian.csv"),
            os.path.join(args.outdir, "training_curve_gaussian.png"),
            "Training curve — Gaussian NLL on real data",
        )

        x_mean_gs  = x_mean
        x_std_gs   = x_std
        y_mean_gs  = y_mean2
        y_scale_gs = y_scale2
        model_gaussian.eval()

    x_mean_t_gs  = torch.tensor(x_mean_gs,  dtype=torch.float32, device=device)
    x_std_t_gs   = torch.tensor(x_std_gs,   dtype=torch.float32, device=device)
    y_mean_t_gs  = torch.tensor(y_mean_gs,  dtype=torch.float32, device=device)
    y_scale_t_gs = torch.tensor(y_scale_gs, dtype=torch.float32, device=device)

    # ==================================================================
    # 4d.  Log-normal model
    # ==================================================================
    if lognormal_exists:
        print(f"Log-normal model checkpoint found at {model_path_lognormal}; skipping lognormal training.")
        ckpt_ln = torch.load(model_path_lognormal, map_location=device)
        model_lognormal = MLP(
            in_dim=ckpt_ln.get("in_dim", 8),
            hidden_sizes=ckpt_ln.get("hidden_sizes", tuple(args.hidden)),
            head_hidden=ckpt_ln.get("head_hidden", 32),
            dropout=ckpt_ln.get("dropout", float(args.dropout)),
            out_dim=ckpt_ln.get("out_dim", 2),
        ).to(device)
        model_lognormal.load_state_dict(ckpt_ln["state_dict"])
        model_lognormal.eval()
        scalers_ln  = np.load(scaler_path_lognormal)
        x_mean_ln   = scalers_ln["x_mean"].astype(np.float32)
        x_std_ln    = scalers_ln["x_scale"].astype(np.float32)
        y_mean_ln   = scalers_ln["y_mean"].astype(np.float32)
        y_scale_ln  = scalers_ln["y_scale"].astype(np.float32)
    else:
        def _lognormal_nll(tb, lp):
            mu_ln_p    = lp[:, 0]
            sigma_ln_p = torch.exp(lp[:, 1])
            return -lognormal_logpdf(tb, mu_ln_p, sigma_ln_p)

        y_mean_t2  = torch.tensor(y_mean2, dtype=torch.float32, device=device)
        y_scale_t2 = torch.tensor(y_scale2, dtype=torch.float32, device=device)

        model_lognormal = MLP(
            in_dim=14,
            hidden_sizes=tuple(args.hidden),
            head_hidden=head_hidden,
            dropout=args.dropout,
            out_dim=2,
        ).to(device)
        optimizer_lognormal = torch.optim.Adam(model_lognormal.parameters(), lr=args.lr)
        if not args.no_warmup and args.warmup_epochs > 0:
            print(f"[Stage 1 - Warmup] MSE warm-up for {args.warmup_epochs} epochs (lognormal) ...")
            warmup_hist_ln = _warmup_loop(
                model_lognormal, optimizer_lognormal, warmup_loader,
                n_epochs=args.warmup_epochs, dist_type="lognormal",
                y_mean=y_mean_t2, y_scale=y_scale_t2, device=device,
            )
            _save_curve(
                warmup_hist_ln, [],
                os.path.join(args.outdir, "warmup_curve_lognormal.csv"),
                os.path.join(args.outdir, "warmup_curve_lognormal.png"),
                "Warm-up MSE curve — Log-normal",
                ylabel="MSE Loss",
            )
            print("Stage 1 complete. Proceeding to Stage 2 (NLL training)...")
        print("[Stage 2 - NLL] Training lognormal model ...")
        model_lognormal, train_hist_ln, val_hist_ln, _ = _train_loop(
            model_lognormal, y_mean_t2, y_scale_t2, _lognormal_nll, optimizer=optimizer_lognormal
        )

        torch.save(
            {
                "state_dict": model_lognormal.state_dict(),
                "in_dim": 14,
                "hidden_sizes": tuple(args.hidden),
                "dropout": float(args.dropout),
                "head_hidden": head_hidden,
                "out_dim": 2,
            },
            model_path_lognormal,
        )
        print(f"Log-normal model saved to {model_path_lognormal}")

        np.savez(
            scaler_path_lognormal,
            x_mean=x_mean,
            x_scale=x_std,
            y_mean=y_mean2,
            y_scale=y_scale2,
            feature_names=np.array(
                ["f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
                 "xb_prev_norm", "log_xb_prev_norm",
                 "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
                 "T_prev", "log_T_prev"],
                dtype=object,
            ),
            target_names=np.array(["mu_ln", "log_sigma_ln"], dtype=object),
        )
        print(f"Log-normal scalers saved to {scaler_path_lognormal}")

        _save_curve(
            train_hist_ln, val_hist_ln,
            os.path.join(args.outdir, "training_curve_lognormal.csv"),
            os.path.join(args.outdir, "training_curve_lognormal.png"),
            "Training curve — Log-normal NLL on real data",
        )

        x_mean_ln  = x_mean
        x_std_ln   = x_std
        y_mean_ln  = y_mean2
        y_scale_ln = y_scale2
        model_lognormal.eval()

    x_mean_t_ln  = torch.tensor(x_mean_ln,  dtype=torch.float32, device=device)
    x_std_t_ln   = torch.tensor(x_std_ln,   dtype=torch.float32, device=device)
    y_mean_t_ln  = torch.tensor(y_mean_ln,  dtype=torch.float32, device=device)
    y_scale_t_ln = torch.tensor(y_scale_ln, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # 5.  Per-cell log-likelihood CSVs (all models, full dataset)
    # ------------------------------------------------------------------
    cell_ll_rows_gg = []
    cell_ll_rows_g  = []
    cell_ll_rows_gs = []
    cell_ll_rows_ln = []

    for i, path in enumerate(args.datasets):
        ds_display = ds_names[i]
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        cell_ll_rows_gg.extend(compute_per_cell_ll(
            obs_n, ds_display, model_gg,
            x_mean_t_gg, x_std_t_gg, y_mean_t_gg, y_scale_t_gg,
            device, alpha_cap=args.alpha_cap,
        ))
        cell_ll_rows_g.extend(compute_per_cell_ll_gamma(
            obs_n, ds_display, model_gamma,
            x_mean_t_g, x_std_t_g, y_mean_t_g, y_scale_t_g,
            device, alpha_cap=args.alpha_cap,
        ))
        cell_ll_rows_gs.extend(compute_per_cell_ll_gaussian(
            obs_n, ds_display, model_gaussian,
            x_mean_t_gs, x_std_t_gs, y_mean_t_gs, y_scale_t_gs,
            device, alpha_cap=args.alpha_cap,
        ))
        cell_ll_rows_ln.extend(compute_per_cell_ll_lognormal(
            obs_n, ds_display, model_lognormal,
            x_mean_t_ln, x_std_t_ln, y_mean_t_ln, y_scale_t_ln,
            device, alpha_cap=args.alpha_cap,
        ))

    # Save individual gengamma CSV (backward compatibility)
    cell_ll_csv = os.path.join(args.outdir, "cell_ll_fptd.csv")
    pd.DataFrame(cell_ll_rows_gg).to_csv(cell_ll_csv, index=False)
    print(f"Per-cell LL CSV saved to {cell_ll_csv} ({len(cell_ll_rows_gg)} rows)")

    # Save combined CSV
    df_gg = pd.DataFrame(cell_ll_rows_gg)
    df_g  = pd.DataFrame(cell_ll_rows_g)
    df_gs = pd.DataFrame(cell_ll_rows_gs)
    df_ln = pd.DataFrame(cell_ll_rows_ln)
    df_combined = df_gg.merge(
        df_g[["dataset", "lineage_idx", "cell_idx", "ll_cell_gamma"]],
        on=["dataset", "lineage_idx", "cell_idx"],
        how="left",
    ).merge(
        df_gs[["dataset", "lineage_idx", "cell_idx", "ll_cell_gaussian"]],
        on=["dataset", "lineage_idx", "cell_idx"],
        how="left",
    ).merge(
        df_ln[["dataset", "lineage_idx", "cell_idx", "ll_cell_lognormal"]],
        on=["dataset", "lineage_idx", "cell_idx"],
        how="left",
    )
    combined_csv = os.path.join(args.outdir, "cell_ll_combined.csv")
    df_combined.to_csv(combined_csv, index=False)
    print(f"Combined per-cell LL CSV saved to {combined_csv} ({len(df_combined)} rows)")

    return best_val_nll_gg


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
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=50,
        help="Number of MSE warm-up epochs before NLL training. Default: 50",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip Stage 1 warm-up and go directly to NLL training.",
    )
    parser.add_argument(
        "--balanced-sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If True (default), sample equally from each dataset per batch so that "
             "small datasets are not underrepresented. Use --no-balanced-sampling to "
             "revert to the original pooled behaviour.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
