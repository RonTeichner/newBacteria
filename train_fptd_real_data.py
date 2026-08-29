#!/usr/bin/env python3
"""train_fptd_real_data.py

Train neural networks to predict distribution parameters from real
observed biological data via pure NLL minimisation:

1. **Generalized-gamma network** (3 outputs: log_a, log_c, log_scale) —
   saved as ``fptd_real_model.pt`` / ``fptd_real_scalers.npz``.
2. **Gamma network** (2 outputs: log_k, log_theta) —
   saved as ``fptd_real_model_gamma.pt`` / ``fptd_real_scalers_gamma.npz``.
3. **Gaussian network** (2 outputs: mu, log_sigma) —
   saved as ``fptd_real_model_gaussian.pt`` / ``fptd_real_scalers_gaussian.npz``.
4. **Log-normal network — full 14-feature** (2 outputs: mu_ln, log_sigma_ln) —
   saved as ``model_lognormal_full_14features.pt`` /
   ``scalers_lognormal_full_14features.npz``.
5. **Log-normal network — reduced 6-feature** (2 outputs: mu_ln, log_sigma_ln) —
   uses only xb_norm, alpha, xb_prev_norm, log_xb_norm, log_alpha, log_xb_prev_norm —
   saved as ``model_lognormal_reduced_6features.pt`` /
   ``scalers_lognormal_reduced_6features.npz``.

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
import csv
import json
import math
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import gammaln as _gammaln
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
    obs_n: np.ndarray, alpha_cap: float = 50.0, return_ids: bool = False
):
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
    If return_ids is True, also returns:
    lin_ids  : (N,) int64 — lineage index for each valid cell
    cell_ids : (N,) int64 — generation index within lineage for each valid cell
    excl_lin_ids  : (M,) int64 — lineage index for each excluded real cell
    excl_cell_ids : (M,) int64 — generation index for each excluded real cell

    Notes
    -----
    Cells at generation 0 (no previous cell) are excluded because
    xb_prev is unavailable.  NaN-padded slots are also excluded.
    """
    L, Gmax, _ = obs_n.shape

    X_parts: List[np.ndarray] = []
    T_parts: List[np.ndarray] = []
    if return_ids:
        lin_id_parts:      List[np.ndarray] = []
        cell_id_parts:     List[np.ndarray] = []
        excl_lin_parts:    List[np.ndarray] = []
        excl_cell_parts:   List[np.ndarray] = []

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

        if return_ids:
            # real cells: T is finite (NaN-padded slots are not real)
            real_mask = np.isfinite(T_lin)
            valid_ks = np.where(valid)[0]
            excl_ks  = np.where(real_mask & ~valid)[0]
            lin_id_parts.append(np.full(len(valid_ks), i, dtype=np.int64))
            cell_id_parts.append(valid_ks.astype(np.int64))
            if len(excl_ks):
                excl_lin_parts.append(np.full(len(excl_ks), i, dtype=np.int64))
                excl_cell_parts.append(excl_ks.astype(np.int64))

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
        if return_ids:
            empty64 = np.empty((0,), dtype=np.int64)
            excl_lin  = np.concatenate(excl_lin_parts,  axis=0) if excl_lin_parts  else empty64
            excl_cell = np.concatenate(excl_cell_parts, axis=0) if excl_cell_parts else empty64
            return (np.empty((0, 14), dtype=np.float32), np.empty((0,), dtype=np.float32),
                    empty64, empty64, excl_lin, excl_cell)
        return np.empty((0, 14), dtype=np.float32), np.empty((0,), dtype=np.float32)

    X_out = np.concatenate(X_parts, axis=0)
    T_out = np.concatenate(T_parts, axis=0)
    if return_ids:
        empty64 = np.empty((0,), dtype=np.int64)
        lin_ids  = np.concatenate(lin_id_parts,  axis=0) if lin_id_parts  else empty64
        cell_ids = np.concatenate(cell_id_parts, axis=0) if cell_id_parts else empty64
        excl_lin  = np.concatenate(excl_lin_parts,  axis=0) if excl_lin_parts  else empty64
        excl_cell = np.concatenate(excl_cell_parts, axis=0) if excl_cell_parts else empty64
        return X_out, T_out, lin_ids, cell_ids, excl_lin, excl_cell
    return X_out, T_out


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
    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx, ll_cell_fptd,
    feat_f, feat_xb_norm, feat_alpha, feat_log_f, feat_log_xb_norm, feat_log_alpha,
    feat_xb_prev_norm, feat_log_xb_prev_norm, feat_xd_prev_norm, feat_log_xd_prev_norm,
    feat_alpha_prev, feat_log_alpha_prev, feat_T_prev, feat_log_T_prev,
    param_a, param_c, param_scale.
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
                    rows.append({
                        "dataset": dataset_name, "lineage_idx": i, "cell_idx": k,
                        "ll_cell_fptd": float("nan"),
                        "feat_f": float("nan"), "feat_xb_norm": float("nan"), "feat_alpha": float("nan"),
                        "feat_log_f": float("nan"), "feat_log_xb_norm": float("nan"), "feat_log_alpha": float("nan"),
                        "feat_xb_prev_norm": float("nan"), "feat_log_xb_prev_norm": float("nan"),
                        "feat_xd_prev_norm": float("nan"), "feat_log_xd_prev_norm": float("nan"),
                        "feat_alpha_prev": float("nan"), "feat_log_alpha_prev": float("nan"),
                        "feat_T_prev": float("nan"), "feat_log_T_prev": float("nan"),
                        "param_a": float("nan"), "param_c": float("nan"), "param_scale": float("nan"),
                    })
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
                    rows.append({
                        "dataset": dataset_name, "lineage_idx": i, "cell_idx": k,
                        "ll_cell_fptd": float("nan"),
                        "feat_f": float("nan"), "feat_xb_norm": float("nan"), "feat_alpha": float("nan"),
                        "feat_log_f": float("nan"), "feat_log_xb_norm": float("nan"), "feat_log_alpha": float("nan"),
                        "feat_xb_prev_norm": float("nan"), "feat_log_xb_prev_norm": float("nan"),
                        "feat_xd_prev_norm": float("nan"), "feat_log_xd_prev_norm": float("nan"),
                        "feat_alpha_prev": float("nan"), "feat_log_alpha_prev": float("nan"),
                        "feat_T_prev": float("nan"), "feat_log_T_prev": float("nan"),
                        "param_a": float("nan"), "param_c": float("nan"), "param_scale": float("nan"),
                    })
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

                rows.append({
                    "dataset": dataset_name, "lineage_idx": i, "cell_idx": k,
                    "ll_cell_fptd": ll_val,
                    "feat_f": float(feat[0]), "feat_xb_norm": float(feat[1]), "feat_alpha": float(feat[2]),
                    "feat_log_f": float(feat[3]), "feat_log_xb_norm": float(feat[4]), "feat_log_alpha": float(feat[5]),
                    "feat_xb_prev_norm": float(feat[6]), "feat_log_xb_prev_norm": float(feat[7]),
                    "feat_xd_prev_norm": float(feat[8]), "feat_log_xd_prev_norm": float(feat[9]),
                    "feat_alpha_prev": float(feat[10]), "feat_log_alpha_prev": float(feat[11]),
                    "feat_T_prev": float(feat[12]), "feat_log_T_prev": float(feat[13]),
                    "param_a": float(a_p.item()), "param_c": float(c_p.item()), "param_scale": float(s_p.item()),
                })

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


# Indices of the 6 reduced features within the 14-feature vector produced by
# extract_cells / compute_per_cell_ll_lognormal.
# 14-feature order: f(0), xb_norm(1), alpha(2), log_f(3), log_xb_norm(4),
#   log_alpha(5), xb_prev_norm(6), log_xb_prev_norm(7), xd_prev_norm(8),
#   log_xd_prev_norm(9), alpha_prev(10), log_alpha_prev(11), T_prev(12), log_T_prev(13)
# The 6 features are grouped semantically: current-cell raw (xb_norm, alpha),
# mother-cell raw (xb_prev_norm), then their log-transforms.  Note that the
# column indices are therefore not in ascending order.
REDUCED_FEAT_INDICES = [1, 2, 6, 4, 5, 7]
REDUCED_FEAT_NAMES = ["xb_norm", "alpha", "xb_prev_norm", "log_xb_norm", "log_alpha", "log_xb_prev_norm"]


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
    feat_indices: "Optional[List[int]]" = None,
    ll_col_name: str = "ll_cell_lognormal",
) -> List[dict]:
    """
    Compute per-cell log-likelihoods using the Log-normal model.

    Parameters
    ----------
    feat_indices : list of int, optional
        Indices into the full 14-feature vector to pass to the model.
        If None (default), all 14 features are used.
    ll_col_name : str
        Key name for the log-likelihood column in the returned dicts.

    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx, <ll_col_name>.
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
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, ll_col_name: float("nan")})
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
                    rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, ll_col_name: float("nan")})
                    continue

                xb_safe      = max(float(xb_lin[k]),      1e-8)
                xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
                alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
                alpha = float(np.clip(alpha, 1e-8, alpha_cap))

                xd_prev_safe = max(float(xd_prev_lin[k]), 1e-8)
                T_prev_safe  = max(float(T_prev_lin[k]),  1e-8)
                alpha_prev = float(np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe)
                alpha_prev = float(np.clip(alpha_prev, 1e-8, alpha_cap))

                feat_full = np.array([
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

                feat = feat_full[feat_indices] if feat_indices is not None else feat_full

                feat_t = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
                Xs = (feat_t - x_mean_t) / x_std_t
                yhat = model(Xs)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                mu_ln_p    = log_params[0, 0]
                sigma_ln_p = torch.exp(log_params[0, 1])
                T_t = torch.tensor([float(T_lin[k])], dtype=torch.float32, device=device)
                ll_val = float(lognormal_logpdf(T_t, mu_ln_p.unsqueeze(0), sigma_ln_p.unsqueeze(0))[0].item())
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, ll_col_name: ll_val})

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
                nn.Linear(head_hidden, 1),
            )

        self.heads = nn.ModuleList([head() for _ in range(out_dim)])
        self.float()  # ensure float32 regardless of global default dtype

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
    model_path_lognormal  = os.path.join(args.outdir, "model_lognormal_full_14features.pt")
    scaler_path_lognormal = os.path.join(args.outdir, "scalers_lognormal_full_14features.npz")
    model_path_lognormal_red  = os.path.join(args.outdir, "model_lognormal_reduced_6features.pt")
    scaler_path_lognormal_red = os.path.join(args.outdir, "scalers_lognormal_reduced_6features.npz")

    gengamma_exists = os.path.exists(model_path)     and os.path.exists(scaler_path)
    gamma_exists    = os.path.exists(model_path_gamma)    and os.path.exists(scaler_path_gamma)
    gaussian_exists = os.path.exists(model_path_gaussian) and os.path.exists(scaler_path_gaussian)
    lognormal_exists = os.path.exists(model_path_lognormal) and os.path.exists(scaler_path_lognormal)
    lognormal_red_exists = os.path.exists(model_path_lognormal_red) and os.path.exists(scaler_path_lognormal_red)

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
    need_training = not (gengamma_exists and gamma_exists and gaussian_exists and lognormal_exists and lognormal_red_exists)

    if need_training:
        X_parts = []
        T_parts = []
        ds_names_loaded   = []   # display name for each loaded dataset (all, including skipped)
        lin_ids_by_ds     = []   # valid-cell lineage indices, one entry per dataset in ds_names_loaded
        cell_ids_by_ds    = []   # valid-cell generation indices, one entry per dataset in ds_names_loaded
        excl_lin_by_ds    = []   # excluded-cell lineage indices, one entry per dataset in ds_names_loaded
        excl_cell_by_ds   = []   # excluded-cell generation indices, one entry per dataset in ds_names_loaded
        xpart_to_ds       = []   # maps X_parts index → ds_names_loaded index
        for path, ds_name in zip(args.datasets, ds_names):
            obs, _gt, _ids = load_observations_and_gt(path)
            obs_n, _U0, _T0 = normalize_dataset(obs)
            X_i, T_i, lin_ids_i, cell_ids_i, excl_lin_i, excl_cell_i = extract_cells(
                obs_n, alpha_cap=args.alpha_cap, return_ids=True)
            loaded_idx = len(ds_names_loaded)
            ds_names_loaded.append(ds_name)
            lin_ids_by_ds.append(lin_ids_i)
            cell_ids_by_ds.append(cell_ids_i)
            excl_lin_by_ds.append(excl_lin_i)
            excl_cell_by_ds.append(excl_cell_i)
            if X_i.shape[0] == 0:
                print(f"[WARN] No valid cells after cleaning for {path}, skipping.")
                continue
            X_parts.append(X_i)
            T_parts.append(T_i)
            xpart_to_ds.append(loaded_idx)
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
        # 2.  Train / validation split (balanced: fixed val count per dataset)
        # ------------------------------------------------------------------
        # Each dataset contributes at most val_frac of its cells, capped so
        # that no dataset dominates the validation set.  The cap is the
        # minimum across datasets of floor(n_ds * val_frac), which keeps the
        # val set balanced regardless of dataset size differences.
        n_val_per_ds_uncapped = [max(1, int(n * args.val_frac)) for n in dataset_cell_counts]
        n_val_target = min(n_val_per_ds_uncapped)
        idx_val_list = []
        idx_tr_list  = []
        cumsum = np.concatenate([[0], np.cumsum(dataset_cell_counts)])
        for ds_i, n_ds in enumerate(dataset_cell_counts):
            ds_idx = np.arange(cumsum[ds_i], cumsum[ds_i + 1])
            ds_perm = rng.permutation(len(ds_idx))
            n_val_ds = n_val_target
            idx_val_list.append(ds_idx[ds_perm[:n_val_ds]])
            idx_tr_list.append(ds_idx[ds_perm[n_val_ds:]])
        idx_val = np.concatenate(idx_val_list)
        idx_tr  = np.concatenate(idx_tr_list)

        # ------------------------------------------------------------------
        # 2b. Save cell split CSV
        # ------------------------------------------------------------------
        split_label = np.empty(N, dtype=object)
        split_label[idx_tr]  = "train"
        split_label[idx_val] = "val"

        cumsum = np.concatenate([[0], np.cumsum(dataset_cell_counts)])
        split_rows = []
        # Valid cells (train / val): dataset_labels indexes into X_parts;
        # xpart_to_ds maps that to the index in ds_names_loaded/lin_ids_by_ds.
        for g in range(N):
            xpart_idx = int(dataset_labels[g])
            ds_idx    = xpart_to_ds[xpart_idx]
            local_idx = g - cumsum[xpart_idx]
            split_rows.append({
                "dataset":     ds_names_loaded[ds_idx],
                "lineage_idx": int(lin_ids_by_ds[ds_idx][local_idx]),
                "cell_idx":    int(cell_ids_by_ds[ds_idx][local_idx]),
                "split":       split_label[g],
            })
        # Excluded cells (all datasets, including those with no valid cells)
        for ds_idx, ds_name in enumerate(ds_names_loaded):
            for lin, cell in zip(excl_lin_by_ds[ds_idx], excl_cell_by_ds[ds_idx]):
                split_rows.append({
                    "dataset":     ds_name,
                    "lineage_idx": int(lin),
                    "cell_idx":    int(cell),
                    "split":       "excluded",
                })
        df_split = pd.DataFrame(split_rows).sort_values(
            ["dataset", "lineage_idx", "cell_idx"]).reset_index(drop=True)
        split_csv_path = os.path.join(args.outdir, "cell_split.csv")
        df_split.to_csv(split_csv_path, index=False)
        print(f"Cell split CSV saved to {split_csv_path} ({len(df_split)} rows)")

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

        # ------------------------------------------------------------------
        # Reduced-feature (6-feature) data for the reduced log-normal network.
        # StandardScaler operates independently on each column, so
        # x_mean[REDUCED_FEAT_INDICES] and x_std[REDUCED_FEAT_INDICES] are
        # exactly the correct per-feature means and stds for those 6 columns.
        # Consequently Xtr[:, REDUCED_FEAT_INDICES] (already column-wise
        # standardised by the full-scaler) equals what a fresh StandardScaler
        # fitted on only those 6 columns would produce.
        # ------------------------------------------------------------------
        x_mean_red = x_mean[REDUCED_FEAT_INDICES]
        x_std_red  = x_std[REDUCED_FEAT_INDICES]

        # Column-slicing preserves the per-column standardisation (see comment above).
        Xtr_red = Xtr[:, REDUCED_FEAT_INDICES]
        Xva_red = Xva[:, REDUCED_FEAT_INDICES]

        lr_model_red = LinearRegression()
        lr_model_red.fit(Xtr_red, Ttr)

        Xtr_red_t = torch.tensor(Xtr_red, dtype=torch.float32, device=device)
        Xva_red_t = torch.tensor(Xva_red, dtype=torch.float32, device=device)

        T_hat_tr_red = torch.tensor(
            lr_model_red.predict(Xtr_red).astype(np.float32),
            dtype=torch.float32, device=device,
        )

        train_ds_red  = TensorDataset(Xtr_red_t, Ttr_t)
        warmup_ds_red = TensorDataset(Xtr_red_t, Ttr_t, T_hat_tr_red)
        val_ds_red    = TensorDataset(Xva_red_t, Tva_t)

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
            train_loader_red = DataLoader(
                train_ds_red, batch_size=args.batch_size, sampler=sampler_tr, drop_last=False
            )
            warmup_loader_red = DataLoader(
                warmup_ds_red, batch_size=args.batch_size, sampler=sampler_tr, drop_last=False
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
            val_loader_red = DataLoader(
                val_ds_red, batch_size=args.batch_size, sampler=sampler_va, drop_last=False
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
            train_loader_red = DataLoader(
                train_ds_red, batch_size=args.batch_size, shuffle=True, drop_last=False
            )
            warmup_loader_red = DataLoader(
                warmup_ds_red, batch_size=args.batch_size, shuffle=True, drop_last=False
            )
            val_loader_red = DataLoader(
                val_ds_red, batch_size=args.batch_size, shuffle=False, drop_last=False
            )

    # ------------------------------------------------------------------
    # Save all normalized datasets to a single CSV (always runs).
    # ------------------------------------------------------------------
    norm_dfs = []
    id_offset = 0
    for i, path in enumerate(args.datasets):
        try:
            obs, _gt, _ids = load_observations_and_gt(path)
            obs_n, _U0, _T0 = normalize_dataset(obs)
            L, Gmax, _ = obs_n.shape
            rows = []
            for l_idx in range(L):
                for g_idx in range(Gmax):
                    if not np.isfinite(obs_n[l_idx, g_idx, 3]):  # NaN-padded slot
                        continue
                    rows.append({
                        "time":    g_idx + 1,
                        "Id":      l_idx + id_offset,
                        "l0.0D":   obs_n[l_idx, g_idx, 1],
                        "l1.0D":   obs_n[l_idx, g_idx, 2],
                        "D":       obs_n[l_idx, g_idx, 3],
                        "f":       obs_n[l_idx, g_idx, 0],
                        "dataset": ds_names[i],
                    })
            id_offset += L
            if rows:
                norm_dfs.append(pd.DataFrame(rows))
        except Exception as e:
            print(f"[WARN] Skipping dataset {ds_names[i]} ({path}) for normalization CSV: {e}")
            continue
    if norm_dfs:
        combined_norm = pd.concat(norm_dfs, ignore_index=True)
        out_csv = os.path.join(args.outdir, "all_normalized.csv")
        combined_norm.to_csv(out_csv, index=False)
        print(f"Saved combined normalized data to {out_csv} ({len(combined_norm)} rows).")
        print("[INFO] Per-dataset row counts in all_normalized.csv:")
        for ds_name, count in combined_norm.groupby("dataset", sort=False).size().items():
            print(f"  {ds_name}: {count} rows")

    # ------------------------------------------------------------------
    # Helper: run one training loop and return (best_model, history)
    # ------------------------------------------------------------------
    def _train_loop(
        net, y_mean_t, y_scale_t, nll_fn, optimizer=None,
        dist_label=None, param_extractor=None, log_param_names=None,
        loader_train=None, loader_val=None,
    ):
        """Generic training loop; nll_fn(tb, log_params) -> per-sample NLL tensor.

        Parameters
        ----------
        loader_train : DataLoader, optional
            Training data loader.  Defaults to the outer-scope ``train_loader``.
        loader_val : DataLoader, optional
            Validation data loader.  Defaults to the outer-scope ``val_loader``.
        """
        _loader_train = loader_train if loader_train is not None else train_loader
        _loader_val   = loader_val   if loader_val   is not None else val_loader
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
            for batch_idx, (xb, tb) in enumerate(_loader_train):
                optimizer.zero_grad()
                yhat = net(xb)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                per_sample_nll = nll_fn(tb, log_params)
                if (
                    torch.isnan(per_sample_nll).any()
                    or torch.isnan(log_params).any()
                    or torch.isnan(yhat).any()
                ):
                    if dist_label is not None and param_extractor is not None:
                        _dp = param_extractor(log_params)
                        _diag, _jf = _check_nan_debug(
                            yhat, log_params, _dp,
                            log_param_names or [], tb, per_sample_nll,
                            epoch, batch_idx, dist_label, args.outdir,
                            stage="train",
                        )
                        print(
                            f"[NaN DEBUG] epoch={epoch} batch={batch_idx} "
                            f"dist={dist_label} diagnosis={_diag} "
                            f"— skipping batch. Details: {_jf}"
                        )
                    continue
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
                for val_batch_idx, (xb, tb) in enumerate(_loader_val):
                    yhat = net(xb)
                    log_params = yhat * y_scale_t + y_mean_t
                    log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                    per_sample_nll_v = nll_fn(tb, log_params)
                    if (
                        torch.isnan(per_sample_nll_v).any()
                        or torch.isnan(log_params).any()
                        or torch.isnan(yhat).any()
                    ):
                        if dist_label is not None and param_extractor is not None:
                            _dp_v = param_extractor(log_params)
                            _diag_v, _jf_v = _check_nan_debug(
                                yhat, log_params, _dp_v,
                                log_param_names or [], tb, per_sample_nll_v,
                                epoch, val_batch_idx, dist_label, args.outdir,
                                stage="val",
                            )
                            print(
                                f"[NaN DEBUG] epoch={epoch} batch={val_batch_idx} "
                                f"dist={dist_label} stage=val diagnosis={_diag_v} "
                                f"— skipping batch. Details: {_jf_v}"
                            )
                        continue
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
                    print(f"\nEarly stopping at epoch {epoch} (patience={args.patience}).")
                    break

            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"\r[Stage 2 - NLL] Epoch {epoch}/{args.epochs}: "
                f"train_nll={train_nll:.6g}, val_nll={val_nll:.6g}, "
                f"best_val_nll={best_val:.6g}, lr={current_lr:.3e}, "
                f"patience={patience_wait}/{args.patience}",
                end="", flush=True,
            )

        print()  # newline after the overwriting epoch line
        if best_state is not None:
            net.load_state_dict(best_state)
        return net, train_hist, val_hist, best_val

    # ------------------------------------------------------------------
    # Helper: save training curve
    # ------------------------------------------------------------------
    def _save_curve(train_hist, val_hist, csv_path, png_path, title, ylabel="NLL",
                    best_epoch=None):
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
        # Mark the saved (best-val) epoch if it differs from the last epoch
        if best_epoch is not None and best_epoch != len(train_hist):
            ax.axvline(best_epoch, color="red", linestyle="--", linewidth=1.2,
                       label=f"saved (epoch {best_epoch})")
            if val_hist and best_epoch <= len(val_hist):
                ax.scatter([best_epoch], [val_hist[best_epoch - 1]],
                           color="red", zorder=5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        print(f"Training curve plot saved to {png_path}")

    # ------------------------------------------------------------------
    # Helper: NaN debug writer
    # ------------------------------------------------------------------
    def _check_nan_debug(
        yhat, log_params, dist_params, param_names, tb, per_sample_nll,
        epoch, batch_idx, dist_label, outdir, stage="train"
    ):
        """Write a JSON debug file (and append a row to nan_debug_summary.csv)
        when NaN/Inf is detected in training.  Wrapped in try/except so a
        write failure never crashes training.

        Parameters
        ----------
        yhat         : raw network output tensor (before de-normalisation)
        log_params   : de-normalised log-param tensor (after clamp)
        dist_params  : dict of {param_name: tensor} — exponentiated params
        param_names  : list of column names for log_params columns
        tb           : target observation tensor
        per_sample_nll : per-sample NLL tensor (already computed)
        epoch, batch_idx : current epoch / batch index
        dist_label   : string label e.g. "gengamma"
        outdir       : directory to write files into
        stage        : "train" or "val"

        Returns
        -------
        (diagnosis, json_filename)
        """
        try:
            def _to_jv(v):
                """Convert float NaN/Inf to None for JSON serialisation."""
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    return None
                return v

            def _safe_stats(t):
                """Stats over finite elements; NaN/Inf → None."""
                tc = t.detach().cpu().float()
                n_nan = int(torch.isnan(tc).sum())
                n_inf = int(torch.isinf(tc).sum())
                n_nonpositive = int((tc <= 0).sum())
                finite = tc[torch.isfinite(tc)]
                if finite.numel() > 0:
                    return {
                        "min": _to_jv(float(finite.min())),
                        "max": _to_jv(float(finite.max())),
                        "mean": _to_jv(float(finite.mean())),
                        "n_nan": n_nan,
                        "n_inf": n_inf,
                        "n_nonpositive": n_nonpositive,
                    }
                return {"min": None, "max": None, "mean": None,
                        "n_nan": n_nan, "n_inf": n_inf,
                        "n_nonpositive": n_nonpositive}

            yhat_c = yhat.detach().cpu().float()
            yhat_has_nan = bool(torch.isnan(yhat_c).any())
            yhat_has_inf = bool(torch.isinf(yhat_c).any())

            lp_c = log_params.detach().cpu().float()
            lp_has_nan = bool(torch.isnan(lp_c).any())
            lp_has_inf = bool(torch.isinf(lp_c).any())

            nll_c = per_sample_nll.detach().cpu().float()
            n_nan_nll = int(torch.isnan(nll_c).sum())
            n_inf_nll = int(torch.isinf(nll_c).sum())
            n_finite_nll = int(torch.isfinite(nll_c).sum())
            n_total_nll = nll_c.numel()

            # --- determine diagnosis ---
            if yhat_has_nan or yhat_has_inf:
                diagnosis = "network_output_nan"
            elif lp_has_nan or lp_has_inf:
                diagnosis = "log_params_nan"
            else:
                any_param_invalid = False
                for _ptensor in dist_params.values():
                    pc = _ptensor.detach().cpu().float()
                    if (torch.isnan(pc).any() or torch.isinf(pc).any()
                            or (pc <= 0).any()):
                        any_param_invalid = True
                        break
                if any_param_invalid:
                    diagnosis = "dist_param_invalid"
                elif n_nan_nll > 0:
                    diagnosis = "nll_nan"
                else:
                    diagnosis = "ok_but_called"

            # --- per-column log_params stats ---
            lp_col_stats = []
            for col_i, col_name in enumerate(param_names):
                if col_i < lp_c.shape[1]:
                    col = lp_c[:, col_i]
                    finite_col = col[torch.isfinite(col)]
                    lp_col_stats.append({
                        "col": col_i,
                        "name": col_name,
                        "min": _to_jv(float(finite_col.min())) if finite_col.numel() > 0 else None,
                        "max": _to_jv(float(finite_col.max())) if finite_col.numel() > 0 else None,
                        "mean": _to_jv(float(finite_col.mean())) if finite_col.numel() > 0 else None,
                        "n_nan": int(torch.isnan(col).sum()),
                        "n_inf": int(torch.isinf(col).sum()),
                    })

            # --- yhat stats (no NaN/Inf counts per spec) ---
            yhat_finite = yhat_c[torch.isfinite(yhat_c)]
            yhat_stats = {
                "min": _to_jv(float(yhat_finite.min())) if yhat_finite.numel() > 0 else None,
                "max": _to_jv(float(yhat_finite.max())) if yhat_finite.numel() > 0 else None,
                "mean": _to_jv(float(yhat_finite.mean())) if yhat_finite.numel() > 0 else None,
                "std": _to_jv(float(yhat_finite.std())) if yhat_finite.numel() > 1 else None,
            }

            # --- tb stats ---
            tb_c = tb.detach().cpu().float()
            tb_finite = tb_c[torch.isfinite(tb_c)]
            tb_stats = {
                "min": _to_jv(float(tb_finite.min())) if tb_finite.numel() > 0 else None,
                "max": _to_jv(float(tb_finite.max())) if tb_finite.numel() > 0 else None,
                "mean": _to_jv(float(tb_finite.mean())) if tb_finite.numel() > 0 else None,
                "n_nan": int(torch.isnan(tb_c).sum()),
                "n_nonpositive": int((tb_c <= 0).sum()),
            }

            # --- NLL stats ---
            nll_finite = nll_c[torch.isfinite(nll_c)]
            nll_stats = {
                "min": _to_jv(float(nll_finite.min())) if nll_finite.numel() > 0 else None,
                "max": _to_jv(float(nll_finite.max())) if nll_finite.numel() > 0 else None,
                "mean": _to_jv(float(nll_finite.mean())) if nll_finite.numel() > 0 else None,
                "n_nan": n_nan_nll,
                "n_inf": n_inf_nll,
                "n_finite": n_finite_nll,
                "frac_nan": n_nan_nll / max(1, n_total_nll),
            }

            record = {
                "epoch": epoch,
                "batch_idx": batch_idx,
                "dist": dist_label,
                "n_samples": int(yhat_c.shape[0]),
                "stage": stage,
                "yhat_has_nan": yhat_has_nan,
                "yhat_has_inf": yhat_has_inf,
                "yhat_stats": yhat_stats,
                "log_params_has_nan": lp_has_nan,
                "log_params_has_inf": lp_has_inf,
                "log_params_stats_per_col": lp_col_stats,
                "dist_params_stats": {
                    pname: _safe_stats(ptensor)
                    for pname, ptensor in dist_params.items()
                },
                "tb_stats": tb_stats,
                "nll_stats": nll_stats,
                "diagnosis": diagnosis,
            }

            json_fname = (
                f"nan_debug_{dist_label}_epoch{epoch:03d}_batch{batch_idx:03d}.json"
            )
            json_path = os.path.join(outdir, json_fname)
            tmp_path = json_path + ".tmp"
            with open(tmp_path, "w") as _jf:
                json.dump(record, _jf, indent=2)
            os.replace(tmp_path, json_path)

            # --- rolling CSV summary ---
            csv_path = os.path.join(outdir, "nan_debug_summary.csv")
            any_dist_param_nan = any(
                bool(torch.isnan(v.detach().cpu().float()).any())
                or bool(torch.isinf(v.detach().cpu().float()).any())
                for v in dist_params.values()
            )
            any_dist_param_nonpositive = any(
                bool((v.detach().cpu().float() <= 0).any())
                for v in dist_params.values()
            )
            csv_row = {
                "epoch": epoch,
                "batch_idx": batch_idx,
                "dist": dist_label,
                "stage": stage,
                "n_samples": int(yhat_c.shape[0]),
                "yhat_has_nan": yhat_has_nan,
                "yhat_has_inf": yhat_has_inf,
                "log_params_has_nan": lp_has_nan,
                "any_dist_param_nan": any_dist_param_nan,
                "any_dist_param_nonpositive": any_dist_param_nonpositive,
                "n_nll_nan": n_nan_nll,
                "frac_nll_nan": n_nan_nll / max(1, n_total_nll),
                "diagnosis": diagnosis,
            }
            with open(csv_path, "a", newline="") as _cf:
                _writer = csv.DictWriter(_cf, fieldnames=list(csv_row.keys()))
                if _cf.tell() == 0:  # file is empty (just created)
                    _writer.writeheader()
                _writer.writerow(csv_row)

            return diagnosis, json_fname

        except Exception as _exc:
            print(f"[NaN DEBUG] Warning: debug write failed: {_exc}")
            return "ok_but_called", ""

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
            for batch_idx_wu, (xb, _tb, T_hat) in enumerate(loader):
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
                if torch.isnan(loss):
                    try:
                        wu_record = {
                            "epoch": epoch,
                            "batch_idx": batch_idx_wu,
                            "dist": dist_type,
                            "stage": "warmup",
                            "yhat_has_nan": bool(torch.isnan(output).any()),
                            "yhat_has_inf": bool(torch.isinf(output).any()),
                            "output_denorm_has_nan": bool(torch.isnan(output_denorm).any()),
                            "mu_pred_has_nan": bool(torch.isnan(mu_pred).any()),
                            "sigma_pred_has_nan": bool(torch.isnan(sigma_pred).any()),
                            "T_hat_has_nan": bool(torch.isnan(T_hat).any()),
                        }
                        _wu_fname = (
                            f"nan_debug_warmup_epoch{epoch:03d}"
                            f"_batch{batch_idx_wu:03d}.json"
                        )
                        _wu_path = os.path.join(args.outdir, _wu_fname)
                        _wu_tmp = _wu_path + ".tmp"
                        with open(_wu_tmp, "w") as _wf:
                            json.dump(wu_record, _wf, indent=2)
                        os.replace(_wu_tmp, _wu_path)
                    except Exception as _wu_exc:
                        print(f"[NaN DEBUG] warmup debug write failed: {_wu_exc}")
                    print(
                        f"[NaN DEBUG] warmup epoch={epoch} batch={batch_idx_wu} "
                        f"dist={dist_type} — NaN in loss, skipping batch."
                    )
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(1, n_batches)
            warmup_hist.append(avg_loss)
            print(f"\r[Stage 1 - Warmup] Epoch {epoch}/{n_epochs}: loss={avg_loss:.6g}",
                  end="", flush=True)

        print()  # newline after the overwriting epoch line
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

        def _gg_param_extractor(lp):
            return {
                "a": torch.exp(lp[:, 0]),
                "c": torch.exp(lp[:, 1]),
                "scale": torch.exp(lp[:, 2]),
            }
        _gg_log_param_names = ["log_a", "log_c", "log_scale"]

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
            model_gg, y_mean_t3, y_scale_t3, _gg_nll, optimizer=optimizer_gg,
            dist_label="gengamma", param_extractor=_gg_param_extractor,
            log_param_names=_gg_log_param_names,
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

        _best_epoch_gg = int(np.argmin(val_hist_gg)) + 1 if val_hist_gg else None
        _save_curve(
            train_hist_gg, val_hist_gg,
            os.path.join(args.outdir, "training_curve.csv"),
            os.path.join(args.outdir, "training_curve.png"),
            "Training curve — gengamma NLL on real data",
            best_epoch=_best_epoch_gg,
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
    # 4a (cont.)  Early exit when only the gengamma model is requested
    # ==================================================================
    if getattr(args, "gengamma_only", False):
        print("\n[gengamma_only] Skipping gamma / gaussian / lognormal training.")
        cell_ll_rows_gg = []
        for i, path in enumerate(args.datasets):
            ds_display = ds_names[i]
            try:
                obs, _gt, _ids = load_observations_and_gt(path)
                obs_n, _U0, _T0 = normalize_dataset(obs)
                cell_ll_rows_gg.extend(compute_per_cell_ll(
                    obs_n, ds_display, model_gg,
                    x_mean_t_gg, x_std_t_gg, y_mean_t_gg, y_scale_t_gg,
                    device, alpha_cap=args.alpha_cap,
                ))
            except Exception as e:
                print(f"[WARN] Skipping dataset {ds_display} ({path}) for per-cell LL: {e}")
                continue
        cell_ll_csv = os.path.join(args.outdir, "cell_ll_fptd.csv")
        pd.DataFrame(cell_ll_rows_gg).to_csv(cell_ll_csv, index=False)
        print(f"Per-cell LL CSV saved to {cell_ll_csv} ({len(cell_ll_rows_gg)} rows)")
        return best_val_nll_gg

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

        def _gamma_param_extractor(lp):
            return {
                "k": torch.exp(lp[:, 0]),
                "theta": torch.exp(lp[:, 1]),
            }
        _gamma_log_param_names = ["log_k", "log_theta"]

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
            model_gamma, y_mean_t2, y_scale_t2, _gamma_nll, optimizer=optimizer_gamma,
            dist_label="gamma", param_extractor=_gamma_param_extractor,
            log_param_names=_gamma_log_param_names,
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

        def _gaussian_param_extractor(lp):
            return {
                "mu": lp[:, 0],
                "log_sigma": lp[:, 1],
                "sigma": torch.exp(lp[:, 1]),
            }
        _gaussian_log_param_names = ["mu", "log_sigma"]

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
            model_gaussian, y_mean_t2, y_scale_t2, _gaussian_nll, optimizer=optimizer_gaussian,
            dist_label="gaussian", param_extractor=_gaussian_param_extractor,
            log_param_names=_gaussian_log_param_names,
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
    # 4d.  Log-normal model — Full 14-feature network
    # ==================================================================
    def _lognormal_nll(tb, lp):
        mu_ln_p    = lp[:, 0]
        sigma_ln_p = torch.exp(lp[:, 1])
        return -lognormal_logpdf(tb, mu_ln_p, sigma_ln_p)

    def _lognormal_param_extractor(lp):
        return {
            "mu_ln": lp[:, 0],
            "log_sigma_ln": lp[:, 1],
            "sigma_ln": torch.exp(lp[:, 1]),
        }
    _lognormal_log_param_names = ["mu_ln", "log_sigma_ln"]

    if lognormal_exists:
        print(f"Full 14-feature log-normal model checkpoint found at {model_path_lognormal}; skipping training.")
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
        final_train_nll_ln = None
        final_val_nll_ln   = None
    else:
        y_mean_t2  = torch.tensor(y_mean2, dtype=torch.float32, device=device)
        y_scale_t2 = torch.tensor(y_scale2, dtype=torch.float32, device=device)

        print("[Full 14-feature log-normal network]")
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
        print("[Stage 2 - NLL] Training full 14-feature lognormal model ...")
        model_lognormal, train_hist_ln, val_hist_ln, best_val_ln = _train_loop(
            model_lognormal, y_mean_t2, y_scale_t2, _lognormal_nll, optimizer=optimizer_lognormal,
            dist_label="lognormal", param_extractor=_lognormal_param_extractor,
            log_param_names=_lognormal_log_param_names,
        )
        final_train_nll_ln = train_hist_ln[-1] if train_hist_ln else None
        final_val_nll_ln   = val_hist_ln[-1]   if val_hist_ln   else None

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
        print(f"Full 14-feature log-normal model saved to {model_path_lognormal}")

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
        print(f"Full 14-feature log-normal scalers saved to {scaler_path_lognormal}")

        _save_curve(
            train_hist_ln, val_hist_ln,
            os.path.join(args.outdir, "training_curve_lognormal.csv"),
            os.path.join(args.outdir, "training_curve_lognormal.png"),
            "Training curve — Log-normal NLL on real data (full 14 features)",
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

    # ==================================================================
    # 4e.  Log-normal model — Reduced 6-feature network
    #      Features: xb_norm, alpha, xb_prev_norm, log_xb_norm, log_alpha, log_xb_prev_norm
    # ==================================================================
    if lognormal_red_exists:
        print(f"Reduced 6-feature log-normal model checkpoint found at {model_path_lognormal_red}; skipping training.")
        ckpt_ln_red = torch.load(model_path_lognormal_red, map_location=device)
        model_lognormal_red = MLP(
            in_dim=ckpt_ln_red.get("in_dim", 6),
            hidden_sizes=ckpt_ln_red.get("hidden_sizes", tuple(args.hidden)),
            head_hidden=ckpt_ln_red.get("head_hidden", 32),
            dropout=ckpt_ln_red.get("dropout", float(args.dropout)),
            out_dim=ckpt_ln_red.get("out_dim", 2),
        ).to(device)
        model_lognormal_red.load_state_dict(ckpt_ln_red["state_dict"])
        model_lognormal_red.eval()
        scalers_ln_red  = np.load(scaler_path_lognormal_red)
        x_mean_ln_red   = scalers_ln_red["x_mean"].astype(np.float32)
        x_std_ln_red    = scalers_ln_red["x_scale"].astype(np.float32)
        y_mean_ln_red   = scalers_ln_red["y_mean"].astype(np.float32)
        y_scale_ln_red  = scalers_ln_red["y_scale"].astype(np.float32)
        final_train_nll_ln_red = None
        final_val_nll_ln_red   = None
    else:
        y_mean_t2_red  = torch.tensor(y_mean2, dtype=torch.float32, device=device)
        y_scale_t2_red = torch.tensor(y_scale2, dtype=torch.float32, device=device)

        print("[Reduced 6-feature log-normal network]")
        model_lognormal_red = MLP(
            in_dim=6,
            hidden_sizes=tuple(args.hidden),
            head_hidden=head_hidden,
            dropout=args.dropout,
            out_dim=2,
        ).to(device)
        optimizer_lognormal_red = torch.optim.Adam(model_lognormal_red.parameters(), lr=args.lr)
        if not args.no_warmup and args.warmup_epochs > 0:
            print(f"[Stage 1 - Warmup] MSE warm-up for {args.warmup_epochs} epochs (lognormal-reduced) ...")
            warmup_hist_ln_red = _warmup_loop(
                model_lognormal_red, optimizer_lognormal_red, warmup_loader_red,
                n_epochs=args.warmup_epochs, dist_type="lognormal",
                y_mean=y_mean_t2_red, y_scale=y_scale_t2_red, device=device,
            )
            _save_curve(
                warmup_hist_ln_red, [],
                os.path.join(args.outdir, "warmup_curve_lognormal_reduced.csv"),
                os.path.join(args.outdir, "warmup_curve_lognormal_reduced.png"),
                "Warm-up MSE curve — Log-normal (reduced 6 features)",
                ylabel="MSE Loss",
            )
            print("Stage 1 complete. Proceeding to Stage 2 (NLL training)...")
        print("[Stage 2 - NLL] Training reduced 6-feature lognormal model ...")
        model_lognormal_red, train_hist_ln_red, val_hist_ln_red, best_val_ln_red = _train_loop(
            model_lognormal_red, y_mean_t2_red, y_scale_t2_red, _lognormal_nll,
            optimizer=optimizer_lognormal_red,
            dist_label="lognormal_reduced", param_extractor=_lognormal_param_extractor,
            log_param_names=_lognormal_log_param_names,
            loader_train=train_loader_red, loader_val=val_loader_red,
        )
        final_train_nll_ln_red = train_hist_ln_red[-1] if train_hist_ln_red else None
        final_val_nll_ln_red   = val_hist_ln_red[-1]   if val_hist_ln_red   else None

        torch.save(
            {
                "state_dict": model_lognormal_red.state_dict(),
                "in_dim": 6,
                "hidden_sizes": tuple(args.hidden),
                "dropout": float(args.dropout),
                "head_hidden": head_hidden,
                "out_dim": 2,
                "feat_indices": REDUCED_FEAT_INDICES,
                "feat_names": REDUCED_FEAT_NAMES,
            },
            model_path_lognormal_red,
        )
        print(f"Reduced 6-feature log-normal model saved to {model_path_lognormal_red}")

        np.savez(
            scaler_path_lognormal_red,
            x_mean=x_mean_red,
            x_scale=x_std_red,
            y_mean=y_mean2,
            y_scale=y_scale2,
            feature_names=np.array(REDUCED_FEAT_NAMES, dtype=object),
            target_names=np.array(["mu_ln", "log_sigma_ln"], dtype=object),
        )
        print(f"Reduced 6-feature log-normal scalers saved to {scaler_path_lognormal_red}")

        _save_curve(
            train_hist_ln_red, val_hist_ln_red,
            os.path.join(args.outdir, "training_curve_lognormal_reduced.csv"),
            os.path.join(args.outdir, "training_curve_lognormal_reduced.png"),
            "Training curve — Log-normal NLL on real data (reduced 6 features)",
        )

        x_mean_ln_red  = x_mean_red
        x_std_ln_red   = x_std_red
        y_mean_ln_red  = y_mean2
        y_scale_ln_red = y_scale2
        model_lognormal_red.eval()

    x_mean_t_ln_red  = torch.tensor(x_mean_ln_red,  dtype=torch.float32, device=device)
    x_std_t_ln_red   = torch.tensor(x_std_ln_red,   dtype=torch.float32, device=device)
    y_mean_t_ln_red  = torch.tensor(y_mean_ln_red,  dtype=torch.float32, device=device)
    y_scale_t_ln_red = torch.tensor(y_scale_ln_red, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # 5.  Per-cell log-likelihood CSVs (all models, full dataset)
    # ------------------------------------------------------------------
    cell_ll_rows_gg     = []
    cell_ll_rows_g      = []
    cell_ll_rows_gs     = []
    cell_ll_rows_ln     = []
    cell_ll_rows_ln_red = []

    for i, path in enumerate(args.datasets):
        ds_display = ds_names[i]
        try:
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
            cell_ll_rows_ln_red.extend(compute_per_cell_ll_lognormal(
                obs_n, ds_display, model_lognormal_red,
                x_mean_t_ln_red, x_std_t_ln_red, y_mean_t_ln_red, y_scale_t_ln_red,
                device, alpha_cap=args.alpha_cap,
                feat_indices=REDUCED_FEAT_INDICES,
                ll_col_name="ll_cell_lognormal_reduced",
            ))
        except Exception as e:
            print(f"[WARN] Skipping dataset {ds_display} ({path}) for per-cell LL: {e}")
            continue

    # Save individual gengamma CSV (backward compatibility)
    cell_ll_csv = os.path.join(args.outdir, "cell_ll_fptd.csv")
    pd.DataFrame(cell_ll_rows_gg).to_csv(cell_ll_csv, index=False)
    print(f"Per-cell LL CSV saved to {cell_ll_csv} ({len(cell_ll_rows_gg)} rows)")

    # Save combined CSV
    df_gg     = pd.DataFrame(cell_ll_rows_gg)
    df_g      = pd.DataFrame(cell_ll_rows_g)
    df_gs     = pd.DataFrame(cell_ll_rows_gs)
    df_ln     = pd.DataFrame(cell_ll_rows_ln)
    df_ln_red = pd.DataFrame(cell_ll_rows_ln_red)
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
    ).merge(
        df_ln_red[["dataset", "lineage_idx", "cell_idx", "ll_cell_lognormal_reduced"]],
        on=["dataset", "lineage_idx", "cell_idx"],
        how="left",
    )
    combined_csv = os.path.join(args.outdir, "cell_ll_combined.csv")
    df_combined.to_csv(combined_csv, index=False)
    print(f"Combined per-cell LL CSV saved to {combined_csv} ({len(df_combined)} rows)")

    # ------------------------------------------------------------------
    # 6.  Performance comparison summary
    # ------------------------------------------------------------------
    mean_ll_ln     = df_ln["ll_cell_lognormal"].dropna().mean()
    mean_ll_ln_red = df_ln_red["ll_cell_lognormal_reduced"].dropna().mean()

    print("\n" + "=" * 60)
    print("Log-normal network comparison summary")
    print("=" * 60)
    print(f"{'Network':<35} {'Features':>8}  {'Mean cell LL':>14}")
    print("-" * 60)
    print(f"{'Full 14-feature log-normal':<35} {'14':>8}  {mean_ll_ln:>14.6f}")
    print(f"{'Reduced 6-feature log-normal':<35} {'6':>8}  {mean_ll_ln_red:>14.6f}")
    if final_train_nll_ln is not None and final_val_nll_ln is not None:
        print(f"\nFull   — final train NLL: {final_train_nll_ln:.6f}  |  final val NLL: {final_val_nll_ln:.6f}")
    if final_train_nll_ln_red is not None and final_val_nll_ln_red is not None:
        print(f"Reduced — final train NLL: {final_train_nll_ln_red:.6f}  |  final val NLL: {final_val_nll_ln_red:.6f}")
    print("Reduced features:", REDUCED_FEAT_NAMES)
    print("=" * 60 + "\n")

    return best_val_nll_gg


# ---------------------------------------------------------------------------
# Lasso surrogate helpers
# ---------------------------------------------------------------------------

def _compute_lasso_per_cell_ll(
    obs_n,           # (L, Gmax, 4) normalised observation array
    dataset_name,    # str
    col_indices,     # list of 7 int — indices into the 14-feature vector
    x_mean,          # (14,) array — network scaler mean
    x_scale,         # (14,) array — network scaler scale
    coef_mu,         # (7,) array — coefficients for mu_ln
    intercept_mu,    # float
    coef_sigma,      # (7,) array — coefficients for log_sigma_ln
    intercept_sigma, # float
    alpha_cap,       # float
    col_name,        # str — name for the LL column in the output dict
) -> List[dict]:
    """Compute per-cell log-likelihoods using a linear (OLS or Lasso) surrogate model.

    Mirrors the loop structure of ``compute_per_cell_ll_lognormal`` but applies
    a pure linear predictor instead of the MLP network.  Gen-0 cells and invalid
    cells receive ``float("nan")`` for the LL column.

    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx, <col_name>.
    """
    _log_2pi = math.log(2.0 * math.pi)
    eps = 1e-12
    L, Gmax, _ = obs_n.shape
    rows: List[dict] = []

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
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, col_name: float("nan")})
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
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, col_name: float("nan")})
                continue

            xb_safe      = max(float(xb_lin[k]),      1e-8)
            xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
            alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
            alpha = float(np.clip(alpha, 1e-8, alpha_cap))

            xd_prev_safe = max(float(xd_prev_lin[k]), 1e-8)
            T_prev_safe  = max(float(T_prev_lin[k]),  1e-8)
            alpha_prev = float(np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe)
            alpha_prev = float(np.clip(alpha_prev, 1e-8, alpha_cap))

            x_feat_raw = np.array([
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
            ], dtype=np.float64)

            x_feat_scaled = (x_feat_raw - x_mean) / x_scale
            X_sub_cell = x_feat_scaled[col_indices]

            mu_pred        = float(X_sub_cell @ coef_mu    + intercept_mu)
            log_sigma_pred = float(X_sub_cell @ coef_sigma + intercept_sigma)

            T_val  = float(T_lin[k])
            log_T  = math.log(max(T_val, eps))
            sigma  = max(math.exp(log_sigma_pred), eps)
            ll_val = (
                -log_T
                - 0.5 * _log_2pi
                - math.log(sigma)
                - 0.5 * ((log_T - mu_pred) / sigma) ** 2
            )
            rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, col_name: ll_val})

    return rows


def _compute_gengamma_ols_per_cell_ll(
    obs_n,               # (L, Gmax, 4) normalised observation array
    dataset_name,        # str
    col_indices,         # list of 7 int — indices into the 14-feature vector
    x_mean,              # (14,) array — network scaler mean
    x_scale,             # (14,) array — network scaler scale
    coef_log_a,          # (7,) array — OLS coefficients for log_a
    intercept_log_a,     # float
    coef_log_c,          # (7,) array — OLS coefficients for log_c
    intercept_log_c,     # float
    coef_log_scale,      # (7,) array — OLS coefficients for log_scale
    intercept_log_scale, # float
    alpha_cap,           # float
) -> List[dict]:
    """Compute per-cell log-likelihoods using a gengamma OLS surrogate model.

    Mirrors ``_compute_lasso_per_cell_ll`` but predicts the three generalised-gamma
    parameters (``log_a``, ``log_c``, ``log_scale``) via OLS.  Gen-0 cells and
    invalid cells receive ``float("nan")`` for the LL column.

    Returns a list of dicts with keys: dataset, lineage_idx, cell_idx,
    ll_cell_gengamma_ols.
    """
    eps = 1e-12
    col_name = "ll_cell_gengamma_ols"
    L, Gmax, _ = obs_n.shape
    rows: List[dict] = []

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
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, col_name: float("nan")})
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
                rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, col_name: float("nan")})
                continue

            xb_safe      = max(float(xb_lin[k]),      1e-8)
            xb_prev_safe = max(float(xb_prev_lin[k]), 1e-8)
            alpha = float(np.log(float(xd_lin[k]) / xb_safe) / float(T_lin[k]))
            alpha = float(np.clip(alpha, 1e-8, alpha_cap))

            xd_prev_safe = max(float(xd_prev_lin[k]), 1e-8)
            T_prev_safe  = max(float(T_prev_lin[k]),  1e-8)
            alpha_prev = float(np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe)
            alpha_prev = float(np.clip(alpha_prev, 1e-8, alpha_cap))

            x_feat_raw = np.array([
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
            ], dtype=np.float64)

            x_feat_scaled = (x_feat_raw - x_mean) / x_scale
            X_sub_cell = x_feat_scaled[col_indices]

            log_a_pred     = float(X_sub_cell @ coef_log_a     + intercept_log_a)
            log_c_pred     = float(X_sub_cell @ coef_log_c     + intercept_log_c)
            log_scale_pred = float(X_sub_cell @ coef_log_scale + intercept_log_scale)

            a_val     = max(math.exp(log_a_pred),     eps)
            c_val     = max(math.exp(log_c_pred),     eps)
            scale_val = max(math.exp(log_scale_pred), eps)
            T_val     = max(float(T_lin[k]),          eps)

            x_over_s     = min(max(T_val / scale_val, eps), 1e12)
            log_x_over_s = math.log(x_over_s)
            pow_term     = min(max(x_over_s ** c_val, 0.0), 1e12)
            ll_val = (
                math.log(c_val)
                - math.log(scale_val)
                - float(_gammaln(a_val))
                + (a_val * c_val - 1.0) * log_x_over_s
                - pow_term
            )
            rows.append({"dataset": dataset_name, "lineage_idx": i, "cell_idx": k, col_name: ll_val})

    return rows


# ---------------------------------------------------------------------------
# Lasso surrogate for the log-normal network
# ---------------------------------------------------------------------------

def fit_lasso_surrogate(args):
    """Fit Lasso surrogates via α-sweep, using OLS best feature selection as a starting point.

    Loads the OLS results from ``<args.outdir>/lognormal_ols_surrogate.json``,
    reconstructs the 7-column feature matrix selected by OLS, and performs two
    independent Lasso α-sweep searches:

    * **Search 1** — sweep Lasso on ``log_sigma_ln`` while keeping ``mu_ln``
      frozen to the OLS prediction.
    * **Search 2** — sweep Lasso on ``mu_ln`` while keeping ``log_sigma_ln``
      frozen to the OLS prediction.

    For each search, a plot of mean log-likelihood vs. α is saved to
    ``args.outdir`` and a combined JSON summary is written to
    ``<args.outdir>/lognormal_lasso_alpha_sweep.json``.

    Parameters
    ----------
    args : argparse.Namespace
        Must supply ``args.outdir``, ``args.datasets``, and
        ``args.alpha_cap``.  The ``args.batch_size`` attribute is used for
        memory-efficient inference; if absent it defaults to 512.
        ``args.trim_keep_frac`` controls which cells are kept (default 1.0).
    """
    from sklearn.linear_model import Lasso
    from sklearn.model_selection import KFold

    # ------------------------------------------------------------------
    # 0.  Check that the OLS JSON exists (must run --ols first)
    # ------------------------------------------------------------------
    ols_json_path = os.path.join(args.outdir, "lognormal_ols_surrogate.json")
    if not os.path.exists(ols_json_path):
        raise FileNotFoundError(
            f"OLS surrogate results not found: {ols_json_path}\n"
            "Please run with --ols first (which calls fit_ols_surrogate) to "
            "generate the OLS results before running fit_lasso_surrogate."
        )

    model_path  = os.path.join(args.outdir, "model_lognormal_full_14features.pt")
    scaler_path = os.path.join(args.outdir, "scalers_lognormal_full_14features.npz")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Log-normal model checkpoint not found: {model_path}\n"
            "Run train(args) first to train and save the log-normal network."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Log-normal scaler file not found: {scaler_path}\n"
            "Run train(args) first to train and save the log-normal network."
        )

    # ------------------------------------------------------------------
    # 1.  Load the trained network and its scalers
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(model_path, map_location=device)
    model = MLP(
        in_dim=ckpt.get("in_dim", 14),
        hidden_sizes=ckpt.get("hidden_sizes", (64, 32, 32)),
        head_hidden=ckpt.get("head_hidden", 32),
        dropout=ckpt.get("dropout", 0.0),
        out_dim=ckpt.get("out_dim", 2),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    scalers  = np.load(scaler_path)
    x_mean   = scalers["x_mean"].astype(np.float64)
    x_scale  = scalers["x_scale"].astype(np.float64)
    y_mean   = scalers["y_mean"].astype(np.float64)
    y_scale  = scalers["y_scale"].astype(np.float64)

    feature_names = [
        "f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
        "xb_prev_norm", "log_xb_prev_norm",
        "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
        "T_prev", "log_T_prev",
    ]

    # ------------------------------------------------------------------
    # 2.  Load all datasets and build the full feature matrix
    # ------------------------------------------------------------------
    alpha_cap = getattr(args, "alpha_cap", 50.0)
    X_parts: List[np.ndarray] = []
    T_parts: List[np.ndarray] = []
    for path in args.datasets:
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        X_i, T_i = extract_cells(obs_n, alpha_cap=alpha_cap)
        if X_i.shape[0] == 0:
            print(f"[WARN fit_lasso_surrogate] No valid cells in {path}, skipping.")
            continue
        X_parts.append(X_i)
        T_parts.append(T_i)

    if not X_parts:
        raise RuntimeError("fit_lasso_surrogate: no valid cells found in any dataset.")

    X = np.concatenate(X_parts, axis=0).astype(np.float64)      # (N, 14)
    T_all = np.concatenate(T_parts, axis=0).astype(np.float64)  # (N,)
    N = X.shape[0]
    print(f"fit_lasso_surrogate: total cells = {N}")

    # ------------------------------------------------------------------
    # 3.  Run the network batch-wise to collect de-standardised predictions
    # ------------------------------------------------------------------
    batch_size = getattr(args, "batch_size", 512)

    x_mean_t  = torch.tensor(x_mean,  dtype=torch.float32, device=device)
    x_scale_t = torch.tensor(x_scale, dtype=torch.float32, device=device)
    y_mean_t  = torch.tensor(y_mean,  dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale, dtype=torch.float32, device=device)

    all_log_params: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            X_batch = torch.tensor(
                X[start : start + batch_size], dtype=torch.float32, device=device
            )
            X_scaled_batch = (X_batch - x_mean_t) / x_scale_t
            y_hat = model(X_scaled_batch)                        # (B, 2), scaled
            log_params_batch = y_hat * y_scale_t + y_mean_t     # (B, 2), de-standardised
            log_params_batch = torch.clamp(log_params_batch, min=-10.0, max=10.0)
            all_log_params.append(log_params_batch.cpu().numpy())

    log_params = np.concatenate(all_log_params, axis=0)  # (N, 2)

    # ------------------------------------------------------------------
    # 4.  Compute network log-likelihood for trimming
    # ------------------------------------------------------------------
    mu_ln_net    = torch.tensor(log_params[:, 0], dtype=torch.float32)
    sigma_ln_net = torch.tensor(np.exp(log_params[:, 1]), dtype=torch.float32)
    T_tensor     = torch.tensor(T_all, dtype=torch.float32)

    network_ll_per_cell = lognormal_logpdf(T_tensor, mu_ln_net, sigma_ln_net).numpy()

    # ------------------------------------------------------------------
    # 4b. Apply network-based trimming
    # ------------------------------------------------------------------
    trim_keep_frac = getattr(args, "trim_keep_frac", 1.0)
    k_keep = max(1, int(N * trim_keep_frac))
    sorted_ll_idx = np.argsort(network_ll_per_cell)[::-1]   # descending order
    keep_idx      = np.sort(sorted_ll_idx[:k_keep])          # keep original order
    print(
        f"fit_lasso_surrogate: trim_keep_frac={trim_keep_frac:.3f} → "
        f"keeping {k_keep}/{N} cells (discarding {N - k_keep} with lowest network LL)"
    )

    # ------------------------------------------------------------------
    # 5.  Standardise inputs
    # ------------------------------------------------------------------
    X_scaled = (X - x_mean) / x_scale   # (N, 14)

    T_keep          = T_all[keep_idx]          # (k_keep,)
    X_scaled_keep   = X_scaled[keep_idx]       # (k_keep, 14)
    log_params_keep = log_params[keep_idx]     # (k_keep, 2)

    # ------------------------------------------------------------------
    # 6.  Load OLS JSON and extract best combo info
    # ------------------------------------------------------------------
    with open(ols_json_path, "r") as fh:
        ols_data = json.load(fh)

    best_combo       = ols_data["best_combo"]
    ols_best_combo_int = best_combo["combo_int"]
    ols_feature_sel  = best_combo["feature_selection"]   # list of 7 feature names
    coef_mu          = np.array(best_combo["coef_mu"],    dtype=np.float64)
    intercept_mu     = float(best_combo["intercept_mu"])
    coef_sigma       = np.array(best_combo["coef_sigma"], dtype=np.float64)
    intercept_sigma  = float(best_combo["intercept_sigma"])

    var_pairs_raw       = ols_data["var_pairs"]          # [[0,3],[1,4],...]
    feature_names_full  = ols_data["feature_names_full"]

    # Reconstruct the column indices for the 7 selected features
    col_indices = [feature_names_full.index(fn) for fn in ols_feature_sel]

    # ------------------------------------------------------------------
    # 7.  Build 7-column feature sub-matrix (kept cells only)
    # ------------------------------------------------------------------
    X_sub = X_scaled_keep[:, col_indices]   # (k_keep, 7)

    # ------------------------------------------------------------------
    # 8.  Frozen OLS predictions on kept cells
    # ------------------------------------------------------------------
    mu_ln_ols_pred      = X_sub @ coef_mu    + intercept_mu    # (k_keep,)
    log_sigma_ols_pred  = X_sub @ coef_sigma + intercept_sigma # (k_keep,)

    # ------------------------------------------------------------------
    # Helper: compute mean log-likelihood of log-normal on T_keep
    # ------------------------------------------------------------------
    log_2pi = math.log(2.0 * math.pi)
    eps     = 1e-12

    def _mean_ll(mu_pred, log_sigma_pred):
        sigma_pred = np.exp(log_sigma_pred)
        T_safe     = np.maximum(T_keep, eps)
        sigma_safe = np.maximum(sigma_pred, eps)
        log_T      = np.log(T_safe)
        ll = (
            -log_T
            - 0.5 * log_2pi
            - np.log(sigma_safe)
            - 0.5 * ((log_T - mu_pred) / sigma_safe) ** 2
        )
        return float(np.mean(ll))

    # OLS joint mean LL (both OLS predictions together, for reference)
    ols_joint_mean_ll = _mean_ll(mu_ln_ols_pred, log_sigma_ols_pred)
    print(f"fit_lasso_surrogate: OLS joint mean LL = {ols_joint_mean_ll:.6f}")

    # ------------------------------------------------------------------
    # α grid and CV setup
    # ------------------------------------------------------------------
    alpha_grid = np.logspace(-5, 1, 60).tolist()
    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=False)

    # ------------------------------------------------------------------
    # Helper: per-cell log-likelihood for a single val fold
    # ------------------------------------------------------------------
    def _fold_ll(mu_pred_val, log_sigma_pred_val, T_val):
        sigma_val = np.exp(log_sigma_pred_val)
        T_safe    = np.maximum(T_val, eps)
        sigma_safe = np.maximum(sigma_val, eps)
        log_T     = np.log(T_safe)
        return (
            -log_T
            - 0.5 * log_2pi
            - np.log(sigma_safe)
            - 0.5 * ((log_T - mu_pred_val) / sigma_safe) ** 2
        )

    # ------------------------------------------------------------------
    # Search 1 — Lasso on log_sigma_ln, mu_ln frozen to OLS
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("fit_lasso_surrogate: Search 1 — Lasso on log_sigma_ln (mu_ln frozen to OLS)")
    print(f"{'='*60}")

    search1_cv_ll = []
    search1_nnz   = []
    for alpha_val in alpha_grid:
        fold_ll_cells = []
        last_lasso = None
        for train_idx, val_idx in kf.split(X_sub):
            lasso = Lasso(alpha=alpha_val, fit_intercept=True, max_iter=10000)
            lasso.fit(X_sub[train_idx], log_params_keep[train_idx, 1])
            log_sigma_pred_val = lasso.predict(X_sub[val_idx])
            mu_pred_val        = mu_ln_ols_pred[val_idx]
            ll_val = _fold_ll(mu_pred_val, log_sigma_pred_val, T_keep[val_idx])
            fold_ll_cells.append(ll_val)
            last_lasso = lasso
        cv_mean_ll = float(np.mean(np.concatenate(fold_ll_cells)))
        n_nonzero  = int(np.sum(last_lasso.coef_ != 0))
        search1_cv_ll.append(cv_mean_ll)
        search1_nnz.append(n_nonzero)
        print(
            f"  Search 1 | alpha={alpha_val:.6g} | cv_mean_ll={cv_mean_ll:.6f}"
            f" | n_nonzero={n_nonzero}"
        )

    s1_best_idx     = int(np.argmax(search1_cv_ll))
    s1_best_alpha   = alpha_grid[s1_best_idx]
    s1_best_cv_ll   = search1_cv_ll[s1_best_idx]

    print(f"\n  Search 1 summary:")
    print(f"    Best alpha      : {s1_best_alpha:.6g}")
    print(f"    Best CV mean LL : {s1_best_cv_ll:.6f}")
    print(f"    OLS joint LL    : {ols_joint_mean_ll:.6f}")

    # ------------------------------------------------------------------
    # Search 2 — Lasso on mu_ln, log_sigma_ln frozen to OLS
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("fit_lasso_surrogate: Search 2 — Lasso on mu_ln (log_sigma_ln frozen to OLS)")
    print(f"{'='*60}")

    search2_cv_ll = []
    search2_nnz   = []
    for alpha_val in alpha_grid:
        fold_ll_cells = []
        last_lasso = None
        for train_idx, val_idx in kf.split(X_sub):
            lasso = Lasso(alpha=alpha_val, fit_intercept=True, max_iter=10000)
            lasso.fit(X_sub[train_idx], log_params_keep[train_idx, 0])
            mu_pred_val            = lasso.predict(X_sub[val_idx])
            log_sigma_pred_val     = log_sigma_ols_pred[val_idx]
            ll_val = _fold_ll(mu_pred_val, log_sigma_pred_val, T_keep[val_idx])
            fold_ll_cells.append(ll_val)
            last_lasso = lasso
        cv_mean_ll = float(np.mean(np.concatenate(fold_ll_cells)))
        n_nonzero  = int(np.sum(last_lasso.coef_ != 0))
        search2_cv_ll.append(cv_mean_ll)
        search2_nnz.append(n_nonzero)
        print(
            f"  Search 2 | alpha={alpha_val:.6g} | cv_mean_ll={cv_mean_ll:.6f}"
            f" | n_nonzero={n_nonzero}"
        )

    s2_best_idx     = int(np.argmax(search2_cv_ll))
    s2_best_alpha   = alpha_grid[s2_best_idx]
    s2_best_cv_ll   = search2_cv_ll[s2_best_idx]

    print(f"\n  Search 2 summary:")
    print(f"    Best alpha      : {s2_best_alpha:.6g}")
    print(f"    Best CV mean LL : {s2_best_cv_ll:.6f}")
    print(f"    OLS joint LL    : {ols_joint_mean_ll:.6f}")

    # ------------------------------------------------------------------
    # Twin-axis plots
    # ------------------------------------------------------------------
    # Plot 1 — Search 1 (log_sigma_ln swept, mu_ln frozen)
    fig1, ax1_ll = plt.subplots(figsize=(8, 5))
    ax1_nnz = ax1_ll.twinx()

    ax1_ll.semilogx(
        alpha_grid, search1_cv_ll, color="blue", marker=".", label="CV mean log-likelihood"
    )
    ax1_ll.axhline(
        ols_joint_mean_ll, color="red", linestyle="--", label="OLS joint LL"
    )
    ax1_ll.axvline(
        s1_best_alpha, color="grey", linestyle="--",
        label=f"best α = {s1_best_alpha:.4g}"
    )
    ax1_ll.annotate(
        f"α={s1_best_alpha:.4g}",
        xy=(s1_best_alpha, s1_best_cv_ll),
        xytext=(s1_best_alpha * 3, s1_best_cv_ll),
        arrowprops=dict(arrowstyle="->"),
        fontsize=9,
    )
    ax1_ll.set_xlabel("Lasso α")
    ax1_ll.set_ylabel("CV mean log-likelihood", color="blue")
    ax1_ll.tick_params(axis="y", labelcolor="blue")

    ax1_nnz.semilogx(
        alpha_grid, search1_nnz, color="orange", marker="s", linestyle="--",
        label="# non-zero coefficients"
    )
    ax1_nnz.set_ylabel("# non-zero coefficients", color="orange")
    ax1_nnz.tick_params(axis="y", labelcolor="orange")
    ax1_nnz.set_yticks(range(0, 8))

    ax1_ll.set_title("Lasso α sweep for log_sigma_ln (mu_ln frozen to OLS)")
    lines1, labels1 = ax1_ll.get_legend_handles_labels()
    lines2, labels2 = ax1_nnz.get_legend_handles_labels()
    ax1_ll.legend(lines1 + lines2, labels1 + labels2, fontsize=8)

    fig1.tight_layout()
    plot1_path = os.path.join(args.outdir, "lasso_alpha_sweep_sigma.png")
    fig1.savefig(plot1_path, dpi=120)
    plt.close(fig1)
    print(f"\nfit_lasso_surrogate: plot saved to {plot1_path}")

    # Plot 2 — Search 2 (mu_ln swept, log_sigma_ln frozen)
    fig2, ax2_ll = plt.subplots(figsize=(8, 5))
    ax2_nnz = ax2_ll.twinx()

    ax2_ll.semilogx(
        alpha_grid, search2_cv_ll, color="blue", marker=".", label="CV mean log-likelihood"
    )
    ax2_ll.axhline(
        ols_joint_mean_ll, color="red", linestyle="--", label="OLS joint LL"
    )
    ax2_ll.axvline(
        s2_best_alpha, color="grey", linestyle="--",
        label=f"best α = {s2_best_alpha:.4g}"
    )
    ax2_ll.annotate(
        f"α={s2_best_alpha:.4g}",
        xy=(s2_best_alpha, s2_best_cv_ll),
        xytext=(s2_best_alpha * 3, s2_best_cv_ll),
        arrowprops=dict(arrowstyle="->"),
        fontsize=9,
    )
    ax2_ll.set_xlabel("Lasso α")
    ax2_ll.set_ylabel("CV mean log-likelihood", color="blue")
    ax2_ll.tick_params(axis="y", labelcolor="blue")

    ax2_nnz.semilogx(
        alpha_grid, search2_nnz, color="orange", marker="s", linestyle="--",
        label="# non-zero coefficients"
    )
    ax2_nnz.set_ylabel("# non-zero coefficients", color="orange")
    ax2_nnz.tick_params(axis="y", labelcolor="orange")
    ax2_nnz.set_yticks(range(0, 8))

    ax2_ll.set_title("Lasso α sweep for mu_ln (log_sigma_ln frozen to OLS)")
    lines1, labels1 = ax2_ll.get_legend_handles_labels()
    lines2, labels2 = ax2_nnz.get_legend_handles_labels()
    ax2_ll.legend(lines1 + lines2, labels1 + labels2, fontsize=8)

    fig2.tight_layout()
    plot2_path = os.path.join(args.outdir, "lasso_alpha_sweep_mu.png")
    fig2.savefig(plot2_path, dpi=120)
    plt.close(fig2)
    print(f"fit_lasso_surrogate: plot saved to {plot2_path}")

    # ------------------------------------------------------------------
    # JSON output
    # ------------------------------------------------------------------
    output = {
        "description": (
            "Lasso alpha sweep for log_sigma_ln and mu_ln using CV log-likelihood. "
            "Best OLS feature combo used. 5-fold CV. Inputs are network-standardised "
            "(not re-standardised)."
        ),
        "ols_best_combo_int": ols_best_combo_int,
        "feature_selection": ols_feature_sel,
        "n_features": len(ols_feature_sel),
        "alpha_grid": alpha_grid,
        "k_folds": k_folds,
        "ols_joint_mean_ll": ols_joint_mean_ll,
        "search1_freeze_mu_sweep_sigma": {
            "description": (
                "Lasso on log_sigma_ln, mu_ln frozen to OLS best predictions"
            ),
            "cv_mean_ll_per_alpha": search1_cv_ll,
            "n_nonzero_per_alpha": search1_nnz,
            "best_alpha": s1_best_alpha,
            "best_cv_mean_ll": s1_best_cv_ll,
        },
        "search2_freeze_sigma_sweep_mu": {
            "description": (
                "Lasso on mu_ln, log_sigma_ln frozen to OLS best predictions"
            ),
            "cv_mean_ll_per_alpha": search2_cv_ll,
            "n_nonzero_per_alpha": search2_nnz,
            "best_alpha": s2_best_alpha,
            "best_cv_mean_ll": s2_best_cv_ll,
        },
    }

    out_path = os.path.join(args.outdir, "lognormal_lasso_alpha_sweep.json")
    with open(out_path, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"fit_lasso_surrogate: results saved to {out_path}")

    # ------------------------------------------------------------------
    # Step A — Re-fit best Lasso models on all kept cells
    # ------------------------------------------------------------------
    best_alpha_sigma = s1_best_alpha
    best_alpha_mu    = s2_best_alpha

    print(
        f"\nfit_lasso_surrogate: re-fitting best Lasso models on all {k_keep} kept cells ..."
    )
    lasso_sigma = Lasso(alpha=best_alpha_sigma, fit_intercept=True, max_iter=10000)
    lasso_sigma.fit(X_sub, log_params_keep[:, 1])

    lasso_mu = Lasso(alpha=best_alpha_mu, fit_intercept=True, max_iter=10000)
    lasso_mu.fit(X_sub, log_params_keep[:, 0])

    # ------------------------------------------------------------------
    # Step B — Evaluate two pairings on kept cells
    # ------------------------------------------------------------------
    # Combination A: frozen OLS mu + best Lasso sigma
    log_sigma_pred_A = lasso_sigma.predict(X_sub)
    mean_ll_A = _mean_ll(mu_ln_ols_pred, log_sigma_pred_A)

    # Combination B: best Lasso mu + frozen OLS sigma
    mu_pred_B = lasso_mu.predict(X_sub)
    mean_ll_B = _mean_ll(mu_pred_B, log_sigma_ols_pred)

    # Combination C: best Lasso mu + best Lasso sigma (both Lasso, neither OLS frozen)
    mu_pred_C = lasso_mu.predict(X_sub)
    log_sigma_pred_C = lasso_sigma.predict(X_sub)
    mean_ll_C = _mean_ll(mu_pred_C, log_sigma_pred_C)

    # Network mean LL on kept cells
    network_mean_ll_on_kept = float(np.mean(network_ll_per_cell[keep_idx]))

    # ------------------------------------------------------------------
    # Step F — Console output summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("fit_lasso_surrogate: Best Lasso evaluation summary (on kept cells)")
    print(f"{'='*60}")
    print(f"  {'Model':<40} {'Mean LL':>12}")
    print(f"  {'-'*58}")
    print(f"  {'Network (lognormal MLP)':<40} {network_mean_ll_on_kept:>12.6f}")
    print(f"  {'OLS joint (mu + sigma)':<40} {ols_joint_mean_ll:>12.6f}")
    print(f"  {'Combination A (OLS mu + Lasso sigma)':<40} {mean_ll_A:>12.6f}")
    print(f"  {'Combination B (Lasso mu + OLS sigma)':<40} {mean_ll_B:>12.6f}")
    print(f"  {'Combination C (Lasso mu + Lasso sigma)':<40} {mean_ll_C:>12.6f}")
    print(f"{'='*60}")

    # ------------------------------------------------------------------
    # Step C — Per-cell LL on ALL cells using linear surrogate
    # ------------------------------------------------------------------
    # Resolve display names (same logic as in train())
    if args.names is not None and len(args.names) == len(args.datasets):
        ds_names = list(args.names)
    else:
        ds_names = list(args.datasets)

    # Alias OLS params for clarity
    coef_mu_ols      = coef_mu
    intercept_mu_ols = float(intercept_mu)
    coef_sigma_ols      = coef_sigma
    intercept_sigma_ols = float(intercept_sigma)

    df_lasso_sigma_rows: List[dict] = []
    df_lasso_mu_rows:    List[dict] = []
    df_lasso_both_rows:  List[dict] = []

    for i, path in enumerate(args.datasets):
        ds_display = ds_names[i]
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        df_lasso_sigma_rows.extend(_compute_lasso_per_cell_ll(
            obs_n, ds_display, col_indices, x_mean, x_scale,
            coef_mu_ols, intercept_mu_ols,
            lasso_sigma.coef_, float(lasso_sigma.intercept_),
            alpha_cap, col_name="ll_cell_lognormal_lasso_sigma",
        ))
        df_lasso_mu_rows.extend(_compute_lasso_per_cell_ll(
            obs_n, ds_display, col_indices, x_mean, x_scale,
            lasso_mu.coef_, float(lasso_mu.intercept_),
            coef_sigma_ols, intercept_sigma_ols,
            alpha_cap, col_name="ll_cell_lognormal_lasso_mu",
        ))
        df_lasso_both_rows.extend(_compute_lasso_per_cell_ll(
            obs_n, ds_display, col_indices, x_mean, x_scale,
            lasso_mu.coef_, float(lasso_mu.intercept_),
            lasso_sigma.coef_, float(lasso_sigma.intercept_),
            alpha_cap, col_name="ll_cell_lognormal_lasso_both",
        ))

    # ------------------------------------------------------------------
    # Step D — Update cell_ll_combined.csv
    # ------------------------------------------------------------------
    combined_csv = os.path.join(args.outdir, "cell_ll_combined.csv")
    if os.path.exists(combined_csv):
        df_existing = pd.read_csv(combined_csv)
        df_lasso_sigma = pd.DataFrame(df_lasso_sigma_rows)
        df_lasso_mu    = pd.DataFrame(df_lasso_mu_rows)
        df_lasso_both  = pd.DataFrame(df_lasso_both_rows)
        df_updated = df_existing.merge(
            df_lasso_sigma[["dataset", "lineage_idx", "cell_idx", "ll_cell_lognormal_lasso_sigma"]],
            on=["dataset", "lineage_idx", "cell_idx"], how="left",
        ).merge(
            df_lasso_mu[["dataset", "lineage_idx", "cell_idx", "ll_cell_lognormal_lasso_mu"]],
            on=["dataset", "lineage_idx", "cell_idx"], how="left",
        ).merge(
            df_lasso_both[["dataset", "lineage_idx", "cell_idx", "ll_cell_lognormal_lasso_both"]],
            on=["dataset", "lineage_idx", "cell_idx"], how="left",
        )
        df_updated.to_csv(combined_csv, index=False)
        print(f"fit_lasso_surrogate: updated {combined_csv} with lasso per-cell LL columns.")
    else:
        print(
            f"[WARN fit_lasso_surrogate] {combined_csv} not found; "
            "skipping per-cell LL CSV update."
        )

    # ------------------------------------------------------------------
    # Step E — Save lognormal_lasso_best_eval.json
    # ------------------------------------------------------------------
    best_eval_output = {
        "description": (
            "Evaluation of the best Lasso combinations from the alpha sweep, "
            "fitted on all kept cells and evaluated on all cells."
        ),
        "feature_selection": ols_feature_sel,
        "n_features": len(ols_feature_sel),
        "trim_keep_frac": float(trim_keep_frac),
        "n_cells_kept": int(k_keep),
        "n_cells_total": len(df_lasso_sigma_rows),
        "network_mean_ll_on_kept": network_mean_ll_on_kept,
        "ols_joint_mean_ll_on_kept": ols_joint_mean_ll,
        "combination_A": {
            "description": "OLS mu_ln (frozen) + best Lasso log_sigma_ln",
            "best_alpha_sigma": float(best_alpha_sigma),
            "lasso_sigma_coef": lasso_sigma.coef_.tolist(),
            "lasso_sigma_intercept": float(lasso_sigma.intercept_),
            "lasso_sigma_n_nonzero": int(np.sum(lasso_sigma.coef_ != 0)),
            "coef_mu_ols": coef_mu_ols.tolist(),
            "intercept_mu_ols": intercept_mu_ols,
            "mean_ll_on_kept": float(mean_ll_A),
        },
        "combination_B": {
            "description": "best Lasso mu_ln + OLS log_sigma_ln (frozen)",
            "best_alpha_mu": float(best_alpha_mu),
            "lasso_mu_coef": lasso_mu.coef_.tolist(),
            "lasso_mu_intercept": float(lasso_mu.intercept_),
            "lasso_mu_n_nonzero": int(np.sum(lasso_mu.coef_ != 0)),
            "coef_sigma_ols": coef_sigma_ols.tolist(),
            "intercept_sigma_ols": intercept_sigma_ols,
            "mean_ll_on_kept": float(mean_ll_B),
        },
        "combination_C": {
            "description": "best Lasso mu_ln + best Lasso log_sigma_ln (both Lasso, neither OLS frozen)",
            "best_alpha_mu": float(best_alpha_mu),
            "best_alpha_sigma": float(best_alpha_sigma),
            "lasso_mu_coef": lasso_mu.coef_.tolist(),
            "lasso_mu_intercept": float(lasso_mu.intercept_),
            "lasso_mu_n_nonzero": int(np.sum(lasso_mu.coef_ != 0)),
            "lasso_sigma_coef": lasso_sigma.coef_.tolist(),
            "lasso_sigma_intercept": float(lasso_sigma.intercept_),
            "lasso_sigma_n_nonzero": int(np.sum(lasso_sigma.coef_ != 0)),
            "mean_ll_on_kept": float(mean_ll_C),
        },
    }

    best_eval_path = os.path.join(args.outdir, "lognormal_lasso_best_eval.json")
    with open(best_eval_path, "w") as fh:
        json.dump(best_eval_output, fh, indent=2)
    print(f"fit_lasso_surrogate: best eval results saved to {best_eval_path}")

    return output

# ---------------------------------------------------------------------------
# OLS surrogate — exhaustive 2^7 feature-subset search
# ---------------------------------------------------------------------------

def fit_ols_surrogate(args):
    """Fit OLS linear surrogates via exhaustive 2^7 feature-subset search.

    For each of the 128 binary combinations of raw vs log-transformed inputs
    (one choice per physical variable), fits two independent
    :class:`~sklearn.linear_model.LinearRegression` models (one for ``mu_ln``
    and one for ``log_sigma_ln``) and evaluates the resulting mean
    log-likelihood.  Selects the best combination, prints a summary, and saves
    results to ``<args.outdir>/lognormal_ols_surrogate.json``.

    Parameters
    ----------
    args : argparse.Namespace
        Must supply ``args.outdir``, ``args.datasets``, and
        ``args.alpha_cap``.  The ``args.batch_size`` attribute is used for
        memory-efficient inference; if absent it defaults to 512.
    """
    model_path  = os.path.join(args.outdir, "model_lognormal_full_14features.pt")
    scaler_path = os.path.join(args.outdir, "scalers_lognormal_full_14features.npz")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Log-normal model checkpoint not found: {model_path}\n"
            "Run train(args) first to train and save the log-normal network."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Log-normal scaler file not found: {scaler_path}\n"
            "Run train(args) first to train and save the log-normal network."
        )

    # ------------------------------------------------------------------
    # 1.  Load the trained network and its scalers
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(model_path, map_location=device)
    model = MLP(
        in_dim=ckpt.get("in_dim", 14),
        hidden_sizes=ckpt.get("hidden_sizes", (64, 32, 32)),
        head_hidden=ckpt.get("head_hidden", 32),
        dropout=ckpt.get("dropout", 0.0),
        out_dim=ckpt.get("out_dim", 2),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    scalers  = np.load(scaler_path)
    x_mean   = scalers["x_mean"].astype(np.float64)
    x_scale  = scalers["x_scale"].astype(np.float64)
    y_mean   = scalers["y_mean"].astype(np.float64)
    y_scale  = scalers["y_scale"].astype(np.float64)

    feature_names = [
        "f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
        "xb_prev_norm", "log_xb_prev_norm",
        "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
        "T_prev", "log_T_prev",
    ]

    # ------------------------------------------------------------------
    # 2.  Load all datasets and build the full feature matrix
    # ------------------------------------------------------------------
    alpha_cap = getattr(args, "alpha_cap", 50.0)
    X_parts: List[np.ndarray] = []
    T_parts: List[np.ndarray] = []
    for path in args.datasets:
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        X_i, T_i = extract_cells(obs_n, alpha_cap=alpha_cap)
        if X_i.shape[0] == 0:
            print(f"[WARN fit_ols_surrogate] No valid cells in {path}, skipping.")
            continue
        X_parts.append(X_i)
        T_parts.append(T_i)

    if not X_parts:
        raise RuntimeError("fit_ols_surrogate: no valid cells found in any dataset.")

    X = np.concatenate(X_parts, axis=0).astype(np.float64)   # (N, 14)
    T_all = np.concatenate(T_parts, axis=0).astype(np.float64)  # (N,)
    N = X.shape[0]
    print(f"fit_ols_surrogate: total cells = {N}")

    # ------------------------------------------------------------------
    # 3.  Run the network batch-wise to collect de-standardised predictions
    # ------------------------------------------------------------------
    batch_size = getattr(args, "batch_size", 512)

    x_mean_t  = torch.tensor(x_mean,  dtype=torch.float32, device=device)
    x_scale_t = torch.tensor(x_scale, dtype=torch.float32, device=device)
    y_mean_t  = torch.tensor(y_mean,  dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale, dtype=torch.float32, device=device)

    all_log_params: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            X_batch = torch.tensor(
                X[start : start + batch_size], dtype=torch.float32, device=device
            )
            X_scaled_batch = (X_batch - x_mean_t) / x_scale_t
            y_hat = model(X_scaled_batch)                        # (B, 2), scaled
            log_params_batch = y_hat * y_scale_t + y_mean_t     # (B, 2), de-standardised
            log_params_batch = torch.clamp(log_params_batch, min=-10.0, max=10.0)
            all_log_params.append(log_params_batch.cpu().numpy())

    log_params = np.concatenate(all_log_params, axis=0)  # (N, 2)

    # ------------------------------------------------------------------
    # 4.  Compute network mean log-likelihood
    # ------------------------------------------------------------------
    mu_ln_net    = torch.tensor(log_params[:, 0], dtype=torch.float32)
    sigma_ln_net = torch.tensor(np.exp(log_params[:, 1]), dtype=torch.float32)
    T_tensor     = torch.tensor(T_all, dtype=torch.float32)

    network_ll_per_cell = lognormal_logpdf(T_tensor, mu_ln_net, sigma_ln_net).numpy()

    # ------------------------------------------------------------------
    # 4b. Apply network-based trimming (mirrors trim_keep_frac in train())
    # ------------------------------------------------------------------
    trim_keep_frac = getattr(args, "trim_keep_frac", 1.0)
    k_keep = max(1, int(N * trim_keep_frac))
    sorted_ll_idx = np.argsort(network_ll_per_cell)[::-1]   # descending order
    keep_idx      = np.sort(sorted_ll_idx[:k_keep])          # keep original order
    print(
        f"fit_ols_surrogate: trim_keep_frac={trim_keep_frac:.3f} → "
        f"keeping {k_keep}/{N} cells (discarding {N - k_keep} with lowest network LL)"
    )

    network_ll_keep = network_ll_per_cell[keep_idx]          # (k_keep,)
    network_mean_ll = float(np.mean(network_ll_keep))
    print(f"fit_ols_surrogate: network mean log-likelihood = {network_mean_ll:.6f}")

    # ------------------------------------------------------------------
    # 5.  Standardise inputs (same space as the network)
    # ------------------------------------------------------------------
    X_scaled = (X - x_mean) / x_scale   # (N, 14)

    T_keep          = T_all[keep_idx]          # (k_keep,)
    X_scaled_keep   = X_scaled[keep_idx]       # (k_keep, 14)
    log_params_keep = log_params[keep_idx]     # (k_keep, 2)

    # ------------------------------------------------------------------
    # 6.  Exhaustive 2^7 feature-subset search
    # ------------------------------------------------------------------
    # Each of the 7 variable pairs: (raw_index, log_index)
    VAR_PAIRS = [
        (0, 3),    # f        vs log_f
        (1, 4),    # xb_norm  vs log_xb_norm
        (2, 5),    # alpha    vs log_alpha
        (6, 7),    # xb_prev  vs log_xb_prev
        (8, 9),    # xd_prev  vs log_xd_prev
        (10, 11),  # alpha_prev vs log_alpha_prev
        (12, 13),  # T_prev   vs log_T_prev
    ]
    n_pairs = len(VAR_PAIRS)  # 7

    log_2pi = math.log(2.0 * math.pi)

    combo_results = []
    for combo_int in range(2 ** n_pairs):
        # Build 7-column feature matrix: bit k=0 → raw, bit k=1 → log
        col_indices = []
        feature_sel = []
        for k, (raw_idx, log_idx) in enumerate(VAR_PAIRS):
            if (combo_int >> k) & 1:
                col_indices.append(log_idx)
                feature_sel.append(feature_names[log_idx])
            else:
                col_indices.append(raw_idx)
                feature_sel.append(feature_names[raw_idx])

        X_sub = X_scaled_keep[:, col_indices]  # (k_keep, 7)

        # Fit OLS for mu_ln
        reg_mu = LinearRegression()
        reg_mu.fit(X_sub, log_params_keep[:, 0])
        mu_ln_pred = reg_mu.predict(X_sub)

        # Fit OLS for log_sigma_ln
        reg_sigma = LinearRegression()
        reg_sigma.fit(X_sub, log_params_keep[:, 1])
        log_sigma_pred = reg_sigma.predict(X_sub)

        # Per-cell log-likelihood (numpy implementation)
        sigma_pred = np.exp(log_sigma_pred)
        eps = 1e-12
        T_safe = np.maximum(T_keep, eps)
        sigma_safe = np.maximum(sigma_pred, eps)
        log_T = np.log(T_safe)
        ll_per_cell = (
            -log_T
            - 0.5 * log_2pi
            - np.log(sigma_safe)
            - 0.5 * ((log_T - mu_ln_pred) / sigma_safe) ** 2
        )
        mean_ll = float(np.mean(ll_per_cell))

        combo_results.append((
            combo_int,
            feature_sel,
            mean_ll,
            reg_mu.coef_.tolist(),
            float(reg_mu.intercept_),
            reg_sigma.coef_.tolist(),
            float(reg_sigma.intercept_),
        ))

    # ------------------------------------------------------------------
    # 7.  Select best combination
    # ------------------------------------------------------------------
    combo_results.sort(key=lambda r: r[2], reverse=True)
    best = combo_results[0]
    best_combo_int, best_feat_sel, best_mean_ll = best[0], best[1], best[2]

    print(f"\n{'='*60}")
    print("fit_ols_surrogate: RESULTS")
    print(f"{'='*60}")
    print(f"  Best combo index      : {best_combo_int} (binary {best_combo_int:07b})")
    print(f"  Best feature selection: {best_feat_sel}")
    print(f"  Best OLS mean LL      : {best_mean_ll:.6f}")
    print(f"  Network mean LL       : {network_mean_ll:.6f}")
    print(f"  Difference (net - OLS): {network_mean_ll - best_mean_ll:.6f}")
    print(f"\n  Top-5 combinations:")
    for rank, (combo_int_r, feat_sel_r, mean_ll_r, _, _, _, _) in enumerate(combo_results[:5], 1):
        print(
            f"    #{rank}  combo={combo_int_r:3d} (binary {combo_int_r:07b})"
            f"  mean_ll={mean_ll_r:.6f}  features={feat_sel_r}"
        )

    # ------------------------------------------------------------------
    # 8.  Scatter plots: network vs OLS for best combination
    # ------------------------------------------------------------------
    # Reconstruct column indices for the best combination
    best_col_indices = []
    for k, (raw_idx, log_idx) in enumerate(VAR_PAIRS):
        if (best_combo_int >> k) & 1:
            best_col_indices.append(log_idx)
        else:
            best_col_indices.append(raw_idx)

    X_best = X_scaled_keep[:, best_col_indices]  # (k_keep, 7)

    reg_mu_best = LinearRegression()
    reg_mu_best.fit(X_best, log_params_keep[:, 0])
    ols_mu_pred = reg_mu_best.predict(X_best)

    reg_sigma_best = LinearRegression()
    reg_sigma_best.fit(X_best, log_params_keep[:, 1])
    ols_sigma_pred = reg_sigma_best.predict(X_best)

    net_mu    = log_params_keep[:, 0]
    net_sigma = log_params_keep[:, 1]

    r_mu    = float(np.corrcoef(ols_mu_pred,    net_mu)[0, 1])
    r_sigma = float(np.corrcoef(ols_sigma_pred, net_sigma)[0, 1])

    for param_name, net_vals, ols_vals, r_val, fname in [
        ("mu_ln",        net_mu,    ols_mu_pred,    r_mu,
         "ols_surrogate_mu_ln_scatter.png"),
        ("log_sigma_ln", net_sigma, ols_sigma_pred, r_sigma,
         "ols_surrogate_log_sigma_ln_scatter.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(ols_vals, net_vals, alpha=0.3, s=5, rasterized=True)
        lo = min(ols_vals.min(), net_vals.min())
        hi = max(ols_vals.max(), net_vals.max())
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="y = x")
        ax.set_xlabel(f"OLS {param_name}")
        ax.set_ylabel(f"Network {param_name}")
        ax.set_title(
            f"Best OLS combination — {param_name}\n"
            f"combo={best_combo_int} (binary {best_combo_int:07b})  "
            f"Pearson r = {r_val:.4f}"
        )
        ax.legend()
        fig.tight_layout()
        scatter_path = os.path.join(args.outdir, fname)
        fig.savefig(scatter_path, dpi=300)
        plt.close(fig)
        print(f"fit_ols_surrogate: scatter plot saved to {scatter_path}")

    # ------------------------------------------------------------------
    # 9.  Save JSON
    # ------------------------------------------------------------------
    top5 = [
        {
            "combo_int": r[0],
            "feature_selection": r[1],
            "mean_ll": r[2],
            "coef_mu": r[3],
            "intercept_mu": r[4],
            "coef_sigma": r[5],
            "intercept_sigma": r[6],
        }
        for r in combo_results[:5]
    ]

    output = {
        "description": (
            "OLS linear surrogate for the log-normal MLP network obtained via "
            "exhaustive 2^7 feature-subset search. For each of the 7 physical "
            "variables one of {raw, log} was chosen to maximise the mean "
            "log-likelihood of a log-normal distribution whose parameters are "
            "predicted by two independent OLS regressions on the 7 selected "
            "standardised features."
        ),
        "feature_names_full": feature_names,
        "var_pairs": [list(p) for p in VAR_PAIRS],
        "x_mean": x_mean.tolist(),
        "x_scale": x_scale.tolist(),
        "y_mean": y_mean.tolist(),
        "y_scale": y_scale.tolist(),
        "network_mean_ll": network_mean_ll,
        "trim_keep_frac": trim_keep_frac,
        "n_cells_total": N,
        "n_cells_kept": k_keep,
        "best_combo": {
            "combo_int": best[0],
            "feature_selection": best[1],
            "mean_ll": best[2],
            "coef_mu": best[3],
            "intercept_mu": best[4],
            "coef_sigma": best[5],
            "intercept_sigma": best[6],
        },
        "top5": top5,
    }

    out_path = os.path.join(args.outdir, "lognormal_ols_surrogate.json")
    with open(out_path, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"\nfit_ols_surrogate: results saved to {out_path}")

    # ==================================================================
    # PART 2:  Gengamma network OLS surrogate
    # ==================================================================
    gg_model_path  = os.path.join(args.outdir, "fptd_real_model.pt")
    gg_scaler_path = os.path.join(args.outdir, "fptd_real_scalers.npz")

    if not os.path.exists(gg_model_path) or not os.path.exists(gg_scaler_path):
        print(
            "[WARN fit_ols_surrogate] gengamma model/scaler not found; "
            "skipping gengamma OLS surrogate analysis."
        )
        return output

    # ------------------------------------------------------------------
    # G1.  Load the gengamma network and its scalers
    # ------------------------------------------------------------------
    gg_ckpt = torch.load(gg_model_path, map_location=device)
    gg_model = MLP(
        in_dim=gg_ckpt.get("in_dim", 14),
        hidden_sizes=gg_ckpt.get("hidden_sizes", (64, 32, 32)),
        head_hidden=gg_ckpt.get("head_hidden", 32),
        dropout=gg_ckpt.get("dropout", 0.0),
        out_dim=gg_ckpt.get("out_dim", 3),
    ).to(device)
    gg_model.load_state_dict(gg_ckpt["state_dict"])
    gg_model.eval()

    gg_scalers   = np.load(gg_scaler_path)
    gg_x_mean    = gg_scalers["x_mean"].astype(np.float64)
    gg_x_scale   = gg_scalers["x_scale"].astype(np.float64)
    gg_y_mean    = gg_scalers["y_mean"].astype(np.float64)
    gg_y_scale   = gg_scalers["y_scale"].astype(np.float64)

    gg_x_mean_t  = torch.tensor(gg_x_mean,  dtype=torch.float32, device=device)
    gg_x_scale_t = torch.tensor(gg_x_scale, dtype=torch.float32, device=device)
    gg_y_mean_t  = torch.tensor(gg_y_mean,  dtype=torch.float32, device=device)
    gg_y_scale_t = torch.tensor(gg_y_scale, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # G2.  Run gengamma network batch-wise to collect de-standardised predictions
    # ------------------------------------------------------------------
    gg_all_log_params: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            X_batch = torch.tensor(
                X[start : start + batch_size], dtype=torch.float32, device=device
            )
            X_scaled_batch = (X_batch - gg_x_mean_t) / gg_x_scale_t
            y_hat = gg_model(X_scaled_batch)                          # (B, 3)
            log_params_batch = y_hat * gg_y_scale_t + gg_y_mean_t    # (B, 3)
            log_params_batch = torch.clamp(log_params_batch, min=-10.0, max=10.0)
            gg_all_log_params.append(log_params_batch.cpu().numpy())

    gg_log_params = np.concatenate(gg_all_log_params, axis=0)  # (N, 3)

    # ------------------------------------------------------------------
    # G3.  Compute gengamma network mean log-likelihood
    # ------------------------------------------------------------------
    gg_network_ll_per_cell = gengamma_logpdf(
        T_tensor,
        torch.tensor(np.exp(gg_log_params[:, 0]), dtype=torch.float32),
        torch.tensor(np.exp(gg_log_params[:, 1]), dtype=torch.float32),
        torch.tensor(np.exp(gg_log_params[:, 2]), dtype=torch.float32),
    ).numpy()

    # ------------------------------------------------------------------
    # G3b. Apply gengamma-based trimming
    # ------------------------------------------------------------------
    gg_k_keep = max(1, int(N * trim_keep_frac))
    gg_sorted_ll_idx = np.argsort(gg_network_ll_per_cell)[::-1]
    gg_keep_idx      = np.sort(gg_sorted_ll_idx[:gg_k_keep])
    print(
        f"fit_ols_surrogate (gengamma): trim_keep_frac={trim_keep_frac:.3f} → "
        f"keeping {gg_k_keep}/{N} cells (discarding {N - gg_k_keep} with lowest network LL)"
    )

    gg_network_ll_keep = gg_network_ll_per_cell[gg_keep_idx]
    gg_network_mean_ll = float(np.mean(gg_network_ll_keep))
    print(f"fit_ols_surrogate (gengamma): network mean log-likelihood = {gg_network_mean_ll:.6f}")

    # ------------------------------------------------------------------
    # G4.  Standardise inputs (gengamma scaler space)
    # ------------------------------------------------------------------
    gg_X_scaled = (X - gg_x_mean) / gg_x_scale          # (N, 14)

    gg_T_keep          = T_all[gg_keep_idx]              # (gg_k_keep,)
    gg_X_scaled_keep   = gg_X_scaled[gg_keep_idx]        # (gg_k_keep, 14)
    gg_log_params_keep = gg_log_params[gg_keep_idx]      # (gg_k_keep, 3)

    # ------------------------------------------------------------------
    # G5.  Exhaustive 2^7 feature-subset search
    # ------------------------------------------------------------------
    def _gengamma_logpdf_np(
        T_arr: np.ndarray,
        a_arr: np.ndarray,
        c_arr: np.ndarray,
        s_arr: np.ndarray,
    ) -> np.ndarray:
        """Numpy implementation of the generalised-gamma log-PDF."""
        eps = 1e-12
        T_s = np.maximum(T_arr, eps)
        a_s = np.maximum(a_arr, eps)
        c_s = np.maximum(c_arr, eps)
        s_s = np.maximum(s_arr, eps)
        x_over_s     = np.clip(T_s / s_s, eps, 1e12)
        log_x_over_s = np.log(x_over_s)
        pow_term     = np.clip(np.power(x_over_s, c_s), 0.0, 1e12)
        return (
            np.log(c_s)
            - np.log(s_s)
            - _gammaln(a_s)
            + (a_s * c_s - 1.0) * log_x_over_s
            - pow_term
        )

    gg_combo_results = []
    for combo_int in range(2 ** n_pairs):
        col_indices = []
        feature_sel = []
        for k, (raw_idx, log_idx) in enumerate(VAR_PAIRS):
            if (combo_int >> k) & 1:
                col_indices.append(log_idx)
                feature_sel.append(feature_names[log_idx])
            else:
                col_indices.append(raw_idx)
                feature_sel.append(feature_names[raw_idx])

        X_sub = gg_X_scaled_keep[:, col_indices]  # (gg_k_keep, 7)

        reg_a = LinearRegression()
        reg_a.fit(X_sub, gg_log_params_keep[:, 0])
        log_a_pred = reg_a.predict(X_sub)

        reg_c = LinearRegression()
        reg_c.fit(X_sub, gg_log_params_keep[:, 1])
        log_c_pred = reg_c.predict(X_sub)

        reg_scale = LinearRegression()
        reg_scale.fit(X_sub, gg_log_params_keep[:, 2])
        log_scale_pred = reg_scale.predict(X_sub)

        ll_per_cell = _gengamma_logpdf_np(
            gg_T_keep,
            np.exp(log_a_pred),
            np.exp(log_c_pred),
            np.exp(log_scale_pred),
        )
        mean_ll = float(np.mean(ll_per_cell))

        gg_combo_results.append((
            combo_int,
            feature_sel,
            mean_ll,
            reg_a.coef_.tolist(),
            float(reg_a.intercept_),
            reg_c.coef_.tolist(),
            float(reg_c.intercept_),
            reg_scale.coef_.tolist(),
            float(reg_scale.intercept_),
        ))

    # ------------------------------------------------------------------
    # G6.  Select best combination
    # ------------------------------------------------------------------
    gg_combo_results.sort(key=lambda r: r[2], reverse=True)
    gg_best = gg_combo_results[0]
    gg_best_combo_int  = gg_best[0]
    gg_best_feat_sel   = gg_best[1]
    gg_best_mean_ll    = gg_best[2]

    print(f"\n{'='*60}")
    print("fit_ols_surrogate (gengamma): RESULTS")
    print(f"{'='*60}")
    print(f"  Best combo index      : {gg_best_combo_int} (binary {gg_best_combo_int:07b})")
    print(f"  Best feature selection: {gg_best_feat_sel}")
    print(f"  Best OLS mean LL      : {gg_best_mean_ll:.6f}")
    print(f"  Network mean LL       : {gg_network_mean_ll:.6f}")
    print(f"  Difference (net - OLS): {gg_network_mean_ll - gg_best_mean_ll:.6f}")
    print(f"\n  Top-5 combinations:")
    for rank, (ci_r, fs_r, ml_r, *_rest) in enumerate(gg_combo_results[:5], 1):
        print(
            f"    #{rank}  combo={ci_r:3d} (binary {ci_r:07b})"
            f"  mean_ll={ml_r:.6f}  features={fs_r}"
        )

    # ------------------------------------------------------------------
    # G7.  Scatter plots: network vs OLS for best combination
    # ------------------------------------------------------------------
    gg_best_col_indices = []
    for k, (raw_idx, log_idx) in enumerate(VAR_PAIRS):
        if (gg_best_combo_int >> k) & 1:
            gg_best_col_indices.append(log_idx)
        else:
            gg_best_col_indices.append(raw_idx)

    X_gg_best = gg_X_scaled_keep[:, gg_best_col_indices]  # (gg_k_keep, 7)

    for param_idx, (param_name, scatter_fname) in enumerate([
        ("log_a",     "ols_surrogate_gengamma_log_a_scatter.png"),
        ("log_c",     "ols_surrogate_gengamma_log_c_scatter.png"),
        ("log_scale", "ols_surrogate_gengamma_log_scale_scatter.png"),
    ]):
        reg_best_gg = LinearRegression()
        reg_best_gg.fit(X_gg_best, gg_log_params_keep[:, param_idx])
        ols_pred = reg_best_gg.predict(X_gg_best)
        net_vals = gg_log_params_keep[:, param_idx]
        r_val = float(np.corrcoef(ols_pred, net_vals)[0, 1])

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(ols_pred, net_vals, alpha=0.3, s=5, rasterized=True)
        lo = min(ols_pred.min(), net_vals.min())
        hi = max(ols_pred.max(), net_vals.max())
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="y = x")
        ax.set_xlabel(f"OLS {param_name}")
        ax.set_ylabel(f"Network {param_name}")
        ax.set_title(
            f"Best OLS combination (gengamma) — {param_name}\n"
            f"combo={gg_best_combo_int} (binary {gg_best_combo_int:07b})  "
            f"Pearson r = {r_val:.4f}"
        )
        ax.legend()
        fig.tight_layout()
        scatter_path = os.path.join(args.outdir, scatter_fname)
        fig.savefig(scatter_path, dpi=300)
        plt.close(fig)
        print(f"fit_ols_surrogate (gengamma): scatter plot saved to {scatter_path}")

    # ------------------------------------------------------------------
    # G8.  Build human-readable linear combination descriptions
    # ------------------------------------------------------------------
    def _build_linear_combo(feature_sel: list, coefs: list, intercept: float) -> str:
        terms = [f"{c:+.6f} * {fn}" for c, fn in zip(coefs, feature_sel)]
        return " ".join(terms) + f" {intercept:+.6f}"

    final_regs_gg = []
    for param_idx in range(3):
        reg_f = LinearRegression()
        reg_f.fit(X_gg_best, gg_log_params_keep[:, param_idx])
        final_regs_gg.append(reg_f)

    linear_combinations = {
        "log_a": _build_linear_combo(
            gg_best_feat_sel,
            final_regs_gg[0].coef_.tolist(),
            float(final_regs_gg[0].intercept_),
        ),
        "log_c": _build_linear_combo(
            gg_best_feat_sel,
            final_regs_gg[1].coef_.tolist(),
            float(final_regs_gg[1].intercept_),
        ),
        "log_scale": _build_linear_combo(
            gg_best_feat_sel,
            final_regs_gg[2].coef_.tolist(),
            float(final_regs_gg[2].intercept_),
        ),
    }

    # ------------------------------------------------------------------
    # G9.  Save JSON
    # ------------------------------------------------------------------
    gg_top5 = [
        {
            "combo_int":        r[0],
            "feature_selection": r[1],
            "mean_ll":           r[2],
            "coef_log_a":        r[3],
            "intercept_log_a":   r[4],
            "coef_log_c":        r[5],
            "intercept_log_c":   r[6],
            "coef_log_scale":    r[7],
            "intercept_log_scale": r[8],
        }
        for r in gg_combo_results[:5]
    ]

    gg_output = {
        "description": (
            "OLS linear surrogate for the gengamma MLP network obtained via "
            "exhaustive 2^7 feature-subset search. For each of the 7 physical "
            "variables one of {raw, log} was chosen to maximise the mean "
            "log-likelihood of a generalised-gamma distribution whose parameters "
            "are predicted by three independent OLS regressions on the 7 selected "
            "standardised features."
        ),
        "feature_names_full": feature_names,
        "var_pairs":    [list(p) for p in VAR_PAIRS],
        "x_mean":       gg_x_mean.tolist(),
        "x_scale":      gg_x_scale.tolist(),
        "y_mean":       gg_y_mean.tolist(),
        "y_scale":      gg_y_scale.tolist(),
        "network_mean_ll": gg_network_mean_ll,
        "trim_keep_frac":  trim_keep_frac,
        "n_cells_total":   N,
        "n_cells_kept":    gg_k_keep,
        "best_combo": {
            "combo_int":           gg_best[0],
            "feature_selection":   gg_best[1],
            "mean_ll":             gg_best[2],
            "coef_log_a":          gg_best[3],
            "intercept_log_a":     gg_best[4],
            "coef_log_c":          gg_best[5],
            "intercept_log_c":     gg_best[6],
            "coef_log_scale":      gg_best[7],
            "intercept_log_scale": gg_best[8],
        },
        "top5": gg_top5,
        "linear_combinations": linear_combinations,
    }

    gg_out_path = os.path.join(args.outdir, "gengamma_ols_surrogate.json")
    with open(gg_out_path, "w") as fh:
        json.dump(gg_output, fh, indent=2)
    print(f"\nfit_ols_surrogate (gengamma): results saved to {gg_out_path}")

    # ------------------------------------------------------------------
    # Per-cell LL on ALL cells for both OLS surrogates
    # ------------------------------------------------------------------
    # Resolve display names (same logic as in train())
    if args.names is not None and len(args.names) == len(args.datasets):
        ds_names = list(args.names)
    else:
        ds_names = list(args.datasets)

    ln_ols_rows: List[dict] = []
    gg_ols_rows: List[dict] = []

    for i, path in enumerate(args.datasets):
        ds_display = ds_names[i]
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        ln_ols_rows.extend(_compute_lasso_per_cell_ll(
            obs_n, ds_display, best_col_indices, x_mean, x_scale,
            np.array(best[3]), best[4],
            np.array(best[5]), best[6],
            alpha_cap, col_name="ll_cell_lognormal_ols",
        ))
        gg_ols_rows.extend(_compute_gengamma_ols_per_cell_ll(
            obs_n, ds_display,
            gg_best_col_indices, gg_x_mean, gg_x_scale,
            np.array(gg_best[3]), gg_best[4],
            np.array(gg_best[5]), gg_best[6],
            np.array(gg_best[7]), gg_best[8],
            alpha_cap,
        ))

    combined_csv = os.path.join(args.outdir, "cell_ll_combined.csv")
    if os.path.exists(combined_csv):
        df_existing = pd.read_csv(combined_csv)
        df_ln_ols = pd.DataFrame(ln_ols_rows)
        df_gg_ols = pd.DataFrame(gg_ols_rows)
        df_updated = df_existing.merge(
            df_ln_ols[["dataset", "lineage_idx", "cell_idx", "ll_cell_lognormal_ols"]],
            on=["dataset", "lineage_idx", "cell_idx"], how="left",
        ).merge(
            df_gg_ols[["dataset", "lineage_idx", "cell_idx", "ll_cell_gengamma_ols"]],
            on=["dataset", "lineage_idx", "cell_idx"], how="left",
        )
        df_updated.to_csv(combined_csv, index=False)
        print(f"fit_ols_surrogate: updated {combined_csv} with OLS per-cell LL columns.")
    else:
        print(
            f"[WARN fit_ols_surrogate] {combined_csv} not found; "
            "skipping per-cell LL CSV update."
        )

    return output


# ---------------------------------------------------------------------------
# Global log-normal fit
# ---------------------------------------------------------------------------

def fit_global_lognormal(args):
    """Fit a single global log-normal distribution to all normalised T values.

    Pools dimensionless cell division times T from all datasets in
    ``args.datasets``, optionally using balanced-sampling weights
    (``args.balanced_sampling``), fits a weighted MLE log-normal, computes the
    analytical and empirical mean log-likelihoods, saves a JSON summary and a
    diagnostic plot.

    Parameters
    ----------
    args : argparse.Namespace
        Must supply ``args.datasets``, ``args.outdir``, ``args.alpha_cap``, and
        ``args.balanced_sampling``.
    """
    from scipy import stats as scipy_stats

    os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1.  Load all datasets
    # ------------------------------------------------------------------
    T_parts: List[np.ndarray] = []
    n_cells_per_dataset: dict = {}
    for path in args.datasets:
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        _X_i, T_i = extract_cells(obs_n, alpha_cap=args.alpha_cap)
        if T_i.shape[0] == 0:
            print(f"[WARN fit_global_lognormal] No valid cells in {path}, skipping.")
            n_cells_per_dataset[path] = 0
            continue
        T_parts.append(T_i)
        n_cells_per_dataset[path] = int(T_i.shape[0])

    if not T_parts:
        raise RuntimeError("fit_global_lognormal: no valid cells found in any dataset.")

    # ------------------------------------------------------------------
    # 2.  Balanced-sampling weights
    # ------------------------------------------------------------------
    n_datasets = len(T_parts)
    T_all = np.concatenate(T_parts, axis=0)
    N = T_all.shape[0]

    if args.balanced_sampling and n_datasets > 1:
        weights_parts = []
        for T_i in T_parts:
            n_i = T_i.shape[0]
            weights_parts.append(np.full(n_i, 1.0 / n_i, dtype=np.float64))
        w = np.concatenate(weights_parts, axis=0)
        w = w / w.sum()
    else:
        w = np.full(N, 1.0 / N, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3.  Weighted MLE of log-normal parameters
    # ------------------------------------------------------------------
    s = np.log(T_all)
    mu_hat = float(np.sum(w * s))
    sigma_hat = float(np.sqrt(np.sum(w * (s - mu_hat) ** 2)))

    # ------------------------------------------------------------------
    # 4.  Analytical mean log-likelihood
    # ------------------------------------------------------------------
    analytical_mean_ll = float(
        -mu_hat - 0.5 - 0.5 * math.log(2.0 * math.pi) - math.log(sigma_hat)
    )

    # ------------------------------------------------------------------
    # 5.  Empirical (weighted) mean log-likelihood
    # ------------------------------------------------------------------
    log_pdf = (
        -np.log(T_all)
        - 0.5 * math.log(2.0 * math.pi)
        - math.log(sigma_hat)
        - 0.5 * ((s - mu_hat) / sigma_hat) ** 2
    )
    empirical_mean_ll = float(np.sum(w * log_pdf))
    diff = analytical_mean_ll - empirical_mean_ll
    print(f"  [sanity] analytical - empirical = {diff:.6g}")

    # ------------------------------------------------------------------
    # 6.  Output JSON
    # ------------------------------------------------------------------
    output = {
        "description": (
            "Global log-normal fit to all normalised (dimensionless) cell division "
            "times T, pooled across datasets with balanced-sampling weights."
        ),
        "n_datasets": int(n_datasets),
        "n_cells_per_dataset": n_cells_per_dataset,
        "n_cells_total": int(N),
        "balanced_sampling": bool(args.balanced_sampling),
        "mu_hat": float(mu_hat),
        "sigma_hat": float(sigma_hat),
        "analytical_mean_log_likelihood": float(analytical_mean_ll),
        "empirical_mean_log_likelihood": float(empirical_mean_ll),
        "analytical_minus_empirical": float(diff),
        "analytical_formula": (
            "E[log p(T)] = -mu_hat - 0.5 - 0.5*log(2*pi) - log(sigma_hat)"
            "   [exact for T ~ LogNormal(mu_hat, sigma_hat)]"
        ),
    }
    json_path = os.path.join(args.outdir, "global_lognormal_fit.json")
    with open(json_path, "w") as fh:
        json.dump(output, fh, indent=2)

    # ------------------------------------------------------------------
    # 7.  Diagnostic plot
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Left: histogram of log(T) with fitted Normal PDF
    ax = axes[0]
    ax.hist(s, weights=w * N, bins=50, density=True, alpha=0.6, label="log(T)")
    t_grid = np.linspace(s.min(), s.max(), 300)
    ax.plot(t_grid, scipy_stats.norm.pdf(t_grid, loc=mu_hat, scale=sigma_hat), "r-",
            label=f"N({mu_hat:.3f}, {sigma_hat:.3f}²)")
    ax.set_title("log(T) histogram with fitted Normal")
    ax.set_xlabel("log(T)")
    ax.set_ylabel("Density")
    ax.legend()

    # Middle: histogram of T with fitted log-normal PDF
    ax = axes[1]
    ax.hist(T_all, weights=w * N, bins=50, density=True, alpha=0.6, label="T")
    T_grid = np.linspace(T_all.min(), T_all.max(), 300)
    # scipy lognorm: shape=sigma, scale=exp(mu)
    ln_pdf = scipy_stats.lognorm.pdf(T_grid, s=sigma_hat, scale=math.exp(mu_hat))
    ax.plot(T_grid, ln_pdf, "r-", label=f"LogNormal({mu_hat:.3f}, {sigma_hat:.3f})")
    ax.set_title("T histogram with fitted Log-Normal")
    ax.set_xlabel("T")
    ax.set_ylabel("Density")
    ax.legend()

    # Right: per-cell log p(T) distribution
    ax = axes[2]
    ax.hist(log_pdf, weights=w * N, bins=50, density=True, alpha=0.6,
            label="per-cell log p(T)")
    ax.axvline(analytical_mean_ll, color="r", linestyle="--",
               label=f"Analytical mean = {analytical_mean_ll:.4f}")
    ax.axvline(empirical_mean_ll, color="b", linestyle=":",
               label=f"Empirical mean = {empirical_mean_ll:.4f}")
    ax.set_title("Per-cell log p(T) distribution")
    ax.set_xlabel("log p(T)")
    ax.set_ylabel("Density")
    ax.legend()

    fig.tight_layout()
    plot_path = os.path.join(args.outdir, "global_lognormal_fit.png")
    fig.savefig(plot_path)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 8.  Console output
    # ------------------------------------------------------------------
    print("=== Global Log-Normal Fit ===")
    print(
        f"Datasets: {n_datasets} | Total cells: {N} | "
        f"Balanced sampling: {args.balanced_sampling}"
    )
    print(f"Fitted mu_hat    = {mu_hat}")
    print(f"Fitted sigma_hat = {sigma_hat}")
    print()
    print(f"Analytical mean log-likelihood  = {analytical_mean_ll}")
    print(
        "  (exact formula: -mu_hat - 0.5 - 0.5*log(2*pi) - log(sigma_hat))"
    )
    print(
        f"Empirical mean log-likelihood   = {empirical_mean_ll}"
        f"  (evaluated at observed T)"
    )
    print(f"Difference (analytical - empirical) = {diff}")
    print()
    print(f"Results saved to {args.outdir}/global_lognormal_fit.json")
    print(f"Plot saved to   {args.outdir}/global_lognormal_fit.png")

    return output


# ---------------------------------------------------------------------------
# Permutation sensitivity analysis
# ---------------------------------------------------------------------------

def permutation_sensitivity(args):
    """Measure how much the log-normal network relies on each of the 5 basic
    input features via feature permutation.

    For each basic feature the function:

    1. Randomly permutes that feature's values across all cells (replacing each
       cell's value with a value drawn from a different randomly selected cell).
    2. Recalculates all derived features that depend on the permuted feature so
       that the rest of the feature vector remains internally consistent.
    3. Evaluates the trained network on the permuted data and records the mean
       per-cell log-likelihood.
    4. Reports sensitivity as ``baseline_ll - permuted_ll``.

    This is repeated ``args.sensitivity_trials`` times per feature and the
    mean across trials is used for robustness.

    Feature layout (14 columns)
    ----------------------------
    idx  name
     0   f
     1   xb_norm
     2   alpha
     3   log_f
     4   log_xb_norm
     5   log_alpha
     6   xb_prev_norm
     7   log_xb_prev_norm
     8   xd_prev_norm         = xb_norm / f
     9   log_xd_prev_norm
    10   alpha_prev           = log(xd_prev_norm / xb_prev_norm) / T_prev
    11   log_alpha_prev
    12   T_prev
    13   log_T_prev

    Parameters
    ----------
    args : argparse.Namespace
        Must supply ``args.outdir``, ``args.datasets``, ``args.alpha_cap``,
        ``args.batch_size``, ``args.sensitivity_trials``, and ``args.seed``.
    """
    model_path  = os.path.join(args.outdir, "model_lognormal_full_14features.pt")
    scaler_path = os.path.join(args.outdir, "scalers_lognormal_full_14features.npz")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Log-normal model checkpoint not found: {model_path}\n"
            "Run train(args) first to train and save the log-normal network."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Log-normal scaler file not found: {scaler_path}\n"
            "Run train(args) first to train and save the log-normal network."
        )

    os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1.  Load the trained network and its scalers
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(model_path, map_location=device)
    model = MLP(
        in_dim=ckpt.get("in_dim", 14),
        hidden_sizes=ckpt.get("hidden_sizes", (64, 32, 32)),
        head_hidden=ckpt.get("head_hidden", 32),
        dropout=ckpt.get("dropout", 0.0),
        out_dim=ckpt.get("out_dim", 2),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    scalers  = np.load(scaler_path)
    x_mean_t  = torch.tensor(scalers["x_mean"].astype(np.float32),  device=device)
    x_scale_t = torch.tensor(scalers["x_scale"].astype(np.float32), device=device)
    y_mean_t  = torch.tensor(scalers["y_mean"].astype(np.float32),  device=device)
    y_scale_t = torch.tensor(scalers["y_scale"].astype(np.float32), device=device)

    # ------------------------------------------------------------------
    # 2.  Load all datasets and build the full feature matrix
    # ------------------------------------------------------------------
    alpha_cap  = getattr(args, "alpha_cap", 50.0)
    batch_size = getattr(args, "batch_size", 512)

    X_parts: List[np.ndarray] = []
    T_parts: List[np.ndarray] = []
    for path in args.datasets:
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        X_i, T_i = extract_cells(obs_n, alpha_cap=alpha_cap)
        if X_i.shape[0] == 0:
            print(f"[WARN permutation_sensitivity] No valid cells in {path}, skipping.")
            continue
        X_parts.append(X_i)
        T_parts.append(T_i)

    if not X_parts:
        raise RuntimeError("permutation_sensitivity: no valid cells found in any dataset.")

    X     = np.concatenate(X_parts, axis=0).astype(np.float64)   # (N, 14)
    T_all = np.concatenate(T_parts, axis=0).astype(np.float64)   # (N,)
    N     = X.shape[0]
    n_cells_total = N
    print(f"permutation_sensitivity: total cells = {N}")

    # Save full data before lognormal-based trimming for use in gengamma section
    X_full_pretrim    = X.copy()
    T_all_full_pretrim = T_all.copy()

    # ------------------------------------------------------------------
    # 2b. Apply network-based trimming (mirrors trim_keep_frac in train())
    # ------------------------------------------------------------------
    trim_keep_frac = getattr(args, "trim_keep_frac", 1.0)
    _trim_all_log_params: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            X_batch = torch.tensor(
                X[start : start + batch_size], dtype=torch.float32, device=device
            )
            X_scaled = (X_batch - x_mean_t) / x_scale_t
            yhat = model(X_scaled)
            lp = yhat * y_scale_t + y_mean_t
            lp = torch.clamp(lp, min=-10.0, max=10.0)
            _trim_all_log_params.append(lp.cpu().numpy())
    _trim_log_params = np.concatenate(_trim_all_log_params, axis=0)  # (N, 2)
    _mu_ln_net    = torch.tensor(_trim_log_params[:, 0], dtype=torch.float32)
    _sigma_ln_net = torch.tensor(np.exp(_trim_log_params[:, 1]), dtype=torch.float32)
    _T_tensor     = torch.tensor(T_all, dtype=torch.float32)
    _network_ll_per_cell = lognormal_logpdf(_T_tensor, _mu_ln_net, _sigma_ln_net).numpy()
    k_keep = max(1, int(N * trim_keep_frac))
    _sorted_ll_idx = np.argsort(_network_ll_per_cell)[::-1]   # descending order
    keep_idx       = np.sort(_sorted_ll_idx[:k_keep])          # keep original order
    X     = X[keep_idx]
    T_all = T_all[keep_idx]
    N     = X.shape[0]
    print(
        f"permutation_sensitivity: trim_keep_frac={trim_keep_frac:.3f} → "
        f"keeping {N}/{n_cells_total} cells (discarding {n_cells_total - N} with lowest network LL)"
    )

    # ------------------------------------------------------------------
    # 3.  Helper: compute mean log-likelihood for an arbitrary X matrix
    # ------------------------------------------------------------------
    T_t = torch.tensor(T_all, dtype=torch.float32)

    def _mean_ll(X_feat: np.ndarray) -> float:
        """Return mean per-cell log-likelihood under the log-normal network."""
        all_log_params: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, N, batch_size):
                X_batch = torch.tensor(
                    X_feat[start : start + batch_size], dtype=torch.float32, device=device
                )
                X_scaled = (X_batch - x_mean_t) / x_scale_t
                yhat      = model(X_scaled)
                log_params = yhat * y_scale_t + y_mean_t
                log_params = torch.clamp(log_params, min=-10.0, max=10.0)
                all_log_params.append(log_params.cpu().numpy())
        log_params = np.concatenate(all_log_params, axis=0)   # (N, 2)
        mu_ln    = torch.tensor(log_params[:, 0], dtype=torch.float32)
        sigma_ln = torch.tensor(np.exp(log_params[:, 1]), dtype=torch.float32)
        return float(lognormal_logpdf(T_t, mu_ln, sigma_ln).mean().item())

    # ------------------------------------------------------------------
    # 4.  Baseline log-likelihood
    # ------------------------------------------------------------------
    baseline_ll = _mean_ll(X)
    print(f"permutation_sensitivity: baseline mean log-likelihood = {baseline_ll:.6f}")

    # ------------------------------------------------------------------
    # 5.  Permutation loop
    # ------------------------------------------------------------------
    # Basic feature → column index in the 14-feature vector
    BASIC_FEATURES: List[Tuple[str, int]] = [
        ("f",            0),
        ("xb_norm",      1),
        ("alpha",        2),
        ("xb_prev_norm", 6),
        ("T_prev",       12),
    ]

    n_trials = getattr(args, "sensitivity_trials", 10)
    rng      = np.random.default_rng(getattr(args, "seed", 42))

    sensitivities: Dict[str, float] = {}

    for feat_name, feat_col in BASIC_FEATURES:
        trial_lls: List[float] = []
        for _trial in range(n_trials):
            X_perm = X.copy()

            # --- permute the target basic feature ---
            perm_idx = rng.permutation(N)
            X_perm[:, feat_col] = X[perm_idx, feat_col]

            # --- aliases into the (already permuted) columns ---
            f_col       = X_perm[:, 0]   # f
            xb_col      = X_perm[:, 1]   # xb_norm
            alpha_col   = X_perm[:, 2]   # alpha
            xb_prev_col = X_perm[:, 6]   # xb_prev_norm
            xd_prev_col = X_perm[:, 8]   # xd_prev_norm  (may be stale)
            T_prev_col  = X_perm[:, 12]  # T_prev

            # --- recalculate derived features that depend on the permuted one ---
            if feat_name == "f":
                # log_f (col 3)
                f_safe = np.maximum(f_col, 1e-8)
                X_perm[:, 3] = np.log(f_safe)
                # xd_prev_norm = xb_norm / f  (col 8 & 9)
                xd_prev_new = np.maximum(xb_col / f_safe, 1e-8)
                X_perm[:, 8] = xd_prev_new
                X_perm[:, 9] = np.log(xd_prev_new)
                # alpha_prev = log(xd_prev / xb_prev) / T_prev  (col 10 & 11)
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                T_prev_safe  = np.maximum(T_prev_col,  1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_new / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            elif feat_name == "xb_norm":
                # log_xb_norm (col 4)
                xb_safe = np.maximum(xb_col, 1e-8)
                X_perm[:, 4] = np.log(xb_safe)
                # xd_prev_norm = xb_norm / f  (col 8 & 9)
                f_safe = np.maximum(f_col, 1e-8)
                xd_prev_new = np.maximum(xb_safe / f_safe, 1e-8)
                X_perm[:, 8] = xd_prev_new
                X_perm[:, 9] = np.log(xd_prev_new)
                # alpha_prev  (col 10 & 11)
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                T_prev_safe  = np.maximum(T_prev_col,  1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_new / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            elif feat_name == "alpha":
                # log_alpha (col 5) — no further derived features depend on alpha
                alpha_safe = np.maximum(alpha_col, 1e-8)
                X_perm[:, 5] = np.log(alpha_safe)

            elif feat_name == "xb_prev_norm":
                # log_xb_prev_norm (col 7)
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                X_perm[:, 7] = np.log(xb_prev_safe)
                # alpha_prev  (col 10 & 11)
                xd_prev_safe = np.maximum(xd_prev_col, 1e-8)
                T_prev_safe  = np.maximum(T_prev_col,  1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            elif feat_name == "T_prev":
                # log_T_prev (col 13)
                T_prev_safe = np.maximum(T_prev_col, 1e-8)
                X_perm[:, 13] = np.log(T_prev_safe)
                # alpha_prev  (col 10 & 11)
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                xd_prev_safe = np.maximum(xd_prev_col, 1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            trial_lls.append(_mean_ll(X_perm))

        mean_perm_ll = float(np.mean(trial_lls))
        sensitivity  = baseline_ll - mean_perm_ll
        sensitivities[feat_name] = sensitivity
        print(
            f"  {feat_name:20s}: perm_ll={mean_perm_ll:.6f}  "
            f"sensitivity={sensitivity:+.6f}"
        )

    # ------------------------------------------------------------------
    # 6.  Print summary
    # ------------------------------------------------------------------
    print(f"\nPermutation Sensitivity Analysis (Log-normal Network)")
    print(f"Baseline mean log-likelihood : {baseline_ll:.6f}")
    print(f"Trials per feature           : {n_trials}")
    print(f"\nFeature sensitivities (sorted, higher → network relies more on feature):")
    for feat_name, sens in sorted(sensitivities.items(), key=lambda kv: -kv[1]):
        print(f"  {feat_name:20s}: {sens:+.6f}")

    # ------------------------------------------------------------------
    # 7.  Save JSON results
    # ------------------------------------------------------------------
    results = {
        "baseline_ll":    baseline_ll,
        "n_cells_total":  n_cells_total,
        "n_cells_kept":   N,
        "n_cells":        N,              # backward-compatible alias for n_cells_kept
        "trim_keep_frac": trim_keep_frac,
        "n_trials":       n_trials,
        "sensitivities":  sensitivities,
    }
    json_path = os.path.join(args.outdir, "sensitivity_results.json")
    with open(json_path, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nSensitivity results saved to {json_path}")

    # ------------------------------------------------------------------
    # 8.  Bar-chart visualization
    # ------------------------------------------------------------------
    feat_order = [name for name, _ in BASIC_FEATURES]
    sens_values = [sensitivities[n] for n in feat_order]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0" if v >= 0 else "#DD8452" for v in sens_values]
    bars = ax.bar(feat_order, sens_values, color=colors, edgecolor="black", linewidth=0.7)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Basic input feature", fontsize=12)
    ax.set_ylabel("Sensitivity  (baseline LL − permuted LL)", fontsize=12)
    ax.set_title(
        f"Log-normal network: permutation sensitivity\n"
        f"(baseline LL = {baseline_ll:.4f}, {n_trials} trial(s) per feature)",
        fontsize=11,
    )
    for bar, val in zip(bars, sens_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.002 * max(abs(min(sens_values, key=abs)), 1),
            f"{val:+.4f}",
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    plot_path = os.path.join(args.outdir, "sensitivity_plot.png")
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"Sensitivity plot saved to {plot_path}")

    # ==================================================================
    # PART 2:  Gengamma network permutation sensitivity
    # ==================================================================
    gg_model_path  = os.path.join(args.outdir, "fptd_real_model.pt")
    gg_scaler_path = os.path.join(args.outdir, "fptd_real_scalers.npz")

    if not os.path.exists(gg_model_path) or not os.path.exists(gg_scaler_path):
        print(
            "[WARN permutation_sensitivity] gengamma model/scaler not found; "
            "skipping gengamma permutation sensitivity analysis."
        )
        return sensitivities

    # ------------------------------------------------------------------
    # GS1.  Load the gengamma network and its scalers
    # ------------------------------------------------------------------
    gg_ckpt = torch.load(gg_model_path, map_location=device)
    gg_model = MLP(
        in_dim=gg_ckpt.get("in_dim", 14),
        hidden_sizes=gg_ckpt.get("hidden_sizes", (64, 32, 32)),
        head_hidden=gg_ckpt.get("head_hidden", 32),
        dropout=gg_ckpt.get("dropout", 0.0),
        out_dim=gg_ckpt.get("out_dim", 3),
    ).to(device)
    gg_model.load_state_dict(gg_ckpt["state_dict"])
    gg_model.eval()

    gg_scalers    = np.load(gg_scaler_path)
    gg_x_mean_t   = torch.tensor(gg_scalers["x_mean"].astype(np.float32),  device=device)
    gg_x_scale_t  = torch.tensor(gg_scalers["x_scale"].astype(np.float32), device=device)
    gg_y_mean_t   = torch.tensor(gg_scalers["y_mean"].astype(np.float32),  device=device)
    gg_y_scale_t  = torch.tensor(gg_scalers["y_scale"].astype(np.float32), device=device)

    # ------------------------------------------------------------------
    # GS2.  Apply gengamma-based trimming to the full pre-trim data
    # ------------------------------------------------------------------
    gg_N_total = X_full_pretrim.shape[0]
    _gg_trim_log_params: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, gg_N_total, batch_size):
            X_batch = torch.tensor(
                X_full_pretrim[start : start + batch_size],
                dtype=torch.float32, device=device,
            )
            X_scaled = (X_batch - gg_x_mean_t) / gg_x_scale_t
            yhat = gg_model(X_scaled)
            lp   = yhat * gg_y_scale_t + gg_y_mean_t
            lp   = torch.clamp(lp, min=-10.0, max=10.0)
            _gg_trim_log_params.append(lp.cpu().numpy())

    _gg_log_params_full = np.concatenate(_gg_trim_log_params, axis=0)  # (gg_N_total, 3)
    _gg_ll_full = gengamma_logpdf(
        torch.tensor(T_all_full_pretrim, dtype=torch.float32),
        torch.tensor(np.exp(_gg_log_params_full[:, 0]), dtype=torch.float32),
        torch.tensor(np.exp(_gg_log_params_full[:, 1]), dtype=torch.float32),
        torch.tensor(np.exp(_gg_log_params_full[:, 2]), dtype=torch.float32),
    ).numpy()

    gg_k_keep = max(1, int(gg_N_total * trim_keep_frac))
    _gg_sorted_idx = np.argsort(_gg_ll_full)[::-1]
    gg_keep_idx    = np.sort(_gg_sorted_idx[:gg_k_keep])

    gg_X     = X_full_pretrim[gg_keep_idx]
    gg_T_all = T_all_full_pretrim[gg_keep_idx]
    gg_N     = gg_X.shape[0]
    print(
        f"permutation_sensitivity (gengamma): trim_keep_frac={trim_keep_frac:.3f} → "
        f"keeping {gg_N}/{gg_N_total} cells "
        f"(discarding {gg_N_total - gg_N} with lowest network LL)"
    )

    # ------------------------------------------------------------------
    # GS3.  Helper: compute mean LL for an arbitrary X matrix (gengamma)
    # ------------------------------------------------------------------
    gg_T_t = torch.tensor(gg_T_all, dtype=torch.float32)

    def _gg_mean_ll(X_feat: np.ndarray) -> float:
        """Return mean per-cell log-likelihood under the gengamma network."""
        all_lp: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, gg_N, batch_size):
                X_b = torch.tensor(
                    X_feat[start : start + batch_size],
                    dtype=torch.float32, device=device,
                )
                X_sc = (X_b - gg_x_mean_t) / gg_x_scale_t
                yhat = gg_model(X_sc)
                lp   = yhat * gg_y_scale_t + gg_y_mean_t
                lp   = torch.clamp(lp, min=-10.0, max=10.0)
                all_lp.append(lp.cpu().numpy())
        lp_full = np.concatenate(all_lp, axis=0)   # (gg_N, 3)
        return float(gengamma_logpdf(
            gg_T_t,
            torch.tensor(np.exp(lp_full[:, 0]), dtype=torch.float32),
            torch.tensor(np.exp(lp_full[:, 1]), dtype=torch.float32),
            torch.tensor(np.exp(lp_full[:, 2]), dtype=torch.float32),
        ).mean().item())

    # ------------------------------------------------------------------
    # GS4.  Baseline log-likelihood (gengamma)
    # ------------------------------------------------------------------
    gg_baseline_ll = _gg_mean_ll(gg_X)
    print(
        f"permutation_sensitivity (gengamma): "
        f"baseline mean log-likelihood = {gg_baseline_ll:.6f}"
    )

    # ------------------------------------------------------------------
    # GS5.  Permutation loop (gengamma)
    # ------------------------------------------------------------------
    gg_sensitivities: Dict[str, float] = {}
    gg_rng = np.random.default_rng(getattr(args, "seed", 42))

    for feat_name, feat_col in BASIC_FEATURES:
        trial_lls: List[float] = []
        for _trial in range(n_trials):
            X_perm = gg_X.copy()

            perm_idx = gg_rng.permutation(gg_N)
            X_perm[:, feat_col] = gg_X[perm_idx, feat_col]

            f_col       = X_perm[:, 0]
            xb_col      = X_perm[:, 1]
            xb_prev_col = X_perm[:, 6]
            xd_prev_col = X_perm[:, 8]
            T_prev_col  = X_perm[:, 12]

            if feat_name == "f":
                f_safe = np.maximum(f_col, 1e-8)
                X_perm[:, 3] = np.log(f_safe)
                xd_prev_new = np.maximum(xb_col / f_safe, 1e-8)
                X_perm[:, 8] = xd_prev_new
                X_perm[:, 9] = np.log(xd_prev_new)
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                T_prev_safe  = np.maximum(T_prev_col,  1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_new / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            elif feat_name == "xb_norm":
                xb_safe = np.maximum(xb_col, 1e-8)
                X_perm[:, 4] = np.log(xb_safe)
                f_safe = np.maximum(f_col, 1e-8)
                xd_prev_new = np.maximum(xb_safe / f_safe, 1e-8)
                X_perm[:, 8] = xd_prev_new
                X_perm[:, 9] = np.log(xd_prev_new)
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                T_prev_safe  = np.maximum(T_prev_col,  1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_new / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            elif feat_name == "alpha":
                alpha_safe = np.maximum(X_perm[:, 2], 1e-8)
                X_perm[:, 5] = np.log(alpha_safe)

            elif feat_name == "xb_prev_norm":
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                X_perm[:, 7] = np.log(xb_prev_safe)
                xd_prev_safe = np.maximum(xd_prev_col, 1e-8)
                T_prev_safe  = np.maximum(T_prev_col,  1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            elif feat_name == "T_prev":
                T_prev_safe = np.maximum(T_prev_col, 1e-8)
                X_perm[:, 13] = np.log(T_prev_safe)
                xb_prev_safe = np.maximum(xb_prev_col, 1e-8)
                xd_prev_safe = np.maximum(xd_prev_col, 1e-8)
                alpha_prev_new = np.clip(
                    np.log(xd_prev_safe / xb_prev_safe) / T_prev_safe,
                    1e-8, alpha_cap,
                )
                X_perm[:, 10] = alpha_prev_new
                X_perm[:, 11] = np.log(alpha_prev_new)

            trial_lls.append(_gg_mean_ll(X_perm))

        gg_mean_perm_ll = float(np.mean(trial_lls))
        gg_sensitivity  = gg_baseline_ll - gg_mean_perm_ll
        gg_sensitivities[feat_name] = gg_sensitivity
        print(
            f"  (gengamma) {feat_name:20s}: perm_ll={gg_mean_perm_ll:.6f}  "
            f"sensitivity={gg_sensitivity:+.6f}"
        )

    # ------------------------------------------------------------------
    # GS6.  Print summary (gengamma)
    # ------------------------------------------------------------------
    print(f"\nPermutation Sensitivity Analysis (Gengamma Network)")
    print(f"Baseline mean log-likelihood : {gg_baseline_ll:.6f}")
    print(f"Trials per feature           : {n_trials}")
    print(f"\nFeature sensitivities (sorted, higher → network relies more on feature):")
    for feat_name, sens in sorted(gg_sensitivities.items(), key=lambda kv: -kv[1]):
        print(f"  {feat_name:20s}: {sens:+.6f}")

    # ------------------------------------------------------------------
    # GS7.  Save JSON results (gengamma)
    # ------------------------------------------------------------------
    gg_results = {
        "baseline_ll":    gg_baseline_ll,
        "n_cells_total":  gg_N_total,
        "n_cells_kept":   gg_N,
        "n_cells":        gg_N,
        "trim_keep_frac": trim_keep_frac,
        "n_trials":       n_trials,
        "sensitivities":  gg_sensitivities,
    }
    gg_json_path = os.path.join(args.outdir, "sensitivity_results_gengamma.json")
    with open(gg_json_path, "w") as fp:
        json.dump(gg_results, fp, indent=2)
    print(f"\nSensitivity results (gengamma) saved to {gg_json_path}")

    # ------------------------------------------------------------------
    # GS8.  Bar-chart visualization (gengamma)
    # ------------------------------------------------------------------
    gg_feat_order  = [name for name, _ in BASIC_FEATURES]
    gg_sens_values = [gg_sensitivities[n] for n in gg_feat_order]

    fig_gg, ax_gg = plt.subplots(figsize=(8, 5))
    gg_colors = ["#4C72B0" if v >= 0 else "#DD8452" for v in gg_sens_values]
    gg_bars = ax_gg.bar(
        gg_feat_order, gg_sens_values,
        color=gg_colors, edgecolor="black", linewidth=0.7,
    )
    ax_gg.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax_gg.set_xlabel("Basic input feature", fontsize=12)
    ax_gg.set_ylabel("Sensitivity  (baseline LL − permuted LL)", fontsize=12)
    ax_gg.set_title(
        f"Gengamma network: permutation sensitivity\n"
        f"(baseline LL = {gg_baseline_ll:.4f}, {n_trials} trial(s) per feature)",
        fontsize=11,
    )
    for bar, val in zip(gg_bars, gg_sens_values):
        ax_gg.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.002 * max(max(map(abs, gg_sens_values), default=0), 1),
            f"{val:+.4f}",
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    gg_plot_path = os.path.join(args.outdir, "sensitivity_plot_gengamma.png")
    fig_gg.savefig(gg_plot_path, dpi=120)
    plt.close(fig_gg)
    print(f"Sensitivity plot (gengamma) saved to {gg_plot_path}")

    return sensitivities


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
    
    parser.add_argument(
        "--ols",
        action="store_true",
        help="Fit OLS surrogates via exhaustive 2^7 feature-subset search after training.",
    )
    parser.add_argument(
        "--fit_global_lognormal",
        action="store_true",
        help="Fit a global log-normal to all normalised T values and compute mean log-likelihood.",
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help=(
            "Run permutation sensitivity analysis on the trained log-normal network. "
            "Measures how much the network relies on each of the 5 basic input features "
            "by comparing baseline log-likelihood with permuted log-likelihood."
        ),
    )
    parser.add_argument(
        "--sensitivity-trials",
        type=int,
        default=10,
        dest="sensitivity_trials",
        help=(
            "Number of random permutation trials per feature for the sensitivity analysis. "
            "Results are averaged across trials for robustness. Default: 10"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
        
    if args.ols:
        fit_ols_surrogate(args)
        fit_lasso_surrogate(args)
    if args.fit_global_lognormal:
        fit_global_lognormal(args)
    if args.sensitivity:
        permutation_sensitivity(args)
