#!/usr/bin/env python3
"""ml_estimation.py (direct gengamma a,c,scale)

Per-lineage maximum-likelihood identification of division mechanism (sizer vs adder)
using neural surrogate models for the OU first-passage-time density (FPTD).

This version assumes the trained surrogate networks output SciPy-style generalized-gamma
parameters (a, c, scale) in log-space: (log a, log c, log scale).
This removes the trigamma-inversion step used by the older (mu_log, sigma2_log, p)
parameterization and is substantially more numerically stable.

Key features
------------
1) Loads synthetic lineage datasets saved as .pt/.pkl dictionaries with key
   'observations' shaped (n_lineages, n_generations, 4) = [f, xb, xd, T].
2) Converts each dataset to dimensionless units using per-dataset scales
   U0 = median(xd) and T0 = median(T) over all cycles.
3) For each lineage, solves two MLE problems:
      max_{theta_u} log L_s(theta_u | lineage)
      max_{theta_u} log L_a(theta_u | lineage)
   where each FPTD term is approximated by a generalized-gamma density whose
   parameters are predicted by a trained neural network (one network per mechanism).
4) Forms log-GLR: log r = ll_sizer - ll_adder and predicts the mechanism.

Robustness:
  - float64 throughout
  - bounded reparameterization for (mu,tau,sigma)
  - optional presampling to find feasible/high-likelihood starting points
  - multi-start optimization (restarts)
  - explicit handling of failed fits (pred='undetermined' if both fail)

Example:
  python ml_estimation.py \
    --datasets /Users/ron.teichner/Projects/newBacteria/largeDB_sizer_100_generations100_lineages.pt \
    --csv-sizer datasets_theta_u_estimates_dimensionless_sizer.csv \
    --csv-adder datasets_theta_u_estimates_dimensionless_adder.csv \
    --model-sizer distribution_analysis_results/sizer/mlp_gengamma_predictor.pt \
    --scaler-sizer distribution_analysis_results/sizer/mlp_gengamma_scalers.npz \
    --model-adder distribution_analysis_results/adder/mlp_gengamma_predictor.pt \
    --scaler-adder distribution_analysis_results/adder/mlp_gengamma_scalers.npz \
    --device cpu --verbose

"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

# Use float64 for numerical robustness
torch.set_default_dtype(torch.float64)

def plot_ml_summary_from_csv(
    csv_path: str,
    save_dir: str | None = None,
    show: bool = False,
    dpi: int = 160,
    make_pooled: bool = True,
    make_per_dataset: bool = True,
) -> str:
    """
    Create summary plots from the per-lineage output CSV produced by ml_estimation.py.

    Produces:
      - Pooled plots across all datasets (if make_pooled=True)
      - Per-dataset plots in separate subfolders (if make_per_dataset=True)

    Returns
    -------
    save_dir : str
        Root directory where plots were written.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "summary_plots")
    os.makedirs(save_dir, exist_ok=True)

    # Basic required columns
    if "truth" not in df.columns or "pred" not in df.columns:
        raise ValueError("CSV must contain columns 'truth' and 'pred'.")

    # Standardize labels
    df["truth"] = df["truth"].astype(str).str.lower()
    df["pred"] = df["pred"].astype(str).str.lower()

    # Helper: safe filename
    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    # Helper: finite numeric
    def _finite(x):
        x = np.asarray(x, dtype=float)
        return x[np.isfinite(x)]

    # Determine a stable label ordering
    labels = sorted(set(df["truth"].unique()) | set(df["pred"].unique()))
    preferred = ["sizer", "adder", "undetermined", "unknown"]
    labels = [x for x in preferred if x in labels] + [x for x in labels if x not in preferred]

    # ---------- core plotting routine for one dataframe ----------
    def _plot_one(sub: "pd.DataFrame", out_dir: str, title_suffix: str = "") -> None:
        os.makedirs(out_dir, exist_ok=True)

        # 1) Confusion matrix
        cm = pd.crosstab(sub["truth"], sub["pred"], dropna=False)
        cm = cm.reindex(index=labels, columns=labels, fill_value=0)

        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        im = ax.imshow(cm.values, aspect="auto")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        ax.set_title(f"Confusion matrix (truth × prediction){title_suffix}")
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Truth")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm.values[i, j]), ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

        # 2) log_r histogram (if present)
        if "log_r" in sub.columns:
            log_r = _finite(sub["log_r"])
            fig, ax = plt.subplots(figsize=(6.6, 4.2))
            ax.hist(log_r, bins=40, alpha=0.8)
            ax.axvline(0.0, color="k", lw=1.2)
            ax.set_title(f"log_r histogram (ll_sizer - ll_adder){title_suffix}")
            ax.set_xlabel("log_r")
            ax.set_ylabel("count")
            ax.grid(alpha=0.25, linestyle="--")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "log_r_hist.png"), dpi=dpi)
            if show:
                plt.show()
            plt.close(fig)

            # 3) log_r: correct vs incorrect
            mask = sub["truth"].isin(["sizer", "adder"]) & sub["pred"].isin(["sizer", "adder"])
            sub2 = sub[mask].copy()
            if len(sub2) > 0:
                correct = (sub2["truth"] == sub2["pred"]).to_numpy()
                lr = sub2["log_r"].to_numpy(dtype=float)
                fig, ax = plt.subplots(figsize=(6.6, 4.2))
                ax.hist(lr[np.isfinite(lr) & correct], bins=40, alpha=0.6, label="correct")
                ax.hist(lr[np.isfinite(lr) & (~correct)], bins=40, alpha=0.6, label="incorrect")
                ax.axvline(0.0, color="k", lw=1.2)
                ax.set_title(f"log_r distribution: correct vs incorrect{title_suffix}")
                ax.set_xlabel("log_r")
                ax.set_ylabel("count")
                ax.legend(frameon=False)
                ax.grid(alpha=0.25, linestyle="--")
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "log_r_correct_incorrect.png"), dpi=dpi)
                if show:
                    plt.show()
                plt.close(fig)

        # 4) GT-vs-hat and error plots (if GT columns exist)
        gt_cols = {"gt_mu_u_dim", "gt_tau_u_dim", "gt_sigma_u_dim"}
        mle_cols = {
            "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
            "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder",
        }
        have_gt = gt_cols.issubset(set(sub.columns))
        have_mle = mle_cols.issubset(set(sub.columns))

        if have_gt and have_mle:
            for truth_label in ["sizer", "adder"]:
                sub_t = sub[sub["truth"] == truth_label].copy()
                if len(sub_t) == 0:
                    continue

                # choose estimate under the TRUE hypothesis
                if truth_label == "sizer":
                    mu_hat = sub_t["mu_hat_sizer"].to_numpy(dtype=float)
                    tau_hat = sub_t["tau_hat_sizer"].to_numpy(dtype=float)
                    sig_hat = sub_t["sigma_hat_sizer"].to_numpy(dtype=float)
                else:
                    mu_hat = sub_t["mu_hat_adder"].to_numpy(dtype=float)
                    tau_hat = sub_t["tau_hat_adder"].to_numpy(dtype=float)
                    sig_hat = sub_t["sigma_hat_adder"].to_numpy(dtype=float)

                gt_mu = sub_t["gt_mu_u_dim"].to_numpy(dtype=float)
                gt_tau = sub_t["gt_tau_u_dim"].to_numpy(dtype=float)
                gt_sig = sub_t["gt_sigma_u_dim"].to_numpy(dtype=float)

                def _scatter(gt, hat, name, fname):
                    m = np.isfinite(gt) & np.isfinite(hat)
                    gt2, hat2 = gt[m], hat[m]
                    fig, ax = plt.subplots(figsize=(5.2, 5.0))
                    ax.scatter(gt2, hat2, s=18, alpha=0.65, edgecolors="none")
                    if len(gt2) > 0:
                        lo = float(min(np.min(gt2), np.min(hat2)))
                        hi = float(max(np.max(gt2), np.max(hat2)))
                        ax.plot([lo, hi], [lo, hi], "k--", lw=1.0)
                        ax.set_xlim(lo, hi)
                        ax.set_ylim(lo, hi)
                    ax.set_title(f"GT vs MLE ({truth_label} truth): {name}{title_suffix}")
                    ax.set_xlabel(f"GT {name} (dimensionless)")
                    ax.set_ylabel(f"MLE {name} (dimensionless)")
                    ax.grid(alpha=0.25, linestyle="--")
                    fig.tight_layout()
                    fig.savefig(os.path.join(out_dir, fname), dpi=dpi)
                    if show:
                        plt.show()
                    plt.close(fig)

                def _errhist(gt, hat, name, fname):
                    m = np.isfinite(gt) & np.isfinite(hat)
                    e = hat[m] - gt[m]
                    fig, ax = plt.subplots(figsize=(6.6, 4.2))
                    ax.hist(e, bins=40, alpha=0.8)
                    ax.axvline(0.0, color="k", lw=1.2)
                    ax.set_title(f"Error (MLE - GT) ({truth_label} truth): {name}{title_suffix}")
                    ax.set_xlabel(f"error in {name} (dimensionless)")
                    ax.set_ylabel("count")
                    ax.grid(alpha=0.25, linestyle="--")
                    fig.tight_layout()
                    fig.savefig(os.path.join(out_dir, fname), dpi=dpi)
                    if show:
                        plt.show()
                    plt.close(fig)

                _scatter(gt_mu,  mu_hat,  "mu_u",    f"gt_vs_hat_mu_{truth_label}.png")
                _scatter(gt_tau, tau_hat, "tau_u",   f"gt_vs_hat_tau_{truth_label}.png")
                _scatter(gt_sig, sig_hat, "sigma_u", f"gt_vs_hat_sigma_{truth_label}.png")

                _errhist(gt_mu,  mu_hat,  "mu_u",    f"err_mu_{truth_label}.png")
                _errhist(gt_tau, tau_hat, "tau_u",   f"err_tau_{truth_label}.png")
                _errhist(gt_sig, sig_hat, "sigma_u", f"err_sigma_{truth_label}.png")

        # Done

    # ---------- pooled plots ----------
    if make_pooled:
        pooled_dir = os.path.join(save_dir, "POOLED")
        _plot_one(df, pooled_dir, title_suffix=" — pooled")

    # ---------- per-dataset plots ----------
    if make_per_dataset:
        if "dataset" not in df.columns:
            print("[WARN] CSV has no 'dataset' column; cannot make per-dataset plots.")
        else:
            for ds_name, sub in df.groupby("dataset", sort=True):
                ds_dir = os.path.join(save_dir, _safe_name(ds_name))
                _plot_one(sub, ds_dir, title_suffix=f" — {ds_name}")

    return save_dir

# -----------------------------
# I/O: load .pt/.pkl datasets
# -----------------------------

def load_observations_and_gt(path: str):
    """
    Returns:
      obs: np.ndarray shape (L, G, 4)
      gt_theta_u_list: list of dicts length L (or None if missing)
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in {".pt", ".pkl", ".pickle"}:
        raise ValueError(f"Unsupported file extension: {ext}")

    obj = None
    with open(path, "rb") as f:
        try:
            obj = pickle.load(f)
        except Exception:
            import torch as _torch
            f.seek(0)
            obj = _torch.load(f, map_location="cpu")

    if not isinstance(obj, dict) or "observations" not in obj:
        raise ValueError(f"{path} does not contain a dict with key 'observations'.")

    obs = np.asarray(obj["observations"], dtype=float)
    if obs.ndim != 3 or obs.shape[2] != 4:
        raise ValueError(f"'observations' must have shape (L, G, 4), got {obs.shape}")

    gt = obj.get("gt_theta_u_list", None)

    # Optional sanity: if present, enforce matching length
    if gt is not None:
        if not isinstance(gt, (list, tuple)):
            raise ValueError("'gt_theta_u_list' exists but is not a list/tuple.")
        if len(gt) != obs.shape[0]:
            raise ValueError(f"gt_theta_u_list length {len(gt)} != n_lineages {obs.shape[0]}")

    return obs, gt

# -----------------------------
# Dimensionless normalization
# -----------------------------

def normalize_dataset(obs: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Normalize xb, xd by U0=median(xd), and T by T0=median(T) over full dataset."""
    xd = obs[..., 2].reshape(-1)
    T = obs[..., 3].reshape(-1)

    xd_pos = xd[np.isfinite(xd) & (xd > 0)]
    T_pos = T[np.isfinite(T) & (T > 0)]
    if xd_pos.size == 0 or T_pos.size == 0:
        raise ValueError("Cannot compute normalization constants (no positive xd or T).")

    U0 = float(np.median(xd_pos))
    T0 = float(np.median(T_pos))

    out = obs.copy().astype(float)
    out[..., 1] = out[..., 1] / U0
    out[..., 2] = out[..., 2] / U0
    out[..., 3] = out[..., 3] / T0
    return out, U0, T0


# -----------------------------
# Neural surrogate (MLP) loader
# -----------------------------

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_sizes=(64, 64), dropout: float = 0.0, out_dim: int = 3):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(d, h))
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SurrogateGengamma:
    """Wrap a trained MLP predicting (log a, log c, log scale) for gengamma(a,c,scale)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)

        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")

        in_dim = int(ckpt.get("in_dim", 12))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))

        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, dropout=dropout, out_dim=3)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean = torch.tensor(sc["x_mean"], dtype=torch.get_default_dtype(), device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.get_default_dtype(), device=self.device)
        self.y_mean = torch.tensor(sc["y_mean"], dtype=torch.get_default_dtype(), device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.get_default_dtype(), device=self.device)


# -----------------------------
# Generalized-gamma log-pdf (direct a,c,scale)
# -----------------------------

def gengamma_logpdf(T: torch.Tensor, a: torch.Tensor, c: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """SciPy-style generalized-gamma log-density for x>0, a>0, c>0, scale>0.

    f(x) = c / (scale * Gamma(a)) * (x/scale)^(a*c - 1) * exp(-(x/scale)^c)
    """
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    a = torch.clamp(a, min=eps)
    c = torch.clamp(c, min=eps)
    scale = torch.clamp(scale, min=eps)

    x_over_s = torch.clamp(T / scale, min=eps, max=1e12)
    log_x_over_s = torch.log(x_over_s)

    pow_term = torch.pow(x_over_s, c)
    pow_term = torch.clamp(pow_term, max=1e12)

    logpdf = torch.log(c) - torch.log(scale) - torch.lgamma(a)
    logpdf = logpdf + (a * c - 1.0) * log_x_over_s - pow_term
    return logpdf


# -----------------------------
# Bounds from CSV
# -----------------------------

def _choose_bounds(row: pd.Series, base: str, prefer_bootstrap: bool = True, pos_only: bool = True) -> Tuple[float, float]:
    if prefer_bootstrap:
        lo_k, hi_k = f"{base}_boot_low", f"{base}_boot_high"
        if lo_k in row.index and hi_k in row.index:
            lo, hi = float(row[lo_k]), float(row[hi_k])
            ok = np.isfinite(lo) and np.isfinite(hi) and (hi > lo)
            if pos_only:
                ok = ok and lo > 0 and hi > 0
            if ok:
                return lo, hi

    lo_k, hi_k = f"{base}_ci_low", f"{base}_ci_high"
    if lo_k in row.index and hi_k in row.index:
        lo, hi = float(row[lo_k]), float(row[hi_k])
        ok = np.isfinite(lo) and np.isfinite(hi) and (hi > lo)
        if pos_only:
            ok = ok and lo > 0 and hi > 0
        if ok:
            return lo, hi

    hat = float(row.get(f"{base}_hat", np.nan))
    if pos_only and not (np.isfinite(hat) and hat > 0):
        hat = abs(hat) if np.isfinite(hat) else 1.0
    return hat, hat


def deduce_theta_bounds(csv_sizer: str, prefer_bootstrap: bool = True, dataset_filter: Optional[str] = None) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Deduce bounds for theta_u from CSV.

    If dataset_filter is provided, restrict rows to those whose 'dataset' contains that substring.
    Otherwise use envelope across all datasets.

    Tau policy: for adder, use the same tau envelope as sizer (time-scale of the OU).
    """
    df = pd.read_csv(csv_sizer)
    if dataset_filter:
        mask = df["dataset"].astype(str).str.contains(str(dataset_filter), case=False, regex=False)
        if mask.any():
            df = df[mask].copy()

    s_rows = df[df["hypothesis"].astype(str).str.lower() == "sizer"].copy()
    a_rows = df[df["hypothesis"].astype(str).str.lower() == "adder"].copy()

    def env(rows: pd.DataFrame, base: str, pos_only: bool) -> Tuple[float, float]:
        spans = []
        for _, r in rows.iterrows():
            lo, hi = _choose_bounds(r, base, prefer_bootstrap=prefer_bootstrap, pos_only=pos_only)
            if np.isfinite(lo) and np.isfinite(hi):
                spans.append((lo, hi))
        if not spans:
            return (np.nan, np.nan)
        lows = [x[0] for x in spans]
        highs = [x[1] for x in spans]
        return float(np.min(lows)), float(np.max(highs))

    mu_s = env(s_rows, "mu", pos_only=False)
    tau_s = env(s_rows, "tau", pos_only=True)
    sig_s = env(s_rows, "sigma", pos_only=True)

    mu_a = env(a_rows, "mu", pos_only=False)
    sig_a = env(a_rows, "sigma", pos_only=True)

    def floor_pos(lo, hi, floor=1e-6):
        lo = max(lo, floor)
        hi = max(hi, lo * 1.01)
        return lo, hi

    tau_s = floor_pos(*tau_s)
    sig_s = floor_pos(*sig_s)
    sig_a = floor_pos(*sig_a)

    return {
        "sizer": {"mu": mu_s, "tau": tau_s, "sigma": sig_s},
        "adder": {"mu": mu_a, "tau": tau_s, "sigma": sig_a},
    }


# -----------------------------
# Likelihood per lineage
# -----------------------------

def lineage_tensors(obs_lin: np.ndarray, device: torch.device, alpha_cap: float = 50.0) -> Dict[str, torch.Tensor]:
    """Extract xb, xd, T and derived alpha, delta for a lineage."""
    xb = obs_lin[:, 1].astype(float)
    xd = obs_lin[:, 2].astype(float)
    T = obs_lin[:, 3].astype(float)

    m = np.isfinite(xb) & np.isfinite(xd) & np.isfinite(T) & (xd > 0) & (T > 0) & (xb >= 0)
    xb, xd, T = xb[m], xd[m], T[m]
    if xb.size < 3:
        return {}

    xb_safe = np.maximum(xb, 1e-8)  # stronger than 1e-12 to avoid extreme alphas
    alpha = np.log(np.maximum(xd, 1e-12) / xb_safe) / np.maximum(T, 1e-12)
    alpha = np.clip(alpha, 1e-8, alpha_cap)

    delta = np.maximum(xd - xb, 1e-8)

    dtype = torch.get_default_dtype()
    return {
        "xb": torch.tensor(xb, dtype=dtype, device=device),
        "xd": torch.tensor(xd, dtype=dtype, device=device),
        "T": torch.tensor(T, dtype=dtype, device=device),
        "alpha": torch.tensor(alpha, dtype=dtype, device=device),
        "delta": torch.tensor(delta, dtype=dtype, device=device),
    }


def normal_logpdf(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    sigma = torch.clamp(sigma, min=eps)
    z = (x - mu) / sigma
    return -0.5 * (np.log(2.0 * np.pi) + 2.0 * torch.log(sigma) + z * z)


def loglik_lineage(theta_u: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                   hyp: str,
                   lin: Dict[str, torch.Tensor],
                   surrogate: SurrogateGengamma) -> torch.Tensor:
    """Lineage log-likelihood under hypothesis hyp with surrogate FPTD."""
    mu_u, tau_u, sig_u = theta_u

    xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]

    y0 = xd[0] if hyp == "sizer" else delta[0]
    ll0 = normal_logpdf(y0, mu_u, sig_u)

    u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
    xb_k = xb[1:]
    alpha_k = alpha[1:]
    Tk = T[1:]

    eps = 1e-12
    # Features: raw + logs (12 dims)
    feats = torch.stack([
        u0_prev,
        xb_k,
        alpha_k,
        mu_u.expand_as(u0_prev),
        sig_u.expand_as(u0_prev),
        tau_u.expand_as(u0_prev),
        torch.log(torch.clamp(u0_prev, min=eps)),
        torch.log(torch.clamp(xb_k, min=eps)),
        torch.log(torch.clamp(alpha_k, min=eps)),
        torch.log(torch.clamp(mu_u.expand_as(u0_prev), min=eps)),
        torch.log(torch.clamp(sig_u.expand_as(u0_prev), min=eps)),
        torch.log(torch.clamp(tau_u.expand_as(u0_prev), min=eps)),
    ], dim=1)

    # forward (with gradients)
    Xs = (feats - surrogate.x_mean) / surrogate.x_scale
    Yhat_s = surrogate.model(Xs)
    Yhat = Yhat_s * surrogate.y_scale + surrogate.y_mean

    # decode (log a, log c, log scale) with clamps
    log_a = torch.clamp(Yhat[:, 0], -12.0, 12.0)
    log_c = torch.clamp(Yhat[:, 1], -12.0, 12.0)
    log_scale = torch.clamp(Yhat[:, 2], -12.0, 12.0)

    a = torch.exp(log_a)
    c = torch.exp(log_c)
    scale = torch.exp(log_scale)

    ll_fpt = gengamma_logpdf(Tk, a, c, scale)

    ll = ll0 + torch.sum(ll_fpt)
    ll = torch.where(torch.isfinite(ll), ll, torch.tensor(-1e30, device=ll.device, dtype=ll.dtype))
    return ll


# -----------------------------
# Bounded parameterization + optimization
# -----------------------------

class ThetaParam(nn.Module):
    """Unconstrained -> bounded (mu, tau, sigma) parameterization."""

    def __init__(self, bounds: Dict[str, Tuple[float, float]], device: torch.device):
        super().__init__()
        mu_lo, mu_hi = bounds["mu"]
        tau_lo, tau_hi = bounds["tau"]
        sig_lo, sig_hi = bounds["sigma"]

        self.mu_lo = float(mu_lo)
        self.mu_hi = float(mu_hi)
        self.log_tau_lo = float(np.log(tau_lo))
        self.log_tau_hi = float(np.log(tau_hi))
        self.log_sig_lo = float(np.log(sig_lo))
        self.log_sig_hi = float(np.log(sig_hi))

        dtype = torch.get_default_dtype()
        self.p_mu = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.p_tau = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.p_sig = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_mu = torch.sigmoid(self.p_mu)
        s_tau = torch.sigmoid(self.p_tau)
        s_sig = torch.sigmoid(self.p_sig)

        mu = self.mu_lo + s_mu * (self.mu_hi - self.mu_lo)
        log_tau = self.log_tau_lo + s_tau * (self.log_tau_hi - self.log_tau_lo)
        log_sig = self.log_sig_lo + s_sig * (self.log_sig_hi - self.log_sig_lo)

        return mu, torch.exp(log_tau), torch.exp(log_sig)


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))


def _init_theta_from_values(theta: ThetaParam, bounds: Dict[str, Tuple[float, float]],
                            mu0: float, tau0: float, sig0: float) -> None:
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    s_mu = (mu0 - mu_lo) / max(mu_hi - mu_lo, 1e-12)
    s_tau = (np.log(tau0) - np.log(tau_lo)) / max(np.log(tau_hi) - np.log(tau_lo), 1e-12)
    s_sig = (np.log(sig0) - np.log(sig_lo)) / max(np.log(sig_hi) - np.log(sig_lo), 1e-12)

    with torch.no_grad():
        theta.p_mu.copy_(torch.tensor(_logit(s_mu), device=theta.p_mu.device, dtype=theta.p_mu.dtype))
        theta.p_tau.copy_(torch.tensor(_logit(s_tau), device=theta.p_tau.device, dtype=theta.p_tau.dtype))
        theta.p_sig.copy_(torch.tensor(_logit(s_sig), device=theta.p_sig.device, dtype=theta.p_sig.dtype))


def presample_seeds(lin: Dict[str, torch.Tensor], hyp: str, surrogate: SurrogateGengamma,
                    bounds: Dict[str, Tuple[float, float]], rng: np.random.Generator,
                    n_samples: int = 300, topk: int = 10) -> List[Tuple[float, float, float]]:
    """Randomly sample theta candidates and return top-k feasible seeds by loglik."""
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    device = lin["xb"].device
    dtype = torch.get_default_dtype()

    cands = []
    for _ in range(int(n_samples)):
        mu = float(rng.uniform(mu_lo, mu_hi))
        tau = float(np.exp(rng.uniform(np.log(tau_lo), np.log(tau_hi))))
        sig = float(np.exp(rng.uniform(np.log(sig_lo), np.log(sig_hi))))

        mu_t = torch.tensor(mu, device=device, dtype=dtype)
        tau_t = torch.tensor(tau, device=device, dtype=dtype)
        sig_t = torch.tensor(sig, device=device, dtype=dtype)

        with torch.no_grad():
            ll = loglik_lineage((mu_t, tau_t, sig_t), hyp, lin, surrogate)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if not cands:
        # fallback: midpoint
        mu0 = 0.5 * (mu_lo + mu_hi)
        tau0 = float(np.sqrt(tau_lo * tau_hi))
        sig0 = float(np.sqrt(sig_lo * sig_hi))
        return [(mu0, tau0, sig0)]

    cands.sort(key=lambda t: t[0], reverse=True)
    seeds = [(mu, tau, sig) for _, mu, tau, sig in cands[:max(1, int(topk))]]
    return seeds


def fit_theta_mle(lin: Dict[str, torch.Tensor], hyp: str, surrogate: SurrogateGengamma,
                  bounds: Dict[str, Tuple[float, float]],
                  steps: int = 600, lr: float = 5e-3, lbfgs_steps: int = 150,
                  restarts: int = 10, presample: int = 300, presample_topk: int = 10,
                  rng: Optional[np.random.Generator] = None,
                  verbose: bool = False) -> Tuple[float, Optional[Tuple[float, float, float]]]:
    """Maximize log-likelihood for one lineage and hypothesis.

    Strategy (accuracy-first):
      1) presample random candidates and pick top-k feasible seeds
      2) run local optimization from several seeds (restarts)
      3) return best solution
    """
    rng = rng if rng is not None else np.random.default_rng()
    device = lin["xb"].device

    # seeds from feasibility screening
    seeds = presample_seeds(lin, hyp, surrogate, bounds, rng=rng, n_samples=presample, topk=presample_topk)

    best_ll = -float("inf")
    best_params: Optional[Tuple[float, float, float]] = None

    restarts = max(1, int(restarts))
    for r in range(restarts):
        theta = ThetaParam(bounds, device=device)

        # choose seed: cycle through presampled seeds, then random
        if r < len(seeds):
            mu0, tau0, sig0 = seeds[r]
        else:
            mu_lo, mu_hi = bounds["mu"]
            tau_lo, tau_hi = bounds["tau"]
            sig_lo, sig_hi = bounds["sigma"]
            mu0 = float(rng.uniform(mu_lo, mu_hi))
            tau0 = float(np.exp(rng.uniform(np.log(tau_lo), np.log(tau_hi))))
            sig0 = float(np.exp(rng.uniform(np.log(sig_lo), np.log(sig_hi))))

        _init_theta_from_values(theta, bounds, mu0, tau0, sig0)

        opt = torch.optim.Adam(theta.parameters(), lr=lr)

        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            mu, tau, sig = theta()
            ll = loglik_lineage((mu, tau, sig), hyp, lin, surrogate)
            loss = -ll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(theta.parameters(), 5.0)
            opt.step()

        if lbfgs_steps > 0:
            opt2 = torch.optim.LBFGS(theta.parameters(), max_iter=int(lbfgs_steps), line_search_fn="strong_wolfe")

            def closure():
                opt2.zero_grad(set_to_none=True)
                mu, tau, sig = theta()
                ll = loglik_lineage((mu, tau, sig), hyp, lin, surrogate)
                (-ll).backward()
                return -ll

            try:
                opt2.step(closure)
            except Exception:
                # LBFGS occasionally fails if gradients are bad; ignore and keep Adam result
                pass

        with torch.no_grad():
            mu, tau, sig = theta()
            ll = loglik_lineage((mu, tau, sig), hyp, lin, surrogate)
            llv = float(ll.detach().cpu())
            if np.isfinite(llv) and llv > best_ll:
                best_ll = llv
                best_params = (float(mu.detach().cpu()), float(tau.detach().cpu()), float(sig.detach().cpu()))

        if verbose:
            if best_params is None:
                print(f"  {hyp} restart {r+1}/{restarts}: ll=-inf (no feasible) ")
            else:
                print(f"  {hyp} restart {r+1}/{restarts}: ll={best_ll:.3f} mu={best_params[0]:.4g} tau={best_params[1]:.4g} sig={best_params[2]:.4g}")

    if best_params is None:
        return -1e30, None
    return best_ll, best_params


# -----------------------------
# Main driver
# -----------------------------

def infer_truth_from_name(path: str) -> str:
    name = Path(path).name.lower()
    if "adder" in name:
        return "adder"
    if "sizer" in name:
        return "sizer"
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, help="Paths to synthetic .pt/.pkl datasets")

    ap.add_argument("--csv-sizer", default='/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_sizer.csv', required=False, help="datasets_theta_u_estimates_dimensionless_sizer.csv")
    ap.add_argument("--csv-adder", default='/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_adder.csv', required=False, help="datasets_theta_u_estimates_dimensionless_adder.csv")
    ap.add_argument("--bounds-dataset", default=None, help="Optional substring to restrict CSV rows when deducing bounds")

    ap.add_argument("--model-sizer", default='/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/sizer/mlp_gengamma_predictor.pt', required=False, help="Path to sizer surrogate MLP checkpoint (.pt)")
    ap.add_argument("--scaler-sizer", default='/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/sizer/mlp_gengamma_scalers.npz', required=False, help="Path to sizer scaler file (.npz)")
    ap.add_argument("--model-adder", default='/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/adder/mlp_gengamma_predictor.pt', required=False, help="Path to adder surrogate MLP checkpoint (.pt)")
    ap.add_argument("--scaler-adder", default='/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/adder/mlp_gengamma_scalers.npz', required=False, help="Path to adder scaler file (.npz)")

    ap.add_argument("--device", default="cpu", help="cpu|cuda")

    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--lbfgs-steps", type=int, default=150)

    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--presample", type=int, default=300)
    ap.add_argument("--presample-topk", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--alpha-cap", type=float, default=50.0, help="Cap for computed alpha to avoid OOD features")

    ap.add_argument("--max-lineages", type=int, default=1000000)

    ap.add_argument("--out", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/ml_per_lineage_results.csv")
    ap.add_argument("--summary", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/ml_per_lineage_summary.json")
    ap.add_argument("--verbose", action="store_true")

    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    sur_sizer = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device)
    sur_adder = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device)

    # bounds from CSV (sizer CSV contains both hypotheses) 
    bounds_all = deduce_theta_bounds(args.csv_sizer, prefer_bootstrap=True, dataset_filter=args.bounds_dataset)

    results = []
    conf = {"tp_sizer": 0, "tp_adder": 0, "fp_sizer": 0, "fp_adder": 0, "n": 0, "undetermined": 0}

    for ds_path in args.datasets:
        truth = infer_truth_from_name(ds_path)
        print(f"=== Dataset: {ds_path} (truth={truth}) ===")

        obs, gt_theta_u_list = load_observations_and_gt(ds_path)
        obs_n, U0, T0 = normalize_dataset(obs)
        L, G, _ = obs_n.shape
        print(f"Loaded obs: lineages={L}, generations={G}. Normalization U0={U0:.4g}, T0={T0:.4g}")

        n_use = min(L, args.max_lineages)

        for lid in range(n_use):
            lin_np = obs_n[lid]
            lin = lineage_tensors(lin_np, device=torch.device(args.device), alpha_cap=float(args.alpha_cap))
            if not lin:
                continue

            ll_s, th_s = fit_theta_mle(
                lin, "sizer", sur_sizer, bounds_all["sizer"],
                steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                rng=rng, verbose=args.verbose,
            )
            ll_a, th_a = fit_theta_mle(
                lin, "adder", sur_adder, bounds_all["adder"],
                steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                rng=rng, verbose=args.verbose,
            )

            ok_s = (th_s is not None) and np.isfinite(ll_s) and (ll_s > -1e20)
            ok_a = (th_a is not None) and np.isfinite(ll_a) and (ll_a > -1e20)

            if (not ok_s) and (not ok_a):
                pred = "undetermined"
                log_r = np.nan
                conf["undetermined"] += 1
            elif ok_s and (not ok_a):
                pred = "sizer"
                log_r = np.inf
            elif ok_a and (not ok_s):
                pred = "adder"
                log_r = -np.inf
            else:
                log_r = ll_s - ll_a
                pred = "sizer" if log_r > 0 else "adder"

            conf["n"] += 1
            if truth in ("sizer", "adder") and pred in ("sizer", "adder"):
                if pred == truth:
                    if truth == "sizer":
                        conf["tp_sizer"] += 1
                    else:
                        conf["tp_adder"] += 1
                else:
                    if pred == "sizer":
                        conf["fp_sizer"] += 1
                    else:
                        conf["fp_adder"] += 1

            gt_mu = gt_sig = gt_tau = np.nan
            gt_mu_dim = gt_sig_dim = gt_tau_dim = np.nan
            
            if gt_theta_u_list is not None:
                gt_entry = gt_theta_u_list[lid]  # assumes order matches obs first dimension
                if isinstance(gt_entry, dict):
                    gt_mu = float(gt_entry.get("mu_u", np.nan))
                    gt_sig = float(gt_entry.get("sigma_u", np.nan))
                    gt_tau = float(gt_entry.get("tau_u", np.nan))
            
                    # Convert to dimensionless to match inference scale:
                    #   mu,sigma scale like size -> divide by U0
                    #   tau scales like time -> divide by T0
                    if np.isfinite(gt_mu):  gt_mu_dim = gt_mu / U0
                    if np.isfinite(gt_sig): gt_sig_dim = gt_sig / U0
                    if np.isfinite(gt_tau): gt_tau_dim = gt_tau / T0

            results.append({
                "dataset": Path(ds_path).name,
                "truth": truth,
                "lineage_id": lid,
                "n_cycles": int(lin["T"].shape[0]),
                "ll_sizer": ll_s,
                "ll_adder": ll_a,
                "log_r": log_r,
                "pred": pred,
                "mu_hat_sizer": (np.nan if th_s is None else th_s[0]),
                "tau_hat_sizer": (np.nan if th_s is None else th_s[1]),
                "sigma_hat_sizer": (np.nan if th_s is None else th_s[2]),
                "mu_hat_adder": (np.nan if th_a is None else th_a[0]),
                "tau_hat_adder": (np.nan if th_a is None else th_a[1]),
                "sigma_hat_adder": (np.nan if th_a is None else th_a[2]),
                "U0": U0,
                "T0": T0,
                "gt_mu_u": gt_mu,
                "gt_sigma_u": gt_sig,
                "gt_tau_u": gt_tau,
                "gt_mu_u_dim": gt_mu_dim,
                "gt_sigma_u_dim": gt_sig_dim,
                "gt_tau_u_dim": gt_tau_dim,
            })

            if args.verbose and (lid % 10 == 0):
                print(f"lineage {lid}: pred={pred} log_r={log_r} (ll_s={ll_s:.2f}, ll_a={ll_a:.2f})")

        print(f"Processed {n_use} lineages from this dataset.")

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out, index=False)

    acc = None
    denom = (conf["tp_sizer"] + conf["tp_adder"] + conf["fp_sizer"] + conf["fp_adder"])
    if denom > 0:
        acc = (conf["tp_sizer"] + conf["tp_adder"]) / denom

    summary = {
        "n_total": conf["n"],
        "n_scored": int(denom),
        "accuracy_scored": acc,
        "tp_sizer": conf["tp_sizer"],
        "tp_adder": conf["tp_adder"],
        "fp_sizer": conf["fp_sizer"],
        "fp_adder": conf["fp_adder"],
        "undetermined": conf["undetermined"],
        "notes": "accuracy_scored excludes undetermined cases; increase presample/restarts to reduce undetermined.",
    }

    import json
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)
        
    # --- Optional: summary plots ---
    plot_dir = plot_ml_summary_from_csv(args.out, save_dir=None, show=False, dpi=160)
    print(f"Saved summary plots to: {plot_dir}")


    print(f"Saved per-lineage results to: {args.out}")
    print(f"Saved summary to: {args.summary}")
    print("Summary:", summary)


if __name__ == "__main__":
    main()
