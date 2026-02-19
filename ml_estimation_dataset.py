#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 08:20:24 2026

@author: ron.teichner
"""

#!/usr/bin/env python3
"""
ml_estimation_dataset.py

Dataset-level maximum-likelihood identification of division mechanism (sizer vs adder)
using neural surrogate models for the OU first-passage-time density (FPTD).

This script is CALL-COMPATIBLE with ml_estimation.py (same CLI), but instead of solving
a separate MLE per lineage, it solves ONE MLE per dataset (shared theta_u across lineages).

Outputs are saved with DIFFERENT names and to DIFFERENT folders than ml_estimation.py
to avoid overwriting lineage-level results.

Assumptions:
- A dataset contains L lineages that are conditionally independent given theta_u.
- Within each lineage, the log-likelihood is ll = ll0 + sum_k log f_FPT(T_k | features_k, theta_u),
  where f_FPT is approximated via a generalized-gamma distribution whose parameters are predicted
  by a trained neural surrogate (one surrogate per mechanism).

This script reuses the same:
- dataset loading (.pt/.pkl dict with key 'observations', or .csv real data)
- dimensionless normalization U0=median(xd), T0=median(T)
- per-cycle derived alpha and delta
- feature construction (raw + logs; 12 dims)
- bounded parameterization (mu,tau,sigma) with sigmoid in bounded ranges
- optimization strategy: presample feasible seeds -> multi-start Adam -> LBFGS refinement
"""

#from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn

# Use float64 for numerical robustness
torch.set_default_dtype(torch.float64)


# -----------------------------
# Plotting utilities (summary)
# -----------------------------
def _xlim_from_pooled(x: np.ndarray, q=(0.005, 0.995), pad_frac=0.03):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    lo = float(np.quantile(x, q[0]))
    hi = float(np.quantile(x, q[1]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(x))
        hi = float(np.max(x))
        if hi <= lo:
            hi = lo + 1.0
    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


def plot_ml_summary_from_csv(
    csv_path: str,
    save_dir: str | None = None,
    show: bool = False,
    dpi: int = 160,
    make_pooled: bool = True,
    make_per_dataset: bool = True,
) -> str:
    """
    Create basic summary plots (confusion matrix, log_r hist+CDF) from a CSV.

    Works for dataset-level CSV (1 row per dataset) as long as columns include:
      - dataset
      - truth
      - pred
      - log_r
    """
    df = pd.read_csv(csv_path)
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "summary_plots_dataset_level")
    os.makedirs(save_dir, exist_ok=True)

    if "truth" not in df.columns or "pred" not in df.columns:
        raise ValueError("CSV must contain columns 'truth' and 'pred'.")

    df["truth"] = df["truth"].astype(str).str.lower()
    df["pred"] = df["pred"].astype(str).str.lower()

    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    def _finite(x):
        x = np.asarray(x, dtype=float)
        return x[np.isfinite(x)]

    def _ecdf(x: np.ndarray):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return np.array([]), np.array([])
        xs = np.sort(x)
        ys = np.arange(1, xs.size + 1, dtype=float) / float(xs.size)
        return xs, ys

    # label ordering
    labels = sorted(set(df["truth"].unique()) | set(df["pred"].unique()))
    preferred = ["sizer", "adder", "undetermined", "unknown"]
    labels = [x for x in preferred if x in labels] + [x for x in labels if x not in preferred]

    pooled_xlim = None
    if "log_r" in df.columns:
        pooled_xlim = _xlim_from_pooled(_finite(df["log_r"]))

    def _plot_one(sub: pd.DataFrame, out_dir: str, title_suffix: str = "") -> None:
        os.makedirs(out_dir, exist_ok=True)

        # Confusion matrix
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

        # log_r PDF + CDF
        if "log_r" in sub.columns:
            log_r = _finite(sub["log_r"])
            if log_r.size > 0:
                fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.2))
                ax_pdf.hist(log_r, bins=30, alpha=0.8)
                ax_pdf.axvline(0.0, color="k", lw=1.2)
                ax_pdf.set_title(f"log_r PDF (hist) (ll_sizer - ll_adder){title_suffix}")
                ax_pdf.set_xlabel("log_r")
                ax_pdf.set_ylabel("count")
                ax_pdf.grid(alpha=0.25, linestyle="--")

                xs, ys = _ecdf(log_r)
                ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9)
                ax_cdf.axvline(0.0, color="k", lw=1.2)
                ax_cdf.set_title(f"log_r CDF (ECDF){title_suffix}")
                ax_cdf.set_xlabel("log_r")
                ax_cdf.set_ylabel("CDF")
                ax_cdf.set_ylim(-0.02, 1.02)
                ax_cdf.grid(alpha=0.25, linestyle="--")

                if pooled_xlim is not None:
                    ax_pdf.set_xlim(*pooled_xlim)
                    ax_cdf.set_xlim(*pooled_xlim)

                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "log_r_hist_cdf.png"), dpi=dpi)
                if show:
                    plt.show()
                plt.close(fig)

    # pooled
    if make_pooled:
        pooled_dir = os.path.join(save_dir, "POOLED")
        _plot_one(df, pooled_dir, title_suffix=" — pooled")

    # per dataset
    if make_per_dataset:
        if "dataset" not in df.columns:
            print("[WARN] CSV has no 'dataset' column; cannot make per-dataset plots.")
        else:
            for ds_name, sub in df.groupby("dataset", sort=True):
                ds_dir = os.path.join(save_dir, _safe_name(ds_name))
                _plot_one(sub, ds_dir, title_suffix=f" — {ds_name}")

    return save_dir

# ============================================================
# Dataset-level: per-cell (per-cycle) LL contributions & plots
# ============================================================

def _finite(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]

def _ecdf(x: np.ndarray):
    x = _finite(x)
    if x.size == 0:
        return np.array([]), np.array([])
    xs = np.sort(x)
    ys = np.arange(1, xs.size + 1, dtype=float) / float(xs.size)
    return xs, ys

def _xlim_from_data_union(arrs: list[np.ndarray], q=(0.005, 0.995), pad_frac=0.03):
    xs = []
    for a in arrs:
        if a is None:
            continue
        a = _finite(a)
        if a.size:
            xs.append(a)
    if not xs:
        return None
    x = np.concatenate(xs)
    return _xlim_from_pooled(x, q=q, pad_frac=pad_frac)


def per_cell_contribs_for_lineage(
    hyp: str,
    lin: dict,
    surrogate: "SurrogateGengamma",
    mu: float,
    tau: float,
    sigma: float,
    include_initial: bool = True,
) -> np.ndarray:
    """
    Per-cycle LL contributions for a SINGLE lineage under a given hypothesis hyp,
    using dataset-level (mu,tau,sigma).

    contrib[0]  = initial Normal logpdf term (if include_initial=True)
    contrib[1:] = per-cycle FPT generalized-gamma logpdf terms for k=1..end

    Mirrors the decomposition used in ml_estimation.py's per-cell routines. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    """
    xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]
    dtype = torch.get_default_dtype()
    device = xb.device

    mu_t  = torch.tensor(mu, device=device, dtype=dtype)
    tau_t = torch.tensor(tau, device=device, dtype=dtype)
    sig_t = torch.tensor(sigma, device=device, dtype=dtype)

    # initial term
    y0  = xd[0] if hyp == "sizer" else delta[0]
    ll0 = normal_logpdf(y0, mu_t, sig_t)

    # FPT terms for cycles 1..end
    u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
    xb_k    = xb[1:]
    alpha_k = alpha[1:]
    Tk      = T[1:]

    if Tk.numel() == 0:
        contrib = ll0.view(1) if include_initial else torch.empty((0,), device=device, dtype=dtype)
        return contrib.detach().cpu().numpy()

    eps = 1e-12
    feats = torch.stack(
        [
            u0_prev,
            xb_k,
            alpha_k,
            mu_t.expand_as(u0_prev),
            sig_t.expand_as(u0_prev),
            tau_t.expand_as(u0_prev),
            torch.log(torch.clamp(u0_prev, min=eps)),
            torch.log(torch.clamp(xb_k, min=eps)),
            torch.log(torch.clamp(alpha_k, min=eps)),
            torch.log(torch.clamp(mu_t.expand_as(u0_prev), min=eps)),
            torch.log(torch.clamp(sig_t.expand_as(u0_prev), min=eps)),
            torch.log(torch.clamp(tau_t.expand_as(u0_prev), min=eps)),
        ],
        dim=1,
    )

    with torch.no_grad():
        Xs = (feats - surrogate.x_mean) / surrogate.x_scale
        Yhat_s = surrogate.model(Xs)
        Yhat = Yhat_s * surrogate.y_scale + surrogate.y_mean

        log_a = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_c = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        log_scale = torch.clamp(Yhat[:, 2], -12.0, 12.0)

        a = torch.exp(log_a)
        c = torch.exp(log_c)
        scale = torch.exp(log_scale)

        ll_fpt = gengamma_logpdf(Tk, a, c, scale)

        if include_initial:
            contrib = torch.cat([ll0.view(1), ll_fpt], dim=0)
        else:
            contrib = ll_fpt

        contrib = torch.where(
            torch.isfinite(contrib),
            contrib,
            torch.tensor(-1e30, device=contrib.device, dtype=contrib.dtype),
        )

    return contrib.detach().cpu().numpy()


def compute_per_cell_arrays_for_dataset(
    ds_path: str,
    theta_sizer: tuple[float, float, float],
    theta_adder: tuple[float, float, float],
    sur_sizer: "SurrogateGengamma",
    sur_adder: "SurrogateGengamma",
    device: str = "cpu",
    alpha_cap: float = 50.0,
    include_initial_sizer_adder: bool = False,
    include_initial_ratio: bool = True,
    max_cells: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns flattened arrays over ALL lineages in the dataset:
      - per_cell_sizer: per-cycle LL contributions under sizer with theta_sizer
      - per_cell_adder: per-cycle LL contributions under adder with theta_adder
      - per_cell_ratio: per-cycle ratio = sizer(theta_sizer) - adder(theta_adder) (aligned within lineage)

    This implements plot families (5)-(8) at dataset-level by reusing the
    per-cell decomposition logic from the lineage script but with shared theta. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    dev = torch.device(device)

    obs, _gt, _ids = load_observations_and_gt(ds_path)
    obs_n, _U0, _T0 = normalize_dataset(obs)

    mu_s, tau_s, sig_s = theta_sizer
    mu_a, tau_a, sig_a = theta_adder

    sizer_parts = []
    adder_parts = []
    ratio_parts = []

    for i in range(obs_n.shape[0]):
        lin = lineage_tensors(obs_n[i], device=dev, alpha_cap=float(alpha_cap))
        if not lin:
            continue

        cs = per_cell_contribs_for_lineage(
            "sizer", lin, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial_sizer_adder
        )
        ca = per_cell_contribs_for_lineage(
            "adder", lin, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial_sizer_adder
        )

        # For ratio, recompute (possibly with include_initial_ratio=True)
        rs = per_cell_contribs_for_lineage(
            "sizer", lin, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial_ratio
        )
        ra = per_cell_contribs_for_lineage(
            "adder", lin, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial_ratio
        )
        m = min(len(rs), len(ra))
        if m > 0:
            ratio_parts.append(rs[:m] - ra[:m])

        if cs.size:
            sizer_parts.append(cs)
        if ca.size:
            adder_parts.append(ca)

    per_cell_sizer = np.concatenate(sizer_parts) if len(sizer_parts) else np.array([], dtype=float)
    per_cell_adder = np.concatenate(adder_parts) if len(adder_parts) else np.array([], dtype=float)
    per_cell_ratio = np.concatenate(ratio_parts) if len(ratio_parts) else np.array([], dtype=float)

    # Optional subsampling for very large datasets (for plotting speed & stable histograms)
    def _cap(arr: np.ndarray):
        if max_cells is None or max_cells <= 0:
            return arr
        if arr.size <= max_cells:
            return arr
        idx = rng.choice(arr.size, size=max_cells, replace=False)
        return arr[idx]

    return _cap(per_cell_sizer), _cap(per_cell_adder), _cap(per_cell_ratio)


def plot_per_cell_ll_distributions_dataset_level(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    device: str = "cpu",
    save_dir: str | None = None,
    dpi: int = 160,
    bins: int = 60,
    q_xlim: tuple[float, float] = (0.005, 0.995),
    max_cells_per_dataset: int | None = None,
    include_initial: bool = False,
    alpha_cap: float = 50.0,
) -> str:
    """
    (5) Per-cell log-likelihood contribution distributions
    Creates:
      - <dataset>/per_cell_ll_pdf_cdf.png (2x2: sizer PDF/CDF, adder PDF/CDF)
      - POOLED/per_cell_ll_pdf_cdf_POOLED.png (union)
    """
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots_dataset_level")
    os.makedirs(save_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must match --datasets length")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)

    rng = np.random.default_rng(0)

    pooled_sizer = []
    pooled_adder = []

    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    for ds_name in names:
        ds_path = path_by_name.get(ds_name, None)
        if ds_path is None:
            continue

        row = df[df["dataset"].astype(str) == str(ds_name)]
        if len(row) == 0:
            continue
        row = row.iloc[0]

        mu_s, tau_s, sig_s = float(row["mu_hat_sizer"]), float(row["tau_hat_sizer"]), float(row["sigma_hat_sizer"])
        mu_a, tau_a, sig_a = float(row["mu_hat_adder"]), float(row["tau_hat_adder"]), float(row["sigma_hat_adder"])

        if not (np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and tau_s > 0 and sig_s > 0):
            continue
        if not (np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and tau_a > 0 and sig_a > 0):
            continue

        per_s, per_a, _ = compute_per_cell_arrays_for_dataset(
            ds_path,
            theta_sizer=(mu_s, tau_s, sig_s),
            theta_adder=(mu_a, tau_a, sig_a),
            sur_sizer=sur_sizer,
            sur_adder=sur_adder,
            device=device,
            alpha_cap=alpha_cap,
            include_initial_sizer_adder=include_initial,
            include_initial_ratio=False,
            max_cells=max_cells_per_dataset,
            rng=rng,
        )

        if per_s.size:
            pooled_sizer.append(per_s)
        if per_a.size:
            pooled_adder.append(per_a)

        union = np.concatenate([per_s, per_a]) if (per_s.size or per_a.size) else np.array([])
        xlim = _xlim_from_pooled(union, q=q_xlim) if union.size else None

        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))

        # sizer PDF
        ax = axes[0, 0]
        ax.hist(per_s, bins=bins, alpha=0.8, density=True)
        ax.set_title("Per-cell log-likelihood PDF — sizer (dataset-level θ̂)")
        ax.set_xlabel("per-cycle log-likelihood contribution")
        ax.set_ylabel("density")
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        # sizer CDF
        ax = axes[0, 1]
        xs, ys = _ecdf(per_s)
        ax.plot(xs, ys, lw=2.0, alpha=0.9)
        ax.set_title("Per-cell log-likelihood CDF — sizer (dataset-level θ̂)")
        ax.set_xlabel("per-cycle log-likelihood contribution")
        ax.set_ylabel("CDF")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        # adder PDF
        ax = axes[1, 0]
        ax.hist(per_a, bins=bins, alpha=0.8, density=True, color="#d95f02")
        ax.set_title("Per-cell log-likelihood PDF — adder (dataset-level θ̂)")
        ax.set_xlabel("per-cycle log-likelihood contribution")
        ax.set_ylabel("density")
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        # adder CDF
        ax = axes[1, 1]
        xs, ys = _ecdf(per_a)
        ax.plot(xs, ys, lw=2.0, alpha=0.9, color="#d95f02")
        ax.set_title("Per-cell log-likelihood CDF — adder (dataset-level θ̂)")
        ax.set_xlabel("per-cycle log-likelihood contribution")
        ax.set_ylabel("CDF")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        fig.suptitle(f"{ds_name} — per-cycle LL contributions (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig.savefig(os.path.join(out_dir, "per_cell_ll_pdf_cdf.png"), dpi=dpi)
        plt.close(fig)

    # POOLED union plot
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    pooled_s = np.concatenate(pooled_sizer) if pooled_sizer else np.array([], dtype=float)
    pooled_a = np.concatenate(pooled_adder) if pooled_adder else np.array([], dtype=float)
    union = np.concatenate([pooled_s, pooled_a]) if (pooled_s.size or pooled_a.size) else np.array([], dtype=float)
    xlim = _xlim_from_pooled(union, q=q_xlim) if union.size else None

    if union.size:
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))

        axes[0, 0].hist(pooled_s, bins=bins, alpha=0.8, density=True)
        axes[0, 0].set_title("POOLED per-cell LL PDF — sizer (dataset-level θ̂)")
        axes[0, 0].set_xlabel("per-cycle log-likelihood contribution")
        axes[0, 0].set_ylabel("density")
        axes[0, 0].grid(alpha=0.25, linestyle="--")

        xs, ys = _ecdf(pooled_s)
        axes[0, 1].plot(xs, ys, lw=2.0, alpha=0.9)
        axes[0, 1].set_title("POOLED per-cell LL CDF — sizer (dataset-level θ̂)")
        axes[0, 1].set_xlabel("per-cycle log-likelihood contribution")
        axes[0, 1].set_ylabel("CDF")
        axes[0, 1].set_ylim(-0.02, 1.02)
        axes[0, 1].grid(alpha=0.25, linestyle="--")

        axes[1, 0].hist(pooled_a, bins=bins, alpha=0.8, density=True, color="#d95f02")
        axes[1, 0].set_title("POOLED per-cell LL PDF — adder (dataset-level θ̂)")
        axes[1, 0].set_xlabel("per-cycle log-likelihood contribution")
        axes[1, 0].set_ylabel("density")
        axes[1, 0].grid(alpha=0.25, linestyle="--")

        xs, ys = _ecdf(pooled_a)
        axes[1, 1].plot(xs, ys, lw=2.0, alpha=0.9, color="#d95f02")
        axes[1, 1].set_title("POOLED per-cell LL CDF — adder (dataset-level θ̂)")
        axes[1, 1].set_xlabel("per-cycle log-likelihood contribution")
        axes[1, 1].set_ylabel("CDF")
        axes[1, 1].set_ylim(-0.02, 1.02)
        axes[1, 1].grid(alpha=0.25, linestyle="--")

        if xlim is not None:
            for ax in axes.ravel():
                ax.set_xlim(*xlim)

        fig.suptitle(f"POOLED — per-cycle LL contributions (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig.savefig(os.path.join(pooled_dir, "per_cell_ll_pdf_cdf_POOLED.png"), dpi=dpi)
        plt.close(fig)

    return save_dir


def plot_per_cell_ll_overlay_dataset_level(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    device: str = "cpu",
    save_dir: str | None = None,
    dpi: int = 160,
    bins: int = 80,
    q_xlim: tuple[float, float] = (0.005, 0.995),
    max_cells_per_dataset: int | None = None,
    include_initial: bool = False,
    alpha_cap: float = 50.0,
) -> str:
    """
    (6) Per-cell LL overlay (sizer vs adder)
    Creates:
      - <dataset>/per_cell_ll_pdf_cdf_overlay.png (1x2 overlay)
      - POOLED/per_cell_ll_pdf_cdf_overlay_POOLED.png
    """
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots_dataset_level")
    os.makedirs(save_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must match --datasets length")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)

    rng = np.random.default_rng(0)
    pooled_s, pooled_a = [], []

    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    for ds_name in names:
        ds_path = path_by_name.get(ds_name, None)
        if ds_path is None:
            continue

        row = df[df["dataset"].astype(str) == str(ds_name)]
        if len(row) == 0:
            continue
        row = row.iloc[0]

        mu_s, tau_s, sig_s = float(row["mu_hat_sizer"]), float(row["tau_hat_sizer"]), float(row["sigma_hat_sizer"])
        mu_a, tau_a, sig_a = float(row["mu_hat_adder"]), float(row["tau_hat_adder"]), float(row["sigma_hat_adder"])

        if not (np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and tau_s > 0 and sig_s > 0):
            continue
        if not (np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and tau_a > 0 and sig_a > 0):
            continue

        per_s, per_a, _ = compute_per_cell_arrays_for_dataset(
            ds_path,
            theta_sizer=(mu_s, tau_s, sig_s),
            theta_adder=(mu_a, tau_a, sig_a),
            sur_sizer=sur_sizer,
            sur_adder=sur_adder,
            device=device,
            alpha_cap=alpha_cap,
            include_initial_sizer_adder=include_initial,
            include_initial_ratio=False,
            max_cells=max_cells_per_dataset,
            rng=rng,
        )

        if per_s.size:
            pooled_s.append(per_s)
        if per_a.size:
            pooled_a.append(per_a)

        xlim = _xlim_from_data_union([per_s, per_a], q=q_xlim)

        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        if per_s.size:
            ax_pdf.hist(per_s, bins=bins, density=True, alpha=0.45, label=f"sizer (n={per_s.size})")
        if per_a.size:
            ax_pdf.hist(per_a, bins=bins, density=True, alpha=0.45, label=f"adder (n={per_a.size})")
        ax_pdf.set_title("Per-cell log-likelihood PDF (overlay)")
        ax_pdf.set_xlabel("per-cycle log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_pdf.legend(frameon=False)

        if per_s.size:
            xs, ys = _ecdf(per_s)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="sizer")
        if per_a.size:
            xs, ys = _ecdf(per_a)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="adder")
        ax_cdf.set_title("Per-cell log-likelihood CDF (overlay)")
        ax_cdf.set_xlabel("per-cycle log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_cdf.legend(frameon=False)

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"{ds_name} — per-cycle LL overlay (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig.savefig(os.path.join(out_dir, "per_cell_ll_pdf_cdf_overlay.png"), dpi=dpi)
        plt.close(fig)

    # pooled overlay
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    pooled_s = np.concatenate(pooled_s) if pooled_s else np.array([], dtype=float)
    pooled_a = np.concatenate(pooled_a) if pooled_a else np.array([], dtype=float)
    union = np.concatenate([pooled_s, pooled_a]) if (pooled_s.size or pooled_a.size) else np.array([], dtype=float)

    if union.size:
        xlim = _xlim_from_pooled(union, q=q_xlim)
        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        ax_pdf.hist(pooled_s, bins=bins, density=True, alpha=0.45, label=f"sizer (n={pooled_s.size})")
        ax_pdf.hist(pooled_a, bins=bins, density=True, alpha=0.45, label=f"adder (n={pooled_a.size})")
        ax_pdf.set_title("POOLED per-cell LL PDF (overlay)")
        ax_pdf.set_xlabel("per-cycle log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_pdf.legend(frameon=False)

        xs, ys = _ecdf(pooled_s)
        ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="sizer")
        xs, ys = _ecdf(pooled_a)
        ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="adder")
        ax_cdf.set_title("POOLED per-cell LL CDF (overlay)")
        ax_cdf.set_xlabel("per-cycle log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_cdf.legend(frameon=False)

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"POOLED — per-cycle LL overlay (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig.savefig(os.path.join(pooled_dir, "per_cell_ll_pdf_cdf_overlay_POOLED.png"), dpi=dpi)
        plt.close(fig)

    return save_dir


def plot_per_cell_ll_ratio_distributions_dataset_level(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    device: str = "cpu",
    save_dir: str | None = None,
    dpi: int = 160,
    bins: int = 80,
    q_xlim: tuple[float, float] = (0.005, 0.995),
    max_cells_per_dataset: int | None = None,
    include_initial: bool = True,
    alpha_cap: float = 50.0,
) -> str:
    """
    (7) Per-cell log-likelihood ratio distributions
    ratio_k = ll_sizer_k(theta_hat_sizer) - ll_adder_k(theta_hat_adder)

    Creates:
      - <dataset>/per_cell_ll_ratio_pdf_cdf.png
      - POOLED/per_cell_ll_ratio_pdf_cdf_POOLED.png
    """
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots_dataset_level")
    os.makedirs(save_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must match --datasets length")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)

    rng = np.random.default_rng(0)
    pooled_ratios = []

    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    for ds_name in names:
        ds_path = path_by_name.get(ds_name, None)
        if ds_path is None:
            continue

        row = df[df["dataset"].astype(str) == str(ds_name)]
        if len(row) == 0:
            continue
        row = row.iloc[0]

        mu_s, tau_s, sig_s = float(row["mu_hat_sizer"]), float(row["tau_hat_sizer"]), float(row["sigma_hat_sizer"])
        mu_a, tau_a, sig_a = float(row["mu_hat_adder"]), float(row["tau_hat_adder"]), float(row["sigma_hat_adder"])

        if not (np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and tau_s > 0 and sig_s > 0):
            continue
        if not (np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and tau_a > 0 and sig_a > 0):
            continue

        _, _, ratios = compute_per_cell_arrays_for_dataset(
            ds_path,
            theta_sizer=(mu_s, tau_s, sig_s),
            theta_adder=(mu_a, tau_a, sig_a),
            sur_sizer=sur_sizer,
            sur_adder=sur_adder,
            device=device,
            alpha_cap=alpha_cap,
            include_initial_sizer_adder=False,
            include_initial_ratio=include_initial,
            max_cells=max_cells_per_dataset,
            rng=rng,
        )

        if ratios.size:
            pooled_ratios.append(ratios)

        xlim = _xlim_from_pooled(ratios, q=q_xlim) if ratios.size else None

        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        ax_pdf.hist(ratios, bins=bins, density=True, alpha=0.85)
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_pdf.set_title("Per-cell LL ratio PDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_pdf.set_xlabel("Δ per-cycle log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")

        xs, ys = _ecdf(ratios)
        ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9)
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_cdf.set_title("Per-cell LL ratio CDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_cdf.set_xlabel("Δ per-cycle log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"{ds_name} — per-cycle LL ratio (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig.savefig(os.path.join(out_dir, "per_cell_ll_ratio_pdf_cdf.png"), dpi=dpi)
        plt.close(fig)

    # pooled
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    pooled = np.concatenate(pooled_ratios) if pooled_ratios else np.array([], dtype=float)
    if pooled.size:
        xlim = _xlim_from_pooled(pooled, q=q_xlim)
        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        ax_pdf.hist(pooled, bins=bins, density=True, alpha=0.85)
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_pdf.set_title("POOLED per-cell LL ratio PDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_pdf.set_xlabel("Δ per-cycle log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")

        xs, ys = _ecdf(pooled)
        ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9)
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_cdf.set_title("POOLED per-cell LL ratio CDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_cdf.set_xlabel("Δ per-cycle log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"POOLED — per-cycle LL ratio (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig.savefig(os.path.join(pooled_dir, "per_cell_ll_ratio_pdf_cdf_POOLED.png"), dpi=dpi)
        plt.close(fig)

    return save_dir


def plot_per_cell_ll_ratio_with_dataset_curves_dataset_level(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    device: str = "cpu",
    save_dir: str | None = None,
    dpi: int = 160,
    bins: int = 80,
    q_xlim: tuple[float, float] = (0.005, 0.995),
    max_cells_per_dataset: int | None = None,
    include_initial: bool = True,
    alpha_cap: float = 50.0,
) -> str:
    """
    (8) Pooled per-cell ratio plot with per-dataset curves + pooled union curve.
    Saves to:
      - POOLED/per_cell_ll_ratio_pdf_cdf_POOLED_with_dataset_curves.png
    """
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots_dataset_level")
    os.makedirs(save_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must match --datasets length")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)

    rng = np.random.default_rng(0)

    ds_ratio_map: dict[str, np.ndarray] = {}
    pooled_list = []

    for ds_name in names:
        ds_path = path_by_name.get(ds_name, None)
        if ds_path is None:
            continue

        row = df[df["dataset"].astype(str) == str(ds_name)]
        if len(row) == 0:
            continue
        row = row.iloc[0]

        mu_s, tau_s, sig_s = float(row["mu_hat_sizer"]), float(row["tau_hat_sizer"]), float(row["sigma_hat_sizer"])
        mu_a, tau_a, sig_a = float(row["mu_hat_adder"]), float(row["tau_hat_adder"]), float(row["sigma_hat_adder"])

        if not (np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and tau_s > 0 and sig_s > 0):
            continue
        if not (np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and tau_a > 0 and sig_a > 0):
            continue

        _, _, ratios = compute_per_cell_arrays_for_dataset(
            ds_path,
            theta_sizer=(mu_s, tau_s, sig_s),
            theta_adder=(mu_a, tau_a, sig_a),
            sur_sizer=sur_sizer,
            sur_adder=sur_adder,
            device=device,
            alpha_cap=alpha_cap,
            include_initial_sizer_adder=False,
            include_initial_ratio=include_initial,
            max_cells=max_cells_per_dataset,
            rng=rng,
        )

        if ratios.size:
            ds_ratio_map[ds_name] = ratios
            pooled_list.append(ratios)

    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    pooled = np.concatenate(pooled_list) if pooled_list else np.array([], dtype=float)
    if pooled.size == 0:
        return save_dir

    pooled_xlim = _xlim_from_pooled(pooled, q=q_xlim)

    # Common bin edges for PDF curves
    lo = float(np.quantile(pooled, q_xlim[0]))
    hi = float(np.quantile(pooled, q_xlim[1]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(pooled)), float(np.max(pooled))
        if hi <= lo:
            hi = lo + 1.0
    edges = np.linspace(lo, hi, int(bins) + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])

    items = [(k, v) for k, v in ds_ratio_map.items() if isinstance(v, np.ndarray) and v.size > 0]
    items.sort(key=lambda kv: str(kv[0]))
    n_ds = len(items)

    cmap = plt.get_cmap("tab10" if n_ds <= 10 else "tab20")
    colors = [cmap(i % cmap.N) for i in range(n_ds)]

    fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # PDF curves
    for i, (ds_name, arr) in enumerate(items):
        h, _ = np.histogram(arr, bins=edges, density=True)
        ax_pdf.plot(mids, h, lw=1.2, alpha=0.75, color=colors[i], label=str(ds_name))
    h_pool, _ = np.histogram(pooled, bins=edges, density=True)
    ax_pdf.plot(mids, h_pool, color="k", lw=2.6, alpha=0.95, label="POOLED (union)")
    ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
    ax_pdf.set_title("POOLED per-cell LL ratio PDF (per dataset + union)")
    ax_pdf.set_xlabel("Δ per-cycle log-likelihood contribution\nsizer(θ̂_s) − adder(θ̂_a)")
    ax_pdf.set_ylabel("density")
    ax_pdf.grid(alpha=0.25, linestyle="--")

    # CDF curves
    for i, (ds_name, arr) in enumerate(items):
        xs, ys = _ecdf(arr)
        ax_cdf.plot(xs, ys, lw=1.2, alpha=0.75, color=colors[i], label=str(ds_name))
    xs, ys = _ecdf(pooled)
    ax_cdf.plot(xs, ys, color="k", lw=2.6, alpha=0.95, label="POOLED (union)")
    ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
    ax_cdf.set_title("POOLED per-cell LL ratio CDF (per dataset + union)")
    ax_cdf.set_xlabel("Δ per-cycle log-likelihood contribution\nsizer(θ̂_s) − adder(θ̂_a)")
    ax_cdf.set_ylabel("CDF")
    ax_cdf.set_ylim(-0.02, 1.02)
    ax_cdf.grid(alpha=0.25, linestyle="--")

    if pooled_xlim is not None:
        ax_pdf.set_xlim(*pooled_xlim)
        ax_cdf.set_xlim(*pooled_xlim)

    ncol = 1 if n_ds <= 10 else 2
    ax_pdf.legend(frameon=False, fontsize=8, ncol=ncol, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax_cdf.legend(frameon=False, fontsize=8, ncol=ncol, bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle(f"POOLED — per-cell LL ratio (include_initial={include_initial})", fontsize=13)
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(
        os.path.join(pooled_dir, "per_cell_ll_ratio_pdf_cdf_POOLED_with_dataset_curves.png"),
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(fig)

    return save_dir


# ======================================
# Dataset-level: theta_u scatter-pair plots
# ======================================

def plot_theta_u_scatter_pairs_dataset_level(
    results_csv_path: str,
    save_dir: str | None = None,
    dpi: int = 160,
    log_tau: bool = False,
    show: bool = False,
) -> str:
    """
    (9) θu scatter-pair plots (mu,tau,sigma) at dataset level:
    One point per dataset (across datasets).

    Produces (in POOLED/):
      - theta_u_scatter_pairs_sizer.png
      - theta_u_scatter_pairs_adder.png

    Legend:
      - Colors correspond to *dataset names* (one legend entry per dataset).
      - This assumes one row per dataset in the results CSV (as produced by dataset-level MLE).

    Requires columns:
      - dataset
      - mu_hat_sizer, tau_hat_sizer, sigma_hat_sizer
      - mu_hat_adder, tau_hat_adder, sigma_hat_adder
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines

    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots_dataset_level")
    os.makedirs(save_dir, exist_ok=True)

    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    if "dataset" not in df.columns:
        raise ValueError("CSV must contain a 'dataset' column.")

    # --- Ensure one row per dataset (defensive) ---
    # If duplicates exist, keep the first occurrence (or you can aggregate).
    df = df.copy()
    df["dataset"] = df["dataset"].astype(str)
    df = df.drop_duplicates(subset=["dataset"], keep="first")

    # --- Color map: dataset name -> color ---
    dataset_names = sorted(df["dataset"].unique().tolist())
    n_ds = len(dataset_names)

    # Choose a colormap that can handle many entries reasonably.
    # tab20 gives 20 distinct colors; beyond that we cycle (still works, but repeats).
    cmap = plt.get_cmap("tab10" if n_ds <= 10 else "tab20")
    ds_to_color = {name: cmap(i % cmap.N) for i, name in enumerate(dataset_names)}

    # Build legend handles (one per dataset)
    handles = [
        mlines.Line2D(
            [], [], linestyle="None", marker="o", markersize=7,
            color=ds_to_color[name], label=name
        )
        for name in dataset_names
    ]

    # Legend columns (helps when many datasets)
    if n_ds <= 10:
        legend_ncol = 1
    elif n_ds <= 20:
        legend_ncol = 2
    else:
        legend_ncol = 3

    def _prep_frame(mu_c: str, tau_c: str, sig_c: str) -> pd.DataFrame:
        s = df.copy()
        for c in [mu_c, tau_c, sig_c]:
            if c not in s.columns:
                raise ValueError(f"CSV missing required column: {c}")
            s[c] = pd.to_numeric(s[c], errors="coerce")

        # Keep finite + valid for tau/sigma
        s = s[np.isfinite(s[mu_c]) & np.isfinite(s[tau_c]) & np.isfinite(s[sig_c])]
        s = s[(s[tau_c] > 0) & (s[sig_c] > 0)]
        return s

    def _plot_one(hyp: str):
        if hyp == "sizer":
            mu_c, tau_c, sig_c = "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer"
            out = os.path.join(pooled_dir, "theta_u_scatter_pairs_sizer.png")
        elif hyp == "adder":
            mu_c, tau_c, sig_c = "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder"
            out = os.path.join(pooled_dir, "theta_u_scatter_pairs_adder.png")
        else:
            raise ValueError("hyp must be 'sizer' or 'adder'.")

        s = _prep_frame(mu_c, tau_c, sig_c)
        if len(s) == 0:
            return

        mu = s[mu_c].to_numpy(dtype=float)
        tau = s[tau_c].to_numpy(dtype=float)
        sig = s[sig_c].to_numpy(dtype=float)

        tau_plot = np.log10(tau) if log_tau else tau
        tau_label = "log10(tau_hat)" if log_tau else "tau_hat"

        # Colors: per dataset
        colors = [ds_to_color[name] for name in s["dataset"].astype(str).to_list()]

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))

        # (mu, tau)
        axes[0].scatter(mu, tau_plot, s=48, alpha=0.75, linewidths=0, c=colors)
        axes[0].set_xlabel("mu_hat")
        axes[0].set_ylabel(tau_label)
        axes[0].set_title(f"{hyp}: (mu, tau)")
        axes[0].grid(alpha=0.25, linestyle="--")

        # (mu, sigma)
        axes[1].scatter(mu, sig, s=48, alpha=0.75, linewidths=0, c=colors)
        axes[1].set_xlabel("mu_hat")
        axes[1].set_ylabel("sigma_hat")
        axes[1].set_title(f"{hyp}: (mu, sigma)")
        axes[1].grid(alpha=0.25, linestyle="--")

        # (tau, sigma)
        axes[2].scatter(tau_plot, sig, s=48, alpha=0.75, linewidths=0, c=colors)
        axes[2].set_xlabel(tau_label)
        axes[2].set_ylabel("sigma_hat")
        axes[2].set_title(f"{hyp}: (tau, sigma)")
        axes[2].grid(alpha=0.25, linestyle="--")

        # Figure-level legend (dataset names)
        fig.legend(
            handles=handles,
            title="dataset",
            frameon=False,
            fontsize=9,
            title_fontsize=10,
            ncol=legend_ncol,
            bbox_to_anchor=(1.01, 1.0),
            loc="upper left",
        )

        fig.suptitle(f"Dataset-level θu scatter pairs — {hyp}", fontsize=13)

        # Leave room on right for legend
        fig.tight_layout(rect=[0, 0.02, 0.84, 0.92])
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        plt.close(fig)

    # Make both plots (each with dataset-name legend)
    _plot_one("sizer")
    _plot_one("adder")

    return save_dir

# -----------------------------
# I/O: load .pt/.pkl datasets
# -----------------------------
def load_observations_and_gt(path: str):
    """
    Returns:
      obs: np.ndarray shape (L, Gmax, 4) = [f, xb, xd, T]
      gt_theta_u_list: list[dict] length L, or None (real data)
      lineage_ids: list of original lineage Ids (for CSV) or [0..L-1] (synthetic)
    """
    p = Path(path)
    ext = p.suffix.lower()

    # CSV (real datasets)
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
            obs[i, :a.shape[0], :] = a
        return obs, None, lineage_ids

    # PT/PKL (synthetic datasets)
    if ext not in {".pt", ".pkl", ".pickle"}:
        raise ValueError(f"Unsupported file extension: {ext}")

    with open(path, "rb") as f:
        try:
            obj = pickle.load(f)
        except Exception:
            f.seek(0)
            obj = torch.load(f, map_location="cpu")

    if not isinstance(obj, dict) or "observations" not in obj:
        raise ValueError(f"{path} does not contain a dict with key 'observations'.")

    obs = np.asarray(obj["observations"], dtype=float)
    if obs.ndim != 3 or obs.shape[2] != 4:
        raise ValueError(f"'observations' must have shape (L, G, 4), got {obs.shape}")

    gt = obj.get("gt_theta_u_list", None)
    lineage_ids = list(range(obs.shape[0]))
    if gt is not None and len(gt) != obs.shape[0]:
        raise ValueError(f"gt_theta_u_list length {len(gt)} != n_lineages {obs.shape[0]}")
    return obs, gt, lineage_ids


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
# Generalized-gamma log-pdf
# -----------------------------
def gengamma_logpdf(T: torch.Tensor, a: torch.Tensor, c: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    SciPy-style generalized-gamma log-density for x>0, a>0, c>0, scale>0.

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


def normal_logpdf(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    sigma = torch.clamp(sigma, min=eps)
    z = (x - mu) / sigma
    return -0.5 * (np.log(2.0 * np.pi) + 2.0 * torch.log(sigma) + z * z)


# -----------------------------
# Bounds from CSV (same logic)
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


def deduce_theta_bounds(csv_sizer: str, prefer_bootstrap: bool = True, dataset_filter: Optional[str] = None):
    """
    Deduce bounds for theta_u from a CSV. Tau policy: for adder, use the same tau envelope as sizer.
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
# Likelihood: per lineage tensors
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

    xb_safe = np.maximum(xb, 1e-8)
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


# -----------------------------
# Dataset log-likelihood (shared theta_u)
# -----------------------------
def loglik_dataset(
    theta_u: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    hyp: str,
    lineages: List[Dict[str, torch.Tensor]],
    surrogate: SurrogateGengamma,
    batch_size: int = 200000,
) -> torch.Tensor:
    """
    Dataset log-likelihood under hypothesis hyp with surrogate FPTD, shared theta_u.

    ll = sum_over_lineages [ ll0(lineage) + sum_{k>=1} ll_fpt(k) ].

    For speed, we concatenate per-cycle features across all lineages and do
    the surrogate forward pass in chunks (batch_size), then sum logpdfs.
    """
    mu_u, tau_u, sig_u = theta_u
    device = mu_u.device
    dtype = torch.get_default_dtype()

    # Initial terms across lineages
    y0_list = []
    # Per-cycle concatenation buffers
    Tk_all = []
    u0_all = []
    xb_all = []
    alpha_all = []

    for lin in lineages:
        xb = lin["xb"]
        xd = lin["xd"]
        T = lin["T"]
        alpha = lin["alpha"]
        delta = lin["delta"]

        y0 = xd[0] if hyp == "sizer" else delta[0]
        y0_list.append(y0)

        # cycles 1..end contribute FPT terms (consistent with your lineage code)
        if xb.numel() >= 2:
            u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
            xb_k = xb[1:]
            alpha_k = alpha[1:]
            Tk = T[1:]

            # append
            Tk_all.append(Tk)
            u0_all.append(u0_prev)
            xb_all.append(xb_k)
            alpha_all.append(alpha_k)

    if len(y0_list) == 0:
        return torch.tensor(-1e30, device=device, dtype=dtype)

    y0s = torch.stack(y0_list)
    ll0 = torch.sum(normal_logpdf(y0s, mu_u, sig_u))

    # If no FPT terms exist (degenerate), return ll0
    if len(Tk_all) == 0:
        ll = torch.where(torch.isfinite(ll0), ll0, torch.tensor(-1e30, device=device, dtype=dtype))
        return ll

    Tk = torch.cat(Tk_all, dim=0)
    u0_prev = torch.cat(u0_all, dim=0)
    xb_k = torch.cat(xb_all, dim=0)
    alpha_k = torch.cat(alpha_all, dim=0)

    eps = 1e-12
    # Feature matrix (M, 12)
    feats = torch.stack(
        [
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
        ],
        dim=1,
    )

    # Forward in chunks to control memory
    ll_fpt_sum = torch.tensor(0.0, device=device, dtype=dtype)
    M = feats.shape[0]

    for start in range(0, M, batch_size):
        end = min(M, start + batch_size)
        feats_b = feats[start:end]
        Tk_b = Tk[start:end]

        Xs = (feats_b - surrogate.x_mean) / surrogate.x_scale
        Yhat_s = surrogate.model(Xs)
        Yhat = Yhat_s * surrogate.y_scale + surrogate.y_mean

        log_a = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_c = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        log_scale = torch.clamp(Yhat[:, 2], -12.0, 12.0)

        a = torch.exp(log_a)
        c = torch.exp(log_c)
        scale = torch.exp(log_scale)

        ll_fpt = gengamma_logpdf(Tk_b, a, c, scale)
        ll_fpt_sum = ll_fpt_sum + torch.sum(ll_fpt)

    ll = ll0 + ll_fpt_sum
    ll = torch.where(torch.isfinite(ll), ll, torch.tensor(-1e30, device=device, dtype=dtype))
    return ll


# -----------------------------
# Bounded parameterization + optimization
# -----------------------------
class ThetaParam(nn.Module):
    """Unconstrained -> bounded (mu, tau, sigma) parameterization."""

    def __init__(self, bounds: Dict[str, Tuple[float, float]], device: torch.device, force_mu_positive: bool = True):
        super().__init__()
        mu_lo, mu_hi = bounds["mu"]
        tau_lo, tau_hi = bounds["tau"]
        sig_lo, sig_hi = bounds["sigma"]

        # IMPORTANT: log(mu) is used as a feature in the surrogate pipeline.
        # If bounds allow mu <= 0, log(mu) is ill-defined; we clamp, but better to ensure positivity.
        if force_mu_positive:
            mu_lo = max(float(mu_lo), 1e-6)
            mu_hi = max(float(mu_hi), mu_lo * 1.01)

        self.mu_lo = float(mu_lo)
        self.mu_hi = float(mu_hi)
        self.log_tau_lo = float(np.log(max(float(tau_lo), 1e-12)))
        self.log_tau_hi = float(np.log(max(float(tau_hi), max(float(tau_lo), 1e-12) * 1.01)))
        self.log_sig_lo = float(np.log(max(float(sig_lo), 1e-12)))
        self.log_sig_hi = float(np.log(max(float(sig_hi), max(float(sig_lo), 1e-12) * 1.01)))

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


def _init_theta_from_values(theta: ThetaParam, bounds: Dict[str, Tuple[float, float]], mu0: float, tau0: float, sig0: float):
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    # Ensure positive for log mapping
    mu0 = max(mu0, 1e-6)
    tau0 = max(tau0, 1e-12)
    sig0 = max(sig0, 1e-12)

    mu_lo = max(mu_lo, 1e-6)
    mu_hi = max(mu_hi, mu_lo * 1.01)

    s_mu = (mu0 - mu_lo) / max(mu_hi - mu_lo, 1e-12)
    s_tau = (np.log(tau0) - np.log(tau_lo)) / max(np.log(tau_hi) - np.log(tau_lo), 1e-12)
    s_sig = (np.log(sig0) - np.log(sig_lo)) / max(np.log(sig_hi) - np.log(sig_lo), 1e-12)

    with torch.no_grad():
        theta.p_mu.copy_(torch.tensor(_logit(s_mu), device=theta.p_mu.device, dtype=theta.p_mu.dtype))
        theta.p_tau.copy_(torch.tensor(_logit(s_tau), device=theta.p_tau.device, dtype=theta.p_tau.dtype))
        theta.p_sig.copy_(torch.tensor(_logit(s_sig), device=theta.p_sig.device, dtype=theta.p_sig.dtype))


def presample_seeds_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    hyp: str,
    surrogate: SurrogateGengamma,
    bounds: Dict[str, Tuple[float, float]],
    rng: np.random.Generator,
    n_samples: int = 300,
    topk: int = 10,
    batch_size: int = 200000,
) -> List[Tuple[float, float, float]]:
    """
    Randomly sample theta candidates and return top-k feasible seeds by dataset loglik.
    Uses no_grad for speed (seed screening only).
    """
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    # enforce positivity due to log(mu) feature
    mu_lo = max(mu_lo, 1e-6)
    mu_hi = max(mu_hi, mu_lo * 1.01)

    device = lineages[0]["xb"].device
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
            ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if not cands:
        mu0 = 0.5 * (mu_lo + mu_hi)
        tau0 = float(np.sqrt(tau_lo * tau_hi))
        sig0 = float(np.sqrt(sig_lo * sig_hi))
        return [(mu0, tau0, sig0)]

    cands.sort(key=lambda t: t[0], reverse=True)
    seeds = [(mu, tau, sig) for _, mu, tau, sig in cands[:max(1, int(topk))]]
    return seeds


def fit_theta_mle_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    hyp: str,
    surrogate: SurrogateGengamma,
    bounds: Dict[str, Tuple[float, float]],
    steps: int = 600,
    lr: float = 5e-3,
    lbfgs_steps: int = 150,
    restarts: int = 10,
    presample: int = 300,
    presample_topk: int = 10,
    rng: Optional[np.random.Generator] = None,
    verbose: bool = False,
    batch_size: int = 200000,
) -> Tuple[float, Optional[Tuple[float, float, float]]]:
    """
    Maximize dataset log-likelihood for one dataset and hypothesis.
    Strategy:
      1) presample random candidates -> top-k seeds
      2) local optimization from several seeds (restarts)
      3) return best solution
    """
    rng = rng if rng is not None else np.random.default_rng()
    device = lineages[0]["xb"].device

    # enforce positivity for mu due to log(mu) feature
    mu_lo, mu_hi = bounds["mu"]
    bounds = dict(bounds)
    bounds["mu"] = (max(mu_lo, 1e-6), max(mu_hi, max(mu_lo, 1e-6) * 1.01))

    seeds = presample_seeds_dataset(
        lineages, hyp, surrogate, bounds, rng=rng,
        n_samples=presample, topk=presample_topk, batch_size=batch_size
    )

    best_ll = -float("inf")
    best_params: Optional[Tuple[float, float, float]] = None

    restarts = max(1, int(restarts))
    for r in range(restarts):
        theta = ThetaParam(bounds, device=device, force_mu_positive=True)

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
            ll = loglik_dataset((mu, tau, sig), hyp, lineages, surrogate, batch_size=batch_size)
            loss = -ll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(theta.parameters(), 5.0)
            opt.step()

        if lbfgs_steps > 0:
            opt2 = torch.optim.LBFGS(theta.parameters(), max_iter=int(lbfgs_steps), line_search_fn="strong_wolfe")

            def closure():
                opt2.zero_grad(set_to_none=True)
                mu, tau, sig = theta()
                ll = loglik_dataset((mu, tau, sig), hyp, lineages, surrogate, batch_size=batch_size)
                (-ll).backward()
                return -ll

            try:
                opt2.step(closure)
            except Exception:
                pass

        with torch.no_grad():
            mu, tau, sig = theta()
            ll = loglik_dataset((mu, tau, sig), hyp, lineages, surrogate, batch_size=batch_size)
            llv = float(ll.detach().cpu())
            if np.isfinite(llv) and llv > best_ll:
                best_ll = llv
                best_params = (float(mu.detach().cpu()), float(tau.detach().cpu()), float(sig.detach().cpu()))

        if verbose and best_params is not None:
            print(f" {hyp} restart {r+1}/{restarts}: ll={best_ll:.3f} mu={best_params[0]:.4g} tau={best_params[1]:.4g} sig={best_params[2]:.4g}")

    if best_params is None:
        return -1e30, None
    return best_ll, best_params


# -----------------------------
# Misc
# -----------------------------
def infer_truth_from_name(path: str) -> str:
    name = Path(path).name.lower()
    if "adder" in name:
        return "adder"
    if "sizer" in name:
        return "sizer"
    return "unknown"


def _try_dataset_gt(gt_theta_u_list, U0, T0):
    """
    Attempt to extract a dataset-level GT theta_u if the synthetic dataset provides it.
    Many synthetic generators store the same GT theta per lineage. If so, return it.
    Otherwise return NaNs.
    """
    if gt_theta_u_list is None or len(gt_theta_u_list) == 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    mus, taus, sigs = [], [], []
    for entry in gt_theta_u_list:
        if isinstance(entry, dict):
            mus.append(float(entry.get("mu_u", np.nan)))
            taus.append(float(entry.get("tau_u", np.nan)))
            sigs.append(float(entry.get("sigma_u", np.nan)))

    mus = np.asarray(mus, dtype=float)
    taus = np.asarray(taus, dtype=float)
    sigs = np.asarray(sigs, dtype=float)

    if np.all(~np.isfinite(mus)) or np.all(~np.isfinite(taus)) or np.all(~np.isfinite(sigs)):
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    # Use medians (robust) as a dataset-level GT summary
    gt_mu = float(np.nanmedian(mus))
    gt_tau = float(np.nanmedian(taus))
    gt_sig = float(np.nanmedian(sigs))

    gt_mu_dim = gt_mu / U0 if np.isfinite(gt_mu) else np.nan
    gt_sig_dim = gt_sig / U0 if np.isfinite(gt_sig) else np.nan
    gt_tau_dim = gt_tau / T0 if np.isfinite(gt_tau) else np.nan

    return (gt_mu, gt_tau, gt_sig, gt_mu_dim, gt_tau_dim, gt_sig_dim)


# -----------------------------
# Main driver
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, help="Paths to synthetic .pt/.pkl datasets (or CSV real data)")
    ap.add_argument("--names", nargs="+", default=None, help="Optional display names aligned with --datasets")

    # Keep same args as ml_estimation.py for call-compatibility
    ap.add_argument("--csv-sizer", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_sizer.csv", required=False)
    ap.add_argument("--csv-adder", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_adder.csv", required=False)
    ap.add_argument("--bounds-dataset", default=None, help="Optional substring to restrict CSV rows when deducing bounds")

    ap.add_argument("--model-sizer", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/sizer/mlp_gengamma_predictor.pt", required=False)
    ap.add_argument("--scaler-sizer", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/sizer/mlp_gengamma_scalers.npz", required=False)
    ap.add_argument("--model-adder", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/adder/mlp_gengamma_predictor.pt", required=False)
    ap.add_argument("--scaler-adder", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/adder/mlp_gengamma_scalers.npz", required=False)

    ap.add_argument("--device", default="cpu", help="cpu/cuda")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--lbfgs-steps", type=int, default=150)
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--presample", type=int, default=300)
    ap.add_argument("--presample-topk", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha-cap", type=float, default=50.0, help="Cap for computed alpha to avoid OOD features")

    # NOTE: max-lineages is now used to cap how many lineages are included in the dataset-level fit
    ap.add_argument("--max-lineages", type=int, default=1000000)

    # NEW DEFAULT OUTPUT PATHS (different than ml_estimation.py)
    ap.add_argument(
        "--out",
        default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/ml_per_dataset_results.csv",
        help="Output CSV (dataset-level results).",
    )
    ap.add_argument(
        "--summary",
        default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/ml_per_dataset_summary.json",
        help="Output summary JSON (dataset-level).",
    )

    # Optional: batch size for surrogate evaluation inside dataset likelihood
    ap.add_argument("--batch-size", type=int, default=200000, help="Chunk size for surrogate forward pass (dataset likelihood).")

    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not(os.path.exists(args.summary)):
        rng = np.random.default_rng(args.seed)
        dev = torch.device(args.device)
    
        # Load surrogates
        sur_sizer = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device)
        sur_adder = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device)
    
        # bounds from CSV (sizer CSV contains both hypotheses in your pipeline)
        bounds_all = deduce_theta_bounds(args.csv_sizer, prefer_bootstrap=True, dataset_filter=args.bounds_dataset)
    
        # Results: one row per dataset
        rows = []
        conf = {"tp_sizer": 0, "tp_adder": 0, "fp_sizer": 0, "fp_adder": 0, "n_scored": 0}
    
        # dataset display names
        if args.names is None:
            names = [Path(p).name for p in args.datasets]
        else:
            if len(args.names) != len(args.datasets):
                raise ValueError("--names must have same length as --datasets")
            names = args.names
    
        for ds_path, ds_display in zip(args.datasets, names):
            truth = infer_truth_from_name(ds_path)
            print(f"\n=== Dataset: {ds_path} (truth={truth}) ===")
    
            obs, gt_theta_u_list, lineage_ids = load_observations_and_gt(ds_path)
            obs_n, U0, T0 = normalize_dataset(obs)
            L, G, _ = obs_n.shape
            print(f"Loaded obs: lineages={L}, generations(max)={G}. Normalization U0={U0:.4g}, T0={T0:.4g}")
    
            # Build lineage tensors for all valid lineages (or subset up to max-lineages)
            n_use = min(L, int(args.max_lineages))
            lineages = []
            n_skipped = 0
            for lid in range(n_use):
                lin_np = obs_n[lid]
                lin = lineage_tensors(lin_np, device=dev, alpha_cap=float(args.alpha_cap))
                if not lin:
                    n_skipped += 1
                    continue
                lineages.append(lin)
    
            print(f"Valid lineages used in fit: {len(lineages)} (skipped={n_skipped})")
            if len(lineages) == 0:
                rows.append({
                    "dataset": ds_display,
                    "truth": truth,
                    "pred": "undetermined",
                    "log_r": np.nan,
                    "ll_sizer": np.nan,
                    "ll_adder": np.nan,
                    "mu_hat_sizer": np.nan,
                    "tau_hat_sizer": np.nan,
                    "sigma_hat_sizer": np.nan,
                    "mu_hat_adder": np.nan,
                    "tau_hat_adder": np.nan,
                    "sigma_hat_adder": np.nan,
                    "U0": U0, "T0": T0,
                    "n_lineages_total": int(L),
                    "n_lineages_used": 0,
                    "n_skipped": int(n_skipped),
                })
                continue
    
            # Fit dataset-level MLE for each hypothesis
            ll_s, th_s = fit_theta_mle_dataset(
                lineages, "sizer", sur_sizer, bounds_all["sizer"],
                steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                rng=rng, verbose=args.verbose, batch_size=int(args.batch_size)
            )
    
            ll_a, th_a = fit_theta_mle_dataset(
                lineages, "adder", sur_adder, bounds_all["adder"],
                steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                rng=rng, verbose=args.verbose, batch_size=int(args.batch_size)
            )
    
            ok_s = (th_s is not None) and np.isfinite(ll_s) and (ll_s > -1e20)
            ok_a = (th_a is not None) and np.isfinite(ll_a) and (ll_a > -1e20)
    
            if (not ok_s) and (not ok_a):
                pred = "undetermined"
                log_r = np.nan
            elif ok_s and (not ok_a):
                pred = "sizer"
                log_r = np.inf
            elif ok_a and (not ok_s):
                pred = "adder"
                log_r = -np.inf
            else:
                log_r = ll_s - ll_a
                pred = "sizer" if log_r > 0 else "adder"
    
            # Update confusion stats (dataset-level)
            if truth in ("sizer", "adder") and pred in ("sizer", "adder"):
                conf["n_scored"] += 1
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
    
            # Try to summarize GT if synthetic provides it
            gt_mu, gt_tau, gt_sig, gt_mu_dim, gt_tau_dim, gt_sig_dim = _try_dataset_gt(gt_theta_u_list, U0, T0)
    
            rows.append({
                "dataset": ds_display,
                "truth": truth,
                "pred": pred,
                "log_r": log_r,
                "ll_sizer": ll_s,
                "ll_adder": ll_a,
                "mu_hat_sizer": (np.nan if th_s is None else th_s[0]),
                "tau_hat_sizer": (np.nan if th_s is None else th_s[1]),
                "sigma_hat_sizer": (np.nan if th_s is None else th_s[2]),
                "mu_hat_adder": (np.nan if th_a is None else th_a[0]),
                "tau_hat_adder": (np.nan if th_a is None else th_a[1]),
                "sigma_hat_adder": (np.nan if th_a is None else th_a[2]),
                "U0": U0,
                "T0": T0,
                "n_lineages_total": int(L),
                "n_lineages_used": int(len(lineages)),
                "n_skipped": int(n_skipped),
    
                # optional GT summaries (mostly for synthetic)
                "gt_mu_u": gt_mu,
                "gt_tau_u": gt_tau,
                "gt_sigma_u": gt_sig,
                "gt_mu_u_dim": gt_mu_dim,
                "gt_tau_u_dim": gt_tau_dim,
                "gt_sigma_u_dim": gt_sig_dim,
            })
    
            print(f"Dataset prediction: pred={pred}, log_r={log_r}, ll_s={ll_s:.3f}, ll_a={ll_a:.3f}")
    
        # Write CSV
        out_df = pd.DataFrame(rows)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        out_df.to_csv(args.out, index=False)
    
        # Write summary JSON
        denom = conf["tp_sizer"] + conf["tp_adder"] + conf["fp_sizer"] + conf["fp_adder"]
        acc = (conf["tp_sizer"] + conf["tp_adder"]) / denom if denom > 0 else None
        summary = {
            "n_datasets": int(len(rows)),
            "n_scored": int(conf["n_scored"]),
            "accuracy_scored": acc,
            "tp_sizer": int(conf["tp_sizer"]),
            "tp_adder": int(conf["tp_adder"]),
            "fp_sizer": int(conf["fp_sizer"]),
            "fp_adder": int(conf["fp_adder"]),
            "notes": "Dataset-level scoring excludes 'undetermined' and 'unknown' truth labels.",
        }
    
        import json
        os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=2)
    
        print(f"\nSaved dataset-level results to: {args.out}")
        print(f"Saved dataset-level summary to: {args.summary}")
        print("Summary:", summary)

    # Plots (saved to a different folder name than lineage-level)
    plot_dir = plot_ml_summary_from_csv(args.out, save_dir=None, show=False, dpi=160)
    # Existing basic summary plots
    

    # (5) Per-cell LL distributions (2x2)
    plot_per_cell_ll_distributions_dataset_level(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=args.names,
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        bins=60,
        include_initial=False,          # match lineage-level default call style [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        max_cells_per_dataset=None,
        alpha_cap=float(args.alpha_cap),
    )

    # (6) Overlay LL distributions (1x2)
    plot_per_cell_ll_overlay_dataset_level(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=args.names,
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        bins=80,
        include_initial=False,          # match lineage-level default call style [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        max_cells_per_dataset=None,
        alpha_cap=float(args.alpha_cap),
    )

    # (7) Per-cell ratio distributions (1x2)
    plot_per_cell_ll_ratio_distributions_dataset_level(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=args.names,
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        bins=80,
        include_initial=True,           # match lineage-level default call style [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        max_cells_per_dataset=None,
        alpha_cap=float(args.alpha_cap),
    )

    # (8) Pooled ratio plot with per-dataset curves
    plot_per_cell_ll_ratio_with_dataset_curves_dataset_level(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=args.names,
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        bins=80,
        include_initial=True,           # match lineage-level call style [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        max_cells_per_dataset=None,
        alpha_cap=float(args.alpha_cap),
    )

    # (9) θu scatter-pair plots (across datasets)
    plot_theta_u_scatter_pairs_dataset_level(
        results_csv_path=args.out,
        save_dir=None,
        log_tau=False,
        dpi=160,
        show=False,
    )
    print(f"Saved dataset-level summary plots to: {plot_dir}")


if __name__ == "__main__":
    main()