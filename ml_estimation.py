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
import itertools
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

def _xlim_from_pooled(x: np.ndarray, q=(0.005, 0.995), pad_frac=0.03):
    """
    Robust x-limits from pooled data.
    q: quantile range to keep (e.g. 0.5%..99.5%)
    pad_frac: pad as fraction of (hi-lo)
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None

    lo = float(np.quantile(x, q[0]))
    hi = float(np.quantile(x, q[1]))

    # Fallbacks if quantiles collapse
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
    Create summary plots from the per-lineage output CSV produced by ml_estimation.py.

    NEW:
      - log_r_hist.png becomes a 1x2 figure: PDF (hist) + CDF (empirical), side-by-side.
      - In POOLED/, additionally create a figure with per-dataset PDF & CDF curves,
        plus the pooled distribution ("union") on both panels.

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

    # Helper: empirical CDF
    def _ecdf(x: np.ndarray):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return np.array([]), np.array([])
        xs = np.sort(x)
        ys = np.arange(1, xs.size + 1, dtype=float) / float(xs.size)
        return xs, ys

    # Helper: common bin edges (for comparability)
    def _common_hist_edges(x: np.ndarray, bins=40):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return None
        # robust trimming to avoid extreme tails dominating bins
        lo = np.quantile(x, 0.005)
        hi = np.quantile(x, 0.995)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.min(x)), float(np.max(x))
            if hi <= lo:
                hi = lo + 1.0
        return np.linspace(lo, hi, int(bins) + 1)

    pooled_xlim = None
    if "log_r" in df.columns:
        pooled_xlim = _xlim_from_pooled(_finite(df["log_r"]))
        
    # Determine a stable label ordering
    labels = sorted(set(df["truth"].unique()) | set(df["pred"].unique()))
    preferred = ["sizer", "adder", "undetermined", "unknown"]
    labels = [x for x in preferred if x in labels] + [x for x in labels if x not in preferred]

    # ---------- NEW: pooled per-dataset PDF & CDF figure ----------
    def _plot_logr_pooled_per_dataset(all_df: "pd.DataFrame", out_dir: str, title_suffix: str = "") -> None:
        """
        In POOLED/, plot PDF and CDF of log_r for each dataset as curves, plus pooled union.
        Requires columns: dataset, log_r.
        """
        if "dataset" not in all_df.columns or "log_r" not in all_df.columns:
            return

        # finite pooled data
        pooled_lr = _finite(all_df["log_r"])
        if pooled_lr.size == 0:
            return

        # common edges for PDF curves
        edges = _common_hist_edges(pooled_lr, bins=60)
        if edges is None:
            return
        mids = 0.5 * (edges[:-1] + edges[1:])

        # group by dataset
        groups = list(all_df.groupby("dataset", sort=True))
        n_ds = len(groups)
        if n_ds == 0:
            return

        cmap = plt.get_cmap("tab10" if n_ds <= 10 else "tab20")
        colors = [cmap(i % cmap.N) for i in range(n_ds)]

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.4))

        # per-dataset curves
        for i, (ds_name, sub) in enumerate(groups):
            lr = _finite(sub["log_r"])
            if lr.size == 0:
                continue

            # PDF curve via histogram density on common edges
            h, _ = np.histogram(lr, bins=edges, density=True)
            ax_pdf.plot(mids, h, lw=1.2, alpha=0.75, color=colors[i], label=str(ds_name))

            # CDF curve via ECDF
            xs, ys = _ecdf(lr)
            if xs.size:
                ax_cdf.plot(xs, ys, lw=1.2, alpha=0.75, color=colors[i], label=str(ds_name))

        # pooled / union overlay
        h_pool, _ = np.histogram(pooled_lr, bins=edges, density=True)
        ax_pdf.plot(mids, h_pool, color="k", lw=2.3, alpha=0.95, label="POOLED (union)")

        xs_pool, ys_pool = _ecdf(pooled_lr)
        ax_cdf.plot(xs_pool, ys_pool, color="k", lw=2.3, alpha=0.95, label="POOLED (union)")

        # aesthetics
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)

        ax_pdf.set_title(f"log_r PDF per dataset + pooled{title_suffix}")
        ax_pdf.set_xlabel("log_r")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")

        ax_cdf.set_title(f"log_r CDF per dataset + pooled{title_suffix}")
        ax_cdf.set_xlabel("log_r")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")

        # legends (can get big)
        # put legend outside to avoid clutter; adapt columns
        ncol = 1 if n_ds <= 10 else 2
        ax_pdf.legend(frameon=False, fontsize=8, ncol=ncol, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax_cdf.legend(frameon=False, fontsize=8, ncol=ncol, bbox_to_anchor=(1.02, 1), loc="upper left")
        
        if pooled_xlim is not None:
            ax_pdf.set_xlim(*pooled_xlim)
            ax_cdf.set_xlim(*pooled_xlim)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "log_r_pdf_cdf_per_dataset.png"), dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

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

        # 2) log_r histogram + CDF (side-by-side)  [UPDATED]
        if "log_r" in sub.columns:
            log_r = _finite(sub["log_r"])
            if log_r.size > 0:
                # common edges for this subset
                edges = _common_hist_edges(log_r, bins=40)

                fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.2))

                # PDF (histogram)
                if edges is not None:
                    ax_pdf.hist(log_r, bins=edges, density=False, alpha=0.8)
                else:
                    ax_pdf.hist(log_r, bins=40, alpha=0.8)
                ax_pdf.axvline(0.0, color="k", lw=1.2)
                ax_pdf.set_title(f"log_r PDF (hist) (ll_sizer - ll_adder){title_suffix}")
                ax_pdf.set_xlabel("log_r")
                ax_pdf.set_ylabel("count")
                ax_pdf.grid(alpha=0.25, linestyle="--")

                # CDF (ECDF)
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
                fig.savefig(os.path.join(out_dir, "log_r_hist.png"), dpi=dpi)
                if show:
                    plt.show()
                plt.close(fig)

                # 3) log_r: correct vs incorrect (unchanged)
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

        # 6) Scatter: ll_gt_true vs ll_mle_true (if available)
        if {"ll_gt_true", "ll_mle_true"}.issubset(set(sub.columns)):
            x = sub["ll_gt_true"].to_numpy(dtype=float)
            y = sub["ll_mle_true"].to_numpy(dtype=float)
            m = np.isfinite(x) & np.isfinite(y)

            if np.any(m):
                fig, ax = plt.subplots(figsize=(5.6, 5.2))
                ax.scatter(x[m], y[m], s=18, alpha=0.65, edgecolors="none")
                lo = float(min(np.min(x[m]), np.min(y[m])))
                hi = float(max(np.max(x[m]), np.max(y[m])))
                ax.plot([lo, hi], [lo, hi], "k--", lw=1.0)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
                ax.set_title(f"Surrogate LL at GT vs MLE (true hypothesis){title_suffix}")
                ax.set_xlabel("log-likelihood at ground-truth θu")
                ax.set_ylabel("log-likelihood at MLE θu")
                ax.grid(alpha=0.25, linestyle="--")
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "ll_gt_vs_ll_mle_true.png"), dpi=dpi)
                if show:
                    plt.show()
                plt.close(fig)

        # 7) Histogram: ΔLL = ll_mle_true - ll_gt_true
        if {"ll_gt_true", "ll_mle_true"}.issubset(set(sub.columns)):
            d = sub["ll_mle_true"].to_numpy(dtype=float) - sub["ll_gt_true"].to_numpy(dtype=float)
            d = d[np.isfinite(d)]
            if len(d):
                fig, ax = plt.subplots(figsize=(6.6, 4.2))
                ax.hist(d, bins=40, alpha=0.8)
                ax.axvline(0.0, color="k", lw=1.2)
                ax.set_title(f"ΔLL = LL(MLE) − LL(GT) (true hypothesis){title_suffix}")
                ax.set_xlabel("ΔLL")
                ax.set_ylabel("count")
                ax.grid(alpha=0.25, linestyle="--")
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "delta_ll_mle_minus_gt.png"), dpi=dpi)
                if show:
                    plt.show()
                plt.close(fig)

        # Done

    # ---------- pooled plots ----------
    if make_pooled:
        pooled_dir = os.path.join(save_dir, "POOLED")
        _plot_one(df, pooled_dir, title_suffix=" — pooled")

        # NEW: POOLED-only per-dataset PDF/CDF overlay plot (in addition to union)
        _plot_logr_pooled_per_dataset(df, pooled_dir, title_suffix=" — pooled")

    # ---------- per-dataset plots ----------
    if make_per_dataset:
        if "dataset" not in df.columns:
            print("[WARN] CSV has no 'dataset' column; cannot make per-dataset plots.")
        else:
            for ds_name, sub in df.groupby("dataset", sort=True):
                ds_dir = os.path.join(save_dir, _safe_name(ds_name))
                _plot_one(sub, ds_dir, title_suffix=f" — {ds_name}")

    return save_dir

def plot_per_cell_loglik_distributions(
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
    include_initial: bool = True,
) -> str:
    """
    Compute per-cell (per-cycle) log-likelihood contributions under each mechanism
    using the fitted per-lineage MLE parameters stored in results_csv_path, then
    plot PDF and CDF distributions per dataset and per mechanism.

    Outputs (added into existing summary folders):
      - Each dataset folder:
          per_cell_ll_pdf_cdf.png   (2x2: sizer PDF/CDF on top, adder PDF/CDF bottom)
      - POOLED folder:
          per_cell_ll_pdf_cdf_POOLED.png (union over all datasets)

    Notes:
      - Requires access to datasets paths (datasets) and trained surrogate models.
      - Uses the same feature construction and gengamma log-pdf as loglik_lineage(),
        but returns per-cycle contributions rather than a sum. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    """
    import os
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch
    show = False
    # ---- Load results CSV (per-lineage outputs from ml_estimation.py) ----
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots")
    os.makedirs(save_dir, exist_ok=True)

    # Basic columns needed from results
    need_cols = {"dataset", "lineage_id", "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
                 "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder"}
    missing = need_cols - set(df.columns)
    if missing:
        raise ValueError(f"Results CSV missing required columns: {sorted(missing)}")

    # Helpful if you added lineage_idx (recommended). If not, we'll map by lineage_id.
    have_lineage_idx = "lineage_idx" in df.columns

    # ---- Surrogates ----
    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    dev = torch.device(device)
    dtype = torch.get_default_dtype()

    # ---- Helpers ----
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

    def _xlim_from_pooled(x: np.ndarray, q=(0.005, 0.995), pad_frac=0.03):
        x = _finite(x)
        if x.size == 0:
            return None
        lo = float(np.quantile(x, q[0]))
        hi = float(np.quantile(x, q[1]))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.min(x)), float(np.max(x))
            if hi <= lo:
                hi = lo + 1.0
        pad = pad_frac * (hi - lo)
        return lo - pad, hi + pad

    def _per_cell_contribs(hyp: str, lin: dict, surrogate: SurrogateGengamma,
                           mu: float, tau: float, sigma: float) -> np.ndarray:
        """
        Returns an array of per-cycle log-likelihood contributions under hypothesis hyp:
          contrib[0] = initial normal logpdf
          contrib[1:] = gengamma logpdf terms for Tk = T[1:]
        Sum(contrib) equals loglik_lineage(...) up to numerical differences. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        """
        # tensors
        xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]

        mu_t = torch.tensor(mu, device=xb.device, dtype=dtype)
        tau_t = torch.tensor(tau, device=xb.device, dtype=dtype)
        sig_t = torch.tensor(sigma, device=xb.device, dtype=dtype)

        # initial y0
        y0 = xd[0] if hyp == "sizer" else delta[0]
        ll0 = normal_logpdf(y0, mu_t, sig_t)

        # FPT terms for cycles 1..end (matching loglik_lineage)
        u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
        xb_k = xb[1:]
        alpha_k = alpha[1:]
        Tk = T[1:]

        eps = 1e-12
        feats = torch.stack([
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
        ], dim=1)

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
                torch.tensor(-1e30, device=contrib.device, dtype=contrib.dtype)
            )


        return contrib.detach().cpu().numpy()

    # ---- map provided datasets/names ----
    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must have same length as --datasets for this plotting function.")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    # ---- Accumulators (for pooled union plots) ----
    pooled_sizer_cells = []
    pooled_adder_cells = []

    # ---- Per dataset processing ----
    for ds_name in names:
        if ds_name not in path_by_name:
            continue
        ds_path = path_by_name[ds_name]

        # Filter rows in results CSV belonging to this dataset
        sub = df[df["dataset"].astype(str) == str(ds_name)].copy()
        if len(sub) == 0:
            continue

        # Load observations + lineage_ids to map row->lineage index
        # Expected signature: obs, gt, lineage_ids (your CSV-support loader)
        try:
            obs, _gt, lineage_ids = load_observations_and_gt(ds_path)
        except TypeError:
            # fallback if your loader returns only (obs, gt)
            obs, _gt = load_observations_and_gt(ds_path)
            lineage_ids = list(range(obs.shape[0]))

        # Normalize dataset (same as ml_estimation.py)
        obs_n, U0, T0 = normalize_dataset(obs)  # uses median(xd), median(T) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)

        # id -> index map (for CSV real datasets with arbitrary Ids)
        id_to_idx = {int(lid): i for i, lid in enumerate(lineage_ids)}

        # collect per-cell contributions for this dataset
        ds_sizer = []
        ds_adder = []

        # optional subsampling of cells
        rng = np.random.default_rng(0)

        for _, r in sub.iterrows():
            # choose lineage index
            if have_lineage_idx and np.isfinite(r.get("lineage_idx", np.nan)):
                idx = int(r["lineage_idx"])
            else:
                lid = int(r["lineage_id"])
                idx = id_to_idx.get(lid, None)
                if idx is None:
                    # if mapping fails, assume lid==idx
                    idx = lid
            if idx < 0 or idx >= obs_n.shape[0]:
                continue

            lin_np = obs_n[idx]
            lin = lineage_tensors(lin_np, device=dev, alpha_cap=50.0)  # same as main loop uses alpha_cap [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
            if not lin:
                continue

            # sizer MLE params
            mu_s = float(r.get("mu_hat_sizer", np.nan))
            tau_s = float(r.get("tau_hat_sizer", np.nan))
            sig_s = float(r.get("sigma_hat_sizer", np.nan))

            # adder MLE params
            mu_a = float(r.get("mu_hat_adder", np.nan))
            tau_a = float(r.get("tau_hat_adder", np.nan))
            sig_a = float(r.get("sigma_hat_adder", np.nan))

            # Compute per-cell contributions only if params are finite
            if np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and (tau_s > 0) and (sig_s > 0):
                c_s = _per_cell_contribs("sizer", lin, sur_sizer, mu_s, tau_s, sig_s)
                ds_sizer.append(c_s)

            if np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and (tau_a > 0) and (sig_a > 0):
                c_a = _per_cell_contribs("adder", lin, sur_adder, mu_a, tau_a, sig_a)
                ds_adder.append(c_a)

        # flatten per dataset
        if len(ds_sizer):
            ds_sizer = np.concatenate(ds_sizer)
        else:
            ds_sizer = np.array([], dtype=float)

        if len(ds_adder):
            ds_adder = np.concatenate(ds_adder)
        else:
            ds_adder = np.array([], dtype=float)

        # optional limit number of cells for huge datasets (for speed/plot stability)
        if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
            if ds_sizer.size > max_cells_per_dataset:
                ds_sizer = ds_sizer[rng.choice(ds_sizer.size, size=max_cells_per_dataset, replace=False)]
            if ds_adder.size > max_cells_per_dataset:
                ds_adder = ds_adder[rng.choice(ds_adder.size, size=max_cells_per_dataset, replace=False)]

        # store for pooled
        if ds_sizer.size:
            pooled_sizer_cells.append(ds_sizer)
        if ds_adder.size:
            pooled_adder_cells.append(ds_adder)

        # determine xlim based on pooled *within this dataset* (union of both mechs), or fallback
        ds_union = np.concatenate([ds_sizer, ds_adder]) if (ds_sizer.size or ds_adder.size) else np.array([])
        xlim = _xlim_from_pooled(ds_union, q=q_xlim) if ds_union.size else None

        # ---- Plot per dataset (2x2: sizer PDF/CDF, adder PDF/CDF) ----
        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))

        # Sizer PDF
        ax = axes[0, 0]
        ax.hist(ds_sizer, bins=bins, alpha=0.8, density=True)
        ax.set_title("Per-cell log-likelihood PDF — sizer mechanism")
        ax.set_xlabel("per-cell log-likelihood contribution")
        ax.set_ylabel("density")
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        # Sizer CDF
        ax = axes[0, 1]
        xs, ys = _ecdf(ds_sizer)
        ax.plot(xs, ys, lw=2.0, alpha=0.9)
        ax.set_title("Per-cell log-likelihood CDF — sizer mechanism")
        ax.set_xlabel("per-cell log-likelihood contribution")
        ax.set_ylabel("CDF")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        # Adder PDF
        ax = axes[1, 0]
        ax.hist(ds_adder, bins=bins, alpha=0.8, density=True, color="#d95f02")
        ax.set_title("Per-cell log-likelihood PDF — adder mechanism")
        ax.set_xlabel("per-cell log-likelihood contribution")
        ax.set_ylabel("density")
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        # Adder CDF
        ax = axes[1, 1]
        xs, ys = _ecdf(ds_adder)
        ax.plot(xs, ys, lw=2.0, alpha=0.9, color="#d95f02")
        ax.set_title("Per-cell log-likelihood CDF — adder mechanism")
        ax.set_xlabel("per-cell log-likelihood contribution")
        ax.set_ylabel("CDF")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            ax.set_xlim(*xlim)

        fig.suptitle(f"Dataset: {ds_name} — per-cell log-likelihood contributions", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig.savefig(os.path.join(out_dir, "per_cell_ll_pdf_cdf.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    # ---- POOLED union plot across datasets ----
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    if len(pooled_sizer_cells):
        pooled_sizer = np.concatenate(pooled_sizer_cells)
    else:
        pooled_sizer = np.array([], dtype=float)

    if len(pooled_adder_cells):
        pooled_adder = np.concatenate(pooled_adder_cells)
    else:
        pooled_adder = np.array([], dtype=float)

    pooled_union = np.concatenate([pooled_sizer, pooled_adder]) if (pooled_sizer.size or pooled_adder.size) else np.array([])
    xlim = _xlim_from_pooled(pooled_union, q=q_xlim) if pooled_union.size else None

    if pooled_union.size:
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))

        axes[0, 0].hist(pooled_sizer, bins=bins, alpha=0.8, density=True)
        axes[0, 0].set_title("POOLED per-cell log-likelihood PDF — sizer mechanism")
        axes[0, 0].set_xlabel("per-cell log-likelihood contribution")
        axes[0, 0].set_ylabel("density")
        axes[0, 0].grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            axes[0, 0].set_xlim(*xlim)

        xs, ys = _ecdf(pooled_sizer)
        axes[0, 1].plot(xs, ys, lw=2.0, alpha=0.9)
        axes[0, 1].set_title("POOLED per-cell log-likelihood CDF — sizer mechanism")
        axes[0, 1].set_xlabel("per-cell log-likelihood contribution")
        axes[0, 1].set_ylabel("CDF")
        axes[0, 1].set_ylim(-0.02, 1.02)
        axes[0, 1].grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            axes[0, 1].set_xlim(*xlim)

        axes[1, 0].hist(pooled_adder, bins=bins, alpha=0.8, density=True, color="#d95f02")
        axes[1, 0].set_title("POOLED per-cell log-likelihood PDF — adder mechanism")
        axes[1, 0].set_xlabel("per-cell log-likelihood contribution")
        axes[1, 0].set_ylabel("density")
        axes[1, 0].grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            axes[1, 0].set_xlim(*xlim)

        xs, ys = _ecdf(pooled_adder)
        axes[1, 1].plot(xs, ys, lw=2.0, alpha=0.9, color="#d95f02")
        axes[1, 1].set_title("POOLED per-cell log-likelihood CDF — adder mechanism")
        axes[1, 1].set_xlabel("per-cell log-likelihood contribution")
        axes[1, 1].set_ylabel("CDF")
        axes[1, 1].set_ylim(-0.02, 1.02)
        axes[1, 1].grid(alpha=0.25, linestyle="--")
        if xlim is not None:
            axes[1, 1].set_xlim(*xlim)

        fig.suptitle("POOLED (union) — per-cell log-likelihood contributions", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig.savefig(os.path.join(pooled_dir, "per_cell_ll_pdf_cdf_POOLED.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    return save_dir

def plot_per_cell_loglik_distributions_overlay(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    device: str = "cpu",
    save_dir: str | None = None,
    show: bool = False,
    dpi: int = 160,
    bins: int = 80,
    q_xlim: tuple[float, float] = (0.005, 0.995),
    max_cells_per_dataset: int | None = None,
    include_initial: bool = True,  # you requested True
    alpha_cap: float = 50.0,
) -> str:
    """
    For each dataset:
      - Recompute per-cell log-likelihood contributions under:
          (i) sizer mechanism using (mu_hat_sizer, tau_hat_sizer, sigma_hat_sizer)
          (ii) adder mechanism using (mu_hat_adder, tau_hat_adder, sigma_hat_adder)
      - Include initial term (ll0) if include_initial=True.
      - Plot ONE figure (1x2): PDF overlay + CDF overlay (sizer vs adder).
    Also produces a pooled union figure in POOLED/.

    Output files:
      - summary_plots/<dataset>/per_cell_ll_pdf_cdf_overlay.png
      - summary_plots/POOLED/per_cell_ll_pdf_cdf_overlay_POOLED.png
    """
    import os
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch

    # -------------------- load results --------------------
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots")
    os.makedirs(save_dir, exist_ok=True)

    need = {
        "dataset", "lineage_id",
        "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
        "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder",
    }
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Results CSV missing required columns: {sorted(missing)}")

    have_lineage_idx = "lineage_idx" in df.columns  # recommended if you added it

    # -------------------- load surrogates --------------------
    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    dev = torch.device(device)
    dtype = torch.get_default_dtype()

    # -------------------- helpers --------------------
    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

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

    def _xlim_from_pooled(x: np.ndarray, q=(0.005, 0.995), pad_frac=0.03):
        x = _finite(x)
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

    def _per_cell_contribs(
        hyp: str,
        lin: dict,
        surrogate: SurrogateGengamma,
        mu: float,
        tau: float,
        sigma: float,
        include_initial: bool = True,
    ) -> np.ndarray:
        """
        Returns per-cycle LL contributions:
          if include_initial:
              [ll0] + [ll_fpt_1, ..., ll_fpt_{n-1}]
          else:
              [ll_fpt_1, ..., ll_fpt_{n-1}]
        This matches loglik_lineage decomposition: ll = ll0 + sum(ll_fpt). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        """
        xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]

        mu_t = torch.tensor(mu, device=xb.device, dtype=dtype)
        tau_t = torch.tensor(tau, device=xb.device, dtype=dtype)
        sig_t = torch.tensor(sigma, device=xb.device, dtype=dtype)

        # initial observation term
        y0 = xd[0] if hyp == "sizer" else delta[0]
        ll0 = normal_logpdf(y0, mu_t, sig_t)

        # FPT terms for cycles 1..end (same indexing as loglik_lineage)
        u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
        xb_k = xb[1:]
        alpha_k = alpha[1:]
        Tk = T[1:]

        eps = 1e-12
        feats = torch.stack([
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
        ], dim=1)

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
                torch.tensor(-1e30, device=contrib.device, dtype=contrib.dtype)
            )

        return contrib.detach().cpu().numpy()

    # Map datasets<->names
    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("names must have the same length as datasets")
    path_by_name = {n: p for n, p in zip(names, datasets)}

    rng = np.random.default_rng(0)

    # pooled accumulators
    pooled_sizer = []
    pooled_adder = []

    # -------------------- per dataset --------------------
    for ds_name in names:
        ds_path = path_by_name.get(ds_name, None)
        if ds_path is None:
            continue

        sub = df[df["dataset"].astype(str) == str(ds_name)].copy()
        if len(sub) == 0:
            continue

        # Load obs and lineage id mapping
        try:
            obs, _gt, lineage_ids = load_observations_and_gt(ds_path)  # expected new signature
        except TypeError:
            obs, _gt = load_observations_and_gt(ds_path)  # fallback old signature
            lineage_ids = list(range(obs.shape[0]))

        # Normalize same as ml_estimation.py (U0=median(xd), T0=median(T)) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        obs_n, U0, T0 = normalize_dataset(obs)

        id_to_idx = {int(lid): i for i, lid in enumerate(lineage_ids)}

        ds_sizer_cells = []
        ds_adder_cells = []

        for _, r in sub.iterrows():
            # lineage index
            if have_lineage_idx and np.isfinite(r.get("lineage_idx", np.nan)):
                idx = int(r["lineage_idx"])
            else:
                lid = int(r["lineage_id"])
                idx = id_to_idx.get(lid, lid)  # fallback: lid==idx (works for synthetic)

            if idx < 0 or idx >= obs_n.shape[0]:
                continue

            lin_np = obs_n[idx]
            lin = lineage_tensors(lin_np, device=dev, alpha_cap=float(alpha_cap))
            if not lin:
                continue

            mu_s = float(r.get("mu_hat_sizer", np.nan))
            tau_s = float(r.get("tau_hat_sizer", np.nan))
            sig_s = float(r.get("sigma_hat_sizer", np.nan))

            mu_a = float(r.get("mu_hat_adder", np.nan))
            tau_a = float(r.get("tau_hat_adder", np.nan))
            sig_a = float(r.get("sigma_hat_adder", np.nan))

            if np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and (tau_s > 0) and (sig_s > 0):
                c_s = _per_cell_contribs("sizer", lin, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial)
                ds_sizer_cells.append(c_s)

            if np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and (tau_a > 0) and (sig_a > 0):
                c_a = _per_cell_contribs("adder", lin, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial)
                ds_adder_cells.append(c_a)

        # flatten
        ds_sizer_cells = np.concatenate(ds_sizer_cells) if len(ds_sizer_cells) else np.array([], dtype=float)
        ds_adder_cells = np.concatenate(ds_adder_cells) if len(ds_adder_cells) else np.array([], dtype=float)

        # optional cap
        if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
            if ds_sizer_cells.size > max_cells_per_dataset:
                ds_sizer_cells = ds_sizer_cells[rng.choice(ds_sizer_cells.size, size=max_cells_per_dataset, replace=False)]
            if ds_adder_cells.size > max_cells_per_dataset:
                ds_adder_cells = ds_adder_cells[rng.choice(ds_adder_cells.size, size=max_cells_per_dataset, replace=False)]

        if ds_sizer_cells.size:
            pooled_sizer.append(ds_sizer_cells)
        if ds_adder_cells.size:
            pooled_adder.append(ds_adder_cells)

        # pooled-based xlim for THIS dataset: union of both mechanisms
        union = np.concatenate([ds_sizer_cells, ds_adder_cells]) if (ds_sizer_cells.size or ds_adder_cells.size) else np.array([])
        xlim = _xlim_from_pooled(union, q=q_xlim) if union.size else None

        # -------- plot 1x2 (PDF overlay + CDF overlay) --------
        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        # PDF: overlay hist densities
        if ds_sizer_cells.size:
            ax_pdf.hist(ds_sizer_cells, bins=bins, density=True, alpha=0.45, label=f"sizer (n={ds_sizer_cells.size})")
        if ds_adder_cells.size:
            ax_pdf.hist(ds_adder_cells, bins=bins, density=True, alpha=0.45, label=f"adder (n={ds_adder_cells.size})")
        ax_pdf.set_title("Per-cell log-likelihood PDF (overlay)")
        ax_pdf.set_xlabel("per-cell log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_pdf.legend(frameon=False)

        # CDF: overlay ECDFs
        if ds_sizer_cells.size:
            xs, ys = _ecdf(ds_sizer_cells)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="sizer")
        if ds_adder_cells.size:
            xs, ys = _ecdf(ds_adder_cells)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="adder")
        ax_cdf.set_title("Per-cell log-likelihood CDF (overlay)")
        ax_cdf.set_xlabel("per-cell log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_cdf.legend(frameon=False)

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        title = f"{ds_name} — per-cell log-likelihood (include_initial={include_initial})"
        fig.suptitle(title, fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])

        fig.savefig(os.path.join(out_dir, "per_cell_ll_pdf_cdf_overlay.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    # -------------------- pooled plot --------------------
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    pooled_sizer = np.concatenate(pooled_sizer) if len(pooled_sizer) else np.array([], dtype=float)
    pooled_adder = np.concatenate(pooled_adder) if len(pooled_adder) else np.array([], dtype=float)

    union = np.concatenate([pooled_sizer, pooled_adder]) if (pooled_sizer.size or pooled_adder.size) else np.array([])
    if union.size:
        xlim = _xlim_from_pooled(union, q=q_xlim)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        if pooled_sizer.size:
            ax_pdf.hist(pooled_sizer, bins=bins, density=True, alpha=0.45, label=f"sizer (n={pooled_sizer.size})")
        if pooled_adder.size:
            ax_pdf.hist(pooled_adder, bins=bins, density=True, alpha=0.45, label=f"adder (n={pooled_adder.size})")
        ax_pdf.set_title("POOLED per-cell log-likelihood PDF (overlay)")
        ax_pdf.set_xlabel("per-cell log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_pdf.legend(frameon=False)

        if pooled_sizer.size:
            xs, ys = _ecdf(pooled_sizer)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="sizer")
        if pooled_adder.size:
            xs, ys = _ecdf(pooled_adder)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="adder")
        ax_cdf.set_title("POOLED per-cell log-likelihood CDF (overlay)")
        ax_cdf.set_xlabel("per-cell log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax_cdf.legend(frameon=False)

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"POOLED — per-cell log-likelihood (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])

        fig.savefig(os.path.join(pooled_dir, "per_cell_ll_pdf_cdf_overlay_POOLED.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    return save_dir


def loglik_at_theta_np(
    lin: Dict[str, torch.Tensor],
    hyp: str,
    surrogate: SurrogateGengamma,
    mu: float,
    tau: float,
    sigma: float,
) -> float:
    """Compute surrogate log-likelihood at a provided theta=(mu,tau,sigma)."""
    device = lin["xb"].device
    dtype = torch.get_default_dtype()
    mu_t = torch.tensor(mu, device=device, dtype=dtype)
    tau_t = torch.tensor(tau, device=device, dtype=dtype)
    sig_t = torch.tensor(sigma, device=device, dtype=dtype)
    with torch.no_grad():
        ll = loglik_lineage((mu_t, tau_t, sig_t), hyp, lin, surrogate)
    return float(ll.detach().cpu())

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

    # ---------- CSV (real datasets) ----------
    if ext == ".csv":
        df = pd.read_csv(path)

        required = {"time", "Id", "l0.0D", "l1.0D", "D"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")

        # numeric coercion
        for c in ["time", "Id", "l0.0D", "l1.0D", "D"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["time", "Id", "l0.0D", "l1.0D", "D"]).copy()

        # sort within lineage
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
            T  = sub["D"].to_numpy(dtype=float)

            # f is unused downstream, but keep slot for compatibility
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

    # ---------- PT/PKL (synthetic datasets) ----------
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
    lineage_ids = list(range(obs.shape[0]))
    if gt is not None:
        if len(gt) != obs.shape[0]:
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
    def __init__(self, in_dim: int, hidden_sizes=(64, 64), head_hidden: int = 32, dropout: float = 0.0, out_dim: int = 3):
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
                nn.Linear(head_hidden, 1),
            )

        self.head_a = head()
        self.head_c = head()
        self.head_s = head()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)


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
        head_hidden = int(ckpt.get("head_hidden", 32))

        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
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
    """Sample theta candidates on a deterministic grid and return top-k feasible seeds by loglik.

    Always evaluates 27,000 grid points (30×30×30 linear grid over mu, tau, sigma).
    n_samples and rng are retained for backward compatibility but are not used.
    """
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    device = lin["xb"].device
    dtype = torch.get_default_dtype()

    mu_grid = np.linspace(mu_lo, mu_hi, 30)
    tau_grid = np.linspace(tau_lo, tau_hi, 30)
    sig_grid = np.linspace(sig_lo, sig_hi, 30)

    cands = []
    for mu, tau, sig in itertools.product(mu_grid, tau_grid, sig_grid):
        mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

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

def plot_per_cell_loglik_ratio_distributions(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    device: str = "cpu",
    save_dir: str | None = None,
    show: bool = False,
    dpi: int = 160,
    bins: int = 80,
    q_xlim: tuple[float, float] = (0.005, 0.995),
    max_cells_per_dataset: int | None = None,
    include_initial: bool = True,   # you requested to include it
    alpha_cap: float = 50.0,
) -> str:
    """
    For each dataset, compute per-cell log-likelihood ratios:

        ratio_k = ll_sizer_k( theta_hat_sizer ) - ll_adder_k( theta_hat_adder )

    where per-cell contributions include the initial Gaussian term (k=0)
    plus the FPT terms (k>=1), matching loglik_lineage decomposition. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)

    Output files (added into existing folders):
      - summary_plots/<dataset>/per_cell_ll_ratio_pdf_cdf.png
      - summary_plots/POOLED/per_cell_ll_ratio_pdf_cdf_POOLED.png
    """
    import os
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch

    # -------------------- load results --------------------
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots")
    os.makedirs(save_dir, exist_ok=True)

    need = {
        "dataset", "lineage_id",
        "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
        "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder",
    }
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Results CSV missing required columns: {sorted(missing)}")

    have_lineage_idx = "lineage_idx" in df.columns  # recommended if you added it

    # -------------------- load surrogates --------------------
    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    dev = torch.device(device)
    dtype = torch.get_default_dtype()

    # -------------------- helpers --------------------
    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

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

    def _xlim_from_pooled(x: np.ndarray, q=(0.005, 0.995), pad_frac=0.03):
        x = _finite(x)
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

    def _per_cell_contribs(
        hyp: str,
        lin: dict,
        surrogate: SurrogateGengamma,
        mu: float,
        tau: float,
        sigma: float,
        include_initial: bool = True,
    ) -> np.ndarray:
        """
        Per-cycle LL contributions:
          if include_initial:
              [ll0] + [ll_fpt_1..ll_fpt_{n-1}]
          else:
              [ll_fpt_1..ll_fpt_{n-1}]

        Mirrors loglik_lineage decomposition. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        """
        xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]

        mu_t = torch.tensor(mu, device=xb.device, dtype=dtype)
        tau_t = torch.tensor(tau, device=xb.device, dtype=dtype)
        sig_t = torch.tensor(sigma, device=xb.device, dtype=dtype)

        # initial observation term (depends on hypothesis)
        y0 = xd[0] if hyp == "sizer" else delta[0]
        ll0 = normal_logpdf(y0, mu_t, sig_t)

        # FPT terms for cycles 1..end (same indexing as loglik_lineage)
        u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
        xb_k = xb[1:]
        alpha_k = alpha[1:]
        Tk = T[1:]

        eps = 1e-12
        feats = torch.stack([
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
        ], dim=1)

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
                torch.tensor(-1e30, device=contrib.device, dtype=contrib.dtype)
            )

        return contrib.detach().cpu().numpy()

    # -------------------- datasets/names mapping --------------------
    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("names must have the same length as datasets")
    path_by_name = {n: p for n, p in zip(names, datasets)}

    rng = np.random.default_rng(0)

    pooled_ratios = []

    # -------------------- per dataset --------------------
    for ds_name in names:
        ds_path = path_by_name.get(ds_name, None)
        if ds_path is None:
            continue

        sub = df[df["dataset"].astype(str) == str(ds_name)].copy()
        if len(sub) == 0:
            continue

        # Load observations + lineage id mapping
        try:
            obs, _gt, lineage_ids = load_observations_and_gt(ds_path)  # preferred
        except TypeError:
            obs, _gt = load_observations_and_gt(ds_path)              # fallback
            lineage_ids = list(range(obs.shape[0]))

        obs_n, U0, T0 = normalize_dataset(obs)  # same as ml_estimation.py [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        id_to_idx = {int(lid): i for i, lid in enumerate(lineage_ids)}

        ds_ratios = []

        for _, r in sub.iterrows():
            # lineage index selection
            if have_lineage_idx and np.isfinite(r.get("lineage_idx", np.nan)):
                idx = int(r["lineage_idx"])
            else:
                lid = int(r["lineage_id"])
                idx = id_to_idx.get(lid, lid)  # fallback for synthetic

            if idx < 0 or idx >= obs_n.shape[0]:
                continue

            lin_np = obs_n[idx]
            lin = lineage_tensors(lin_np, device=dev, alpha_cap=float(alpha_cap))
            if not lin:
                continue

            # sizer MLE params
            mu_s = float(r.get("mu_hat_sizer", np.nan))
            tau_s = float(r.get("tau_hat_sizer", np.nan))
            sig_s = float(r.get("sigma_hat_sizer", np.nan))

            # adder MLE params
            mu_a = float(r.get("mu_hat_adder", np.nan))
            tau_a = float(r.get("tau_hat_adder", np.nan))
            sig_a = float(r.get("sigma_hat_adder", np.nan))

            # must have both mechanisms available to form ratio
            ok_s = np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and (tau_s > 0) and (sig_s > 0)
            ok_a = np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and (tau_a > 0) and (sig_a > 0)
            if not (ok_s and ok_a):
                continue

            c_s = _per_cell_contribs("sizer", lin, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial)
            c_a = _per_cell_contribs("adder", lin, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial)

            # defensive: lengths should match because both use same filtered lin arrays [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
            m = min(len(c_s), len(c_a))
            if m == 0:
                continue
            ratio = c_s[:m] - c_a[:m]
            ds_ratios.append(ratio)

        ds_ratios = np.concatenate(ds_ratios) if len(ds_ratios) else np.array([], dtype=float)

        # optional cap
        if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and ds_ratios.size > max_cells_per_dataset:
            ds_ratios = ds_ratios[rng.choice(ds_ratios.size, size=max_cells_per_dataset, replace=False)]

        if ds_ratios.size:
            pooled_ratios.append(ds_ratios)

        # xlim from this dataset's ratios (or you can switch to pooled xlim by computing later)
        xlim = _xlim_from_pooled(ds_ratios, q=q_xlim) if ds_ratios.size else None

        # -------- plot 1x2 --------
        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        # PDF
        ax_pdf.hist(ds_ratios, bins=bins, density=True, alpha=0.85)
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_pdf.set_title("Per-cell LL ratio PDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_pdf.set_xlabel("Δ per-cell log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")

        # CDF
        xs, ys = _ecdf(ds_ratios)
        ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9)
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_cdf.set_title("Per-cell LL ratio CDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_cdf.set_xlabel("Δ per-cell log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"{ds_name} — per-cell LL ratio (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig.savefig(os.path.join(out_dir, "per_cell_ll_ratio_pdf_cdf.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    # -------------------- pooled plot --------------------
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    pooled_ratios = np.concatenate(pooled_ratios) if len(pooled_ratios) else np.array([], dtype=float)
    if pooled_ratios.size:
        xlim = _xlim_from_pooled(pooled_ratios, q=q_xlim)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        ax_pdf.hist(pooled_ratios, bins=bins, density=True, alpha=0.85)
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_pdf.set_title("POOLED per-cell LL ratio PDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_pdf.set_xlabel("Δ per-cell log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")

        xs, ys = _ecdf(pooled_ratios)
        ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9)
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_cdf.set_title("POOLED per-cell LL ratio CDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_cdf.set_xlabel("Δ per-cell log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"POOLED — per-cell LL ratio (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig.savefig(os.path.join(pooled_dir, "per_cell_ll_ratio_pdf_cdf_POOLED.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    return save_dir

def plot_per_cell_loglik_ratio_distributions_with_dataset_curves(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    device: str = "cpu",
    save_dir: str | None = None,
    show: bool = False,
    dpi: int = 160,
    bins: int = 80,
    q_xlim: tuple[float, float] = (0.005, 0.995),
    max_cells_per_dataset: int | None = None,
    include_initial: bool = True,   # you asked to include initial term
    alpha_cap: float = 50.0,
) -> str:
    """
    Compute per-cell log-likelihood ratio distributions:

        ratio_k = ll_sizer_k( theta_hat_sizer ) - ll_adder_k( theta_hat_adder )

    where per-cell contributions include:
      - initial Gaussian term (k=0) if include_initial=True
      - FPT surrogate generalized-gamma logpdf terms for cycles 1..end

    Outputs:
      - summary_plots/<dataset>/per_cell_ll_ratio_pdf_cdf.png
        (1x2: PDF + CDF of per-cell ratio for that dataset)
      - summary_plots/POOLED/per_cell_ll_ratio_pdf_cdf_POOLED.png
        (1x2: per-dataset PDF/CDF curves + pooled union curve)

    Notes:
      - Uses the sizer surrogate with (mu_hat_sizer, tau_hat_sizer, sigma_hat_sizer)
      - Uses the adder surrogate with (mu_hat_adder, tau_hat_adder, sigma_hat_adder)
      - Normalizes each dataset using U0=median(xd) and T0=median(T), same as ml_estimation.py [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
      - Requires access to original datasets (CSV or PT/PKL) to reconstruct per-cell terms [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    """
    import os
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch

    # -------------------- load results --------------------
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), "summary_plots")
    os.makedirs(save_dir, exist_ok=True)

    need = {
        "dataset", "lineage_id",
        "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
        "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder",
    }
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Results CSV missing required columns: {sorted(missing)}")

    have_lineage_idx = "lineage_idx" in df.columns  # optional but recommended

    # -------------------- load surrogates --------------------
    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    dev = torch.device(device)
    dtype = torch.get_default_dtype()

    # -------------------- helpers --------------------
    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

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

    def _xlim_from_pooled(x: np.ndarray, q=(0.005, 0.995), pad_frac=0.03):
        x = _finite(x)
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

    def _per_cell_contribs(
        hyp: str,
        lin: dict,
        surrogate: SurrogateGengamma,
        mu: float,
        tau: float,
        sigma: float,
        include_initial: bool = True,
    ) -> np.ndarray:
        """
        Per-cycle LL contributions mirroring loglik_lineage decomposition:
          if include_initial:
              [ll0] + [ll_fpt_1..ll_fpt_{n-1}]
          else:
              [ll_fpt_1..ll_fpt_{n-1}]
        This matches how loglik_lineage builds ll = ll0 + sum(ll_fpt). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        """
        xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]

        mu_t = torch.tensor(mu, device=xb.device, dtype=dtype)
        tau_t = torch.tensor(tau, device=xb.device, dtype=dtype)
        sig_t = torch.tensor(sigma, device=xb.device, dtype=dtype)

        # initial term differs by hypothesis
        y0 = xd[0] if hyp == "sizer" else delta[0]
        ll0 = normal_logpdf(y0, mu_t, sig_t)

        # FPT terms for cycles 1..end (indexing consistent with loglik_lineage) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
        xb_k = xb[1:]
        alpha_k = alpha[1:]
        Tk = T[1:]

        eps = 1e-12
        feats = torch.stack([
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
        ], dim=1)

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
                torch.tensor(-1e30, device=contrib.device, dtype=contrib.dtype)
            )

        return contrib.detach().cpu().numpy()

    # -------------------- datasets/names mapping --------------------
    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("names must have the same length as datasets")
    path_by_name = {n: p for n, p in zip(names, datasets)}

    rng = np.random.default_rng(0)

    # pooled + per-dataset storage
    pooled_ratios_list = []
    ds_ratio_map: dict[str, np.ndarray] = {}

    # -------------------- per dataset computation + per-dataset plots --------------------
    for ds_name in names:
        ds_path = path_by_name.get(ds_name, None)
        if ds_path is None:
            continue

        sub = df[df["dataset"].astype(str) == str(ds_name)].copy()
        if len(sub) == 0:
            continue

        # Load observations + lineage id mapping (supports both signatures) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        try:
            obs, _gt, lineage_ids = load_observations_and_gt(ds_path)  # preferred
        except TypeError:
            obs, _gt = load_observations_and_gt(ds_path)              # fallback
            lineage_ids = list(range(obs.shape[0]))

        # Normalize dataset exactly as ml_estimation.py does: U0=median(xd), T0=median(T) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        obs_n, U0, T0 = normalize_dataset(obs)
        id_to_idx = {int(lid): i for i, lid in enumerate(lineage_ids)}

        ds_ratios_parts = []

        for _, r in sub.iterrows():
            # choose lineage index
            if have_lineage_idx and np.isfinite(r.get("lineage_idx", np.nan)):
                idx = int(r["lineage_idx"])
            else:
                lid = int(r["lineage_id"])
                idx = id_to_idx.get(lid, lid)  # fallback for synthetic

            if idx < 0 or idx >= obs_n.shape[0]:
                continue

            lin_np = obs_n[idx]
            lin = lineage_tensors(lin_np, device=dev, alpha_cap=float(alpha_cap))
            if not lin:
                continue

            # sizer MLE params
            mu_s = float(r.get("mu_hat_sizer", np.nan))
            tau_s = float(r.get("tau_hat_sizer", np.nan))
            sig_s = float(r.get("sigma_hat_sizer", np.nan))

            # adder MLE params
            mu_a = float(r.get("mu_hat_adder", np.nan))
            tau_a = float(r.get("tau_hat_adder", np.nan))
            sig_a = float(r.get("sigma_hat_adder", np.nan))

            ok_s = np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and (tau_s > 0) and (sig_s > 0)
            ok_a = np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and (tau_a > 0) and (sig_a > 0)
            if not (ok_s and ok_a):
                continue

            c_s = _per_cell_contribs("sizer", lin, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial)
            c_a = _per_cell_contribs("adder", lin, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial)

            m = min(len(c_s), len(c_a))
            if m <= 0:
                continue

            ds_ratios_parts.append(c_s[:m] - c_a[:m])

        ds_ratios = np.concatenate(ds_ratios_parts) if len(ds_ratios_parts) else np.array([], dtype=float)

        # optional cap for huge datasets
        if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and ds_ratios.size > max_cells_per_dataset:
            ds_ratios = ds_ratios[rng.choice(ds_ratios.size, size=max_cells_per_dataset, replace=False)]

        ds_ratio_map[ds_name] = ds_ratios

        if ds_ratios.size:
            pooled_ratios_list.append(ds_ratios)

        # ---- per dataset plot (1x2) ----
        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        xlim = _xlim_from_pooled(ds_ratios, q=q_xlim) if ds_ratios.size else None

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        ax_pdf.hist(ds_ratios, bins=bins, density=True, alpha=0.85)
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_pdf.set_title("Per-cell LL ratio PDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_pdf.set_xlabel("Δ per-cell log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.grid(alpha=0.25, linestyle="--")

        xs, ys = _ecdf(ds_ratios)
        ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9)
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_cdf.set_title("Per-cell LL ratio CDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_cdf.set_xlabel("Δ per-cell log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.grid(alpha=0.25, linestyle="--")

        if xlim is not None:
            ax_pdf.set_xlim(*xlim)
            ax_cdf.set_xlim(*xlim)

        fig.suptitle(f"{ds_name} — per-cell LL ratio (include_initial={include_initial})", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig.savefig(os.path.join(out_dir, "per_cell_ll_ratio_pdf_cdf.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    # -------------------- pooled plot with per-dataset curves --------------------
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    pooled_ratios = np.concatenate(pooled_ratios_list) if len(pooled_ratios_list) else np.array([], dtype=float)
    if pooled_ratios.size == 0:
        return save_dir

    pooled_xlim = _xlim_from_pooled(pooled_ratios, q=q_xlim)

    # Common bin edges for comparable PDF curves (based on pooled quantile window)
    lo = float(np.quantile(pooled_ratios, q_xlim[0]))
    hi = float(np.quantile(pooled_ratios, q_xlim[1]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(pooled_ratios)), float(np.max(pooled_ratios))
        if hi <= lo:
            hi = lo + 1.0

    edges = np.linspace(lo, hi, int(bins) + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])

    # Collect non-empty datasets
    ds_items = [(k, v) for k, v in ds_ratio_map.items() if isinstance(v, np.ndarray) and v.size > 0]
    ds_items.sort(key=lambda kv: str(kv[0]))
    n_ds = len(ds_items)
    cmap = plt.get_cmap("tab10" if n_ds <= 10 else "tab20")
    colors = [cmap(i % cmap.N) for i in range(n_ds)]

    fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # ---- PDF: per-dataset curves + pooled union curve ----
    for i, (ds_name, arr) in enumerate(ds_items):
        h, _ = np.histogram(arr, bins=edges, density=True)
        ax_pdf.plot(mids, h, lw=1.2, alpha=0.75, color=colors[i], label=str(ds_name))

    h_pool, _ = np.histogram(pooled_ratios, bins=edges, density=True)
    ax_pdf.plot(mids, h_pool, color="k", lw=2.6, alpha=0.95, label="POOLED (union)")

    ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
    ax_pdf.set_title("POOLED per-cell LL ratio PDF (per dataset + union)")
    ax_pdf.set_xlabel("Δ per-cell log-likelihood contribution\nsizer(θ̂_s) − adder(θ̂_a)")
    ax_pdf.set_ylabel("density")
    ax_pdf.grid(alpha=0.25, linestyle="--")

    # ---- CDF: per-dataset ECDF curves + pooled union ECDF ----
    for i, (ds_name, arr) in enumerate(ds_items):
        xs, ys = _ecdf(arr)
        ax_cdf.plot(xs, ys, lw=1.2, alpha=0.75, color=colors[i], label=str(ds_name))

    xs_pool, ys_pool = _ecdf(pooled_ratios)
    ax_cdf.plot(xs_pool, ys_pool, color="k", lw=2.6, alpha=0.95, label="POOLED (union)")

    ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
    ax_cdf.set_title("POOLED per-cell LL ratio CDF (per dataset + union)")
    ax_cdf.set_xlabel("Δ per-cell log-likelihood contribution\nsizer(θ̂_s) − adder(θ̂_a)")
    ax_cdf.set_ylabel("CDF")
    ax_cdf.set_ylim(-0.02, 1.02)
    ax_cdf.grid(alpha=0.25, linestyle="--")

    if pooled_xlim is not None:
        ax_pdf.set_xlim(*pooled_xlim)
        ax_cdf.set_xlim(*pooled_xlim)

    # Legend outside (helps readability when many datasets)
    ncol = 1 if n_ds <= 10 else 2
    ax_pdf.legend(frameon=False, fontsize=8, ncol=ncol, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax_cdf.legend(frameon=False, fontsize=8, ncol=ncol, bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle(f"POOLED — per-cell LL ratio (include_initial={include_initial})", fontsize=13)
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])

    fig.savefig(os.path.join(pooled_dir, "per_cell_ll_ratio_pdf_cdf_POOLED.png"), dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return save_dir

def plot_theta_u_scatter_pairs_from_csv(
    csv_path: str,
    save_dir: str | None = None,
    show: bool = False,
    dpi: int = 160,
    make_pooled: bool = True,
    make_per_dataset: bool = True,
    hypotheses: tuple[str, ...] = ("sizer", "adder"),
    log_tau: bool = True,
    subsample_per_dataset: int | None = None,
    subsample_pooled: int | None = 5000,
) -> str:
    """
    Create scatter plots for pairs of theta_u estimates (mu, tau, sigma) from
    the per-lineage output CSV produced by ml_estimation.py.

    For each hypothesis in `hypotheses`, makes a 1x3 scatter figure:
      - (mu, tau), (mu, sigma), (tau, sigma)

    In POOLED/:
      - points are colored by dataset (legend included)

    In each dataset folder:
      - points are a single color (optional subsampling)

    Expected columns in the CSV (written by ml_estimation.py): [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
      - dataset
      - mu_hat_sizer, tau_hat_sizer, sigma_hat_sizer
      - mu_hat_adder, tau_hat_adder, sigma_hat_adder
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "summary_plots")
    os.makedirs(save_dir, exist_ok=True)

    # --- sanity: required columns ---
    if "dataset" not in df.columns:
        raise ValueError("CSV must contain a 'dataset' column for pooled coloring.")  # [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)

    # Helper: safe filename
    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    # Helper: coerce to numeric safely
    def _num(s):
        return pd.to_numeric(s, errors="coerce")

    # Helper: optional subsample
    def _maybe_subsample(sub: pd.DataFrame, n: int | None, seed: int = 0) -> pd.DataFrame:
        if n is None or n <= 0 or len(sub) <= n:
            return sub
        return sub.sample(n=n, random_state=seed)

    # Map hypothesis -> column names in CSV
    colmap = {
        "sizer": ("mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer"),
        "adder": ("mu_hat_adder", "tau_hat_adder", "sigma_hat_adder"),
    }

    # Ensure numeric
    for hyp in hypotheses:
        if hyp not in colmap:
            raise ValueError(f"Unknown hypothesis '{hyp}'. Expected one of {list(colmap.keys())}.")
        mu_c, tau_c, sig_c = colmap[hyp]
        missing = [c for c in (mu_c, tau_c, sig_c) if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing columns for hypothesis='{hyp}': {missing}")  # [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        df[mu_c] = _num(df[mu_c])
        df[tau_c] = _num(df[tau_c])
        df[sig_c] = _num(df[sig_c])

    # --- core plotting: a single 1x3 panel figure ---
    def _plot_one_panel(
        sub: pd.DataFrame,
        out_dir: str,
        hyp: str,
        title_suffix: str = "",
        color_by_dataset: bool = False,
        pooled_xlim: dict | None = None,
        pooled_ylim: dict | None = None,
        subsample_n: int | None = None,
    ) -> None:
        os.makedirs(out_dir, exist_ok=True)

        mu_c, tau_c, sig_c = colmap[hyp]

        # Keep only finite + positive tau/sigma (tau and sigma must be > 0)
        s = sub.copy()
        s = s[np.isfinite(s[mu_c]) & np.isfinite(s[tau_c]) & np.isfinite(s[sig_c])]
        s = s[(s[tau_c] > 0) & (s[sig_c] > 0)]

        s = _maybe_subsample(s, subsample_n, seed=0)
        if len(s) == 0:
            return

        # Prepare x/y arrays
        mu = s[mu_c].to_numpy(dtype=float)
        tau = s[tau_c].to_numpy(dtype=float)
        sig = s[sig_c].to_numpy(dtype=float)

        # Optional transform for tau
        if log_tau:
            tau_plot = np.log10(tau)
            tau_label = "log10(tau_hat)"
        else:
            tau_plot = tau
            tau_label = "tau_hat"

        # Colors
        if color_by_dataset:
            ds_names = s["dataset"].astype(str).to_numpy()
            uniq = sorted(set(ds_names))
            cmap = plt.get_cmap("tab10" if len(uniq) <= 10 else "tab20")
            color_map = {name: cmap(i % cmap.N) for i, name in enumerate(uniq)}
            colors = np.array([color_map[d] for d in ds_names], dtype=object)
        else:
            colors = None

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))

        # 1) mu vs tau
        ax = axes[0]
        if color_by_dataset:
            ax.scatter(mu, tau_plot, s=12, alpha=0.45, linewidths=0, c=list(colors))
        else:
            ax.scatter(mu, tau_plot, s=12, alpha=0.55, linewidths=0)
        ax.set_xlabel("mu_hat")
        ax.set_ylabel(tau_label)
        ax.set_title(f"{hyp}: (mu, tau){title_suffix}")
        ax.grid(alpha=0.25, linestyle="--")

        # 2) mu vs sigma
        ax = axes[1]
        if color_by_dataset:
            ax.scatter(mu, sig, s=12, alpha=0.45, linewidths=0, c=list(colors))
        else:
            ax.scatter(mu, sig, s=12, alpha=0.55, linewidths=0)
        ax.set_xlabel("mu_hat")
        ax.set_ylabel("sigma_hat")
        ax.set_title(f"{hyp}: (mu, sigma){title_suffix}")
        ax.grid(alpha=0.25, linestyle="--")

        # 3) tau vs sigma
        ax = axes[2]
        if color_by_dataset:
            ax.scatter(tau_plot, sig, s=12, alpha=0.45, linewidths=0, c=list(colors))
        else:
            ax.scatter(tau_plot, sig, s=12, alpha=0.55, linewidths=0)
        ax.set_xlabel(tau_label)
        ax.set_ylabel("sigma_hat")
        ax.set_title(f"{hyp}: (tau, sigma){title_suffix}")
        ax.grid(alpha=0.25, linestyle="--")

        # Apply pooled limits if provided (helps comparability across per-dataset plots)
        if pooled_xlim is not None and pooled_ylim is not None:
            # keys: "mu", "tau", "sigma"
            # we set per-axes ranges accordingly
            axes[0].set_xlim(*pooled_xlim["mu"])
            axes[0].set_ylim(*pooled_ylim["tau"])
            axes[1].set_xlim(*pooled_xlim["mu"])
            axes[1].set_ylim(*pooled_ylim["sigma"])
            axes[2].set_xlim(*pooled_xlim["tau"])
            axes[2].set_ylim(*pooled_ylim["sigma"])

        # Legend for pooled colored-by-dataset
        if color_by_dataset:
            # create dummy handles
            import matplotlib.lines as mlines
            uniq = sorted(set(s["dataset"].astype(str)))
            handles = [mlines.Line2D([], [], color=color_map[name], marker='o', linestyle='None',
                                    markersize=6, label=name) for name in uniq]
            # Put legend outside
            fig.legend(handles=handles, frameon=False, fontsize=8,
                       bbox_to_anchor=(1.01, 1.0), loc="upper left", ncol=1 if len(uniq) <= 12 else 2)

        fig.tight_layout()
        out_file = os.path.join(out_dir, f"theta_u_scatter_pairs_{hyp}.png")
        fig.savefig(out_file, dpi=dpi, bbox_inches="tight" if color_by_dataset else None)
        if show:
            plt.show()
        plt.close(fig)

    # --- pooled limits (optional): compute once from pooled data so all datasets use same axes ---
    pooled_xlim = None
    pooled_ylim = None
    if make_pooled:
        pooled_xlim = {}
        pooled_ylim = {}
        # Use pooled data across requested hypotheses to set axis ranges (robust quantiles)
        def _robust_lim(x, q=(0.01, 0.99), pad_frac=0.03):
            x = np.asarray(x, dtype=float)
            x = x[np.isfinite(x)]
            if x.size == 0:
                return None
            lo = float(np.quantile(x, q[0]))
            hi = float(np.quantile(x, q[1]))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(np.min(x)), float(np.max(x))
                if hi <= lo:
                    hi = lo + 1.0
            pad = pad_frac * (hi - lo)
            return (lo - pad, hi + pad)

        # We compute pooled mu/tau/sigma limits per hypothesis and then take union across hypotheses
        mus = []
        taus = []
        sigs = []
        for hyp in hypotheses:
            mu_c, tau_c, sig_c = colmap[hyp]
            ss = df[np.isfinite(df[mu_c]) & np.isfinite(df[tau_c]) & np.isfinite(df[sig_c])].copy()
            ss = ss[(ss[tau_c] > 0) & (ss[sig_c] > 0)]
            mus.append(ss[mu_c].to_numpy(dtype=float))
            t = ss[tau_c].to_numpy(dtype=float)
            taus.append(np.log10(t) if log_tau else t)
            sigs.append(ss[sig_c].to_numpy(dtype=float))

        mu_all = np.concatenate(mus) if len(mus) else np.array([])
        tau_all = np.concatenate(taus) if len(taus) else np.array([])
        sig_all = np.concatenate(sigs) if len(sigs) else np.array([])

        pooled_xlim["mu"] = _robust_lim(mu_all) or (np.nan, np.nan)
        pooled_ylim["tau"] = _robust_lim(tau_all) or (np.nan, np.nan)
        pooled_ylim["sigma"] = _robust_lim(sig_all) or (np.nan, np.nan)
        # for tau-vs-sigma x-limits:
        pooled_xlim["tau"] = pooled_ylim["tau"]

    # ---------- POOLED (colored by dataset) ----------
    if make_pooled:
        pooled_dir = os.path.join(save_dir, "POOLED")
        os.makedirs(pooled_dir, exist_ok=True)

        for hyp in hypotheses:
            _plot_one_panel(
                df,
                pooled_dir,
                hyp=hyp,
                title_suffix=" — pooled (colored by dataset)",
                color_by_dataset=True,
                pooled_xlim=pooled_xlim,
                pooled_ylim=pooled_ylim,
                subsample_n=subsample_pooled,
            )

    # ---------- PER DATASET ----------
    if make_per_dataset:
        for ds_name, sub in df.groupby("dataset", sort=True):
            out_dir = os.path.join(save_dir, _safe_name(ds_name))
            for hyp in hypotheses:
                _plot_one_panel(
                    sub,
                    out_dir,
                    hyp=hyp,
                    title_suffix=f" — {ds_name}",
                    color_by_dataset=False,
                    pooled_xlim=pooled_xlim,
                    pooled_ylim=pooled_ylim,
                    subsample_n=subsample_per_dataset,
                )

    return save_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, help="Paths to synthetic .pt/.pkl datasets")
    
    ap.add_argument("--names", nargs="+", default=None, help="Optional display names aligned with --datasets")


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

    if not(os.path.exists(args.summary)):
        rng = np.random.default_rng(args.seed)
    
        sur_sizer = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device)
        sur_adder = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device)
    
        # bounds from CSV (sizer CSV contains both hypotheses) 
        bounds_all = deduce_theta_bounds(args.csv_sizer, prefer_bootstrap=True, dataset_filter=args.bounds_dataset)
    
        results = []
        conf = {"tp_sizer": 0, "tp_adder": 0, "fp_sizer": 0, "fp_adder": 0, "n": 0, "undetermined": 0}
    
    
        for i,ds_path in enumerate(args.datasets):
            truth = infer_truth_from_name(ds_path)
            print(f"=== Dataset: {ds_path} (truth={truth}) ===")
            ds_display = args.names[i] if args.names and i < len(args.names) else Path(ds_path).name
    
            
            obs, gt_theta_u_list, lineage_ids = load_observations_and_gt(ds_path)
            obs_n, U0, T0 = normalize_dataset(obs)
            L, G, _ = obs_n.shape
            print(f"Loaded obs: lineages={L}, generations={G}. Normalization U0={U0:.4g}, T0={T0:.4g}")
    
            n_use = min(L, args.max_lineages)
    
            pbar = tqdm(
                range(n_use),
                desc=f"Lineages ({Path(ds_path).name})",
                unit="lin",
                dynamic_ncols=True,
                leave=False,  # or True if you want to keep it after the dataset completes
            )
            
            n_valid = 0
            n_skipped = 0
            
            for lid in pbar:
                lin_np = obs_n[lid]
                lin = lineage_tensors(lin_np, device=torch.device(args.device), alpha_cap=float(args.alpha_cap))
                if not lin:
                    n_skipped += 1
                    pbar.set_postfix(valid=n_valid, skipped=n_skipped)
                    continue
            
                n_valid += 1
                pbar.set_postfix(valid=n_valid, skipped=n_skipped)
            
    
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
                
                # --- compute surrogate likelihood at ground-truth theta_u (dimensionless) ---
                ll_gt_sizer = np.nan
                ll_gt_adder = np.nan
                ll_gt_true = np.nan
                
                if gt_theta_u_list is not None:
                    gt_entry = gt_theta_u_list[lid]
                    if isinstance(gt_entry, dict):
                        gt_mu = float(gt_entry.get("mu_u", np.nan))
                        gt_sig = float(gt_entry.get("sigma_u", np.nan))
                        gt_tau = float(gt_entry.get("tau_u", np.nan))
                
                        # dimensionless GT (since lin is normalized)
                        gt_mu_dim = gt_mu / U0 if np.isfinite(gt_mu) else np.nan
                        gt_sig_dim = gt_sig / U0 if np.isfinite(gt_sig) else np.nan
                        gt_tau_dim = gt_tau / T0 if np.isfinite(gt_tau) else np.nan
                
                        if np.isfinite(gt_mu_dim) and np.isfinite(gt_tau_dim) and np.isfinite(gt_sig_dim):
                            # evaluate GT under both hypotheses (use the correct NN for each hypothesis)
                            ll_gt_sizer = loglik_at_theta_np(lin, "sizer", sur_sizer, gt_mu_dim, gt_tau_dim, gt_sig_dim)
                            ll_gt_adder = loglik_at_theta_np(lin, "adder", sur_adder, gt_mu_dim, gt_tau_dim, gt_sig_dim)
                
                            # “GT under true hypothesis”
                            if truth == "sizer":
                                ll_gt_true = ll_gt_sizer
                            elif truth == "adder":
                                ll_gt_true = ll_gt_adder
    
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
                    "dataset": ds_display,
                    "truth": truth,
                    "lineage_id": int(lineage_ids[lid]),
                    "lineage_idx": lid,  # optional: keep the internal index too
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
                    "ll_gt_sizer": ll_gt_sizer,
                    "ll_gt_adder": ll_gt_adder,
                    "ll_gt_true": ll_gt_true,
                    "ll_mle_true": (ll_s if truth=="sizer" else ll_a) if truth in ("sizer","adder") else np.nan,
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
        
        print(f"Saved per-lineage results to: {args.out}")
        print(f"Saved summary to: {args.summary}")
        print("Summary:", summary)
        
    # --- Optional: summary plots ---
    plot_dir = plot_ml_summary_from_csv(args.out, save_dir=None, show=False, dpi=160)
    
    plot_per_cell_loglik_distributions(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=args.names,
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        bins=60,
        include_initial=False,   # explicit (optional; default is True)
    )
    
    plot_per_cell_loglik_distributions_overlay(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=getattr(args, "names", None),
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        dpi=160,
        bins=80,
        include_initial=False,
    )
    
    plot_per_cell_loglik_ratio_distributions(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=getattr(args, "names", None),
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        dpi=160,
        bins=80,
        include_initial=True,
    )
    
    plot_per_cell_loglik_ratio_distributions_with_dataset_curves(
        results_csv_path=args.out,
        datasets=args.datasets,
        names=getattr(args, "names", None),
        model_sizer=args.model_sizer,
        scaler_sizer=args.scaler_sizer,
        model_adder=args.model_adder,
        scaler_adder=args.scaler_adder,
        device=args.device,
        dpi=160,
        bins=80,
        include_initial=True,
    )
    
    plot_theta_u_scatter_pairs_from_csv(
        csv_path=args.out,
        save_dir=None,
        make_pooled=True,
        make_per_dataset=True,
        hypotheses=("sizer", "adder"),
        log_tau=False,
        subsample_pooled=8000,
        subsample_per_dataset=None,
    )

    
    print(f"Saved summary plots to: {plot_dir}")


    


if __name__ == "__main__":
    main()
