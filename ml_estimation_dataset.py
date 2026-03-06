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

Modes
-----
Default (per-dataset):
  One joint MLE across all lineages of a dataset to find a shared theta_u.
  Output: one row per dataset in args.out / args.summary.

--perLineage:
  Each lineage is treated as an independent dataset: normalization is performed
  per lineage (U0 = median(xd), T0 = median(T) for that lineage only), and a
  separate MLE is solved per lineage.  Results are written to a distinct CSV
  (ml_per_lineage_results_v2.csv) and to a per_lineage/ subfolder tree:

    <outdirName>/
    ├── <dataset_1>/
    │   ├── per_lineage/
    │   │   ├── lineage_0/   ← placeholder folder per lineage
    │   │   └── ...
    │   └── pooled/          ← pooled results for dataset_1
    ├── <dataset_2>/
    │   ├── per_lineage/
    │   └── pooled/
    └── pooled/              ← global pooled results across all datasets

  The existing per-dataset output (args.out / args.summary) is still produced.

--perRun:
  A single MLE optimization is performed per model (sizer, adder, lfc) across
  ALL datasets combined.  Each dataset is normalized independently (per-dataset
  U0/T0), so the lineage tensors preserve their respective normalizations.
  The per-dataset log-likelihoods are summed to form the run-level objective,
  and the same percentile-based LL trimming (--ll-percentile) is applied
  independently within each dataset before summing.  Results are written to
  ml_per_run_results.csv under a per_run/ subfolder.  The existing per-dataset
  output is still produced.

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
import itertools
import json
import math
import os
import pickle
from collections import Counter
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


# ----------------------------------------
# Module-level helpers
# ----------------------------------------
def _safe_name(s: str) -> str:
    """Return a filesystem-safe version of s (replace non-alphanumeric chars with _)."""
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))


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
    outdirName: str = "summary_plots_dataset_level",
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
        save_dir = os.path.join(os.path.dirname(os.path.abspath(csv_path)), outdirName)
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
    preferred = ["sizer", "adder", "lfc", "fptd", "undetermined", "unknown"]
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
                ax_pdf.set_title(f"log_r PDF (hist) (ll_sizer - ll_adder) [lineage level]{title_suffix}")
                ax_pdf.set_xlabel("log_r")
                ax_pdf.set_ylabel("count")
                ax_pdf.grid(alpha=0.25, linestyle="--")

                xs, ys = _ecdf(log_r)
                ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9)
                ax_cdf.axvline(0.0, color="k", lw=1.2)
                ax_cdf.set_title(f"log_r CDF (ECDF) [lineage level]{title_suffix}")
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

        # Percentile LL distributions (sizer vs adder vs lfc vs fptd) [lineage level]
        if "ll_sizer" in sub.columns and "ll_adder" in sub.columns:
            _ll_s = _finite(sub["ll_sizer"])
            _ll_a = _finite(sub["ll_adder"])
            _ll_l = _finite(sub["ll_lfc"]) if "ll_lfc" in sub.columns else np.array([], dtype=float)
            _ll_f = _finite(sub["ll_fptd"]) if "ll_fptd" in sub.columns else np.array([], dtype=float)
            _ll_gm = _finite(sub["ll_gamma"])    if "ll_gamma"    in sub.columns else np.array([], dtype=float)
            _ll_gs = _finite(sub["ll_gaussian"]) if "ll_gaussian" in sub.columns else np.array([], dtype=float)
            _ll_ln = _finite(sub["ll_lognormal"]) if "ll_lognormal" in sub.columns else np.array([], dtype=float)
            _ll_ln_lc = _finite(sub["ll_lognormal_lasso_C"]) if "ll_lognormal_lasso_C" in sub.columns else np.array([], dtype=float)
            _ll_ln_ols_c = _finite(sub["ll_lognormal_ols_C"]) if "ll_lognormal_ols_C" in sub.columns else np.array([], dtype=float)
            _ll_ln_red = _finite(sub["ll_lognormal_reduced"]) if "ll_lognormal_reduced" in sub.columns else np.array([], dtype=float)
            _ll_gg_ols = _finite(sub["ll_gengamma_ols"]) if "ll_gengamma_ols" in sub.columns else np.array([], dtype=float)
            if _ll_s.size > 0 or _ll_a.size > 0 or _ll_l.size > 0 or _ll_f.size > 0 or _ll_gm.size > 0 or _ll_gs.size > 0 or _ll_ln.size > 0 or _ll_ln_lc.size > 0 or _ll_ln_ols_c.size > 0 or _ll_ln_red.size > 0 or _ll_gg_ols.size > 0:
                fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.2))

                # Compute common xlim from all
                _all_ll = np.concatenate([x for x in [_ll_s, _ll_a, _ll_l, _ll_f, _ll_gm, _ll_gs, _ll_ln, _ll_ln_lc, _ll_ln_ols_c, _ll_ln_red, _ll_gg_ols] if x.size > 0])
                _xlim = (float(np.min(_all_ll)), float(np.max(_all_ll)))
                _pad = 0.03 * (_xlim[1] - _xlim[0]) if _xlim[1] > _xlim[0] else 0.5
                _xlim = (_xlim[0] - _pad, _xlim[1] + _pad)

                # PDF (histograms)
                if _ll_s.size > 0:
                    ax_pdf.hist(_ll_s, bins=30, alpha=0.7, color="tab:blue", label="sizer", density=True)
                if _ll_a.size > 0:
                    ax_pdf.hist(_ll_a, bins=30, alpha=0.7, color="tab:orange", label="adder", density=True)
                if _ll_l.size > 0:
                    ax_pdf.hist(_ll_l, bins=30, alpha=0.7, color="tab:green", label="lfc", density=True)
                if _ll_f.size > 0:
                    ax_pdf.hist(_ll_f, bins=30, alpha=0.7, color="tab:red", label="fptd", density=True)
                if _ll_gm.size > 0:
                    ax_pdf.hist(_ll_gm, bins=30, alpha=0.7, color="tab:purple", label="gamma", density=True)
                if _ll_gs.size > 0:
                    ax_pdf.hist(_ll_gs, bins=30, alpha=0.7, color="tab:brown", label="gaussian", density=True)
                if _ll_ln.size > 0:
                    ax_pdf.hist(_ll_ln, bins=30, alpha=0.7, color="tab:pink", label="lognormal", density=True)
                if _ll_ln_lc.size > 0:
                    ax_pdf.hist(_ll_ln_lc, bins=30, alpha=0.7, color="tab:cyan", label="lognormal_lasso_C", density=True)
                if _ll_ln_ols_c.size > 0:
                    ax_pdf.hist(_ll_ln_ols_c, bins=30, alpha=0.7, color="tab:olive", label="lognormal_ols_C", density=True)
                if _ll_ln_red.size > 0:
                    ax_pdf.hist(_ll_ln_red, bins=30, alpha=0.7, color="teal", label="lognormal_reduced", density=True)
                if _ll_gg_ols.size > 0:
                    ax_pdf.hist(_ll_gg_ols, bins=30, alpha=0.7, color="tab:gray", label="gengamma_ols", density=True)
                ax_pdf.set_title(f"Percentile LL PDF — sizer vs adder vs lfc vs fptd vs gamma vs gaussian vs lognormal [lineage level]{title_suffix}")
                ax_pdf.set_xlabel("percentile log-likelihood")
                ax_pdf.set_ylabel("density")
                ax_pdf.set_xlim(*_xlim)
                ax_pdf.legend()
                ax_pdf.grid(alpha=0.25, linestyle="--")

                # CDF (ECDF)
                if _ll_s.size > 0:
                    xs_s, ys_s = _ecdf(_ll_s)
                    ax_cdf.plot(xs_s, ys_s, lw=2.0, alpha=0.9, color="tab:blue", label="sizer")
                if _ll_a.size > 0:
                    xs_a, ys_a = _ecdf(_ll_a)
                    ax_cdf.plot(xs_a, ys_a, lw=2.0, alpha=0.9, color="tab:orange", label="adder")
                if _ll_l.size > 0:
                    xs_l, ys_l = _ecdf(_ll_l)
                    ax_cdf.plot(xs_l, ys_l, lw=2.0, alpha=0.9, color="tab:green", label="lfc")
                if _ll_f.size > 0:
                    xs_f, ys_f = _ecdf(_ll_f)
                    ax_cdf.plot(xs_f, ys_f, lw=2.0, alpha=0.9, color="tab:red", label="fptd")
                if _ll_gm.size > 0:
                    xs_gm, ys_gm = _ecdf(_ll_gm)
                    ax_cdf.plot(xs_gm, ys_gm, lw=2.0, alpha=0.9, color="tab:purple", label="gamma")
                if _ll_gs.size > 0:
                    xs_gs, ys_gs = _ecdf(_ll_gs)
                    ax_cdf.plot(xs_gs, ys_gs, lw=2.0, alpha=0.9, color="tab:brown", label="gaussian")
                if _ll_ln.size > 0:
                    xs_ln, ys_ln = _ecdf(_ll_ln)
                    ax_cdf.plot(xs_ln, ys_ln, lw=2.0, alpha=0.9, color="tab:pink", label="lognormal")
                if _ll_ln_lc.size > 0:
                    xs_ln_lc, ys_ln_lc = _ecdf(_ll_ln_lc)
                    ax_cdf.plot(xs_ln_lc, ys_ln_lc, lw=2.0, alpha=0.9, color="tab:cyan", label="lognormal_lasso_C")
                if _ll_ln_ols_c.size > 0:
                    xs_ln_ols_c, ys_ln_ols_c = _ecdf(_ll_ln_ols_c)
                    ax_cdf.plot(xs_ln_ols_c, ys_ln_ols_c, lw=2.0, alpha=0.9, color="tab:olive", label="lognormal_ols_C")
                if _ll_ln_red.size > 0:
                    xs_ln_red, ys_ln_red = _ecdf(_ll_ln_red)
                    ax_cdf.plot(xs_ln_red, ys_ln_red, lw=2.0, alpha=0.9, color="teal", label="lognormal_reduced")
                if _ll_gg_ols.size > 0:
                    xs_gg_ols, ys_gg_ols = _ecdf(_ll_gg_ols)
                    ax_cdf.plot(xs_gg_ols, ys_gg_ols, lw=2.0, alpha=0.9, color="tab:gray", label="gengamma_ols")
                ax_cdf.set_title(f"Percentile LL CDF (ECDF) [lineage level]{title_suffix}")
                ax_cdf.set_xlabel("percentile log-likelihood")
                ax_cdf.set_ylabel("CDF")
                ax_cdf.set_xlim(*_xlim)
                ax_cdf.set_ylim(-0.02, 1.02)
                ax_cdf.legend()
                ax_cdf.grid(alpha=0.25, linestyle="--")

                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "ll_percentile_distributions.png"), dpi=dpi)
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


def _plot_cell_ll_distributions(
    sizer_cell_csv: str,
    adder_cell_csv: str,
    save_dir: str,
    title_suffix: str = "",
    dpi: int = 160,
    show: bool = False,
    per_dataset: bool = True,
    per_dataset_base_dir: str | None = None,
    lfc_cell_csv: str | None = None,
    fptd_cell_csv: str | None = None,
) -> None:
    """
    Plot per-cell log-likelihood distributions (PDF + CDF) for sizer, adder, and optionally LFC and FPTD [cell level].

    Reads the per-cell LL CSVs and generates:
    - cell_ll_pdf_cdf.png in save_dir (pooled across all datasets)
    - cell_ll_pdf_cdf.png in each per-dataset subfolder (if per_dataset=True)
    - cell_ll_pdf_cdf.png in per_dataset_base_dir/<ds_name>/ (if per_dataset_base_dir is set)
    """
    if not os.path.exists(sizer_cell_csv) or not os.path.exists(adder_cell_csv):
        return
    try:
        sizer_df = pd.read_csv(sizer_cell_csv)
        adder_df = pd.read_csv(adder_cell_csv)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return

    lfc_df = None
    if lfc_cell_csv is not None and os.path.exists(lfc_cell_csv):
        try:
            lfc_df = pd.read_csv(lfc_cell_csv)
        except Exception:
            lfc_df = None

    fptd_df = None
    if fptd_cell_csv is not None and os.path.exists(fptd_cell_csv):
        try:
            fptd_df = pd.read_csv(fptd_cell_csv)
        except Exception:
            fptd_df = None

    def _make_fig(s_vals: np.ndarray, a_vals: np.ndarray, out_dir: str, sfx: str, lfc_vals: np.ndarray | None = None, fptd_vals: np.ndarray | None = None) -> None:
        all_finite = np.concatenate(
            [s_vals, a_vals]
            + ([lfc_vals] if lfc_vals is not None and lfc_vals.size > 0 else [])
            + ([fptd_vals] if fptd_vals is not None and fptd_vals.size > 0 else [])
        )
        if all_finite.size == 0:
            return
        q_lo, q_hi = np.percentile(all_finite, [1, 99])
        xlim = (q_lo, q_hi)
        os.makedirs(out_dir, exist_ok=True)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.2))

        if s_vals.size > 0:
            ax_pdf.hist(s_vals, bins=50, alpha=0.7, color="tab:blue", label="sizer", density=True, range=xlim)
        if a_vals.size > 0:
            ax_pdf.hist(a_vals, bins=50, alpha=0.7, color="tab:orange", label="adder", density=True, range=xlim)
        if lfc_vals is not None and lfc_vals.size > 0:
            ax_pdf.hist(lfc_vals, bins=50, alpha=0.7, color="tab:green", label="lfc", density=True, range=xlim)
        if fptd_vals is not None and fptd_vals.size > 0:
            ax_pdf.hist(fptd_vals, bins=50, alpha=0.7, color="tab:red", label="fptd", density=True, range=xlim)
        ax_pdf.set_title(f"Per-cell LL PDF — sizer vs adder vs lfc vs fptd [cell level]{sfx}")
        ax_pdf.set_xlabel("cell log-likelihood")
        ax_pdf.set_ylabel("density")
        ax_pdf.set_xlim(*xlim)
        ax_pdf.legend()
        ax_pdf.grid(alpha=0.25, linestyle="--")

        xs_s, ys_s = _ecdf(s_vals)
        xs_a, ys_a = _ecdf(a_vals)
        if xs_s.size > 0:
            ax_cdf.plot(xs_s, ys_s, lw=2.0, color="tab:blue", label="sizer")
        if xs_a.size > 0:
            ax_cdf.plot(xs_a, ys_a, lw=2.0, color="tab:orange", label="adder")
        if lfc_vals is not None and lfc_vals.size > 0:
            xs_l, ys_l = _ecdf(lfc_vals)
            ax_cdf.plot(xs_l, ys_l, lw=2.0, color="tab:green", label="lfc")
        if fptd_vals is not None and fptd_vals.size > 0:
            xs_f, ys_f = _ecdf(fptd_vals)
            ax_cdf.plot(xs_f, ys_f, lw=2.0, color="tab:red", label="fptd")
        ax_cdf.set_title(f"Per-cell LL CDF (ECDF) — sizer vs adder vs lfc vs fptd [cell level]{sfx}")
        ax_cdf.set_xlabel("cell log-likelihood")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_xlim(*xlim)
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.legend()
        ax_cdf.grid(alpha=0.25, linestyle="--")

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "cell_ll_pdf_cdf.png"), dpi=dpi)
        if show:
            plt.show()
        plt.close(fig)

    # Pooled figure
    s_all = _finite(sizer_df["ll_cell_sizer"]) if "ll_cell_sizer" in sizer_df.columns else np.array([])
    a_all = _finite(adder_df["ll_cell_adder"]) if "ll_cell_adder" in adder_df.columns else np.array([])
    l_all = _finite(lfc_df["ll_cell_lfc"]) if lfc_df is not None and "ll_cell_lfc" in lfc_df.columns else np.array([])
    fp_all = _finite(fptd_df["ll_cell_fptd"]) if fptd_df is not None and "ll_cell_fptd" in fptd_df.columns else np.array([])
    _make_fig(
        s_all, a_all, save_dir, title_suffix,
        lfc_vals=l_all if l_all.size > 0 else None,
        fptd_vals=fp_all if fp_all.size > 0 else None,
    )

    # Per-dataset figures
    if per_dataset and "dataset" in sizer_df.columns and "dataset" in adder_df.columns:
        all_datasets = sorted(set(sizer_df["dataset"].unique()) | set(adder_df["dataset"].unique()))
        for ds_name in all_datasets:
            s_sub = sizer_df[sizer_df["dataset"] == ds_name]
            a_sub = adder_df[adder_df["dataset"] == ds_name]
            s_vals = _finite(s_sub["ll_cell_sizer"]) if "ll_cell_sizer" in s_sub.columns else np.array([])
            a_vals = _finite(a_sub["ll_cell_adder"]) if "ll_cell_adder" in a_sub.columns else np.array([])
            l_vals: np.ndarray | None = None
            if lfc_df is not None and "dataset" in lfc_df.columns and "ll_cell_lfc" in lfc_df.columns:
                l_sub = lfc_df[lfc_df["dataset"] == ds_name]
                l_arr = _finite(l_sub["ll_cell_lfc"])
                l_vals = l_arr if l_arr.size > 0 else None
            fp_vals: np.ndarray | None = None
            if fptd_df is not None and "dataset" in fptd_df.columns and "ll_cell_fptd" in fptd_df.columns:
                fp_sub = fptd_df[fptd_df["dataset"] == ds_name]
                fp_arr = _finite(fp_sub["ll_cell_fptd"])
                fp_vals = fp_arr if fp_arr.size > 0 else None
            ds_dir = os.path.join(save_dir, _safe_name(ds_name))
            _make_fig(s_vals, a_vals, ds_dir, f" — {ds_name}", lfc_vals=l_vals, fptd_vals=fp_vals)
            if per_dataset_base_dir is not None:
                extra_dir = os.path.join(per_dataset_base_dir, _safe_name(ds_name))
                _make_fig(s_vals, a_vals, extra_dir, f" — {ds_name}", lfc_vals=l_vals, fptd_vals=fp_vals)


def _plot_theta_u_scatter_pairs_lineage(
    df: "pd.DataFrame",
    save_dir: str,
    title_suffix: str = "",
    color_by_dataset: bool = False,
    dpi: int = 160,
    show: bool = False,
) -> None:
    """
    Create 1×3 scatter pair plots of per-lineage θ_u estimates for sizer and adder.
    Panels: (mu, tau), (mu, sigma), (tau, sigma).
    """
    colmap = {
        "sizer": ("mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer"),
        "adder": ("mu_hat_adder", "tau_hat_adder", "sigma_hat_adder"),
    }
    os.makedirs(save_dir, exist_ok=True)
    for hyp, (mu_c, tau_c, sig_c) in colmap.items():
        missing = [c for c in (mu_c, tau_c, sig_c) if c not in df.columns]
        if missing:
            continue
        s = df.copy()
        for c in (mu_c, tau_c, sig_c):
            s[c] = pd.to_numeric(s[c], errors="coerce")
        s = s[np.isfinite(s[mu_c]) & np.isfinite(s[tau_c]) & np.isfinite(s[sig_c])]
        s = s[(s[tau_c] > 0) & (s[sig_c] > 0)]
        if len(s) == 0:
            continue

        mu = s[mu_c].to_numpy(dtype=float)
        tau = np.log10(s[tau_c].to_numpy(dtype=float))
        sig = s[sig_c].to_numpy(dtype=float)
        tau_label = "log10(tau_hat)"

        if color_by_dataset and "dataset" in s.columns:
            ds_names = s["dataset"].astype(str).to_numpy()
            uniq = sorted(set(ds_names))
            cmap = plt.get_cmap("tab10" if len(uniq) <= 10 else "tab20")
            color_map = {name: cmap(i % cmap.N) for i, name in enumerate(uniq)}
            colors = [color_map[d] for d in ds_names]
        else:
            colors = None

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), constrained_layout=True)
        pairs = [
            (mu, tau, "mu_hat", tau_label, f"{hyp}: (mu, tau){title_suffix}"),
            (mu, sig, "mu_hat", "sigma_hat", f"{hyp}: (mu, sigma){title_suffix}"),
            (tau, sig, tau_label, "sigma_hat", f"{hyp}: (tau, sigma){title_suffix}"),
        ]
        for ax, (xd, yd, xl, yl, title) in zip(axes, pairs):
            if colors is not None:
                ax.scatter(xd, yd, s=12, alpha=0.45, linewidths=0, c=colors)
            else:
                ax.scatter(xd, yd, s=12, alpha=0.55, linewidths=0)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.set_title(title)
            ax.grid(alpha=0.25, linestyle="--")

        if colors is not None and "dataset" in s.columns:
            import matplotlib.lines as mlines
            uniq = sorted(set(s["dataset"].astype(str)))
            handles = [mlines.Line2D([], [], color=color_map[name], marker='o', linestyle='None',
                                     markersize=6, label=name) for name in uniq]
            fig.legend(handles=handles, frameon=False, fontsize=8,
                       bbox_to_anchor=(1.01, 1.0), loc="upper left",
                       ncol=1 if len(uniq) <= 12 else 2)

        out_file = os.path.join(save_dir, f"theta_u_scatter_pairs_{hyp}.png")
        fig.savefig(out_file, dpi=dpi, bbox_inches="tight" if colors is not None else None)
        if show:
            plt.show()
        plt.close(fig)


def _plot_gt_vs_mle_lineage(
    df: "pd.DataFrame",
    save_dir: str,
    title_suffix: str = "",
    dpi: int = 160,
    show: bool = False,
) -> None:
    """
    Generate GT-vs-MLE scatter plots and error histograms for sizer/adder truth labels.
    Skips gracefully if GT columns are absent or all NaN.
    """
    gt_cols = {"gt_mu_u_dim", "gt_tau_u_dim", "gt_sigma_u_dim"}
    mle_cols = {"mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
                "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder"}
    if not gt_cols.issubset(set(df.columns)) or not mle_cols.issubset(set(df.columns)):
        return
    if "truth" not in df.columns:
        return

    os.makedirs(save_dir, exist_ok=True)

    for truth_label in ("sizer", "adder"):
        sub_t = df[df["truth"] == truth_label].copy()
        if len(sub_t) == 0:
            continue

        if truth_label == "sizer":
            mu_hat = pd.to_numeric(sub_t["mu_hat_sizer"], errors="coerce").to_numpy(dtype=float)
            tau_hat = pd.to_numeric(sub_t["tau_hat_sizer"], errors="coerce").to_numpy(dtype=float)
            sig_hat = pd.to_numeric(sub_t["sigma_hat_sizer"], errors="coerce").to_numpy(dtype=float)
        else:
            mu_hat = pd.to_numeric(sub_t["mu_hat_adder"], errors="coerce").to_numpy(dtype=float)
            tau_hat = pd.to_numeric(sub_t["tau_hat_adder"], errors="coerce").to_numpy(dtype=float)
            sig_hat = pd.to_numeric(sub_t["sigma_hat_adder"], errors="coerce").to_numpy(dtype=float)

        gt_mu = pd.to_numeric(sub_t["gt_mu_u_dim"], errors="coerce").to_numpy(dtype=float)
        gt_tau = pd.to_numeric(sub_t["gt_tau_u_dim"], errors="coerce").to_numpy(dtype=float)
        gt_sig = pd.to_numeric(sub_t["gt_sigma_u_dim"], errors="coerce").to_numpy(dtype=float)

        if not np.any(np.isfinite(gt_mu)) and not np.any(np.isfinite(gt_tau)) and not np.any(np.isfinite(gt_sig)):
            continue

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
            fig.savefig(os.path.join(save_dir, fname), dpi=dpi)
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
            fig.savefig(os.path.join(save_dir, fname), dpi=dpi)
            if show:
                plt.show()
            plt.close(fig)

        _scatter(gt_mu,  mu_hat,  "mu_u",    f"gt_vs_hat_mu_{truth_label}.png")
        _scatter(gt_tau, tau_hat, "tau_u",   f"gt_vs_hat_tau_{truth_label}.png")
        _scatter(gt_sig, sig_hat, "sigma_u", f"gt_vs_hat_sigma_{truth_label}.png")
        _errhist(gt_mu,  mu_hat,  "mu_u",    f"err_mu_{truth_label}.png")
        _errhist(gt_tau, tau_hat, "tau_u",   f"err_tau_{truth_label}.png")
        _errhist(gt_sig, sig_hat, "sigma_u", f"err_sigma_{truth_label}.png")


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
    normalize_per_lineage: bool = False,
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
    if not normalize_per_lineage:
        obs_n, _U0, _T0 = normalize_dataset(obs)

    mu_s, tau_s, sig_s = theta_sizer
    mu_a, tau_a, sig_a = theta_adder

    sizer_parts = []
    adder_parts = []
    ratio_parts = []

    n_lineages = obs.shape[0] if normalize_per_lineage else obs_n.shape[0]
    for i in range(n_lineages):
        if normalize_per_lineage:
            try:
                obs_n_lin, _U0_lin, _T0_lin = normalize_dataset(obs[i : i + 1])
            except ValueError:
                continue
            lin = lineage_tensors(obs_n_lin[0], device=dev, alpha_cap=float(alpha_cap))
        else:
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
    outdirName: str = "summary_plots_dataset_level",
    normalize_per_lineage: bool = False,
    model_fptd: str | None = None,
    scaler_fptd: str | None = None,
    model_gamma: str | None = None,
    scaler_gamma: str | None = None,
    model_gaussian: str | None = None,
    scaler_gaussian: str | None = None,
    model_lognormal: str | None = None,
    scaler_lognormal: str | None = None,
    sur_lasso_ln: "SurrogateLassoLogNormal | None" = None,
    sur_ols_ln: "SurrogateLassoLogNormal | None" = None,
    sur_lognormal_red: "SurrogateLogNormal | None" = None,
    sur_gengamma_ols: "SurrogateGengammaOLS | None" = None,
) -> str:
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), outdirName)
    os.makedirs(save_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must match --datasets length")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    sur_fptd = None
    if model_fptd is not None and scaler_fptd is not None and os.path.exists(model_fptd) and os.path.exists(scaler_fptd):
        try:
            sur_fptd = SurrogateGengamma(model_fptd, scaler_fptd, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_distributions] Could not load FPTD model: {_e}")
            sur_fptd = None
    sur_gamma = None
    if model_gamma is not None and scaler_gamma is not None and os.path.exists(model_gamma) and os.path.exists(scaler_gamma):
        try:
            sur_gamma = SurrogateGamma(model_gamma, scaler_gamma, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_distributions] Could not load Gamma model: {_e}")
            sur_gamma = None
    sur_gaussian = None
    if model_gaussian is not None and scaler_gaussian is not None and os.path.exists(model_gaussian) and os.path.exists(scaler_gaussian):
        try:
            sur_gaussian = SurrogateGaussian(model_gaussian, scaler_gaussian, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_distributions] Could not load Gaussian model: {_e}")
            sur_gaussian = None
    sur_lognormal = None
    if model_lognormal is not None and scaler_lognormal is not None and os.path.exists(model_lognormal) and os.path.exists(scaler_lognormal):
        try:
            sur_lognormal = SurrogateLogNormal(model_lognormal, scaler_lognormal, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_distributions] Could not load LogNormal model: {_e}")
            sur_lognormal = None

    rng = np.random.default_rng(0)

    pooled_sizer = []
    pooled_adder = []
    pooled_fptd = []
    pooled_gamma = []
    pooled_gaussian = []
    pooled_lognormal = []
    pooled_lognormal_lasso_C = []
    pooled_lognormal_ols_C = []
    pooled_lognormal_red = []
    pooled_gengamma_ols = []

    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    dev = torch.device(device)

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
            normalize_per_lineage=normalize_per_lineage,
        )

        # FPTD per-cell contributions (parameter-free)
        per_fptd = np.array([], dtype=float)
        if sur_fptd is not None:
            try:
                _obs_f, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_f, _, _ = normalize_dataset(_obs_f)
                _fptd_parts = []
                for _i in range(_obs_f.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_f, _, _ = normalize_dataset(_obs_f[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_f = lineage_tensors(_obs_n_lin_f[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_f = lineage_tensors(_obs_n_f[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_f:
                        _ll_f = fptd_loglik_per_cell(sur_fptd, _lin_f)
                        _fin_f = _ll_f[np.isfinite(_ll_f)]
                        if _fin_f.size > 0:
                            _fptd_parts.append(_fin_f)
                if _fptd_parts:
                    per_fptd = np.concatenate(_fptd_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_fptd.size > max_cells_per_dataset:
                        _idx_f = rng.choice(per_fptd.size, size=max_cells_per_dataset, replace=False)
                        per_fptd = per_fptd[_idx_f]
            except Exception as _ef:
                print(f"[plot_per_cell_ll_distributions] FPTD error for {ds_name}: {_ef}")
                per_fptd = np.array([], dtype=float)

        per_gamma = np.array([], dtype=float)
        if sur_gamma is not None:
            try:
                _obs_gm, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_gm, _, _ = normalize_dataset(_obs_gm)
                _gamma_parts = []
                for _i in range(_obs_gm.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_gm, _, _ = normalize_dataset(_obs_gm[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_gm = lineage_tensors(_obs_n_lin_gm[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_gm = lineage_tensors(_obs_n_gm[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_gm:
                        _ll_gm = gamma_loglik_per_cell(sur_gamma, _lin_gm)
                        _fin_gm = _ll_gm[np.isfinite(_ll_gm)]
                        if _fin_gm.size > 0:
                            _gamma_parts.append(_fin_gm)
                if _gamma_parts:
                    per_gamma = np.concatenate(_gamma_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_gamma.size > max_cells_per_dataset:
                        _idx_gm = rng.choice(per_gamma.size, size=max_cells_per_dataset, replace=False)
                        per_gamma = per_gamma[_idx_gm]
            except Exception as _ef:
                print(f"[plot_per_cell_ll_distributions] Gamma error for {ds_name}: {_ef}")
                per_gamma = np.array([], dtype=float)

        per_gaussian = np.array([], dtype=float)
        if sur_gaussian is not None:
            try:
                _obs_gs, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_gs, _, _ = normalize_dataset(_obs_gs)
                _gaussian_parts = []
                for _i in range(_obs_gs.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_gs, _, _ = normalize_dataset(_obs_gs[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_gs = lineage_tensors(_obs_n_lin_gs[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_gs = lineage_tensors(_obs_n_gs[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_gs:
                        _ll_gs = gaussian_loglik_per_cell(sur_gaussian, _lin_gs)
                        _fin_gs = _ll_gs[np.isfinite(_ll_gs)]
                        if _fin_gs.size > 0:
                            _gaussian_parts.append(_fin_gs)
                if _gaussian_parts:
                    per_gaussian = np.concatenate(_gaussian_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_gaussian.size > max_cells_per_dataset:
                        _idx_gs = rng.choice(per_gaussian.size, size=max_cells_per_dataset, replace=False)
                        per_gaussian = per_gaussian[_idx_gs]
            except Exception as _ef:
                print(f"[plot_per_cell_ll_distributions] Gaussian error for {ds_name}: {_ef}")
                per_gaussian = np.array([], dtype=float)

        per_lognormal = np.array([], dtype=float)
        if sur_lognormal is not None:
            try:
                _obs_ln, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ln, _, _ = normalize_dataset(_obs_ln)
                _lognormal_parts = []
                for _i in range(_obs_ln.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ln, _, _ = normalize_dataset(_obs_ln[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ln = lineage_tensors(_obs_n_lin_ln[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ln = lineage_tensors(_obs_n_ln[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_ln:
                        _ll_ln = lognormal_loglik_per_cell(sur_lognormal, _lin_ln)
                        _fin_ln = _ll_ln[np.isfinite(_ll_ln)]
                        if _fin_ln.size > 0:
                            _lognormal_parts.append(_fin_ln)
                if _lognormal_parts:
                    per_lognormal = np.concatenate(_lognormal_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal.size > max_cells_per_dataset:
                        _idx_ln = rng.choice(per_lognormal.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal = per_lognormal[_idx_ln]
            except Exception as _ef:
                print(f"[plot_per_cell_ll_distributions] LogNormal error for {ds_name}: {_ef}")
                per_lognormal = np.array([], dtype=float)

        per_lognormal_lasso_C = np.array([], dtype=float)
        if sur_lasso_ln is not None:
            try:
                _obs_ln_lc, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ln_lc, _, _ = normalize_dataset(_obs_ln_lc)
                _lognormal_lc_parts = []
                for _i in range(_obs_ln_lc.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ln_lc, _, _ = normalize_dataset(_obs_ln_lc[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ln_lc = lineage_tensors(_obs_n_lin_ln_lc[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ln_lc = lineage_tensors(_obs_n_ln_lc[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_ln_lc:
                        _ll_ln_lc = lognormal_lasso_C_loglik_per_cell(sur_lasso_ln, _lin_ln_lc)
                        _fin_ln_lc = _ll_ln_lc[np.isfinite(_ll_ln_lc)]
                        if _fin_ln_lc.size > 0:
                            _lognormal_lc_parts.append(_fin_ln_lc)
                if _lognormal_lc_parts:
                    per_lognormal_lasso_C = np.concatenate(_lognormal_lc_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal_lasso_C.size > max_cells_per_dataset:
                        _idx_ln_lc = rng.choice(per_lognormal_lasso_C.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal_lasso_C = per_lognormal_lasso_C[_idx_ln_lc]
            except Exception as _ef:
                print(f"[plot_per_cell_ll_distributions] LassoLogNormal-C error for {ds_name}: {_ef}")
                per_lognormal_lasso_C = np.array([], dtype=float)

        per_lognormal_ols_C = np.array([], dtype=float)
        if sur_ols_ln is not None:
            try:
                _obs_ols_c, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ols_c, _, _ = normalize_dataset(_obs_ols_c)
                _ols_c_parts = []
                for _i in range(_obs_ols_c.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ols_c, _, _ = normalize_dataset(_obs_ols_c[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ols_c = lineage_tensors(_obs_n_lin_ols_c[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ols_c = lineage_tensors(_obs_n_ols_c[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_ols_c:
                        _ll_ols_c = lognormal_lasso_C_loglik_per_cell(sur_ols_ln, _lin_ols_c)
                        _fin_ols_c = _ll_ols_c[np.isfinite(_ll_ols_c)]
                        if _fin_ols_c.size > 0:
                            _ols_c_parts.append(_fin_ols_c)
                if _ols_c_parts:
                    per_lognormal_ols_C = np.concatenate(_ols_c_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal_ols_C.size > max_cells_per_dataset:
                        _idx_ols_c = rng.choice(per_lognormal_ols_C.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal_ols_C = per_lognormal_ols_C[_idx_ols_c]
            except Exception as _ef:
                print(f"[plot_per_cell_ll_distributions] OlsLogNormal-C error for {ds_name}: {_ef}")
                per_lognormal_ols_C = np.array([], dtype=float)

        per_lognormal_red = np.array([], dtype=float)
        if sur_lognormal_red is not None:
            try:
                _obs_ln_red, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ln_red, _, _ = normalize_dataset(_obs_ln_red)
                _lognormal_red_parts = []
                for _i in range(_obs_ln_red.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ln_red, _, _ = normalize_dataset(_obs_ln_red[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ln_red = lineage_tensors(_obs_n_lin_ln_red[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ln_red = lineage_tensors(_obs_n_ln_red[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_ln_red:
                        _ll_ln_red = lognormal_reduced_loglik_per_cell(sur_lognormal_red, _lin_ln_red)
                        _fin_ln_red = _ll_ln_red[np.isfinite(_ll_ln_red)]
                        if _fin_ln_red.size > 0:
                            _lognormal_red_parts.append(_fin_ln_red)
                if _lognormal_red_parts:
                    per_lognormal_red = np.concatenate(_lognormal_red_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal_red.size > max_cells_per_dataset:
                        _idx_ln_red = rng.choice(per_lognormal_red.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal_red = per_lognormal_red[_idx_ln_red]
            except Exception as _ef:
                print(f"[plot_per_cell_ll_distributions] LogNormal-Reduced error for {ds_name}: {_ef}")
                per_lognormal_red = np.array([], dtype=float)

        per_gengamma_ols = np.array([], dtype=float)
        if sur_gengamma_ols is not None:
            try:
                _obs_gg, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_gg, _, _ = normalize_dataset(_obs_gg)
                _gengamma_ols_parts = []
                for _i in range(_obs_gg.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_gg, _, _ = normalize_dataset(_obs_gg[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_gg = lineage_tensors(_obs_n_lin_gg[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_gg = lineage_tensors(_obs_n_gg[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_gg:
                        _ll_gg = gengamma_ols_loglik_per_cell(sur_gengamma_ols, _lin_gg)
                        _fin_gg = _ll_gg[np.isfinite(_ll_gg)]
                        if _fin_gg.size > 0:
                            _gengamma_ols_parts.append(_fin_gg)
                if _gengamma_ols_parts:
                    per_gengamma_ols = np.concatenate(_gengamma_ols_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_gengamma_ols.size > max_cells_per_dataset:
                        _idx_gg = rng.choice(per_gengamma_ols.size, size=max_cells_per_dataset, replace=False)
                        per_gengamma_ols = per_gengamma_ols[_idx_gg]
            except Exception as _ef_gg:
                print(f"[plot_per_cell_ll_distributions] GengammaOLS error for {ds_name}: {_ef_gg}")
                per_gengamma_ols = np.array([], dtype=float)

        if per_s.size:
            pooled_sizer.append(per_s)
        if per_a.size:
            pooled_adder.append(per_a)
        if per_fptd.size:
            pooled_fptd.append(per_fptd)
        if per_gamma.size:
            pooled_gamma.append(per_gamma)
        if per_gaussian.size:
            pooled_gaussian.append(per_gaussian)
        if per_lognormal.size:
            pooled_lognormal.append(per_lognormal)
        if per_lognormal_lasso_C.size:
            pooled_lognormal_lasso_C.append(per_lognormal_lasso_C)
        if per_lognormal_ols_C.size:
            pooled_lognormal_ols_C.append(per_lognormal_ols_C)
        if per_lognormal_red.size:
            pooled_lognormal_red.append(per_lognormal_red)
        if per_gengamma_ols.size:
            pooled_gengamma_ols.append(per_gengamma_ols)

        union = np.concatenate(
            [x for x in [per_s, per_a, per_fptd, per_gamma, per_gaussian, per_lognormal, per_lognormal_lasso_C, per_lognormal_ols_C, per_lognormal_red, per_gengamma_ols] if x.size > 0]
        ) if (per_s.size or per_a.size or per_fptd.size or per_gamma.size or per_gaussian.size or per_lognormal.size or per_lognormal_lasso_C.size or per_lognormal_ols_C.size or per_lognormal_red.size or per_gengamma_ols.size) else np.array([])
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
    pooled_fp = np.concatenate(pooled_fptd) if pooled_fptd else np.array([], dtype=float)
    pooled_gm = np.concatenate(pooled_gamma) if pooled_gamma else np.array([], dtype=float)
    pooled_gs = np.concatenate(pooled_gaussian) if pooled_gaussian else np.array([], dtype=float)
    pooled_ln = np.concatenate(pooled_lognormal) if pooled_lognormal else np.array([], dtype=float)
    pooled_ln_lc = np.concatenate(pooled_lognormal_lasso_C) if pooled_lognormal_lasso_C else np.array([], dtype=float)
    pooled_ln_ols_c = np.concatenate(pooled_lognormal_ols_C) if pooled_lognormal_ols_C else np.array([], dtype=float)
    pooled_ln_red = np.concatenate(pooled_lognormal_red) if pooled_lognormal_red else np.array([], dtype=float)
    pooled_gg_ols = np.concatenate(pooled_gengamma_ols) if pooled_gengamma_ols else np.array([], dtype=float)
    union = np.concatenate([x for x in [pooled_s, pooled_a, pooled_fp, pooled_gm, pooled_gs, pooled_ln, pooled_ln_lc, pooled_ln_ols_c, pooled_ln_red, pooled_gg_ols] if x.size > 0]) if (pooled_s.size or pooled_a.size or pooled_fp.size or pooled_gm.size or pooled_gs.size or pooled_ln.size or pooled_ln_lc.size or pooled_ln_ols_c.size or pooled_ln_red.size or pooled_gg_ols.size) else np.array([], dtype=float)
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
    outdirName: str = "summary_plots_dataset_level",
    normalize_per_lineage: bool = False,
    model_fptd: str | None = None,
    scaler_fptd: str | None = None,
    model_gamma: str | None = None,
    scaler_gamma: str | None = None,
    model_gaussian: str | None = None,
    scaler_gaussian: str | None = None,
    model_lognormal: str | None = None,
    scaler_lognormal: str | None = None,
    sur_lasso_ln: "SurrogateLassoLogNormal | None" = None,
    sur_ols_ln: "SurrogateLassoLogNormal | None" = None,
    sur_lognormal_red: "SurrogateLogNormal | None" = None,
    sur_gengamma_ols: "SurrogateGengammaOLS | None" = None,
) -> str:
    """
    (6) Per-cell LL overlay (sizer vs adder)
    Creates:
      - <dataset>/per_cell_ll_pdf_cdf_overlay.png (1x2 overlay)
      - POOLED/per_cell_ll_pdf_cdf_overlay_POOLED.png
    """
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), outdirName)
    os.makedirs(save_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must match --datasets length")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    sur_fptd = None
    if model_fptd is not None and scaler_fptd is not None and os.path.exists(model_fptd) and os.path.exists(scaler_fptd):
        try:
            sur_fptd = SurrogateGengamma(model_fptd, scaler_fptd, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_overlay] Could not load FPTD model: {_e}")
            sur_fptd = None
    sur_gamma = None
    if model_gamma is not None and scaler_gamma is not None and os.path.exists(model_gamma) and os.path.exists(scaler_gamma):
        try:
            sur_gamma = SurrogateGamma(model_gamma, scaler_gamma, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_overlay] Could not load Gamma model: {_e}")
            sur_gamma = None
    sur_gaussian = None
    if model_gaussian is not None and scaler_gaussian is not None and os.path.exists(model_gaussian) and os.path.exists(scaler_gaussian):
        try:
            sur_gaussian = SurrogateGaussian(model_gaussian, scaler_gaussian, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_overlay] Could not load Gaussian model: {_e}")
            sur_gaussian = None
    sur_lognormal = None
    if model_lognormal is not None and scaler_lognormal is not None and os.path.exists(model_lognormal) and os.path.exists(scaler_lognormal):
        try:
            sur_lognormal = SurrogateLogNormal(model_lognormal, scaler_lognormal, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_overlay] Could not load LogNormal model: {_e}")
            sur_lognormal = None

    rng = np.random.default_rng(0)
    pooled_s, pooled_a, pooled_lfc, pooled_fptd = [], [], [], []
    pooled_gamma = []
    pooled_gaussian = []
    pooled_lognormal = []
    pooled_lognormal_lasso_C = []
    pooled_lognormal_ols_C = []
    pooled_lognormal_red = []
    pooled_gengamma_ols = []

    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    dev = torch.device(device)

    def _compute_lfc_contribs(ds_path, row, device, alpha_cap, normalize_per_lineage):
        """Compute per-cell LFC log-likelihood contributions for a dataset."""
        beta_lfc = float(row["beta_hat_lfc"]) if "beta_hat_lfc" in row.index else np.nan
        sigma2_lfc = float(row["sigma2_zeta_hat_lfc"]) if "sigma2_zeta_hat_lfc" in row.index else np.nan
        if not (np.isfinite(beta_lfc) and np.isfinite(sigma2_lfc) and sigma2_lfc > 0):
            return None
        try:
            obs_lfc, _gt_lfc, _ids_lfc = load_observations_and_gt(ds_path)
            _lfc_phi = []
            _lfc_xb = []
            _lfc_alpha = []
            if normalize_per_lineage:
                for i in range(obs_lfc.shape[0]):
                    try:
                        obs_n_lin, _U0l, _T0l = normalize_dataset(obs_lfc[i : i + 1])
                    except ValueError:
                        continue
                    lin = lineage_tensors(obs_n_lin[0], device=torch.device(device), alpha_cap=float(alpha_cap))
                    if lin:
                        _lfc_phi.append((lin["alpha"] * lin["T"]).cpu().numpy())
                        _lfc_xb.append(lin["xb"].cpu().numpy())
                        _lfc_alpha.append(lin["alpha"].cpu().numpy())
            else:
                obs_n_lfc, _U0l, _T0l = normalize_dataset(obs_lfc)
                for i in range(obs_n_lfc.shape[0]):
                    lin = lineage_tensors(obs_n_lfc[i], device=torch.device(device), alpha_cap=float(alpha_cap))
                    if lin:
                        _lfc_phi.append((lin["alpha"] * lin["T"]).cpu().numpy())
                        _lfc_xb.append(lin["xb"].cpu().numpy())
                        _lfc_alpha.append(lin["alpha"].cpu().numpy())
            if not _lfc_phi:
                return None
            _phi_all = np.concatenate(_lfc_phi)
            _xb_all = np.concatenate(_lfc_xb)
            _alpha_all = np.concatenate(_lfc_alpha)
            _valid = np.isfinite(_phi_all) & np.isfinite(_xb_all) & (_xb_all > 0) & (_alpha_all > 0)
            _phi_all = _phi_all[_valid]
            _xb_all = _xb_all[_valid]
            _alpha_all = _alpha_all[_valid]
            if len(_phi_all) == 0:
                return None
            contribs = lfc_loglik_per_cell(_phi_all, _xb_all, beta_lfc, sigma2_lfc, _alpha_all)
            contribs = contribs[np.isfinite(contribs)]
            return contribs if len(contribs) > 0 else None
        except Exception:
            return None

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
            normalize_per_lineage=normalize_per_lineage,
        )

        per_lfc = _compute_lfc_contribs(ds_path, row, device, alpha_cap, normalize_per_lineage)

        # FPTD per-cell contributions (parameter-free)
        per_fptd_ds = np.array([], dtype=float)
        if sur_fptd is not None:
            try:
                _obs_ov, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ov, _, _ = normalize_dataset(_obs_ov)
                _fptd_ov_parts = []
                for _i in range(_obs_ov.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ov, _, _ = normalize_dataset(_obs_ov[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov = lineage_tensors(_obs_n_lin_ov[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov = lineage_tensors(_obs_n_ov[_i], device=dev, alpha_cap=float(alpha_cap))
                    if "f" not in _lin_ov:
                        continue
                    _ll_ov = fptd_loglik_per_cell(sur_fptd, _lin_ov)
                    _fin_ov = _ll_ov[np.isfinite(_ll_ov)]
                    if _fin_ov.size > 0:
                        _fptd_ov_parts.append(_fin_ov)
                if _fptd_ov_parts:
                    per_fptd_ds = np.concatenate(_fptd_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_fptd_ds.size > max_cells_per_dataset:
                        _idx_ov = rng.choice(per_fptd_ds.size, size=max_cells_per_dataset, replace=False)
                        per_fptd_ds = per_fptd_ds[_idx_ov]
            except Exception as _ef:
                print(f"[WARN] FPTD per-cell LL failed for {ds_name}: {_ef}")
                per_fptd_ds = np.array([], dtype=float)

        per_gamma_ds = np.array([], dtype=float)
        if sur_gamma is not None:
            try:
                _obs_ov_gm, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ov_gm, _, _ = normalize_dataset(_obs_ov_gm)
                _gamma_ov_parts = []
                for _i in range(_obs_ov_gm.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ov_gm, _, _ = normalize_dataset(_obs_ov_gm[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov_gm = lineage_tensors(_obs_n_lin_ov_gm[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov_gm = lineage_tensors(_obs_n_ov_gm[_i], device=dev, alpha_cap=float(alpha_cap))
                    if "f" not in _lin_ov_gm:
                        continue
                    _ll_ov_gm = gamma_loglik_per_cell(sur_gamma, _lin_ov_gm)
                    _fin_ov_gm = _ll_ov_gm[np.isfinite(_ll_ov_gm)]
                    if _fin_ov_gm.size > 0:
                        _gamma_ov_parts.append(_fin_ov_gm)
                if _gamma_ov_parts:
                    per_gamma_ds = np.concatenate(_gamma_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_gamma_ds.size > max_cells_per_dataset:
                        _idx_ov_gm = rng.choice(per_gamma_ds.size, size=max_cells_per_dataset, replace=False)
                        per_gamma_ds = per_gamma_ds[_idx_ov_gm]
            except Exception as _ef:
                print(f"[WARN] Gamma per-cell LL failed for {ds_name}: {_ef}")
                per_gamma_ds = np.array([], dtype=float)

        per_gaussian_ds = np.array([], dtype=float)
        if sur_gaussian is not None:
            try:
                _obs_ov_gs, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ov_gs, _, _ = normalize_dataset(_obs_ov_gs)
                _gaussian_ov_parts = []
                for _i in range(_obs_ov_gs.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ov_gs, _, _ = normalize_dataset(_obs_ov_gs[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov_gs = lineage_tensors(_obs_n_lin_ov_gs[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov_gs = lineage_tensors(_obs_n_ov_gs[_i], device=dev, alpha_cap=float(alpha_cap))
                    if "f" not in _lin_ov_gs:
                        continue
                    _ll_ov_gs = gaussian_loglik_per_cell(sur_gaussian, _lin_ov_gs)
                    _fin_ov_gs = _ll_ov_gs[np.isfinite(_ll_ov_gs)]
                    if _fin_ov_gs.size > 0:
                        _gaussian_ov_parts.append(_fin_ov_gs)
                if _gaussian_ov_parts:
                    per_gaussian_ds = np.concatenate(_gaussian_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_gaussian_ds.size > max_cells_per_dataset:
                        _idx_ov_gs = rng.choice(per_gaussian_ds.size, size=max_cells_per_dataset, replace=False)
                        per_gaussian_ds = per_gaussian_ds[_idx_ov_gs]
            except Exception as _ef:
                print(f"[WARN] Gaussian per-cell LL failed for {ds_name}: {_ef}")
                per_gaussian_ds = np.array([], dtype=float)

        per_lognormal_ds = np.array([], dtype=float)
        if sur_lognormal is not None:
            try:
                _obs_ov_ln, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ov_ln, _, _ = normalize_dataset(_obs_ov_ln)
                _lognormal_ov_parts = []
                for _i in range(_obs_ov_ln.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ov_ln, _, _ = normalize_dataset(_obs_ov_ln[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov_ln = lineage_tensors(_obs_n_lin_ov_ln[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov_ln = lineage_tensors(_obs_n_ov_ln[_i], device=dev, alpha_cap=float(alpha_cap))
                    if "f" not in _lin_ov_ln:
                        continue
                    _ll_ov_ln = lognormal_loglik_per_cell(sur_lognormal, _lin_ov_ln)
                    _fin_ov_ln = _ll_ov_ln[np.isfinite(_ll_ov_ln)]
                    if _fin_ov_ln.size > 0:
                        _lognormal_ov_parts.append(_fin_ov_ln)
                if _lognormal_ov_parts:
                    per_lognormal_ds = np.concatenate(_lognormal_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal_ds.size > max_cells_per_dataset:
                        _idx_ov_ln = rng.choice(per_lognormal_ds.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal_ds = per_lognormal_ds[_idx_ov_ln]
            except Exception as _ef:
                print(f"[WARN] LogNormal per-cell LL failed for {ds_name}: {_ef}")
                per_lognormal_ds = np.array([], dtype=float)

        per_lognormal_lasso_C_ds = np.array([], dtype=float)
        if sur_lasso_ln is not None:
            try:
                _obs_ov_ln_lc, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ov_ln_lc, _, _ = normalize_dataset(_obs_ov_ln_lc)
                _lognormal_lc_ov_parts = []
                for _i in range(_obs_ov_ln_lc.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ov_ln_lc, _, _ = normalize_dataset(_obs_ov_ln_lc[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov_ln_lc = lineage_tensors(_obs_n_lin_ov_ln_lc[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov_ln_lc = lineage_tensors(_obs_n_ov_ln_lc[_i], device=dev, alpha_cap=float(alpha_cap))
                    if "f" not in _lin_ov_ln_lc:
                        continue
                    _ll_ov_ln_lc = lognormal_lasso_C_loglik_per_cell(sur_lasso_ln, _lin_ov_ln_lc)
                    _fin_ov_ln_lc = _ll_ov_ln_lc[np.isfinite(_ll_ov_ln_lc)]
                    if _fin_ov_ln_lc.size > 0:
                        _lognormal_lc_ov_parts.append(_fin_ov_ln_lc)
                if _lognormal_lc_ov_parts:
                    per_lognormal_lasso_C_ds = np.concatenate(_lognormal_lc_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal_lasso_C_ds.size > max_cells_per_dataset:
                        _idx_ov_ln_lc = rng.choice(per_lognormal_lasso_C_ds.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal_lasso_C_ds = per_lognormal_lasso_C_ds[_idx_ov_ln_lc]
            except Exception as _ef:
                print(f"[WARN] LassoLogNormal-C per-cell LL failed for {ds_name}: {_ef}")
                per_lognormal_lasso_C_ds = np.array([], dtype=float)

        per_lognormal_ols_C_ds = np.array([], dtype=float)
        if sur_ols_ln is not None:
            try:
                _obs_ov_ols_c, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ov_ols_c, _, _ = normalize_dataset(_obs_ov_ols_c)
                _ols_c_ov_parts = []
                for _i in range(_obs_ov_ols_c.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ov_ols_c, _, _ = normalize_dataset(_obs_ov_ols_c[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov_ols_c = lineage_tensors(_obs_n_lin_ov_ols_c[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov_ols_c = lineage_tensors(_obs_n_ov_ols_c[_i], device=dev, alpha_cap=float(alpha_cap))
                    if "f" not in _lin_ov_ols_c:
                        continue
                    _ll_ov_ols_c = lognormal_lasso_C_loglik_per_cell(sur_ols_ln, _lin_ov_ols_c)
                    _fin_ov_ols_c = _ll_ov_ols_c[np.isfinite(_ll_ov_ols_c)]
                    if _fin_ov_ols_c.size > 0:
                        _ols_c_ov_parts.append(_fin_ov_ols_c)
                if _ols_c_ov_parts:
                    per_lognormal_ols_C_ds = np.concatenate(_ols_c_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal_ols_C_ds.size > max_cells_per_dataset:
                        _idx_ov_ols_c = rng.choice(per_lognormal_ols_C_ds.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal_ols_C_ds = per_lognormal_ols_C_ds[_idx_ov_ols_c]
            except Exception as _ef:
                print(f"[WARN] OlsLogNormal-C per-cell LL failed for {ds_name}: {_ef}")
                per_lognormal_ols_C_ds = np.array([], dtype=float)

        per_lognormal_red_ds = np.array([], dtype=float)
        if sur_lognormal_red is not None:
            try:
                _obs_ln_red_ov, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ln_red_ov, _, _ = normalize_dataset(_obs_ln_red_ov)
                _lognormal_red_ov_parts = []
                for _i in range(_obs_ln_red_ov.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ln_red_ov, _, _ = normalize_dataset(_obs_ln_red_ov[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov_ln_red = lineage_tensors(_obs_n_lin_ln_red_ov[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov_ln_red = lineage_tensors(_obs_n_ln_red_ov[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_ov_ln_red:
                        _ll_ov_ln_red = lognormal_reduced_loglik_per_cell(sur_lognormal_red, _lin_ov_ln_red)
                        _fin_ov_ln_red = _ll_ov_ln_red[np.isfinite(_ll_ov_ln_red)]
                        if _fin_ov_ln_red.size > 0:
                            _lognormal_red_ov_parts.append(_fin_ov_ln_red)
                if _lognormal_red_ov_parts:
                    per_lognormal_red_ds = np.concatenate(_lognormal_red_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_lognormal_red_ds.size > max_cells_per_dataset:
                        _idx_ov_ln_red = rng.choice(per_lognormal_red_ds.size, size=max_cells_per_dataset, replace=False)
                        per_lognormal_red_ds = per_lognormal_red_ds[_idx_ov_ln_red]
            except Exception as _ef:
                print(f"[WARN] LogNormal-Reduced per-cell LL failed for {ds_name}: {_ef}")
                per_lognormal_red_ds = np.array([], dtype=float)

        per_gengamma_ols_ds = np.array([], dtype=float)
        if sur_gengamma_ols is not None:
            try:
                _obs_ov_gg, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_ov_gg, _, _ = normalize_dataset(_obs_ov_gg)
                _gengamma_ols_ov_parts = []
                for _i in range(_obs_ov_gg.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_ov_gg, _, _ = normalize_dataset(_obs_ov_gg[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_ov_gg = lineage_tensors(_obs_n_lin_ov_gg[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_ov_gg = lineage_tensors(_obs_n_ov_gg[_i], device=dev, alpha_cap=float(alpha_cap))
                    if _lin_ov_gg:
                        _ll_ov_gg = gengamma_ols_loglik_per_cell(sur_gengamma_ols, _lin_ov_gg)
                        _fin_ov_gg = _ll_ov_gg[np.isfinite(_ll_ov_gg)]
                        if _fin_ov_gg.size > 0:
                            _gengamma_ols_ov_parts.append(_fin_ov_gg)
                if _gengamma_ols_ov_parts:
                    per_gengamma_ols_ds = np.concatenate(_gengamma_ols_ov_parts)
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_gengamma_ols_ds.size > max_cells_per_dataset:
                        _idx_ov_gg = rng.choice(per_gengamma_ols_ds.size, size=max_cells_per_dataset, replace=False)
                        per_gengamma_ols_ds = per_gengamma_ols_ds[_idx_ov_gg]
            except Exception as _ef_ov_gg:
                print(f"[plot_per_cell_ll_overlay] GengammaOLS error for {ds_name}: {_ef_ov_gg}")
                per_gengamma_ols_ds = np.array([], dtype=float)

        if per_s.size:
            pooled_s.append(per_s)
        if per_a.size:
            pooled_a.append(per_a)
        if per_lfc is not None and per_lfc.size:
            pooled_lfc.append(per_lfc)
        if per_fptd_ds.size:
            pooled_fptd.append(per_fptd_ds)
        if per_gamma_ds.size:
            pooled_gamma.append(per_gamma_ds)
        if per_gaussian_ds.size:
            pooled_gaussian.append(per_gaussian_ds)
        if per_lognormal_ds.size:
            pooled_lognormal.append(per_lognormal_ds)
        if per_lognormal_lasso_C_ds.size:
            pooled_lognormal_lasso_C.append(per_lognormal_lasso_C_ds)
        if per_lognormal_ols_C_ds.size:
            pooled_lognormal_ols_C.append(per_lognormal_ols_C_ds)
        if per_lognormal_red_ds.size:
            pooled_lognormal_red.append(per_lognormal_red_ds)
        if per_gengamma_ols_ds.size:
            pooled_gengamma_ols.append(per_gengamma_ols_ds)

        xlim = _xlim_from_data_union(
            [x for x in [per_s, per_a] + ([per_lfc] if per_lfc is not None else []) + ([per_fptd_ds] if per_fptd_ds.size > 0 else []) + ([per_gamma_ds] if per_gamma_ds.size > 0 else []) + ([per_gaussian_ds] if per_gaussian_ds.size > 0 else []) + ([per_lognormal_ds] if per_lognormal_ds.size > 0 else []) + ([per_lognormal_lasso_C_ds] if per_lognormal_lasso_C_ds.size > 0 else []) + ([per_lognormal_ols_C_ds] if per_lognormal_ols_C_ds.size > 0 else []) + ([per_lognormal_red_ds] if per_lognormal_red_ds.size > 0 else []) + ([per_gengamma_ols_ds] if per_gengamma_ols_ds.size > 0 else []) if x.size > 0],
            q=q_xlim,
        )
        if xlim is not None:
            xlim = (max(xlim[0], -2.5), xlim[1])
        else:
            xlim = (-2.5, 1.0)

        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        _hist_range = tuple(xlim) if xlim is not None else None
        if per_s.size:
            ax_pdf.hist(per_s, bins=bins, density=True, alpha=0.45, label=f"sizer (n={per_s.size})", range=_hist_range)
        if per_a.size:
            ax_pdf.hist(per_a, bins=bins, density=True, alpha=0.45, label=f"adder (n={per_a.size})", range=_hist_range)
        if per_lfc is not None and per_lfc.size:
            ax_pdf.hist(per_lfc, bins=bins, density=True, alpha=0.45, color="tab:green", label=f"lfc (n={per_lfc.size})", range=_hist_range)
        if per_fptd_ds.size:
            ax_pdf.hist(per_fptd_ds, bins=bins, density=True, alpha=0.45, color="tab:red", label=f"fptd (n={per_fptd_ds.size})", range=_hist_range)
        if per_gamma_ds.size:
            ax_pdf.hist(per_gamma_ds, bins=bins, density=True, alpha=0.45, color="tab:orange", label=f"gamma (n={per_gamma_ds.size})", range=_hist_range)
        if per_gaussian_ds.size:
            ax_pdf.hist(per_gaussian_ds, bins=bins, density=True, alpha=0.45, color="tab:brown", label=f"gaussian (n={per_gaussian_ds.size})", range=_hist_range)
        if per_lognormal_ds.size:
            ax_pdf.hist(per_lognormal_ds, bins=bins, density=True, alpha=0.45, color="tab:purple", label=f"lognormal (n={per_lognormal_ds.size})", range=_hist_range)
        if per_lognormal_lasso_C_ds.size:
            ax_pdf.hist(per_lognormal_lasso_C_ds, bins=bins, density=True, alpha=0.45, color="tab:cyan", label=f"lognormal_lasso_C (n={per_lognormal_lasso_C_ds.size})", range=_hist_range)
        if per_lognormal_ols_C_ds.size:
            ax_pdf.hist(per_lognormal_ols_C_ds, bins=bins, density=True, alpha=0.45, color="tab:olive", label=f"lognormal_ols_C (n={per_lognormal_ols_C_ds.size})", range=_hist_range)
        if per_lognormal_red_ds.size:
            ax_pdf.hist(per_lognormal_red_ds, bins=bins, density=True, alpha=0.45, color="teal", label=f"lognormal_reduced (n={per_lognormal_red_ds.size})", range=_hist_range)
        if per_gengamma_ols_ds.size:
            ax_pdf.hist(per_gengamma_ols_ds, bins=bins, density=True, alpha=0.45, color="tab:gray", label=f"gengamma_ols (n={per_gengamma_ols_ds.size})", range=_hist_range)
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
        if per_lfc is not None and per_lfc.size:
            xs, ys = _ecdf(per_lfc)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:green", label="lfc")
        if per_fptd_ds.size:
            xs, ys = _ecdf(per_fptd_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label="fptd")
        if per_gamma_ds.size:
            xs, ys = _ecdf(per_gamma_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:orange", label="gamma")
        if per_gaussian_ds.size:
            xs, ys = _ecdf(per_gaussian_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:brown", label="gaussian")
        if per_lognormal_ds.size:
            xs, ys = _ecdf(per_lognormal_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:purple", label="lognormal")
        if per_lognormal_lasso_C_ds.size:
            xs, ys = _ecdf(per_lognormal_lasso_C_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:cyan", label="lognormal_lasso_C")
        if per_lognormal_ols_C_ds.size:
            xs, ys = _ecdf(per_lognormal_ols_C_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:olive", label="lognormal_ols_C")
        if per_lognormal_red_ds.size:
            xs, ys = _ecdf(per_lognormal_red_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="teal", label="lognormal_reduced")
        if per_gengamma_ols_ds.size:
            xs, ys = _ecdf(per_gengamma_ols_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:gray", label="gengamma_ols")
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
    pooled_lfc = np.concatenate(pooled_lfc) if pooled_lfc else np.array([], dtype=float)
    pooled_fptd_arr = np.concatenate(pooled_fptd) if pooled_fptd else np.array([], dtype=float)
    pooled_gamma_arr = np.concatenate(pooled_gamma) if pooled_gamma else np.array([], dtype=float)
    pooled_gaussian_arr = np.concatenate(pooled_gaussian) if pooled_gaussian else np.array([], dtype=float)
    pooled_lognormal_arr = np.concatenate(pooled_lognormal) if pooled_lognormal else np.array([], dtype=float)
    pooled_lognormal_lasso_C_arr = np.concatenate(pooled_lognormal_lasso_C) if pooled_lognormal_lasso_C else np.array([], dtype=float)
    pooled_lognormal_ols_C_arr = np.concatenate(pooled_lognormal_ols_C) if pooled_lognormal_ols_C else np.array([], dtype=float)
    pooled_lognormal_red_arr = np.concatenate(pooled_lognormal_red) if pooled_lognormal_red else np.array([], dtype=float)
    pooled_gengamma_ols_arr = np.concatenate(pooled_gengamma_ols) if pooled_gengamma_ols else np.array([], dtype=float)
    union = np.concatenate([x for x in [pooled_s, pooled_a, pooled_lfc, pooled_fptd_arr, pooled_gamma_arr, pooled_gaussian_arr, pooled_lognormal_arr, pooled_lognormal_lasso_C_arr, pooled_lognormal_ols_C_arr, pooled_lognormal_red_arr, pooled_gengamma_ols_arr] if x.size > 0]) if (pooled_s.size or pooled_a.size or pooled_lfc.size or pooled_fptd_arr.size or pooled_gamma_arr.size or pooled_gaussian_arr.size or pooled_lognormal_arr.size or pooled_lognormal_lasso_C_arr.size or pooled_lognormal_ols_C_arr.size or pooled_lognormal_red_arr.size or pooled_gengamma_ols_arr.size) else np.array([], dtype=float)

    if union.size:
        xlim = _xlim_from_pooled(union, q=q_xlim)
        if xlim is not None:
            xlim = (max(xlim[0], -2.5), xlim[1])
        else:
            xlim = (-2.5, 1.0)
        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        _hist_range = tuple(xlim) if xlim is not None else None
        ax_pdf.hist(pooled_s, bins=bins, density=True, alpha=0.45, label=f"sizer (n={pooled_s.size})", range=_hist_range)
        ax_pdf.hist(pooled_a, bins=bins, density=True, alpha=0.45, label=f"adder (n={pooled_a.size})", range=_hist_range)
        if pooled_lfc.size:
            ax_pdf.hist(pooled_lfc, bins=bins, density=True, alpha=0.45, color="tab:green", label=f"lfc (n={pooled_lfc.size})", range=_hist_range)
        if pooled_fptd_arr.size:
            ax_pdf.hist(pooled_fptd_arr, bins=bins, density=True, alpha=0.45, color="tab:red", label=f"fptd (n={pooled_fptd_arr.size})", range=_hist_range)
        if pooled_gamma_arr.size:
            ax_pdf.hist(pooled_gamma_arr, bins=bins, density=True, alpha=0.45, color="tab:orange", label=f"gamma (n={pooled_gamma_arr.size})", range=_hist_range)
        if pooled_gaussian_arr.size:
            ax_pdf.hist(pooled_gaussian_arr, bins=bins, density=True, alpha=0.45, color="tab:brown", label=f"gaussian (n={pooled_gaussian_arr.size})", range=_hist_range)
        if pooled_lognormal_arr.size:
            ax_pdf.hist(pooled_lognormal_arr, bins=bins, density=True, alpha=0.45, color="tab:purple", label=f"lognormal (n={pooled_lognormal_arr.size})", range=_hist_range)
        if pooled_lognormal_lasso_C_arr.size:
            ax_pdf.hist(pooled_lognormal_lasso_C_arr, bins=bins, density=True, alpha=0.45, color="tab:cyan", label=f"lognormal_lasso_C (n={pooled_lognormal_lasso_C_arr.size})", range=_hist_range)
        if pooled_lognormal_ols_C_arr.size:
            ax_pdf.hist(pooled_lognormal_ols_C_arr, bins=bins, density=True, alpha=0.45, color="tab:olive", label=f"lognormal_ols_C (n={pooled_lognormal_ols_C_arr.size})", range=_hist_range)
        if pooled_lognormal_red_arr.size:
            ax_pdf.hist(pooled_lognormal_red_arr, bins=bins, density=True, alpha=0.45, color="teal", label=f"lognormal_reduced (n={pooled_lognormal_red_arr.size})", range=_hist_range)
        if pooled_gengamma_ols_arr.size:
            ax_pdf.hist(pooled_gengamma_ols_arr, bins=bins, density=True, alpha=0.45, color="tab:gray", label=f"gengamma_ols (n={pooled_gengamma_ols_arr.size})", range=_hist_range)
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
        if pooled_lfc.size:
            xs, ys = _ecdf(pooled_lfc)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:green", label="lfc")
        if pooled_fptd_arr.size:
            xs, ys = _ecdf(pooled_fptd_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label="fptd")
        if pooled_gamma_arr.size:
            xs, ys = _ecdf(pooled_gamma_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:orange", label="gamma")
        if pooled_gaussian_arr.size:
            xs, ys = _ecdf(pooled_gaussian_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:brown", label="gaussian")
        if pooled_lognormal_arr.size:
            xs, ys = _ecdf(pooled_lognormal_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:purple", label="lognormal")
        if pooled_lognormal_lasso_C_arr.size:
            xs, ys = _ecdf(pooled_lognormal_lasso_C_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:cyan", label="lognormal_lasso_C")
        if pooled_lognormal_ols_C_arr.size:
            xs, ys = _ecdf(pooled_lognormal_ols_C_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:olive", label="lognormal_ols_C")
        if pooled_lognormal_red_arr.size:
            xs, ys = _ecdf(pooled_lognormal_red_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="teal", label="lognormal_reduced")
        if pooled_gengamma_ols_arr.size:
            xs, ys = _ecdf(pooled_gengamma_ols_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:gray", label="gengamma_ols")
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
    outdirName: str = "summary_plots_dataset_level",
    normalize_per_lineage: bool = False,
    model_fptd: str | None = None,
    scaler_fptd: str | None = None,
    model_gamma: str | None = None,
    scaler_gamma: str | None = None,
    model_gaussian: str | None = None,
    scaler_gaussian: str | None = None,
    model_lognormal: str | None = None,
    scaler_lognormal: str | None = None,
    sur_lasso_ln: "SurrogateLassoLogNormal | None" = None,
    sur_ols_ln: "SurrogateLassoLogNormal | None" = None,
    sur_lognormal_red: "SurrogateLogNormal | None" = None,
    sur_gengamma_ols: "SurrogateGengammaOLS | None" = None,
) -> str:
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), outdirName)
    os.makedirs(save_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must match --datasets length")

    path_by_name = {n: p for n, p in zip(names, datasets)}

    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    sur_fptd = None
    if model_fptd is not None and scaler_fptd is not None and os.path.exists(model_fptd) and os.path.exists(scaler_fptd):
        try:
            sur_fptd = SurrogateGengamma(model_fptd, scaler_fptd, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_ratio] Could not load FPTD model: {_e}")
            sur_fptd = None
    sur_gamma = None
    if model_gamma is not None and scaler_gamma is not None and os.path.exists(model_gamma) and os.path.exists(scaler_gamma):
        try:
            sur_gamma = SurrogateGamma(model_gamma, scaler_gamma, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_ratio] Could not load Gamma model: {_e}")
            sur_gamma = None
    sur_gaussian = None
    if model_gaussian is not None and scaler_gaussian is not None and os.path.exists(model_gaussian) and os.path.exists(scaler_gaussian):
        try:
            sur_gaussian = SurrogateGaussian(model_gaussian, scaler_gaussian, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_ratio] Could not load Gaussian model: {_e}")
            sur_gaussian = None
    sur_lognormal = None
    if model_lognormal is not None and scaler_lognormal is not None and os.path.exists(model_lognormal) and os.path.exists(scaler_lognormal):
        try:
            sur_lognormal = SurrogateLogNormal(model_lognormal, scaler_lognormal, device=device)
        except Exception as _e:
            print(f"[plot_per_cell_ll_ratio] Could not load LogNormal model: {_e}")
            sur_lognormal = None

    rng = np.random.default_rng(0)
    pooled_ratios = []

    def _safe_name(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))

    dev = torch.device(device)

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
            normalize_per_lineage=normalize_per_lineage,
        )

        if ratios.size:
            pooled_ratios.append(ratios)

        # Optional: fptd - sizer ratios
        fptd_sizer_ratios = np.array([], dtype=float)
        fptd_adder_ratios = np.array([], dtype=float)
        if sur_fptd is not None:
            try:
                _obs_rr, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr, _, _ = normalize_dataset(_obs_rr)
                _per_s_rr_parts = []
                _per_a_rr_parts = []
                _per_fptd_rr_parts = []
                for _i in range(_obs_rr.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr, _, _ = normalize_dataset(_obs_rr[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr = lineage_tensors(_obs_n_lin_rr[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr = lineage_tensors(_obs_n_rr[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr:
                        continue
                    _cs_rr = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr = per_cell_contribs_for_lineage(
                        "adder", _lin_rr, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_fptd_rr = fptd_loglik_per_cell(sur_fptd, _lin_rr)
                    _m_rr = min(len(_cs_rr), len(_ca_rr), len(_ll_fptd_rr))
                    if _m_rr > 0:
                        _per_s_rr_parts.append(_cs_rr[:_m_rr])
                        _per_a_rr_parts.append(_ca_rr[:_m_rr])
                        _per_fptd_rr_parts.append(_ll_fptd_rr[:_m_rr])
                if _per_s_rr_parts:
                    _ps_rr = np.concatenate(_per_s_rr_parts)
                    _pa_rr = np.concatenate(_per_a_rr_parts)
                    _pf_rr = np.concatenate(_per_fptd_rr_parts)
                    _valid_rr = np.isfinite(_pf_rr) & np.isfinite(_ps_rr) & np.isfinite(_pa_rr)
                    fptd_sizer_ratios = _pf_rr[_valid_rr] - _ps_rr[_valid_rr]
                    fptd_adder_ratios = _pf_rr[_valid_rr] - _pa_rr[_valid_rr]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if fptd_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr = rng.choice(fptd_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            fptd_sizer_ratios = fptd_sizer_ratios[_idx_rr]
                            fptd_adder_ratios = fptd_adder_ratios[_idx_rr]
            except Exception:
                pass

        gamma_sizer_ratios = np.array([], dtype=float)
        gamma_adder_ratios = np.array([], dtype=float)
        if sur_gamma is not None:
            try:
                _obs_rr_gm, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr_gm, _, _ = normalize_dataset(_obs_rr_gm)
                _per_s_rr_gm_parts = []
                _per_a_rr_gm_parts = []
                _per_gm_rr_parts = []
                for _i in range(_obs_rr_gm.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr_gm, _, _ = normalize_dataset(_obs_rr_gm[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr_gm = lineage_tensors(_obs_n_lin_rr_gm[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr_gm = lineage_tensors(_obs_n_rr_gm[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr_gm:
                        continue
                    _cs_rr_gm = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr_gm, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr_gm = per_cell_contribs_for_lineage(
                        "adder", _lin_rr_gm, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_gm_rr = gamma_loglik_per_cell(sur_gamma, _lin_rr_gm)
                    _m_rr_gm = min(len(_cs_rr_gm), len(_ca_rr_gm), len(_ll_gm_rr))
                    if _m_rr_gm > 0:
                        _per_s_rr_gm_parts.append(_cs_rr_gm[:_m_rr_gm])
                        _per_a_rr_gm_parts.append(_ca_rr_gm[:_m_rr_gm])
                        _per_gm_rr_parts.append(_ll_gm_rr[:_m_rr_gm])
                if _per_s_rr_gm_parts:
                    _ps_rr_gm = np.concatenate(_per_s_rr_gm_parts)
                    _pa_rr_gm = np.concatenate(_per_a_rr_gm_parts)
                    _pgm_rr = np.concatenate(_per_gm_rr_parts)
                    _valid_rr_gm = np.isfinite(_pgm_rr) & np.isfinite(_ps_rr_gm) & np.isfinite(_pa_rr_gm)
                    gamma_sizer_ratios = _pgm_rr[_valid_rr_gm] - _ps_rr_gm[_valid_rr_gm]
                    gamma_adder_ratios = _pgm_rr[_valid_rr_gm] - _pa_rr_gm[_valid_rr_gm]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if gamma_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr_gm = rng.choice(gamma_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            gamma_sizer_ratios = gamma_sizer_ratios[_idx_rr_gm]
                            gamma_adder_ratios = gamma_adder_ratios[_idx_rr_gm]
            except Exception:
                pass

        gaussian_sizer_ratios = np.array([], dtype=float)
        gaussian_adder_ratios = np.array([], dtype=float)
        if sur_gaussian is not None:
            try:
                _obs_rr_gs, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr_gs, _, _ = normalize_dataset(_obs_rr_gs)
                _per_s_rr_gs_parts = []
                _per_a_rr_gs_parts = []
                _per_gs_rr_parts = []
                for _i in range(_obs_rr_gs.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr_gs, _, _ = normalize_dataset(_obs_rr_gs[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr_gs = lineage_tensors(_obs_n_lin_rr_gs[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr_gs = lineage_tensors(_obs_n_rr_gs[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr_gs:
                        continue
                    _cs_rr_gs = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr_gs, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr_gs = per_cell_contribs_for_lineage(
                        "adder", _lin_rr_gs, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_gs_rr = gaussian_loglik_per_cell(sur_gaussian, _lin_rr_gs)
                    _m_rr_gs = min(len(_cs_rr_gs), len(_ca_rr_gs), len(_ll_gs_rr))
                    if _m_rr_gs > 0:
                        _per_s_rr_gs_parts.append(_cs_rr_gs[:_m_rr_gs])
                        _per_a_rr_gs_parts.append(_ca_rr_gs[:_m_rr_gs])
                        _per_gs_rr_parts.append(_ll_gs_rr[:_m_rr_gs])
                if _per_s_rr_gs_parts:
                    _ps_rr_gs = np.concatenate(_per_s_rr_gs_parts)
                    _pa_rr_gs = np.concatenate(_per_a_rr_gs_parts)
                    _pgs_rr = np.concatenate(_per_gs_rr_parts)
                    _valid_rr_gs = np.isfinite(_pgs_rr) & np.isfinite(_ps_rr_gs) & np.isfinite(_pa_rr_gs)
                    gaussian_sizer_ratios = _pgs_rr[_valid_rr_gs] - _ps_rr_gs[_valid_rr_gs]
                    gaussian_adder_ratios = _pgs_rr[_valid_rr_gs] - _pa_rr_gs[_valid_rr_gs]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if gaussian_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr_gs = rng.choice(gaussian_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            gaussian_sizer_ratios = gaussian_sizer_ratios[_idx_rr_gs]
                            gaussian_adder_ratios = gaussian_adder_ratios[_idx_rr_gs]
            except Exception:
                pass

        lognormal_sizer_ratios = np.array([], dtype=float)
        lognormal_adder_ratios = np.array([], dtype=float)
        if sur_lognormal is not None:
            try:
                _obs_rr_ln, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr_ln, _, _ = normalize_dataset(_obs_rr_ln)
                _per_s_rr_ln_parts = []
                _per_a_rr_ln_parts = []
                _per_ln_rr_parts = []
                for _i in range(_obs_rr_ln.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr_ln, _, _ = normalize_dataset(_obs_rr_ln[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr_ln = lineage_tensors(_obs_n_lin_rr_ln[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr_ln = lineage_tensors(_obs_n_rr_ln[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr_ln:
                        continue
                    _cs_rr_ln = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr_ln, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr_ln = per_cell_contribs_for_lineage(
                        "adder", _lin_rr_ln, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_ln_rr = lognormal_loglik_per_cell(sur_lognormal, _lin_rr_ln)
                    _m_rr_ln = min(len(_cs_rr_ln), len(_ca_rr_ln), len(_ll_ln_rr))
                    if _m_rr_ln > 0:
                        _per_s_rr_ln_parts.append(_cs_rr_ln[:_m_rr_ln])
                        _per_a_rr_ln_parts.append(_ca_rr_ln[:_m_rr_ln])
                        _per_ln_rr_parts.append(_ll_ln_rr[:_m_rr_ln])
                if _per_s_rr_ln_parts:
                    _ps_rr_ln = np.concatenate(_per_s_rr_ln_parts)
                    _pa_rr_ln = np.concatenate(_per_a_rr_ln_parts)
                    _pln_rr = np.concatenate(_per_ln_rr_parts)
                    _valid_rr_ln = np.isfinite(_pln_rr) & np.isfinite(_ps_rr_ln) & np.isfinite(_pa_rr_ln)
                    lognormal_sizer_ratios = _pln_rr[_valid_rr_ln] - _ps_rr_ln[_valid_rr_ln]
                    lognormal_adder_ratios = _pln_rr[_valid_rr_ln] - _pa_rr_ln[_valid_rr_ln]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if lognormal_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr_ln = rng.choice(lognormal_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            lognormal_sizer_ratios = lognormal_sizer_ratios[_idx_rr_ln]
                            lognormal_adder_ratios = lognormal_adder_ratios[_idx_rr_ln]
            except Exception:
                pass

        lognormal_lasso_C_sizer_ratios = np.array([], dtype=float)
        lognormal_lasso_C_adder_ratios = np.array([], dtype=float)
        if sur_lasso_ln is not None:
            try:
                _obs_rr_ln_lc, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr_ln_lc, _, _ = normalize_dataset(_obs_rr_ln_lc)
                _per_s_rr_ln_lc_parts = []
                _per_a_rr_ln_lc_parts = []
                _per_ln_lc_rr_parts = []
                for _i in range(_obs_rr_ln_lc.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr_ln_lc, _, _ = normalize_dataset(_obs_rr_ln_lc[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr_ln_lc = lineage_tensors(_obs_n_lin_rr_ln_lc[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr_ln_lc = lineage_tensors(_obs_n_rr_ln_lc[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr_ln_lc:
                        continue
                    _cs_rr_ln_lc = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr_ln_lc, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr_ln_lc = per_cell_contribs_for_lineage(
                        "adder", _lin_rr_ln_lc, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_ln_lc_rr = lognormal_lasso_C_loglik_per_cell(sur_lasso_ln, _lin_rr_ln_lc)
                    _m_rr_ln_lc = min(len(_cs_rr_ln_lc), len(_ca_rr_ln_lc), len(_ll_ln_lc_rr))
                    if _m_rr_ln_lc > 0:
                        _per_s_rr_ln_lc_parts.append(_cs_rr_ln_lc[:_m_rr_ln_lc])
                        _per_a_rr_ln_lc_parts.append(_ca_rr_ln_lc[:_m_rr_ln_lc])
                        _per_ln_lc_rr_parts.append(_ll_ln_lc_rr[:_m_rr_ln_lc])
                if _per_s_rr_ln_lc_parts:
                    _ps_rr_ln_lc = np.concatenate(_per_s_rr_ln_lc_parts)
                    _pa_rr_ln_lc = np.concatenate(_per_a_rr_ln_lc_parts)
                    _pln_lc_rr = np.concatenate(_per_ln_lc_rr_parts)
                    _valid_rr_ln_lc = np.isfinite(_pln_lc_rr) & np.isfinite(_ps_rr_ln_lc) & np.isfinite(_pa_rr_ln_lc)
                    lognormal_lasso_C_sizer_ratios = _pln_lc_rr[_valid_rr_ln_lc] - _ps_rr_ln_lc[_valid_rr_ln_lc]
                    lognormal_lasso_C_adder_ratios = _pln_lc_rr[_valid_rr_ln_lc] - _pa_rr_ln_lc[_valid_rr_ln_lc]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if lognormal_lasso_C_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr_ln_lc = rng.choice(lognormal_lasso_C_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            lognormal_lasso_C_sizer_ratios = lognormal_lasso_C_sizer_ratios[_idx_rr_ln_lc]
                            lognormal_lasso_C_adder_ratios = lognormal_lasso_C_adder_ratios[_idx_rr_ln_lc]
            except Exception:
                pass

        lognormal_ols_C_sizer_ratios = np.array([], dtype=float)
        lognormal_ols_C_adder_ratios = np.array([], dtype=float)
        if sur_ols_ln is not None:
            try:
                _obs_rr_ols_c, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr_ols_c, _, _ = normalize_dataset(_obs_rr_ols_c)
                _per_s_rr_ols_c_parts = []
                _per_a_rr_ols_c_parts = []
                _per_ols_c_rr_parts = []
                for _i in range(_obs_rr_ols_c.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr_ols_c, _, _ = normalize_dataset(_obs_rr_ols_c[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr_ols_c = lineage_tensors(_obs_n_lin_rr_ols_c[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr_ols_c = lineage_tensors(_obs_n_rr_ols_c[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr_ols_c:
                        continue
                    _cs_rr_ols_c = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr_ols_c, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr_ols_c = per_cell_contribs_for_lineage(
                        "adder", _lin_rr_ols_c, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_ols_c_rr = lognormal_lasso_C_loglik_per_cell(sur_ols_ln, _lin_rr_ols_c)
                    _m_rr_ols_c = min(len(_cs_rr_ols_c), len(_ca_rr_ols_c), len(_ll_ols_c_rr))
                    if _m_rr_ols_c > 0:
                        _per_s_rr_ols_c_parts.append(_cs_rr_ols_c[:_m_rr_ols_c])
                        _per_a_rr_ols_c_parts.append(_ca_rr_ols_c[:_m_rr_ols_c])
                        _per_ols_c_rr_parts.append(_ll_ols_c_rr[:_m_rr_ols_c])
                if _per_s_rr_ols_c_parts:
                    _ps_rr_ols_c = np.concatenate(_per_s_rr_ols_c_parts)
                    _pa_rr_ols_c = np.concatenate(_per_a_rr_ols_c_parts)
                    _pols_c_rr = np.concatenate(_per_ols_c_rr_parts)
                    _valid_rr_ols_c = np.isfinite(_pols_c_rr) & np.isfinite(_ps_rr_ols_c) & np.isfinite(_pa_rr_ols_c)
                    lognormal_ols_C_sizer_ratios = _pols_c_rr[_valid_rr_ols_c] - _ps_rr_ols_c[_valid_rr_ols_c]
                    lognormal_ols_C_adder_ratios = _pols_c_rr[_valid_rr_ols_c] - _pa_rr_ols_c[_valid_rr_ols_c]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if lognormal_ols_C_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr_ols_c = rng.choice(lognormal_ols_C_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            lognormal_ols_C_sizer_ratios = lognormal_ols_C_sizer_ratios[_idx_rr_ols_c]
                            lognormal_ols_C_adder_ratios = lognormal_ols_C_adder_ratios[_idx_rr_ols_c]
            except Exception:
                pass

        lognormal_reduced_sizer_ratios = np.array([], dtype=float)
        lognormal_reduced_adder_ratios = np.array([], dtype=float)
        if sur_lognormal_red is not None:
            try:
                _obs_rr_ln_red, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr_ln_red, _, _ = normalize_dataset(_obs_rr_ln_red)
                _per_s_rr_ln_red_parts = []
                _per_a_rr_ln_red_parts = []
                _per_ln_red_rr_parts = []
                for _i in range(_obs_rr_ln_red.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr_ln_red, _, _ = normalize_dataset(_obs_rr_ln_red[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr_ln_red = lineage_tensors(_obs_n_lin_rr_ln_red[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr_ln_red = lineage_tensors(_obs_n_rr_ln_red[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr_ln_red:
                        continue
                    _cs_rr_ln_red = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr_ln_red, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr_ln_red = per_cell_contribs_for_lineage(
                        "adder", _lin_rr_ln_red, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_ln_red_rr = lognormal_reduced_loglik_per_cell(sur_lognormal_red, _lin_rr_ln_red)
                    _m_rr_ln_red = min(len(_cs_rr_ln_red), len(_ca_rr_ln_red), len(_ll_ln_red_rr))
                    if _m_rr_ln_red > 0:
                        _per_s_rr_ln_red_parts.append(_cs_rr_ln_red[:_m_rr_ln_red])
                        _per_a_rr_ln_red_parts.append(_ca_rr_ln_red[:_m_rr_ln_red])
                        _per_ln_red_rr_parts.append(_ll_ln_red_rr[:_m_rr_ln_red])
                if _per_s_rr_ln_red_parts:
                    _ps_rr_ln_red = np.concatenate(_per_s_rr_ln_red_parts)
                    _pa_rr_ln_red = np.concatenate(_per_a_rr_ln_red_parts)
                    _pln_red_rr = np.concatenate(_per_ln_red_rr_parts)
                    _valid_rr_ln_red = np.isfinite(_pln_red_rr) & np.isfinite(_ps_rr_ln_red) & np.isfinite(_pa_rr_ln_red)
                    lognormal_reduced_sizer_ratios = _pln_red_rr[_valid_rr_ln_red] - _ps_rr_ln_red[_valid_rr_ln_red]
                    lognormal_reduced_adder_ratios = _pln_red_rr[_valid_rr_ln_red] - _pa_rr_ln_red[_valid_rr_ln_red]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if lognormal_reduced_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr_ln_red = rng.choice(lognormal_reduced_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            lognormal_reduced_sizer_ratios = lognormal_reduced_sizer_ratios[_idx_rr_ln_red]
                            lognormal_reduced_adder_ratios = lognormal_reduced_adder_ratios[_idx_rr_ln_red]
            except Exception:
                pass

        gengamma_ols_sizer_ratios = np.array([], dtype=float)
        gengamma_ols_adder_ratios = np.array([], dtype=float)
        if sur_gengamma_ols is not None:
            try:
                _obs_rr_gg, _, _ = load_observations_and_gt(ds_path)
                if not normalize_per_lineage:
                    _obs_n_rr_gg, _, _ = normalize_dataset(_obs_rr_gg)
                _per_s_rr_gg_parts = []
                _per_a_rr_gg_parts = []
                _per_gg_rr_parts = []
                for _i in range(_obs_rr_gg.shape[0]):
                    if normalize_per_lineage:
                        try:
                            _obs_n_lin_rr_gg, _, _ = normalize_dataset(_obs_rr_gg[_i : _i + 1])
                        except ValueError:
                            continue
                        _lin_rr_gg = lineage_tensors(_obs_n_lin_rr_gg[0], device=dev, alpha_cap=float(alpha_cap))
                    else:
                        _lin_rr_gg = lineage_tensors(_obs_n_rr_gg[_i], device=dev, alpha_cap=float(alpha_cap))
                    if not _lin_rr_gg:
                        continue
                    _cs_rr_gg = per_cell_contribs_for_lineage(
                        "sizer", _lin_rr_gg, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial
                    )
                    _ca_rr_gg = per_cell_contribs_for_lineage(
                        "adder", _lin_rr_gg, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial
                    )
                    _ll_gg_rr = gengamma_ols_loglik_per_cell(sur_gengamma_ols, _lin_rr_gg)
                    _m_rr_gg = min(len(_cs_rr_gg), len(_ca_rr_gg), len(_ll_gg_rr))
                    if _m_rr_gg > 0:
                        _per_s_rr_gg_parts.append(_cs_rr_gg[:_m_rr_gg])
                        _per_a_rr_gg_parts.append(_ca_rr_gg[:_m_rr_gg])
                        _per_gg_rr_parts.append(_ll_gg_rr[:_m_rr_gg])
                if _per_gg_rr_parts:
                    _ps_rr_gg = np.concatenate(_per_s_rr_gg_parts)
                    _pa_rr_gg = np.concatenate(_per_a_rr_gg_parts)
                    _pgg_rr = np.concatenate(_per_gg_rr_parts)
                    _valid_rr_gg = np.isfinite(_pgg_rr) & np.isfinite(_ps_rr_gg) & np.isfinite(_pa_rr_gg)
                    gengamma_ols_sizer_ratios = _pgg_rr[_valid_rr_gg] - _ps_rr_gg[_valid_rr_gg]
                    gengamma_ols_adder_ratios = _pgg_rr[_valid_rr_gg] - _pa_rr_gg[_valid_rr_gg]
                    if max_cells_per_dataset is not None and max_cells_per_dataset > 0:
                        if gengamma_ols_sizer_ratios.size > max_cells_per_dataset:
                            _idx_rr_gg = rng.choice(gengamma_ols_sizer_ratios.size, size=max_cells_per_dataset, replace=False)
                            gengamma_ols_sizer_ratios = gengamma_ols_sizer_ratios[_idx_rr_gg]
                            gengamma_ols_adder_ratios = gengamma_ols_adder_ratios[_idx_rr_gg]
            except Exception:
                pass

        xlim = _xlim_from_pooled(ratios, q=q_xlim) if ratios.size else None

        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), squeeze=False)

        ax_pdf, ax_cdf = axes[0, 0], axes[0, 1]
        if ratios.size:
            ax_pdf.hist(ratios, bins=bins, density=True, alpha=0.75, label="sizer − adder")
        if fptd_sizer_ratios.size:
            ax_pdf.hist(fptd_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:red", label="fptd − sizer")
        if fptd_adder_ratios.size:
            ax_pdf.hist(fptd_adder_ratios, bins=bins, density=True, alpha=0.55, color="tab:purple", label="fptd − adder")
        if gamma_sizer_ratios.size:
            ax_pdf.hist(gamma_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:orange", label="gamma − sizer")
        if gamma_adder_ratios.size:
            ax_pdf.hist(gamma_adder_ratios, bins=bins, density=True, alpha=0.55, color="tab:pink", label="gamma − adder")
        if gaussian_sizer_ratios.size:
            ax_pdf.hist(gaussian_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:brown", label="gaussian − sizer")
        if gaussian_adder_ratios.size:
            ax_pdf.hist(gaussian_adder_ratios, bins=bins, density=True, alpha=0.55, color="tab:gray", label="gaussian − adder")
        if lognormal_sizer_ratios.size:
            ax_pdf.hist(lognormal_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:purple", label="lognormal − sizer")
        if lognormal_adder_ratios.size:
            ax_pdf.hist(lognormal_adder_ratios, bins=bins, density=True, alpha=0.55, color="tab:cyan", label="lognormal − adder")
        if lognormal_lasso_C_sizer_ratios.size:
            ax_pdf.hist(lognormal_lasso_C_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:cyan", label="lognormal_lasso_C − sizer")
        if lognormal_lasso_C_adder_ratios.size:
            ax_pdf.hist(lognormal_lasso_C_adder_ratios, bins=bins, density=True, alpha=0.55, color="darkturquoise", label="lognormal_lasso_C − adder")
        if lognormal_ols_C_sizer_ratios.size:
            ax_pdf.hist(lognormal_ols_C_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:olive", label="lognormal_ols_C − sizer")
        if lognormal_ols_C_adder_ratios.size:
            ax_pdf.hist(lognormal_ols_C_adder_ratios, bins=bins, density=True, alpha=0.55, color="darkkhaki", label="lognormal_ols_C − adder")
        if lognormal_reduced_sizer_ratios.size:
            ax_pdf.hist(lognormal_reduced_sizer_ratios, bins=bins, density=True, alpha=0.55, color="teal", label="lognormal_reduced − sizer")
        if lognormal_reduced_adder_ratios.size:
            ax_pdf.hist(lognormal_reduced_adder_ratios, bins=bins, density=True, alpha=0.55, color="lightseagreen", label="lognormal_reduced − adder")
        if gengamma_ols_sizer_ratios.size:
            ax_pdf.hist(gengamma_ols_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:gray", label="gengamma_ols − sizer")
        if gengamma_ols_adder_ratios.size:
            ax_pdf.hist(gengamma_ols_adder_ratios, bins=bins, density=True, alpha=0.55, color="silver", label="gengamma_ols − adder")
        ax_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_pdf.set_title("Per-cell LL ratio PDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_pdf.set_xlabel("Δ per-cycle log-likelihood contribution")
        ax_pdf.set_ylabel("density")
        ax_pdf.legend(frameon=False)
        ax_pdf.grid(alpha=0.25, linestyle="--")

        if ratios.size:
            xs, ys = _ecdf(ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="sizer − adder")
        if fptd_sizer_ratios.size:
            xs, ys = _ecdf(fptd_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label="fptd − sizer")
        if fptd_adder_ratios.size:
            xs, ys = _ecdf(fptd_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:purple", label="fptd − adder")
        if gamma_sizer_ratios.size:
            xs, ys = _ecdf(gamma_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:orange", label="gamma − sizer")
        if gamma_adder_ratios.size:
            xs, ys = _ecdf(gamma_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:pink", label="gamma − adder")
        if gaussian_sizer_ratios.size:
            xs, ys = _ecdf(gaussian_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:brown", label="gaussian − sizer")
        if gaussian_adder_ratios.size:
            xs, ys = _ecdf(gaussian_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:gray", label="gaussian − adder")
        if lognormal_sizer_ratios.size:
            xs, ys = _ecdf(lognormal_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:purple", label="lognormal − sizer")
        if lognormal_adder_ratios.size:
            xs, ys = _ecdf(lognormal_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:cyan", label="lognormal − adder")
        if lognormal_lasso_C_sizer_ratios.size:
            xs, ys = _ecdf(lognormal_lasso_C_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:cyan", label="lognormal_lasso_C − sizer")
        if lognormal_lasso_C_adder_ratios.size:
            xs, ys = _ecdf(lognormal_lasso_C_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="darkturquoise", label="lognormal_lasso_C − adder")
        if lognormal_ols_C_sizer_ratios.size:
            xs, ys = _ecdf(lognormal_ols_C_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:olive", label="lognormal_ols_C − sizer")
        if lognormal_ols_C_adder_ratios.size:
            xs, ys = _ecdf(lognormal_ols_C_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="darkkhaki", label="lognormal_ols_C − adder")
        if lognormal_reduced_sizer_ratios.size:
            xs, ys = _ecdf(lognormal_reduced_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="teal", label="lognormal_reduced − sizer")
        if lognormal_reduced_adder_ratios.size:
            xs, ys = _ecdf(lognormal_reduced_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="lightseagreen", label="lognormal_reduced − adder")
        if gengamma_ols_sizer_ratios.size:
            xs, ys = _ecdf(gengamma_ols_sizer_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:gray", label="gengamma_ols − sizer")
        if gengamma_ols_adder_ratios.size:
            xs, ys = _ecdf(gengamma_ols_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="silver", label="gengamma_ols − adder")
        ax_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.65)
        ax_cdf.set_title("Per-cell LL ratio CDF: sizer(θ̂_s) − adder(θ̂_a)")
        ax_cdf.set_xlabel("Δ per-cycle log-likelihood contribution")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.set_ylim(-0.02, 1.02)
        ax_cdf.legend(frameon=False)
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
    outdirName: str = "summary_plots_dataset_level",
    normalize_per_lineage: bool = False,
    model_gamma: str | None = None,
    scaler_gamma: str | None = None,
    model_gaussian: str | None = None,
    scaler_gaussian: str | None = None,
) -> str:
    """
    (8) Pooled per-cell ratio plot with per-dataset curves + pooled union curve.
    Saves to:
      - POOLED/per_cell_ll_ratio_pdf_cdf_POOLED_with_dataset_curves.png
    """
    df = pd.read_csv(results_csv_path)

    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), outdirName)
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
            normalize_per_lineage=normalize_per_lineage,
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
    outdirName: str = "summary_plots_dataset_level",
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
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), outdirName)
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

    def _plot_lfc():
        beta_c = "beta_hat_lfc"
        sig2_c = "sigma2_zeta_hat_lfc"
        out = os.path.join(pooled_dir, "theta_u_scatter_pairs_lfc.png")

        s = df.copy()
        for c in [beta_c, sig2_c]:
            if c not in s.columns:
                return
            s[c] = pd.to_numeric(s[c], errors="coerce")
        s = s[np.isfinite(s[beta_c]) & np.isfinite(s[sig2_c]) & (s[sig2_c] > 0)]
        if len(s) == 0:
            return

        beta = s[beta_c].to_numpy(dtype=float)
        sig2 = s[sig2_c].to_numpy(dtype=float)

        colors = [ds_to_color[name] for name in s["dataset"].astype(str).to_list()]

        fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.1))
        ax.scatter(beta, sig2, s=48, alpha=0.75, linewidths=0, c=colors)
        ax.set_xlabel("beta_hat_lfc")
        ax.set_ylabel("sigma2_zeta_hat_lfc")
        ax.set_title("lfc: (beta, sigma2_zeta)")
        ax.grid(alpha=0.25, linestyle="--")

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

        fig.suptitle("Dataset-level θu scatter pairs — lfc", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 0.84, 0.92])
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        plt.close(fig)

    # Make all plots (each with dataset-name legend)
    _plot_one("sizer")
    _plot_one("adder")
    _plot_lfc()

    return save_dir

def plot_gt_vs_hat_theta_u_dataset_level_if_identical_gt(
    results_csv_path: str,
    datasets: list[str],
    names: list[str] | None = None,
    save_dir: str | None = None,
    dpi: int = 160,
    tol_abs: float = 1e-12,
    tol_rel: float = 1e-6,
    log_tau: bool = False,
    show: bool = False,
    outdirName: str = "summary_plots_dataset_level",
) -> str:
    """
    Dataset-level GT-vs-MLE scatter plots (dimensionless), ONLY for datasets where
    perLineage GT θu values are identical across the dataset (within tolerance).

    - Reads dataset-level MLE outputs from results_csv_path (one row per dataset).
    - For each dataset, loads gt_theta_u_list from the dataset file (.pt/.pkl) and checks:
        mu_u, tau_u, sigma_u are constant across lineages (within tol_abs/tol_rel).
      If not constant, that dataset is skipped.
    - Converts GT to dimensionless using U0 and T0 stored in the CSV row:
        mu_dim = mu / U0, sigma_dim = sigma / U0, tau_dim = tau / T0.
    - Compares against MLE estimates (already dimensionless because fit was done on normalized data).
    - Produces two figures (if applicable):
        POOLED/gt_vs_hat_theta_u_sizer_dataset_level.png   (datasets whose truth == 'sizer')
        POOLED/gt_vs_hat_theta_u_adder_dataset_level.png   (datasets whose truth == 'adder')
        POOLED/gt_vs_hat_lfc_dataset_level.png             (datasets whose truth == 'lfc')

    Legend:
      - Legend entries are dataset names (colors fixed per dataset).
      - One dot per dataset (since results CSV is per dataset).

    Notes:
      - Requires: results CSV columns 'dataset', 'truth', 'U0', 'T0',
        and MLE columns mu_hat_sizer/tau_hat_sizer/sigma_hat_sizer and likewise for adder. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        For LFC datasets, requires beta_hat_lfc and sigma2_zeta_hat_lfc columns.
      - Uses the MLE under the TRUE hypothesis (same “manner” as ml_estimation.py). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    """
    import os
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines

    df = pd.read_csv(results_csv_path).copy()
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), outdirName)
    os.makedirs(save_dir, exist_ok=True)
    pooled_dir = os.path.join(save_dir, "POOLED")
    os.makedirs(pooled_dir, exist_ok=True)

    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must have same length as --datasets")

    # Map displayed dataset names -> actual dataset paths
    path_by_name = {n: p for n, p in zip(names, datasets)}

    # Defensive: ensure dataset column is string
    if "dataset" not in df.columns:
        raise ValueError("Results CSV must contain a 'dataset' column.")
    df["dataset"] = df["dataset"].astype(str)

    # Required columns
    required_cols = {
        "dataset", "truth", "U0", "T0",
        "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
        "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Results CSV missing required columns: {sorted(missing)}")

    # One row per dataset (if duplicates exist, keep first)
    df = df.drop_duplicates(subset=["dataset"], keep="first")

    # Color mapping for legend: per dataset name
    dataset_names = sorted([d for d in df["dataset"].unique().tolist() if d in path_by_name])
    n_ds = len(dataset_names)
    cmap = plt.get_cmap("tab10" if n_ds <= 10 else "tab20")
    ds_to_color = {name: cmap(i % cmap.N) for i, name in enumerate(dataset_names)}

    # Legend handles (dataset names)
    legend_handles = [
        mlines.Line2D([], [], linestyle="None", marker="o", markersize=7,
                      color=ds_to_color[name], label=name)
        for name in dataset_names
    ]
    # legend columns for readability
    if n_ds <= 10:
        legend_ncol = 1
    elif n_ds <= 20:
        legend_ncol = 2
    else:
        legend_ncol = 3

    def _allclose_constant(arr: np.ndarray) -> bool:
        """Check whether all finite entries are identical within abs/rel tolerance."""
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return False
        # use median as reference
        ref = float(np.median(arr))
        spread = float(np.max(arr) - np.min(arr))
        thresh = tol_abs + tol_rel * max(1.0, abs(ref))
        return spread <= thresh

    def _extract_gt_if_constant(gt_list) -> tuple[float, float, float] | None:
        """
        Return (mu_u, tau_u, sigma_u) if each is constant across lineages.
        Otherwise return None.
        """
        if gt_list is None or len(gt_list) == 0:
            return None

        mu = []
        tau = []
        sig = []
        for entry in gt_list:
            if not isinstance(entry, dict):
                continue
            mu.append(float(entry.get("mu_u", np.nan)))
            tau.append(float(entry.get("tau_u", np.nan)))
            sig.append(float(entry.get("sigma_u", np.nan)))

        mu = np.asarray(mu, dtype=float)
        tau = np.asarray(tau, dtype=float)
        sig = np.asarray(sig, dtype=float)

        if not (_allclose_constant(mu) and _allclose_constant(tau) and _allclose_constant(sig)):
            return None

        # robust representative (median)
        return float(np.nanmedian(mu)), float(np.nanmedian(tau)), float(np.nanmedian(sig))

    # Collect points separately by truth label (same “manner” as lineage script: use MLE under true hyp). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    data = {
        "sizer": {"ds": [], "gt_mu": [], "gt_tau": [], "gt_sig": [], "hat_mu": [], "hat_tau": [], "hat_sig": []},
        "adder": {"ds": [], "gt_mu": [], "gt_tau": [], "gt_sig": [], "hat_mu": [], "hat_tau": [], "hat_sig": []},
    }
    lfc_data = {"ds": [], "gt_beta": [], "gt_sigma2_zeta": [], "hat_beta": [], "hat_sigma2_zeta": []}

    for _, row in df.iterrows():
        ds_name = str(row["dataset"])
        truth = str(row["truth"]).lower().strip()
        if truth not in ("sizer", "adder", "lfc"):
            continue
        if ds_name not in path_by_name:
            continue

        ds_path = path_by_name[ds_name]

        if truth == "lfc":
            # Load GT list and extract beta / sigma2_zeta
            _, gt_list_lfc, _ = load_observations_and_gt(ds_path)
            if gt_list_lfc is None or len(gt_list_lfc) == 0:
                continue
            betas, sigma2s = [], []
            for entry in gt_list_lfc:
                if isinstance(entry, dict):
                    betas.append(float(entry.get("beta", np.nan)))
                    sigma2s.append(float(entry.get("sigma2_zeta", np.nan)))
            betas = np.asarray(betas, dtype=float)
            sigma2s = np.asarray(sigma2s, dtype=float)
            if np.all(~np.isfinite(betas)) or np.all(~np.isfinite(sigma2s)):
                continue
            gt_beta = float(np.nanmedian(betas))
            gt_sigma2 = float(np.nanmedian(sigma2s))
            if not (np.isfinite(gt_beta) and np.isfinite(gt_sigma2) and gt_sigma2 > 0):
                continue
            # MLE estimates from CSV
            if "beta_hat_lfc" not in row.index or "sigma2_zeta_hat_lfc" not in row.index:
                continue
            hat_beta = float(row["beta_hat_lfc"])
            hat_sigma2 = float(row["sigma2_zeta_hat_lfc"])
            if not (np.isfinite(hat_beta) and np.isfinite(hat_sigma2) and hat_sigma2 > 0):
                continue
            lfc_data["ds"].append(ds_name)
            lfc_data["gt_beta"].append(gt_beta)
            lfc_data["gt_sigma2_zeta"].append(gt_sigma2)
            lfc_data["hat_beta"].append(hat_beta)
            lfc_data["hat_sigma2_zeta"].append(hat_sigma2)
            continue

        # Load GT list from dataset file
        obs, gt_list, _ids = load_observations_and_gt(ds_path)
        gt = _extract_gt_if_constant(gt_list)
        if gt is None:
            # skip if not constant across lineages
            continue

        gt_mu_phys, gt_tau_phys, gt_sig_phys = gt

        # Convert GT -> dimensionless using U0, T0 from CSV (same as ml_estimation.py). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        U0 = float(row["U0"])
        T0 = float(row["T0"])
        if not (np.isfinite(U0) and np.isfinite(T0) and U0 > 0 and T0 > 0):
            continue

        gt_mu_dim = gt_mu_phys / U0
        gt_sig_dim = gt_sig_phys / U0
        gt_tau_dim = gt_tau_phys / T0

        # MLE estimates are already dimensionless (fit on normalized data). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
        if truth == "sizer":
            hat_mu = float(row["mu_hat_sizer"])
            hat_tau = float(row["tau_hat_sizer"])
            hat_sig = float(row["sigma_hat_sizer"])
        else:
            hat_mu = float(row["mu_hat_adder"])
            hat_tau = float(row["tau_hat_adder"])
            hat_sig = float(row["sigma_hat_adder"])

        # sanity
        if not (np.isfinite(gt_mu_dim) and np.isfinite(gt_tau_dim) and np.isfinite(gt_sig_dim)):
            continue
        if not (np.isfinite(hat_mu) and np.isfinite(hat_tau) and np.isfinite(hat_sig)):
            continue
        if hat_tau <= 0 or hat_sig <= 0:
            continue

        data[truth]["ds"].append(ds_name)
        data[truth]["gt_mu"].append(gt_mu_dim)
        data[truth]["gt_tau"].append(gt_tau_dim)
        data[truth]["gt_sig"].append(gt_sig_dim)
        data[truth]["hat_mu"].append(hat_mu)
        data[truth]["hat_tau"].append(hat_tau)
        data[truth]["hat_sig"].append(hat_sig)

    def _plot_truth(truth: str):
        ds_list = data[truth]["ds"]
        if len(ds_list) == 0:
            return

        gt_mu = np.asarray(data[truth]["gt_mu"], dtype=float)
        gt_tau = np.asarray(data[truth]["gt_tau"], dtype=float)
        gt_sig = np.asarray(data[truth]["gt_sig"], dtype=float)

        hat_mu = np.asarray(data[truth]["hat_mu"], dtype=float)
        hat_tau = np.asarray(data[truth]["hat_tau"], dtype=float)
        hat_sig = np.asarray(data[truth]["hat_sig"], dtype=float)

        # Optional log axis for tau visualization (still dimensionless)
        if log_tau:
            gt_tau_plot = np.log10(np.maximum(gt_tau, 1e-300))
            hat_tau_plot = np.log10(np.maximum(hat_tau, 1e-300))
            tau_label = "log10(tau_u) (dimensionless)"
        else:
            gt_tau_plot = gt_tau
            hat_tau_plot = hat_tau
            tau_label = "tau_u (dimensionless)"

        # Colors per dataset
        colors = [ds_to_color.get(d, "0.55") for d in ds_list]

        fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))

        def _scatter(ax, x, y, title, xlabel, ylabel):
            ax.scatter(x, y, s=55, alpha=0.78, linewidths=0, c=colors)
            # 45-degree line
            m = np.isfinite(x) & np.isfinite(y)
            if np.any(m):
                lo = float(min(np.min(x[m]), np.min(y[m])))
                hi = float(max(np.max(x[m]), np.max(y[m])))
                if hi <= lo:
                    hi = lo + 1.0
                ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.9)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25, linestyle="--")

        _scatter(
            axes[0],
            gt_mu,
            hat_mu,
            f"{truth}: GT vs MLE — mu_u",
            "GT mu_u (dimensionless)",
            "MLE mu_u (dimensionless)",
        )
        _scatter(
            axes[1],
            gt_tau_plot,
            hat_tau_plot,
            f"{truth}: GT vs MLE — tau_u",
            f"GT {tau_label}",
            f"MLE {tau_label}",
        )
        _scatter(
            axes[2],
            gt_sig,
            hat_sig,
            f"{truth}: GT vs MLE — sigma_u",
            "GT sigma_u (dimensionless)",
            "MLE sigma_u (dimensionless)",
        )

        # Legend with dataset names (only those appearing in this truth group)
        uniq_group = sorted(set(ds_list), key=lambda x: dataset_names.index(x) if x in dataset_names else 10**9)
        group_handles = [
            mlines.Line2D([], [], linestyle="None", marker="o", markersize=7,
                          color=ds_to_color.get(name, "0.55"), label=name)
            for name in uniq_group
        ]
        fig.legend(
            handles=group_handles,
            title="dataset",
            frameon=False,
            fontsize=9,
            title_fontsize=10,
            ncol=legend_ncol,
            bbox_to_anchor=(1.01, 1.0),
            loc="upper left",
        )

        fig.suptitle(
            f"Dataset-level GT vs MLE (dimensionless) — truth={truth}\n"
            f"(only datasets with identical perLineage GT θu)",
            fontsize=13,
        )

        fig.tight_layout(rect=[0, 0.02, 0.84, 0.92])
        out = os.path.join(pooled_dir, f"gt_vs_hat_theta_u_{truth}_dataset_level.png")
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        plt.close(fig)

    _plot_truth("sizer")
    _plot_truth("adder")

    # LFC scatter plot (1x2: beta, sigma2_zeta)
    def _plot_lfc():
        ds_list = lfc_data["ds"]
        if len(ds_list) == 0:
            return

        gt_beta = np.asarray(lfc_data["gt_beta"], dtype=float)
        gt_sigma2 = np.asarray(lfc_data["gt_sigma2_zeta"], dtype=float)
        hat_beta = np.asarray(lfc_data["hat_beta"], dtype=float)
        hat_sigma2 = np.asarray(lfc_data["hat_sigma2_zeta"], dtype=float)

        colors = [ds_to_color.get(d, "0.55") for d in ds_list]

        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))

        def _scatter_lfc(ax, x, y, title, xlabel, ylabel):
            ax.scatter(x, y, s=55, alpha=0.78, linewidths=0, c=colors)
            m = np.isfinite(x) & np.isfinite(y)
            if np.any(m):
                lo = float(min(np.min(x[m]), np.min(y[m])))
                hi = float(max(np.max(x[m]), np.max(y[m])))
                if hi <= lo:
                    hi = lo + 1.0
                ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.9)
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25, linestyle="--")

        _scatter_lfc(
            axes[0],
            gt_beta,
            hat_beta,
            "lfc: GT vs MLE — beta",
            "GT beta",
            "MLE beta_hat_lfc",
        )
        _scatter_lfc(
            axes[1],
            gt_sigma2,
            hat_sigma2,
            "lfc: GT vs MLE — sigma2_zeta",
            "GT sigma2_zeta",
            "MLE sigma2_zeta_hat_lfc",
        )

        uniq_group = sorted(set(ds_list), key=lambda x: dataset_names.index(x) if x in dataset_names else 10**9)
        group_handles = [
            mlines.Line2D([], [], linestyle="None", marker="o", markersize=7,
                          color=ds_to_color.get(name, "0.55"), label=name)
            for name in uniq_group
        ]
        fig.legend(
            handles=group_handles,
            title="dataset",
            frameon=False,
            fontsize=9,
            title_fontsize=10,
            ncol=legend_ncol,
            bbox_to_anchor=(1.01, 1.0),
            loc="upper left",
        )

        fig.suptitle(
            "Dataset-level GT vs MLE — truth=lfc",
            fontsize=13,
        )

        fig.tight_layout(rect=[0, 0.02, 0.84, 0.92])
        out = os.path.join(pooled_dir, "gt_vs_hat_lfc_dataset_level.png")
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        plt.close(fig)

    _plot_lfc()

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
class _MLPLegacy(nn.Module):
    """Legacy MLP with named heads (head_a, head_c, head_s). Used to load old checkpoints."""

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

        sd_keys = list(ckpt["state_dict"].keys())
        if any(k.startswith("head_a.") for k in sd_keys):
            self.model = _MLPLegacy(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
        else:
            self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean = torch.tensor(sc["x_mean"], dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(sc["y_mean"], dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateGamma:
    """Wrap a trained MLP predicting (log_k, log_theta) for Gamma(k, theta)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")

        in_dim = int(ckpt.get("in_dim", 8))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))

        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=2)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean = torch.tensor(sc["x_mean"], dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(sc["y_mean"], dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateGaussian:
    """Wrap a trained MLP predicting (mu, log_sigma) for Normal(mu, sigma)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")

        in_dim = int(ckpt.get("in_dim", 8))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))

        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=2)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean = torch.tensor(sc["x_mean"], dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(sc["y_mean"], dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateLogNormal:
    """Wrap a trained MLP predicting (mu_ln, log_sigma_ln) for LogNormal(mu_ln, sigma_ln)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")
        in_dim = int(ckpt.get("in_dim", 14))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))
        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=2)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean  = torch.tensor(sc["x_mean"],  dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean  = torch.tensor(sc["y_mean"],  dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateLassoLogNormal:
    """Wrap a linear OLS/Lasso surrogate for (mu_ln, log_sigma_ln).

    Supports two JSON formats:
    - ``lognormal_ols_surrogate.json`` (produced by ``fit_ols_surrogate``): contains a
      top-level ``"best_combo"`` key with ``coef_mu``, ``intercept_mu``, ``coef_sigma``,
      ``intercept_sigma``, and ``feature_selection``; standardisation scalers are stored
      at the top level as ``"x_mean"`` / ``"x_scale"``.
    - Legacy ``lognormal_lasso_best_eval.json`` format: contains a top-level
      ``"combination_C"`` key with ``lasso_mu_coef`` / ``lasso_mu_intercept`` etc.
    """

    # Ordered list of all 14 feature names in the input vector
    _ALL_FEATURES = [
        "f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
        "xb_prev_norm", "log_xb_prev_norm",
        "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
        "T_prev", "log_T_prev",
    ]

    def __init__(self, json_path: str):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"SurrogateLassoLogNormal: JSON not found: {json_path}")
        with open(json_path, "r") as _f:
            _data = json.load(_f)

        if "best_combo" in _data:
            # lognormal_ols_surrogate.json format (produced by fit_ols_surrogate)
            _bc = _data["best_combo"]
            if "coef_mu" not in _bc or "intercept_mu" not in _bc or "coef_sigma" not in _bc or "intercept_sigma" not in _bc:
                raise ValueError(
                    f"SurrogateLassoLogNormal: 'best_combo' in {json_path} is missing required fields "
                    "(coef_mu, intercept_mu, coef_sigma, intercept_sigma)."
                )
            self.mu_coef = np.array(_bc["coef_mu"], dtype=float)
            self.mu_intercept = float(_bc["intercept_mu"])
            self.sigma_coef = np.array(_bc["coef_sigma"], dtype=float)
            self.sigma_intercept = float(_bc["intercept_sigma"])

            _feat_sel = _bc["feature_selection"]
            self.feature_names_full = list(_data.get("feature_names_full", self._ALL_FEATURES))
            self.col_indices = [self.feature_names_full.index(fn) for fn in _feat_sel]

            if "x_mean" not in _data or "x_scale" not in _data:
                raise ValueError(
                    f"SurrogateLassoLogNormal: 'x_mean' / 'x_scale' not found in {json_path}."
                )
            self.x_mean = np.array(_data["x_mean"], dtype=float)
            self.x_scale = np.array(_data["x_scale"], dtype=float)

        elif "combination_C" in _data:
            # Legacy lognormal_lasso_best_eval.json format
            _cC = _data["combination_C"]
            self.mu_coef = np.array(_cC["lasso_mu_coef"], dtype=float)
            self.mu_intercept = float(_cC["lasso_mu_intercept"])
            self.sigma_coef = np.array(_cC["lasso_sigma_coef"], dtype=float)
            self.sigma_intercept = float(_cC["lasso_sigma_intercept"])

            _feat_sel = _data["feature_selection"]
            self.feature_names_full = list(self._ALL_FEATURES)
            self.col_indices = [self._ALL_FEATURES.index(fn) for fn in _feat_sel]

            # x_mean / x_scale: try this JSON first, then lognormal_ols_surrogate.json in same dir
            if "x_mean" in _data and "x_scale" in _data:
                self.x_mean = np.array(_data["x_mean"], dtype=float)
                self.x_scale = np.array(_data["x_scale"], dtype=float)
            else:
                _ols_path = os.path.join(os.path.dirname(os.path.abspath(json_path)), "lognormal_ols_surrogate.json")
                if os.path.exists(_ols_path):
                    with open(_ols_path, "r") as _f2:
                        _ols = json.load(_f2)
                    self.x_mean = np.array(_ols["x_mean"], dtype=float)
                    self.x_scale = np.array(_ols["x_scale"], dtype=float)
                else:
                    print("[SurrogateLassoLogNormal] Warning: x_mean/x_scale not found in JSON or OLS fallback; "
                          "using identity standardization (zeros/ones). Predictions may be incorrect.")
                    self.x_mean = np.zeros(len(self._ALL_FEATURES), dtype=float)
                    self.x_scale = np.ones(len(self._ALL_FEATURES), dtype=float)

        else:
            raise ValueError(
                f"SurrogateLassoLogNormal: unrecognised JSON format in {json_path}. "
                "Expected a top-level 'best_combo' key (lognormal_ols_surrogate.json) or "
                "'combination_C' key (lognormal_lasso_best_eval.json)."
            )
        # Guard against zero scale values to avoid division by zero in predict()
        self.x_scale = np.where(np.abs(self.x_scale) < 1e-12, 1.0, self.x_scale)

    def predict(self, X_full: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised prediction for N cells.

        Parameters
        ----------
        X_full : (N, 14) float array — raw unstandardized feature matrix

        Returns
        -------
        mu_ln_pred   : (N,) predicted log-normal mean parameter
        sigma_ln_pred: (N,) predicted log-normal sigma parameter (> 0)
        """
        X_std = (X_full - self.x_mean) / self.x_scale
        X_sub = X_std[:, self.col_indices]
        mu_ln_pred = X_sub @ self.mu_coef + self.mu_intercept
        log_sigma_pred = X_sub @ self.sigma_coef + self.sigma_intercept
        sigma_ln_pred = np.exp(log_sigma_pred)
        return mu_ln_pred, sigma_ln_pred

    def compute_ll_cell(self, x_feat_raw: np.ndarray, T_val: float) -> float:
        """
        x_feat_raw: (14,) float array — raw unstandardized 14-feature vector
        T_val: float — dimensionless cell division time
        Returns: log-normal log-likelihood float (or np.nan on failure)
        """
        try:
            _x_scaled = (x_feat_raw - self.x_mean) / self.x_scale
            _x7 = _x_scaled[self.col_indices]
            _mu_ln = float(np.dot(_x7, self.mu_coef) + self.mu_intercept)
            _log_sigma_ln = float(np.dot(_x7, self.sigma_coef) + self.sigma_intercept)
            _sigma_ln = math.exp(_log_sigma_ln)
            return _lognormal_logpdf_np(T_val, _mu_ln, _sigma_ln)
        except Exception:
            return float("nan")


class SurrogateGengammaOLS:
    """Wrap a linear OLS surrogate for gengamma (a, c, scale) from gengamma_ols_surrogate.json.

    The JSON produced by ``fit_ols_surrogate`` in ``train_fptd_real_data.py`` contains:
    - ``feature_names_full`` : 14 feature names
    - ``var_pairs``           : pairs of (raw_name, log_name) for 7 variable pairs
    - ``x_mean``, ``x_scale``: standardisation for the 7 input features (len 7 each)
    - ``y_mean``, ``y_scale``: standardisation for the 3 output targets (len 3 each)
    - ``best_combo``          : ``feature_selection`` (7 names) + OLS coef/intercept for log_a, log_c, log_scale
    """

    _ALL_FEATURES = [
        "f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
        "xb_prev_norm", "log_xb_prev_norm",
        "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
        "T_prev", "log_T_prev",
    ]

    def __init__(self, json_path: str):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"SurrogateGengammaOLS: JSON not found: {json_path}")
        with open(json_path, "r") as _f:
            _data = json.load(_f)

        _bc = _data.get("best_combo", {})
        for _key in ("coef_log_a", "intercept_log_a", "coef_log_c", "intercept_log_c",
                     "coef_log_scale", "intercept_log_scale", "feature_selection"):
            if _key not in _bc:
                raise ValueError(
                    f"SurrogateGengammaOLS: 'best_combo' in {json_path} is missing key '{_key}'."
                )

        self.coef_log_a     = np.array(_bc["coef_log_a"],     dtype=float)
        self.intercept_log_a = float(_bc["intercept_log_a"])
        self.coef_log_c     = np.array(_bc["coef_log_c"],     dtype=float)
        self.intercept_log_c = float(_bc["intercept_log_c"])
        self.coef_log_scale  = np.array(_bc["coef_log_scale"], dtype=float)
        self.intercept_log_scale = float(_bc["intercept_log_scale"])

        _feat_sel = _bc["feature_selection"]
        self.feature_names_full = list(_data.get("feature_names_full", self._ALL_FEATURES))
        self.col_indices = [self.feature_names_full.index(fn) for fn in _feat_sel]

        if "x_mean" not in _data or "x_scale" not in _data:
            raise ValueError(
                f"SurrogateGengammaOLS: 'x_mean' / 'x_scale' not found in {json_path}."
            )
        self.x_mean  = np.array(_data["x_mean"],  dtype=float)
        self.x_scale = np.array(_data["x_scale"], dtype=float)
        self.x_scale = np.where(np.abs(self.x_scale) < 1e-12, 1.0, self.x_scale)

        if "y_mean" not in _data or "y_scale" not in _data:
            raise ValueError(
                f"SurrogateGengammaOLS: 'y_mean' / 'y_scale' not found in {json_path}."
            )
        self.y_mean  = np.array(_data["y_mean"],  dtype=float)
        self.y_scale = np.array(_data["y_scale"], dtype=float)
        self.y_scale = np.where(np.abs(self.y_scale) < 1e-12, 1.0, self.y_scale)

    def predict_params(self, X_full: np.ndarray) -> tuple:
        """Predict (a, c, scale) for N cells.

        Parameters
        ----------
        X_full : (N, 14) float array — raw unstandardized 14-feature matrix

        Returns
        -------
        a, c, scale : each (N,) numpy arrays, clamped to be > 0
        """
        X_std = (X_full - self.x_mean) / self.x_scale
        X_sub = X_std[:, self.col_indices]

        log_a_s     = X_sub @ self.coef_log_a     + self.intercept_log_a
        log_c_s     = X_sub @ self.coef_log_c     + self.intercept_log_c
        log_scale_s = X_sub @ self.coef_log_scale + self.intercept_log_scale

        log_a     = log_a_s     * self.y_scale[0] + self.y_mean[0]
        log_c     = log_c_s     * self.y_scale[1] + self.y_mean[1]
        log_scale = log_scale_s * self.y_scale[2] + self.y_mean[2]

        log_a     = np.clip(log_a,     -12.0, 12.0)
        log_c     = np.clip(log_c,     -12.0, 12.0)
        log_scale = np.clip(log_scale, -12.0, 12.0)

        a     = np.exp(log_a)
        c     = np.exp(log_c)
        scale = np.exp(log_scale)
        return a, c, scale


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


def gamma_logpdf(T: torch.Tensor, k: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Log-PDF of Gamma(k, theta) where theta is the scale parameter.
    log p(T) = (k-1)*log(T) - T/theta - k*log(theta) - lgamma(k)
    """
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    k = torch.clamp(k, min=eps)
    theta = torch.clamp(theta, min=eps)
    return (k - 1.0) * torch.log(T) - T / theta - k * torch.log(theta) - torch.lgamma(k)


def gaussian_logpdf(T: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Log-PDF of Normal(mu, sigma).
    log p(T) = -0.5*log(2*pi) - log(sigma) - 0.5*((T - mu)/sigma)^2
    """
    eps = 1e-12
    sigma = torch.clamp(sigma, min=eps)
    z = (T - mu) / sigma
    return -0.5 * (np.log(2.0 * np.pi) + 2.0 * torch.log(sigma) + z * z)


def lognormal_logpdf(T: torch.Tensor, mu_ln: torch.Tensor, sigma_ln: torch.Tensor) -> torch.Tensor:
    """Log-PDF of LogNormal(mu_ln, sigma_ln) for T > 0.
    log p(T) = -log(T) - 0.5*log(2*pi) - log(sigma_ln) - 0.5*((log(T) - mu_ln)/sigma_ln)^2
    """
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    sigma_ln = torch.clamp(sigma_ln, min=eps)
    log_T = torch.log(T)
    return (
        -log_T
        - 0.5 * np.log(2.0 * np.pi)
        - torch.log(sigma_ln)
        - 0.5 * ((log_T - mu_ln) / sigma_ln) ** 2
    )


def _lognormal_logpdf_np(T: float, mu_ln: float, sigma_ln: float) -> float:
    """Pure-numpy log-PDF of LogNormal(mu_ln, sigma_ln) for scalar T > 0."""
    eps = 1e-12
    T = max(float(T), eps)
    sigma_ln = max(float(sigma_ln), eps)
    log_T = math.log(T)
    return -log_T - 0.5 * math.log(2 * math.pi) - math.log(sigma_ln) - 0.5 * ((log_T - mu_ln) / sigma_ln) ** 2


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
    """Extract xb, xd, T and derived alpha, delta for a lineage.

    Also extracts f (birth fraction) from obs_lin[:, 0].
    f is a dimensionless ratio in (0, 1] representing the fraction of the mother cell
    assigned to this daughter at birth. When the input f column contains NaN values
    (e.g., datasets without an f column), f is preserved as NaN in the output and
    the FPTD model will be skipped for those cells.
    """
    f_raw = obs_lin[:, 0].astype(float)
    xb = obs_lin[:, 1].astype(float)
    xd = obs_lin[:, 2].astype(float)
    T = obs_lin[:, 3].astype(float)

    m = np.isfinite(xb) & np.isfinite(xd) & np.isfinite(T) & (xd > 0) & (T > 0) & (xb >= 0)
    f_raw, xb, xd, T = f_raw[m], xb[m], xd[m], T[m]
    if xb.size < 3:
        return {}

    xb_safe = np.maximum(xb, 1e-8)
    alpha = np.log(np.maximum(xd, 1e-12) / xb_safe) / np.maximum(T, 1e-12)
    alpha = np.clip(alpha, 1e-8, alpha_cap)
    delta = np.maximum(xd - xb, 1e-8)

    # f is a dimensionless birth fraction in (0, 1]; NaN when not available in the data
    f = np.clip(f_raw, 1e-8, 1.0 - 1e-8)
    # Preserve NaN entries (when f column was absent in the CSV, f_raw is NaN)
    f = np.where(np.isfinite(f_raw), f, np.nan)

    dtype = torch.get_default_dtype()
    return {
        "xb": torch.tensor(xb, dtype=dtype, device=device),
        "xd": torch.tensor(xd, dtype=dtype, device=device),
        "T": torch.tensor(T, dtype=dtype, device=device),
        "alpha": torch.tensor(alpha, dtype=dtype, device=device),
        "delta": torch.tensor(delta, dtype=dtype, device=device),
        "f": torch.tensor(f, dtype=dtype, device=device),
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
    percentile: float = 85.0,
) -> torch.Tensor:
    """
    Dataset log-likelihood under hypothesis hyp with surrogate FPTD, shared theta_u.

    Returns the arithmetic mean of per-cell log-likelihood contributions that are strictly
    above the P-th percentile threshold (trimmed mean above the P-th percentile, default 85%),
    where each cell contributes either an initial Normal logpdf or a per-cycle FPT logpdf.

    For speed, we concatenate per-cycle features across all lineages and do
    the surrogate forward pass in chunks (batch_size).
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
    ll0_parts = normal_logpdf(y0s, mu_u, sig_u)  # per-lineage initial terms, shape (L,)

    # If no FPT terms exist (degenerate), return trimmed mean above percentile of initial terms
    if len(Tk_all) == 0:
        contribs_np = ll0_parts.detach().cpu().numpy()
        contribs_np = contribs_np[np.isfinite(contribs_np)]
        if len(contribs_np) == 0:
            return torch.tensor(-1e30, device=device, dtype=dtype)
        min_ll = np.percentile(contribs_np, percentile)
        above = contribs_np[contribs_np > min_ll]
        if len(above) == 0:
            return torch.tensor(-1e30, device=device, dtype=dtype)
        return torch.tensor(float(np.mean(above)), device=device, dtype=dtype)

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

    # Forward in chunks to collect per-cell FPT contributions
    ll_fpt_parts = []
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
        ll_fpt_parts.append(ll_fpt)

    ll_fpt_all = torch.cat(ll_fpt_parts, dim=0)  # shape (M,)

    # Collect all per-cell contributions and take trimmed mean above the percentile threshold
    all_contribs = torch.cat([ll0_parts, ll_fpt_all], dim=0)
    contribs_np = all_contribs.detach().cpu().numpy()
    contribs_np = contribs_np[np.isfinite(contribs_np)]
    if len(contribs_np) == 0:
        return torch.tensor(-1e30, device=device, dtype=dtype)
    min_ll = np.percentile(contribs_np, percentile)
    above = contribs_np[contribs_np > min_ll]
    if len(above) == 0:
        return torch.tensor(-1e30, device=device, dtype=dtype)
    return torch.tensor(float(np.mean(above)), device=device, dtype=dtype)


def loglik_run(
    theta_u: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    hyp: str,
    all_datasets_lineages: List[List[Dict[str, torch.Tensor]]],
    surrogate: "SurrogateGengamma",
    batch_size: int = 200000,
    percentile: float = 85.0,
) -> torch.Tensor:
    """
    Run-level log-likelihood: sum of per-dataset log-likelihoods.

    Each dataset is evaluated independently using its own normalized lineage tensors,
    preserving per-dataset normalization (U0, T0).  The per-dataset percentile-based
    trimming is applied identically to each dataset before summing.

    Parameters
    ----------
    theta_u : (mu_u, tau_u, sig_u) tensors (shared across all datasets)
    hyp : 'sizer' or 'adder'
    all_datasets_lineages : list of per-dataset lineage lists; each inner list
        contains the lineage dicts for one dataset (already normalized)
    surrogate : SurrogateGengamma
    batch_size : chunk size for surrogate forward pass
    percentile : trimmed-mean percentile threshold applied per dataset

    Returns
    -------
    total_ll : scalar tensor, sum of per-dataset LLs
    """
    device = theta_u[0].device
    dtype = torch.get_default_dtype()
    total_ll = torch.tensor(0.0, device=device, dtype=dtype)
    any_valid = False
    for lineages in all_datasets_lineages:
        if len(lineages) == 0:
            continue
        ll_ds = loglik_dataset(theta_u, hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile)
        ll_val = float(ll_ds.detach().cpu())
        if np.isfinite(ll_val) and ll_val > -1e20:
            total_ll = total_ll + ll_ds
            any_valid = True
    if not any_valid:
        return torch.tensor(-1e30, device=device, dtype=dtype)
    return total_ll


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
    percentile: float = 85.0,
) -> List[Tuple[float, float, float]]:
    """
    Sample theta candidates on a deterministic two-stage coarse-to-fine grid and return top-k
    feasible seeds by dataset loglik.  Uses no_grad for speed (seed screening only).

    Stage 1: coarse 25³ = 15,625 grid points over the full parameter bounds.
    Stage 2: fine 25³ = 15,625 grid points in a ±1-coarse-step neighbourhood around the
             Stage-1 peak, clipped to the original bounds.
    Total: 31,250 evaluations (vs. the previous 1,000,000).

    n_samples and rng are retained for backward compatibility but are not used.
    """
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    # enforce positivity due to log(mu) feature
    mu_lo = max(mu_lo, 1e-6)
    mu_hi = max(mu_hi, mu_lo * 1.01)
    sig_lo = max(sig_lo, 1e-6)
    sig_hi = max(sig_hi, sig_lo * 1.01)

    device = lineages[0]["xb"].device
    dtype = torch.get_default_dtype()
    cands = []

    # ---- Stage 1: coarse 25³ grid ------------------------------------------------
    print(f"  [{hyp}] Stage 1: coarse grid 25³ = 15,625 points...")
    mu_grid = np.linspace(mu_lo, mu_hi, 25)
    tau_grid = np.logspace(np.log10(tau_lo), np.log10(tau_hi), 25)
    sig_grid = np.logspace(np.log10(sig_lo), np.log10(sig_hi), 25)

    for mu, tau, sig in itertools.product(mu_grid, tau_grid, sig_grid):
        mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

        with torch.no_grad():
            ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if cands:
        best_ll, mu_star, tau_star, sig_star = max(cands, key=lambda t: t[0])
    else:
        mu_star = 0.5 * (mu_lo + mu_hi)
        tau_star = float(np.sqrt(tau_lo * tau_hi))
        sig_star = float(np.sqrt(sig_lo * sig_hi))
        best_ll = float("-inf")
    print(f"  [{hyp}] Stage 1 best: mu={mu_star:.4g}, tau={tau_star:.4g}, sig={sig_star:.4g}, ll={best_ll:.4f}")

    # ---- Stage 2: fine 25³ grid around the coarse peak ---------------------------
    print(f"  [{hyp}] Stage 2: fine grid 25³ = 15,625 points around coarse peak...")
    d_mu = (mu_hi - mu_lo) / (25 - 1)
    d_log_tau = (np.log10(tau_hi) - np.log10(tau_lo)) / (25 - 1)
    d_log_sig = (np.log10(sig_hi) - np.log10(sig_lo)) / (25 - 1)

    mu_fine_lo = max(mu_star - d_mu, mu_lo)
    mu_fine_hi = min(mu_star + d_mu, mu_hi)
    mu_fine = np.linspace(mu_fine_lo, mu_fine_hi, 25)

    tau_fine_lo = max(tau_star * 10 ** (-d_log_tau), tau_lo)
    tau_fine_hi = min(tau_star * 10 ** d_log_tau, tau_hi)
    tau_fine_hi = max(tau_fine_hi, tau_fine_lo * (1 + 1e-10))
    tau_fine = np.logspace(np.log10(tau_fine_lo), np.log10(tau_fine_hi), 25)

    sig_fine_lo = max(sig_star * 10 ** (-d_log_sig), sig_lo)
    sig_fine_hi = min(sig_star * 10 ** d_log_sig, sig_hi)
    sig_fine_hi = max(sig_fine_hi, sig_fine_lo * (1 + 1e-10))
    sig_fine = np.logspace(np.log10(sig_fine_lo), np.log10(sig_fine_hi), 25)

    for mu, tau, sig in itertools.product(mu_fine, tau_fine, sig_fine):
        mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

        with torch.no_grad():
            ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if not cands:
        mu0 = 0.5 * (mu_lo + mu_hi)
        tau0 = float(np.sqrt(tau_lo * tau_hi))
        sig0 = float(np.sqrt(sig_lo * sig_hi))
        return [(mu0, tau0, sig0)]

    cands.sort(key=lambda t: t[0], reverse=True)
    final_ll, final_mu, final_tau, final_sig = cands[0]
    print(f"  [{hyp}] Stage 2 best: mu={final_mu:.4g}, tau={final_tau:.4g}, sig={final_sig:.4g}, ll={final_ll:.4f}")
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
    percentile: float = 85.0,
) -> Tuple[float, Optional[Tuple[float, float, float]]]:
    """
    Maximize dataset log-likelihood for one dataset and hypothesis.
    The MLE is the best point found by the two-stage 25³ + 25³ deterministic grid search
    (coarse sweep over the full bounds followed by a fine sweep around the coarse peak).
    steps, lr, lbfgs_steps, and restarts are retained for backward compatibility but are not used.
    """
    rng = rng if rng is not None else np.random.default_rng()
    device = lineages[0]["xb"].device
    dtype = torch.get_default_dtype()

    # enforce positivity for mu due to log(mu) feature
    mu_lo, mu_hi = bounds["mu"]
    bounds = dict(bounds)
    bounds["mu"] = (max(mu_lo, 1e-6), max(mu_hi, max(mu_lo, 1e-6) * 1.01))

    seeds = presample_seeds_dataset(
        lineages, hyp, surrogate, bounds, rng=rng,
        n_samples=presample, topk=presample_topk, batch_size=batch_size, percentile=percentile
    )

    mu0, tau0, sig0 = seeds[0]
    mu_t = torch.tensor(float(mu0), device=device, dtype=dtype)
    tau_t = torch.tensor(float(tau0), device=device, dtype=dtype)
    sig_t = torch.tensor(float(sig0), device=device, dtype=dtype)

    with torch.no_grad():
        ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile)
        llv = float(ll.detach().cpu())

    if np.isfinite(llv) and llv > -1e20:
        return llv, (mu0, tau0, sig0)
    return -1e30, None


def presample_seeds_run(
    all_datasets_lineages: List[List[Dict[str, torch.Tensor]]],
    hyp: str,
    surrogate: "SurrogateGengamma",
    bounds: Dict[str, Tuple[float, float]],
    rng: np.random.Generator,
    n_samples: int = 300,
    topk: int = 10,
    batch_size: int = 200000,
    percentile: float = 85.0,
) -> List[Tuple[float, float, float]]:
    """
    Two-stage coarse-to-fine 25³ grid search for per-run (multi-dataset) MLE.

    Identical in structure to presample_seeds_dataset but uses loglik_run as objective,
    so the objective sums per-dataset LLs (each dataset normalized independently).
    """
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    mu_lo = max(mu_lo, 1e-6)
    mu_hi = max(mu_hi, mu_lo * 1.01)
    sig_lo = max(sig_lo, 1e-6)
    sig_hi = max(sig_hi, sig_lo * 1.01)

    # Determine device from first available lineage
    device = None
    for ds_lins in all_datasets_lineages:
        if ds_lins:
            device = ds_lins[0]["xb"].device
            break
    if device is None:
        return [(0.5 * (mu_lo + mu_hi), float(np.sqrt(tau_lo * tau_hi)), float(np.sqrt(sig_lo * sig_hi)))]

    dtype = torch.get_default_dtype()
    cands = []

    # ---- Stage 1: coarse 25³ grid ------------------------------------------------
    print(f"  [{hyp}] [run] Stage 1: coarse grid 25³ = 15,625 points...")
    mu_grid = np.linspace(mu_lo, mu_hi, 25)
    tau_grid = np.logspace(np.log10(tau_lo), np.log10(tau_hi), 25)
    sig_grid = np.logspace(np.log10(sig_lo), np.log10(sig_hi), 25)

    for mu, tau, sig in itertools.product(mu_grid, tau_grid, sig_grid):
        mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

        with torch.no_grad():
            ll = loglik_run((mu_t, tau_t, sig_t), hyp, all_datasets_lineages, surrogate, batch_size=batch_size, percentile=percentile)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if cands:
        best_ll, mu_star, tau_star, sig_star = max(cands, key=lambda t: t[0])
    else:
        mu_star = 0.5 * (mu_lo + mu_hi)
        tau_star = float(np.sqrt(tau_lo * tau_hi))
        sig_star = float(np.sqrt(sig_lo * sig_hi))
        best_ll = float("-inf")
    print(f"  [{hyp}] [run] Stage 1 best: mu={mu_star:.4g}, tau={tau_star:.4g}, sig={sig_star:.4g}, ll={best_ll:.4f}")

    # ---- Stage 2: fine 25³ grid around the coarse peak ---------------------------
    print(f"  [{hyp}] [run] Stage 2: fine grid 25³ = 15,625 points around coarse peak...")
    d_mu = (mu_hi - mu_lo) / (25 - 1)
    d_log_tau = (np.log10(tau_hi) - np.log10(tau_lo)) / (25 - 1)
    d_log_sig = (np.log10(sig_hi) - np.log10(sig_lo)) / (25 - 1)

    mu_fine_lo = max(mu_star - d_mu, mu_lo)
    mu_fine_hi = min(mu_star + d_mu, mu_hi)
    mu_fine = np.linspace(mu_fine_lo, mu_fine_hi, 25)

    tau_fine_lo = max(tau_star * 10 ** (-d_log_tau), tau_lo)
    tau_fine_hi = min(tau_star * 10 ** d_log_tau, tau_hi)
    tau_fine_hi = max(tau_fine_hi, tau_fine_lo * (1 + 1e-10))
    tau_fine = np.logspace(np.log10(tau_fine_lo), np.log10(tau_fine_hi), 25)

    sig_fine_lo = max(sig_star * 10 ** (-d_log_sig), sig_lo)
    sig_fine_hi = min(sig_star * 10 ** d_log_sig, sig_hi)
    sig_fine_hi = max(sig_fine_hi, sig_fine_lo * (1 + 1e-10))
    sig_fine = np.logspace(np.log10(sig_fine_lo), np.log10(sig_fine_hi), 25)

    for mu, tau, sig in itertools.product(mu_fine, tau_fine, sig_fine):
        mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

        with torch.no_grad():
            ll = loglik_run((mu_t, tau_t, sig_t), hyp, all_datasets_lineages, surrogate, batch_size=batch_size, percentile=percentile)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if not cands:
        mu0 = 0.5 * (mu_lo + mu_hi)
        tau0 = float(np.sqrt(tau_lo * tau_hi))
        sig0 = float(np.sqrt(sig_lo * sig_hi))
        return [(mu0, tau0, sig0)]

    cands.sort(key=lambda t: t[0], reverse=True)
    final_ll, final_mu, final_tau, final_sig = cands[0]
    print(f"  [{hyp}] [run] Stage 2 best: mu={final_mu:.4g}, tau={final_tau:.4g}, sig={final_sig:.4g}, ll={final_ll:.4f}")
    seeds = [(mu, tau, sig) for _, mu, tau, sig in cands[:max(1, int(topk))]]
    return seeds


def fit_theta_mle_run(
    all_datasets_lineages: List[List[Dict[str, torch.Tensor]]],
    hyp: str,
    surrogate: "SurrogateGengamma",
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
    percentile: float = 85.0,
) -> Tuple[float, Optional[Tuple[float, float, float]]]:
    """
    Maximize run-level log-likelihood (sum of per-dataset LLs) for one hypothesis.

    A single shared θ_u = (μ, τ, σ) is optimized to maximize the sum of per-dataset
    LLs, where each dataset is normalized independently before constructing lineage
    tensors.  Uses the same two-stage 25³ grid search as fit_theta_mle_dataset.
    """
    rng = rng if rng is not None else np.random.default_rng()

    # Determine device from first available lineage
    device = None
    for ds_lins in all_datasets_lineages:
        if ds_lins:
            device = ds_lins[0]["xb"].device
            break
    if device is None:
        return -1e30, None

    dtype = torch.get_default_dtype()

    bounds = dict(bounds)
    mu_lo, mu_hi = bounds["mu"]
    bounds["mu"] = (max(mu_lo, 1e-6), max(mu_hi, max(mu_lo, 1e-6) * 1.01))

    seeds = presample_seeds_run(
        all_datasets_lineages, hyp, surrogate, bounds, rng=rng,
        n_samples=presample, topk=presample_topk, batch_size=batch_size, percentile=percentile
    )

    mu0, tau0, sig0 = seeds[0]
    mu_t = torch.tensor(float(mu0), device=device, dtype=dtype)
    tau_t = torch.tensor(float(tau0), device=device, dtype=dtype)
    sig_t = torch.tensor(float(sig0), device=device, dtype=dtype)

    with torch.no_grad():
        ll = loglik_run((mu_t, tau_t, sig_t), hyp, all_datasets_lineages, surrogate, batch_size=batch_size, percentile=percentile)
        llv = float(ll.detach().cpu())

    if np.isfinite(llv) and llv > -1e20:
        return llv, (mu0, tau0, sig0)
    return -1e30, None


# -----------------------------
# LFC hypothesis
# -----------------------------
def lfc_loglik_per_cell(
    phi: np.ndarray,
    xb: np.ndarray,
    beta: float,
    sigma2: float,
    alpha: np.ndarray,
) -> np.ndarray:
    """
    Per-cell LFC log-likelihood contributions (density over T^k).

    Model: T^k ~ N(mu_T^k, (sigma_T^k)^2)
    where mu_T^k = (log(2) - beta * log(2 * xb^k)) / alpha^k
    and (sigma_T^k)^2 = sigma2 / (alpha^k)^2.

    Equivalently, phi^k = alpha^k * T^k satisfies
      phi^k ~ N(log(2) - beta * log(2 * xb^k), sigma2).
    The Jacobian term log(alpha^k) converts the density from phi^k to T^k.

    Parameters
    ----------
    phi    : 1-D array, pre-computed alpha*T per cell
    xb     : 1-D array, birth sizes per cell
    beta   : LFC slope parameter
    sigma2 : LFC variance (> 0)
    alpha  : 1-D array, per-cell growth rates (alpha^k = phi^k / T^k)

    Returns
    -------
    ll : 1-D numpy array of per-cell log-likelihoods (NaN for invalid cells)
    """
    phi = np.asarray(phi, dtype=float)
    xb  = np.asarray(xb,  dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    valid = np.isfinite(phi) & np.isfinite(xb) & (xb > 0) & (alpha > 0)
    ll = np.full_like(phi, np.nan)
    if not np.any(valid):
        return ll
    sigma2 = max(float(sigma2), 1e-12)
    log_2xb = np.log(np.maximum(2.0 * xb[valid], 1e-12))
    mean    = np.log(2.0) - float(beta) * log_2xb
    res     = (phi[valid] - mean) / np.sqrt(sigma2)
    ll[valid] = np.log(alpha[valid]) - 0.5 * np.log(2.0 * np.pi * sigma2) - 0.5 * res ** 2
    return ll


def _lfc_per_cell_contribs(
    lineages: List[Dict[str, torch.Tensor]],
    beta: float,
    sigma2_zeta: float,
) -> np.ndarray:
    """Per-cell Gaussian log-pdf contributions for the LFC hypothesis.

    T^k ~ N((log(2) - beta * log(2 * x_b^k)) / alpha^k, sigma2_zeta / (alpha^k)^2)

    Returns a 1-D numpy array of per-cell log-pdf values.
    """
    phi_list = []
    xb_list = []
    alpha_list = []
    for lin in lineages:
        alpha = lin["alpha"].cpu().numpy()
        T = lin["T"].cpu().numpy()
        xb = lin["xb"].cpu().numpy()
        phi_list.append(alpha * T)
        xb_list.append(xb)
        alpha_list.append(alpha)

    if len(phi_list) == 0:
        return np.array([], dtype=float)

    phi_all = np.concatenate(phi_list)
    xb_all = np.concatenate(xb_list)
    alpha_all = np.concatenate(alpha_list)

    valid = np.isfinite(phi_all) & np.isfinite(xb_all) & (xb_all > 0) & (alpha_all > 0)
    phi_all = phi_all[valid]
    xb_all = xb_all[valid]
    alpha_all = alpha_all[valid]

    if len(phi_all) == 0:
        return np.array([], dtype=float)

    return lfc_loglik_per_cell(phi_all, xb_all, beta, sigma2_zeta, alpha_all)


def _build_lfc_data(lineages: List[Dict[str, torch.Tensor]]) -> Optional[dict]:
    """Precompute phi = alpha*T, log(xb), and alpha arrays for LFC contour evaluation.

    Returns dict with 'phi', 'log_xb', and 'alpha' arrays, or None if no valid data.
    """
    phi_parts = []
    xb_parts = []
    alpha_parts = []
    for lin in lineages:
        alpha_np = lin["alpha"].cpu().numpy()
        T_np = lin["T"].cpu().numpy()
        xb_np = lin["xb"].cpu().numpy()
        phi_parts.append(alpha_np * T_np)
        xb_parts.append(xb_np)
        alpha_parts.append(alpha_np)
    if not phi_parts:
        return None
    phi_all = np.concatenate(phi_parts)
    xb_all = np.concatenate(xb_parts)
    alpha_all = np.concatenate(alpha_parts)
    valid = np.isfinite(phi_all) & np.isfinite(xb_all) & (xb_all > 0) & (alpha_all > 0)
    if not valid.any():
        return None
    return {
        "phi": phi_all[valid],
        "log_xb": np.log(np.maximum(2.0 * xb_all[valid], 1e-12)),
        "alpha": alpha_all[valid],
    }


def _lfc_loglik_eval(
    beta: float,
    sigma2_zeta: float,
    lfc_data: dict,
    percentile: float = 85.0,
) -> float:
    """Evaluate trimmed-mean LFC log-likelihood at (beta, sigma2_zeta).

    Parameters
    ----------
    beta : LFC slope parameter
    sigma2_zeta : LFC variance parameter
    lfc_data : dict with 'phi', 'log_xb', and 'alpha' arrays (from _build_lfc_data)
    percentile : trimmed-mean threshold percentile
    """
    phi = lfc_data["phi"]
    xb = np.exp(lfc_data["log_xb"]) / 2.0
    alpha = lfc_data["alpha"]
    contribs = lfc_loglik_per_cell(phi, xb, beta, sigma2_zeta, alpha)
    fin = contribs[np.isfinite(contribs)]
    if len(fin) == 0:
        return -1e30
    threshold = np.percentile(fin, percentile)
    above = fin[fin > threshold]
    return float(np.mean(above)) if len(above) > 0 else -1e30


# -----------------------------
# FPTD surrogate log-likelihood (parameter-free)
# -----------------------------

def fptd_loglik_per_cell(
    sur_fptd: "SurrogateGengamma",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell FPTD log-likelihood contributions for a single lineage.

    Uses the FPTD surrogate model to predict gengamma parameters (a, c, scale) from
    per-cell features (f, xb_norm, alpha, xb_prev_norm) and evaluates
    gengamma_logpdf(T_norm, a, c, scale).

    Parameters
    ----------
    sur_fptd : SurrogateGengamma instance loaded with the FPTD checkpoint (in_dim=14)
    lin      : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    # previous birth size: shift xb by one generation; gen-0 has no predecessor
    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_fptd.x_mean) / sur_fptd.x_scale
        Yhat_s = sur_fptd.model(Xs)
        Yhat = Yhat_s * sur_fptd.y_scale + sur_fptd.y_mean

        log_a = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_c = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        log_scale = torch.clamp(Yhat[:, 2], -12.0, 12.0)

        a = torch.exp(log_a)
        c = torch.exp(log_c)
        scale = torch.exp(log_scale)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = gengamma_logpdf(T_t_v, a, c, scale)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def gengamma_ols_loglik_per_cell(
    sur_gengamma_ols: "SurrogateGengammaOLS",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell gengamma OLS log-likelihood contributions for a single lineage.

    Uses the gengamma OLS surrogate to predict (a, c, scale) via linear regression
    on 7 selected features from a 14-feature vector, then evaluates
    gengamma_logpdf(T_norm, a, c, scale) using scipy.special.gammaln.

    Parameters
    ----------
    sur_gengamma_ols : SurrogateGengammaOLS instance loaded from gengamma_ols_surrogate.json
    lin              : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    from scipy.special import gammaln as _gammaln

    f_t     = lin["f"]
    xb_t    = lin["xb"]
    T_t     = lin["T"]
    alpha_t = lin["alpha"]

    n  = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np     = f_t.cpu().numpy()
    xb_np    = xb_t.cpu().numpy()
    T_np     = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np    = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np    = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np    = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np)        & (f_np        > 0)
        & np.isfinite(xb_np)     & (xb_np       > 0)
        & np.isfinite(alpha_np)  & (alpha_np     > 0)
        & np.isfinite(T_np)      & (T_np         > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np  > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np  > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np   > 0)
    )
    if not np.any(valid):
        return ll

    eps          = 1e-12
    f_v          = f_np[valid]
    xb_v         = xb_np[valid]
    alpha_v      = alpha_np[valid]
    T_v          = T_np[valid]
    xb_prev_v    = xb_prev_np[valid]
    xd_prev_v    = xd_prev_np[valid]
    T_prev_v     = T_prev_np[valid]

    log_f        = np.log(np.maximum(f_v,         eps))
    log_xb       = np.log(np.maximum(xb_v,        eps))
    log_alpha    = np.log(np.maximum(alpha_v,      eps))
    log_xb_prev  = np.log(np.maximum(xb_prev_v,   eps))

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14)

    a_v, c_v, scale_v = sur_gengamma_ols.predict_params(feats_np)

    a_v     = np.clip(a_v,     eps, 1e8)
    c_v     = np.clip(c_v,     eps, 1e8)
    scale_v = np.clip(scale_v, eps, 1e8)
    T_v_cl  = np.clip(T_v,     eps, 1e12)

    x_over_s     = np.clip(T_v_cl / scale_v, eps, 1e12)
    log_x_over_s = np.log(x_over_s)
    pow_term     = np.clip(x_over_s ** c_v, 0.0, 1e12)

    ll_v = (
        np.log(c_v)
        - np.log(scale_v)
        - _gammaln(a_v)
        + (a_v * c_v - 1.0) * log_x_over_s
        - pow_term
    )

    ll[valid] = ll_v
    return ll


def gamma_loglik_per_cell(
    sur_gamma: "SurrogateGamma",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Gamma log-likelihood contributions for a single lineage.

    Uses the Gamma surrogate model to predict (log_k, log_theta) from
    per-cell features and evaluates gamma_logpdf(T_norm, k, theta).

    Parameters
    ----------
    sur_gamma : SurrogateGamma instance loaded with Gamma checkpoint (in_dim=14)
    lin       : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_gamma.x_mean) / sur_gamma.x_scale
        Yhat_s = sur_gamma.model(Xs)
        Yhat = Yhat_s * sur_gamma.y_scale + sur_gamma.y_mean

        log_k = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_theta = torch.clamp(Yhat[:, 1], -12.0, 12.0)

        k = torch.exp(log_k)
        theta = torch.exp(log_theta)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = gamma_logpdf(T_t_v, k, theta)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def gaussian_loglik_per_cell(
    sur_gaussian: "SurrogateGaussian",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Gaussian log-likelihood contributions for a single lineage.

    Uses the Gaussian surrogate model to predict (mu, log_sigma) from
    per-cell features and evaluates gaussian_logpdf(T_norm, mu, sigma).

    Parameters
    ----------
    sur_gaussian : SurrogateGaussian instance loaded with Gaussian checkpoint (in_dim=14)
    lin          : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_gaussian.x_mean) / sur_gaussian.x_scale
        Yhat_s = sur_gaussian.model(Xs)
        Yhat = Yhat_s * sur_gaussian.y_scale + sur_gaussian.y_mean

        mu = Yhat[:, 0]
        log_sigma = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        sigma = torch.exp(log_sigma)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = gaussian_logpdf(T_t_v, mu, sigma)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def lognormal_loglik_per_cell(
    sur_lognormal: "SurrogateLogNormal",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Log-normal log-likelihood contributions for a single lineage.

    Uses the LogNormal surrogate model to predict (mu_ln, log_sigma_ln) from
    per-cell features and evaluates lognormal_logpdf(T_norm, mu_ln, sigma_ln).

    Parameters
    ----------
    sur_lognormal : SurrogateLogNormal instance loaded with LogNormal checkpoint (in_dim=14)
    lin           : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_lognormal.x_mean) / sur_lognormal.x_scale
        Yhat_s = sur_lognormal.model(Xs)
        Yhat = Yhat_s * sur_lognormal.y_scale + sur_lognormal.y_mean

        mu_ln     = Yhat[:, 0]
        log_sigma_ln = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        sigma_ln  = torch.exp(log_sigma_ln)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = lognormal_logpdf(T_t_v, mu_ln, sigma_ln)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def lognormal_lasso_C_loglik_per_cell(
    sur_lasso: "SurrogateLassoLogNormal",
    lin: Dict[str, torch.Tensor],
    alpha_cap: float = 50.0,
) -> np.ndarray:
    """Per-cell LogNormal-Lasso-C log-likelihood contributions for a single lineage.

    Generation-0 cells (no previous cell) receive NaN.

    ``xb`` is used as a proxy for ``f`` (birth fraction) in the feature vector,
    consistent with how the OLS surrogate was trained in ``train_fptd_real_data.py``.
    """
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    if n < 2:
        return ll

    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0] = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0] = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np) & (T_prev_np > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]
    xd_prev_v = xd_prev_np[valid]
    T_prev_v = T_prev_np[valid]

    # Use xb as proxy for f (birth fraction) — consistent with OLS surrogate training
    f_v = xb_v
    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    # Previous cell's growth rate: alpha_prev = clip(log(xd_prev/xb_prev) / T_prev, eps, alpha_cap)
    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, alpha_cap)

    log_xd_prev = np.log(np.maximum(xd_prev_v, eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev = np.log(np.maximum(T_prev_v, eps))

    # Build (M, 14) feature matrix and predict with vectorised surrogate
    X_full = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    ).astype(float)

    mu_ln, sigma_ln = sur_lasso.predict(X_full)
    sigma_ln = np.maximum(sigma_ln, eps)

    log_T_v = np.log(np.maximum(T_v, eps))
    ll_v = (-log_T_v
            - 0.5 * np.log(2.0 * np.pi)
            - np.log(sigma_ln)
            - 0.5 * ((log_T_v - mu_ln) / sigma_ln) ** 2)

    ll[valid] = ll_v
    return ll


def fptd_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_fptd: "SurrogateGengamma",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the FPTD model.

    Unlike sizer/adder/LFC, no optimization is needed — the FPTD model takes
    per-cell features directly and outputs gengamma parameters.

    Parameters
    ----------
    lineages   : list of lineage dicts (from lineage_tensors, must have 'f' key)
    sur_fptd   : SurrogateGengamma loaded with FPTD checkpoint (in_dim=14)
    percentile : bottom percentile of per-cell LL contributions to discard
                 before computing the mean (default 0.0 = no trimming).
                 Should match the --ll-percentile argument used for sizer/adder/LFC
                 to ensure comparable log-likelihood values.

    Returns
    -------
    float : trimmed mean per-cell log-likelihood across all valid cells, or np.nan if none
    """
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = fptd_loglik_per_cell(sur_fptd, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def gamma_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_gamma: "SurrogateGamma",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Gamma model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = gamma_loglik_per_cell(sur_gamma, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def gaussian_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_gaussian: "SurrogateGaussian",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Gaussian model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = gaussian_loglik_per_cell(sur_gaussian, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def lognormal_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_lognormal: "SurrogateLogNormal",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Log-normal model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = lognormal_loglik_per_cell(sur_lognormal, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def gengamma_ols_ll_dataset(
    lineages: list,
    sur: "SurrogateGengammaOLS",
    percentile: float = 20.0,
) -> float:
    """Dataset-level percentile-mean LL for the gengamma OLS surrogate."""
    parts = []
    for lin in lineages:
        try:
            _ll = gengamma_ols_loglik_per_cell(sur, lin)
            _fin = _ll[np.isfinite(_ll)]
            if _fin.size > 0:
                parts.append(_fin)
        except Exception:
            pass
    if not parts:
        return float("nan")
    all_ll = np.concatenate(parts)
    if all_ll.size == 0:
        return float("nan")
    _pct = float(np.percentile(all_ll, percentile))
    _above = all_ll[all_ll > _pct]
    return float(np.mean(_above)) if len(_above) > 0 else float("nan")


def lognormal_lasso_C_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_lasso: "SurrogateLassoLogNormal",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Lasso LogNormal-C model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = lognormal_lasso_C_loglik_per_cell(sur_lasso, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


# Indices of the 6 reduced features within the 14-feature vector, for reference.
# 14-feature order: f(0), xb_norm(1), alpha(2), log_f(3), log_xb_norm(4),
#   log_alpha(5), xb_prev_norm(6), log_xb_prev_norm(7), xd_prev_norm(8),
#   log_xd_prev_norm(9), alpha_prev(10), log_alpha_prev(11), T_prev(12), log_T_prev(13)
# Reduced 6 features: xb_norm(1), alpha(2), xb_prev_norm(6), log_xb_norm(4),
#   log_alpha(5), log_xb_prev_norm(7)


def lognormal_reduced_loglik_per_cell(
    sur_lognormal_red: "SurrogateLogNormal",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Log-normal log-likelihood for the reduced 6-feature network.

    Uses only xb_norm, alpha, xb_prev_norm, log_xb_norm, log_alpha,
    log_xb_prev_norm (no birth-fraction ``f`` required).

    Parameters
    ----------
    sur_lognormal_red : SurrogateLogNormal instance loaded with the
        6-feature checkpoint (in_dim=6).
    lin : lineage dict from lineage_tensors (must contain 'xb', 'T', 'alpha').

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    if n < 2:
        return ll

    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    valid = (
        np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    # Build (M, 6) feature matrix in the order expected by the reduced network:
    # [xb_norm, alpha, xb_prev_norm, log_xb_norm, log_alpha, log_xb_prev_norm]
    feats_np = np.stack(
        [xb_v, alpha_v, xb_prev_v, log_xb, log_alpha, log_xb_prev],
        axis=1,
    )  # (M, 6)
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_lognormal_red.x_mean) / sur_lognormal_red.x_scale
        Yhat_s = sur_lognormal_red.model(Xs)
        Yhat = Yhat_s * sur_lognormal_red.y_scale + sur_lognormal_red.y_mean

        mu_ln = Yhat[:, 0]
        log_sigma_ln = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        sigma_ln = torch.exp(log_sigma_ln)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = lognormal_logpdf(T_t_v, mu_ln, sigma_ln)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def lognormal_reduced_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_lognormal_red: "SurrogateLogNormal",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the reduced 6-feature Log-normal model."""
    all_ll = []
    for lin in lineages:
        ll = lognormal_reduced_loglik_per_cell(sur_lognormal_red, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def fit_lfc_mle_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    bounds_lfc: Dict[str, Tuple[float, float]],
    percentile: float = 85.0,
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """MLE for the LFC hypothesis using a two-stage 100x100 coarse-to-fine grid search.

    T^k ~ N((log(2) - beta * log(2 * x_b^k)) / alpha^k, sigma2_zeta / (alpha^k)^2)

    Parameters
    ----------
    lineages : list of lineage dicts (from lineage_tensors)
    bounds_lfc : dict with keys "beta" and "sigma2_zeta", each a (lo, hi) tuple
    percentile : trimmed-mean percentile threshold (same as sizer/adder)

    Returns
    -------
    (ll_lfc, (beta_hat, sigma2_zeta_hat))  or  (-1e30, None) on failure
    """
    # Search bounds
    beta_lo, beta_hi = bounds_lfc["beta"]
    sigma2_lo, sigma2_hi = bounds_lfc["sigma2_zeta"]

    # Stage 1: 100 x 100 coarse grid
    beta_coarse = np.linspace(beta_lo, beta_hi, 100)
    # 100 log-spaced values in (sigma2_lo, sigma2_hi]; _s2_lo_safe avoids log(0),
    # and the max(...) ensures a valid range if sigma2_hi is very close to sigma2_lo.
    _s2_lo_safe = max(sigma2_lo, 1e-12)  # avoid log(0)
    sigma2_coarse = np.logspace(np.log10(_s2_lo_safe), np.log10(max(sigma2_hi, _s2_lo_safe * 1.01)), 100)

    def _eval(b, s2):
        contribs = _lfc_per_cell_contribs(lineages, b, s2)
        fin = contribs[np.isfinite(contribs)]
        if len(fin) == 0:
            return -1e30
        threshold = np.percentile(fin, percentile)
        above = fin[fin > threshold]
        return float(np.mean(above)) if len(above) > 0 else -1e30

    best_ll = -1e30
    best_beta = beta_coarse[0]
    best_sigma2 = sigma2_coarse[0]

    for b in beta_coarse:
        for s2 in sigma2_coarse:
            ll = _eval(b, s2)
            if ll > best_ll:
                best_ll = ll
                best_beta = b
                best_sigma2 = s2

    # Stage 2: 100 x 100 fine grid centered on Stage-1 peak (±1 coarse step, clipped)
    coarse_beta_step = (beta_hi - beta_lo) / 99.0
    coarse_log_sigma2_step = (np.log10(max(sigma2_hi, _s2_lo_safe * 1.01)) - np.log10(_s2_lo_safe)) / 99.0

    b_lo2 = max(beta_lo, best_beta - coarse_beta_step)
    b_hi2 = min(beta_hi, best_beta + coarse_beta_step)

    # Fine grid for sigma2: ±1 coarse step in log-space, clipped to bounds
    s_lo2 = max(_s2_lo_safe, best_sigma2 * 10**(-coarse_log_sigma2_step))
    s_hi2 = min(sigma2_hi, best_sigma2 * 10**(coarse_log_sigma2_step))
    s_hi2 = max(s_hi2, s_lo2 * (1 + 1e-10))  # ensure s_hi2 > s_lo2 for logspace

    beta_fine = np.linspace(b_lo2, b_hi2, 100)
    sigma2_fine = np.logspace(np.log10(s_lo2), np.log10(s_hi2), 100)

    for b in beta_fine:
        for s2 in sigma2_fine:
            ll = _eval(b, s2)
            if ll > best_ll:
                best_ll = ll
                best_beta = b
                best_sigma2 = s2

    if np.isfinite(best_ll) and best_ll > -1e20:
        return best_ll, (float(best_beta), float(best_sigma2))
    return -1e30, None


def fit_lfc_mle_run(
    all_datasets_lineages: List[List[Dict[str, torch.Tensor]]],
    bounds_lfc: Dict[str, Tuple[float, float]],
    percentile: float = 85.0,
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """
    Run-level MLE for the LFC hypothesis by pooling all lineages from all datasets.

    Each dataset's lineages were normalized independently, so the dimensionless
    LFC contributions (phi = alpha*T) are pooled across datasets for a single
    joint grid search.
    """
    all_lineages = [lin for ds_lins in all_datasets_lineages for lin in ds_lins]
    if not all_lineages:
        return -1e30, None
    return fit_lfc_mle_dataset(all_lineages, bounds_lfc, percentile=percentile)


# -----------------------------
# Misc
# -----------------------------
def infer_truth_from_name(path: str) -> str:
    name = Path(path).name.lower()
    if "adder" in name:
        return "adder"
    if "sizer" in name:
        return "sizer"
    if "lfc" in name:
        return "lfc"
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

def plot_pooled_dataset_overview(
    dataset_paths: list,
    names: list = None,
    *,
    out_path: str = "pooled_dataset_overview.png",
    alpha_cap: float = 50.0,
    bins: int = 40,
    clip_quantiles: tuple = (0.01, 0.99),
    dpi: int = 150,
    title_suffix: str = "",
) -> str:
    """
    Generate a multi-panel overview figure of pooled cell-level data
    from all datasets, in dimensionless (normalized) units.

    Returns the path to the saved figure.
    """
    colors = {"sizer": "steelblue", "adder": "darkorange", "unknown": "gray", "lfc": "tab:green"}

    # Collect pooled data per mechanism
    pooled = {
        "sizer": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "adder": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "unknown": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "lfc": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
    }

    n_cells_per_mech = {"sizer": 0, "adder": 0, "unknown": 0, "lfc": 0}

    if names is None:
        names = [Path(p).name for p in dataset_paths]

    print("\n" + "=" * 60)
    print("Pooled dataset overview — loading datasets...")

    for ds_path, ds_name in zip(dataset_paths, names):
        mech = infer_truth_from_name(ds_path)
        try:
            obs, gt_theta_u_list, _ids = load_observations_and_gt(ds_path)
            obs_n, U0, T0 = normalize_dataset(obs)
        except Exception as exc:
            print(f"  [WARN] Skipping {ds_name}: {exc}")
            continue

        L, G, _ = obs_n.shape

        # Flatten all cells (across lineages and generations) with validity check
        all_cells = obs_n.reshape(-1, 4)  # (L*G, 4)
        f_col = all_cells[:, 0]
        xb_col = all_cells[:, 1]
        xd_col = all_cells[:, 2]
        T_col = all_cells[:, 3]

        valid = (
            np.isfinite(T_col) & (T_col > 0) &
            np.isfinite(xb_col) & (xb_col > 0) &
            np.isfinite(xd_col) & (xd_col > 0)
        )
        T_v = T_col[valid]
        xb_v = xb_col[valid]
        xd_v = xd_col[valid]
        alpha_v = np.log(xd_v / xb_v) / T_v
        alpha_v = np.clip(alpha_v, 1e-8, alpha_cap)

        alpha_T_v = alpha_v * T_v
        pooled[mech]["T"].append(T_v)
        pooled[mech]["xb"].append(xb_v)
        pooled[mech]["xd"].append(xd_v)
        pooled[mech]["alpha"].append(alpha_v)
        pooled[mech]["alpha_T"].append(alpha_T_v)
        n_cells_per_mech[mech] += int(T_v.size)

        # GT parameters (per lineage, dimensionless)
        if gt_theta_u_list is not None:
            for entry in gt_theta_u_list:
                if not isinstance(entry, dict):
                    continue
                mu_u = entry.get("mu_u", np.nan)
                sigma_u = entry.get("sigma_u", np.nan)
                tau_u = entry.get("tau_u", np.nan)
                mu_u_dim = float(mu_u) / U0 if np.isfinite(float(mu_u)) else np.nan
                sigma_u_dim = float(sigma_u) / U0 if np.isfinite(float(sigma_u)) else np.nan
                tau_u_dim = float(tau_u) / T0 if np.isfinite(float(tau_u)) else np.nan
                # For adder: scale by 2 (matching convention from plot_fpt_distribution_comparison_from_FPTs)
                if mech == "adder":
                    mu_u_dim = 2.0 * mu_u_dim if np.isfinite(mu_u_dim) else np.nan
                    sigma_u_dim = 2.0 * sigma_u_dim if np.isfinite(sigma_u_dim) else np.nan
                pooled[mech]["gt_mu_u"].append(mu_u_dim)
                pooled[mech]["gt_sigma_u"].append(sigma_u_dim)
                pooled[mech]["gt_tau_u"].append(tau_u_dim)

        print(f"  Loaded '{ds_name}' [{mech}]: {T_v.size} cells, U0={U0:.4g}, T0={T0:.4g}")

    print(f"Cells per mechanism: sizer={n_cells_per_mech['sizer']}, adder={n_cells_per_mech['adder']}, unknown={n_cells_per_mech['unknown']}")
    print("=" * 60)

    # Concatenate pooled arrays
    for mech in pooled:
        for key in pooled[mech]:
            arr_list = pooled[mech][key]
            if len(arr_list) > 0:
                pooled[mech][key] = np.concatenate([np.atleast_1d(np.asarray(a, dtype=float)) for a in arr_list])
            else:
                pooled[mech][key] = np.array([], dtype=float)

    def _clip(arr, q=clip_quantiles):
        arr = arr[np.isfinite(arr)]
        if arr.size < 2:
            return arr
        lo, hi = np.quantile(arr, [q[0], q[1]])
        return np.clip(arr, lo, hi)

    def _stats_label(arr, label):
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return f"{label}: (no data)"
        return f"{label}: μ={np.mean(arr):.3g}, med={np.median(arr):.3g}, N={arr.size}"

    def _panel(ax, key, title, xlabel, *, mechs=("sizer", "adder", "unknown"), is_gt=False):
        has_data = False
        for mech in mechs:
            raw = pooled[mech][key]
            raw = raw[np.isfinite(raw)]
            if raw.size == 0:
                continue
            x = _clip(raw)
            if x.size == 0:
                continue
            has_data = True
            ax.hist(x, bins=bins, density=True, alpha=0.45,
                    color=colors[mech], edgecolor="black", linewidth=0.5,
                    label=mech.capitalize())
        if not has_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        # Stats annotations
        text_y = 0.97
        for mech in mechs:
            raw = pooled[mech][key]
            raw = raw[np.isfinite(raw)]
            lbl = _stats_label(raw, mech.capitalize())
            ax.text(0.02, text_y, lbl, transform=ax.transAxes, fontsize=7,
                    verticalalignment="top",
                    bbox=dict(boxstyle="round", facecolor=colors[mech], alpha=0.2))
            text_y -= 0.12

    def _cdf_panel(ax, key, title, xlabel, *, mechs=("sizer", "adder", "unknown")):
        for mech in mechs:
            raw = pooled[mech][key]
            raw = raw[np.isfinite(raw)]
            if raw.size == 0:
                continue
            x = np.sort(_clip(raw))
            y = np.arange(1, x.size + 1) / x.size
            ax.plot(x, y, label=mech.capitalize(), color=colors[mech], linewidth=2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Cumulative Probability", fontsize=10)
        ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    def _scatter2d_panel(ax, key_x, key_y, title, xlabel, ylabel, *, mechs=("sizer", "adder", "unknown")):
        """2-D density panel: hexbin per mechanism, overlaid with transparency."""
        has_data = False
        for mech in mechs:
            raw_x = pooled[mech][key_x]
            raw_y = pooled[mech][key_y]
            mask = np.isfinite(raw_x) & np.isfinite(raw_y)
            raw_x = raw_x[mask]
            raw_y = raw_y[mask]
            if raw_x.size == 0:
                continue
            x = _clip(raw_x)
            y = _clip(raw_y)
            if x.size == 0 or y.size == 0:
                continue
            has_data = True
            ax.hexbin(x, y, gridsize=30, alpha=0.5, cmap=(
                "Blues" if mech == "sizer" else "Oranges" if mech == "adder" else "Greys"
            ), label=mech.capitalize(), mincnt=1)
        if not has_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig, axes = plt.subplots(3, 3, figsize=(21, 15))

    _panel(axes[0, 0], "T", "T (FPT) — PDF", "T (dimensionless)")
    _cdf_panel(axes[0, 1], "T", "T (FPT) — CDF", "T (dimensionless)")
    _panel(axes[0, 2], "xd", r"$x_d$ distribution", r"$x_d$ (dimensionless)")
    _panel(axes[1, 0], "xb", r"$x_b$ distribution", r"$x_b$ (dimensionless)")
    _panel(axes[1, 1], "alpha", r"$\alpha$ distribution", r"$\alpha$ (dimensionless)")
    _scatter2d_panel(
        axes[1, 2], "alpha_T", "xb",
        r"$\alpha \cdot T$ vs $x_b$",
        r"$\alpha \cdot T$ (dimensionless)",
        r"$x_b$ (dimensionless)",
    )

    mu_title = r"$\mu_u$ GT distribution (Adder shown as $2\mu_u$)"
    sig_title = r"$\sigma_u$ GT distribution (Adder shown as $2\sigma_u$)"
    tau_title = r"$\tau_u$ GT distribution"
    _panel(axes[2, 0], "gt_mu_u", mu_title, r"$\mu_u$ / $2\mu_u$ (dimensionless)", is_gt=True)
    _panel(axes[2, 1], "gt_sigma_u", sig_title, r"$\sigma_u$ / $2\sigma_u$ (dimensionless)", is_gt=True)
    _panel(axes[2, 2], "gt_tau_u", tau_title, r"$\tau_u$ (dimensionless)", is_gt=True)

    fig.suptitle(
        "Pooled Dataset Overview — all values in dimensionless (normalized) units\n"
        f"GT panels: Adder shown as 2·μ_u and 2·σu{title_suffix}",
        fontsize=15, fontweight="bold", y=0.995
    )
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved pooled overview figure to: {out_path}")
    return out_path


def plot_pooled_dataset_overview_physical(
    dataset_paths: list,
    names: list = None,
    *,
    out_path: str = "pooled_dataset_overview_physical.png",
    alpha_cap: float = 50.0,
    bins: int = 40,
    clip_quantiles: tuple = (0.01, 0.99),
    dpi: int = 150,
    title_suffix: str = "",
) -> str:
    """
    Generate a multi-panel overview figure of pooled cell-level data
    from all datasets, in physical (un-normalized) units.

    Returns the path to the saved figure.
    """
    colors = {"sizer": "steelblue", "adder": "darkorange", "unknown": "gray", "lfc": "tab:green"}

    # Collect pooled data per mechanism
    pooled = {
        "sizer": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "adder": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "unknown": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "lfc": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
    }

    n_cells_per_mech = {"sizer": 0, "adder": 0, "unknown": 0, "lfc": 0}

    if names is None:
        names = [Path(p).name for p in dataset_paths]

    print("\n" + "=" * 60)
    print("Pooled dataset overview (physical units) — loading datasets...")

    for ds_path, ds_name in zip(dataset_paths, names):
        mech = infer_truth_from_name(ds_path)
        try:
            obs, gt_theta_u_list, _ids = load_observations_and_gt(ds_path)
        except Exception as exc:
            print(f"  [WARN] Skipping {ds_name}: {exc}")
            continue

        L, G, _ = obs.shape

        # Flatten all cells (across lineages and generations) with validity check
        all_cells = obs.reshape(-1, 4)  # (L*G, 4)
        f_col = all_cells[:, 0]
        xb_col = all_cells[:, 1]
        xd_col = all_cells[:, 2]
        T_col = all_cells[:, 3]

        valid = (
            np.isfinite(T_col) & (T_col > 0) &
            np.isfinite(xb_col) & (xb_col > 0) &
            np.isfinite(xd_col) & (xd_col > 0)
        )
        T_v = T_col[valid]
        xb_v = xb_col[valid]
        xd_v = xd_col[valid]
        alpha_v = np.log(xd_v / xb_v) / T_v
        alpha_v = np.clip(alpha_v, 1e-8, alpha_cap)

        alpha_T_v = alpha_v * T_v
        pooled[mech]["T"].append(T_v)
        pooled[mech]["xb"].append(xb_v)
        pooled[mech]["xd"].append(xd_v)
        pooled[mech]["alpha"].append(alpha_v)
        pooled[mech]["alpha_T"].append(alpha_T_v)
        n_cells_per_mech[mech] += int(T_v.size)

        # GT parameters (per lineage, physical units)
        if gt_theta_u_list is not None:
            for entry in gt_theta_u_list:
                if not isinstance(entry, dict):
                    continue
                mu_u = entry.get("mu_u", np.nan)
                sigma_u = entry.get("sigma_u", np.nan)
                tau_u = entry.get("tau_u", np.nan)
                mu_u_f = float(mu_u)
                sigma_u_f = float(sigma_u)
                tau_u_f = float(tau_u)
                mu_u_phys = mu_u_f if np.isfinite(mu_u_f) else np.nan
                sigma_u_phys = sigma_u_f if np.isfinite(sigma_u_f) else np.nan
                tau_u_phys = tau_u_f if np.isfinite(tau_u_f) else np.nan
                # For adder: scale by 2 (matching convention from plot_fpt_distribution_comparison_from_FPTs)
                if mech == "adder":
                    mu_u_phys = 2.0 * mu_u_phys if np.isfinite(mu_u_phys) else np.nan
                    sigma_u_phys = 2.0 * sigma_u_phys if np.isfinite(sigma_u_phys) else np.nan
                pooled[mech]["gt_mu_u"].append(mu_u_phys)
                pooled[mech]["gt_sigma_u"].append(sigma_u_phys)
                pooled[mech]["gt_tau_u"].append(tau_u_phys)

        print(f"  Loaded '{ds_name}' [{mech}]: {T_v.size} cells (physical units)")

    print(f"Cells per mechanism: sizer={n_cells_per_mech['sizer']}, adder={n_cells_per_mech['adder']}, unknown={n_cells_per_mech['unknown']}")
    print("=" * 60)

    # Concatenate pooled arrays
    for mech in pooled:
        for key in pooled[mech]:
            arr_list = pooled[mech][key]
            if len(arr_list) > 0:
                pooled[mech][key] = np.concatenate([np.atleast_1d(np.asarray(a, dtype=float)) for a in arr_list])
            else:
                pooled[mech][key] = np.array([], dtype=float)

    def _clip(arr, q=clip_quantiles):
        arr = arr[np.isfinite(arr)]
        if arr.size < 2:
            return arr
        lo, hi = np.quantile(arr, [q[0], q[1]])
        return np.clip(arr, lo, hi)

    def _stats_label(arr, label):
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return f"{label}: (no data)"
        return f"{label}: μ={np.mean(arr):.3g}, med={np.median(arr):.3g}, N={arr.size}"

    def _panel(ax, key, title, xlabel, *, mechs=("sizer", "adder", "unknown"), is_gt=False):
        has_data = False
        for mech in mechs:
            raw = pooled[mech][key]
            raw = raw[np.isfinite(raw)]
            if raw.size == 0:
                continue
            x = _clip(raw)
            if x.size == 0:
                continue
            has_data = True
            ax.hist(x, bins=bins, density=True, alpha=0.45,
                    color=colors[mech], edgecolor="black", linewidth=0.5,
                    label=mech.capitalize())
        if not has_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        # Stats annotations
        text_y = 0.97
        for mech in mechs:
            raw = pooled[mech][key]
            raw = raw[np.isfinite(raw)]
            lbl = _stats_label(raw, mech.capitalize())
            ax.text(0.02, text_y, lbl, transform=ax.transAxes, fontsize=7,
                    verticalalignment="top",
                    bbox=dict(boxstyle="round", facecolor=colors[mech], alpha=0.2))
            text_y -= 0.12

    def _cdf_panel(ax, key, title, xlabel, *, mechs=("sizer", "adder", "unknown")):
        for mech in mechs:
            raw = pooled[mech][key]
            raw = raw[np.isfinite(raw)]
            if raw.size == 0:
                continue
            x = np.sort(_clip(raw))
            y = np.arange(1, x.size + 1) / x.size
            ax.plot(x, y, label=mech.capitalize(), color=colors[mech], linewidth=2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Cumulative Probability", fontsize=10)
        ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    def _scatter2d_panel(ax, key_x, key_y, title, xlabel, ylabel, *, mechs=("sizer", "adder", "unknown")):
        """2-D density panel: hexbin per mechanism, overlaid with transparency."""
        has_data = False
        for mech in mechs:
            raw_x = pooled[mech][key_x]
            raw_y = pooled[mech][key_y]
            mask = np.isfinite(raw_x) & np.isfinite(raw_y)
            raw_x = raw_x[mask]
            raw_y = raw_y[mask]
            if raw_x.size == 0:
                continue
            x = _clip(raw_x)
            y = _clip(raw_y)
            if x.size == 0 or y.size == 0:
                continue
            has_data = True
            ax.hexbin(x, y, gridsize=30, alpha=0.5, cmap=(
                "Blues" if mech == "sizer" else "Oranges" if mech == "adder" else "Greys"
            ), label=mech.capitalize(), mincnt=1)
        if not has_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig, axes = plt.subplots(3, 3, figsize=(21, 15))

    _panel(axes[0, 0], "T", "T (FPT) — PDF", "T (physical units)")
    _cdf_panel(axes[0, 1], "T", "T (FPT) — CDF", "T (physical units)")
    _panel(axes[0, 2], "xd", r"$x_d$ distribution", r"$x_d$ (physical units)")
    _panel(axes[1, 0], "xb", r"$x_b$ distribution", r"$x_b$ (physical units)")
    _panel(axes[1, 1], "alpha", r"$\alpha$ distribution", r"$\alpha$ (physical units)")
    _scatter2d_panel(
        axes[1, 2], "alpha_T", "xb",
        r"$\alpha \cdot T$ vs $x_b$",
        r"$\alpha \cdot T$ (physical units)",
        r"$x_b$ (physical units)",
    )

    mu_title = r"$\mu_u$ GT distribution (Adder shown as $2\mu_u$)"
    sig_title = r"$\sigma_u$ GT distribution (Adder shown as $2\sigma_u$)"
    tau_title = r"$\tau_u$ GT distribution"
    _panel(axes[2, 0], "gt_mu_u", mu_title, r"$\mu_u$ / $2\mu_u$ (physical units)", is_gt=True)
    _panel(axes[2, 1], "gt_sigma_u", sig_title, r"$\sigma_u$ / $2\sigma_u$ (physical units)", is_gt=True)
    _panel(axes[2, 2], "gt_tau_u", tau_title, r"$\tau_u$ (physical units)", is_gt=True)

    fig.suptitle(
        "Pooled Dataset Overview — all values in physical units\n"
        f"GT panels: Adder shown as 2·μ_u and 2·σ_u{title_suffix}",
        fontsize=15, fontweight="bold", y=0.995
    )
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved pooled overview figure (physical units) to: {out_path}")
    return out_path


def plot_loglik_contours_around_mle_per_dataset(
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
    grid_n: int = 35,
    frac_mu: float = 0.35,
    frac_sigma: float = 0.35,
    frac_tau_log: float = 0.7,   # multiplicative range: tau * exp(±frac_tau_log)
    alpha_cap: float = 50.0,
    batch_size: int = 200000,
    levels: int = 25,
    plot_delta_ll: bool = True,  # plot LL - LL(MLE) for readability
    outdirName: str = "summary_plots_dataset_level",
    percentile: float = 85.0,
    normalize_per_lineage: bool = False,
) -> str:
    """
    For EACH dataset (no pooled figure), create contour maps of the dataset log-likelihood
    around the MLE, for both mechanisms (sizer/adder) in a single 2x3 figure.

    Figure layout (2 rows x 3 columns):
      Row 0 (sizer) / Row 1 (adder):
        col 0: vary (mu, tau), fix sigma at MLE
        col 1: vary (mu, sigma), fix tau at MLE
        col 2: vary (tau, sigma), fix mu at MLE

    The likelihood is computed using the same surrogate-based generalized-gamma FPT likelihood:
      ll = sum_lineages [ ll0 + sum_k log f_FPT(Tk | features(theta_u)) ]  [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)

    Saves:
      <save_dir>/<dataset_name>/loglik_contours.png

    Notes:
      - Uses theta_hat_{hyp} from results_csv_path, which are dimensionless (fit on normalized data). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
      - Evaluates loglik on a grid; this can be compute-heavy for large datasets.
        Reduce grid_n (e.g., 25) if needed.
    """
    import os
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # --------- Load results CSV (one row per dataset expected) ---------
    df = pd.read_csv(results_csv_path).copy()
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), outdirName)
    os.makedirs(save_dir, exist_ok=True)

    # dataset naming / path mapping
    if names is None:
        names = [Path(p).name for p in datasets]
    if len(names) != len(datasets):
        raise ValueError("--names must have the same length as --datasets.")
    path_by_name = {n: p for n, p in zip(names, datasets)}

    # required columns
    need = {
        "dataset",
        "mu_hat_sizer", "tau_hat_sizer", "sigma_hat_sizer",
        "mu_hat_adder", "tau_hat_adder", "sigma_hat_adder",
    }
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Results CSV missing required columns: {sorted(missing)}")

    df["dataset"] = df["dataset"].astype(str)
    # keep first if duplicates
    df = df.drop_duplicates(subset=["dataset"], keep="first")

    # --------- Load surrogates once ---------
    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    dev = torch.device(device)
    dtype = torch.get_default_dtype()

    # --------- Helpers: build "dataset stats" for fast LL evaluation ---------
    def _dataset_stats(lineages: list[dict], hyp: str):
        """
        Precompute tensors that are independent of theta_u, so we can evaluate LL(theta_u)
        without re-looping lineages each time.

        Returns a dict with:
          y0s (L,), Tk (M,), u0_prev (M,), xb_k (M,), alpha_k (M,)
        where M is total number of cycles contributing FPT terms across all lineages.
        """
        y0_list = []
        Tk_all = []
        u0_all = []
        xb_all = []
        alpha_all = []

        for lin in lineages:
            xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]

            y0 = xd[0] if hyp == "sizer" else delta[0]
            y0_list.append(y0)

            # FPT terms start at k=1
            if xb.numel() >= 2:
                u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
                xb_k = xb[1:]
                alpha_k = alpha[1:]
                Tk = T[1:]
                Tk_all.append(Tk)
                u0_all.append(u0_prev)
                xb_all.append(xb_k)
                alpha_all.append(alpha_k)

        if len(y0_list) == 0:
            return None

        y0s = torch.stack(y0_list)

        if len(Tk_all) == 0:
            Tk = torch.empty((0,), device=dev, dtype=dtype)
            u0_prev = torch.empty((0,), device=dev, dtype=dtype)
            xb_k = torch.empty((0,), device=dev, dtype=dtype)
            alpha_k = torch.empty((0,), device=dev, dtype=dtype)
        else:
            Tk = torch.cat(Tk_all, dim=0)
            u0_prev = torch.cat(u0_all, dim=0)
            xb_k = torch.cat(xb_all, dim=0)
            alpha_k = torch.cat(alpha_all, dim=0)

        return {"y0s": y0s, "Tk": Tk, "u0_prev": u0_prev, "xb_k": xb_k, "alpha_k": alpha_k}

    def _loglik_from_stats(theta: tuple[float, float, float], hyp: str, stats: dict, surrogate: SurrogateGengamma):
        """
        Compute trimmed mean above P-th percentile of per-cell log-likelihood contributions given precomputed stats.
        """
        mu, tau, sig = theta
        mu_t = torch.tensor(float(mu), device=dev, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=dev, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=dev, dtype=dtype)

        y0s = stats["y0s"]
        ll0_parts = normal_logpdf(y0s, mu_t, sig_t)  # per-lineage initial terms

        Tk = stats["Tk"]
        if Tk.numel() == 0:
            contribs_np = ll0_parts.detach().cpu().numpy()
            contribs_np = contribs_np[np.isfinite(contribs_np)]
            if len(contribs_np) == 0:
                return -1e30
            min_ll = np.percentile(contribs_np, percentile)
            above = contribs_np[contribs_np > min_ll]
            if len(above) == 0:
                return -1e30
            return float(np.mean(above))

        u0_prev = stats["u0_prev"]
        xb_k = stats["xb_k"]
        alpha_k = stats["alpha_k"]

        eps = 1e-12
        # Features: raw + logs (12 dims), same as your likelihood code. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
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

        ll_fpt_parts = []
        M = feats.shape[0]

        with torch.no_grad():
            for start in range(0, M, int(batch_size)):
                end = min(M, start + int(batch_size))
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
                ll_fpt_parts.append(ll_fpt)

        ll_fpt_all = torch.cat(ll_fpt_parts, dim=0)
        all_contribs = torch.cat([ll0_parts, ll_fpt_all], dim=0)
        contribs_np = all_contribs.detach().cpu().numpy()
        contribs_np = contribs_np[np.isfinite(contribs_np)]
        if len(contribs_np) == 0:
            return -1e30
        min_ll = np.percentile(contribs_np, percentile)
        above = contribs_np[contribs_np > min_ll]
        if len(above) == 0:
            return -1e30
        return float(np.mean(above))

    # --------- Grid constructors around MLE ---------
    def _lin_grid(center: float, frac: float, floor: float = 1e-6):
        c = max(float(center), floor)
        lo = max(c * (1.0 - frac), floor)
        hi = max(c * (1.0 + frac), lo * 1.01)
        return np.linspace(lo, hi, int(grid_n))

    def _tau_grid(center: float, frac_log: float, floor: float = 1e-6):
        c = max(float(center), floor)
        lo = max(c * np.exp(-frac_log), floor)
        hi = max(c * np.exp(+frac_log), lo * 1.01)
        # log-spaced is more natural for time-scales
        return np.exp(np.linspace(np.log(lo), np.log(hi), int(grid_n)))

    def _lfc_loglik_eval_local(beta, sigma2_zeta, lfc_data_dict):
        return _lfc_loglik_eval(beta, sigma2_zeta, lfc_data_dict, percentile=percentile)

    # --------- Plot combined 3x3 figure (sizer row 0, adder row 1, LFC row 2) ---------
    def _plot_combined(ds_name: str,
                       stats_s: dict, theta_hat_s: tuple[float, float, float], ok_s: bool,
                       stats_a: dict, theta_hat_a: tuple[float, float, float], ok_a: bool,
                       lfc_data: dict | None, theta_hat_lfc: tuple[float, float] | None, ok_lfc: bool,
                       out_path: str):
        _pct_int = int(round(percentile))
        fig, axes = plt.subplots(3, 3, figsize=(17.2, 15.6), constrained_layout=True)

        for row_idx, (hyp, stats, theta_hat, ok) in enumerate([
            ("sizer", stats_s, theta_hat_s, ok_s),
            ("adder", stats_a, theta_hat_a, ok_a),
        ]):
            if not ok:
                for col in range(3):
                    axes[row_idx, col].set_visible(False)
                continue

            mu0, tau0, sig0 = theta_hat
            surrogate = sur_sizer if hyp == "sizer" else sur_adder
            ll0 = _loglik_from_stats(theta_hat, hyp, stats, surrogate)

            # Parameter grids
            mu_grid = _lin_grid(mu0, frac_mu, floor=1e-6)
            sig_grid = _lin_grid(sig0, frac_sigma, floor=1e-6)
            tau_grid = _tau_grid(tau0, frac_tau_log, floor=1e-6)

            def eval_grid(xvals, yvals, mode: str, _mu0=mu0, _tau0=tau0, _sig0=sig0,
                          _hyp=hyp, _stats=stats, _sur=surrogate, _ll0=ll0):
                X, Y = np.meshgrid(xvals, yvals, indexing="xy")
                Z = np.zeros_like(X, dtype=float)
                for i in range(X.shape[0]):
                    for j in range(X.shape[1]):
                        if mode == "mu_tau":
                            th = (X[i, j], Y[i, j], _sig0)
                        elif mode == "mu_sig":
                            th = (X[i, j], _tau0, Y[i, j])
                        elif mode == "tau_sig":
                            th = (_mu0, X[i, j], Y[i, j])
                        else:
                            raise ValueError("bad mode")
                        Z[i, j] = _loglik_from_stats(th, _hyp, _stats, _sur)
                if plot_delta_ll:
                    Z = Z - _ll0
                return X, Y, Z

            cbar_label = (f"Δ P{_pct_int} log-likelihood (LL - LL_MLE)"
                          if plot_delta_ll else f"P{_pct_int} log-likelihood")

            # col 0: (mu, tau) vary; sigma fixed
            X, Y, Z = eval_grid(mu_grid, tau_grid, "mu_tau")
            cs = axes[row_idx, 0].contourf(X, Y, Z, levels=levels)
            axes[row_idx, 0].plot([mu0], [tau0], "k*", ms=10, label="MLE")
            axes[row_idx, 0].set_xlabel("mu_u (dimensionless)")
            axes[row_idx, 0].set_ylabel("tau_u (dimensionless)")
            axes[row_idx, 0].set_title(f"{hyp}: (mu, tau) vary; sigma={sig0:.3g}")
            axes[row_idx, 0].grid(alpha=0.25, linestyle="--")
            axes[row_idx, 0].legend(frameon=False, loc="best")
            fig.colorbar(cs, ax=axes[row_idx, 0]).set_label(cbar_label)

            # col 1: (mu, sigma) vary; tau fixed
            X, Y, Z = eval_grid(mu_grid, sig_grid, "mu_sig")
            cs2 = axes[row_idx, 1].contourf(X, Y, Z, levels=levels)
            axes[row_idx, 1].plot([mu0], [sig0], "k*", ms=10, label="MLE")
            axes[row_idx, 1].set_xlabel("mu_u (dimensionless)")
            axes[row_idx, 1].set_ylabel("sigma_u (dimensionless)")
            axes[row_idx, 1].set_title(f"{hyp}: (mu, sigma) vary; tau={tau0:.3g}")
            axes[row_idx, 1].grid(alpha=0.25, linestyle="--")
            axes[row_idx, 1].legend(frameon=False, loc="best")
            fig.colorbar(cs2, ax=axes[row_idx, 1]).set_label(cbar_label)

            # col 2: (tau, sigma) vary; mu fixed
            X, Y, Z = eval_grid(tau_grid, sig_grid, "tau_sig")
            cs3 = axes[row_idx, 2].contourf(X, Y, Z, levels=levels)
            axes[row_idx, 2].plot([tau0], [sig0], "k*", ms=10, label="MLE")
            axes[row_idx, 2].set_xlabel("tau_u (dimensionless)")
            axes[row_idx, 2].set_ylabel("sigma_u (dimensionless)")
            axes[row_idx, 2].set_title(f"{hyp}: (tau, sigma) vary; mu={mu0:.3g}")
            axes[row_idx, 2].grid(alpha=0.25, linestyle="--")
            axes[row_idx, 2].legend(frameon=False, loc="best")
            fig.colorbar(cs3, ax=axes[row_idx, 2]).set_label(cbar_label)

        # Row 2: LFC contour (beta vs sigma2_zeta)
        axes[2, 1].set_visible(False)
        axes[2, 2].set_visible(False)
        if ok_lfc and lfc_data is not None and theta_hat_lfc is not None:
            beta0, sigma2_0 = theta_hat_lfc
            ll0_lfc = _lfc_loglik_eval_local(beta0, sigma2_0, lfc_data)
            cbar_label_lfc = (f"Δ P{_pct_int} log-likelihood (LL - LL_MLE)"
                              if plot_delta_ll else f"P{_pct_int} log-likelihood")
            beta_grid = _lin_grid(max(beta0, 1e-3), frac_mu, floor=1e-6)
            # Start grid near zero so MLE is always inside even when sigma2_0 ≈ 0.
            # Upper bound: at least frac_sigma above MLE, at least +0.1 absolute headroom,
            # and at least 1e-10 so the range is non-trivially wide.
            _s2_lo = 1e-12
            _s2_hi = max(sigma2_0 * (1.0 + frac_sigma), sigma2_0 + 0.1, _s2_lo * 100)
            sigma2_grid = np.linspace(_s2_lo, _s2_hi, int(grid_n))
            X_lfc, Y_lfc = np.meshgrid(beta_grid, sigma2_grid, indexing="xy")
            Z_lfc = np.zeros_like(X_lfc, dtype=float)
            for i in range(X_lfc.shape[0]):
                for j in range(X_lfc.shape[1]):
                    Z_lfc[i, j] = _lfc_loglik_eval_local(X_lfc[i, j], Y_lfc[i, j], lfc_data)
            if plot_delta_ll:
                Z_lfc = Z_lfc - ll0_lfc
            # Save Z_lfc grid to CSV for inspection
            _lfc_csv_path = os.path.join(os.path.dirname(out_path), "lfc_contour_grid.csv")
            _lfc_df = pd.DataFrame({
                "beta": X_lfc.ravel(),
                "sigma2_zeta": Y_lfc.ravel(),
                "Z_lfc": Z_lfc.ravel(),
            })
            
            # ── LFC subplot: restrict axes and colormap to the region where Z_lfc ∈ [-1, 0] ──
            _z_lfc_finite = Z_lfc[np.isfinite(Z_lfc)]
            
            # Find the beta/sigma2 ranges where at least one grid value is in [-1, 0]
            _mask = (Z_lfc >= -1.0) & (Z_lfc <= 0.0)  # shape: (n_sigma2, n_beta)
            
            if _mask.any():
                # Indices along each axis where the mask is satisfied
                _row_idx, _col_idx = np.where(_mask)
                _beta_min   = float(X_lfc[_row_idx, _col_idx].min())
                _beta_max   = float(X_lfc[_row_idx, _col_idx].max())
                _sig2_min   = float(Y_lfc[_row_idx, _col_idx].min())
                _sig2_max   = float(Y_lfc[_row_idx, _col_idx].max())
            else:
                # Fallback: use full grid range
                _beta_min, _beta_max = float(X_lfc.min()), float(X_lfc.max())
                _sig2_min, _sig2_max = float(Y_lfc.min()), float(Y_lfc.max())
            
            # Clip colormap and levels to [-1, 0]
            _vmin_lfc   = -1.0
            _vmax_lfc   =  0.0
            _levels_lfc = np.linspace(_vmin_lfc, _vmax_lfc, 60)
            
            cs_lfc = axes[2, 0].contourf(
                X_lfc, Y_lfc, Z_lfc,
                levels=_levels_lfc,
                vmin=_vmin_lfc, vmax=_vmax_lfc,
                extend="min",          # values < -1 get the lowest color, not blank
            )
            # Zoom axes into the meaningful region
            axes[2, 0].set_xlim(_beta_min, _beta_max)
            axes[2, 0].set_ylim(_sig2_min, _sig2_max)
            
            axes[2, 0].plot([beta0], [sigma2_0], "k*", ms=10, label="MLE")
            axes[2, 0].set_xlabel("β (LFC slope)")
            axes[2, 0].set_ylabel("σ²_ζ (LFC variance)")
            axes[2, 0].set_title(f"LFC: (β, σ²_ζ) contour around MLE")
            axes[2, 0].grid(alpha=0.25, linestyle="--")
            axes[2, 0].legend(frameon=False, loc="best")
            fig.colorbar(cs_lfc, ax=axes[2, 0]).set_label(cbar_label_lfc)
        else:
            axes[2, 0].set_visible(False)

        fig.suptitle(f"{ds_name} — P{_pct_int} log-likelihood contours around MLE", fontsize=13)
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)

    # --------- Iterate datasets (NO pooled output) ---------
    for ds_name in names:
        if ds_name not in path_by_name:
            continue

        # Find row
        row = df[df["dataset"] == str(ds_name)]
        if len(row) == 0:
            continue
        row = row.iloc[0]

        # Load dataset and normalize (dimensionless), then build lineage tensors
        ds_path = path_by_name[ds_name]
        obs, _gt, _ids = load_observations_and_gt(ds_path)

        lineages = []
        if normalize_per_lineage:
            for i in range(obs.shape[0]):
                try:
                    obs_n_lin, _U0_lin, _T0_lin = normalize_dataset(obs[i : i + 1])
                except ValueError:
                    continue
                lin = lineage_tensors(obs_n_lin[0], device=dev, alpha_cap=float(alpha_cap))
                if lin:
                    lineages.append(lin)
        else:
            obs_n, _U0, _T0 = normalize_dataset(obs)
            for i in range(obs_n.shape[0]):
                lin = lineage_tensors(obs_n[i], device=dev, alpha_cap=float(alpha_cap))
                if lin:
                    lineages.append(lin)
        if len(lineages) == 0:
            continue

        # Precompute stats per mechanism
        stats_s = _dataset_stats(lineages, "sizer")
        stats_a = _dataset_stats(lineages, "adder")
        if stats_s is None or stats_a is None:
            continue

        # MLE theta for each mechanism (dimensionless)
        mu_s = float(row["mu_hat_sizer"])
        tau_s = float(row["tau_hat_sizer"])
        sig_s = float(row["sigma_hat_sizer"])

        mu_a = float(row["mu_hat_adder"])
        tau_a = float(row["tau_hat_adder"])
        sig_a = float(row["sigma_hat_adder"])

        ok_s = np.isfinite(mu_s) and np.isfinite(tau_s) and np.isfinite(sig_s) and tau_s > 0 and sig_s > 0 and mu_s > 0
        ok_a = np.isfinite(mu_a) and np.isfinite(tau_a) and np.isfinite(sig_a) and tau_a > 0 and sig_a > 0 and mu_a > 0

        # LFC MLE parameters
        beta_lfc = float(row["beta_hat_lfc"]) if "beta_hat_lfc" in row.index else np.nan
        sigma2_lfc = float(row["sigma2_zeta_hat_lfc"]) if "sigma2_zeta_hat_lfc" in row.index else np.nan
        ok_lfc = np.isfinite(beta_lfc) and np.isfinite(sigma2_lfc) and sigma2_lfc > 0
        lfc_data = _build_lfc_data(lineages) if ok_lfc else None

        if not ok_s and not ok_a and not ok_lfc:
            continue

        # Output folder per dataset (NOT pooled)
        def _safe_name(s: str) -> str:
            return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))
        out_dir = os.path.join(save_dir, _safe_name(ds_name))
        os.makedirs(out_dir, exist_ok=True)

        # Plot combined 3x3 figure (sizer row 0, adder row 1, LFC row 2)
        _plot_combined(
            ds_name=ds_name,
            stats_s=stats_s, theta_hat_s=(mu_s, tau_s, sig_s), ok_s=ok_s,
            stats_a=stats_a, theta_hat_a=(mu_a, tau_a, sig_a), ok_a=ok_a,
            lfc_data=lfc_data, theta_hat_lfc=((beta_lfc, sigma2_lfc) if ok_lfc else None), ok_lfc=ok_lfc,
            out_path=os.path.join(out_dir, "loglik_contours.png"),
        )

    return save_dir


def plot_model_comparison(df: pd.DataFrame, plot_dir: str, dpi: int = 150) -> None:
    """Generate three model-comparison figures from the per-dataset log-likelihood CSV.

    Figures saved to plot_dir:
      A – ll_grouped_bar.png   : grouped bar chart (one bar group per dataset, one bar per model)
      B – ll_delta_heatmap.png : ΔLL heatmap (rows=datasets, cols=models, cell=ll_model − max)
      C – ll_rank_lines.png    : rank-lines / bump chart (x=models, y=rank 1=best, inverted)
    """
    _models = ["sizer", "adder", "lfc", "fptd", "gamma", "gaussian", "lognormal", "lognormal_lasso_C", "lognormal_ols_C", "lognormal_reduced", "gengamma_ols"]
    _ll_cols = [f"ll_{m}" for m in _models]

    if "dataset" not in df.columns:
        return

    _present_cols = [c for c in _ll_cols if c in df.columns]
    _present_models = [m for m, c in zip(_models, _ll_cols) if c in df.columns]

    if not _present_cols:
        return

    _df = df[df["dataset"].notna()].copy()
    for c in _present_cols:
        _df[c] = pd.to_numeric(_df[c], errors="coerce")
    _df = _df.dropna(subset=_present_cols, how="all").reset_index(drop=True)
    if len(_df) == 0:
        return

    os.makedirs(plot_dir, exist_ok=True)

    _datasets = list(_df["dataset"].astype(str))
    _n_ds = len(_datasets)
    _n_m = len(_present_models)

    _palette = [
        "tab:blue", "tab:orange", "tab:green", "tab:red",
        "tab:purple", "tab:brown", "tab:pink", "tab:cyan", "tab:olive", "teal",
        "tab:gray",
    ]
    _model_colors = {m: _palette[i % len(_palette)] for i, m in enumerate(_present_models)}

    # ------------------------------------------------------------------ #
    # Figure A – Grouped bar chart                                        #
    # ------------------------------------------------------------------ #
    _bar_width = 0.8 / _n_m
    _x = np.arange(_n_ds)

    fig_a, ax_a = plt.subplots(figsize=(max(10, _n_ds * 1.2), 5))
    for i, (m, col) in enumerate(zip(_present_models, _present_cols)):
        _vals = _df[col].values.astype(float)
        _offsets = _x - 0.4 + _bar_width * (i + 0.5)
        ax_a.bar(_offsets, _vals, width=_bar_width * 0.9, label=m, color=_model_colors[m])
    ax_a.set_xticks(_x)
    ax_a.set_xticklabels(_datasets, rotation=45, ha="right", fontsize=8)
    ax_a.set_xlabel("Dataset")
    ax_a.set_ylabel("Average log-likelihood")
    ax_a.set_title("Dataset-level average log-likelihood by model")
    #ax_a.legend(frameon=False)
    
    ax_a.legend(
        bbox_to_anchor=(1.02, 1.0),   # anchor point just outside the right edge
        loc="upper left",              # legend's upper-left corner at the anchor
        borderaxespad=0.0,
        frameon=False,
    )
    
    ax_a.grid(alpha=0.25, linestyle="--", axis="y")
    fig_a.tight_layout()
    fig_a.savefig(os.path.join(plot_dir, "ll_grouped_bar.png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig_a)

    # ------------------------------------------------------------------ #
    # Figure B – ΔLL heatmap                                             #
    # ------------------------------------------------------------------ #
    _ll_matrix = _df[_present_cols].values.astype(float)  # (n_ds, n_m)
    _row_max = np.nanmax(_ll_matrix, axis=1, keepdims=True)
    _delta = _ll_matrix - _row_max  # best model = 0, others ≤ 0

    fig_b, ax_b = plt.subplots(figsize=(max(6, _n_m * 1.2), max(4, _n_ds * 0.6)))
    _vmin = float(np.nanmin(_delta)) if np.any(np.isfinite(_delta)) else -1.0
    _im = ax_b.imshow(_delta, cmap="RdYlGn", vmin=_vmin, vmax=0.0, aspect="auto")
    fig_b.colorbar(_im, ax=ax_b, label="ΔLL (ll_model − max(ll_models))")
    ax_b.set_xticks(np.arange(_n_m))
    ax_b.set_xticklabels(_present_models, rotation=45, ha="right", fontsize=9)
    ax_b.set_yticks(np.arange(_n_ds))
    ax_b.set_yticklabels(_datasets, fontsize=8)
    ax_b.set_title("ΔLL heatmap (0 = best model per row)")
    for _r in range(_n_ds):
        for _c in range(_n_m):
            _val = _delta[_r, _c]
            if np.isfinite(_val):
                ax_b.text(_c, _r, f"{_val:.3f}", ha="center", va="center", fontsize=7,
                          color="black")
    fig_b.tight_layout()
    fig_b.savefig(os.path.join(plot_dir, "ll_delta_heatmap.png"), dpi=dpi)
    plt.close(fig_b)

    # ------------------------------------------------------------------ #
    # Figure C – Rank-lines (bump chart)                                  #
    # ------------------------------------------------------------------ #
    _rank_matrix = np.full((_n_ds, _n_m), np.nan)
    for _r in range(_n_ds):
        _row = _ll_matrix[_r]
        _valid = np.isfinite(_row)
        if not _valid.any():
            continue
        _sorted_idx = np.argsort(-np.where(_valid, _row, -np.inf))
        for _rank_pos, _col_idx in enumerate(_sorted_idx):
            if _valid[_col_idx]:
                _rank_matrix[_r, _col_idx] = _rank_pos + 1

    _cmap_c = plt.cm.tab20 if _n_ds > 10 else plt.cm.tab10
    _ds_colors = _cmap_c(np.linspace(0, 1, _n_ds))
    _x_rank = np.arange(_n_m)

    fig_c, ax_c = plt.subplots(figsize=(max(8, _n_m * 1.5), max(5, _n_ds * 0.5)))
    for _r, (_ds_name, _color) in enumerate(zip(_datasets, _ds_colors)):
        _ranks = _rank_matrix[_r]
        _valid = np.isfinite(_ranks)
        if not _valid.any():
            continue
        ax_c.plot(_x_rank[_valid], _ranks[_valid], marker="o", color=_color, lw=1.5, alpha=0.8)
        _first_v = int(np.argmax(_valid))
        _last_v = int(_n_m - 1 - np.argmax(_valid[::-1]))
        ax_c.text(_first_v - 0.05, _ranks[_first_v], _ds_name,
                  ha="right", va="center", fontsize=7, color=_color)
        if _last_v != _first_v:
            ax_c.text(_last_v + 0.05, _ranks[_last_v], _ds_name,
                      ha="left", va="center", fontsize=7, color=_color)
    ax_c.set_xticks(_x_rank)
    ax_c.set_xticklabels(_present_models, fontsize=9)
    ax_c.set_xlabel("Model")
    ax_c.set_ylabel("Rank (1 = best)")
    ax_c.invert_yaxis()
    ax_c.set_title("Model rank per dataset (rank-lines / bump chart)")
    ax_c.grid(alpha=0.25, linestyle="--")
    fig_c.tight_layout()
    fig_c.savefig(os.path.join(plot_dir, "ll_rank_lines.png"), dpi=dpi)
    plt.close(fig_c)


# -----------------------------
# Main driver
# -----------------------------
ALL_MECHANISMS = ["sizer", "adder", "lfc", "fptd", "gamma", "gaussian", "lognormal", "lognormal_lasso_C", "lognormal_ols_C", "lognormal_reduced", "gengamma_ols"]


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
    
    ap.add_argument("--model-fptd", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_real_model.pt", help="Path to the trained FPTD model checkpoint (.pt). If not provided, FPTD model is skipped.",)
    ap.add_argument("--scaler-fptd", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_real_scalers.npz", help="Path to the FPTD scaler file (.npz). If not provided, FPTD model is skipped.",)
    
    ap.add_argument("--model-gamma", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_real_model_gamma.pt", help="Path to the trained Gamma model checkpoint (.pt). If not provided, Gamma model is skipped.")
    ap.add_argument("--scaler-gamma", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_real_scalers_gamma.npz", help="Path to the Gamma scaler file (.npz). If not provided, Gamma model is skipped.")
    
    ap.add_argument("--model-gaussian", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_real_model_gaussian.pt", help="Path to the trained Gaussian model checkpoint (.pt). If not provided, Gaussian model is skipped.")
    ap.add_argument("--scaler-gaussian", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_real_scalers_gaussian.npz", help="Path to the Gaussian scaler file (.npz). If not provided, Gaussian model is skipped.")
    
    ap.add_argument("--model-lognormal", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/model_lognormal_full_14features.pt", help="Path to the trained LogNormal model checkpoint (.pt). If not provided, LogNormal model is skipped.")
    ap.add_argument("--scaler-lognormal", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/scalers_lognormal_full_14features.npz", help="Path to the LogNormal scaler file (.npz). If not provided, LogNormal model is skipped.")
    
    ap.add_argument("--model-lognormal-reduced", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/model_lognormal_reduced_6features.pt", help="Path to the trained reduced 6-feature LogNormal model checkpoint (.pt). If not provided, model is skipped.")
    ap.add_argument("--scaler-lognormal-reduced", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/scalers_lognormal_reduced_6features.npz", help="Path to the reduced 6-feature LogNormal scaler file (.npz). If not provided, model is skipped.")
    
    ap.add_argument("--lasso-lognormal-json", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/lognormal_lasso_best_eval.json", help="Path to lognormal_lasso_best_eval.json (Combination C). If not provided or file missing, model is skipped.")
    ap.add_argument("--ols-surrogate", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/lognormal_ols_surrogate.json", help="Path to lognormal_ols_surrogate.json produced by fit_ols_surrogate in train_fptd_real_data.py")
    ap.add_argument("--gengamma-ols-json", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/gengamma_ols_surrogate.json", help="Path to gengamma_ols_surrogate.json produced by fit_ols_surrogate in train_fptd_real_data.py. If not provided or file missing, gengamma_ols will be skipped.")
    ap.add_argument(
        "--mechanisms",
        nargs="+",
        default=None,
        choices=ALL_MECHANISMS,
        metavar="MECHANISM",
        help=(
            "Which mechanisms to include in the run. "
            f"Choices: {ALL_MECHANISMS}. "
            "Default: all mechanisms."
        ),
    )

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
        default="ml_per_dataset_results.csv",
        help="Output CSV filename (dataset-level results). The file is placed inside --outdirName.",
    )
    ap.add_argument(
        "--summary",
        default="ml_per_dataset_summary.json",
        help="Output summary JSON filename (dataset-level). The file is placed inside --outdirName.",
    )
    ap.add_argument(
        "--outdirName",
        default="summary_plots_dataset_level",
        help=(
            "Root output directory for ALL output files (plots, CSVs, JSON). "
            "May be relative (to cwd) or absolute. All outputs are written here."
        ),
    )

    # Optional: batch size for surrogate evaluation inside dataset likelihood
    ap.add_argument("--batch-size", type=int, default=200000, help="Chunk size for surrogate forward pass (dataset likelihood).")

    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ll-percentile", type=float, default=5.0,
                    help="Percentile of per-cell log-likelihood distribution used as optimization objective (default: 85.0).")
    ap.add_argument(
        "--perRun",
        action="store_true",
        help=(
            "Perform a single MLE optimization per model (sizer, adder, lfc) across ALL "
            "datasets combined in the run.  Each dataset is normalized independently "
            "(per-dataset U0/T0), but the per-dataset log-likelihoods are summed into a "
            "single run-level objective.  Results are written to ml_per_run_results.csv "
            "under a per_run/ subfolder.  The existing per-dataset output is still produced."
        ),
    )
    ap.add_argument(
        "--perLineage",
        action="store_true",
        help=(
            "Treat each lineage as an independent dataset: normalize per lineage "
            "and solve MLE per lineage.  Results are written to a distinct CSV "
            "(ml_per_lineage_results_v2.csv) under a per_lineage/ subfolder tree. "
            "The existing per-dataset output (--out / --summary) is still produced."
        ),
    )
    ap.add_argument(
        "--normalize-per-lineage",
        action="store_true",
        help=(
            "Compute normalization constants U0, T0 independently for each lineage "
            "instead of using dataset-wide pooled values. This controls ONLY how "
            "U0 and T0 are computed, independently of whether MLE is per-dataset "
            "or per-lineage (--perLineage). When active, per-lineage U0 and T0 "
            "are recorded in the output CSV(s)."
        ),
    )
    ap.add_argument(
        "--out-cell-ll-sizer",
        default=None,
        help=(
            "Output CSV for per-cell log-likelihood under sizer MLE theta "
            "(default: <outdirName>/ml_per_lineage_cell_ll_sizer.csv). "
            "Only written when --perLineage is active."
        ),
    )
    ap.add_argument(
        "--out-cell-ll-adder",
        default=None,
        help=(
            "Output CSV for per-cell log-likelihood under adder MLE theta "
            "(default: <outdirName>/ml_per_lineage_cell_ll_adder.csv). "
            "Only written when --perLineage is active."
        ),
    )
    ap.add_argument(
        "--out-cell-ll-lfc",
        default=None,
        help=(
            "Output CSV for per-cell log-likelihood under LFC MLE parameters "
            "(default: <outdirName>/ml_per_lineage_cell_ll_lfc.csv). "
            "Only written when --perLineage is active."
        ),
    )
    ap.add_argument(
        "--out-cell-ll-dataset",
        default=None,
        help=(
            "Output CSV for per-cell log-likelihood under dataset-level MLE theta "
            "(default: <outdirName>/ml_dataset_level_cell_ll.csv). "
            "Only written when running in dataset-level mode (without --perLineage)."
        ),
    )
    
    ap.add_argument(
        "--out-cell-ll-fptd",
        default=None,
        help=(
            "Output CSV for per-cell log-likelihood under the FPTD model "
            "(default: <outdirName>/ml_per_lineage_cell_ll_fptd.csv). "
            "Only written when --model-fptd and --scaler-fptd are provided."
        ),
    )
    args = ap.parse_args()

    active_mechanisms = set(args.mechanisms) if args.mechanisms is not None else set(ALL_MECHANISMS)

    # Derive display names early (needed before the ML loop)
    if args.names is None:
        names = [Path(p).name for p in args.datasets]
    else:
        if len(args.names) != len(args.datasets):
            raise ValueError("--names must have same length as --datasets")
        names = args.names

    # Resolve --outdirName as the single root for ALL outputs
    # (make it absolute; if relative, it is relative to cwd)
    plot_save_dir = os.path.abspath(args.outdirName)
    os.makedirs(plot_save_dir, exist_ok=True)

    # Re-resolve --out and --summary to be inside plot_save_dir
    # (user passes filename only, e.g. "ml_per_dataset_results.csv")
    args.out     = os.path.join(plot_save_dir, os.path.basename(args.out))
    args.summary = os.path.join(plot_save_dir, os.path.basename(args.summary))

    # Compute defaults for per-cell LL output paths (based on plot_save_dir)
    if args.out_cell_ll_sizer is None:
        args.out_cell_ll_sizer = os.path.join(plot_save_dir, "ml_per_lineage_cell_ll_sizer.csv")
    if args.out_cell_ll_adder is None:
        args.out_cell_ll_adder = os.path.join(plot_save_dir, "ml_per_lineage_cell_ll_adder.csv")
    if args.out_cell_ll_lfc is None:
        args.out_cell_ll_lfc = os.path.join(plot_save_dir, "ml_per_lineage_cell_ll_lfc.csv")
    if args.out_cell_ll_dataset is None:
        args.out_cell_ll_dataset = os.path.join(plot_save_dir, "ml_dataset_level_cell_ll.csv")
    if args.out_cell_ll_fptd is None:
        args.out_cell_ll_fptd = os.path.join(plot_save_dir, "ml_per_lineage_cell_ll_fptd.csv")

    # Load FPTD surrogate if paths provided and files exist
    sur_fptd_main = None
    _fptd_available = (
        "fptd" in active_mechanisms
        and args.model_fptd is not None
        and args.scaler_fptd is not None
        and os.path.exists(args.model_fptd)
        and os.path.exists(args.scaler_fptd)
    )
    if _fptd_available:
        try:
            sur_fptd_main = SurrogateGengamma(args.model_fptd, args.scaler_fptd, device=args.device)
            print(f"Loaded FPTD surrogate model from {args.model_fptd}")
        except Exception as _e_fptd:
            print(f"Warning: could not load FPTD model ({_e_fptd}); FPTD will be skipped.")
            sur_fptd_main = None

    sur_gamma_main = None
    _gamma_available = (
        "gamma" in active_mechanisms
        and args.model_gamma is not None
        and args.scaler_gamma is not None
        and os.path.exists(args.model_gamma)
        and os.path.exists(args.scaler_gamma)
    )
    if _gamma_available:
        try:
            sur_gamma_main = SurrogateGamma(args.model_gamma, args.scaler_gamma, device=args.device)
            print(f"Loaded Gamma surrogate model from {args.model_gamma}")
        except Exception as _e_gamma:
            print(f"Warning: could not load Gamma model ({_e_gamma}); Gamma will be skipped.")
            sur_gamma_main = None

    sur_gaussian_main = None
    _gaussian_available = (
        "gaussian" in active_mechanisms
        and args.model_gaussian is not None
        and args.scaler_gaussian is not None
        and os.path.exists(args.model_gaussian)
        and os.path.exists(args.scaler_gaussian)
    )
    if _gaussian_available:
        try:
            sur_gaussian_main = SurrogateGaussian(args.model_gaussian, args.scaler_gaussian, device=args.device)
            print(f"Loaded Gaussian surrogate model from {args.model_gaussian}")
        except Exception as _e_gaussian:
            print(f"Warning: could not load Gaussian model ({_e_gaussian}); Gaussian will be skipped.")
            sur_gaussian_main = None

    sur_lognormal_main = None
    _lognormal_available = (
        "lognormal" in active_mechanisms
        and args.model_lognormal is not None
        and args.scaler_lognormal is not None
        and os.path.exists(args.model_lognormal)
        and os.path.exists(args.scaler_lognormal)
    )
    if _lognormal_available:
        try:
            sur_lognormal_main = SurrogateLogNormal(args.model_lognormal, args.scaler_lognormal, device=args.device)
            print(f"Loaded LogNormal surrogate model from {args.model_lognormal}")
        except Exception as _e_lognormal:
            print(f"Warning: could not load LogNormal model ({_e_lognormal}); LogNormal will be skipped.")
            sur_lognormal_main = None

    sur_lognormal_red_main = None
    _lognormal_red_available = (
        "lognormal_reduced" in active_mechanisms
        and args.model_lognormal_reduced is not None
        and args.scaler_lognormal_reduced is not None
        and os.path.exists(args.model_lognormal_reduced)
        and os.path.exists(args.scaler_lognormal_reduced)
    )
    if _lognormal_red_available:
        try:
            sur_lognormal_red_main = SurrogateLogNormal(args.model_lognormal_reduced, args.scaler_lognormal_reduced, device=args.device)
            print(f"Loaded LogNormal-Reduced (6-feature) surrogate model from {args.model_lognormal_reduced}")
        except Exception as _e_lognormal_red:
            print(f"Warning: could not load LogNormal-Reduced model ({_e_lognormal_red}); LogNormal-Reduced will be skipped.")
            sur_lognormal_red_main = None

    sur_lasso_ln_main = None
    _lasso_ln_available = (
        "lognormal_lasso_C" in active_mechanisms
        and args.lasso_lognormal_json is not None
        and os.path.exists(args.lasso_lognormal_json)
    )
    if _lasso_ln_available:
        try:
            sur_lasso_ln_main = SurrogateLassoLogNormal(args.lasso_lognormal_json)
            print(f"Loaded Lasso LogNormal (Combination C) surrogate from {args.lasso_lognormal_json}")
        except Exception as _e_lasso_ln:
            print(f"Warning: could not load Lasso LogNormal model ({_e_lasso_ln}); Lasso LogNormal will be skipped.")
            sur_lasso_ln_main = None

    sur_ols_ln_main: "SurrogateLassoLogNormal | None" = None
    if "lognormal_ols_C" in active_mechanisms:
        if args.ols_surrogate and os.path.exists(args.ols_surrogate):
            try:
                sur_ols_ln_main = SurrogateLassoLogNormal(args.ols_surrogate)
                print(f"Loaded OLS LogNormal surrogate from {args.ols_surrogate}")
            except Exception as _e_ols:
                print(f"Warning: could not load OLS surrogate ({_e_ols}); lognormal_ols_C will be skipped.")
                sur_ols_ln_main = None
        else:
            print("[WARN] lognormal_ols_C requested but --ols-surrogate not provided / not found.")

    sur_gengamma_ols_main: "SurrogateGengammaOLS | None" = None
    if "gengamma_ols" in active_mechanisms:
        if args.gengamma_ols_json and os.path.exists(args.gengamma_ols_json):
            try:
                sur_gengamma_ols_main = SurrogateGengammaOLS(args.gengamma_ols_json)
                print(f"Loaded gengamma OLS surrogate from {args.gengamma_ols_json}")
            except Exception as _e_gg_ols:
                print(f"Warning: could not load gengamma OLS surrogate ({_e_gg_ols}); gengamma_ols will be skipped.")
                sur_gengamma_ols_main = None
        else:
            if args.gengamma_ols_json:
                print("[WARN] gengamma_ols requested but --gengamma-ols-json not found.")

    # Pooled overview plot (before any ML fitting)
    pooled_save_dir = os.path.join(plot_save_dir, "POOLED")
    os.makedirs(pooled_save_dir, exist_ok=True)
    plot_pooled_dataset_overview(
        dataset_paths=args.datasets,
        names=names,
        out_path=os.path.join(pooled_save_dir, "pooled_dataset_overview.png"),
        alpha_cap=float(args.alpha_cap),
    )

    # Physical-units pooled overview plot
    plot_pooled_dataset_overview_physical(
        dataset_paths=args.datasets,
        names=names,
        out_path=os.path.join(pooled_save_dir, "pooled_dataset_overview_physical.png"),
        alpha_cap=float(args.alpha_cap),
    )

    # Per-dataset overview plots (same figures as pooled, but for each dataset individually)
    for ds_path, ds_name in zip(args.datasets, names):
        ds_safe = _safe_name(ds_name)
        ds_dir = os.path.join(plot_save_dir, ds_safe)
        os.makedirs(ds_dir, exist_ok=True)
        try:
            plot_pooled_dataset_overview(
                dataset_paths=[ds_path],
                names=[ds_name],
                out_path=os.path.join(ds_dir, "dataset_overview.png"),
                alpha_cap=float(args.alpha_cap),
                title_suffix=f" — {ds_name}",
            )
            plot_pooled_dataset_overview_physical(
                dataset_paths=[ds_path],
                names=[ds_name],
                out_path=os.path.join(ds_dir, "dataset_overview_physical.png"),
                alpha_cap=float(args.alpha_cap),
                title_suffix=f" — {ds_name}",
            )
        except Exception as exc:
            print(f"[WARN] Could not create per-dataset overview figures for '{ds_name}': {exc}")

    # Hard-coded dimensionless bounds for theta_u optimization
    # sizer: mu_u in [0.9, 1.1], tau_u in [0.5, 8.0], sigma_u in [0.075, 0.3]
    # adder: mu_u in [0.45, 0.55], tau_u in [0.5, 8.0], sigma_u in [0.0375, 0.15]
    bounds_all = {
        "sizer": {"mu": (0.8, 1.3), "tau": (0.01, 16.0), "sigma": (0.0, 0.3)},
        "adder": {"mu": (0.40, 0.7), "tau": (0.01, 16.0), "sigma": (0.0, 0.15)},
        "lfc": {"beta": (-0.2, 1.2), "sigma2_zeta": (0.0, 0.1)},
    }

    if not args.perLineage:
        if not(os.path.exists(args.summary)):
            rng = np.random.default_rng(args.seed)
            dev = torch.device(args.device)
    
            # Load surrogates
            sur_sizer = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device) if "sizer" in active_mechanisms else None
            sur_adder = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device) if "adder" in active_mechanisms else None
    
    
            # Results: one row per dataset
            rows = []
            conf = {"tp_sizer": 0, "tp_adder": 0, "tp_lfc": 0, "fp_sizer": 0, "fp_adder": 0, "fp_lfc": 0, "n_scored": 0}
    
            # dataset display names (already computed above)
    
            for ds_path, ds_display in zip(args.datasets, names):
                truth = infer_truth_from_name(ds_path)
                print(f"\n=== Dataset: {ds_path} (truth={truth}) ===")
    
                obs, gt_theta_u_list, lineage_ids = load_observations_and_gt(ds_path)
                L, _, _ = obs.shape
                n_use = min(L, int(args.max_lineages))

                if args.normalize_per_lineage:
                    # Normalize each lineage independently; track per-lineage U0/T0
                    # Also compute dataset-wide values for display and CSV reference
                    _obs_n_full, U0, T0 = normalize_dataset(obs)  # dataset-wide (for display/CSV reference)
                    G = _obs_n_full.shape[1]
                    print(f"Loaded obs: lineages={L}, generations(max)={G}. Dataset-wide U0={U0:.4g}, T0={T0:.4g} (per-lineage normalization active)")
                else:
                    obs_n, U0, T0 = normalize_dataset(obs)
                    G = obs_n.shape[1]
                    print(f"Loaded obs: lineages={L}, generations(max)={G}. Normalization U0={U0:.4g}, T0={T0:.4g}")

                # Build lineage tensors for all valid lineages (or subset up to max-lineages)
                lineages = []
                # per_lineage_norm_constants[i] holds (U0_i, T0_i) for lineages[i] when normalize_per_lineage
                per_lineage_norm_constants: list[tuple[float, float]] = []
                n_skipped = 0
                for lid in range(n_use):
                    if args.normalize_per_lineage:
                        try:
                            obs_n_lin, U0_lin, T0_lin = normalize_dataset(obs[lid : lid + 1])
                        except ValueError:
                            n_skipped += 1
                            continue
                        lin_np = obs_n_lin[0]
                    else:
                        lin_np = obs_n[lid]
                        U0_lin, T0_lin = U0, T0
                    lin = lineage_tensors(lin_np, device=dev, alpha_cap=float(args.alpha_cap))
                    if not lin:
                        n_skipped += 1
                        continue
                    lineages.append(lin)
                    per_lineage_norm_constants.append((U0_lin, T0_lin))
    
                print(f"Valid lineages used in fit: {len(lineages)} (skipped={n_skipped})")
                if len(lineages) == 0:
                    rows.append({
                        "dataset": ds_display,
                        "truth": truth,
                        "pred": "undetermined",
                        "log_r": np.nan,
                        "ll_sizer": np.nan,
                        "ll_adder": np.nan,
                        "ll_lfc": np.nan,
                        "ll_fptd": np.nan,
                        "ll_gamma": np.nan,
                        "ll_gaussian": np.nan,
                        "ll_lognormal": np.nan,
                        "ll_lognormal_lasso_C": np.nan,
                        "ll_lognormal_ols_C": np.nan,
                        "ll_lognormal_reduced": np.nan,
                        "ll_gengamma_ols": np.nan,
                        "ll_sizer_median": np.nan,
                        "ll_adder_median": np.nan,
                        "score_sizer": np.nan,
                        "score_adder": np.nan,
                        "mu_hat_sizer": np.nan,
                        "tau_hat_sizer": np.nan,
                        "sigma_hat_sizer": np.nan,
                        "mu_hat_adder": np.nan,
                        "tau_hat_adder": np.nan,
                        "sigma_hat_adder": np.nan,
                        "beta_hat_lfc": np.nan,
                        "sigma2_zeta_hat_lfc": np.nan,
                        "log_r_sizer_lfc": np.nan,
                        "log_r_adder_lfc": np.nan,
                        "U0": U0, "T0": T0,
                        "n_lineages_total": int(L),
                        "n_lineages_used": 0,
                        "n_skipped": int(n_skipped),
                    })
                    continue
    
                # Fit dataset-level MLE for each hypothesis
                if "sizer" in active_mechanisms:
                    ll_s, th_s = fit_theta_mle_dataset(
                        lineages, "sizer", sur_sizer, bounds_all["sizer"],
                        steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                        restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                        rng=rng, verbose=args.verbose, batch_size=int(args.batch_size), percentile=args.ll_percentile
                    )
                else:
                    ll_s, th_s = np.nan, None
    
                if "adder" in active_mechanisms:
                    ll_a, th_a = fit_theta_mle_dataset(
                        lineages, "adder", sur_adder, bounds_all["adder"],
                        steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                        restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                        rng=rng, verbose=args.verbose, batch_size=int(args.batch_size), percentile=args.ll_percentile
                    )
                else:
                    ll_a, th_a = np.nan, None

                if "lfc" in active_mechanisms:
                    ll_lfc, th_lfc = fit_lfc_mle_dataset(lineages, bounds_lfc=bounds_all["lfc"], percentile=args.ll_percentile)
                else:
                    ll_lfc, th_lfc = np.nan, None

                # FPTD model — no optimization needed
                ll_fptd = np.nan
                if sur_fptd_main is not None:
                    _f_vals = np.concatenate([lin["f"].cpu().numpy() for lin in lineages])
                    if np.all(~np.isfinite(_f_vals)):
                        print(f"  [FPTD] Dataset {ds_display}: f is all NaN — skipping FPTD")
                    else:
                        ll_fptd = fptd_ll_dataset(lineages, sur_fptd_main, percentile=args.ll_percentile)

                ll_gamma = np.nan
                if sur_gamma_main is not None:
                    _f_vals_gm = np.concatenate([lin["f"].cpu().numpy() for lin in lineages])
                    if np.all(~np.isfinite(_f_vals_gm)):
                        print(f"  [Gamma] Dataset {ds_display}: f is all NaN — skipping Gamma")
                    else:
                        ll_gamma = gamma_ll_dataset(lineages, sur_gamma_main, percentile=args.ll_percentile)

                ll_gaussian = np.nan
                if sur_gaussian_main is not None:
                    _f_vals_gs = np.concatenate([lin["f"].cpu().numpy() for lin in lineages])
                    if np.all(~np.isfinite(_f_vals_gs)):
                        print(f"  [Gaussian] Dataset {ds_display}: f is all NaN — skipping Gaussian")
                    else:
                        ll_gaussian = gaussian_ll_dataset(lineages, sur_gaussian_main, percentile=args.ll_percentile)

                ll_lognormal = np.nan
                if sur_lognormal_main is not None:
                    ll_lognormal = lognormal_ll_dataset(lineages, sur_lognormal_main, percentile=args.ll_percentile)

                ll_lognormal_lasso_C = np.nan
                if sur_lasso_ln_main is not None:
                    ll_lognormal_lasso_C = lognormal_lasso_C_ll_dataset(lineages, sur_lasso_ln_main, percentile=args.ll_percentile)

                ll_lognormal_ols_C = np.nan
                if sur_ols_ln_main is not None:
                    ll_lognormal_ols_C = lognormal_lasso_C_ll_dataset(lineages, sur_ols_ln_main, percentile=args.ll_percentile)

                ll_lognormal_reduced = np.nan
                if sur_lognormal_red_main is not None:
                    ll_lognormal_reduced = lognormal_reduced_ll_dataset(lineages, sur_lognormal_red_main, percentile=args.ll_percentile)
                ll_gengamma_ols = np.nan
                if sur_gengamma_ols_main is not None:
                    ll_gengamma_ols = gengamma_ols_ll_dataset(lineages, sur_gengamma_ols_main, percentile=args.ll_percentile)

                ok_s = (th_s is not None) and np.isfinite(ll_s) and (ll_s > -1e20)
                ok_a = (th_a is not None) and np.isfinite(ll_a) and (ll_a > -1e20)
                ok_lfc = (th_lfc is not None) and np.isfinite(ll_lfc) and (ll_lfc > -1e20)

                # Compute per-cell LL medians from the same contributions used for the sum
                if ok_s:
                    _contribs_s = np.concatenate([
                        per_cell_contribs_for_lineage("sizer", _lin, sur_sizer, th_s[0], th_s[1], th_s[2])
                        for _lin in lineages
                    ])
                    ll_sizer_median = float(np.median(_contribs_s))
                    _fin_cs = _contribs_s[np.isfinite(_contribs_s)]
                    if _fin_cs.size > 0:
                        _min_ll_cs = float(np.percentile(_fin_cs, args.ll_percentile))
                        _above_cs = _fin_cs[_fin_cs > _min_ll_cs]
                        score_sizer = float(np.mean(_above_cs)) if len(_above_cs) > 0 else -1e30
                    else:
                        score_sizer = np.nan
                else:
                    ll_sizer_median = np.nan
                    score_sizer = np.nan

                if ok_a:
                    _contribs_a = np.concatenate([
                        per_cell_contribs_for_lineage("adder", _lin, sur_adder, th_a[0], th_a[1], th_a[2])
                        for _lin in lineages
                    ])
                    ll_adder_median = float(np.median(_contribs_a))
                    _fin_ca = _contribs_a[np.isfinite(_contribs_a)]
                    if _fin_ca.size > 0:
                        _min_ll_ca = float(np.percentile(_fin_ca, args.ll_percentile))
                        _above_ca = _fin_ca[_fin_ca > _min_ll_ca]
                        score_adder = float(np.mean(_above_ca)) if len(_above_ca) > 0 else -1e30
                    else:
                        score_adder = np.nan
                else:
                    ll_adder_median = np.nan
                    score_adder = np.nan

                # 3-way prediction: argmax(ll_sizer, ll_adder, ll_lfc, ll_fptd) among valid hypotheses
                ok_f = (sur_fptd_main is not None) and np.isfinite(ll_fptd) and (ll_fptd > -1e20)
                valid_lls = {}
                if ok_s:
                    valid_lls["sizer"] = ll_s
                if ok_a:
                    valid_lls["adder"] = ll_a
                if ok_lfc:
                    valid_lls["lfc"] = ll_lfc
                if ok_f:
                    valid_lls["fptd"] = ll_fptd
                ok_gm = (sur_gamma_main is not None) and np.isfinite(ll_gamma) and (ll_gamma > -1e20)
                ok_gs = (sur_gaussian_main is not None) and np.isfinite(ll_gaussian) and (ll_gaussian > -1e20)
                if ok_gm:
                    valid_lls["gamma"] = ll_gamma
                if ok_gs:
                    valid_lls["gaussian"] = ll_gaussian
                ok_ln = (sur_lognormal_main is not None) and np.isfinite(ll_lognormal) and (ll_lognormal > -1e20)
                if ok_ln:
                    valid_lls["lognormal"] = ll_lognormal
                ok_lasso_ln = (sur_lasso_ln_main is not None) and np.isfinite(ll_lognormal_lasso_C) and (ll_lognormal_lasso_C > -1e20)
                if ok_lasso_ln:
                    valid_lls["lognormal_lasso_C"] = ll_lognormal_lasso_C
                ok_ols_ln = (sur_ols_ln_main is not None) and np.isfinite(ll_lognormal_ols_C) and (ll_lognormal_ols_C > -1e20)
                if ok_ols_ln:
                    valid_lls["lognormal_ols_C"] = ll_lognormal_ols_C
                ok_ln_red = (sur_lognormal_red_main is not None) and np.isfinite(ll_lognormal_reduced) and (ll_lognormal_reduced > -1e20)
                if ok_ln_red:
                    valid_lls["lognormal_reduced"] = ll_lognormal_reduced
                ok_gg_ols = (sur_gengamma_ols_main is not None) and np.isfinite(ll_gengamma_ols) and (ll_gengamma_ols > -1e20)
                if ok_gg_ols:
                    valid_lls["gengamma_ols"] = ll_gengamma_ols

                if len(valid_lls) == 0:
                    pred = "undetermined"
                else:
                    pred = max(valid_lls, key=valid_lls.get)

                log_r = (ll_s - ll_a) if (ok_s and ok_a) else (np.inf if ok_s else (-np.inf if ok_a else np.nan))
                log_r_sizer_lfc = (ll_s - ll_lfc) if (ok_s and ok_lfc) else (np.inf if ok_s else (-np.inf if ok_lfc else np.nan))
                log_r_adder_lfc = (ll_a - ll_lfc) if (ok_a and ok_lfc) else (np.inf if ok_a else (-np.inf if ok_lfc else np.nan))

                # Update confusion stats (dataset-level)
                if truth in ("sizer", "adder", "lfc") and pred in ("sizer", "adder", "lfc"):
                    conf["n_scored"] += 1
                    if pred == truth:
                        conf["tp_" + truth] += 1
                    else:
                        conf["fp_" + pred] += 1

                # Try to summarize GT if synthetic provides it
                gt_mu, gt_tau, gt_sig, gt_mu_dim, gt_tau_dim, gt_sig_dim = _try_dataset_gt(gt_theta_u_list, U0, T0)

                rows.append({
                    "dataset": ds_display,
                    "truth": truth,
                    "pred": pred,
                    "log_r": log_r,
                    "ll_sizer": ll_s,
                    "ll_adder": ll_a,
                    "ll_lfc": ll_lfc,
                    "ll_fptd": ll_fptd,
                    "ll_gamma": ll_gamma,
                    "ll_gaussian": ll_gaussian,
                    "ll_lognormal": ll_lognormal,
                    "ll_lognormal_lasso_C": ll_lognormal_lasso_C,
                    "ll_lognormal_ols_C": ll_lognormal_ols_C,
                    "ll_lognormal_reduced": ll_lognormal_reduced,
                    "ll_gengamma_ols": ll_gengamma_ols,
                    "ll_sizer_median": ll_sizer_median,
                    "ll_adder_median": ll_adder_median,
                    "score_sizer": score_sizer,
                    "score_adder": score_adder,
                    "mu_hat_sizer": (np.nan if th_s is None else th_s[0]),
                    "tau_hat_sizer": (np.nan if th_s is None else th_s[1]),
                    "sigma_hat_sizer": (np.nan if th_s is None else th_s[2]),
                    "mu_hat_adder": (np.nan if th_a is None else th_a[0]),
                    "tau_hat_adder": (np.nan if th_a is None else th_a[1]),
                    "sigma_hat_adder": (np.nan if th_a is None else th_a[2]),
                    "beta_hat_lfc": (np.nan if th_lfc is None else th_lfc[0]),
                    "sigma2_zeta_hat_lfc": (np.nan if th_lfc is None else th_lfc[1]),
                    "log_r_sizer_lfc": log_r_sizer_lfc,
                    "log_r_adder_lfc": log_r_adder_lfc,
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
    
                _ll_fptd_str = f"{ll_fptd:.3f}" if np.isfinite(ll_fptd) else str(ll_fptd)
                _ll_gamma_str = f"{ll_gamma:.3f}" if np.isfinite(ll_gamma) else str(ll_gamma)
                _ll_gaussian_str = f"{ll_gaussian:.3f}" if np.isfinite(ll_gaussian) else str(ll_gaussian)
                _ll_lognormal_str = f"{ll_lognormal:.3f}" if np.isfinite(ll_lognormal) else str(ll_lognormal)
                _ll_lognormal_lasso_C_str = f"{ll_lognormal_lasso_C:.3f}" if np.isfinite(ll_lognormal_lasso_C) else str(ll_lognormal_lasso_C)
                _ll_lognormal_ols_C_str = f"{ll_lognormal_ols_C:.3f}" if np.isfinite(ll_lognormal_ols_C) else str(ll_lognormal_ols_C)
                _ll_lognormal_reduced_str = f"{ll_lognormal_reduced:.3f}" if np.isfinite(ll_lognormal_reduced) else str(ll_lognormal_reduced)
                _ll_gengamma_ols_str = f"{ll_gengamma_ols:.3f}" if np.isfinite(ll_gengamma_ols) else str(ll_gengamma_ols)
                print(f"Dataset prediction: pred={pred}, log_r={log_r}, ll_s={ll_s:.3f}, ll_a={ll_a:.3f}, ll_lfc={ll_lfc:.3f}, ll_fptd={_ll_fptd_str}, ll_gamma={_ll_gamma_str}, ll_gaussian={_ll_gaussian_str}, ll_lognormal={_ll_lognormal_str}, ll_lognormal_lasso_C={_ll_lognormal_lasso_C_str}, ll_lognormal_ols_C={_ll_lognormal_ols_C_str}, ll_lognormal_reduced={_ll_lognormal_reduced_str}, ll_gengamma_ols={_ll_gengamma_ols_str}")
    
            # Write CSV
            out_df = pd.DataFrame(rows)
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            out_df.to_csv(args.out, index=False)
    
            # Write summary JSON
            denom = conf["tp_sizer"] + conf["tp_adder"] + conf["tp_lfc"] + conf["fp_sizer"] + conf["fp_adder"] + conf["fp_lfc"]
            acc = (conf["tp_sizer"] + conf["tp_adder"] + conf["tp_lfc"]) / denom if denom > 0 else None
            summary = {
                "n_datasets": int(len(rows)),
                "n_scored": int(conf["n_scored"]),
                "accuracy_scored": acc,
                "tp_sizer": int(conf["tp_sizer"]),
                "tp_adder": int(conf["tp_adder"]),
                "tp_lfc": int(conf["tp_lfc"]),
                "fp_sizer": int(conf["fp_sizer"]),
                "fp_adder": int(conf["fp_adder"]),
                "fp_lfc": int(conf["fp_lfc"]),
                "notes": "Dataset-level scoring excludes 'undetermined' and 'unknown' truth labels.",
            }
    
            os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
            with open(args.summary, "w") as f:
                json.dump(summary, f, indent=2)
    
            print(f"\nSaved dataset-level results to: {args.out}")
            print(f"Saved dataset-level summary to: {args.summary}")
            print("Summary:", summary)

        # Plots (saved to a different folder name than lineage-level)
        plot_dir = plot_ml_summary_from_csv(args.out, save_dir=plot_save_dir, show=False, dpi=160)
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
            save_dir=plot_save_dir,
            normalize_per_lineage=args.normalize_per_lineage,
            model_fptd=args.model_fptd,
            scaler_fptd=args.scaler_fptd,
            model_gamma=args.model_gamma,
            scaler_gamma=args.scaler_gamma,
            model_gaussian=args.model_gaussian,
            scaler_gaussian=args.scaler_gaussian,
            model_lognormal=args.model_lognormal,
            scaler_lognormal=args.scaler_lognormal,
            sur_lasso_ln=sur_lasso_ln_main,
            sur_ols_ln=sur_ols_ln_main,
            sur_lognormal_red=sur_lognormal_red_main,
            sur_gengamma_ols=sur_gengamma_ols_main,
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
            save_dir=plot_save_dir,
            normalize_per_lineage=args.normalize_per_lineage,
            model_fptd=args.model_fptd,
            scaler_fptd=args.scaler_fptd,
            model_gamma=args.model_gamma,
            scaler_gamma=args.scaler_gamma,
            model_gaussian=args.model_gaussian,
            scaler_gaussian=args.scaler_gaussian,
            model_lognormal=args.model_lognormal,
            scaler_lognormal=args.scaler_lognormal,
            sur_lasso_ln=sur_lasso_ln_main,
            sur_ols_ln=sur_ols_ln_main,
            sur_lognormal_red=sur_lognormal_red_main,
            sur_gengamma_ols=sur_gengamma_ols_main,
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
            save_dir=plot_save_dir,
            normalize_per_lineage=args.normalize_per_lineage,
            model_fptd=args.model_fptd,
            scaler_fptd=args.scaler_fptd,
            model_gamma=args.model_gamma,
            scaler_gamma=args.scaler_gamma,
            model_gaussian=args.model_gaussian,
            scaler_gaussian=args.scaler_gaussian,
            model_lognormal=args.model_lognormal,
            scaler_lognormal=args.scaler_lognormal,
            sur_lasso_ln=sur_lasso_ln_main,
            sur_ols_ln=sur_ols_ln_main,
            sur_lognormal_red=sur_lognormal_red_main,
            sur_gengamma_ols=sur_gengamma_ols_main,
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
            save_dir=plot_save_dir,
            normalize_per_lineage=args.normalize_per_lineage,
            model_gamma=args.model_gamma,
            scaler_gamma=args.scaler_gamma,
            model_gaussian=args.model_gaussian,
            scaler_gaussian=args.scaler_gaussian,
        )

        # (9) θu scatter-pair plots (across datasets)
        plot_theta_u_scatter_pairs_dataset_level(
            results_csv_path=args.out,
            save_dir=plot_save_dir,
            log_tau=False,
            dpi=160,
            show=False,
        )
    
        plot_gt_vs_hat_theta_u_dataset_level_if_identical_gt(
            results_csv_path=args.out,
            datasets=args.datasets,
            names=args.names,
            save_dir=plot_save_dir,
            dpi=160,
            tol_abs=1e-12,
            tol_rel=1e-6,
            log_tau=False,
            show=False,
        )
    
        plot_loglik_contours_around_mle_per_dataset(
            results_csv_path=args.out,
            datasets=args.datasets,
            names=args.names,
            model_sizer=args.model_sizer,
            scaler_sizer=args.scaler_sizer,
            model_adder=args.model_adder,
            scaler_adder=args.scaler_adder,
            device=args.device,
            grid_n=30,          # start smaller if compute is heavy
            levels=25,
            alpha_cap=args.alpha_cap,
            batch_size=200000,
            save_dir=plot_save_dir,
            percentile=args.ll_percentile,
            normalize_per_lineage=args.normalize_per_lineage,
        )

        print(f"Saved dataset-level summary plots to: {plot_dir}")

        # Model-comparison summary figures (grouped bar, ΔLL heatmap, rank-lines)
        plot_model_comparison(pd.read_csv(args.out), plot_save_dir)

        # Generate per_cell_ll_overlay.png for each lineage using dataset-level MLE params
        _dpl_ds = 160
        _sur_sizer_ds = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device) if "sizer" in active_mechanisms else None
        _sur_adder_ds = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device) if "adder" in active_mechanisms else None
        _dev_ds = torch.device(args.device)
        _ds_results_df = pd.read_csv(args.out)

        for _ds_path, _ds_display in zip(args.datasets, names):
            _ds_row = _ds_results_df[_ds_results_df["dataset"].astype(str) == str(_ds_display)]
            if len(_ds_row) == 0:
                continue
            _ds_row = _ds_row.iloc[0]

            _mu_s_ds = float(_ds_row.get("mu_hat_sizer", np.nan))
            _tau_s_ds = float(_ds_row.get("tau_hat_sizer", np.nan))
            _sig_s_ds = float(_ds_row.get("sigma_hat_sizer", np.nan))
            _mu_a_ds = float(_ds_row.get("mu_hat_adder", np.nan))
            _tau_a_ds = float(_ds_row.get("tau_hat_adder", np.nan))
            _sig_a_ds = float(_ds_row.get("sigma_hat_adder", np.nan))
            _beta_lfc_ds = float(_ds_row.get("beta_hat_lfc", np.nan))
            _sigma2_lfc_ds = float(_ds_row.get("sigma2_zeta_hat_lfc", np.nan))

            _ok_s_ds = np.isfinite(_mu_s_ds) and np.isfinite(_tau_s_ds) and np.isfinite(_sig_s_ds)
            _ok_a_ds = np.isfinite(_mu_a_ds) and np.isfinite(_tau_a_ds) and np.isfinite(_sig_a_ds)
            _ok_lfc_ds = np.isfinite(_beta_lfc_ds) and np.isfinite(_sigma2_lfc_ds) and _sigma2_lfc_ds > 0

            try:
                _obs_ds, _gt_ds, _ids_ds = load_observations_and_gt(_ds_path)
            except Exception:
                continue
            _L_ds = _obs_ds.shape[0]
            _n_use_ds = min(_L_ds, int(args.max_lineages))

            try:
                _obs_n_ds, _U0_ds, _T0_ds = normalize_dataset(_obs_ds)
            except ValueError:
                continue

            _ds_safe = _safe_name(_ds_display)
            _ds_pl_dir = os.path.join(plot_save_dir, _ds_safe, "per_lineage")

            for _lid_ds in range(_n_use_ds):
                _lin_np_ds = _obs_n_ds[_lid_ds]
                _lin_ds = lineage_tensors(_lin_np_ds, device=_dev_ds, alpha_cap=float(args.alpha_cap))
                if not _lin_ds:
                    continue

                _lin_dir_ds = os.path.join(_ds_pl_dir, f"lineage_{_lid_ds}")
                os.makedirs(_lin_dir_ds, exist_ok=True)

                # Per-cell LL contributions using dataset-level MLE params
                _ll_s_ds = (
                    per_cell_contribs_for_lineage(
                        "sizer", _lin_ds, _sur_sizer_ds, _mu_s_ds, _tau_s_ds, _sig_s_ds, include_initial=True
                    )
                    if _ok_s_ds else None
                )
                _ll_a_ds = (
                    per_cell_contribs_for_lineage(
                        "adder", _lin_ds, _sur_adder_ds, _mu_a_ds, _tau_a_ds, _sig_a_ds, include_initial=True
                    )
                    if _ok_a_ds else None
                )
                _ll_lfc_ds = None
                if _ok_lfc_ds:
                    _alpha_ds = _lin_ds["alpha"].cpu().numpy()
                    _T_ds = _lin_ds["T"].cpu().numpy()
                    _xb_ds = _lin_ds["xb"].cpu().numpy()
                    _phi_ds = _alpha_ds * _T_ds
                    _valid_ds = np.isfinite(_phi_ds) & np.isfinite(_xb_ds) & (_xb_ds > 0)
                    if _valid_ds.any():
                        _mu_lfc_ds = np.log(2.0) - _beta_lfc_ds * np.log(np.maximum(2.0 * _xb_ds[_valid_ds], 1e-12))
                        _ll_lfc_valid_ds = (
                            -0.5 * np.log(2 * np.pi * _sigma2_lfc_ds)
                            - 0.5 * (_phi_ds[_valid_ds] - _mu_lfc_ds) ** 2 / _sigma2_lfc_ds
                        )
                        _ll_lfc_ds = np.full(len(_phi_ds), np.nan)
                        _ll_lfc_ds[_valid_ds] = _ll_lfc_valid_ds

                _ll_fptd_ds = None
                if sur_fptd_main is not None and "f" in _lin_ds:
                    try:
                        _ll_fptd_ds = fptd_loglik_per_cell(sur_fptd_main, _lin_ds)
                    except Exception:
                        _ll_fptd_ds = None
                _ll_gamma_ds = None
                if sur_gamma_main is not None and "f" in _lin_ds:
                    try:
                        _ll_gamma_ds = gamma_loglik_per_cell(sur_gamma_main, _lin_ds)
                    except Exception:
                        _ll_gamma_ds = None
                _ll_gaussian_ds = None
                if sur_gaussian_main is not None and "f" in _lin_ds:
                    try:
                        _ll_gaussian_ds = gaussian_loglik_per_cell(sur_gaussian_main, _lin_ds)
                    except Exception:
                        _ll_gaussian_ds = None
                _ll_lognormal_ds = None
                if sur_lognormal_main is not None and "f" in _lin_ds:
                    try:
                        _ll_lognormal_ds = lognormal_loglik_per_cell(sur_lognormal_main, _lin_ds)
                    except Exception:
                        _ll_lognormal_ds = None
                _ll_lognormal_lasso_C_ds = None
                if sur_lasso_ln_main is not None:
                    try:
                        _ll_lognormal_lasso_C_ds = lognormal_lasso_C_loglik_per_cell(sur_lasso_ln_main, _lin_ds)
                    except Exception:
                        _ll_lognormal_lasso_C_ds = None
                _ll_lognormal_reduced_ds = None
                if sur_lognormal_red_main is not None:
                    try:
                        _ll_lognormal_reduced_ds = lognormal_reduced_loglik_per_cell(sur_lognormal_red_main, _lin_ds)
                    except Exception:
                        _ll_lognormal_reduced_ds = None
                _ll_gengamma_ols_ds = None
                if sur_gengamma_ols_main is not None:
                    try:
                        _ll_gengamma_ols_ds = gengamma_ols_loglik_per_cell(sur_gengamma_ols_main, _lin_ds)
                    except Exception:
                        _ll_gengamma_ols_ds = None

                # Build lineage trace t_births
                _xb_np_ds = _lin_ds["xb"].cpu().numpy()
                _xd_np_ds = _lin_ds["xd"].cpu().numpy()
                _T_np_ds = _lin_ds["T"].cpu().numpy()
                _t_birth_ds = 0.0
                _t_births_ds = []
                _fig_ds, (_ax_trace_ds, _ax_ds, _ax_zoom_ds) = plt.subplots(
                    3, 1, figsize=(32, 13.5), sharex=True, constrained_layout=True
                )
                for _k_ds in range(len(_T_np_ds)):
                    _t_births_ds.append(_t_birth_ds)
                    _xb_k_ds = float(_xb_np_ds[_k_ds])
                    _xd_k_ds = float(_xd_np_ds[_k_ds])
                    _T_k_ds = float(_T_np_ds[_k_ds])
                    if not (np.isfinite(_T_k_ds) and _T_k_ds > 0):
                        continue
                    _t_div_ds = _t_birth_ds + _T_k_ds
                    if _xb_k_ds > 0 and np.isfinite(_xb_k_ds) and np.isfinite(_xd_k_ds):
                        _alpha_k_ds = np.log(_xd_k_ds / _xb_k_ds) / _T_k_ds
                        _ts_ds = np.linspace(_t_birth_ds, _t_div_ds, 50)
                        _xs_ds = _xb_k_ds * np.exp(_alpha_k_ds * (_ts_ds - _t_birth_ds))
                        _ax_trace_ds.plot(_ts_ds, _xs_ds, color="tab:green")
                        if _k_ds < len(_T_np_ds) - 1:
                            _ax_trace_ds.axvline(_t_div_ds, color="tab:green", linestyle="--", linewidth=0.8, alpha=0.6)
                            _ax_ds.axvline(_t_div_ds, color="tab:green", linestyle="--", linewidth=0.8, alpha=0.6)
                            _ax_zoom_ds.axvline(_t_div_ds, color="tab:green", linestyle="--", linewidth=0.8, alpha=0.6)
                    _t_birth_ds = _t_div_ds
                _t_births_ds = np.array(_t_births_ds)
                _ax_trace_ds.set_xlabel("dimensionless time t")
                _ax_trace_ds.set_ylabel("dimensionless cell size x(t)")
                _ax_trace_ds.set_title(f"Lineage trace (dimensionless) — lineage_{_lid_ds} [{_ds_display}]")

                _pct_ll_s_ds = None
                _pct_ll_a_ds = None
                _pct_ll_lfc_ds = None
                _pct_ll_fptd_ds = None
                _pct_ll_gamma_ds = None
                _pct_ll_gaussian_ds = None
                _pct_ll_lognormal_ds = None
                _fin_s_ds = np.array([], dtype=float)
                _fin_a_ds = np.array([], dtype=float)
                _fin_lfc_ds = np.array([], dtype=float)
                _fin_fptd_ds = np.array([], dtype=float)
                _fin_gamma_ds = np.array([], dtype=float)
                _fin_gaussian_ds = np.array([], dtype=float)
                _fin_lognormal_ds = np.array([], dtype=float)
                _pct_ll_lognormal_lasso_C_ds = None
                _fin_lognormal_lasso_C_ds = np.array([], dtype=float)
                _pct_ll_lognormal_reduced_ds = None
                _fin_lognormal_reduced_ds = np.array([], dtype=float)
                _pct_ll_gengamma_ols_ds = None
                _fin_gengamma_ols_ds = np.array([], dtype=float)
                if _ll_s_ds is not None:
                    _n_s_ds = min(len(_t_births_ds), len(_ll_s_ds))
                    _lik_s_ds = _ll_s_ds[:_n_s_ds]
                    _mask_s_ds = np.isfinite(_lik_s_ds)
                    _fin_s_ds = _ll_s_ds[np.isfinite(_ll_s_ds)]
                    if _fin_s_ds.size > 0:
                        _pct_ll_s_ds = float(np.percentile(_fin_s_ds, args.ll_percentile))
                        _above_s_ds = _fin_s_ds[_fin_s_ds > _pct_ll_s_ds]
                        _score_s_ds = float(np.mean(_above_s_ds)) if len(_above_s_ds) > 0 else -1e30
                        _lbl_s_ds = (
                            f"sizer  (mean ll={np.mean(_fin_s_ds):.2f},"
                            f" median ll={np.median(_fin_s_ds):.2f},"
                            f" score={_score_s_ds:.2f})"
                        )
                    else:
                        _pct_ll_s_ds = None
                        _lbl_s_ds = "sizer"
                    _ax_ds.plot(
                        _t_births_ds[:_n_s_ds][_mask_s_ds], _lik_s_ds[_mask_s_ds],
                        label=_lbl_s_ds, marker="o", color="tab:blue",
                    )
                    if _pct_ll_s_ds is not None:
                        _ax_ds.axhline(_pct_ll_s_ds, color="tab:blue", linestyle="--", linewidth=1.2)
                if _ll_a_ds is not None:
                    _n_a_ds = min(len(_t_births_ds), len(_ll_a_ds))
                    _lik_a_ds = _ll_a_ds[:_n_a_ds]
                    _mask_a_ds = np.isfinite(_lik_a_ds)
                    _fin_a_ds = _ll_a_ds[np.isfinite(_ll_a_ds)]
                    if _fin_a_ds.size > 0:
                        _pct_ll_a_ds = float(np.percentile(_fin_a_ds, args.ll_percentile))
                        _above_a_ds = _fin_a_ds[_fin_a_ds > _pct_ll_a_ds]
                        _score_a_ds = float(np.mean(_above_a_ds)) if len(_above_a_ds) > 0 else -1e30
                        _lbl_a_ds = (
                            f"adder  (mean ll={np.mean(_fin_a_ds):.2f},"
                            f" median ll={np.median(_fin_a_ds):.2f},"
                            f" score={_score_a_ds:.2f})"
                        )
                    else:
                        _pct_ll_a_ds = None
                        _lbl_a_ds = "adder"
                    _ax_ds.plot(
                        _t_births_ds[:_n_a_ds][_mask_a_ds], _lik_a_ds[_mask_a_ds],
                        label=_lbl_a_ds, marker="s", color="tab:orange",
                    )
                    if _pct_ll_a_ds is not None:
                        _ax_ds.axhline(_pct_ll_a_ds, color="tab:orange", linestyle="--", linewidth=1.2)
                if _ll_lfc_ds is not None:
                    _n_lfc_ds = min(len(_t_births_ds), len(_ll_lfc_ds))
                    _lik_lfc_ds = _ll_lfc_ds[:_n_lfc_ds]
                    _mask_lfc_ds = np.isfinite(_lik_lfc_ds)
                    _fin_lfc_ds = _ll_lfc_ds[np.isfinite(_ll_lfc_ds)]
                    if _fin_lfc_ds.size > 0:
                        _pct_ll_lfc_ds = float(np.percentile(_fin_lfc_ds, args.ll_percentile))
                        _above_lfc_ds = _fin_lfc_ds[_fin_lfc_ds > _pct_ll_lfc_ds]
                        _score_lfc_ds = float(np.mean(_above_lfc_ds)) if len(_above_lfc_ds) > 0 else -1e30
                        _lbl_lfc_ds = (
                            f"lfc  (mean ll={np.mean(_fin_lfc_ds):.2f},"
                            f" median ll={np.median(_fin_lfc_ds):.2f},"
                            f" score={_score_lfc_ds:.2f})"
                        )
                    else:
                        _pct_ll_lfc_ds = None
                        _lbl_lfc_ds = "lfc"
                    _ax_ds.plot(
                        _t_births_ds[:_n_lfc_ds][_mask_lfc_ds], _lik_lfc_ds[_mask_lfc_ds],
                        label=_lbl_lfc_ds, marker="^", color="tab:green",
                    )
                    if _pct_ll_lfc_ds is not None:
                        _ax_ds.axhline(_pct_ll_lfc_ds, color="tab:green", linestyle="--", linewidth=1.2)
                if _ll_fptd_ds is not None:
                    _n_fptd_ds = min(len(_t_births_ds), len(_ll_fptd_ds))
                    _lik_fptd_ds = _ll_fptd_ds[:_n_fptd_ds]
                    _mask_fptd_ds = np.isfinite(_lik_fptd_ds)
                    _fin_fptd_ds = _ll_fptd_ds[np.isfinite(_ll_fptd_ds)]
                    if _fin_fptd_ds.size > 0:
                        _pct_ll_fptd_ds = float(np.percentile(_fin_fptd_ds, args.ll_percentile))
                        _lbl_fptd_ds = (
                            f"fptd  (mean ll={np.mean(_fin_fptd_ds):.2f},"
                            f" median ll={np.median(_fin_fptd_ds):.2f})"
                        )
                    else:
                        _pct_ll_fptd_ds = None
                        _lbl_fptd_ds = "fptd"
                    _ax_ds.plot(
                        _t_births_ds[:_n_fptd_ds][_mask_fptd_ds], _lik_fptd_ds[_mask_fptd_ds],
                        label=_lbl_fptd_ds, marker="D", color="tab:red",
                    )
                    if _pct_ll_fptd_ds is not None:
                        _ax_ds.axhline(_pct_ll_fptd_ds, color="tab:red", linestyle="--", linewidth=1.2)
                if _ll_gamma_ds is not None:
                    _n_gamma_ds = min(len(_t_births_ds), len(_ll_gamma_ds))
                    _lik_gamma_ds = _ll_gamma_ds[:_n_gamma_ds]
                    _mask_gamma_ds = np.isfinite(_lik_gamma_ds)
                    _fin_gamma_ds = _ll_gamma_ds[np.isfinite(_ll_gamma_ds)]
                    if _fin_gamma_ds.size > 0:
                        _pct_ll_gamma_ds = float(np.percentile(_fin_gamma_ds, args.ll_percentile))
                        _lbl_gamma_ds = (
                            f"gamma  (mean ll={np.mean(_fin_gamma_ds):.2f},"
                            f" median ll={np.median(_fin_gamma_ds):.2f})"
                        )
                    else:
                        _pct_ll_gamma_ds = None
                        _lbl_gamma_ds = "gamma"
                    _ax_ds.plot(
                        _t_births_ds[:_n_gamma_ds][_mask_gamma_ds], _lik_gamma_ds[_mask_gamma_ds],
                        label=_lbl_gamma_ds, marker="P", color="tab:purple",
                    )
                    if _pct_ll_gamma_ds is not None:
                        _ax_ds.axhline(_pct_ll_gamma_ds, color="tab:purple", linestyle="--", linewidth=1.2)
                if _ll_gaussian_ds is not None:
                    _n_gaussian_ds = min(len(_t_births_ds), len(_ll_gaussian_ds))
                    _lik_gaussian_ds = _ll_gaussian_ds[:_n_gaussian_ds]
                    _mask_gaussian_ds = np.isfinite(_lik_gaussian_ds)
                    _fin_gaussian_ds = _ll_gaussian_ds[np.isfinite(_ll_gaussian_ds)]
                    if _fin_gaussian_ds.size > 0:
                        _pct_ll_gaussian_ds = float(np.percentile(_fin_gaussian_ds, args.ll_percentile))
                        _lbl_gaussian_ds = (
                            f"gaussian  (mean ll={np.mean(_fin_gaussian_ds):.2f},"
                            f" median ll={np.median(_fin_gaussian_ds):.2f})"
                        )
                    else:
                        _pct_ll_gaussian_ds = None
                        _lbl_gaussian_ds = "gaussian"
                    _ax_ds.plot(
                        _t_births_ds[:_n_gaussian_ds][_mask_gaussian_ds], _lik_gaussian_ds[_mask_gaussian_ds],
                        label=_lbl_gaussian_ds, marker="X", color="tab:brown",
                    )
                    if _pct_ll_gaussian_ds is not None:
                        _ax_ds.axhline(_pct_ll_gaussian_ds, color="tab:brown", linestyle="--", linewidth=1.2)
                if _ll_lognormal_ds is not None:
                    _n_lognormal_ds = min(len(_t_births_ds), len(_ll_lognormal_ds))
                    _lik_lognormal_ds = _ll_lognormal_ds[:_n_lognormal_ds]
                    _mask_lognormal_ds = np.isfinite(_lik_lognormal_ds)
                    _fin_lognormal_ds = _ll_lognormal_ds[np.isfinite(_ll_lognormal_ds)]
                    if _fin_lognormal_ds.size > 0:
                        _pct_ll_lognormal_ds = float(np.percentile(_fin_lognormal_ds, args.ll_percentile))
                        _lbl_lognormal_ds = (
                            f"lognormal  (mean ll={np.mean(_fin_lognormal_ds):.2f},"
                            f" median ll={np.median(_fin_lognormal_ds):.2f})"
                        )
                    else:
                        _pct_ll_lognormal_ds = None
                        _lbl_lognormal_ds = "lognormal"
                    _ax_ds.plot(
                        _t_births_ds[:_n_lognormal_ds][_mask_lognormal_ds], _lik_lognormal_ds[_mask_lognormal_ds],
                        label=_lbl_lognormal_ds, marker="*", color="tab:pink",
                    )
                    if _pct_ll_lognormal_ds is not None:
                        _ax_ds.axhline(_pct_ll_lognormal_ds, color="tab:pink", linestyle="--", linewidth=1.2)

                if _ll_lognormal_lasso_C_ds is not None:
                    _n_lognormal_lasso_C_ds = min(len(_t_births_ds), len(_ll_lognormal_lasso_C_ds))
                    _lik_lognormal_lasso_C_ds = _ll_lognormal_lasso_C_ds[:_n_lognormal_lasso_C_ds]
                    _mask_lognormal_lasso_C_ds = np.isfinite(_lik_lognormal_lasso_C_ds)
                    _fin_lognormal_lasso_C_ds = _ll_lognormal_lasso_C_ds[np.isfinite(_ll_lognormal_lasso_C_ds)]
                    if _fin_lognormal_lasso_C_ds.size > 0:
                        _pct_ll_lognormal_lasso_C_ds = float(np.percentile(_fin_lognormal_lasso_C_ds, args.ll_percentile))
                        _lbl_lognormal_lasso_C_ds = (
                            f"lognormal_lasso_C  (mean ll={np.mean(_fin_lognormal_lasso_C_ds):.2f},"
                            f" median ll={np.median(_fin_lognormal_lasso_C_ds):.2f})"
                        )
                    else:
                        _pct_ll_lognormal_lasso_C_ds = None
                        _lbl_lognormal_lasso_C_ds = "lognormal_lasso_C"
                    _ax_ds.plot(
                        _t_births_ds[:_n_lognormal_lasso_C_ds][_mask_lognormal_lasso_C_ds],
                        _lik_lognormal_lasso_C_ds[_mask_lognormal_lasso_C_ds],
                        label=_lbl_lognormal_lasso_C_ds, marker="v", color="tab:cyan",
                    )
                    if _pct_ll_lognormal_lasso_C_ds is not None:
                        _ax_ds.axhline(_pct_ll_lognormal_lasso_C_ds, color="tab:cyan", linestyle="--", linewidth=1.2)

                if _ll_lognormal_reduced_ds is not None:
                    _n_lognormal_reduced_ds = min(len(_t_births_ds), len(_ll_lognormal_reduced_ds))
                    _lik_lognormal_reduced_ds = _ll_lognormal_reduced_ds[:_n_lognormal_reduced_ds]
                    _mask_lognormal_reduced_ds = np.isfinite(_lik_lognormal_reduced_ds)
                    _fin_lognormal_reduced_ds = _ll_lognormal_reduced_ds[np.isfinite(_ll_lognormal_reduced_ds)]
                    if _fin_lognormal_reduced_ds.size > 0:
                        _pct_ll_lognormal_reduced_ds = float(np.percentile(_fin_lognormal_reduced_ds, args.ll_percentile))
                        _lbl_lognormal_reduced_ds = (
                            f"lognormal_reduced  (mean ll={np.mean(_fin_lognormal_reduced_ds):.2f},"
                            f" median ll={np.median(_fin_lognormal_reduced_ds):.2f})"
                        )
                    else:
                        _pct_ll_lognormal_reduced_ds = None
                        _lbl_lognormal_reduced_ds = "lognormal_reduced"
                    _ax_ds.plot(
                        _t_births_ds[:_n_lognormal_reduced_ds][_mask_lognormal_reduced_ds],
                        _lik_lognormal_reduced_ds[_mask_lognormal_reduced_ds],
                        label=_lbl_lognormal_reduced_ds, marker="h", color="teal",
                    )
                    if _pct_ll_lognormal_reduced_ds is not None:
                        _ax_ds.axhline(_pct_ll_lognormal_reduced_ds, color="teal", linestyle="--", linewidth=1.2)

                if _ll_gengamma_ols_ds is not None:
                    _n_gengamma_ols_ds = min(len(_t_births_ds), len(_ll_gengamma_ols_ds))
                    _lik_gengamma_ols_ds = _ll_gengamma_ols_ds[:_n_gengamma_ols_ds]
                    _mask_gengamma_ols_ds = np.isfinite(_lik_gengamma_ols_ds)
                    _fin_gengamma_ols_ds = _ll_gengamma_ols_ds[np.isfinite(_ll_gengamma_ols_ds)]
                    if _fin_gengamma_ols_ds.size > 0:
                        _pct_ll_gengamma_ols_ds = float(np.percentile(_fin_gengamma_ols_ds, args.ll_percentile))
                        _lbl_gengamma_ols_ds = (
                            f"gengamma_ols  (mean ll={np.mean(_fin_gengamma_ols_ds):.2f},"
                            f" median ll={np.median(_fin_gengamma_ols_ds):.2f})"
                        )
                    else:
                        _pct_ll_gengamma_ols_ds = None
                        _lbl_gengamma_ols_ds = "gengamma_ols"
                    _ax_ds.plot(
                        _t_births_ds[:_n_gengamma_ols_ds][_mask_gengamma_ols_ds],
                        _lik_gengamma_ols_ds[_mask_gengamma_ols_ds],
                        label=_lbl_gengamma_ols_ds, marker="8", color="tab:gray",
                    )
                    if _pct_ll_gengamma_ols_ds is not None:
                        _ax_ds.axhline(_pct_ll_gengamma_ols_ds, color="tab:gray", linestyle="--", linewidth=1.2)

                _ax_ds.set_xlabel("dimensionless time t")
                _ax_ds.set_ylabel("log-likelihood (per cell)")
                _ax_ds.set_title(f"Per-cell LL overlay (lineage_{_lid_ds}) [{_ds_display}]")
                _ax_ds.legend(frameon=False)
                _ax_ds.grid(alpha=0.25, linestyle="--")

                _all_pcts_ds = [v for v in (_pct_ll_s_ds, _pct_ll_a_ds, _pct_ll_lfc_ds,
                                            _pct_ll_fptd_ds, _pct_ll_gamma_ds,
                                            _pct_ll_gaussian_ds, _pct_ll_lognormal_ds,
                                            _pct_ll_lognormal_lasso_C_ds,
                                            _pct_ll_lognormal_reduced_ds,
                                            _pct_ll_gengamma_ols_ds)
                                if v is not None]
                if _all_pcts_ds:
                    if _ll_s_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_s_ds][_mask_s_ds], _lik_s_ds[_mask_s_ds],
                            label=_lbl_s_ds, marker="o", color="tab:blue",
                        )
                        if _pct_ll_s_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_s_ds, color="tab:blue", linestyle="--", linewidth=1.2)
                    if _ll_a_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_a_ds][_mask_a_ds], _lik_a_ds[_mask_a_ds],
                            label=_lbl_a_ds, marker="s", color="tab:orange",
                        )
                        if _pct_ll_a_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_a_ds, color="tab:orange", linestyle="--", linewidth=1.2)
                    if _ll_lfc_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_lfc_ds][_mask_lfc_ds], _lik_lfc_ds[_mask_lfc_ds],
                            label=_lbl_lfc_ds, marker="^", color="tab:green",
                        )
                        if _pct_ll_lfc_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_lfc_ds, color="tab:green", linestyle="--", linewidth=1.2)
                    if _ll_fptd_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_fptd_ds][_mask_fptd_ds], _lik_fptd_ds[_mask_fptd_ds],
                            label=_lbl_fptd_ds, marker="D", color="tab:red",
                        )
                        if _pct_ll_fptd_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_fptd_ds, color="tab:red", linestyle="--", linewidth=1.2)
                    if _ll_gamma_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_gamma_ds][_mask_gamma_ds], _lik_gamma_ds[_mask_gamma_ds],
                            label=_lbl_gamma_ds, marker="P", color="tab:purple",
                        )
                        if _pct_ll_gamma_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_gamma_ds, color="tab:purple", linestyle="--", linewidth=1.2)
                    if _ll_gaussian_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_gaussian_ds][_mask_gaussian_ds], _lik_gaussian_ds[_mask_gaussian_ds],
                            label=_lbl_gaussian_ds, marker="X", color="tab:brown",
                        )
                        if _pct_ll_gaussian_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_gaussian_ds, color="tab:brown", linestyle="--", linewidth=1.2)
                    if _ll_lognormal_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_lognormal_ds][_mask_lognormal_ds], _lik_lognormal_ds[_mask_lognormal_ds],
                            label=_lbl_lognormal_ds, marker="*", color="tab:pink",
                        )
                        if _pct_ll_lognormal_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_lognormal_ds, color="tab:pink", linestyle="--", linewidth=1.2)
                    if _ll_lognormal_lasso_C_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_lognormal_lasso_C_ds][_mask_lognormal_lasso_C_ds],
                            _lik_lognormal_lasso_C_ds[_mask_lognormal_lasso_C_ds],
                            label=_lbl_lognormal_lasso_C_ds, marker="v", color="tab:cyan",
                        )
                        if _pct_ll_lognormal_lasso_C_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_lognormal_lasso_C_ds, color="tab:cyan", linestyle="--", linewidth=1.2)
                    if _ll_lognormal_reduced_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_lognormal_reduced_ds][_mask_lognormal_reduced_ds],
                            _lik_lognormal_reduced_ds[_mask_lognormal_reduced_ds],
                            label=_lbl_lognormal_reduced_ds, marker="h", color="teal",
                        )
                        if _pct_ll_lognormal_reduced_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_lognormal_reduced_ds, color="teal", linestyle="--", linewidth=1.2)
                    if _ll_gengamma_ols_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_gengamma_ols_ds][_mask_gengamma_ols_ds],
                            _lik_gengamma_ols_ds[_mask_gengamma_ols_ds],
                            label=_lbl_gengamma_ols_ds, marker="8", color="tab:gray",
                        )
                        if _pct_ll_gengamma_ols_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_gengamma_ols_ds, color="tab:gray", linestyle="--", linewidth=1.2)
                    _zoom_bottom_ds = min(_all_pcts_ds)
                    _zoom_fin_parts_ds = [
                        arr for arr in (
                            _fin_s_ds, _fin_a_ds, _fin_lfc_ds,
                            _fin_fptd_ds, _fin_gamma_ds, _fin_gaussian_ds, _fin_lognormal_ds,
                            _fin_lognormal_lasso_C_ds, _fin_lognormal_reduced_ds, _fin_gengamma_ols_ds,
                        ) if arr.size > 0
                    ]
                    if _zoom_fin_parts_ds:
                        _all_fin_ds = np.concatenate(_zoom_fin_parts_ds)
                        _zoom_finite_ds = _all_fin_ds[np.isfinite(_all_fin_ds)]
                        _zoom_top_ds = float(np.max(_zoom_finite_ds)) if _zoom_finite_ds.size > 0 else _zoom_bottom_ds
                    else:
                        _zoom_top_ds = _zoom_bottom_ds
                    _ax_zoom_ds.set_ylim(bottom=_zoom_bottom_ds, top=_zoom_top_ds)
                    _ax_zoom_ds.set_xlabel("dimensionless time t")
                    _ax_zoom_ds.set_ylabel("log-likelihood (per cell)")
                    _ax_zoom_ds.set_title(f"Per-cell LL overlay ZOOMED (lineage_{_lid_ds}) [{_ds_display}]")
                    _ax_zoom_ds.legend(frameon=False)
                    _ax_zoom_ds.grid(alpha=0.25, linestyle="--")
                _fig_ds.savefig(os.path.join(_lin_dir_ds, "per_cell_ll_overlay.png"), dpi=_dpl_ds)
                plt.close(_fig_ds)

        # ---- Dataset-level per-cell LL CSV ----
        # Guard: only generate if the output CSV is missing.
        if not os.path.exists(args.out_cell_ll_dataset):
            if not os.path.exists(args.out):
                print(f"[per-cell LL] Skipping dataset-level cell LL CSV: results not found at {args.out}")
            else:
                print(f"[per-cell LL] Generating dataset-level cell LL CSV from {args.out} ...")
                _cell_rows: List[dict] = []
                for _ds_path_c, _ds_display_c in zip(args.datasets, names):
                    _ds_row_c = _ds_results_df[_ds_results_df["dataset"].astype(str) == str(_ds_display_c)]
                    if len(_ds_row_c) == 0:
                        continue
                    _ds_row_c = _ds_row_c.iloc[0]

                    _mu_s_c = float(_ds_row_c.get("mu_hat_sizer", np.nan))
                    _tau_s_c = float(_ds_row_c.get("tau_hat_sizer", np.nan))
                    _sig_s_c = float(_ds_row_c.get("sigma_hat_sizer", np.nan))
                    _mu_a_c = float(_ds_row_c.get("mu_hat_adder", np.nan))
                    _tau_a_c = float(_ds_row_c.get("tau_hat_adder", np.nan))
                    _sig_a_c = float(_ds_row_c.get("sigma_hat_adder", np.nan))
                    _beta_lfc_c = float(_ds_row_c.get("beta_hat_lfc", np.nan))
                    _sigma2_lfc_c = float(_ds_row_c.get("sigma2_zeta_hat_lfc", np.nan))
                    _truth_c = str(_ds_row_c.get("truth", ""))

                    _ok_s_c = np.isfinite(_mu_s_c) and np.isfinite(_tau_s_c) and np.isfinite(_sig_s_c)
                    _ok_a_c = np.isfinite(_mu_a_c) and np.isfinite(_tau_a_c) and np.isfinite(_sig_a_c)
                    _ok_lfc_c = np.isfinite(_beta_lfc_c) and np.isfinite(_sigma2_lfc_c) and _sigma2_lfc_c > 0

                    try:
                        _obs_c, _, _ids_c = load_observations_and_gt(_ds_path_c)
                    except Exception as _exc_c:
                        print(f"[per-cell LL] Cannot load dataset {_ds_display_c}: {_exc_c}")
                        continue

                    _L_c = _obs_c.shape[0]
                    _n_use_c = min(_L_c, int(args.max_lineages))
                    if not args.normalize_per_lineage:
                        try:
                            _obs_n_c, _U0_ds_c, _T0_ds_c = normalize_dataset(_obs_c)
                        except ValueError:
                            continue

                    for _lid_c in range(_n_use_c):
                        if args.normalize_per_lineage:
                            try:
                                _obs_n_lin_c, _U0_c, _T0_c = normalize_dataset(_obs_c[_lid_c : _lid_c + 1])
                            except ValueError:
                                continue
                            _lin_np_c = _obs_n_lin_c[0]
                        else:
                            _lin_np_c = _obs_n_c[_lid_c]
                            _U0_c, _T0_c = _U0_ds_c, _T0_ds_c

                        _lin_c = lineage_tensors(_lin_np_c, device=_dev_ds, alpha_cap=float(args.alpha_cap))
                        if not _lin_c:
                            continue

                        _lineage_id_c = int(_ids_c[_lid_c]) if _lid_c < len(_ids_c) else _lid_c

                        _ll_s_c = (
                            per_cell_contribs_for_lineage(
                                "sizer", _lin_c, _sur_sizer_ds, _mu_s_c, _tau_s_c, _sig_s_c, include_initial=True
                            )
                            if _ok_s_c else None
                        )
                        _ll_a_c = (
                            per_cell_contribs_for_lineage(
                                "adder", _lin_c, _sur_adder_ds, _mu_a_c, _tau_a_c, _sig_a_c, include_initial=True
                            )
                            if _ok_a_c else None
                        )
                        _ll_lfc_c = None
                        if _ok_lfc_c:
                            _alpha_c = _lin_c["alpha"].cpu().numpy()
                            _T_c = _lin_c["T"].cpu().numpy()
                            _xb_c = _lin_c["xb"].cpu().numpy()
                            _phi_c = _alpha_c * _T_c
                            _valid_c = np.isfinite(_phi_c) & np.isfinite(_xb_c) & (_xb_c > 0)
                            _ll_lfc_c = np.full(len(_phi_c), np.nan)
                            if _valid_c.any():
                                _log_2xb_c = np.log(np.maximum(2.0 * _xb_c[_valid_c], 1e-12))
                                _mean_c = np.log(2.0) - _beta_lfc_c * _log_2xb_c
                                _ll_lfc_c[_valid_c] = (
                                    -0.5 * np.log(2 * np.pi * _sigma2_lfc_c)
                                    - 0.5 * (_phi_c[_valid_c] - _mean_c) ** 2 / _sigma2_lfc_c
                                )

                        _ll_fptd_c = None
                        if sur_fptd_main is not None and "f" in _lin_c:
                            _ll_fptd_c = fptd_loglik_per_cell(sur_fptd_main, _lin_c)
                        _ll_gamma_c = None
                        if sur_gamma_main is not None and "f" in _lin_c:
                            _ll_gamma_c = gamma_loglik_per_cell(sur_gamma_main, _lin_c)
                        _ll_gaussian_c = None
                        if sur_gaussian_main is not None and "f" in _lin_c:
                            _ll_gaussian_c = gaussian_loglik_per_cell(sur_gaussian_main, _lin_c)
                        _ll_lognormal_c = None
                        if sur_lognormal_main is not None and "f" in _lin_c:
                            _ll_lognormal_c = lognormal_loglik_per_cell(sur_lognormal_main, _lin_c)
                        _ll_lognormal_lasso_C_c = None
                        if sur_lasso_ln_main is not None:
                            _ll_lognormal_lasso_C_c = lognormal_lasso_C_loglik_per_cell(sur_lasso_ln_main, _lin_c)
                        _ll_lognormal_reduced_c = None
                        if sur_lognormal_red_main is not None:
                            _ll_lognormal_reduced_c = lognormal_reduced_loglik_per_cell(sur_lognormal_red_main, _lin_c)
                        _ll_gengamma_ols_c = None
                        if sur_gengamma_ols_main is not None and "f" in _lin_c:
                            _ll_gengamma_ols_c = gengamma_ols_loglik_per_cell(sur_gengamma_ols_main, _lin_c)

                        _n_cells_c = len(_lin_c["T"])
                        for _cell_idx_c in range(_n_cells_c):
                            _row_c = {
                                "dataset": _ds_display_c,
                                "lineage_id": _lineage_id_c,
                                "lineage_idx": _lid_c,
                                "cell_idx": _cell_idx_c,
                                "truth": _truth_c,
                                "U0": _U0_c,
                                "T0": _T0_c,
                            }
                            if _ok_s_c and _ll_s_c is not None and _cell_idx_c < len(_ll_s_c):
                                _row_c["ll_cell_sizer"] = float(_ll_s_c[_cell_idx_c])
                            if _ok_a_c and _ll_a_c is not None and _cell_idx_c < len(_ll_a_c):
                                _row_c["ll_cell_adder"] = float(_ll_a_c[_cell_idx_c])
                            if _ok_lfc_c and _ll_lfc_c is not None and _cell_idx_c < len(_ll_lfc_c):
                                _row_c["ll_cell_lfc"] = float(_ll_lfc_c[_cell_idx_c])
                            if _ll_fptd_c is not None and _cell_idx_c < len(_ll_fptd_c):
                                _row_c["ll_cell_fptd"] = float(_ll_fptd_c[_cell_idx_c])
                            if _ll_gamma_c is not None and _cell_idx_c < len(_ll_gamma_c):
                                _row_c["ll_cell_gamma"] = float(_ll_gamma_c[_cell_idx_c])
                            if _ll_gaussian_c is not None and _cell_idx_c < len(_ll_gaussian_c):
                                _row_c["ll_cell_gaussian"] = float(_ll_gaussian_c[_cell_idx_c])
                            if _ll_lognormal_c is not None and _cell_idx_c < len(_ll_lognormal_c):
                                _row_c["ll_cell_lognormal"] = float(_ll_lognormal_c[_cell_idx_c])
                            if _ll_lognormal_lasso_C_c is not None and _cell_idx_c < len(_ll_lognormal_lasso_C_c):
                                _row_c["ll_cell_lognormal_lasso_C"] = float(_ll_lognormal_lasso_C_c[_cell_idx_c])
                            if _ll_lognormal_reduced_c is not None and _cell_idx_c < len(_ll_lognormal_reduced_c):
                                _row_c["ll_cell_lognormal_reduced"] = float(_ll_lognormal_reduced_c[_cell_idx_c])
                            if _ll_gengamma_ols_c is not None and _cell_idx_c < len(_ll_gengamma_ols_c):
                                _row_c["ll_cell_gengamma_ols"] = float(_ll_gengamma_ols_c[_cell_idx_c])
                            _cell_rows.append(_row_c)

                os.makedirs(os.path.dirname(os.path.abspath(args.out_cell_ll_dataset)), exist_ok=True)
                pd.DataFrame(_cell_rows).to_csv(args.out_cell_ll_dataset, index=False)
                print(f"[per-cell LL] Saved dataset-level cell LL CSV: {args.out_cell_ll_dataset} ({len(_cell_rows)} rows)")


    # ----------------------------------------------------------------
    # Per-lineage mode (--perLineage)
    # ----------------------------------------------------------------
    if args.perLineage:
        # Distinct output CSV so we don't overwrite per-dataset results
        pl_out = os.path.join(plot_save_dir, "ml_per_lineage_results_v2.csv")
        # Per-lineage plots live under plot_save_dir / <dataset> / per_lineage|pooled
        pl_global_pooled_dir = os.path.join(plot_save_dir, "pooled")
        pl_global_summary_path = os.path.join(pl_global_pooled_dir, "per_lineage_summary.json")

        if not os.path.exists(pl_global_summary_path):
            rng_pl = np.random.default_rng(args.seed)
            dev_pl = torch.device(args.device)

            sur_sizer_pl = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device) if "sizer" in active_mechanisms else None
            sur_adder_pl = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device) if "adder" in active_mechanisms else None

            all_rows: List[dict] = []

            for ds_path, ds_display in zip(args.datasets, names):
                truth = infer_truth_from_name(ds_path)
                print(f"\n=== [perLineage] Dataset: {ds_path} (truth={truth}) ===")

                obs, gt_theta_u_list, lineage_ids = load_observations_and_gt(ds_path)
                L, _G, _ = obs.shape
                n_use = min(L, int(args.max_lineages))

                # When normalize_per_lineage is off, compute dataset-wide U0/T0 once
                if not args.normalize_per_lineage:
                    try:
                        obs_n_full, U0_ds, T0_ds = normalize_dataset(obs)
                    except ValueError:
                        print(f"[perLineage] Could not normalize dataset {ds_display}, skipping.")
                        continue
                else:
                    # normalize_per_lineage is True: per-lineage normalization done inside the loop below
                    obs_n_full = None
                    U0_ds = T0_ds = None

                ds_rows: List[dict] = []
                ds_safe = _safe_name(ds_display)
                ds_pl_dir = os.path.join(plot_save_dir, ds_safe, "per_lineage")
                ds_pooled_dir = os.path.join(plot_save_dir, ds_safe)

                for lid in tqdm(range(n_use), desc=f"[perLineage] {Path(ds_path).name}", unit="lin"):
                    if args.normalize_per_lineage:
                        # Normalize this lineage independently
                        obs_lin_slice = obs[lid : lid + 1]
                        try:
                            obs_n_lin, U0, T0 = normalize_dataset(obs_lin_slice)
                        except ValueError:
                            continue
                        lin_np = obs_n_lin[0]  # shape (G, 4)
                    else:
                        # Use dataset-wide normalization constants
                        U0, T0 = U0_ds, T0_ds
                        lin_np = obs_n_full[lid]  # shape (G, 4)

                    lin = lineage_tensors(lin_np, device=dev_pl, alpha_cap=float(args.alpha_cap))
                    if not lin:
                        continue

                    # Per-lineage MLE (single-element lineage list)
                    if "sizer" in active_mechanisms:
                        ll_s, th_s = fit_theta_mle_dataset(
                            [lin], "sizer", sur_sizer_pl, bounds_all["sizer"],
                            steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                            restarts=args.restarts, presample=args.presample,
                            presample_topk=args.presample_topk,
                            rng=rng_pl, verbose=args.verbose, batch_size=int(args.batch_size),
                            percentile=args.ll_percentile,
                        )
                    else:
                        ll_s, th_s = np.nan, None
                    if "adder" in active_mechanisms:
                        ll_a, th_a = fit_theta_mle_dataset(
                            [lin], "adder", sur_adder_pl, bounds_all["adder"],
                            steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                            restarts=args.restarts, presample=args.presample,
                            presample_topk=args.presample_topk,
                            rng=rng_pl, verbose=args.verbose, batch_size=int(args.batch_size),
                            percentile=args.ll_percentile,
                        )
                    else:
                        ll_a, th_a = np.nan, None
                    if "lfc" in active_mechanisms:
                        ll_lfc, th_lfc = fit_lfc_mle_dataset([lin], bounds_lfc=bounds_all["lfc"], percentile=args.ll_percentile)
                    else:
                        ll_lfc, th_lfc = np.nan, None

                    ok_s = (th_s is not None) and np.isfinite(ll_s) and (ll_s > -1e20)
                    ok_a = (th_a is not None) and np.isfinite(ll_a) and (ll_a > -1e20)
                    ok_lfc = (th_lfc is not None) and np.isfinite(ll_lfc) and (ll_lfc > -1e20)

                    # Compute per-cell LL medians from the same contributions used for the sum
                    if ok_s:
                        _contribs_s = per_cell_contribs_for_lineage(
                            "sizer", lin, sur_sizer_pl, th_s[0], th_s[1], th_s[2]
                        )
                        ll_sizer_median = float(np.median(_contribs_s))
                        _fin_cs = _contribs_s[np.isfinite(_contribs_s)]
                        if _fin_cs.size > 0:
                            _min_ll_cs = float(np.percentile(_fin_cs, args.ll_percentile))
                            _above_cs = _fin_cs[_fin_cs > _min_ll_cs]
                            score_sizer = float(np.mean(_above_cs)) if len(_above_cs) > 0 else -1e30
                        else:
                            score_sizer = np.nan
                    else:
                        ll_sizer_median = np.nan
                        score_sizer = np.nan

                    if ok_a:
                        _contribs_a = per_cell_contribs_for_lineage(
                            "adder", lin, sur_adder_pl, th_a[0], th_a[1], th_a[2]
                        )
                        ll_adder_median = float(np.median(_contribs_a))
                        _fin_ca = _contribs_a[np.isfinite(_contribs_a)]
                        if _fin_ca.size > 0:
                            _min_ll_ca = float(np.percentile(_fin_ca, args.ll_percentile))
                            _above_ca = _fin_ca[_fin_ca > _min_ll_ca]
                            score_adder = float(np.mean(_above_ca)) if len(_above_ca) > 0 else -1e30
                        else:
                            score_adder = np.nan
                    else:
                        ll_adder_median = np.nan
                        score_adder = np.nan

                    # 3-way prediction: argmax(ll_sizer, ll_adder, ll_lfc) among valid hypotheses
                    _valid_lls = {}
                    if ok_s:
                        _valid_lls["sizer"] = ll_s
                    if ok_a:
                        _valid_lls["adder"] = ll_a
                    if ok_lfc:
                        _valid_lls["lfc"] = ll_lfc

                    if len(_valid_lls) == 0:
                        pred = "undetermined"
                    else:
                        pred = max(_valid_lls, key=_valid_lls.get)

                    log_r = (ll_s - ll_a) if (ok_s and ok_a) else (np.inf if ok_s else (-np.inf if ok_a else np.nan))
                    log_r_sizer_lfc = (ll_s - ll_lfc) if (ok_s and ok_lfc) else (np.inf if ok_s else (-np.inf if ok_lfc else np.nan))
                    log_r_adder_lfc = (ll_a - ll_lfc) if (ok_a and ok_lfc) else (np.inf if ok_a else (-np.inf if ok_lfc else np.nan))

                    mu_s, tau_s, sig_s = th_s if th_s is not None else (float("nan"), float("nan"), float("nan"))
                    mu_a, tau_a, sig_a = th_a if th_a is not None else (float("nan"), float("nan"), float("nan"))
                    beta_lfc, sigma2_lfc = th_lfc if th_lfc is not None else (float("nan"), float("nan"))
                    print(
                        f"  [Dataset: {ds_display} | Lineage {lid + 1} / {n_use}]\n"
                        f"    Normalization : U0={U0:.4f}, T0={T0:.4f}\n"
                        f"    Sizer MLE     : mu={mu_s:.3f}, tau={tau_s:.3f}, sigma={sig_s:.3f}  |  ll_sizer={ll_s:.2f}\n"
                        f"    Adder MLE     : mu={mu_a:.3f}, tau={tau_a:.3f}, sigma={sig_a:.3f}  |  ll_adder={ll_a:.2f}\n"
                        f"    LFC MLE       : beta={beta_lfc:.3f}, sigma2_zeta={sigma2_lfc:.3f}  |  ll_lfc={ll_lfc:.2f}\n"
                        f"    Decision      : pred={pred}, log_r={str(log_r)}"
                    )

                    # Per-lineage GT
                    gt_mu = gt_sig = gt_tau = np.nan
                    gt_mu_dim = gt_sig_dim = gt_tau_dim = np.nan
                    if gt_theta_u_list is not None:
                        gt_entry = gt_theta_u_list[lid]
                        if isinstance(gt_entry, dict):
                            gt_mu = float(gt_entry.get("mu_u", np.nan))
                            gt_sig = float(gt_entry.get("sigma_u", np.nan))
                            gt_tau = float(gt_entry.get("tau_u", np.nan))
                            if np.isfinite(gt_mu):
                                gt_mu_dim = gt_mu / U0
                            if np.isfinite(gt_sig):
                                gt_sig_dim = gt_sig / U0
                            if np.isfinite(gt_tau):
                                gt_tau_dim = gt_tau / T0

                    row = {
                        "dataset": ds_display,
                        "lineage_id": int(lineage_ids[lid]),
                        "lineage_idx": lid,
                        "truth": truth,
                        "pred": pred,
                        "log_r": log_r,
                        "ll_sizer": ll_s,
                        "ll_adder": ll_a,
                        "ll_lfc": ll_lfc,
                        "ll_sizer_median": ll_sizer_median,
                        "ll_adder_median": ll_adder_median,
                        "score_sizer": score_sizer,
                        "score_adder": score_adder,
                        "mu_hat_sizer": (np.nan if th_s is None else th_s[0]),
                        "tau_hat_sizer": (np.nan if th_s is None else th_s[1]),
                        "sigma_hat_sizer": (np.nan if th_s is None else th_s[2]),
                        "mu_hat_adder": (np.nan if th_a is None else th_a[0]),
                        "tau_hat_adder": (np.nan if th_a is None else th_a[1]),
                        "sigma_hat_adder": (np.nan if th_a is None else th_a[2]),
                        "beta_hat_lfc": (np.nan if th_lfc is None else th_lfc[0]),
                        "sigma2_zeta_hat_lfc": (np.nan if th_lfc is None else th_lfc[1]),
                        "log_r_sizer_lfc": log_r_sizer_lfc,
                        "log_r_adder_lfc": log_r_adder_lfc,
                        "U0": U0,
                        "T0": T0,
                        "n_cycles": int(lin["T"].shape[0]),
                        "gt_mu_u": gt_mu,
                        "gt_tau_u": gt_tau,
                        "gt_sigma_u": gt_sig,
                        "gt_mu_u_dim": gt_mu_dim,
                        "gt_tau_u_dim": gt_tau_dim,
                        "gt_sigma_u_dim": gt_sig_dim,
                    }
                    ds_rows.append(row)
                    all_rows.append(row)

                    # Create perLineage folder (placeholder; can hold perLineage artefacts)
                    lin_dir = os.path.join(ds_pl_dir, f"lineage_{lid}")
                    os.makedirs(lin_dir, exist_ok=True)
                    # Per-lineage plots (skip if both th_s and th_a are None)
                    if th_s is not None or th_a is not None:
                        _dpl = 160
                        _gn = 30
                        _lvl = 25

                        def _lin_ll_eval(mu, tau, sigma, hyp):
                            _sur = sur_sizer_pl if hyp == "sizer" else sur_adder_pl
                            _c = per_cell_contribs_for_lineage(
                                hyp, lin, _sur, mu, tau, sigma, include_initial=True
                            )
                            _fin = _c[np.isfinite(_c)]
                            if len(_fin) == 0:
                                return -1e30
                            _min_ll = np.percentile(_fin, args.ll_percentile)
                            _above = _fin[_fin > _min_ll]
                            if len(_above) == 0:
                                return -1e30
                            return float(np.mean(_above))

                        def _eval_contour_grid(xvals, yvals, mode, hyp, th0):
                            _mu0, _tau0, _sig0 = th0
                            _X, _Y = np.meshgrid(xvals, yvals, indexing="xy")
                            _Z = np.zeros_like(_X, dtype=float)
                            for _ii in range(_X.shape[0]):
                                for _jj in range(_X.shape[1]):
                                    if mode == "mu_tau":
                                        _th = (_X[_ii, _jj], _Y[_ii, _jj], _sig0)
                                    elif mode == "mu_sig":
                                        _th = (_X[_ii, _jj], _tau0, _Y[_ii, _jj])
                                    else:
                                        _th = (_mu0, _X[_ii, _jj], _Y[_ii, _jj])
                                    _Z[_ii, _jj] = _lin_ll_eval(_th[0], _th[1], _th[2], hyp)
                            _ll_mle = _lin_ll_eval(_mu0, _tau0, _sig0, hyp)
                            _Z = _Z - _ll_mle
                            return _X, _Y, _Z

                        def _save_combined_contour_fig(th_s, th_a, ok_s, ok_a,
                                                         mu_g_s, tau_g_s, sig_g_s,
                                                         mu_g_a, tau_g_a, sig_g_a,
                                                         out_path, fig_title_suffix=""):
                            _pct_int = int(round(args.ll_percentile))
                            _fig, _axes = plt.subplots(2, 3, figsize=(17.2, 10.4), constrained_layout=True)
                            # Pre-compute all grids
                            _grids_s = []
                            _grids_a = []
                            if ok_s:
                                _grids_s = [
                                    _eval_contour_grid(mu_g_s, tau_g_s, "mu_tau", "sizer", th_s),
                                    _eval_contour_grid(mu_g_s, sig_g_s, "mu_sig", "sizer", th_s),
                                    _eval_contour_grid(tau_g_s, sig_g_s, "tau_sig", "sizer", th_s),
                                ]
                            if ok_a:
                                _grids_a = [
                                    _eval_contour_grid(mu_g_a, tau_g_a, "mu_tau", "adder", th_a),
                                    _eval_contour_grid(mu_g_a, sig_g_a, "mu_sig", "adder", th_a),
                                    _eval_contour_grid(tau_g_a, sig_g_a, "tau_sig", "adder", th_a),
                                ]
                            # Row 0: sizer
                            if ok_s:
                                _mu0s, _tau0s, _sig0s = th_s
                                _row_info = [
                                    ([_mu0s], [_tau0s], "mu_u (dimensionless)", "tau_u (dimensionless)",
                                     f"sizer: (mu, tau) vary; sigma={_sig0s:.3g}"),
                                    ([_mu0s], [_sig0s], "mu_u (dimensionless)", "sigma_u (dimensionless)",
                                     f"sizer: (mu, sigma) vary; tau={_tau0s:.3g}"),
                                    ([_tau0s], [_sig0s], "tau_u (dimensionless)", "sigma_u (dimensionless)",
                                     f"sizer: (tau, sigma) vary; mu={_mu0s:.3g}"),
                                ]
                                for _c, ((_X, _Y, _Z), (_mx, _my, _xl, _yl, _ttl)) in enumerate(
                                    zip(_grids_s, _row_info)
                                ):
                                    _z_min, _z_max = float(np.nanmin(_Z)), float(np.nanmax(_Z))
                                    _levels_local = np.linspace(_z_min, _z_max, _lvl)
                                    _cs = _axes[0, _c].contourf(_X, _Y, _Z, levels=_levels_local)
                                    _cbar = _fig.colorbar(_cs, ax=_axes[0, _c], fraction=0.046, pad=0.04)
                                    _cbar.set_label(f"Δ P{_pct_int} log-likelihood (LL - LL_MLE)")
                                    _axes[0, _c].plot(_mx, _my, "k*", ms=10, label="MLE")
                                    _axes[0, _c].set_xlabel(_xl)
                                    _axes[0, _c].set_ylabel(_yl)
                                    _axes[0, _c].set_title(_ttl)
                                    _axes[0, _c].grid(alpha=0.25, linestyle="--")
                                    _axes[0, _c].legend(frameon=False, loc="best")
                            else:
                                for _c in range(3):
                                    _axes[0, _c].axis("off")
                                    _axes[0, _c].text(
                                        0.5, 0.5, "Sizer (no MLE)", ha="center", va="center",
                                        transform=_axes[0, _c].transAxes,
                                    )
                            # Row 1: adder
                            if ok_a:
                                _mu0a, _tau0a, _sig0a = th_a
                                _row_info = [
                                    ([_mu0a], [_tau0a], "mu_u (dimensionless)", "tau_u (dimensionless)",
                                     f"adder: (mu, tau) vary; sigma={_sig0a:.3g}"),
                                    ([_mu0a], [_sig0a], "mu_u (dimensionless)", "sigma_u (dimensionless)",
                                     f"adder: (mu, sigma) vary; tau={_tau0a:.3g}"),
                                    ([_tau0a], [_sig0a], "tau_u (dimensionless)", "sigma_u (dimensionless)",
                                     f"adder: (tau, sigma) vary; mu={_mu0a:.3g}"),
                                ]
                                for _c, ((_X, _Y, _Z), (_mx, _my, _xl, _yl, _ttl)) in enumerate(
                                    zip(_grids_a, _row_info)
                                ):
                                    _z_min, _z_max = float(np.nanmin(_Z)), float(np.nanmax(_Z))
                                    _levels_local = np.linspace(_z_min, _z_max, _lvl)
                                    _cs = _axes[1, _c].contourf(_X, _Y, _Z, levels=_levels_local)
                                    _cbar = _fig.colorbar(_cs, ax=_axes[1, _c], fraction=0.046, pad=0.04)
                                    _cbar.set_label(f"Δ P{_pct_int} log-likelihood (LL - LL_MLE)")
                                    _axes[1, _c].plot(_mx, _my, "k*", ms=10, label="MLE")
                                    _axes[1, _c].set_xlabel(_xl)
                                    _axes[1, _c].set_ylabel(_yl)
                                    _axes[1, _c].set_title(_ttl)
                                    _axes[1, _c].grid(alpha=0.25, linestyle="--")
                                    _axes[1, _c].legend(frameon=False, loc="best")
                            else:
                                for _c in range(3):
                                    _axes[1, _c].axis("off")
                                    _axes[1, _c].text(
                                        0.5, 0.5, "Adder (no MLE)", ha="center", va="center",
                                        transform=_axes[1, _c].transAxes,
                                    )
                            _fig.suptitle(
                                f"{ds_display} lineage_{lid} — P{_pct_int} LL contours {fig_title_suffix}",
                                fontsize=13,
                            )
                            _fig.savefig(out_path, dpi=_dpl)
                            plt.close(_fig)

                        # A) LL contours around MLE
                        if ok_s or ok_a:
                            _mu_g_s = _tau_g_s = _sig_g_s = None
                            _mu_g_a = _tau_g_a = _sig_g_a = None
                            if ok_s:
                                _mu0, _tau0, _sig0 = th_s
                                _frac = 0.35
                                _mu_g_s = np.linspace(max(_mu0 * (1 - _frac), 1e-6), _mu0 * (1 + _frac), _gn)
                                _sig_g_s = np.linspace(max(_sig0 * (1 - _frac), 1e-6), _sig0 * (1 + _frac), _gn)
                                _tau_lo = max(_tau0 * np.exp(-0.7), 1e-6)
                                _tau_hi = _tau0 * np.exp(0.7)
                                _tau_g_s = np.exp(np.linspace(np.log(_tau_lo), np.log(_tau_hi), _gn))
                            if ok_a:
                                _mu0, _tau0, _sig0 = th_a
                                _frac = 0.35
                                _mu_g_a = np.linspace(max(_mu0 * (1 - _frac), 1e-6), _mu0 * (1 + _frac), _gn)
                                _sig_g_a = np.linspace(max(_sig0 * (1 - _frac), 1e-6), _sig0 * (1 + _frac), _gn)
                                _tau_lo = max(_tau0 * np.exp(-0.7), 1e-6)
                                _tau_hi = _tau0 * np.exp(0.7)
                                _tau_g_a = np.exp(np.linspace(np.log(_tau_lo), np.log(_tau_hi), _gn))
                            _save_combined_contour_fig(
                                th_s, th_a, ok_s, ok_a,
                                _mu_g_s, _tau_g_s, _sig_g_s,
                                _mu_g_a, _tau_g_a, _sig_g_a,
                                os.path.join(lin_dir, "loglik_contours_around_mle.png"),
                                fig_title_suffix="around MLE",
                            )

                        # B) LL contours over full bounds
                        if ok_s or ok_a:
                            _mu_g_s = _tau_g_s = _sig_g_s = None
                            _mu_g_a = _tau_g_a = _sig_g_a = None
                            if ok_s:
                                _b = bounds_all["sizer"]
                                _mu_g_s = np.linspace(_b["mu"][0], _b["mu"][1], _gn)
                                _sig_g_s = np.linspace(_b["sigma"][0], _b["sigma"][1], _gn)
                                _tau_g_s = np.exp(
                                    np.linspace(np.log(_b["tau"][0]), np.log(_b["tau"][1]), _gn)
                                )
                            if ok_a:
                                _b = bounds_all["adder"]
                                _mu_g_a = np.linspace(_b["mu"][0], _b["mu"][1], _gn)
                                _sig_g_a = np.linspace(_b["sigma"][0], _b["sigma"][1], _gn)
                                _tau_g_a = np.exp(
                                    np.linspace(np.log(_b["tau"][0]), np.log(_b["tau"][1]), _gn)
                                )
                            _save_combined_contour_fig(
                                th_s, th_a, ok_s, ok_a,
                                _mu_g_s, _tau_g_s, _sig_g_s,
                                _mu_g_a, _tau_g_a, _sig_g_a,
                                os.path.join(lin_dir, "loglik_contours_full_bounds.png"),
                                fig_title_suffix="full bounds",
                            )

                        # B) Per-cell LL plots
                        _ll_s_cells = (
                            per_cell_contribs_for_lineage(
                                "sizer", lin, sur_sizer_pl, *th_s, include_initial=True
                            )
                            if ok_s else None
                        )
                        _ll_a_cells = (
                            per_cell_contribs_for_lineage(
                                "adder", lin, sur_adder_pl, *th_a, include_initial=True
                            )
                            if ok_a else None
                        )
                        # LFC per-cell LL contributions
                        _ll_lfc_cells = None
                        if ok_lfc and np.isfinite(beta_lfc) and np.isfinite(sigma2_lfc) and sigma2_lfc > 0:
                            _alpha_lfc = lin["alpha"].cpu().numpy()
                            _T_lfc = lin["T"].cpu().numpy()
                            _xb_lfc = lin["xb"].cpu().numpy()
                            _phi_lfc = _alpha_lfc * _T_lfc
                            _valid_lfc = np.isfinite(_phi_lfc) & np.isfinite(_xb_lfc) & (_xb_lfc > 0)
                            if _valid_lfc.any():
                                _mu_lfc = np.log(2.0) - beta_lfc * np.log(np.maximum(2.0 * _xb_lfc[_valid_lfc], 1e-12))
                                _ll_lfc_cells_valid = (
                                    -0.5 * np.log(2 * np.pi * sigma2_lfc)
                                    - 0.5 * (_phi_lfc[_valid_lfc] - _mu_lfc) ** 2 / sigma2_lfc
                                )
                                # Store as full array (nan where invalid) aligned with cell index
                                _ll_lfc_cells = np.full(len(_phi_lfc), np.nan)
                                _ll_lfc_cells[_valid_lfc] = _ll_lfc_cells_valid

                        _ll_fptd_cells = None
                        if sur_fptd_main is not None and "f" in lin:
                            try:
                                _ll_fptd_cells = fptd_loglik_per_cell(sur_fptd_main, lin)
                            except Exception:
                                _ll_fptd_cells = None
                        _ll_gamma_cells = None
                        if sur_gamma_main is not None and "f" in lin:
                            try:
                                _ll_gamma_cells = gamma_loglik_per_cell(sur_gamma_main, lin)
                            except Exception:
                                _ll_gamma_cells = None
                        _ll_gaussian_cells = None
                        if sur_gaussian_main is not None and "f" in lin:
                            try:
                                _ll_gaussian_cells = gaussian_loglik_per_cell(sur_gaussian_main, lin)
                            except Exception:
                                _ll_gaussian_cells = None
                        _ll_lognormal_cells = None
                        if sur_lognormal_main is not None and "f" in lin:
                            try:
                                _ll_lognormal_cells = lognormal_loglik_per_cell(sur_lognormal_main, lin)
                            except Exception:
                                _ll_lognormal_cells = None
                        _ll_lognormal_lasso_C_cells = None
                        if sur_lasso_ln_main is not None:
                            try:
                                _ll_lognormal_lasso_C_cells = lognormal_lasso_C_loglik_per_cell(sur_lasso_ln_main, lin)
                            except Exception:
                                _ll_lognormal_lasso_C_cells = None
                        _ll_lognormal_reduced_cells = None
                        if sur_lognormal_red_main is not None:
                            try:
                                _ll_lognormal_reduced_cells = lognormal_reduced_loglik_per_cell(sur_lognormal_red_main, lin)
                            except Exception:
                                _ll_lognormal_reduced_cells = None

                        # per_cell_ll_distributions.png
                        _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
                        if _ll_s_cells is not None:
                            _axes[0].bar(np.arange(len(_ll_s_cells)), _ll_s_cells, color="tab:blue")
                            _axes[0].set_xlabel("cell_idx")
                            _axes[0].set_ylabel("ll_cell")
                            _axes[0].set_title(f"Sizer per-cell LL (lineage_{lid})")
                            _axes[0].grid(alpha=0.25, axis="y", linestyle="--")
                        else:
                            _axes[0].set_title("Sizer (no MLE)")
                        if _ll_a_cells is not None:
                            _axes[1].bar(np.arange(len(_ll_a_cells)), _ll_a_cells, color="tab:orange")
                            _axes[1].set_xlabel("cell_idx")
                            _axes[1].set_ylabel("ll_cell")
                            _axes[1].set_title(f"Adder per-cell LL (lineage_{lid})")
                            _axes[1].grid(alpha=0.25, axis="y", linestyle="--")
                        else:
                            _axes[1].set_title("Adder (no MLE)")
                        _fig.savefig(os.path.join(lin_dir, "per_cell_ll_distributions.png"), dpi=_dpl)
                        plt.close(_fig)

                        # per_cell_ll_overlay.png
                        _fig, (_ax_trace, _ax, _ax_zoom) = plt.subplots(3, 1, figsize=(32, 13.5), sharex=True, constrained_layout=True)
                        # Upper subplot: lineage trace x(t) in dimensionless units
                        _xb_np = lin["xb"].cpu().numpy()
                        _xd_np = lin["xd"].cpu().numpy()
                        _T_np  = lin["T"].cpu().numpy()
                        _t_birth = 0.0
                        _t_births = []
                        for _k in range(len(_T_np)):
                            _t_births.append(_t_birth)
                            _xb_k = float(_xb_np[_k])
                            _xd_k = float(_xd_np[_k])
                            _T_k  = float(_T_np[_k])
                            if not (np.isfinite(_T_k) and _T_k > 0):
                                continue
                            _t_div = _t_birth + _T_k
                            if _xb_k > 0 and np.isfinite(_xb_k) and np.isfinite(_xd_k):
                                _alpha_k = np.log(_xd_k / _xb_k) / _T_k
                                _ts = np.linspace(_t_birth, _t_div, 50)
                                _xs = _xb_k * np.exp(_alpha_k * (_ts - _t_birth))
                                _ax_trace.plot(_ts, _xs, color="tab:green")
                                if _k < len(_T_np) - 1:
                                    _ax_trace.axvline(_t_div, color="tab:green", linestyle="--", linewidth=0.8, alpha=0.6)
                                    _ax.axvline(_t_div, color="tab:green", linestyle="--", linewidth=0.8, alpha=0.6)
                                    _ax_zoom.axvline(_t_div, color="tab:green", linestyle="--", linewidth=0.8, alpha=0.6)
                            _t_birth = _t_div
                        _t_births = np.array(_t_births)
                        _ax_trace.set_xlabel("dimensionless time t")
                        _ax_trace.set_ylabel("dimensionless cell size x(t)")
                        _ax_trace.set_title(f"Lineage trace (dimensionless) — lineage_{lid}")
                        # Middle subplot: per-cell log-likelihood overlay (linear scale)
                        _pct_int = int(round(args.ll_percentile))
                        _pct_ll_s = None
                        _pct_ll_a = None
                        _pct_ll_lfc = None
                        _pct_ll_fptd = None
                        _pct_ll_gamma = None
                        _pct_ll_gaussian = None
                        _pct_ll_lognormal = None
                        _fin_s = np.array([], dtype=float)
                        _fin_a = np.array([], dtype=float)
                        _fin_lfc = np.array([], dtype=float)
                        _fin_fptd = np.array([], dtype=float)
                        _fin_gamma = np.array([], dtype=float)
                        _fin_gaussian = np.array([], dtype=float)
                        _fin_lognormal = np.array([], dtype=float)
                        _pct_ll_lognormal_lasso_C = None
                        _fin_lognormal_lasso_C = np.array([], dtype=float)
                        _pct_ll_lognormal_reduced = None
                        _fin_lognormal_reduced = np.array([], dtype=float)
                        if _ll_s_cells is not None:
                            _n_s = min(len(_t_births), len(_ll_s_cells))
                            _lik_s = _ll_s_cells[:_n_s]
                            _mask_s = np.isfinite(_lik_s)
                            _fin_s = _ll_s_cells[np.isfinite(_ll_s_cells)]
                            if _fin_s.size > 0:
                                _pct_ll_s = float(np.percentile(_fin_s, args.ll_percentile))
                                _above_s = _fin_s[_fin_s > _pct_ll_s]
                                _score_s = float(np.mean(_above_s)) if len(_above_s) > 0 else -1e30
                                _lbl_s = (
                                    f"sizer  (mean ll={np.mean(_fin_s):.2f},"
                                    f" median ll={np.median(_fin_s):.2f},"
                                    f" score={_score_s:.2f})"
                                )
                            else:
                                _pct_ll_s = None
                                _lbl_s = "sizer"
                            _ax.plot(
                                _t_births[:_n_s][_mask_s], _lik_s[_mask_s],
                                label=_lbl_s, marker="o", color="tab:blue",
                            )
                            if _pct_ll_s is not None:
                                _ax.axhline(_pct_ll_s, color="tab:blue", linestyle="--", linewidth=1.2)
                        if _ll_a_cells is not None:
                            _n_a = min(len(_t_births), len(_ll_a_cells))
                            _lik_a = _ll_a_cells[:_n_a]
                            _mask_a = np.isfinite(_lik_a)
                            _fin_a = _ll_a_cells[np.isfinite(_ll_a_cells)]
                            if _fin_a.size > 0:
                                _pct_ll_a = float(np.percentile(_fin_a, args.ll_percentile))
                                _above_a = _fin_a[_fin_a > _pct_ll_a]
                                _score_a = float(np.mean(_above_a)) if len(_above_a) > 0 else -1e30
                                _lbl_a = (
                                    f"adder  (mean ll={np.mean(_fin_a):.2f},"
                                    f" median ll={np.median(_fin_a):.2f},"
                                    f" score={_score_a:.2f})"
                                )
                            else:
                                _pct_ll_a = None
                                _lbl_a = "adder"
                            _ax.plot(
                                _t_births[:_n_a][_mask_a], _lik_a[_mask_a],
                                label=_lbl_a, marker="s", color="tab:orange",
                            )
                            if _pct_ll_a is not None:
                                _ax.axhline(_pct_ll_a, color="tab:orange", linestyle="--", linewidth=1.2)
                        if _ll_lfc_cells is not None:
                            _n_lfc = min(len(_t_births), len(_ll_lfc_cells))
                            _lik_lfc = _ll_lfc_cells[:_n_lfc]
                            _mask_lfc = np.isfinite(_lik_lfc)
                            _fin_lfc = _ll_lfc_cells[np.isfinite(_ll_lfc_cells)]
                            if _fin_lfc.size > 0:
                                _pct_ll_lfc = float(np.percentile(_fin_lfc, args.ll_percentile))
                                _above_lfc = _fin_lfc[_fin_lfc > _pct_ll_lfc]
                                _score_lfc = float(np.mean(_above_lfc)) if len(_above_lfc) > 0 else -1e30
                                _lbl_lfc = (
                                    f"lfc  (mean ll={np.mean(_fin_lfc):.2f},"
                                    f" median ll={np.median(_fin_lfc):.2f},"
                                    f" score={_score_lfc:.2f})"
                                )
                            else:
                                _pct_ll_lfc = None
                                _lbl_lfc = "lfc"
                            _ax.plot(
                                _t_births[:_n_lfc][_mask_lfc], _lik_lfc[_mask_lfc],
                                label=_lbl_lfc, marker="^", color="tab:green",
                            )
                            if _pct_ll_lfc is not None:
                                _ax.axhline(_pct_ll_lfc, color="tab:green", linestyle="--", linewidth=1.2)
                        if _ll_fptd_cells is not None:
                            _n_fptd = min(len(_t_births), len(_ll_fptd_cells))
                            _lik_fptd = _ll_fptd_cells[:_n_fptd]
                            _mask_fptd = np.isfinite(_lik_fptd)
                            _fin_fptd = _ll_fptd_cells[np.isfinite(_ll_fptd_cells)]
                            if _fin_fptd.size > 0:
                                _pct_ll_fptd = float(np.percentile(_fin_fptd, args.ll_percentile))
                                _lbl_fptd = (
                                    f"fptd  (mean ll={np.mean(_fin_fptd):.2f},"
                                    f" median ll={np.median(_fin_fptd):.2f})"
                                )
                            else:
                                _pct_ll_fptd = None
                                _lbl_fptd = "fptd"
                            _ax.plot(
                                _t_births[:_n_fptd][_mask_fptd], _lik_fptd[_mask_fptd],
                                label=_lbl_fptd, marker="D", color="tab:red",
                            )
                            if _pct_ll_fptd is not None:
                                _ax.axhline(_pct_ll_fptd, color="tab:red", linestyle="--", linewidth=1.2)
                        if _ll_gamma_cells is not None:
                            _n_gamma = min(len(_t_births), len(_ll_gamma_cells))
                            _lik_gamma = _ll_gamma_cells[:_n_gamma]
                            _mask_gamma = np.isfinite(_lik_gamma)
                            _fin_gamma = _ll_gamma_cells[np.isfinite(_ll_gamma_cells)]
                            if _fin_gamma.size > 0:
                                _pct_ll_gamma = float(np.percentile(_fin_gamma, args.ll_percentile))
                                _lbl_gamma = (
                                    f"gamma  (mean ll={np.mean(_fin_gamma):.2f},"
                                    f" median ll={np.median(_fin_gamma):.2f})"
                                )
                            else:
                                _pct_ll_gamma = None
                                _lbl_gamma = "gamma"
                            _ax.plot(
                                _t_births[:_n_gamma][_mask_gamma], _lik_gamma[_mask_gamma],
                                label=_lbl_gamma, marker="P", color="tab:purple",
                            )
                            if _pct_ll_gamma is not None:
                                _ax.axhline(_pct_ll_gamma, color="tab:purple", linestyle="--", linewidth=1.2)
                        if _ll_gaussian_cells is not None:
                            _n_gaussian = min(len(_t_births), len(_ll_gaussian_cells))
                            _lik_gaussian = _ll_gaussian_cells[:_n_gaussian]
                            _mask_gaussian = np.isfinite(_lik_gaussian)
                            _fin_gaussian = _ll_gaussian_cells[np.isfinite(_ll_gaussian_cells)]
                            if _fin_gaussian.size > 0:
                                _pct_ll_gaussian = float(np.percentile(_fin_gaussian, args.ll_percentile))
                                _lbl_gaussian = (
                                    f"gaussian  (mean ll={np.mean(_fin_gaussian):.2f},"
                                    f" median ll={np.median(_fin_gaussian):.2f})"
                                )
                            else:
                                _pct_ll_gaussian = None
                                _lbl_gaussian = "gaussian"
                            _ax.plot(
                                _t_births[:_n_gaussian][_mask_gaussian], _lik_gaussian[_mask_gaussian],
                                label=_lbl_gaussian, marker="X", color="tab:brown",
                            )
                            if _pct_ll_gaussian is not None:
                                _ax.axhline(_pct_ll_gaussian, color="tab:brown", linestyle="--", linewidth=1.2)
                        if _ll_lognormal_cells is not None:
                            _n_lognormal = min(len(_t_births), len(_ll_lognormal_cells))
                            _lik_lognormal = _ll_lognormal_cells[:_n_lognormal]
                            _mask_lognormal = np.isfinite(_lik_lognormal)
                            _fin_lognormal = _ll_lognormal_cells[np.isfinite(_ll_lognormal_cells)]
                            if _fin_lognormal.size > 0:
                                _pct_ll_lognormal = float(np.percentile(_fin_lognormal, args.ll_percentile))
                                _lbl_lognormal = (
                                    f"lognormal  (mean ll={np.mean(_fin_lognormal):.2f},"
                                    f" median ll={np.median(_fin_lognormal):.2f})"
                                )
                            else:
                                _pct_ll_lognormal = None
                                _lbl_lognormal = "lognormal"
                            _ax.plot(
                                _t_births[:_n_lognormal][_mask_lognormal], _lik_lognormal[_mask_lognormal],
                                label=_lbl_lognormal, marker="*", color="tab:pink",
                            )
                            if _pct_ll_lognormal is not None:
                                _ax.axhline(_pct_ll_lognormal, color="tab:pink", linestyle="--", linewidth=1.2)

                        _pct_ll_lognormal_lasso_C = None
                        _fin_lognormal_lasso_C = np.array([], dtype=float)
                        if _ll_lognormal_lasso_C_cells is not None:
                            _n_lognormal_lasso_C = min(len(_t_births), len(_ll_lognormal_lasso_C_cells))
                            _lik_lognormal_lasso_C = _ll_lognormal_lasso_C_cells[:_n_lognormal_lasso_C]
                            _mask_lognormal_lasso_C = np.isfinite(_lik_lognormal_lasso_C)
                            _fin_lognormal_lasso_C = _ll_lognormal_lasso_C_cells[np.isfinite(_ll_lognormal_lasso_C_cells)]
                            if _fin_lognormal_lasso_C.size > 0:
                                _pct_ll_lognormal_lasso_C = float(np.percentile(_fin_lognormal_lasso_C, args.ll_percentile))
                                _lbl_lognormal_lasso_C = (
                                    f"lognormal_lasso_C  (mean ll={np.mean(_fin_lognormal_lasso_C):.2f},"
                                    f" median ll={np.median(_fin_lognormal_lasso_C):.2f})"
                                )
                            else:
                                _pct_ll_lognormal_lasso_C = None
                                _lbl_lognormal_lasso_C = "lognormal_lasso_C"
                            _ax.plot(
                                _t_births[:_n_lognormal_lasso_C][_mask_lognormal_lasso_C],
                                _lik_lognormal_lasso_C[_mask_lognormal_lasso_C],
                                label=_lbl_lognormal_lasso_C, marker="v", color="tab:cyan",
                            )
                            if _pct_ll_lognormal_lasso_C is not None:
                                _ax.axhline(_pct_ll_lognormal_lasso_C, color="tab:cyan", linestyle="--", linewidth=1.2)

                        if _ll_lognormal_reduced_cells is not None:
                            _n_lognormal_reduced = min(len(_t_births), len(_ll_lognormal_reduced_cells))
                            _lik_lognormal_reduced = _ll_lognormal_reduced_cells[:_n_lognormal_reduced]
                            _mask_lognormal_reduced = np.isfinite(_lik_lognormal_reduced)
                            _fin_lognormal_reduced = _ll_lognormal_reduced_cells[np.isfinite(_ll_lognormal_reduced_cells)]
                            if _fin_lognormal_reduced.size > 0:
                                _pct_ll_lognormal_reduced = float(np.percentile(_fin_lognormal_reduced, args.ll_percentile))
                                _lbl_lognormal_reduced = (
                                    f"lognormal_reduced  (mean ll={np.mean(_fin_lognormal_reduced):.2f},"
                                    f" median ll={np.median(_fin_lognormal_reduced):.2f})"
                                )
                            else:
                                _pct_ll_lognormal_reduced = None
                                _lbl_lognormal_reduced = "lognormal_reduced"
                            _ax.plot(
                                _t_births[:_n_lognormal_reduced][_mask_lognormal_reduced],
                                _lik_lognormal_reduced[_mask_lognormal_reduced],
                                label=_lbl_lognormal_reduced, marker="h", color="teal",
                            )
                            if _pct_ll_lognormal_reduced is not None:
                                _ax.axhline(_pct_ll_lognormal_reduced, color="teal", linestyle="--", linewidth=1.2)

                        _ax.set_xlabel("dimensionless time t")
                        _ax.set_ylabel("log-likelihood (per cell)")
                        _ax.set_title(f"Per-cell LL overlay (lineage_{lid})")
                        _ax.legend(frameon=False)
                        _ax.grid(alpha=0.25, linestyle="--")
                        # Bottom subplot: zoomed-in copy of the middle subplot
                        _all_pcts = [v for v in (_pct_ll_s, _pct_ll_a, _pct_ll_lfc,
                                                  _pct_ll_fptd, _pct_ll_gamma,
                                                  _pct_ll_gaussian, _pct_ll_lognormal,
                                                  _pct_ll_lognormal_lasso_C,
                                                  _pct_ll_lognormal_reduced)
                                     if v is not None]
                        if _all_pcts:
                            if _ll_s_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_s][_mask_s], _lik_s[_mask_s],
                                    label=_lbl_s, marker="o", color="tab:blue",
                                )
                                if _pct_ll_s is not None:
                                    _ax_zoom.axhline(_pct_ll_s, color="tab:blue", linestyle="--", linewidth=1.2)
                            if _ll_a_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_a][_mask_a], _lik_a[_mask_a],
                                    label=_lbl_a, marker="s", color="tab:orange",
                                )
                                if _pct_ll_a is not None:
                                    _ax_zoom.axhline(_pct_ll_a, color="tab:orange", linestyle="--", linewidth=1.2)
                            if _ll_lfc_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_lfc][_mask_lfc], _lik_lfc[_mask_lfc],
                                    label=_lbl_lfc, marker="^", color="tab:green",
                                )
                                if _pct_ll_lfc is not None:
                                    _ax_zoom.axhline(_pct_ll_lfc, color="tab:green", linestyle="--", linewidth=1.2)
                            if _ll_fptd_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_fptd][_mask_fptd], _lik_fptd[_mask_fptd],
                                    label=_lbl_fptd, marker="D", color="tab:red",
                                )
                                if _pct_ll_fptd is not None:
                                    _ax_zoom.axhline(_pct_ll_fptd, color="tab:red", linestyle="--", linewidth=1.2)
                            if _ll_gamma_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_gamma][_mask_gamma], _lik_gamma[_mask_gamma],
                                    label=_lbl_gamma, marker="P", color="tab:purple",
                                )
                                if _pct_ll_gamma is not None:
                                    _ax_zoom.axhline(_pct_ll_gamma, color="tab:purple", linestyle="--", linewidth=1.2)
                            if _ll_gaussian_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_gaussian][_mask_gaussian], _lik_gaussian[_mask_gaussian],
                                    label=_lbl_gaussian, marker="X", color="tab:brown",
                                )
                                if _pct_ll_gaussian is not None:
                                    _ax_zoom.axhline(_pct_ll_gaussian, color="tab:brown", linestyle="--", linewidth=1.2)
                            if _ll_lognormal_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_lognormal][_mask_lognormal], _lik_lognormal[_mask_lognormal],
                                    label=_lbl_lognormal, marker="*", color="tab:pink",
                                )
                                if _pct_ll_lognormal is not None:
                                    _ax_zoom.axhline(_pct_ll_lognormal, color="tab:pink", linestyle="--", linewidth=1.2)
                            if _ll_lognormal_lasso_C_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_lognormal_lasso_C][_mask_lognormal_lasso_C],
                                    _lik_lognormal_lasso_C[_mask_lognormal_lasso_C],
                                    label=_lbl_lognormal_lasso_C, marker="v", color="tab:cyan",
                                )
                                if _pct_ll_lognormal_lasso_C is not None:
                                    _ax_zoom.axhline(_pct_ll_lognormal_lasso_C, color="tab:cyan", linestyle="--", linewidth=1.2)
                            if _ll_lognormal_reduced_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_lognormal_reduced][_mask_lognormal_reduced],
                                    _lik_lognormal_reduced[_mask_lognormal_reduced],
                                    label=_lbl_lognormal_reduced, marker="h", color="teal",
                                )
                                if _pct_ll_lognormal_reduced is not None:
                                    _ax_zoom.axhline(_pct_ll_lognormal_reduced, color="teal", linestyle="--", linewidth=1.2)
                            _zoom_bottom = min(_all_pcts)
                            _zoom_fin_parts = [
                                arr for arr in (
                                    _fin_s, _fin_a, _fin_lfc,
                                    _fin_fptd, _fin_gamma, _fin_gaussian, _fin_lognormal,
                                    _fin_lognormal_lasso_C, _fin_lognormal_reduced,
                                ) if arr.size > 0
                            ]
                            if _zoom_fin_parts:
                                _all_fin = np.concatenate(_zoom_fin_parts)
                                _zoom_finite = _all_fin[np.isfinite(_all_fin)]
                                _zoom_top = float(np.max(_zoom_finite)) if _zoom_finite.size > 0 else _zoom_bottom
                            else:
                                _zoom_top = _zoom_bottom
                            _ax_zoom.set_ylim(bottom=_zoom_bottom, top=_zoom_top)
                            _ax_zoom.set_xlabel("dimensionless time t")
                            _ax_zoom.set_ylabel("log-likelihood (per cell)")
                            _ax_zoom.set_title(f"Per-cell LL overlay ZOOMED (lineage_{lid})")
                            _ax_zoom.legend(frameon=False)
                            _ax_zoom.grid(alpha=0.25, linestyle="--")
                        _fig.savefig(os.path.join(lin_dir, "per_cell_ll_overlay.png"), dpi=_dpl)
                        plt.close(_fig)

                        # per_cell_ll_ratio.png
                        if _ll_s_cells is not None and _ll_a_cells is not None:
                            _m = min(len(_ll_s_cells), len(_ll_a_cells))
                            _ratio = _ll_s_cells[:_m] - _ll_a_cells[:_m]
                            _fig, _ax = plt.subplots(1, 1, figsize=(8, 4.5), constrained_layout=True)
                            _ax.bar(np.arange(_m), _ratio, color="tab:blue")
                            _ax.axhline(0, color="black", linewidth=1.0)
                            _ax.set_xlabel("cell_idx")
                            _ax.set_ylabel("ll_sizer - ll_adder")
                            _ax.set_title(f"Per-cell LL ratio (lineage_{lid})")
                            _ax.grid(alpha=0.25, axis="y", linestyle="--")
                            _fig.savefig(os.path.join(lin_dir, "per_cell_ll_ratio.png"), dpi=_dpl)
                            plt.close(_fig)


                # ---- Per-dataset pooled output ----
                if ds_rows:
                    ds_df = pd.DataFrame(ds_rows)
                    os.makedirs(ds_pooled_dir, exist_ok=True)
                    ds_csv = os.path.join(ds_pooled_dir, "ml_per_lineage_results.csv")
                    ds_df.to_csv(ds_csv, index=False)

                    # Confusion stats for this dataset
                    _conf = {"tp_sizer": 0, "tp_adder": 0, "tp_lfc": 0, "fp_sizer": 0, "fp_adder": 0, "fp_lfc": 0}
                    for _r in ds_rows:
                        _t, _p = _r["truth"], _r["pred"]
                        if _t in ("sizer", "adder", "lfc") and _p in ("sizer", "adder", "lfc"):
                            if _p == _t:
                                _conf["tp_" + _t] += 1
                            else:
                                _conf["fp_" + _p] += 1
                    _denom = sum(_conf.values())
                    _acc = (_conf["tp_sizer"] + _conf["tp_adder"] + _conf["tp_lfc"]) / _denom if _denom > 0 else None
                    ds_summary = {
                        "n_lineages": len(ds_rows),
                        "n_scored": int(_denom),
                        "accuracy_scored": _acc,
                        **{k: int(v) for k, v in _conf.items()},
                    }
                    with open(os.path.join(ds_pooled_dir, "per_lineage_pooled_summary.json"), "w") as _f:
                        json.dump(ds_summary, _f, indent=2)

                    # Summary plots for this dataset
                    plot_ml_summary_from_csv(
                        ds_csv, save_dir=ds_pooled_dir, show=False, dpi=160,
                        make_pooled=False, make_per_dataset=False,
                    )
                    _plot_theta_u_scatter_pairs_lineage(ds_df, save_dir=ds_pooled_dir,
                                                        color_by_dataset=False, dpi=160)
                    _plot_gt_vs_mle_lineage(ds_df, save_dir=ds_pooled_dir, dpi=160)

                    print(f"  [{ds_display}] perLineage results: {len(ds_rows)} lineages -> {ds_csv}")

            # ---- Global pooled output ----
            if all_rows:
                all_df = pd.DataFrame(all_rows)
                os.makedirs(os.path.dirname(os.path.abspath(pl_out)), exist_ok=True)
                all_df.to_csv(pl_out, index=False)

                os.makedirs(pl_global_pooled_dir, exist_ok=True)

                # Global confusion
                _gconf = {"tp_sizer": 0, "tp_adder": 0, "tp_lfc": 0, "fp_sizer": 0, "fp_adder": 0, "fp_lfc": 0}
                for _r in all_rows:
                    _t, _p = _r["truth"], _r["pred"]
                    if _t in ("sizer", "adder", "lfc") and _p in ("sizer", "adder", "lfc"):
                        if _p == _t:
                            _gconf["tp_" + _t] += 1
                        else:
                            _gconf["fp_" + _p] += 1
                _gdenom = sum(_gconf.values())
                _gacc = (_gconf["tp_sizer"] + _gconf["tp_adder"] + _gconf["tp_lfc"]) / _gdenom if _gdenom > 0 else None
                global_summary = {
                    "n_lineages_total": len(all_rows),
                    "n_scored": int(_gdenom),
                    "accuracy_scored": _gacc,
                    **{k: int(v) for k, v in _gconf.items()},
                    "notes": f"Per-lineage mode: {len(args.datasets)} dataset(s), {len(all_rows)} lineages total.",
                }
                with open(pl_global_summary_path, "w") as _f:
                    json.dump(global_summary, _f, indent=2)

                # Global summary plots (pooled + per-dataset breakdowns)
                plot_ml_summary_from_csv(
                    pl_out, save_dir=pl_global_pooled_dir, show=False, dpi=160,
                    make_pooled=True, make_per_dataset=True,
                )
                _plot_theta_u_scatter_pairs_lineage(all_df, save_dir=pl_global_pooled_dir,
                                                    color_by_dataset=True, dpi=160)
                _plot_gt_vs_mle_lineage(all_df, save_dir=pl_global_pooled_dir, dpi=160)
                plot_loglik_contours_around_mle_per_dataset(
                    results_csv_path=pl_out,
                    datasets=args.datasets,
                    names=args.names,
                    model_sizer=args.model_sizer,
                    scaler_sizer=args.scaler_sizer,
                    model_adder=args.model_adder,
                    scaler_adder=args.scaler_adder,
                    device=args.device,
                    grid_n=30,
                    levels=25,
                    alpha_cap=args.alpha_cap,
                    batch_size=200000,
                    save_dir=pl_global_pooled_dir,
                    percentile=args.ll_percentile,
                    normalize_per_lineage=args.normalize_per_lineage,
                )

                print(f"\nSaved perLineage (perLineage mode) global results to: {pl_out}")
                print(f"Saved perLineage global summary to: {pl_global_summary_path}")
                print("Global summary:", global_summary)
            else:
                # Write empty guard file so we don't re-run on next invocation
                os.makedirs(pl_global_pooled_dir, exist_ok=True)
                with open(pl_global_summary_path, "w") as _f:
                    json.dump({"n_lineages_total": 0, "notes": "No valid lineages found."}, _f, indent=2)
        else:
            print(f"[perLineage] Skipping MLE (guard file exists): {pl_global_summary_path}")
            if os.path.exists(pl_out):
                # Re-generate plots from existing CSV
                _replot_df = pd.read_csv(pl_out)
                plot_ml_summary_from_csv(
                    pl_out, save_dir=pl_global_pooled_dir, show=False, dpi=160,
                    make_pooled=True, make_per_dataset=True,
                )
                _plot_theta_u_scatter_pairs_lineage(_replot_df, save_dir=pl_global_pooled_dir,
                                                    color_by_dataset=True, dpi=160)
                _plot_gt_vs_mle_lineage(_replot_df, save_dir=pl_global_pooled_dir, dpi=160)
                plot_loglik_contours_around_mle_per_dataset(
                    results_csv_path=pl_out,
                    datasets=args.datasets,
                    names=args.names,
                    model_sizer=args.model_sizer,
                    scaler_sizer=args.scaler_sizer,
                    model_adder=args.model_adder,
                    scaler_adder=args.scaler_adder,
                    device=args.device,
                    grid_n=30,
                    levels=25,
                    alpha_cap=args.alpha_cap,
                    batch_size=200000,
                    save_dir=pl_global_pooled_dir,
                    percentile=args.ll_percentile,
                    normalize_per_lineage=args.normalize_per_lineage,
                )

        # ---- Per-cell (per-cycle) LL CSVs at each lineage's MLE theta ----
        # Guard: if either CSV is missing, regenerate both together (they form a coherent pair).
        if not os.path.exists(args.out_cell_ll_sizer) or not os.path.exists(args.out_cell_ll_adder) or not os.path.exists(args.out_cell_ll_lfc):
            if not os.path.exists(pl_out):
                print(f"[per-cell LL] Skipping: perLineage results not found at {pl_out}")
            else:
                print(f"[per-cell LL] Generating per-cell LL CSVs from {pl_out} ...")
                pl_df = pd.read_csv(pl_out)

                # Initialize surrogates for per-cell LL evaluation
                _sur_s = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device) if "sizer" in active_mechanisms else None
                _sur_a = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device) if "adder" in active_mechanisms else None
                _dev_pc = torch.device(args.device)

                # Cache loaded observations per dataset to avoid reloading repeatedly
                _obs_cache: Dict[str, tuple] = {}
                # Cache dataset-wide normalized observations (only needed when normalize_per_lineage is off)
                _obs_n_cache: Dict[str, tuple] = {}
                for _ds_path, _ds_display in zip(args.datasets, names):
                    try:
                        _loaded = load_observations_and_gt(_ds_path)
                        _obs_cache[_ds_display] = _loaded
                        if not args.normalize_per_lineage:
                            _obs_n_full, _U0_ds, _T0_ds = normalize_dataset(_loaded[0])
                            _obs_n_cache[_ds_display] = (_obs_n_full, _U0_ds, _T0_ds)
                    except Exception as _exc:
                        print(f"[per-cell LL] Cannot load dataset {_ds_display}: {_exc}")

                sizer_cell_rows: List[dict] = []
                adder_cell_rows: List[dict] = []
                lfc_cell_rows: List[dict] = []
                fptd_cell_rows: List[dict] = []

                for _, _row in pl_df.iterrows():
                    _ds_display = str(_row["dataset"])
                    if _ds_display not in _obs_cache:
                        continue

                    _obs, _, _lineage_ids = _obs_cache[_ds_display]
                    _lid = int(_row["lineage_idx"])

                    _mu_s = float(_row["mu_hat_sizer"])
                    _tau_s = float(_row["tau_hat_sizer"])
                    _sig_s = float(_row["sigma_hat_sizer"])
                    _ok_s = np.isfinite(_mu_s) and np.isfinite(_tau_s) and np.isfinite(_sig_s)

                    _mu_a = float(_row["mu_hat_adder"])
                    _tau_a = float(_row["tau_hat_adder"])
                    _sig_a = float(_row["sigma_hat_adder"])
                    _ok_a = np.isfinite(_mu_a) and np.isfinite(_tau_a) and np.isfinite(_sig_a)

                    _beta_lfc = float(_row["beta_hat_lfc"]) if "beta_hat_lfc" in _row.index else np.nan
                    _sigma2_lfc = float(_row["sigma2_zeta_hat_lfc"]) if "sigma2_zeta_hat_lfc" in _row.index else np.nan
                    _ok_lfc = np.isfinite(_beta_lfc) and np.isfinite(_sigma2_lfc) and _sigma2_lfc > 0

                    if not _ok_s and not _ok_a and not _ok_lfc:
                        continue

                    if _lid >= _obs.shape[0]:
                        continue

                    # Re-normalize this lineage (same as in the MLE loop)
                    if args.normalize_per_lineage:
                        _obs_lin_slice = _obs[_lid : _lid + 1]
                        try:
                            _obs_n_lin, _U0_lin, _T0_lin = normalize_dataset(_obs_lin_slice)
                        except ValueError:
                            continue
                        _lin_np = _obs_n_lin[0]
                    else:
                        if _ds_display not in _obs_n_cache:
                            continue
                        _obs_n_full, _U0_lin, _T0_lin = _obs_n_cache[_ds_display]
                        _lin_np = _obs_n_full[_lid]
                    _lin = lineage_tensors(_lin_np, device=_dev_pc, alpha_cap=float(args.alpha_cap))
                    if not _lin:
                        continue

                    _lineage_id = int(_row["lineage_id"])
                    _truth = str(_row["truth"])

                    if _ok_s:
                        _cs = per_cell_contribs_for_lineage(
                            "sizer", _lin, _sur_s, _mu_s, _tau_s, _sig_s, include_initial=True
                        )
                        for _cell_idx, _ll_val in enumerate(_cs):
                            sizer_cell_rows.append({
                                "dataset": _ds_display,
                                "lineage_id": _lineage_id,
                                "lineage_idx": _lid,
                                "cell_idx": _cell_idx,
                                "truth": _truth,
                                "U0": _U0_lin,
                                "T0": _T0_lin,
                                "ll_cell_sizer": float(_ll_val),
                            })

                    if _ok_a:
                        _ca = per_cell_contribs_for_lineage(
                            "adder", _lin, _sur_a, _mu_a, _tau_a, _sig_a, include_initial=True
                        )
                        for _cell_idx, _ll_val in enumerate(_ca):
                            adder_cell_rows.append({
                                "dataset": _ds_display,
                                "lineage_id": _lineage_id,
                                "lineage_idx": _lid,
                                "cell_idx": _cell_idx,
                                "truth": _truth,
                                "U0": _U0_lin,
                                "T0": _T0_lin,
                                "ll_cell_adder": float(_ll_val),
                            })

                    if _ok_lfc:
                        _alpha_pc = _lin["alpha"].cpu().numpy()
                        _T_pc = _lin["T"].cpu().numpy()
                        _xb_pc = _lin["xb"].cpu().numpy()
                        _phi_pc = _alpha_pc * _T_pc
                        _valid_pc = np.isfinite(_phi_pc) & np.isfinite(_xb_pc) & (_xb_pc > 0)
                        _ll_lfc_pc = np.full(len(_phi_pc), np.nan)
                        if _valid_pc.any():
                            _log_2xb_pc = np.log(np.maximum(2.0 * _xb_pc[_valid_pc], 1e-12))
                            _mean_pc = np.log(2.0) - _beta_lfc * _log_2xb_pc
                            _ll_lfc_pc[_valid_pc] = (
                                -0.5 * np.log(2 * np.pi * _sigma2_lfc)
                                - 0.5 * (_phi_pc[_valid_pc] - _mean_pc) ** 2 / _sigma2_lfc
                            )
                        for _cell_idx, _ll_val in enumerate(_ll_lfc_pc):
                            lfc_cell_rows.append({
                                "dataset": _ds_display,
                                "lineage_id": _lineage_id,
                                "lineage_idx": _lid,
                                "cell_idx": _cell_idx,
                                "truth": _truth,
                                "U0": _U0_lin,
                                "T0": _T0_lin,
                                "ll_cell_lfc": float(_ll_val),
                            })

                    # FPTD per-cell LL (parameter-free)
                    if sur_fptd_main is not None and "f" in _lin:
                        _ll_fptd_pc = fptd_loglik_per_cell(sur_fptd_main, _lin)
                        for _cell_idx, _ll_val in enumerate(_ll_fptd_pc):
                            fptd_cell_rows.append({
                                "dataset": _ds_display,
                                "lineage_id": _lineage_id,
                                "lineage_idx": _lid,
                                "cell_idx": _cell_idx,
                                "ll_cell_fptd": float(_ll_val),
                            })

                os.makedirs(os.path.dirname(os.path.abspath(args.out_cell_ll_sizer)), exist_ok=True)
                os.makedirs(os.path.dirname(os.path.abspath(args.out_cell_ll_adder)), exist_ok=True)
                os.makedirs(os.path.dirname(os.path.abspath(args.out_cell_ll_lfc)), exist_ok=True)
                pd.DataFrame(sizer_cell_rows).to_csv(args.out_cell_ll_sizer, index=False)
                pd.DataFrame(adder_cell_rows).to_csv(args.out_cell_ll_adder, index=False)
                pd.DataFrame(lfc_cell_rows).to_csv(args.out_cell_ll_lfc, index=False)
                print(f"[per-cell LL] Saved sizer CSV: {args.out_cell_ll_sizer} ({len(sizer_cell_rows)} rows)")
                print(f"[per-cell LL] Saved adder CSV: {args.out_cell_ll_adder} ({len(adder_cell_rows)} rows)")
                print(f"[per-cell LL] Saved LFC CSV: {args.out_cell_ll_lfc} ({len(lfc_cell_rows)} rows)")
                if sur_fptd_main is not None and fptd_cell_rows:
                    os.makedirs(os.path.dirname(os.path.abspath(args.out_cell_ll_fptd)), exist_ok=True)
                    pd.DataFrame(fptd_cell_rows).to_csv(args.out_cell_ll_fptd, index=False)
                    print(f"[per-cell LL] Saved FPTD CSV: {args.out_cell_ll_fptd} ({len(fptd_cell_rows)} rows)")
                # Cell-level LL distribution plots
                _plot_cell_ll_distributions(
                    args.out_cell_ll_sizer,
                    args.out_cell_ll_adder,
                    save_dir=pl_global_pooled_dir,
                    title_suffix=" — pooled",
                    dpi=160,
                    show=False,
                    per_dataset=True,
                    per_dataset_base_dir=plot_save_dir,
                    lfc_cell_csv=args.out_cell_ll_lfc,
                    fptd_cell_csv=args.out_cell_ll_fptd if sur_fptd_main is not None else None,
                )

    # Per-run mode (--perRun)
    # A single MLE is performed per model across ALL datasets combined.
    # Per-dataset normalization is preserved; per-dataset LLs are summed.
    if args.perRun:
        pr_dir = os.path.join(plot_save_dir, "per_run")
        os.makedirs(pr_dir, exist_ok=True)
        pr_out = os.path.join(pr_dir, "ml_per_run_results.csv")
        pr_summary_path = os.path.join(pr_dir, "per_run_summary.json")

        if not os.path.exists(pr_summary_path):
            rng_pr = np.random.default_rng(args.seed)
            dev_pr = torch.device(args.device)

            sur_sizer_pr = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device) if "sizer" in active_mechanisms else None
            sur_adder_pr = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device) if "adder" in active_mechanisms else None

            # Load and normalize all datasets; build per-dataset lineage tensor lists
            all_datasets_lineages_pr: List[List[Dict]] = []
            total_lineages_pr = 0
            total_skipped_pr = 0
            n_lineages_per_ds: List[int] = []
            dataset_names_pr: List[str] = []

            for ds_path, ds_display in zip(args.datasets, names):
                print(f"\n=== [perRun] Loading dataset: {ds_path} ===")
                try:
                    obs_pr, _gt_pr, _ids_pr = load_observations_and_gt(ds_path)
                except Exception as exc:
                    print(f"[perRun] Could not load {ds_path}: {exc}. Skipping.")
                    all_datasets_lineages_pr.append([])
                    n_lineages_per_ds.append(0)
                    dataset_names_pr.append(ds_display)
                    continue

                L_pr = obs_pr.shape[0]
                n_use_pr = min(L_pr, int(args.max_lineages))

                try:
                    obs_n_pr, U0_pr, T0_pr = normalize_dataset(obs_pr)
                except ValueError as exc:
                    print(f"[perRun] Could not normalize {ds_path}: {exc}. Skipping.")
                    all_datasets_lineages_pr.append([])
                    n_lineages_per_ds.append(0)
                    dataset_names_pr.append(ds_display)
                    continue

                print(f"[perRun] {ds_display}: lineages={L_pr}, U0={U0_pr:.4g}, T0={T0_pr:.4g}")

                ds_lineages_pr = []
                n_skipped_pr_ds = 0
                for lid in range(n_use_pr):
                    lin_np_pr = obs_n_pr[lid]
                    lin_pr = lineage_tensors(lin_np_pr, device=dev_pr, alpha_cap=float(args.alpha_cap))
                    if not lin_pr:
                        n_skipped_pr_ds += 1
                        continue
                    ds_lineages_pr.append(lin_pr)

                print(f"[perRun] {ds_display}: valid lineages={len(ds_lineages_pr)} (skipped={n_skipped_pr_ds})")
                all_datasets_lineages_pr.append(ds_lineages_pr)
                n_lineages_per_ds.append(len(ds_lineages_pr))
                total_lineages_pr += len(ds_lineages_pr)
                total_skipped_pr += n_skipped_pr_ds
                dataset_names_pr.append(ds_display)

            print(f"\n[perRun] Total valid lineages across all datasets: {total_lineages_pr}")

            # Single MLE per model across all datasets
            print("\n[perRun] Fitting sizer model across all datasets...")
            if "sizer" in active_mechanisms and sur_sizer_pr is not None:
                ll_s_pr, th_s_pr = fit_theta_mle_run(
                    all_datasets_lineages_pr, "sizer", sur_sizer_pr, bounds_all["sizer"],
                    steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                    restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                    rng=rng_pr, verbose=args.verbose, batch_size=int(args.batch_size), percentile=args.ll_percentile
                )
            else:
                ll_s_pr, th_s_pr = np.nan, None

            print("\n[perRun] Fitting adder model across all datasets...")
            if "adder" in active_mechanisms and sur_adder_pr is not None:
                ll_a_pr, th_a_pr = fit_theta_mle_run(
                    all_datasets_lineages_pr, "adder", sur_adder_pr, bounds_all["adder"],
                    steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                    restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                    rng=rng_pr, verbose=args.verbose, batch_size=int(args.batch_size), percentile=args.ll_percentile
                )
            else:
                ll_a_pr, th_a_pr = np.nan, None

            print("\n[perRun] Fitting LFC model across all datasets...")
            if "lfc" in active_mechanisms:
                ll_lfc_pr, th_lfc_pr = fit_lfc_mle_run(
                    all_datasets_lineages_pr, bounds_lfc=bounds_all["lfc"], percentile=args.ll_percentile
                )
            else:
                ll_lfc_pr, th_lfc_pr = np.nan, None

            ok_s_pr = (th_s_pr is not None) and np.isfinite(ll_s_pr) and (ll_s_pr > -1e20)
            ok_a_pr = (th_a_pr is not None) and np.isfinite(ll_a_pr) and (ll_a_pr > -1e20)
            ok_lfc_pr = (th_lfc_pr is not None) and np.isfinite(ll_lfc_pr) and (ll_lfc_pr > -1e20)

            # Compute per-cell LL medians / scores using the run-level MLE params
            # (pooling all lineages from all datasets)
            all_lineages_flat_pr = [lin for ds_lins in all_datasets_lineages_pr for lin in ds_lins]

            if ok_s_pr:
                _contribs_s_pr = np.concatenate([
                    per_cell_contribs_for_lineage("sizer", _lin, sur_sizer_pr, th_s_pr[0], th_s_pr[1], th_s_pr[2])
                    for _lin in all_lineages_flat_pr
                ]) if all_lineages_flat_pr else np.array([], dtype=float)
                ll_sizer_median_pr = float(np.median(_contribs_s_pr)) if _contribs_s_pr.size > 0 else np.nan
                _fin_cs_pr = _contribs_s_pr[np.isfinite(_contribs_s_pr)]
                if _fin_cs_pr.size > 0:
                    _min_ll_cs_pr = float(np.percentile(_fin_cs_pr, args.ll_percentile))
                    _above_cs_pr = _fin_cs_pr[_fin_cs_pr > _min_ll_cs_pr]
                    score_sizer_pr = float(np.mean(_above_cs_pr)) if len(_above_cs_pr) > 0 else -1e30
                else:
                    score_sizer_pr = np.nan
            else:
                ll_sizer_median_pr = np.nan
                score_sizer_pr = np.nan

            if ok_a_pr:
                _contribs_a_pr = np.concatenate([
                    per_cell_contribs_for_lineage("adder", _lin, sur_adder_pr, th_a_pr[0], th_a_pr[1], th_a_pr[2])
                    for _lin in all_lineages_flat_pr
                ]) if all_lineages_flat_pr else np.array([], dtype=float)
                ll_adder_median_pr = float(np.median(_contribs_a_pr)) if _contribs_a_pr.size > 0 else np.nan
                _fin_ca_pr = _contribs_a_pr[np.isfinite(_contribs_a_pr)]
                if _fin_ca_pr.size > 0:
                    _min_ll_ca_pr = float(np.percentile(_fin_ca_pr, args.ll_percentile))
                    _above_ca_pr = _fin_ca_pr[_fin_ca_pr > _min_ll_ca_pr]
                    score_adder_pr = float(np.mean(_above_ca_pr)) if len(_above_ca_pr) > 0 else -1e30
                else:
                    score_adder_pr = np.nan
            else:
                ll_adder_median_pr = np.nan
                score_adder_pr = np.nan

            log_r_pr = (ll_s_pr - ll_a_pr) if (ok_s_pr and ok_a_pr) else (np.inf if ok_s_pr else (-np.inf if ok_a_pr else np.nan))
            log_r_sizer_lfc_pr = (ll_s_pr - ll_lfc_pr) if (ok_s_pr and ok_lfc_pr) else (np.inf if ok_s_pr else (-np.inf if ok_lfc_pr else np.nan))
            log_r_adder_lfc_pr = (ll_a_pr - ll_lfc_pr) if (ok_a_pr and ok_lfc_pr) else (np.inf if ok_a_pr else (-np.inf if ok_lfc_pr else np.nan))

            valid_lls_pr = {}
            if ok_s_pr:
                valid_lls_pr["sizer"] = ll_s_pr
            if ok_a_pr:
                valid_lls_pr["adder"] = ll_a_pr
            if ok_lfc_pr:
                valid_lls_pr["lfc"] = ll_lfc_pr
            pred_pr = max(valid_lls_pr, key=valid_lls_pr.get) if valid_lls_pr else "undetermined"

            # Infer run-level truth (majority vote across datasets, or "unknown")
            truths_pr = [infer_truth_from_name(p) for p in args.datasets]
            _tc = Counter(t for t in truths_pr if t != "unknown")
            truth_pr = _tc.most_common(1)[0][0] if _tc else "unknown"

            # Dataset label: concatenation of all dataset names
            dataset_label_pr = "ALL_DATASETS"

            pr_row = {
                "dataset": dataset_label_pr,
                "truth": truth_pr,
                "pred": pred_pr,
                "log_r": log_r_pr,
                "ll_sizer": ll_s_pr,
                "ll_adder": ll_a_pr,
                "ll_lfc": ll_lfc_pr,
                "ll_fptd": np.nan,
                "ll_gamma": np.nan,
                "ll_gaussian": np.nan,
                "ll_lognormal": np.nan,
                "ll_lognormal_lasso_C": np.nan,
                "ll_lognormal_ols_C": np.nan,
                "ll_lognormal_reduced": np.nan,
                "ll_gengamma_ols": np.nan,
                "ll_sizer_median": ll_sizer_median_pr,
                "ll_adder_median": ll_adder_median_pr,
                "score_sizer": score_sizer_pr,
                "score_adder": score_adder_pr,
                "mu_hat_sizer": (np.nan if th_s_pr is None else th_s_pr[0]),
                "tau_hat_sizer": (np.nan if th_s_pr is None else th_s_pr[1]),
                "sigma_hat_sizer": (np.nan if th_s_pr is None else th_s_pr[2]),
                "mu_hat_adder": (np.nan if th_a_pr is None else th_a_pr[0]),
                "tau_hat_adder": (np.nan if th_a_pr is None else th_a_pr[1]),
                "sigma_hat_adder": (np.nan if th_a_pr is None else th_a_pr[2]),
                "beta_hat_lfc": (np.nan if th_lfc_pr is None else th_lfc_pr[0]),
                "sigma2_zeta_hat_lfc": (np.nan if th_lfc_pr is None else th_lfc_pr[1]),
                "log_r_sizer_lfc": log_r_sizer_lfc_pr,
                "log_r_adder_lfc": log_r_adder_lfc_pr,
                "U0": np.nan,
                "T0": np.nan,
                "n_lineages_total": int(total_lineages_pr + total_skipped_pr),
                "n_lineages_used": int(total_lineages_pr),
                "n_skipped": int(total_skipped_pr),
            }

            print(f"\n[perRun] pred={pred_pr}, log_r={log_r_pr}, ll_s={ll_s_pr}, ll_a={ll_a_pr}, ll_lfc={ll_lfc_pr}")

            # Save CSV and summary JSON
            pr_df = pd.DataFrame([pr_row])
            pr_df.to_csv(pr_out, index=False)
            print(f"[perRun] Saved run-level results to: {pr_out}")

            pr_summary = {
                "n_datasets": int(len(args.datasets)),
                "n_lineages_used": int(total_lineages_pr),
                "n_lineages_skipped": int(total_skipped_pr),
                "pred": pred_pr,
                "truth": truth_pr,
                "ll_sizer": float(ll_s_pr) if np.isfinite(ll_s_pr) else None,
                "ll_adder": float(ll_a_pr) if np.isfinite(ll_a_pr) else None,
                "ll_lfc": float(ll_lfc_pr) if np.isfinite(ll_lfc_pr) else None,
                "mu_hat_sizer": float(th_s_pr[0]) if th_s_pr is not None else None,
                "tau_hat_sizer": float(th_s_pr[1]) if th_s_pr is not None else None,
                "sigma_hat_sizer": float(th_s_pr[2]) if th_s_pr is not None else None,
                "mu_hat_adder": float(th_a_pr[0]) if th_a_pr is not None else None,
                "tau_hat_adder": float(th_a_pr[1]) if th_a_pr is not None else None,
                "sigma_hat_adder": float(th_a_pr[2]) if th_a_pr is not None else None,
                "beta_hat_lfc": float(th_lfc_pr[0]) if th_lfc_pr is not None else None,
                "sigma2_zeta_hat_lfc": float(th_lfc_pr[1]) if th_lfc_pr is not None else None,
                "datasets": list(args.datasets),
                "names": list(names),
                "notes": f"Per-run mode: single MLE across {len(args.datasets)} dataset(s), {total_lineages_pr} lineages total.",
            }
            with open(pr_summary_path, "w") as _f_pr:
                json.dump(pr_summary, _f_pr, indent=2)
            print(f"[perRun] Saved run-level summary to: {pr_summary_path}")

        else:
            print(f"[perRun] Skipping MLE (guard file exists): {pr_summary_path}")

        # Analysis and summary plots (same as per-dataset mode, under per_run/)
        if os.path.exists(pr_out):
            try:
                plot_ml_summary_from_csv(pr_out, save_dir=pr_dir, show=False, dpi=160)
            except Exception as exc:
                print(f"[perRun] Warning: plot_ml_summary_from_csv failed: {exc}")

            try:
                plot_model_comparison(pd.read_csv(pr_out), pr_dir)
            except Exception as exc:
                print(f"[perRun] Warning: plot_model_comparison failed: {exc}")

            try:
                plot_theta_u_scatter_pairs_dataset_level(
                    results_csv_path=pr_out,
                    save_dir=pr_dir,
                    log_tau=False,
                    dpi=160,
                    show=False,
                )
            except Exception as exc:
                print(f"[perRun] Warning: plot_theta_u_scatter_pairs failed: {exc}")


if __name__ == "__main__":
    main()