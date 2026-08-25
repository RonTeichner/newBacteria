#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ml_estimation_dataset_plotting.py

Plotting and visualization functions for dataset-level MLE of division mechanisms.
Extracted from ml_estimation_dataset.py.
"""

import itertools
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch

from ml_estimation_dataset_algorithm import (
    _safe_name,
    SurrogateGengamma,
    SurrogateGamma,
    SurrogateGaussian,
    SurrogateLogNormal,
    SurrogateLassoLogNormal,
    SurrogateGengammaOLS,
    load_observations_and_gt,
    normalize_dataset,
    lineage_tensors,
    per_cell_contribs_for_lineage,
    compute_per_cell_arrays_for_dataset,
    gengamma_logpdf,
    normal_logpdf,
    loglik_dataset,
    infer_truth_from_name,
    _build_lfc_data,
    _lfc_loglik_eval,
    lfc_loglik_per_cell,
    fptd_loglik_per_cell,
    gengamma_ols_loglik_per_cell,
    gamma_loglik_per_cell,
    gaussian_loglik_per_cell,
    lognormal_loglik_per_cell,
    lognormal_lasso_C_loglik_per_cell,
    lognormal_reduced_loglik_per_cell,
    fit_baseline_gengamma,
    baseline_loglik_per_cell,
)



# -----------------------------
# Shared plotting helpers
# -----------------------------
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
                    ax_pdf.hist(_ll_a, bins=30, alpha=0.7, color="tab:purple", label="adder", density=True)
                if _ll_l.size > 0:
                    ax_pdf.hist(_ll_l, bins=30, alpha=0.7, color="tab:green", label="lfc", density=True)
                if _ll_f.size > 0:
                    ax_pdf.hist(_ll_f, bins=30, alpha=0.7, color="tab:red", label="data-driven", density=True)
                if _ll_gm.size > 0:
                    ax_pdf.hist(_ll_gm, bins=30, alpha=0.7, color="goldenrod", label="gamma", density=True)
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
                    ax_cdf.plot(xs_a, ys_a, lw=2.0, alpha=0.9, color="tab:purple", label="adder")
                if _ll_l.size > 0:
                    xs_l, ys_l = _ecdf(_ll_l)
                    ax_cdf.plot(xs_l, ys_l, lw=2.0, alpha=0.9, color="tab:green", label="lfc")
                if _ll_f.size > 0:
                    xs_f, ys_f = _ecdf(_ll_f)
                    ax_cdf.plot(xs_f, ys_f, lw=2.0, alpha=0.9, color="tab:red", label="data-driven")
                if _ll_gm.size > 0:
                    xs_gm, ys_gm = _ecdf(_ll_gm)
                    ax_cdf.plot(xs_gm, ys_gm, lw=2.0, alpha=0.9, color="goldenrod", label="gamma")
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
            ax_pdf.hist(a_vals, bins=50, alpha=0.7, color="tab:purple", label="adder", density=True, range=xlim)
        if lfc_vals is not None and lfc_vals.size > 0:
            ax_pdf.hist(lfc_vals, bins=50, alpha=0.7, color="tab:green", label="lfc", density=True, range=xlim)
        if fptd_vals is not None and fptd_vals.size > 0:
            ax_pdf.hist(fptd_vals, bins=50, alpha=0.7, color="tab:red", label="data-driven", density=True, range=xlim)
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
            ax_cdf.plot(xs_a, ys_a, lw=2.0, color="tab:purple", label="adder")
        if lfc_vals is not None and lfc_vals.size > 0:
            xs_l, ys_l = _ecdf(lfc_vals)
            ax_cdf.plot(xs_l, ys_l, lw=2.0, color="tab:green", label="lfc")
        if fptd_vals is not None and fptd_vals.size > 0:
            xs_f, ys_f = _ecdf(fptd_vals)
            ax_cdf.plot(xs_f, ys_f, lw=2.0, color="tab:red", label="data-driven")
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

    # Derive mechanism name from the most common truth label in the CSV.
    # Only append a suffix when all datasets share a single known mechanism
    # (i.e. synthetic runs); leave the filename unchanged for real data where
    # truth is absent, mixed, or "unknown".
    _mech_suffix = ""
    if "truth" in df.columns:
        _truth_counts = df["truth"].dropna().str.lower().value_counts()
        _known = _truth_counts.drop(labels=["unknown"], errors="ignore")
        if len(_known) == 1:
            _mech_suffix = f"_{_known.idxmax()}"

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
    pooled_baseline = []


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

        # Baseline per-cell LL (fit per dataset, no surrogate needed)
        per_baseline_ds = np.array([], dtype=float)
        try:
            _obs_ov_bl, _, _ = load_observations_and_gt(ds_path)
            if not normalize_per_lineage:
                _obs_n_ov_bl, _, _ = normalize_dataset(_obs_ov_bl)
            _lineages_bl_ov = []
            for _i in range(_obs_ov_bl.shape[0]):
                if normalize_per_lineage:
                    try:
                        _obs_n_lin_ov_bl, _, _ = normalize_dataset(_obs_ov_bl[_i : _i + 1])
                    except ValueError:
                        continue
                    _lin_ov_bl = lineage_tensors(_obs_n_lin_ov_bl[0], device=dev, alpha_cap=float(alpha_cap))
                else:
                    _lin_ov_bl = lineage_tensors(_obs_n_ov_bl[_i], device=dev, alpha_cap=float(alpha_cap))
                if _lin_ov_bl:
                    _lineages_bl_ov.append(_lin_ov_bl)
            if _lineages_bl_ov:
                _bp_ov = fit_baseline_gengamma(_lineages_bl_ov)
                if _bp_ov is not None:
                    _bl_ov_parts = []
                    for _lin_bl_ov in _lineages_bl_ov:
                        _ll_bl_ov = baseline_loglik_per_cell(_lin_bl_ov, _bp_ov)
                        _fin_bl_ov = _ll_bl_ov[np.isfinite(_ll_bl_ov)]
                        if _fin_bl_ov.size > 0:
                            _bl_ov_parts.append(_fin_bl_ov)
                    if _bl_ov_parts:
                        per_baseline_ds = np.concatenate(_bl_ov_parts)
                        if max_cells_per_dataset is not None and max_cells_per_dataset > 0 and per_baseline_ds.size > max_cells_per_dataset:
                            _idx_bl_ov = rng.choice(per_baseline_ds.size, size=max_cells_per_dataset, replace=False)
                            per_baseline_ds = per_baseline_ds[_idx_bl_ov]
        except Exception as _ef_bl:
            print(f"[plot_per_cell_ll_overlay] Baseline error for {ds_name}: {_ef_bl}")
            per_baseline_ds = np.array([], dtype=float)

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
        if per_baseline_ds.size:
            pooled_baseline.append(per_baseline_ds)

        xlim = _xlim_from_data_union(
            [x for x in [per_s, per_a] + ([per_lfc] if per_lfc is not None else []) + ([per_fptd_ds] if per_fptd_ds.size > 0 else []) + ([per_gamma_ds] if per_gamma_ds.size > 0 else []) + ([per_gaussian_ds] if per_gaussian_ds.size > 0 else []) + ([per_lognormal_ds] if per_lognormal_ds.size > 0 else []) + ([per_lognormal_lasso_C_ds] if per_lognormal_lasso_C_ds.size > 0 else []) + ([per_lognormal_ols_C_ds] if per_lognormal_ols_C_ds.size > 0 else []) + ([per_lognormal_red_ds] if per_lognormal_red_ds.size > 0 else []) + ([per_gengamma_ols_ds] if per_gengamma_ols_ds.size > 0 else []) + ([per_baseline_ds] if per_baseline_ds.size > 0 else []) if x.size > 0],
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
            ax_pdf.hist(per_fptd_ds, bins=bins, density=True, alpha=0.45, color="tab:red", label=f"data-driven (n={per_fptd_ds.size})", range=_hist_range)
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
        if per_baseline_ds.size:
            ax_pdf.hist(per_baseline_ds, bins=bins, density=True, alpha=0.45, color="black", label=f"baseline (n={per_baseline_ds.size})", range=_hist_range)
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
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label="data-driven")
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
        if per_baseline_ds.size:
            xs, ys = _ecdf(per_baseline_ds)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="black", label="baseline")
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

        # core-5 per-dataset overlay: sizer, adder, lfc, fptd, and baseline
        _core5_arrays = [x for x in [per_s, per_a, per_lfc if per_lfc is not None else np.array([], dtype=float), per_fptd_ds, per_baseline_ds] if x.size > 0]
        if _core5_arrays:
            _core5_union = np.concatenate(_core5_arrays)
            core5_xlim = (-1.0, float(np.percentile(_core5_union, 99.5)))
            fig5, (ax5_pdf, ax5_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

            _hist_range5 = tuple(core5_xlim)
            if per_s.size:
                ax5_pdf.hist(per_s, bins=bins, density=True, alpha=0.45, label=f"sizer (n={per_s.size})", range=_hist_range5)
            if per_a.size:
                ax5_pdf.hist(per_a, bins=bins, density=True, alpha=0.45, label=f"adder (n={per_a.size})", range=_hist_range5)
            if per_lfc is not None and per_lfc.size:
                ax5_pdf.hist(per_lfc, bins=bins, density=True, alpha=0.45, color="tab:green", label=f"lfc (n={per_lfc.size})", range=_hist_range5)
            if per_fptd_ds.size:
                ax5_pdf.hist(per_fptd_ds, bins=bins, density=True, alpha=0.45, color="tab:red", label=f"data-driven (n={per_fptd_ds.size})", range=_hist_range5)
            if per_baseline_ds.size:
                ax5_pdf.hist(per_baseline_ds, bins=bins, density=True, alpha=0.45, color="black", label=f"baseline (n={per_baseline_ds.size})", range=_hist_range5)
            ax5_pdf.set_title("Per-cell log likelihood PDF", fontsize=16)
            ax5_pdf.set_xlabel("log-likelihood", fontsize=16)
            ax5_pdf.set_ylabel("density", fontsize=16)
            ax5_pdf.tick_params(labelsize=16)
            ax5_pdf.grid(alpha=0.25, linestyle="--")
            ax5_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
            ax5_pdf.legend(frameon=False, fontsize=14, loc="best")

            if per_s.size:
                xs, ys = _ecdf(per_s)
                ax5_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="sizer")
            if per_a.size:
                xs, ys = _ecdf(per_a)
                ax5_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="adder")
            if per_lfc is not None and per_lfc.size:
                xs, ys = _ecdf(per_lfc)
                ax5_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:green", label="lfc")
            if per_fptd_ds.size:
                xs, ys = _ecdf(per_fptd_ds)
                ax5_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label="data-driven")
            if per_baseline_ds.size:
                xs, ys = _ecdf(per_baseline_ds)
                ax5_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="black", label="baseline")
            ax5_cdf.set_title("Per-cell log likelihood CDF", fontsize=16)
            ax5_cdf.set_xlabel("log-likelihood", fontsize=16)
            ax5_cdf.set_ylabel("CDF", fontsize=16)
            ax5_cdf.tick_params(labelsize=16)
            ax5_cdf.set_ylim(-0.02, 1.02)
            ax5_cdf.grid(alpha=0.25, linestyle="--")
            ax5_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
            ax5_cdf.legend(frameon=False, fontsize=14, loc="lower right")

            ax5_pdf.set_xlim(*core5_xlim)
            ax5_cdf.set_xlim(*core5_xlim)

            fig5.suptitle(ds_name, fontsize=16)
            fig5.tight_layout(rect=[0, 0.02, 1, 0.92])
            fig5.savefig(os.path.join(out_dir, "per_cell_ll_pdf_cdf_overlay_core5.png"), dpi=dpi)
            plt.close(fig5)

        # core-5 no-fptd per-dataset overlay: adder, sizer, lfc, baseline only
        _core5nf_arrays = [x for x in [per_s, per_a, per_lfc if per_lfc is not None else np.array([], dtype=float), per_baseline_ds] if x.size > 0]
        if _core5nf_arrays:
            _core5nf_union = np.concatenate(_core5nf_arrays)
            core5nf_xlim = (-1.0, float(np.percentile(_core5nf_union, 99.5)))
            fig5nf, (ax5nf_pdf, ax5nf_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

            _hist_range5nf = tuple(core5nf_xlim)
            if per_s.size:
                ax5nf_pdf.hist(per_s, bins=bins, density=True, alpha=0.45, label=f"sizer (n={per_s.size})", range=_hist_range5nf)
            if per_a.size:
                ax5nf_pdf.hist(per_a, bins=bins, density=True, alpha=0.45, label=f"adder (n={per_a.size})", range=_hist_range5nf)
            if per_lfc is not None and per_lfc.size:
                ax5nf_pdf.hist(per_lfc, bins=bins, density=True, alpha=0.45, color="tab:green", label=f"lfc (n={per_lfc.size})", range=_hist_range5nf)
            if per_baseline_ds.size:
                ax5nf_pdf.hist(per_baseline_ds, bins=bins, density=True, alpha=0.45, color="black", label=f"baseline (n={per_baseline_ds.size})", range=_hist_range5nf)
            ax5nf_pdf.set_title("Per-cell log likelihood PDF", fontsize=16)
            ax5nf_pdf.set_xlabel("log-likelihood", fontsize=16)
            ax5nf_pdf.set_ylabel("density", fontsize=16)
            ax5nf_pdf.tick_params(labelsize=16)
            ax5nf_pdf.grid(alpha=0.25, linestyle="--")
            ax5nf_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
            ax5nf_pdf.legend(frameon=False, fontsize=14, loc="best")

            if per_s.size:
                xs, ys = _ecdf(per_s)
                ax5nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="sizer")
            if per_a.size:
                xs, ys = _ecdf(per_a)
                ax5nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, label="adder")
            if per_lfc is not None and per_lfc.size:
                xs, ys = _ecdf(per_lfc)
                ax5nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:green", label="lfc")
            if per_baseline_ds.size:
                xs, ys = _ecdf(per_baseline_ds)
                ax5nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="black", label="baseline")
            ax5nf_cdf.set_title("Per-cell log likelihood CDF", fontsize=16)
            ax5nf_cdf.set_xlabel("log-likelihood", fontsize=16)
            ax5nf_cdf.set_ylabel("CDF", fontsize=16)
            ax5nf_cdf.tick_params(labelsize=16)
            ax5nf_cdf.set_ylim(-0.02, 1.02)
            ax5nf_cdf.grid(alpha=0.25, linestyle="--")
            ax5nf_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
            ax5nf_cdf.legend(frameon=False, fontsize=14, loc="lower right")

            ax5nf_pdf.set_xlim(*core5nf_xlim)
            ax5nf_cdf.set_xlim(*core5nf_xlim)

            fig5nf.suptitle(ds_name, fontsize=16)
            fig5nf.tight_layout(rect=[0, 0.02, 1, 0.92])
            fig5nf.savefig(os.path.join(out_dir, "per_cell_ll_pdf_cdf_overlay_core5_no_fptd.png"), dpi=dpi)
            plt.close(fig5nf)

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
    pooled_baseline_arr = np.concatenate(pooled_baseline) if pooled_baseline else np.array([], dtype=float)
    union = np.concatenate([x for x in [pooled_s, pooled_a, pooled_lfc, pooled_fptd_arr, pooled_gamma_arr, pooled_gaussian_arr, pooled_lognormal_arr, pooled_lognormal_lasso_C_arr, pooled_lognormal_ols_C_arr, pooled_lognormal_red_arr, pooled_gengamma_ols_arr, pooled_baseline_arr] if x.size > 0]) if (pooled_s.size or pooled_a.size or pooled_lfc.size or pooled_fptd_arr.size or pooled_gamma_arr.size or pooled_gaussian_arr.size or pooled_lognormal_arr.size or pooled_lognormal_lasso_C_arr.size or pooled_lognormal_ols_C_arr.size or pooled_lognormal_red_arr.size or pooled_gengamma_ols_arr.size or pooled_baseline_arr.size) else np.array([], dtype=float)

    if union.size:
        xlim = _xlim_from_pooled(union, q=q_xlim)
        if xlim is not None:
            xlim = (max(xlim[0], -2.5), xlim[1])
        else:
            xlim = (-2.5, 1.0)
        fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        _hist_range = tuple(xlim) if xlim is not None else None
        ax_pdf.hist(pooled_s, bins=bins, density=True, alpha=0.45, color="tab:blue", label=f"sizer (n={pooled_s.size})", range=_hist_range)
        ax_pdf.hist(pooled_a, bins=bins, density=True, alpha=0.45, color="tab:purple", label=f"adder (n={pooled_a.size})", range=_hist_range)
        if pooled_lfc.size:
            ax_pdf.hist(pooled_lfc, bins=bins, density=True, alpha=0.45, color="tab:green", label=f"lfc (n={pooled_lfc.size})", range=_hist_range)
        if pooled_fptd_arr.size:
            ax_pdf.hist(pooled_fptd_arr, bins=bins, density=True, alpha=0.45, color="tab:red", label=f"data-driven (n={pooled_fptd_arr.size})", range=_hist_range)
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
        if pooled_baseline_arr.size:
            ax_pdf.hist(pooled_baseline_arr, bins=bins, density=True, alpha=0.45, color="black", label=f"baseline (n={pooled_baseline_arr.size})", range=_hist_range)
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
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label="data-driven")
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
        if pooled_baseline_arr.size:
            xs, ys = _ecdf(pooled_baseline_arr)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="black", label="baseline")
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

    # core-4 POOLED overlay: sizer, adder, lfc, fptd, and baseline
    core4_union = np.concatenate([x for x in [pooled_s, pooled_a, pooled_lfc, pooled_fptd_arr, pooled_baseline_arr] if x.size > 0]) if (pooled_s.size or pooled_a.size or pooled_lfc.size or pooled_fptd_arr.size or pooled_baseline_arr.size) else np.array([], dtype=float)

    if core4_union.size:
        core4_xlim = _xlim_from_pooled(core4_union, q=q_xlim)
        if core4_xlim is not None:
            core4_xlim = (max(core4_xlim[0], -2.5), core4_xlim[1])
        else:
            core4_xlim = (-2.5, 1.0)
        core4_xlim = (-1.0, float(np.percentile(core4_union, 99.5)))
        fig4, (ax4_pdf, ax4_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        _hist_range4 = tuple(core4_xlim) if core4_xlim is not None else None

        def _csv_mean_label(name: str, col: str, arr: np.ndarray) -> str:
            """Legend label using the mean of the per-dataset trimmed LL from the CSV.

            Falls back to np.mean(arr) if the column is absent or all-NaN.
            Format: 'sizer  $\\bar{l}_{\\text{sizer}}=0.50$'
            """
            mean_val = np.nan
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(vals) > 0:
                    mean_val = float(vals.mean())
            if not np.isfinite(mean_val):
                if arr.size > 0:
                    mean_val = float(np.mean(arr))
                else:
                    return name
            return f"{name}, {mean_val:.2f}"

        ax4_pdf.hist(pooled_s, bins=bins, density=True, alpha=0.45, color="tab:blue", label=_csv_mean_label("sizer", "ll_sizer", pooled_s), range=_hist_range4)
        ax4_pdf.hist(pooled_a, bins=bins, density=True, alpha=0.45, color="tab:purple", label=_csv_mean_label("adder", "ll_adder", pooled_a), range=_hist_range4)
        if pooled_lfc.size:
            ax4_pdf.hist(pooled_lfc, bins=bins, density=True, alpha=0.45, color="tab:green", label=_csv_mean_label("lfc", "ll_lfc", pooled_lfc), range=_hist_range4)
        if pooled_fptd_arr.size:
            ax4_pdf.hist(pooled_fptd_arr, bins=bins, density=True, alpha=0.45, color="tab:red", label=_csv_mean_label("data-driven", "ll_fptd", pooled_fptd_arr), range=_hist_range4)
        if pooled_baseline_arr.size:
            ax4_pdf.hist(pooled_baseline_arr, bins=bins, density=True, alpha=0.45, color="black", label=_csv_mean_label("baseline", "ll_baseline", pooled_baseline_arr), range=_hist_range4)
        ax4_pdf.set_title("Per-cell log likelihood PDF", fontsize=16)
        ax4_pdf.set_xlabel("log-likelihood", fontsize=16)
        ax4_pdf.set_ylabel("density", fontsize=16)
        ax4_pdf.tick_params(labelsize=16)
        ax4_pdf.grid(alpha=0.25, linestyle="--")
        ax4_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax4_pdf.legend(frameon=False, fontsize=14, loc="best")

        xs, ys = _ecdf(pooled_s)
        ax4_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:blue", label=_csv_mean_label("sizer", "ll_sizer", pooled_s))
        xs, ys = _ecdf(pooled_a)
        ax4_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:purple", label=_csv_mean_label("adder", "ll_adder", pooled_a))
        if pooled_lfc.size:
            xs, ys = _ecdf(pooled_lfc)
            ax4_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:green", label=_csv_mean_label("lfc", "ll_lfc", pooled_lfc))
        if pooled_fptd_arr.size:
            xs, ys = _ecdf(pooled_fptd_arr)
            ax4_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label=_csv_mean_label("data-driven", "ll_fptd", pooled_fptd_arr))
        if pooled_baseline_arr.size:
            xs, ys = _ecdf(pooled_baseline_arr)
            ax4_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="black", label=_csv_mean_label("baseline", "ll_baseline", pooled_baseline_arr))
        ax4_cdf.set_title("Per-cell log likelihood CDF", fontsize=16)
        ax4_cdf.set_xlabel("log-likelihood", fontsize=16)
        ax4_cdf.set_ylabel("CDF", fontsize=16)
        ax4_cdf.tick_params(labelsize=16)
        ax4_cdf.set_ylim(-0.02, 1.02)
        ax4_cdf.grid(alpha=0.25, linestyle="--")
        ax4_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax4_cdf.legend(frameon=False, fontsize=14, loc="best")

        if core4_xlim is not None:
            ax4_pdf.set_xlim(*core4_xlim)
            ax4_cdf.set_xlim(*core4_xlim)

        fig4.suptitle(f"POOLED — per-cycle LL overlay [core 4 + baseline] (include_initial={include_initial})", fontsize=16)
        fig4.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig4.savefig(os.path.join(pooled_dir, f"per_cell_ll_pdf_cdf_overlay_core4_POOLED{_mech_suffix}.png"), dpi=dpi)
        plt.close(fig4)

    # core-4 no-fptd POOLED overlay: adder, sizer, lfc, baseline only
    core4nf_union = np.concatenate([x for x in [pooled_s, pooled_a, pooled_lfc, pooled_baseline_arr] if x.size > 0]) if (pooled_s.size or pooled_a.size or pooled_lfc.size or pooled_baseline_arr.size) else np.array([], dtype=float)

    if core4nf_union.size:
        core4nf_xlim = (-1.0, float(np.percentile(core4nf_union, 99.5)))
        fig4nf, (ax4nf_pdf, ax4nf_cdf) = plt.subplots(1, 2, figsize=(13.2, 4.6))

        _hist_range4nf = tuple(core4nf_xlim)
        ax4nf_pdf.hist(pooled_s, bins=bins, density=True, alpha=0.45, color="tab:blue", label=_csv_mean_label("sizer", "ll_sizer", pooled_s), range=_hist_range4nf)
        ax4nf_pdf.hist(pooled_a, bins=bins, density=True, alpha=0.45, color="tab:purple", label=_csv_mean_label("adder", "ll_adder", pooled_a), range=_hist_range4nf)
        if pooled_lfc.size:
            ax4nf_pdf.hist(pooled_lfc, bins=bins, density=True, alpha=0.45, color="tab:green", label=_csv_mean_label("lfc", "ll_lfc", pooled_lfc), range=_hist_range4nf)
        if pooled_baseline_arr.size:
            ax4nf_pdf.hist(pooled_baseline_arr, bins=bins, density=True, alpha=0.45, color="black", label=_csv_mean_label("baseline", "ll_baseline", pooled_baseline_arr), range=_hist_range4nf)
        ax4nf_pdf.set_title("Per-cell log likelihood PDF", fontsize=16)
        ax4nf_pdf.set_xlabel("log-likelihood", fontsize=16)
        ax4nf_pdf.set_ylabel("density", fontsize=16)
        ax4nf_pdf.tick_params(labelsize=16)
        ax4nf_pdf.grid(alpha=0.25, linestyle="--")
        ax4nf_pdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax4nf_pdf.legend(frameon=False, fontsize=14, loc="best")

        xs, ys = _ecdf(pooled_s)
        ax4nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:blue", label=_csv_mean_label("sizer", "ll_sizer", pooled_s))
        xs, ys = _ecdf(pooled_a)
        ax4nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:purple", label=_csv_mean_label("adder", "ll_adder", pooled_a))
        if pooled_lfc.size:
            xs, ys = _ecdf(pooled_lfc)
            ax4nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:green", label=_csv_mean_label("lfc", "ll_lfc", pooled_lfc))
        if pooled_baseline_arr.size:
            xs, ys = _ecdf(pooled_baseline_arr)
            ax4nf_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="black", label=_csv_mean_label("baseline", "ll_baseline", pooled_baseline_arr))
        ax4nf_cdf.set_title("Per-cell log likelihood CDF", fontsize=16)
        ax4nf_cdf.set_xlabel("log-likelihood", fontsize=16)
        ax4nf_cdf.set_ylabel("CDF", fontsize=16)
        ax4nf_cdf.tick_params(labelsize=16)
        ax4nf_cdf.set_ylim(-0.02, 1.02)
        ax4nf_cdf.grid(alpha=0.25, linestyle="--")
        ax4nf_cdf.axvline(0.0, color="k", lw=1.0, alpha=0.6)
        ax4nf_cdf.legend(frameon=False, fontsize=14, loc="best")

        ax4nf_pdf.set_xlim(*core4nf_xlim)
        ax4nf_cdf.set_xlim(*core4nf_xlim)

        fig4nf.suptitle(f"POOLED — per-cycle LL overlay [core 4 + baseline] (include_initial={include_initial})", fontsize=16)
        fig4nf.tight_layout(rect=[0, 0.02, 1, 0.92])
        fig4nf.savefig(os.path.join(pooled_dir, f"per_cell_ll_pdf_cdf_overlay_core4_POOLED{_mech_suffix}_no_fptd.png"), dpi=dpi)
        plt.close(fig4nf)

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
            ax_pdf.hist(fptd_sizer_ratios, bins=bins, density=True, alpha=0.55, color="tab:red", label="data-driven − sizer")
        if fptd_adder_ratios.size:
            ax_pdf.hist(fptd_adder_ratios, bins=bins, density=True, alpha=0.55, color="tab:purple", label="data-driven − adder")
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
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:red", label="data-driven − sizer")
        if fptd_adder_ratios.size:
            xs, ys = _ecdf(fptd_adder_ratios)
            ax_cdf.plot(xs, ys, lw=2.0, alpha=0.9, color="tab:purple", label="data-driven − adder")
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
            tau_label = r"$\log_{10}(\tau_u)$"
        else:
            gt_tau_plot = gt_tau
            hat_tau_plot = hat_tau
            tau_label = r"$\tau_u$"

        # Compute CV = sigma_u / mu_u (NaN where mu <= 0)
        cv_mask = (gt_mu > 0) & (hat_mu > 0) & np.isfinite(gt_sig) & np.isfinite(hat_sig)
        gt_cv = np.where(cv_mask, gt_sig / gt_mu, np.nan)
        hat_cv = np.where(cv_mask, hat_sig / hat_mu, np.nan)

        # Colors per dataset
        colors = [ds_to_color.get(d, "0.55") for d in ds_list]

        fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.0))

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
            ax.set_title(title, fontsize=16)
            ax.set_xlabel(xlabel, fontsize=16)
            ax.set_ylabel(ylabel, fontsize=16)
            ax.tick_params(labelsize=16)
            ax.grid(alpha=0.25, linestyle="--")

        # Top row: mu_u (left), CV = sigma_u/mu_u (right)
        _scatter(
            axes[0, 0],
            gt_mu,
            hat_mu,
            f"{truth}: GT vs MLE — " + r"$\mu_u$",
            r"GT $\mu_u$",
            r"MLE $\hat{\mu}_u$",
        )
        _scatter(
            axes[0, 1],
            gt_cv,
            hat_cv,
            r"$\mathrm{" + truth + r"}$: GT vs MLE — CV ($\sigma_u/\mu_u$)",
            r"GT CV ($\sigma_u/\mu_u$)",
            r"MLE CV ($\hat{\sigma}_u/\hat{\mu}_u$)",
        )
        # Bottom row: tau_u (left), sigma_u (right)
        _scatter(
            axes[1, 0],
            gt_tau_plot,
            hat_tau_plot,
            f"{truth}: GT vs MLE — " + r"$\tau_u$",
            r"GT $\tau_u$",
            r"MLE $\hat{\tau}_u$",
        )
        _scatter(
            axes[1, 1],
            gt_sig,
            hat_sig,
            f"{truth}: GT vs MLE — " + r"$\sigma_u$",
            r"GT $\sigma_u$",
            r"MLE $\hat{\sigma}_u$",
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
            fontsize=16,
            title_fontsize=16,
            ncol=legend_ncol,
            bbox_to_anchor=(1.01, 1.0),
            loc="upper left",
        )

        fig.suptitle(
            f"Dataset-level GT vs MLE — truth={truth}\n"
            f"(only datasets with identical perLineage GT " + r"$\theta_u$)",
            fontsize=16,
        )

        fig.tight_layout(rect=[0, 0.02, 0.84, 0.95])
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
            ax.set_title(title, fontsize=16)
            ax.set_xlabel(xlabel, fontsize=16)
            ax.set_ylabel(ylabel, fontsize=16)
            ax.tick_params(labelsize=16)
            ax.grid(alpha=0.25, linestyle="--")

        _scatter_lfc(
            axes[0],
            gt_beta,
            hat_beta,
            r"lfc: GT vs MLE — $\beta$",
            r"GT $\beta$",
            r"MLE $\hat{\beta}$",
        )
        _scatter_lfc(
            axes[1],
            gt_sigma2,
            hat_sigma2,
            r"lfc: GT vs MLE — $\sigma^2_\zeta$",
            r"GT $\sigma^2_\zeta$",
            r"MLE $\hat{\sigma}^2_\zeta$",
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
            fontsize=16,
            title_fontsize=16,
            ncol=legend_ncol,
            bbox_to_anchor=(1.01, 1.0),
            loc="upper left",
        )

        fig.suptitle(
            "Dataset-level GT vs MLE — truth=lfc",
            fontsize=16,
        )

        fig.tight_layout(rect=[0, 0.02, 0.84, 0.92])
        out = os.path.join(pooled_dir, "gt_vs_hat_theta_u_lfc_dataset_level.png")
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        plt.close(fig)

    _plot_lfc()

    return save_dir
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
    colors = {"sizer": "steelblue", "adder": "tab:purple", "unknown": "gray", "lfc": "tab:green"}

    # Collect pooled data per mechanism
    pooled = {
        "sizer": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "adder": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "unknown": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "lfc": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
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
        delta_v = xd_v - xb_v
        pooled[mech]["T"].append(T_v)
        pooled[mech]["xb"].append(xb_v)
        pooled[mech]["xd"].append(xd_v)
        pooled[mech]["alpha"].append(alpha_v)
        pooled[mech]["alpha_T"].append(alpha_T_v)
        pooled[mech]["delta"].append(delta_v)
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

    # Determine whether the third row (GT parameters) has any data
    row3_has_data = any(
        pooled[mech][key].size > 0 and np.any(np.isfinite(pooled[mech][key]))
        for mech in pooled
        for key in ("gt_mu_u", "gt_sigma_u", "gt_tau_u")
    )
    show_legend = row3_has_data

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
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel("Density", fontsize=13)
        ax.grid(True, alpha=0.3)
        if show_legend:
            ax.legend(loc="best", fontsize=11)
            # Stats annotations
            text_y = 0.97
            for mech in mechs:
                raw = pooled[mech][key]
                raw = raw[np.isfinite(raw)]
                lbl = _stats_label(raw, mech.capitalize())
                ax.text(0.02, text_y, lbl, transform=ax.transAxes, fontsize=10,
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
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel("Cumulative Probability", fontsize=13)
        ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.3)
        if show_legend:
            ax.legend(loc="lower right", fontsize=11)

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
                "Blues" if mech == "sizer" else "Purples" if mech == "adder" else "Greys"
            ), label=mech.capitalize(), mincnt=1)
        if not has_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.grid(True, alpha=0.3)
        if show_legend:
            ax.legend(loc="best", fontsize=11)

    n_rows = 3 if row3_has_data else 2
    fig_height = 15 if row3_has_data else 10
    fig, axes = plt.subplots(n_rows, 3, figsize=(21, fig_height))

    _panel(axes[0, 0], "T", "T (FPT) — PDF", "T (dimensionless)")
    _cdf_panel(axes[0, 1], "T", "T (FPT) — CDF", "T (dimensionless)")
    _panel(axes[0, 2], "xd", r"$x_d$ distribution", r"$x_d$ (dimensionless)")
    _panel(axes[1, 0], "xb", r"$x_b$ distribution", r"$x_b$ (dimensionless)")
    _panel(axes[1, 1], "alpha", r"$\alpha$ distribution", r"$\alpha$ (dimensionless)")
    _panel(axes[1, 2], "delta", r"$\Delta = x_d - x_b$ distribution", r"$\Delta$ (dimensionless)")

    if row3_has_data:
        mu_title = r"$\mu_u$ GT distribution (Adder shown as $2\mu_u$)"
        sig_title = r"$\sigma_u$ GT distribution (Adder shown as $2\sigma_u$)"
        tau_title = r"$\tau_u$ GT distribution"
        _panel(axes[2, 0], "gt_mu_u", mu_title, r"$\mu_u$ / $2\mu_u$ (dimensionless)", is_gt=True)
        _panel(axes[2, 1], "gt_sigma_u", sig_title, r"$\sigma_u$ / $2\sigma_u$ (dimensionless)", is_gt=True)
        _panel(axes[2, 2], "gt_tau_u", tau_title, r"$\tau_u$ (dimensionless)", is_gt=True)

    _suptitle = "Pooled Dataset Overview — all values in dimensionless (normalized) units"
    if row3_has_data:
        _suptitle += f"\nGT panels: Adder shown as 2·μ_u and 2·σ_u{title_suffix}"
    elif title_suffix:
        _suptitle += title_suffix
    fig.suptitle(_suptitle, fontsize=18, fontweight="bold", y=0.995)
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
    colors = {"sizer": "steelblue", "adder": "tab:purple", "unknown": "gray", "lfc": "tab:green"}

    # Collect pooled data per mechanism
    pooled = {
        "sizer": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "adder": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "unknown": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
        "lfc": {"T": [], "xb": [], "xd": [], "alpha": [], "alpha_T": [], "delta": [], "gt_mu_u": [], "gt_sigma_u": [], "gt_tau_u": []},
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
        delta_v = xd_v - xb_v
        pooled[mech]["T"].append(T_v)
        pooled[mech]["xb"].append(xb_v)
        pooled[mech]["xd"].append(xd_v)
        pooled[mech]["alpha"].append(alpha_v)
        pooled[mech]["alpha_T"].append(alpha_T_v)
        pooled[mech]["delta"].append(delta_v)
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

    # Determine whether the third row (GT parameters) has any data
    row3_has_data = any(
        pooled[mech][key].size > 0 and np.any(np.isfinite(pooled[mech][key]))
        for mech in pooled
        for key in ("gt_mu_u", "gt_sigma_u", "gt_tau_u")
    )
    show_legend = row3_has_data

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
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel("Density", fontsize=13)
        ax.grid(True, alpha=0.3)
        if show_legend:
            ax.legend(loc="best", fontsize=11)
            # Stats annotations
            text_y = 0.97
            for mech in mechs:
                raw = pooled[mech][key]
                raw = raw[np.isfinite(raw)]
                lbl = _stats_label(raw, mech.capitalize())
                ax.text(0.02, text_y, lbl, transform=ax.transAxes, fontsize=10,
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
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel("Cumulative Probability", fontsize=13)
        ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.3)
        if show_legend:
            ax.legend(loc="lower right", fontsize=11)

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
                "Blues" if mech == "sizer" else "Purples" if mech == "adder" else "Greys"
            ), label=mech.capitalize(), mincnt=1)
        if not has_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.grid(True, alpha=0.3)
        if show_legend:
            ax.legend(loc="best", fontsize=11)

    n_rows = 3 if row3_has_data else 2
    fig_height = 15 if row3_has_data else 10
    fig, axes = plt.subplots(n_rows, 3, figsize=(21, fig_height))

    _panel(axes[0, 0], "T", "T (FPT) — PDF", r"$T$ [min]")
    _cdf_panel(axes[0, 1], "T", "T (FPT) — CDF", r"$T$ [min]")
    _panel(axes[0, 2], "xd", r"$x_d$ distribution", r"$x_d$ [$\mu$m]")
    _panel(axes[1, 0], "xb", r"$x_b$ distribution", r"$x_b$ [$\mu$m]")
    _panel(axes[1, 1], "alpha", r"$\alpha$ distribution", r"$\alpha$ [min$^{-1}$]")
    _panel(axes[1, 2], "delta", r"$\Delta = x_d - x_b$ distribution", r"$\Delta$ [$\mu$m]")

    if row3_has_data:
        mu_title = r"$\mu_u$ GT distribution (Adder shown as $2\mu_u$)"
        sig_title = r"$\sigma_u$ GT distribution (Adder shown as $2\sigma_u$)"
        tau_title = r"$\tau_u$ GT distribution"
        _panel(axes[2, 0], "gt_mu_u", mu_title, r"$\mu_u$ / $2\mu_u$ (physical units)", is_gt=True)
        _panel(axes[2, 1], "gt_sigma_u", sig_title, r"$\sigma_u$ / $2\sigma_u$ (physical units)", is_gt=True)
        _panel(axes[2, 2], "gt_tau_u", tau_title, r"$\tau_u$ (physical units)", is_gt=True)

    _suptitle = "Pooled Dataset Overview — all values in physical units"
    if row3_has_data:
        _suptitle += f"\nGT panels: Adder shown as 2·μ_u and 2·σ_u{title_suffix}"
    elif title_suffix:
        _suptitle += title_suffix
    fig.suptitle(_suptitle, fontsize=18, fontweight="bold", y=0.995)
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

    def _plot_sizer_adder_shared_axes(
        ds_name: str,
        stats_s: dict, theta_hat_s: tuple, ok_s: bool,
        stats_a: dict, theta_hat_a: tuple, ok_a: bool,
        out_path: str,
    ):
        if not ok_s and not ok_a:
            return
        _pct_int = int(round(percentile))

        def _eval_g(xvals, yvals, mode, mu0f, tau0f, sig0f, hyp, stats, sur):
            X, Y = np.meshgrid(xvals, yvals, indexing="xy")
            Z = np.zeros_like(X, dtype=float)
            for _i in range(X.shape[0]):
                for _j in range(X.shape[1]):
                    if mode == "mu_tau":
                        th = (X[_i, _j], Y[_i, _j], sig0f)
                    elif mode == "mu_sig":
                        th = (X[_i, _j], tau0f, Y[_i, _j])
                    else:
                        th = (mu0f, X[_i, _j], Y[_i, _j])
                    Z[_i, _j] = _loglik_from_stats(th, hyp, stats, sur)
            # no subtraction — always show raw LL
            return X, Y, Z

        mu_s_th, tau_s_th, sig_s_th = theta_hat_s
        mu_a_th, tau_a_th, sig_a_th = theta_hat_a

        mu_grid_s = _lin_grid(mu_s_th, frac_mu, floor=1e-6) if ok_s else _lin_grid(mu_a_th, frac_mu, floor=1e-6)
        tau_grid_s = _tau_grid(tau_s_th, frac_tau_log, floor=1e-6) if ok_s else _tau_grid(tau_a_th, frac_tau_log, floor=1e-6)
        sig_grid_s = _lin_grid(sig_s_th, frac_sigma, floor=1e-6) if ok_s else _lin_grid(sig_a_th, frac_sigma, floor=1e-6)
        mu_grid_a = _lin_grid(mu_a_th, frac_mu, floor=1e-6) if ok_a else mu_grid_s
        tau_grid_a = _tau_grid(tau_a_th, frac_tau_log, floor=1e-6) if ok_a else tau_grid_s
        sig_grid_a = _lin_grid(sig_a_th, frac_sigma, floor=1e-6) if ok_a else sig_grid_s

        mu_lim = (min(mu_grid_s[0], mu_grid_a[0]), max(mu_grid_s[-1], mu_grid_a[-1]))
        tau_lim = (min(tau_grid_s[0], tau_grid_a[0]), max(tau_grid_s[-1], tau_grid_a[-1]))
        sig_lim = (min(sig_grid_s[0], sig_grid_a[0]), max(sig_grid_s[-1], sig_grid_a[-1]))

        _n = len(mu_grid_s)
        mu_grid_sh = np.linspace(mu_lim[0], mu_lim[1], _n)
        tau_grid_sh = np.exp(np.linspace(np.log(tau_lim[0]), np.log(tau_lim[1]), _n))
        sig_grid_sh = np.linspace(sig_lim[0], sig_lim[1], _n)

        cbar_label = f"P{_pct_int} log-likelihood"

        # ── Step 1: compute all six (X, Y, Z) grids before plotting ──
        col0_s = col0_a = col1_s = col1_a = col2_s = col2_a = None
        mu0_s = tau0_s = sig0_s = mu0_a = tau0_a = sig0_a = None
        if ok_s:
            mu0_s, tau0_s, sig0_s = theta_hat_s
            sur_s = sur_sizer
            col0_s = _eval_g(mu_grid_sh, tau_grid_sh, "mu_tau", mu0_s, tau0_s, sig0_s, "sizer", stats_s, sur_s)
            col1_s = _eval_g(mu_grid_sh, sig_grid_sh, "mu_sig", mu0_s, tau0_s, sig0_s, "sizer", stats_s, sur_s)
            col2_s = _eval_g(tau_grid_sh, sig_grid_sh, "tau_sig", mu0_s, tau0_s, sig0_s, "sizer", stats_s, sur_s)
        if ok_a:
            mu0_a, tau0_a, sig0_a = theta_hat_a
            sur_a = sur_adder
            col0_a = _eval_g(mu_grid_sh, tau_grid_sh, "mu_tau", mu0_a, tau0_a, sig0_a, "adder", stats_a, sur_a)
            col1_a = _eval_g(mu_grid_sh, sig_grid_sh, "mu_sig", mu0_a, tau0_a, sig0_a, "adder", stats_a, sur_a)
            col2_a = _eval_g(tau_grid_sh, sig_grid_sh, "tau_sig", mu0_a, tau0_a, sig0_a, "adder", stats_a, sur_a)

        # ── Step 2: compute joint vmin/vmax per column ──
        def _col_vminmax(*grids):
            valid = [g for g in grids if g is not None]
            if not valid:
                return None, None
            vals = np.concatenate([g[2].ravel() for g in valid])
            fin = vals[np.isfinite(vals)]
            if fin.size == 0:
                return None, None
            return float(np.nanmin(fin)), float(np.nanmax(fin))

        vmin0, vmax0 = _col_vminmax(col0_s, col0_a)
        vmin1, vmax1 = _col_vminmax(col1_s, col1_a)
        vmin2, vmax2 = _col_vminmax(col2_s, col2_a)

        # ── Step 3: plot using shared color limits per column ──
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.4), constrained_layout=True)
        for row_idx, (hyp, stats, theta_hat, ok, grids, vminmax, mu0_r, tau0_r, sig0_r) in enumerate([
            ("sizer", stats_s, theta_hat_s, ok_s,
             (col0_s, col1_s, col2_s), ((vmin0, vmax0), (vmin1, vmax1), (vmin2, vmax2)),
             mu0_s, tau0_s, sig0_s),
            ("adder", stats_a, theta_hat_a, ok_a,
             (col0_a, col1_a, col2_a), ((vmin0, vmax0), (vmin1, vmax1), (vmin2, vmax2)),
             mu0_a, tau0_a, sig0_a),
        ]):
            if not ok:
                for col in range(3):
                    axes[row_idx, col].set_visible(False)
                continue

            for col, (grid, (vmin_col, vmax_col)) in enumerate(zip(grids, vminmax)):
                X, Y, Z = grid
                cs = axes[row_idx, col].contourf(X, Y, Z, levels=levels, vmin=vmin_col, vmax=vmax_col)
                fig.colorbar(cs, ax=axes[row_idx, col], label=cbar_label)

            axes[row_idx, 0].set_xlim(mu_lim)
            axes[row_idx, 0].set_ylim(tau_lim)
            axes[row_idx, 0].set_xlabel("mu_u (dimensionless)")
            axes[row_idx, 0].set_ylabel("tau_u (dimensionless)")
            axes[row_idx, 0].set_title(f"{hyp}: (mu, tau) vary; sigma={sig0_r:.3g} [shared color scale]")

            axes[row_idx, 1].set_xlim(mu_lim)
            axes[row_idx, 1].set_ylim(sig_lim)
            axes[row_idx, 1].set_xlabel("mu_u (dimensionless)")
            axes[row_idx, 1].set_ylabel("sigma_u (dimensionless)")
            axes[row_idx, 1].set_title(f"{hyp}: (mu, sigma) vary; tau={tau0_r:.3g} [shared color scale]")

            axes[row_idx, 2].set_xlim(tau_lim)
            axes[row_idx, 2].set_ylim(sig_lim)
            axes[row_idx, 2].set_xlabel("tau_u (dimensionless)")
            axes[row_idx, 2].set_ylabel("sigma_u (dimensionless)")
            axes[row_idx, 2].set_title(f"{hyp}: (tau, sigma) vary; mu={mu0_r:.3g} [shared color scale]")

        fig.suptitle(f"{ds_name} — LL contours (sizer vs adder, shared axes & color scale)", fontsize=13)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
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
        _plot_sizer_adder_shared_axes(
            ds_name=ds_name,
            stats_s=stats_s, theta_hat_s=(mu_s, tau_s, sig_s), ok_s=ok_s,
            stats_a=stats_a, theta_hat_a=(mu_a, tau_a, sig_a), ok_a=ok_a,
            out_path=os.path.join(out_dir, "loglik_contours_sizer_adder.png"),
        )

    return save_dir


def plot_model_comparison(df: pd.DataFrame, plot_dir: str, ll_percentile: float = 50.0, dpi: int = 150) -> None:
    """Generate three model-comparison figures from the per-dataset log-likelihood CSV.

    Figures saved to plot_dir:
      A – ll_grouped_bar.png   : grouped bar chart (one bar group per dataset, one bar per model)
      B – ll_delta_heatmap.png : ΔLL heatmap (rows=datasets, cols=models, cell=ll_model − max)
      C – ll_rank_lines.png    : rank-lines / bump chart (x=models, y=rank 1=best, inverted)

    Parameters
    ----------
    df : pd.DataFrame
        Per-dataset log-likelihood CSV loaded as a DataFrame.
    plot_dir : str
        Directory to save figures.
    ll_percentile : float
        Percentile to use when per-cell LL columns are available (default 50.0).
        Falls back to nanmean over pre-aggregated ``ll_{model}`` columns when
        per-cell columns are absent.
    dpi : int
        Figure resolution.
    """
    _models = ["sizer", "adder", "lfc", "fptd", "gamma", "gaussian", "lognormal", "lognormal_lasso_C", "lognormal_ols_C", "lognormal_reduced", "gengamma_ols", "baseline"]
    _ll_cols = [f"ll_{m}" for m in _models]

    # Mapping from model name to candidate per-cell column names (first match wins)
    _cell_col_candidates = {
        "sizer": ["ll_cell_sizer"],
        "adder": ["ll_cell_adder"],
        "lfc": ["ll_cell_lfc"],
        "fptd": ["ll_cell_fptd"],
        "gamma": ["ll_cell_gamma"],
        "gaussian": ["ll_cell_gaussian"],
        "lognormal": ["ll_cell_lognormal"],
        "lognormal_lasso_C": ["ll_cell_lognormal_lasso_C", "ll_cell_lognormal_lasso"],
        "lognormal_ols_C": ["ll_cell_lognormal_ols_C", "ll_cell_lognormal_ols"],
        "lognormal_reduced": ["ll_cell_lognormal_reduced"],
        "gengamma_ols": ["ll_cell_gengamma_ols"],
        "baseline": ["ll_cell_baseline"],
    }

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

    # ---------------------------------------------------------------------- #
    # Build _ll_matrix: shape (n_datasets, n_models)                         #
    # Use per-cell percentile when available; fall back to pre-aggregated mean #
    # ---------------------------------------------------------------------- #
    _datasets = list(_df["dataset"].astype(str).unique())
    _n_ds = len(_datasets)
    _n_m = len(_present_models)

    _ll_matrix = np.full((_n_ds, _n_m), np.nan)
    for _mi, (_m, _agg_col) in enumerate(zip(_present_models, _present_cols)):
        # Find first matching per-cell column present in df
        _cell_col = next(
            (c for c in _cell_col_candidates.get(_m, []) if c in df.columns),
            None,
        )
        if _cell_col is not None:
            # Per-cell path: compute percentile per dataset
            _df_cell = df[df["dataset"].notna()].copy()
            _df_cell[_cell_col] = pd.to_numeric(_df_cell[_cell_col], errors="coerce")
            for _di, _ds_name in enumerate(_datasets):
                _vals = _df_cell.loc[_df_cell["dataset"].astype(str) == _ds_name, _cell_col]
                _fin = _vals.dropna().values
                if len(_fin) > 0:
                    _ll_matrix[_di, _mi] = float(np.nanpercentile(_fin, ll_percentile))
        else:
            # Pre-aggregated fallback: one row per dataset, use nanmean
            for _di, _ds_name in enumerate(_datasets):
                _rows = _df.loc[_df["dataset"].astype(str) == _ds_name, _agg_col]
                _fin = _rows.dropna().values
                if len(_fin) > 0:
                    _ll_matrix[_di, _mi] = float(np.nanmean(_fin))

    _palette = [
        "tab:blue", "tab:orange", "tab:green", "tab:red",
        "tab:purple", "tab:brown", "tab:pink", "tab:cyan", "tab:olive", "teal",
        "tab:gray", "black",
    ]
    _model_colors = {m: _palette[i % len(_palette)] for i, m in enumerate(_present_models)}

    # ------------------------------------------------------------------ #
    # Figure A – Grouped bar chart                                        #
    # ------------------------------------------------------------------ #
    _bar_width = 0.8 / _n_m
    _x = np.arange(_n_ds)

    _ll_label = f"P{ll_percentile:.0f} log-likelihood"

    fig_a, ax_a = plt.subplots(figsize=(max(10, _n_ds * 1.2), 5))
    for i, m in enumerate(_present_models):
        _vals = _ll_matrix[:, i]
        _offsets = _x - 0.4 + _bar_width * (i + 0.5)
        ax_a.bar(_offsets, _vals, width=_bar_width * 0.9, label=m, color=_model_colors[m])
    ax_a.set_xticks(_x)
    ax_a.set_xticklabels(_datasets, rotation=45, ha="right", fontsize=8)
    ax_a.set_xlabel("Dataset")
    ax_a.set_ylabel(_ll_label)
    ax_a.set_title(f"Dataset-level {_ll_label} by model")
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

    _core_models_list = ["sizer", "adder", "lfc", "fptd", "baseline"]
    _core_present = [m for m in _core_models_list if m in _present_models]
    if _core_present:
        _core_indices = [_present_models.index(m) for m in _core_present]
        _core_matrix = _ll_matrix[:, _core_indices]
        _n_core = len(_core_present)
        _bar_width_core = 0.8 / _n_core
        fig_a2, ax_a2 = plt.subplots(figsize=(max(10, _n_ds * 1.2), 5))
        for i, m in enumerate(_core_present):
            _vals_core = _core_matrix[:, i]
            _offsets_core = _x - 0.4 + _bar_width_core * (i + 0.5)
            ax_a2.bar(_offsets_core, _vals_core, width=_bar_width_core * 0.9, label=m, color=_model_colors[m])
        ax_a2.set_xticks(_x)
        ax_a2.set_xticklabels(_datasets, rotation=45, ha="right", fontsize=8)
        ax_a2.set_xlabel("Dataset")
        ax_a2.set_ylabel(_ll_label)
        ax_a2.set_title(f"Dataset-level {_ll_label} by model (core models)")
        ax_a2.legend(
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            borderaxespad=0.0,
            frameon=False,
        )
        ax_a2.grid(alpha=0.25, linestyle="--", axis="y")
        fig_a2.tight_layout()
        fig_a2.savefig(os.path.join(plot_dir, "ll_grouped_bar_core.png"), dpi=dpi, bbox_inches="tight")
        plt.close(fig_a2)

    _core_no_fptd_list = ["sizer", "adder", "lfc", "baseline"]
    _core_no_fptd_present = [m for m in _core_no_fptd_list if m in _present_models]
    if _core_no_fptd_present:
        _cnf_indices = [_present_models.index(m) for m in _core_no_fptd_present]
        _cnf_matrix = _ll_matrix[:, _cnf_indices]
        _n_cnf = len(_core_no_fptd_present)
        _bar_width_cnf = 0.8 / _n_cnf
        fig_a3, ax_a3 = plt.subplots(figsize=(max(10, _n_ds * 1.2), 5))
        for i, m in enumerate(_core_no_fptd_present):
            _vals_cnf = _cnf_matrix[:, i]
            _offsets_cnf = _x - 0.4 + _bar_width_cnf * (i + 0.5)
            ax_a3.bar(_offsets_cnf, _vals_cnf, width=_bar_width_cnf * 0.9, label=m, color=_model_colors[m])
        ax_a3.set_xticks(_x)
        ax_a3.set_xticklabels(_datasets, rotation=45, ha="right", fontsize=8)
        ax_a3.set_xlabel("Dataset")
        ax_a3.set_ylabel(_ll_label)
        ax_a3.set_title(f"Dataset-level {_ll_label} by model (adder / sizer / lfc / baseline)")
        ax_a3.legend(
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            borderaxespad=0.0,
            frameon=False,
        )
        ax_a3.grid(alpha=0.25, linestyle="--", axis="y")
        fig_a3.tight_layout()
        fig_a3.savefig(os.path.join(plot_dir, "ll_grouped_bar_core_no_fptd.png"), dpi=dpi, bbox_inches="tight")
        plt.close(fig_a3)

    # ------------------------------------------------------------------ #
    # Figure B – ΔLL heatmap                                             #
    # ------------------------------------------------------------------ #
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
    ax_b.set_title(f"ΔLL heatmap — P{ll_percentile:.0f} (0 = best model per row)")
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
    ax_c.set_title(f"Model rank per dataset — P{ll_percentile:.0f} (rank-lines / bump chart)")
    ax_c.grid(alpha=0.25, linestyle="--")
    fig_c.tight_layout()
    fig_c.savefig(os.path.join(plot_dir, "ll_rank_lines.png"), dpi=dpi)
    plt.close(fig_c)


# -----------------------------
# Main driver
# -----------------------------
