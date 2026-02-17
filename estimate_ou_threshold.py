#!/usr/bin/env python3
"""Estimate OU threshold parameters (mu_u, tau_u, sigma_u) per lineage under
sizer vs adder hypotheses from lineage-cycle CSV files.

Input CSV format (per row = one cycle)
-------------------------------------
Required columns:
  - time : cycle index k (used for sorting within lineage)
  - Id   : lineage index l
  - l0.0D: birth size x_b
  - l1.0D: division size x_d
  - D    : cycle duration T
Optional columns (ignored here): f (division fraction eta), alpha, etc.

Method (per lineage, per hypothesis)
-----------------------------------
For each lineage we form observations of the OU threshold at division times.
Under the model, the (latent) threshold u(t) is continuous and not reset at
division; at division it equals the indicator-dependent barrier.
Therefore we can reconstruct samples y_k = u(t_d^k) directly from measured
sizes:
  - sizer hypothesis: y_k = x_d^k
  - adder hypothesis: y_k = x_d^k - x_b^k

Let dt_k = t_d^{k+1} - t_d^k. In the cell-cycle construction used in your
manuscript, dt_k equals the duration of the (k+1)-th cycle, i.e. dt_k = T^{k+1}.

The OU transition density is Gaussian (exact, for irregular dt):
  y_{k+1} | y_k ~ N(mu + a_k (y_k - mu), sigma^2 (1-a_k^2)),
  a_k = exp(-dt_k / tau).

We estimate tau by 1D profile likelihood over a log-spaced grid. For each tau,
(mu, sigma) are estimated in closed form (weighted least squares / MLE). Bounds
are computed via a profile-likelihood interval for tau (Wilks):
  2*(LL_max - LL(tau)) <= chi2_{1,0.95} = 3.84,
and mu/sigma bounds are taken at the tau interval endpoints.

Optionally, you can bootstrap transitions within each lineage to get empirical
(5%,95%) percentile bounds.

Output
------
A single CSV with one row per (dataset_name, lineage_id, hypothesis) containing
point estimates and bounds.

Example
-------
python estimate_ou_threshold.py \
  --paths data1.csv data2.csv \
  --names LabA LabB \
  --out ou_theta_u_estimates.csv \
  --grid 250 --bootstrap 0
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Tuple
import re
import numpy as np
import pandas as pd


import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl


# --- Optional SciPy for Gamma MLE (fallback to MoM if unavailable) ---
try:
    from scipy.special import digamma, polygamma  # digamma ψ, trigamma ψ1
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


def _add_adaptive_legend(ax, n_datasets: int, **kwargs) -> None:
    """Add legend with adaptive fontsize based on number of datasets.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to add the legend to.
    n_datasets : int
        Number of datasets being plotted.
    **kwargs : dict
        Additional keyword arguments to pass to ax.legend().
    
    Returns
    -------
    None
        The legend is added in-place to the axes object.
    """
    legend_kwargs = {'frameon': False}
    legend_kwargs.update(kwargs)
    
    if n_datasets > 8:
        legend_kwargs.setdefault('fontsize', 7)
        legend_kwargs.setdefault('ncol', 2)
    else:
        legend_kwargs.setdefault('fontsize', 8)
    
    ax.legend(**legend_kwargs)



def visualize_xd_T_distributions_from_paths(
    paths: List[str],
    names: List[str],
    save_dir: str = "results_distributions",
    bins_xd: "int|str" = "fd",
    bins_T: "int|str" = "fd",
    show: bool = False,
    quantiles: Tuple[float, float] = (0.05, 0.95),
    dpi: int = 160,
    bin_scale_size: float = 1.0,
    bin_scale_time: float = 1.0,
) -> None:
    """
    Create and save figures of the distributions of x_d^k (division size) and T^k (cycle duration)
    for each dataset, plus a joint (equal-weight) distribution across datasets.

    Parameters
    ----------
    paths : list of str
        Paths to datasets, exactly like args.paths. Each is loaded with load_lineage_dataset(path).
    names : list of str
        Human-friendly dataset names aligned with paths, exactly like args.names.
    save_dir : str
        Directory to save output figures.
    bins : {"fd", "auto"} or int
        Binning rule or number of bins. Common bin edges are computed across datasets to enable
        proper equal-weight averaging of densities.
    show : bool
        If True, call plt.show() after saving each figure (useful in notebooks).
    quantiles : (float, float)
        Low/high quantiles to annotate in per-dataset figures.
    dpi : int
        Figure DPI for saved PNGs.

    Output
    ------
    Saves:
      - One PNG per dataset: "<dataset>_xd_T_distributions.png"
      - One PNG joint file: "JOINT_equal_weight_xd_T_distributions.png"

    Assumptions / Columns
    ---------------------
    - Uses columns 'l1.0D' for x_d (division size) and 'D' for T (cycle length), matching your loader.
    - Negative or zero values are dropped for stability.
    """
    assert len(paths) == len(names), "--paths and --names must have the same length"

    os.makedirs(save_dir, exist_ok=True)

    # Helper: Safe filename from dataset name
    def _safe_name(s: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._\-]+", "_", str(s))

    # Load all datasets and collect cleaned arrays
    per_ds = []  # list of dicts: {"name":..., "xd": np.array, "T": np.array, "xb": np.array, "added_size": np.array}
    all_xd = []
    all_T  = []
    all_added_size = []

    required = {"l0.0D", "l1.0D", "D"}  # x_b, x_d, T
    for path, ds_name in zip(paths, names):
        try:
            df = load_lineage_dataset(path)  # existing function in your script
        except Exception as e:
            print(f"[WARN] Failed to load '{path}': {e}. Skipping.")
            continue

        missing = required - set(df.columns)
        if missing:
            print(f"[WARN] Dataset '{ds_name}' missing required columns {sorted(missing)}. Skipping.")
            continue

        xb = pd.to_numeric(df["l0.0D"], errors="coerce").to_numpy(dtype=float)
        xd = pd.to_numeric(df["l1.0D"], errors="coerce").to_numpy(dtype=float)
        T  = pd.to_numeric(df["D"],      errors="coerce").to_numpy(dtype=float)

        # Keep finite, positive (T>0; x_d>0; x_b>=0 is typical)
        # Also ensure added_size (xd - xb) is positive
        m_valid = np.isfinite(xb) & np.isfinite(xd) & np.isfinite(T) & (xb >= 0) & (xd > 0) & (T > 0)
        
        # Calculate added size and ensure it's positive
        added_size = xd - xb
        m_added_positive = added_size > 0
        
        # Apply both filters
        m_final = m_valid & m_added_positive

        xb = xb[m_final]
        xd = xd[m_final]
        T  = T[m_final]
        added_size = added_size[m_final]

        if len(xd) == 0 or len(T) == 0:
            print(f"[WARN] Dataset '{ds_name}' has no valid x_d, T, or added_size after cleaning. Skipping.")
            continue

        per_ds.append({"name": ds_name, "xd": xd, "T": T, "xb": xb, "added_size": added_size})
        all_xd.append(xd)
        all_T.append(T)
        all_added_size.append(added_size)

    if len(per_ds) == 0:
        print("[INFO] No valid datasets to plot.")
        return

    # Common bin edges across datasets for comparability and joint averaging
    # Use pooled data ONLY to derive edges; densities remain per-dataset (normalize to 1 each).
    pooled_xd = np.concatenate(all_xd)
    pooled_T  = np.concatenate(all_T)
    pooled_added_size = np.concatenate(all_added_size)
    
    
    # Compute global (over all datasets) 99% quantiles for x_d, T, and added_size
    def _q99_pos(x: np.ndarray) -> float:
        x = x[np.isfinite(x) & (x > 0)]
        if len(x) == 0:
            return np.nan
        return float(np.quantile(x, 0.99))
    
    xd_q99 = _q99_pos(pooled_xd)
    T_q99  = _q99_pos(pooled_T)
    added_q99 = _q99_pos(pooled_added_size)
    
    # Define x-limits (fallback if quantile is not usable)
    if not np.isfinite(xd_q99) or xd_q99 <= 0:
        xd_q99 = float(np.nanmax(pooled_xd))
    if not np.isfinite(T_q99) or T_q99 <= 0:
        T_q99 = float(np.nanmax(pooled_T))
    if not np.isfinite(added_q99) or added_q99 <= 0:
        added_q99 = float(np.nanmax(pooled_added_size))
    
    xd_xlim = (0.0, xd_q99)
    T_xlim  = (0.0, T_q99)
    added_xlim = (0.0, added_q99)

    # Apply bin scaling for histogram edges
    # For string-based binning rules, compute edges first then scale
    if isinstance(bins_xd, str):
        xd_edges_full = np.histogram_bin_edges(pooled_xd, bins=bins_xd)
        n_bins_xd_scaled = max(1, int((len(xd_edges_full) - 1) / bin_scale_size))
        xd_edges = np.linspace(xd_edges_full[0], xd_edges_full[-1], n_bins_xd_scaled + 1)
        
        added_edges_full = np.histogram_bin_edges(pooled_added_size, bins=bins_xd)
        n_bins_added_scaled = max(1, int((len(added_edges_full) - 1) / bin_scale_size))
        added_edges = np.linspace(added_edges_full[0], added_edges_full[-1], n_bins_added_scaled + 1)
    else:
        # bins_xd is an integer
        bins_xd_scaled = max(1, int(bins_xd / bin_scale_size))
        xd_edges = np.histogram_bin_edges(pooled_xd, bins=bins_xd_scaled)
        added_edges = np.histogram_bin_edges(pooled_added_size, bins=bins_xd_scaled)
    
    if isinstance(bins_T, str):
        T_edges_full = np.histogram_bin_edges(pooled_T, bins=bins_T)
        n_bins_T_scaled = max(1, int((len(T_edges_full) - 1) / bin_scale_time))
        T_edges = np.linspace(T_edges_full[0], T_edges_full[-1], n_bins_T_scaled + 1)
    else:
        # bins_T is an integer
        bins_T_scaled = max(1, int(bins_T / bin_scale_time))
        T_edges = np.histogram_bin_edges(pooled_T, bins=bins_T_scaled)

    # Store per-dataset densities on common grids for later joint averaging
    xd_densities = []
    T_densities  = []
    added_densities = []

    qlo, qhi = quantiles

    # --- Per-dataset figures
    for rec in per_ds:
        ds_name = rec["name"]
        xd = rec["xd"]
        T  = rec["T"]
        added_size = rec["added_size"]

        xd_hist, _ = np.histogram(xd, bins=xd_edges, density=True)
        T_hist,  _ = np.histogram(T,  bins=T_edges,  density=True)
        added_hist, _ = np.histogram(added_size, bins=added_edges, density=True)

        xd_densities.append(xd_hist)
        T_densities.append(T_hist)
        added_densities.append(added_hist)

        # Summary quantiles
        xd_med = float(np.median(xd))
        xd_qlo = float(np.quantile(xd, qlo))
        xd_qhi = float(np.quantile(xd, qhi))

        T_med = float(np.median(T))
        T_qlo = float(np.quantile(T, qlo))
        T_qhi = float(np.quantile(T, qhi))

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        # x_d density histogram (common edges)
        ax1.hist(xd, bins=xd_edges, density=True, color="#377eb8", alpha=0.65)
        ax1.set_title(r"$x_d$ (division size) density")
        ax1.set_xlabel(r"$x_d$ ($\mu$m)")
        ax1.set_ylabel("density")
        ax1.grid(alpha=0.25, linestyle="--")
        ax1.text(
            0.98, 0.98,
            f"n={len(xd)}\nmedian={xd_med:.4g}\n[{qlo:.2f},{qhi:.2f}]=[{xd_qlo:.4g},{xd_qhi:.4g}]",
            ha="right", va="top", transform=ax1.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.9),
        )

        # T density histogram (common edges)
        ax2.hist(T, bins=T_edges, density=True, color="#4daf4a", alpha=0.65)
        ax2.set_title(r"$T$ (cycle duration) density")
        ax2.set_xlabel(r"$T$ (min)")
        ax2.set_ylabel("density")
        ax2.grid(alpha=0.25, linestyle="--")
        ax2.text(
            0.98, 0.98,
            f"n={len(T)}\nmedian={T_med:.4g}\n[{qlo:.2f},{qhi:.2f}]=[{T_qlo:.4g},{T_qhi:.4g}]",
            ha="right", va="top", transform=ax2.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.9),
        )
        
        ax1.set_xlim(xd_xlim)  # x_d axis limit
        ax2.set_xlim(T_xlim)   # T axis limit

        fig.suptitle(f"Dataset: {ds_name}", fontsize=13)
        fig.tight_layout(rect=[0, 0.02, 1, 0.95])

        out_file = os.path.join(save_dir, f"{_safe_name(ds_name)}_xd_T_distributions.png")
        fig.savefig(out_file, dpi=dpi)
        plt.close(fig)
        if show:
            print(f"Saved per-dataset plot: {out_file}")

    # --- Joint (equal-weight) distributions across datasets ---
    # We will now save TWO figures: one including all datasets (withSynth)
    # and one excluding synthesized datasets (noSynth).
    #
    # We reuse:
    #   - per_ds: list of {"name","xd","T"}
    #   - pooled_xd, pooled_T (all datasets)
    #   - xd_edges, T_edges (common bin edges)
    #   - xd_xlim, T_xlim / T_q95 (95% limits chosen earlier)
    #   - midpoints(edges) helper defined above

    # ---- 1) WITH SYNTH: identical to your current plot, but new filename
    xd_densities = np.asarray(xd_densities)  # from earlier per-dataset loop
    T_densities  = np.asarray(T_densities)
    added_densities = np.asarray(added_densities)
    xd_joint = np.mean(xd_densities, axis=0)             # equal weight per dataset
    T_joint  = np.mean(T_densities,  axis=0)
    added_joint = np.mean(added_densities, axis=0)

    # Prepare colormap for per-dataset curves (consistent with scatter plots)
    n_datasets = len(per_ds)
    cmap = plt.get_cmap("tab10" if n_datasets <= 10 else "tab20")
    colors = [cmap(i) for i in range(n_datasets)]

    x_xd = 0.5 * (xd_edges[:-1] + xd_edges[1:])
    x_T  = 0.5 * (T_edges[:-1] + T_edges[1:])
    x_added = 0.5 * (added_edges[:-1] + added_edges[1:])

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(18, 4.5))
    
    # added_size panel: individual datasets
    for i, rec in enumerate(per_ds):
        ax0.plot(x_added, added_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
    
    # added_size panel: joint curve (thick, on top)
    ax0.plot(x_added, added_joint, color="#d62728", lw=2.5, alpha=1.0, label="joint (equal-weight)", zorder=100)
    
    ax0.set_title(r"Joint density of $x_d - x_b$ (added size)")
    ax0.set_xlabel(r"$x_d - x_b$ ($\mu$m)")
    ax0.set_ylabel("density")
    ax0.set_xlim(added_xlim)
    ax0.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax0, n_datasets)
    
    # x_d panel: individual datasets
    for i, rec in enumerate(per_ds):
        ax1.plot(x_xd, xd_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
    
    # x_d panel: joint curve (thick, on top)
    ax1.plot(x_xd, xd_joint, color="#d62728", lw=2.5, alpha=1.0, label="joint (equal-weight)", zorder=100)
    
    ax1.set_title(r"Joint density of $x_d$ across datasets")
    ax1.set_xlabel(r"$x_d$ ($\mu$m)")
    ax1.set_ylabel("density")
    ax1.set_xlim(xd_xlim)
    ax1.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax1, n_datasets)

    # T panel: individual datasets
    for i, rec in enumerate(per_ds):
        ax2.plot(x_T, T_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
    
    # T panel: joint curve (thick, on top)
    ax2.plot(x_T, T_joint, color="#d62728", lw=2.5, alpha=1.0, label="joint (equal-weight)", zorder=100)
    
    ax2.set_title(r"Joint density of $T$ across datasets")
    ax2.set_xlabel(r"$T$ (min)")
    ax2.set_ylabel("density")
    ax2.set_xlim(T_xlim)
    ax2.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax2, n_datasets)

    fig.suptitle("Joint distributions (each dataset contributes equally) — with synth", fontsize=13)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])

    joint_with_file = os.path.join(save_dir, "JOINT_equal_weight_xd_T_distributions_withSynth.png")
    fig.savefig(joint_with_file, dpi=dpi)
    plt.close(fig)
    if show:
        print(f"Saved joint (with synth): {joint_with_file}")

    # ---- 2) NO SYNTH: exclude datasets whose names start with "s_sizer" or "s_adder"
    per_ds_real = [
        rec for rec in per_ds
        if not str(rec["name"]).startswith(("s_sizer", "s_adder"))
    ]

    if len(per_ds_real) == 0:
        print("[INFO] No non-synth datasets found — skipping 'noSynth' joint plot.")
    else:
        # Equal-weight densities over REAL-ONLY datasets
        xd_densities_real = []
        T_densities_real  = []
        added_densities_real = []
        for rec in per_ds_real:
            xd_r = rec["xd"]
            T_r  = rec["T"]
            added_r = rec["added_size"]
            # Use same edges for comparability
            xd_hist_r, _ = np.histogram(xd_r, bins=xd_edges, density=True)
            T_hist_r,  _ = np.histogram(T_r,  bins=T_edges, density=True)
            added_hist_r, _ = np.histogram(added_r, bins=added_edges, density=True)
            xd_densities_real.append(xd_hist_r)
            T_densities_real.append(T_hist_r)
            added_densities_real.append(added_hist_r)

        xd_densities_real = np.asarray(xd_densities_real)
        T_densities_real  = np.asarray(T_densities_real)
        added_densities_real = np.asarray(added_densities_real)
        xd_joint_real = np.mean(xd_densities_real, axis=0)
        T_joint_real  = np.mean(T_densities_real,  axis=0)
        added_joint_real = np.mean(added_densities_real, axis=0)

        # Prepare colormap for per-dataset curves (REAL-ONLY)
        n_datasets_real = len(per_ds_real)
        cmap_real = plt.get_cmap("tab10" if n_datasets_real <= 10 else "tab20")
        colors_real = [cmap_real(i) for i in range(n_datasets_real)]

        # Plot
        fig_r, (ax0r, ax1r, ax2r) = plt.subplots(1, 3, figsize=(18, 4.5))

        # added_size panel: individual datasets (real only)
        for i, rec in enumerate(per_ds_real):
            ax0r.plot(x_added, added_densities_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
        
        # added_size panel: joint curve (thick, on top)
        ax0r.plot(x_added, added_joint_real, color="#d62728", lw=2.5, alpha=1.0, label="joint (equal-weight)", zorder=100)
        
        ax0r.set_title(r"Joint density of $x_d - x_b$ (added size, no synth)")
        ax0r.set_xlabel(r"$x_d - x_b$ ($\mu$m)")
        ax0r.set_ylabel("density")
        ax0r.set_xlim(added_xlim)     # keep same global 99% limit for comparability
        ax0r.grid(alpha=0.25, linestyle="--")
        _add_adaptive_legend(ax0r, n_datasets_real)

        # x_d panel: individual datasets (real only)
        for i, rec in enumerate(per_ds_real):
            ax1r.plot(x_xd, xd_densities_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
        
        # x_d panel: joint curve (thick, on top)
        ax1r.plot(x_xd, xd_joint_real, color="#d62728", lw=2.5, alpha=1.0, label="joint (equal-weight)", zorder=100)
        
        ax1r.set_title(r"Joint density of $x_d$ (no synth)")
        ax1r.set_xlabel(r"$x_d$ ($\mu$m)")
        ax1r.set_ylabel("density")
        ax1r.set_xlim(xd_xlim)     # keep same global 95% limit for comparability
        ax1r.grid(alpha=0.25, linestyle="--")
        _add_adaptive_legend(ax1r, n_datasets_real)

        # T panel: individual datasets (real only)
        for i, rec in enumerate(per_ds_real):
            ax2r.plot(x_T, T_densities_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
        
        # T panel: joint curve (thick, on top)
        ax2r.plot(x_T, T_joint_real, color="#d62728", lw=2.5, alpha=1.0, label="joint (equal-weight)", zorder=100)
        
        ax2r.set_title(r"Joint density of $T$ (no synth)")
        ax2r.set_xlabel(r"$T$ (min)")
        ax2r.set_ylabel("density")
        ax2r.set_xlim(T_xlim)      # keep same global 95% limit for comparability
        ax2r.grid(alpha=0.25, linestyle="--")
        _add_adaptive_legend(ax2r, n_datasets_real)

        fig_r.suptitle("Joint distributions (each dataset contributes equally) — no synth", fontsize=13)
        fig_r.tight_layout(rect=[0, 0.02, 1, 0.95])

        joint_no_file = os.path.join(save_dir, "JOINT_equal_weight_xd_T_distributions_noSynth.png")
        fig_r.savefig(joint_no_file, dpi=dpi)
        plt.close(fig_r)
        if show:
            print(f"Saved joint (no synth): {joint_no_file}")

        
    # === Joint scatter plots (x_d vs T) ===
    # We will (1) save the existing "all datasets" scatter and
    # (2) save a second scatter that excludes synthesized datasets:
    #     those whose names start with "s_sizer" or "s_adder".

    # Build a name->color map so colors remain consistent across both figures
    cmap = plt.get_cmap("tab20", lut=len(per_ds))  # version-safe, no deprecation
    colors = cmap(np.arange(len(per_ds)))
    name_to_color = {str(rec["name"]): colors[i] for i, rec in enumerate(per_ds)}

    # Optional: subsample to avoid overplotting for huge datasets
    max_points_per_dataset = 20000
    rng = np.random.default_rng(0)

    # -------- (1) ALL datasets (your current behavior) --------
    fig_scatter, ax_sc = plt.subplots(figsize=(7.2, 6.0))
    for i, rec in enumerate(per_ds):
        ds_name = str(rec["name"])
        xd_i = rec["xd"]
        T_i  = rec["T"]

        if len(xd_i) > max_points_per_dataset:
            idx = rng.integers(0, len(xd_i), size=max_points_per_dataset)
            xd_plot = xd_i[idx]
            T_plot  = T_i[idx]
        else:
            xd_plot = xd_i
            T_plot  = T_i

        ax_sc.scatter(
            xd_plot, T_plot,
            s=10, alpha=0.35, linewidths=0,
            color=name_to_color[ds_name], label=ds_name
        )

    # Use the same global limits computed earlier for comparability
    ax_sc.set_xlim(xd_xlim)            # (0, pooled Q0.95 of x_d across all datasets)
    ax_sc.set_ylim(0.0, T_q99)         # (0, pooled Q0.95 of T across all datasets)
    ax_sc.set_xlabel(r"$x_d$ (division size) ($\mu$m)")
    ax_sc.set_ylabel(r"$T$ (cycle duration) (min)")
    ax_sc.set_title(r"Joint scatter: $x_d$ vs $T$ (all datasets)")
    ax_sc.grid(alpha=0.25, linestyle="--")

    ncol = 1 if len(per_ds) <= 10 else 2
    ax_sc.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", ncol=ncol)

    joint_scatter_file = os.path.join(save_dir, "JOINT_scatter_xd_vs_T.png")
    fig_scatter.tight_layout()
    fig_scatter.savefig(joint_scatter_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig_scatter)
    if show:
        print(f"Saved joint scatter: {joint_scatter_file}")

    # -------- (2) REAL-ONLY (exclude synthesized) --------
    per_ds_real = [
        rec for rec in per_ds
        if not str(rec["name"]).startswith(("s_sizer", "s_adder"))
    ]

    if len(per_ds_real) == 0:
        print("[INFO] No non-synth datasets to plot for the real-only scatter. Skipping.")
    else:
        fig_scatter2, ax_sc2 = plt.subplots(figsize=(7.2, 6.0))
        for rec in per_ds_real:
            ds_name = str(rec["name"])
            xd_i = rec["xd"]
            T_i  = rec["T"]

            if len(xd_i) > max_points_per_dataset:
                idx = rng.integers(0, len(xd_i), size=max_points_per_dataset)
                xd_plot = xd_i[idx]
                T_plot  = T_i[idx]
            else:
                xd_plot = xd_i
                T_plot  = T_i

            # Use the same color as in the full figure (falls back to gray if ever missing)
            color = name_to_color.get(ds_name, (0.5, 0.5, 0.5, 1.0))
            ax_sc2.scatter(
                xd_plot, T_plot,
                s=10, alpha=0.35, linewidths=0,
                color=color, label=ds_name
            )

        ax_sc2.set_xlim(xd_xlim)
        ax_sc2.set_ylim(0.0, T_q99)
        ax_sc2.set_xlabel(r"$x_d$ (division size) ($\mu$m)")
        ax_sc2.set_ylabel(r"$T$ (cycle duration) (min)")
        ax_sc2.set_title(r"Joint scatter: $x_d$ vs $T$ (excluding synthesized)")
        ax_sc2.grid(alpha=0.25, linestyle="--")

        ncol2 = 1 if len(per_ds_real) <= 10 else 2
        ax_sc2.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", ncol=ncol2)

        joint_scatter_nosynth = os.path.join(save_dir, "JOINT_scatter_xd_vs_T_noSynth.png")
        fig_scatter2.tight_layout()
        fig_scatter2.savefig(joint_scatter_nosynth, dpi=dpi, bbox_inches="tight")
        plt.close(fig_scatter2)
        if show:
            print(f"Saved joint scatter (no synth): {joint_scatter_nosynth}")
            
    # ---- JOINT 2D histograms: p(x_d, T) ----
    # We'll save (i) equal-weight across datasets and (ii) pooled (unweighted).
    # Uses variables computed earlier in this function:
    #   per_ds (list of {"name", "xd", "T"}), pooled_xd, pooled_T,
    #   xd_edges, T_edges, xd_xlim, T_q99.  [from this function's earlier code]

    # (i) Equal-weight across datasets
    H_list = []
    for rec in per_ds:
        xd_i = rec["xd"]
        T_i  = rec["T"]

        # Optional: clip to the same plotting window used elsewhere
        xd_clip = np.clip(xd_i, 0.0, xd_xlim[1])
        T_clip  = np.clip(T_i,  0.0, T_q99)

        # 2D density on the common grid (same edges for comparability)
        H_i, _, _ = np.histogram2d(xd_clip, T_clip,
                                   bins=[xd_edges, T_edges],
                                   density=True)
        H_list.append(H_i)

    if len(H_list):
        H_eq = np.mean(np.stack(H_list, axis=0), axis=0)  # equal-weight mean density

        fig2d, ax2d = plt.subplots(figsize=(7.8, 6.4))
        # pcolormesh expects H with shape (ny, nx); our histogram returns H[x_bin, y_bin]
        # so we transpose:
        pcm = ax2d.pcolormesh(xd_edges, T_edges, H_eq.T,
                              cmap="magma", shading="auto")
        ax2d.set_xlim(xd_xlim)
        ax2d.set_ylim(0.0, T_q99)
        ax2d.set_xlabel(r"$x_d$ (division size) ($\mu$m)")
        ax2d.set_ylabel(r"$T$ (cycle duration) (min)")
        ax2d.set_title(r"Joint 2D histogram (equal-weight across datasets)")
        ax2d.grid(alpha=0.2, linestyle=":", which="both")
        cbar = fig2d.colorbar(pcm, ax=ax2d)
        cbar.set_label("density", rotation=90)
        out_eq2d = os.path.join(save_dir, "JOINT_2Dhist_xd_vs_T_equal_weight.png")
        fig2d.tight_layout()
        fig2d.savefig(out_eq2d, dpi=dpi, bbox_inches="tight")
        plt.close(fig2d)
        if show:
            print(f"Saved 2D histogram (equal-weight): {out_eq2d}")

    # (ii) Pooled (unweighted) across all observations
    # Optional: clip to plotting window for visual consistency
    pooled_xd_clip = np.clip(pooled_xd, 0.0, xd_xlim[1])
    pooled_T_clip  = np.clip(pooled_T,  0.0, T_q99)

    H_pool, _, _ = np.histogram2d(pooled_xd_clip, pooled_T_clip,
                                  bins=[xd_edges, T_edges],
                                  density=True)

    fig2d_p, ax2d_p = plt.subplots(figsize=(7.8, 6.4))
    pcm_p = ax2d_p.pcolormesh(xd_edges, T_edges, H_pool.T,
                              cmap="magma", shading="auto")
    ax2d_p.set_xlim(xd_xlim)
    ax2d_p.set_ylim(0.0, T_q99)
    ax2d_p.set_xlabel(r"$x_d$ (division size) ($\mu$m)")
    ax2d_p.set_ylabel(r"$T$ (cycle duration) (min)")
    ax2d_p.set_title(r"Joint 2D histogram (pooled, unweighted)")
    ax2d_p.grid(alpha=0.2, linestyle=":", which="both")
    cbar_p = fig2d_p.colorbar(pcm_p, ax=ax2d_p)
    cbar_p.set_label("density", rotation=90)
    out_pool2d = os.path.join(save_dir, "JOINT_2Dhist_xd_vs_T_pooled.png")
    fig2d_p.tight_layout()
    fig2d_p.savefig(out_pool2d, dpi=dpi, bbox_inches="tight")
    plt.close(fig2d_p)
    if show:
        print(f"Saved 2D histogram (pooled): {out_pool2d}")
    
    # ---- JOINT 2D histograms WITHOUT synthesized datasets ----
    # Filter out datasets whose names start with "s_sizer" or "s_adder"
    per_ds_real = [
        rec for rec in per_ds
        if not str(rec["name"]).startswith(("s_sizer", "s_adder"))
    ]

    if len(per_ds_real) == 0:
        print("[INFO] No non-synth datasets for 2D hist. Skipping 'noSynth' plots.")
    else:
        # (i) Equal-weight across REAL-ONLY datasets
        H_list_real = []
        for rec in per_ds_real:
            xd_i = rec["xd"]
            T_i  = rec["T"]

            # Clip to the same plotting window used elsewhere
            xd_clip = np.clip(xd_i, 0.0, xd_xlim[1])
            T_clip  = np.clip(T_i,  0.0, T_q99)

            # 2D density on the common grid (same edges for comparability)
            H_i, _, _ = np.histogram2d(xd_clip, T_clip,
                                       bins=[xd_edges, T_edges],
                                       density=True)
            H_list_real.append(H_i)

        if len(H_list_real):
            H_eq_real = np.mean(np.stack(H_list_real, axis=0), axis=0)

            fig2d_r, ax2d_r = plt.subplots(figsize=(7.8, 6.4))
            pcm_r = ax2d_r.pcolormesh(xd_edges, T_edges, H_eq_real.T,
                                      cmap="magma", shading="auto")
            ax2d_r.set_xlim(xd_xlim)
            ax2d_r.set_ylim(0.0, T_q99)
            ax2d_r.set_xlabel(r"$x_d$ (division size) ($\mu$m)")
            ax2d_r.set_ylabel(r"$T$ (cycle duration) (min)")
            ax2d_r.set_title(r"Joint 2D histogram (equal-weight, no synth)")
            ax2d_r.grid(alpha=0.2, linestyle=":", which="both")
            cbar_r = fig2d_r.colorbar(pcm_r, ax=ax2d_r)
            cbar_r.set_label("density", rotation=90)
            out_eq2d_real = os.path.join(save_dir, "JOINT_2Dhist_xd_vs_T_equal_weight_noSynth.png")
            fig2d_r.tight_layout()
            fig2d_r.savefig(out_eq2d_real, dpi=dpi, bbox_inches="tight")
            plt.close(fig2d_r)
            if show:
                print(f"Saved 2D histogram (equal-weight, no synth): {out_eq2d_real}")

        # (ii) Pooled (unweighted) REAL-ONLY across all observations
        pooled_xd_real = np.concatenate([rec["xd"] for rec in per_ds_real])
        pooled_T_real  = np.concatenate([rec["T"]  for rec in per_ds_real])

        pooled_xd_real_clip = np.clip(pooled_xd_real, 0.0, xd_xlim[1])
        pooled_T_real_clip  = np.clip(pooled_T_real,  0.0, T_q99)

        H_pool_real, _, _ = np.histogram2d(pooled_xd_real_clip, pooled_T_real_clip,
                                           bins=[xd_edges, T_edges],
                                           density=True)

        fig2d_pr, ax2d_pr = plt.subplots(figsize=(7.8, 6.4))
        pcm_pr = ax2d_pr.pcolormesh(xd_edges, T_edges, H_pool_real.T,
                                    cmap="magma", shading="auto")
        ax2d_pr.set_xlim(xd_xlim)
        ax2d_pr.set_ylim(0.0, T_q99)
        ax2d_pr.set_xlabel(r"$x_d$ (division size) ($\mu$m)")
        ax2d_pr.set_ylabel(r"$T$ (cycle duration) (min)")
        ax2d_pr.set_title(r"Joint 2D histogram (pooled, no synth)")
        ax2d_pr.grid(alpha=0.2, linestyle=":", which="both")
        cbar_pr = fig2d_pr.colorbar(pcm_pr, ax=ax2d_pr)
        cbar_pr.set_label("density", rotation=90)
        out_pool2d_real = os.path.join(save_dir, "JOINT_2Dhist_xd_vs_T_pooled_noSynth.png")
        fig2d_pr.tight_layout()
        fig2d_pr.savefig(out_pool2d_real, dpi=dpi, bbox_inches="tight")
        plt.close(fig2d_pr)
        if show:
            print(f"Saved 2D histogram (pooled, no synth): {out_pool2d_real}")
        

def visualize_xd_T_distributions_from_paths_dimensionless(
    paths: List[str],
    names: List[str],
    save_dir: str = "results_distributions_dimensionless",
    normalization_type: str = "sizer",
    bins_xd: "int|str" = "fd",
    bins_T: "int|str" = "fd",
    show: bool = False,
    quantiles: Tuple[float, float] = (0.05, 0.95),
    dpi: int = 160,
    bin_scale_size: float = 1.0,
    bin_scale_time: float = 1.0,
) -> None:
    """
    UPDATED:
      - Joint figures (withSynth / noSynth) now include TWO extra subplots:
          * xb distribution (dimensionless): xb/U0
          * alpha distribution (dimensionless): alpha*T0, where alpha = log(xd/xb)/T
      - Outputs remain:
          JOINT_equal_weight_xd_T_distributions_dimensionless_<normalization_type>_withSynth.png
          JOINT_equal_weight_xd_T_distributions_dimensionless_<normalization_type>_noSynth.png

    Existing behavior preserved:
      - Per-dataset plots for xd and T remain 1x2 as before.
      - Joint plots still show per-dataset curves + thick equal-weight joint curve.

    Notes:
      - alpha column is not used; alpha is computed from (xb, xd, T) as in get_alpha_samples(). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/estimate_ou_threshold.py)
      - xb is included and normalized by U0 (median of xd). [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/estimate_ou_threshold.py)
    """
    assert len(paths) == len(names), "--paths and --names must have the same length"
    os.makedirs(save_dir, exist_ok=True)

    # Helper: Safe filename from dataset name
    def _safe_name(s: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._\-]+", "_", str(s))

    # Load all datasets and collect cleaned arrays
    # per_ds dict now also stores xb_norm and alpha_norm
    per_ds = []  # {"name","xd","T","added_size","xb","alpha","U0","T0"}
    all_xd, all_T, all_added = [], [], []
    all_xb, all_alpha = [], []
    required = {"l0.0D", "l1.0D", "D"}  # xb, xd, T

    for path, ds_name in zip(paths, names):
        try:
            df = load_lineage_dataset(path)
        except Exception as e:
            print(f"[WARN] Failed to load '{path}': {e}. Skipping.")
            continue

        missing = required - set(df.columns)
        if missing:
            print(f"[WARN] Dataset '{ds_name}' missing required columns {sorted(missing)}. Skipping.")
            continue

        # Coerce + drop invalid
        df["l0.0D"] = pd.to_numeric(df["l0.0D"], errors="coerce")
        df["l1.0D"] = pd.to_numeric(df["l1.0D"], errors="coerce")
        df["D"] = pd.to_numeric(df["D"], errors="coerce")
        df = df.dropna(subset=["l0.0D", "l1.0D", "D"]).copy()

        xb = df["l0.0D"].to_numpy(dtype=float)
        xd = df["l1.0D"].to_numpy(dtype=float)
        T = df["D"].to_numpy(dtype=float)

        added_size = xd - xb
        m_valid = (xb >= 0) & (xd > 0) & (T > 0) & np.isfinite(added_size) & (added_size > 0)
        xb = xb[m_valid]
        xd = xd[m_valid]
        T = T[m_valid]
        added_size = added_size[m_valid]

        if len(xd) == 0 or len(T) == 0:
            print(f"[WARN] Dataset '{ds_name}' has no valid cycles after cleaning. Skipping.")
            continue

        # Normalization constants (your code uses U0=median(xd) always; T0=median(T)) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/estimate_ou_threshold.py)
        U0 = float(np.median(xd))
        T0 = float(np.median(T))

        # Dimensionless variables
        xd_norm = xd / U0
        xb_norm = xb / U0
        T_norm = T / T0
        added_norm = added_size / U0

        # alpha in physical units: log(xd/xb)/T (same as get_alpha_samples) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/estimate_ou_threshold.py)
        alpha_phys = np.log(np.maximum(xd, 1e-12) / np.maximum(xb, 1e-12)) / np.maximum(T, 1e-12)
        alpha_phys = alpha_phys[np.isfinite(alpha_phys) & (alpha_phys > 0)]

        # dimensionless alpha: alpha*T0
        alpha_norm = alpha_phys * T0
        alpha_norm = alpha_norm[np.isfinite(alpha_norm) & (alpha_norm > 0)]

        per_ds.append({
            "name": ds_name,
            "xd": xd_norm,
            "xb": xb_norm,
            "T": T_norm,
            "added_size": added_norm,
            "alpha": alpha_norm,
            "U0": U0,
            "T0": T0,
        })

        all_xd.append(xd_norm)
        all_xb.append(xb_norm)
        all_T.append(T_norm)
        all_added.append(added_norm)
        if len(alpha_norm) > 0:
            all_alpha.append(alpha_norm)

    if len(per_ds) == 0:
        print("[INFO] No valid datasets to plot.")
        return

    # Pooled arrays for common edges/xlims
    pooled_xd = np.concatenate(all_xd)
    pooled_xb = np.concatenate(all_xb)
    pooled_T = np.concatenate(all_T)
    pooled_added = np.concatenate(all_added)
    pooled_alpha = np.concatenate(all_alpha) if len(all_alpha) else np.array([], dtype=float)

    def _q99_pos(x: np.ndarray) -> float:
        x = x[np.isfinite(x) & (x > 0)]
        if len(x) == 0:
            return np.nan
        return float(np.quantile(x, 0.99))

    xd_q99 = _q99_pos(pooled_xd);  xd_q99 = float(np.nanmax(pooled_xd)) if not np.isfinite(xd_q99) else xd_q99
    xb_q99 = _q99_pos(pooled_xb);  xb_q99 = float(np.nanmax(pooled_xb)) if not np.isfinite(xb_q99) else xb_q99
    T_q99  = _q99_pos(pooled_T);   T_q99  = float(np.nanmax(pooled_T))  if not np.isfinite(T_q99)  else T_q99
    add_q99 = _q99_pos(pooled_added); add_q99 = float(np.nanmax(pooled_added)) if not np.isfinite(add_q99) else add_q99
    alp_q99 = _q99_pos(pooled_alpha) if pooled_alpha.size else np.nan
    if not np.isfinite(alp_q99) and pooled_alpha.size:
        alp_q99 = float(np.nanmax(pooled_alpha))

    xd_xlim = (0.0, xd_q99)
    xb_xlim = (0.0, xb_q99)
    T_xlim  = (0.0, T_q99)
    add_xlim = (0.0, add_q99)
    alp_xlim = (0.0, alp_q99) if np.isfinite(alp_q99) else None

    # Common edges with bin scaling
    def _scaled_edges(pooled, bins_rule, scale_factor):
        pooled = pooled[np.isfinite(pooled) & (pooled > 0)]
        if pooled.size == 0:
            return np.array([0.0, 1.0])
        if isinstance(bins_rule, str):
            edges_full = np.histogram_bin_edges(pooled, bins=bins_rule)
            n_bins_scaled = max(1, int((len(edges_full) - 1) / scale_factor))
            return np.linspace(edges_full[0], edges_full[-1], n_bins_scaled + 1)
        else:
            bins_scaled = max(1, int(bins_rule / scale_factor))
            return np.histogram_bin_edges(pooled, bins=bins_scaled)

    xd_edges    = _scaled_edges(pooled_xd, bins_xd, bin_scale_size)
    add_edges   = _scaled_edges(pooled_added, bins_xd, bin_scale_size)
    xb_edges    = _scaled_edges(pooled_xb, bins_xd, bin_scale_size)
    T_edges     = _scaled_edges(pooled_T,  bins_T,  bin_scale_time)
    alpha_edges = _scaled_edges(pooled_alpha, bins_T, bin_scale_time) if pooled_alpha.size else None

    # Midpoints
    x_xd = 0.5 * (xd_edges[:-1] + xd_edges[1:])
    x_add = 0.5 * (add_edges[:-1] + add_edges[1:])
    x_xb = 0.5 * (xb_edges[:-1] + xb_edges[1:])
    x_T = 0.5 * (T_edges[:-1] + T_edges[1:])
    x_alpha = 0.5 * (alpha_edges[:-1] + alpha_edges[1:]) if alpha_edges is not None else None

    # Compute per-dataset densities on the common grids
    xd_densities, T_densities, add_densities, xb_densities, alpha_densities = [], [], [], [], []

    for rec in per_ds:
        xd_hist, _ = np.histogram(rec["xd"], bins=xd_edges, density=True)
        T_hist, _ = np.histogram(rec["T"], bins=T_edges, density=True)
        add_hist, _ = np.histogram(rec["added_size"], bins=add_edges, density=True)
        xb_hist, _ = np.histogram(rec["xb"], bins=xb_edges, density=True)

        xd_densities.append(xd_hist)
        T_densities.append(T_hist)
        add_densities.append(add_hist)
        xb_densities.append(xb_hist)

        if alpha_edges is not None and rec["alpha"].size > 0:
            a_hist, _ = np.histogram(rec["alpha"], bins=alpha_edges, density=True)
        else:
            # if a dataset has no alpha samples (rare), contribute zeros to keep shapes aligned
            a_hist = np.zeros(len(alpha_edges) - 1) if alpha_edges is not None else None
        if a_hist is not None:
            alpha_densities.append(a_hist)

    xd_densities = np.asarray(xd_densities)
    T_densities = np.asarray(T_densities)
    add_densities = np.asarray(add_densities)
    xb_densities = np.asarray(xb_densities)
    alpha_densities = np.asarray(alpha_densities) if len(alpha_densities) else None

    # Equal-weight joint densities
    xd_joint = np.mean(xd_densities, axis=0)
    T_joint = np.mean(T_densities, axis=0)
    add_joint = np.mean(add_densities, axis=0)
    xb_joint = np.mean(xb_densities, axis=0)
    alpha_joint = np.mean(alpha_densities, axis=0) if alpha_densities is not None else None

    # Colors for dataset curves
    n_datasets = len(per_ds)
    cmap = plt.get_cmap("tab10" if n_datasets <= 10 else "tab20")
    colors = [cmap(i) for i in range(n_datasets)]

    # ---------------------------
    # JOINT (WITH SYNTH) — UPDATED LAYOUT 2x3
    # ---------------------------
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5))
    ax0, ax1, ax2 = axes[0, 0], axes[0, 1], axes[0, 2]
    ax3, ax4, ax5 = axes[1, 0], axes[1, 1], axes[1, 2]
    ax5.axis("off")

    # added size
    for i, rec in enumerate(per_ds):
        ax0.plot(x_add, add_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax0.plot(x_add, add_joint, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax0.set_title(r"Joint density of $x_d - x_b$ (dimensionless)")
    ax0.set_xlabel(r"$(x_d-x_b)/U_0$")
    ax0.set_ylabel("density")
    ax0.set_xlim(add_xlim)
    ax0.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax0, n_datasets)

    # xd
    for i, rec in enumerate(per_ds):
        ax1.plot(x_xd, xd_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax1.plot(x_xd, xd_joint, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax1.set_title(r"Joint density of $x_d$ (dimensionless)")
    ax1.set_xlabel(r"$x_d/U_0$")
    ax1.set_ylabel("density")
    ax1.set_xlim(xd_xlim)
    ax1.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax1, n_datasets)

    # T
    for i, rec in enumerate(per_ds):
        ax2.plot(x_T, T_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax2.plot(x_T, T_joint, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax2.set_title(r"Joint density of $T$ (dimensionless)")
    ax2.set_xlabel(r"$T/T_0$")
    ax2.set_ylabel("density")
    ax2.set_xlim(T_xlim)
    ax2.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax2, n_datasets)

    # xb (NEW)
    for i, rec in enumerate(per_ds):
        ax3.plot(x_xb, xb_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax3.plot(x_xb, xb_joint, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax3.set_title(r"Joint density of $x_b$ (dimensionless)")
    ax3.set_xlabel(r"$x_b/U_0$")
    ax3.set_ylabel("density")
    ax3.set_xlim(xb_xlim)
    ax3.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax3, n_datasets)

    # alpha (NEW)
    if alpha_edges is not None and alpha_joint is not None:
        for i, rec in enumerate(per_ds):
            ax4.plot(x_alpha, alpha_densities[i], color=colors[i], lw=1.0, alpha=0.65, label=rec["name"])
        ax4.plot(x_alpha, alpha_joint, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
        ax4.set_title(r"Joint density of $\alpha$ (dimensionless)")
        ax4.set_xlabel(r"$\alpha\,T_0$")
        ax4.set_ylabel("density")
        if alp_xlim is not None:
            ax4.set_xlim(alp_xlim)
        ax4.grid(alpha=0.25, linestyle="--")
        _add_adaptive_legend(ax4, n_datasets)
    else:
        ax4.text(0.5, 0.5, "No valid alpha samples", ha="center", va="center")
        ax4.set_axis_off()

    fig.suptitle(
        f"Joint distributions (each dataset contributes equally) — with synth — {normalization_type}",
        fontsize=13
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    joint_with_file = os.path.join(
        save_dir,
        f"JOINT_equal_weight_xd_T_distributions_dimensionless_{normalization_type}_withSynth.png"
    )
    fig.savefig(joint_with_file, dpi=dpi)
    plt.close(fig)
    if show:
        print(f"Saved joint (with synth): {joint_with_file}")

    # ---------------------------
    # JOINT (NO SYNTH) — UPDATED WITH xb/alpha
    # ---------------------------
    per_ds_real = [
        rec for rec in per_ds
        if not str(rec["name"]).startswith(("s_sizer", "s_adder"))
    ]

    if len(per_ds_real) == 0:
        print("[INFO] No non-synth datasets found — skipping 'noSynth' joint plot.")
        return

    # densities for real-only
    xd_real, T_real, add_real, xb_real, alpha_real = [], [], [], [], []
    for rec in per_ds_real:
        xd_real.append(np.histogram(rec["xd"], bins=xd_edges, density=True)[0])
        T_real.append(np.histogram(rec["T"], bins=T_edges, density=True)[0])
        add_real.append(np.histogram(rec["added_size"], bins=add_edges, density=True)[0])
        xb_real.append(np.histogram(rec["xb"], bins=xb_edges, density=True)[0])
        if alpha_edges is not None and rec["alpha"].size > 0:
            alpha_real.append(np.histogram(rec["alpha"], bins=alpha_edges, density=True)[0])
        elif alpha_edges is not None:
            alpha_real.append(np.zeros(len(alpha_edges) - 1))

    xd_real = np.asarray(xd_real)
    T_real = np.asarray(T_real)
    add_real = np.asarray(add_real)
    xb_real = np.asarray(xb_real)
    alpha_real = np.asarray(alpha_real) if alpha_edges is not None else None

    xd_joint_real = np.mean(xd_real, axis=0)
    T_joint_real = np.mean(T_real, axis=0)
    add_joint_real = np.mean(add_real, axis=0)
    xb_joint_real = np.mean(xb_real, axis=0)
    alpha_joint_real = np.mean(alpha_real, axis=0) if alpha_real is not None else None

    n_real = len(per_ds_real)
    cmap_real = plt.get_cmap("tab10" if n_real <= 10 else "tab20")
    colors_real = [cmap_real(i) for i in range(n_real)]

    fig_r, axes_r = plt.subplots(2, 3, figsize=(18, 8.5))
    ax0r, ax1r, ax2r = axes_r[0, 0], axes_r[0, 1], axes_r[0, 2]
    ax3r, ax4r, ax5r = axes_r[1, 0], axes_r[1, 1], axes_r[1, 2]
    ax5r.axis("off")

    for i, rec in enumerate(per_ds_real):
        ax0r.plot(x_add, add_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax0r.plot(x_add, add_joint_real, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax0r.set_title(r"Joint density of $x_d-x_b$ (no synth)")
    ax0r.set_xlabel(r"$(x_d-x_b)/U_0$")
    ax0r.set_ylabel("density")
    ax0r.set_xlim(add_xlim)
    ax0r.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax0r, n_real)

    for i, rec in enumerate(per_ds_real):
        ax1r.plot(x_xd, xd_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax1r.plot(x_xd, xd_joint_real, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax1r.set_title(r"Joint density of $x_d$ (no synth)")
    ax1r.set_xlabel(r"$x_d/U_0$")
    ax1r.set_ylabel("density")
    ax1r.set_xlim(xd_xlim)
    ax1r.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax1r, n_real)

    for i, rec in enumerate(per_ds_real):
        ax2r.plot(x_T, T_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax2r.plot(x_T, T_joint_real, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax2r.set_title(r"Joint density of $T$ (no synth)")
    ax2r.set_xlabel(r"$T/T_0$")
    ax2r.set_ylabel("density")
    ax2r.set_xlim(T_xlim)
    ax2r.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax2r, n_real)

    # xb
    for i, rec in enumerate(per_ds_real):
        ax3r.plot(x_xb, xb_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
    ax3r.plot(x_xb, xb_joint_real, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
    ax3r.set_title(r"Joint density of $x_b$ (no synth)")
    ax3r.set_xlabel(r"$x_b/U_0$")
    ax3r.set_ylabel("density")
    ax3r.set_xlim(xb_xlim)
    ax3r.grid(alpha=0.25, linestyle="--")
    _add_adaptive_legend(ax3r, n_real)

    # alpha
    if alpha_edges is not None and alpha_joint_real is not None:
        for i, rec in enumerate(per_ds_real):
            ax4r.plot(x_alpha, alpha_real[i], color=colors_real[i], lw=1.0, alpha=0.65, label=rec["name"])
        ax4r.plot(x_alpha, alpha_joint_real, color="#d62728", lw=2.5, label="joint (equal-weight)", zorder=100)
        ax4r.set_title(r"Joint density of $\alpha$ (no synth)")
        ax4r.set_xlabel(r"$\alpha\,T_0$")
        ax4r.set_ylabel("density")
        if alp_xlim is not None:
            ax4r.set_xlim(alp_xlim)
        ax4r.grid(alpha=0.25, linestyle="--")
        _add_adaptive_legend(ax4r, n_real)
    else:
        ax4r.text(0.5, 0.5, "No valid alpha samples", ha="center", va="center")
        ax4r.set_axis_off()

    fig_r.suptitle(
        f"Joint distributions (each dataset contributes equally) — no synth — {normalization_type}",
        fontsize=13
    )
    fig_r.tight_layout(rect=[0, 0.02, 1, 0.95])
    joint_no_file = os.path.join(
        save_dir,
        f"JOINT_equal_weight_xd_T_distributions_dimensionless_{normalization_type}_noSynth.png"
    )
    fig_r.savefig(joint_no_file, dpi=dpi)
    plt.close(fig_r)
    if show:
        print(f"Saved joint (no synth): {joint_no_file}")        

def gamma_mom(alpha: np.ndarray) -> tuple[float, float]:
    """
    Method-of-moments estimate for Gamma(shape=k, scale=theta).
    k = mean^2/var, theta = var/mean
    """
    alpha = np.asarray(alpha, dtype=float)
    m = float(np.mean(alpha))
    v = float(np.var(alpha, ddof=1)) if len(alpha) > 1 else float(np.var(alpha))
    v = max(v, 1e-12)
    m = max(m, 1e-12)
    k = (m * m) / v
    theta = v / m
    return float(k), float(theta)


def gamma_mle(alpha: np.ndarray,
              max_iter: int = 100,
              tol: float = 1e-10) -> tuple[float, float]:
    """
    MLE for Gamma(shape=k, scale=theta) using Newton iterations on:
        log(k) - ψ(k) = log(mean) - mean(log(alpha))
    Then theta = mean / k.

    Requires SciPy for digamma/polygamma. If not available, use gamma_mom.
    """
    alpha = np.asarray(alpha, dtype=float)
    alpha = alpha[np.isfinite(alpha) & (alpha > 0)]
    if len(alpha) < 2 or not _HAVE_SCIPY:
        return gamma_mom(alpha)

    m = float(np.mean(alpha))
    s = float(np.log(m) - np.mean(np.log(alpha)))  # RHS

    # Initial guess (common approximation)
    # k0 ≈ (3 - s + sqrt((s-3)^2 + 24s)) / (12s)
    if s <= 0:
        k = max(1e-3, (m * m) / max(np.var(alpha, ddof=1), 1e-12))
    else:
        k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
        k = max(k, 1e-3)

    for _ in range(max_iter):
        f = math.log(k) - float(digamma(k)) - s
        fp = (1.0 / k) - float(polygamma(1, k))  # derivative wrt k
        step = f / fp
        k_new = k - step
        # keep positivity
        if k_new <= 0:
            k_new = k / 2.0
        if abs(k_new - k) / max(k, 1e-12) < tol:
            k = k_new
            break
        k = k_new

    theta = m / max(k, 1e-12)
    return float(k), float(theta)


def gamma_asymptotic_ci(k_hat: float,
                        theta_hat: float,
                        n: int,
                        z: float = 1.96) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Approximate CI using observed Fisher information (Wald) and log-parameterization.
    For Gamma(k, theta), observed information at MLE:
        I = [[n*ψ1(k), n/theta],
             [n/theta, n*k/theta^2]]
    Use cov = I^{-1}. Then log-CI via delta method:
        se(log k) = se(k)/k, se(log theta) = se(theta)/theta
    """
    k_hat = float(max(k_hat, 1e-12))
    theta_hat = float(max(theta_hat, 1e-12))
    n = int(max(n, 1))

    if not _HAVE_SCIPY or n < 3:
        # fallback: very rough bounds (no SciPy or too few points)
        return (k_hat, k_hat), (theta_hat, theta_hat)

    psi1 = float(polygamma(1, k_hat))  # trigamma ψ1(k)

    # Observed information matrix
    I11 = n * psi1
    I12 = n / theta_hat
    I22 = n * k_hat / (theta_hat ** 2)

    det = I11 * I22 - I12 * I12
    det = max(det, 1e-18)

    cov11 = I22 / det
    cov22 = I11 / det

    se_k = math.sqrt(max(cov11, 0.0))
    se_theta = math.sqrt(max(cov22, 0.0))

    # log-scale CI to keep positivity
    se_log_k = se_k / k_hat
    se_log_theta = se_theta / theta_hat

    k_lo = math.exp(math.log(k_hat) - z * se_log_k)
    k_hi = math.exp(math.log(k_hat) + z * se_log_k)
    th_lo = math.exp(math.log(theta_hat) - z * se_log_theta)
    th_hi = math.exp(math.log(theta_hat) + z * se_log_theta)

    return (float(k_lo), float(k_hi)), (float(th_lo), float(th_hi))


def gamma_bootstrap_ci(alpha: np.ndarray,
                       n_boot: int,
                       rng: np.random.Generator,
                       q: tuple[float, float] = (0.05, 0.95)) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Bootstrap CI (percentiles) for Gamma(k, theta) estimated from alpha.
    Uses gamma_mle if SciPy is available, else gamma_mom.
    """
    alpha = np.asarray(alpha, dtype=float)
    alpha = alpha[np.isfinite(alpha) & (alpha > 0)]
    n = len(alpha)
    if n < 3 or n_boot <= 0:
        k_hat, th_hat = gamma_mle(alpha)
        return (k_hat, k_hat), (th_hat, th_hat)

    ks = np.empty(n_boot)
    ths = np.empty(n_boot)
    for b in range(n_boot):
        samp = alpha[rng.integers(0, n, size=n)]
        k_b, th_b = gamma_mle(samp)
        ks[b] = k_b
        ths[b] = th_b

    k_lo, k_hi = np.quantile(ks, q)
    th_lo, th_hi = np.quantile(ths, q)
    return (float(k_lo), float(k_hi)), (float(th_lo), float(th_hi))


def get_alpha_samples(df: pd.DataFrame) -> np.ndarray:
    """
    Return alpha samples for a lineage.
    Prefer column 'alpha' if exists, else compute alpha ≈ log(xd/xb)/T.
    """
    if False:#"alpha" in df.columns:
        a = pd.to_numeric(df["alpha"], errors="coerce").to_numpy(dtype=float)
    else:
        xb = pd.to_numeric(df["l0.0D"], errors="coerce").to_numpy(dtype=float)
        xd = pd.to_numeric(df["l1.0D"], errors="coerce").to_numpy(dtype=float)
        T = pd.to_numeric(df["D"], errors="coerce").to_numpy(dtype=float)
        # alpha = ln(xd/xb) / T
        a = np.log(np.maximum(xd, 1e-12) / np.maximum(xb, 1e-12)) / np.maximum(T, 1e-12)

    a = a[np.isfinite(a) & (a > 0)]
    return a


CHI2_1_95 = 3.84  # 95% quantile for chi-square with 1 dof


def _safe_exp(x: np.ndarray) -> np.ndarray:
    """Stable exp for large-magnitude inputs."""
    return np.exp(np.clip(x, -700, 700))


def fit_ou_profile_from_pairs(
    y0: np.ndarray,
    y1: np.ndarray,
    dt: np.ndarray,
    grid_size: int = 250,
    tau_min: Optional[float] = None,
    tau_max: Optional[float] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Profile-likelihood OU fit using transition pairs (y0 -> y1) and gaps dt.

    Parameters
    ----------
    y0, y1 : arrays of shape (M,)
        Successive observations (pairs).
    dt : array of shape (M,)
        Time gaps for each pair.
    grid_size : int
        Number of tau grid points (log-spaced).
    tau_min, tau_max : float or None
        If None, inferred from dt via tau_min=0.1*min(dt), tau_max=10*max(dt).

    Returns
    -------
    est : dict
        Point estimates and profile-likelihood bounds.
    dbg : dict
        Diagnostic grids: tau_grid, ll_grid, mu_grid, sigma_grid.
    """
    y0 = np.asarray(y0, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    dt = np.asarray(dt, dtype=float)

    if len(dt) < 2:
        raise ValueError("Need at least 2 transitions to fit OU.")

    dt_pos = dt[dt > 0]
    if len(dt_pos) == 0:
        raise ValueError("All dt are non-positive.")

    dt_min = float(np.min(dt_pos))
    dt_max = float(np.max(dt_pos))

    if tau_min is None:
        tau_min = 0.1 * dt_min
    if tau_max is None:
        tau_max = 10.0 * dt_max

    tau_min = max(float(tau_min), 1e-9)
    tau_max = max(float(tau_max), tau_min * 1.01)

    tau_grid = np.exp(np.linspace(np.log(tau_min), np.log(tau_max), grid_size))

    ll_grid = np.empty_like(tau_grid)
    mu_grid = np.empty_like(tau_grid)
    sigma_grid = np.empty_like(tau_grid)

    for j, tau in enumerate(tau_grid):
        a = _safe_exp(-dt / tau)
        v = np.maximum(1.0 - a**2, 1e-12)

        r = y1 - a * y0
        # weights: (1-a)^2/(1-a^2) = (1-a)/(1+a)
        w = np.maximum((1.0 - a) / (1.0 + a), 1e-12)

        mu_hat = np.sum(w * (r / (1.0 - a))) / np.sum(w)
        e = y1 - a * y0 - (1.0 - a) * mu_hat
        sigma2_hat = max(float(np.mean((e**2) / v)), 1e-12)
        sigma_hat = math.sqrt(sigma2_hat)

        ll = -0.5 * np.sum(np.log(sigma2_hat * v) + (e**2) / (sigma2_hat * v))

        ll_grid[j] = ll
        mu_grid[j] = mu_hat
        sigma_grid[j] = sigma_hat

    j_star = int(np.argmax(ll_grid))
    ll_max = float(ll_grid[j_star])
    tau_hat = float(tau_grid[j_star])
    mu_hat = float(mu_grid[j_star])
    sigma_hat = float(sigma_grid[j_star])

    # Profile-likelihood CI for tau
    inside = 2.0 * (ll_max - ll_grid) <= CHI2_1_95
    if np.any(inside):
        tau_lo = float(tau_grid[np.where(inside)[0][0]])
        tau_hi = float(tau_grid[np.where(inside)[0][-1]])
    else:
        tau_lo = tau_hi = tau_hat

    # mu/sigma bounds at tau endpoints (conservative)
    j_lo = int(np.argmin(np.abs(tau_grid - tau_lo)))
    j_hi = int(np.argmin(np.abs(tau_grid - tau_hi)))
    mu_lo, mu_hi = float(mu_grid[j_lo]), float(mu_grid[j_hi])
    sig_lo, sig_hi = float(sigma_grid[j_lo]), float(sigma_grid[j_hi])

    est = {
        "mu_hat": mu_hat,
        "tau_hat": tau_hat,
        "sigma_hat": sigma_hat,
        "ll_max": ll_max,
        "tau_ci_low": min(tau_lo, tau_hi),
        "tau_ci_high": max(tau_lo, tau_hi),
        "mu_ci_low": min(mu_lo, mu_hi),
        "mu_ci_high": max(mu_lo, mu_hi),
        "sigma_ci_low": min(sig_lo, sig_hi),
        "sigma_ci_high": max(sig_lo, sig_hi),
    }

    dbg = {
        "tau_grid": tau_grid,
        "ll_grid": ll_grid,
        "mu_grid": mu_grid,
        "sigma_grid": sigma_grid,
    }

    return est, dbg


def bootstrap_bounds_from_pairs(
    y0: np.ndarray,
    y1: np.ndarray,
    dt: np.ndarray,
    grid_size: int,
    n_boot: int,
    rng: np.random.Generator,
    tau_min: float,
    tau_max: float,
    ci: Tuple[float, float] = (0.05, 0.95),
) -> Dict[str, float]:
    """Bootstrap transitions within a lineage to get empirical percentile bounds."""

    y0 = np.asarray(y0, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    dt = np.asarray(dt, dtype=float)

    M = len(dt)
    mu_s = np.empty(n_boot)
    tau_s = np.empty(n_boot)
    sig_s = np.empty(n_boot)

    tau_grid = np.exp(np.linspace(np.log(max(tau_min, 1e-9)), np.log(max(tau_max, tau_min * 1.01)), grid_size))

    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        y0b, y1b, dtb = y0[idx], y1[idx], dt[idx]

        ll_grid = np.empty_like(tau_grid)
        mu_grid = np.empty_like(tau_grid)
        sigma_grid = np.empty_like(tau_grid)

        for j, tau in enumerate(tau_grid):
            a = _safe_exp(-dtb / tau)
            v = np.maximum(1.0 - a**2, 1e-12)
            r = y1b - a * y0b
            w = np.maximum((1.0 - a) / (1.0 + a), 1e-12)
            mu_hat = np.sum(w * (r / (1.0 - a))) / np.sum(w)
            e = y1b - a * y0b - (1.0 - a) * mu_hat
            sigma2_hat = max(float(np.mean((e**2) / v)), 1e-12)
            ll = -0.5 * np.sum(np.log(sigma2_hat * v) + (e**2) / (sigma2_hat * v))
            ll_grid[j] = ll
            mu_grid[j] = mu_hat
            sigma_grid[j] = math.sqrt(sigma2_hat)

        j_star = int(np.argmax(ll_grid))
        mu_s[b] = mu_grid[j_star]
        tau_s[b] = tau_grid[j_star]
        sig_s[b] = sigma_grid[j_star]

    lo_q, hi_q = ci
    return {
        "mu_boot_low": float(np.quantile(mu_s, lo_q)),
        "mu_boot_high": float(np.quantile(mu_s, hi_q)),
        "tau_boot_low": float(np.quantile(tau_s, lo_q)),
        "tau_boot_high": float(np.quantile(tau_s, hi_q)),
        "sigma_boot_low": float(np.quantile(sig_s, lo_q)),
        "sigma_boot_high": float(np.quantile(sig_s, hi_q)),
    }


def fit_lineage(df_lin: pd.DataFrame,
                grid_size: int,
                tau_min_factor: float,
                tau_max_factor: float,
                bootstrap: int,
                rng: np.random.Generator) -> List[Dict[str, object]]:
    """Fit both hypotheses for a single lineage."""

    lineage_id = int(df_lin["Id"].iloc[0])
    df = df_lin.sort_values("time").reset_index(drop=True)
    
    
    # ---- Gamma fit for growth rates (per lineage, independent of hypothesis) ----
    alpha = get_alpha_samples(df)

    if len(alpha) >= 3:
        gamma_shape_hat, gamma_scale_hat = gamma_mle(alpha)

        # Asymptotic CI (fast). If SciPy missing, returns degenerate bounds.
        (gamma_shape_ci_low, gamma_shape_ci_high), (gamma_scale_ci_low, gamma_scale_ci_high) = \
            gamma_asymptotic_ci(gamma_shape_hat, gamma_scale_hat, n=len(alpha))

        # Optional bootstrap CI (if you already set --bootstrap > 0)
        if bootstrap and bootstrap > 0:
            (gamma_shape_boot_low, gamma_shape_boot_high), (gamma_scale_boot_low, gamma_scale_boot_high) = \
                gamma_bootstrap_ci(alpha, n_boot=int(bootstrap), rng=rng)

        else:
            gamma_shape_boot_low = gamma_shape_boot_high = np.nan
            gamma_scale_boot_low = gamma_scale_boot_high = np.nan
    else:
        gamma_shape_hat = gamma_scale_hat = np.nan
        gamma_shape_ci_low = gamma_shape_ci_high = np.nan
        gamma_scale_ci_low = gamma_scale_ci_high = np.nan
        gamma_shape_boot_low = gamma_shape_boot_high = np.nan
        gamma_scale_boot_low = gamma_scale_boot_high = np.nan


    xb = df["l0.0D"].to_numpy(dtype=float)
    xd = df["l1.0D"].to_numpy(dtype=float)
    T = df["D"].to_numpy(dtype=float)

    out_rows: List[Dict[str, object]] = []

    for hyp in ("sizer", "adder"):
        y = xd if hyp == "sizer" else (xd - xb)

        # transitions k -> k+1, with dt = T[k+1] = T[1:]
        y0 = y[:-1]
        y1 = y[1:]
        dt = T[1:]

        mask = np.isfinite(y0) & np.isfinite(y1) & np.isfinite(dt) & (dt > 0)
        y0, y1, dt = y0[mask], y1[mask], dt[mask]

        row: Dict[str, object] = {
            "lineage_id": lineage_id,
            "hypothesis": hyp,
            "n_cycles": int(len(df)),
            "n_transitions": int(len(dt)),
        }
        
        
        # Attach Gamma(alpha) estimates to every row (same for both hypotheses)
        row.update({
            "gamma_shape_hat": gamma_shape_hat,
            "gamma_scale_hat": gamma_scale_hat,
            "gamma_shape_ci_low": gamma_shape_ci_low,
            "gamma_shape_ci_high": gamma_shape_ci_high,
            "gamma_scale_ci_low": gamma_scale_ci_low,
            "gamma_scale_ci_high": gamma_scale_ci_high,
            "gamma_shape_boot_low": gamma_shape_boot_low,
            "gamma_shape_boot_high": gamma_shape_boot_high,
            "gamma_scale_boot_low": gamma_scale_boot_low,
            "gamma_scale_boot_high": gamma_scale_boot_high,
            "n_alpha_samples": int(len(alpha)),
            "gamma_method": "mle" if _HAVE_SCIPY else "mom",
            "gamma_ci_method": "asymptotic" if _HAVE_SCIPY else "none",
        })


        if len(dt) < 2:
            row.update({
                "mu_hat": np.nan,
                "tau_hat": np.nan,
                "sigma_hat": np.nan,
                "tau_ci_low": np.nan,
                "tau_ci_high": np.nan,
                "mu_ci_low": np.nan,
                "mu_ci_high": np.nan,
                "sigma_ci_low": np.nan,
                "sigma_ci_high": np.nan,
                "ll_max": np.nan,
                "bounds_method": "insufficient_data",
            })
            out_rows.append(row)
            continue

        dt_min = float(np.min(dt))
        dt_max = float(np.max(dt))
        tau_min = max(1e-9, tau_min_factor * dt_min)
        tau_max = max(tau_min * 1.01, tau_max_factor * dt_max)

        est, _ = fit_ou_profile_from_pairs(
            y0=y0, y1=y1, dt=dt,
            grid_size=grid_size,
            tau_min=tau_min,
            tau_max=tau_max,
        )
        row.update(est)
        row["bounds_method"] = "profile_likelihood"

        if bootstrap and bootstrap > 0:
            boot = bootstrap_bounds_from_pairs(
                y0=y0, y1=y1, dt=dt,
                grid_size=grid_size,
                n_boot=int(bootstrap),
                rng=rng,
                tau_min=tau_min,
                tau_max=tau_max,
                ci=(0.05, 0.95),
            )
            row.update(boot)
            row["bounds_method"] = "profile_likelihood+bootstrap"

        out_rows.append(row)

    return out_rows

def fit_dataset(
    df: pd.DataFrame,
    grid_size: int,
    tau_min_factor: float,
    tau_max_factor: float,
    bootstrap: int,
    rng: np.random.Generator,
) -> list[dict]:
    """
    Fit OU (and Gamma) once per dataset, producing one row per hypothesis: 'sizer' and 'adder'.
    We pool *within-lineage* transition pairs across all lineages; no cross-lineage pairs are created.
    """
    # ---- Dataset-level Gamma over all cycles (shared across hypotheses) ----
    alpha = get_alpha_samples(df)  # uses l0.0D, l1.0D, D
    if len(alpha) >= 3:
        gamma_shape_hat, gamma_scale_hat = gamma_mle(alpha)
        (gsh_lo, gsh_hi), (gsc_lo, gsc_hi) = gamma_asymptotic_ci(
            gamma_shape_hat, gamma_scale_hat, n=len(alpha)
        )
        if bootstrap and bootstrap > 0:
            (gsb_lo, gsb_hi), (gcb_lo, gcb_hi) = gamma_bootstrap_ci(
                alpha, n_boot=int(bootstrap), rng=rng
            )
        else:
            gsb_lo = gsb_hi = np.nan
            gcb_lo = gcb_hi = np.nan
    else:
        gamma_shape_hat = gamma_scale_hat = np.nan
        gsh_lo = gsh_hi = gsc_lo = gsc_hi = np.nan
        gsb_lo = gsb_hi = gcb_lo = gcb_hi = np.nan

    # keep these so base_cols render nicely in the CSV
    n_cycles_total = int(len(df))

    results: list[dict] = []

    for hyp in ("sizer", "adder"):
        Y0_list, Y1_list, DT_list = [], [], []

        # build pooled transition pairs from each lineage (no cross-lineage links)
        for _, df_lin in df.groupby("Id", sort=True):
            df_lin = df_lin.sort_values("time").reset_index(drop=True)
            xb = df_lin["l0.0D"].to_numpy(dtype=float)
            xd = df_lin["l1.0D"].to_numpy(dtype=float)
            T  = df_lin["D"].to_numpy(dtype=float)
            y  = xd if hyp == "sizer" else (xd - xb)

            y0 = y[:-1]; y1 = y[1:]; dt = T[1:]
            m = np.isfinite(y0) & np.isfinite(y1) & np.isfinite(dt) & (dt > 0)
            if np.any(m):
                Y0_list.append(y0[m]); Y1_list.append(y1[m]); DT_list.append(dt[m])

        if len(DT_list) == 0:
            # insufficient data, write a single placeholder row
            results.append({
                "lineage_id": -1,                 # <<< NEW: sentinel for dataset-level
                "hypothesis": hyp,
                "n_cycles": n_cycles_total,       # <<< NEW: keep base_cols consistent
                "n_transitions": 0,
                "mu_hat": np.nan, "tau_hat": np.nan, "sigma_hat": np.nan,
                "tau_ci_low": np.nan, "tau_ci_high": np.nan,
                "mu_ci_low": np.nan, "mu_ci_high": np.nan,
                "sigma_ci_low": np.nan, "sigma_ci_high": np.nan,
                "ll_max": np.nan, "bounds_method": "insufficient_data",
                # dataset-level Gamma
                "gamma_shape_hat": gamma_shape_hat, "gamma_scale_hat": gamma_scale_hat,
                "gamma_shape_ci_low": gsh_lo, "gamma_shape_ci_high": gsh_hi,
                "gamma_scale_ci_low": gsc_lo, "gamma_scale_ci_high": gsc_hi,
                "gamma_shape_boot_low": gsb_lo, "gamma_shape_boot_high": gsb_hi,
                "gamma_scale_boot_low": gcb_lo, "gamma_scale_boot_high": gcb_hi,
                "n_alpha_samples": int(len(alpha)),
                "gamma_method": "mle" if _HAVE_SCIPY else "mom",
                "gamma_ci_method": "asymptotic" if _HAVE_SCIPY else "none",
            })
            continue

        Y0 = np.concatenate(Y0_list)
        Y1 = np.concatenate(Y1_list)
        DT = np.concatenate(DT_list)

        # tau grid bounds from pooled DT
        dt_min = float(np.min(DT))
        dt_max = float(np.max(DT))
        tau_min = max(1e-9, tau_min_factor * dt_min)
        tau_max = max(tau_min * 1.01, tau_max_factor * dt_max)

        est, _ = fit_ou_profile_from_pairs(
            y0=Y0, y1=Y1, dt=DT,
            grid_size=grid_size,
            tau_min=tau_min, tau_max=tau_max,
        )

        row = {**est}
        row.update({
            "lineage_id": -1,                 # <<< NEW
            "hypothesis": hyp,
            "n_cycles": n_cycles_total,       # <<< NEW
            "n_transitions": int(len(DT)),
            # dataset-level Gamma
            "gamma_shape_hat": gamma_shape_hat, "gamma_scale_hat": gamma_scale_hat,
            "gamma_shape_ci_low": gsh_lo, "gamma_shape_ci_high": gsh_hi,
            "gamma_scale_ci_low": gsc_lo, "gamma_scale_ci_high": gsc_hi,
            "gamma_shape_boot_low": gsb_lo, "gamma_shape_boot_high": gsb_hi,
            "gamma_scale_boot_low": gcb_lo, "gamma_scale_boot_high": gcb_hi,
            "n_alpha_samples": int(len(alpha)),
            "gamma_method": "mle" if _HAVE_SCIPY else "mom",
            "gamma_ci_method": "asymptotic" if _HAVE_SCIPY else "none",
            "bounds_method": "profile_likelihood",
        })

        # ---- Optional: dataset-level uncertainty via lineage bootstrap ----
        if bootstrap and bootstrap > 0:
            ids = list(df["Id"].dropna().unique())
            L = len(ids)
            mu_b, tau_b, sig_b = np.empty(bootstrap), np.empty(bootstrap), np.empty(bootstrap)

            for b in range(bootstrap):
                idx = rng.integers(0, L, size=L)   # resample lineages
                Y0b, Y1b, DTb = [], [], []
                for j in idx:
                    df_lin = df[df["Id"] == ids[j]].sort_values("time").reset_index(drop=True)
                    xb = df_lin["l0.0D"].to_numpy(dtype=float)
                    xd = df_lin["l1.0D"].to_numpy(dtype=float)
                    T  = df_lin["D"].to_numpy(dtype=float)
                    y = xd if hyp == "sizer" else (xd - xb)
                    y0 = y[:-1]; y1 = y[1:]; dt = T[1:]
                    m = np.isfinite(y0) & np.isfinite(y1) & np.isfinite(dt) & (dt > 0)
                    if np.any(m):
                        Y0b.append(y0[m]); Y1b.append(y1[m]); DTb.append(dt[m])

                if len(DTb) == 0:
                    mu_b[b] = tau_b[b] = sig_b[b] = np.nan
                    continue

                Y0b = np.concatenate(Y0b); Y1b = np.concatenate(Y1b); DTb = np.concatenate(DTb)
                est_b, _ = fit_ou_profile_from_pairs(
                    y0=Y0b, y1=Y1b, dt=DTb,
                    grid_size=grid_size, tau_min=tau_min, tau_max=tau_max,
                )
                mu_b[b], tau_b[b], sig_b[b] = est_b["mu_hat"], est_b["tau_hat"], est_b["sigma_hat"]

            def q95(x):
                x = x[np.isfinite(x)]
                return (np.quantile(x, 0.05), np.quantile(x, 0.95)) if len(x) else (np.nan, np.nan)

            row["mu_boot_low"],    row["mu_boot_high"]    = q95(mu_b)
            row["tau_boot_low"],   row["tau_boot_high"]   = q95(tau_b)
            row["sigma_boot_low"], row["sigma_boot_high"] = q95(sig_b)
            row["bounds_method"] = "profile_likelihood+bootstrap"

        results.append(row)

    return results
def load_lineage_dataset(path: str) -> pd.DataFrame:
    """
    Load either:
      - CSV file with columns: time, Id, l0.0D, l1.0D, D, (optional f, alpha, ...)
      - Pickled .pt/.pkl containing dict with key 'observations' shaped
        (batch_size, nGenerations, 4) = [f, xb, xd, T], plus optional 'u', 'ts'.

    Returns a pandas DataFrame in the CSV-like long format used by the estimator:
      columns: time, Id, l0.0D, l1.0D, D, f
    """
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".csv":
        df = pd.read_csv(path)
        return df

    if ext in {".pt", ".pkl", ".pickle"}:
        # Your code uses: pickle.dump({'observations': ..., 'u': ..., 'ts': ...}, open(filename,'wb'))
        # We'll first try pickle.load, then optionally torch.load if pickle fails.
        obj = None
        with open(path, "rb") as f:
            try:
                obj = pickle.load(f)
            except Exception as e_pickle:
                # Optional fallback: if someone saved using torch.save(...)
                try:
                    import torch
                    obj = torch.load(f, map_location="cpu")
                except Exception as e_torch:
                    raise ValueError(
                        f"Failed to load {path} as pickle and as torch. "
                        f"pickle error: {e_pickle}; torch error: {e_torch}"
                    )

        if not isinstance(obj, dict) or "observations" not in obj:
            raise ValueError(f"{path} does not contain a dict with key 'observations'.")

        obs = obj["observations"]
        obs = np.asarray(obs)

        if obs.ndim != 3 or obs.shape[2] != 4:
            raise ValueError(
                f"'observations' in {path} must have shape (batch_size, nGenerations, 4). "
                f"Got {obs.shape}."
            )

        batch_size, n_gen, _ = obs.shape

        # Build long DataFrame rows
        # obs[l,g] = [f, xb, xd, T]
        f_arr  = obs[:, :, 0]
        xb_arr = obs[:, :, 1]
        xd_arr = obs[:, :, 2]
        T_arr  = obs[:, :, 3]

        # Flatten into vectors
        Id = np.repeat(np.arange(batch_size), n_gen)
        time = np.tile(np.arange(1, n_gen + 1), batch_size)  # cycle index 1..n_gen

        df = pd.DataFrame({
            "Id": Id,
            "time": time,
            "l0.0D": xb_arr.reshape(-1),
            "l1.0D": xd_arr.reshape(-1),
            "D": T_arr.reshape(-1),
            "f": f_arr.reshape(-1),
        })

        return df

    raise ValueError(f"Unsupported file type: {path} (ext={ext}). Use .csv or .pt/.pkl/.pickle.")

def process_files(paths: List[str],
                  names: List[str],
                  out_path: str,
                  grid_size: int,
                  tau_min_factor: float,
                  tau_max_factor: float,
                  bootstrap: int,
                  seed: int,
                  per_dataset: bool = False) -> None:
    """Main processing loop across datasets.

    If per_dataset=False (default): keep the original behavior – one row per (dataset, lineage, hypothesis).
    If per_dataset=True: pool valid within-lineage transitions across each dataset and produce ONE row
                         per (dataset, hypothesis); lineage_id is set to -1.
    """

    if len(paths) != len(names):
        raise ValueError("--paths and --names must have the same length")

    rng = np.random.default_rng(seed)

    required_cols = {"time", "Id", "l0.0D", "l1.0D", "D"}
    all_rows: List[Dict[str, object]] = []

    # =========================
    # PHYSICAL-UNITS ESTIMATES
    # =========================
    for path, ds_name in zip(paths, names):
        df = load_lineage_dataset(path)
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")

        # Coerce numerics & drop incomplete rows
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=list(required_cols)).copy()

        if per_dataset:
            # ---- One dataset-level estimate per hypothesis ----
            rows = fit_dataset(
                df=df,
                grid_size=grid_size,
                tau_min_factor=tau_min_factor,
                tau_max_factor=tau_max_factor,
                bootstrap=bootstrap,
                rng=rng,
            )
            for r in rows:
                r["dataset"] = ds_name
                all_rows.append(r)

        else:
            # ---- Original per-lineage behavior ----
            for lineage_id, df_lin in df.groupby("Id", sort=True):
                if len(df_lin) < 3:
                    # placeholders for both hypotheses
                    for hyp in ("sizer", "adder"):
                        all_rows.append({
                            "dataset": ds_name,
                            "lineage_id": int(lineage_id),
                            "hypothesis": hyp,
                            "n_cycles": int(len(df_lin)),
                            "n_transitions": max(int(len(df_lin) - 1), 0),
                            "mu_hat": np.nan,
                            "tau_hat": np.nan,
                            "sigma_hat": np.nan,
                            "tau_ci_low": np.nan,
                            "tau_ci_high": np.nan,
                            "mu_ci_low": np.nan,
                            "mu_ci_high": np.nan,
                            "sigma_ci_low": np.nan,
                            "sigma_ci_high": np.nan,
                            "ll_max": np.nan,
                            "bounds_method": "insufficient_data",
                        })
                    continue

                rows = fit_lineage(
                    df_lin=df_lin,
                    grid_size=grid_size,
                    tau_min_factor=tau_min_factor,
                    tau_max_factor=tau_max_factor,
                    bootstrap=bootstrap,
                    rng=rng,
                )
                for r in rows:
                    r["dataset"] = ds_name
                    all_rows.append(r)

    out_df = pd.DataFrame(all_rows)

    # Column order (same as your original)
    base_cols = [
        "dataset", "lineage_id", "hypothesis", "n_cycles", "n_transitions",
        # OU(theta_u)
        "mu_hat", "tau_hat", "sigma_hat",
        "tau_ci_low", "tau_ci_high",
        "mu_ci_low", "mu_ci_high",
        "sigma_ci_low", "sigma_ci_high",
        "ll_max", "bounds_method",
        # Gamma(alpha)
        "gamma_shape_hat", "gamma_scale_hat",
        "gamma_shape_ci_low", "gamma_shape_ci_high",
        "gamma_scale_ci_low", "gamma_scale_ci_high",
        "n_alpha_samples", "gamma_method", "gamma_ci_method",
    ]
    boot_cols = [
        "mu_boot_low", "mu_boot_high",
        "tau_boot_low", "tau_boot_high",
        "sigma_boot_low", "sigma_boot_high",
        "gamma_shape_boot_low", "gamma_shape_boot_high",
        "gamma_scale_boot_low", "gamma_scale_boot_high",
    ]
    cols = [c for c in base_cols if c in out_df.columns] + [c for c in boot_cols if c in out_df.columns]
    rest = [c for c in out_df.columns if c not in set(cols)]
    out_df = out_df[cols + rest]

    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    # ==========================================================
    # DIMENSIONLESS ANALYSIS — SIZER  (U0 = median(x_d), T0 = median(T))
    # ==========================================================
    all_rows_dimensionless_sizer: List[Dict[str, object]] = []
    for path, ds_name in zip(paths, names):
        df = load_lineage_dataset(path)
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")

        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=list(required_cols)).copy()

        U0_sizer = df["l1.0D"].median()
        T0 = df["D"].median()

        df_norm_sizer = df.copy()
        df_norm_sizer["l0.0D"] = df_norm_sizer["l0.0D"] / U0_sizer
        df_norm_sizer["l1.0D"] = df_norm_sizer["l1.0D"] / U0_sizer
        df_norm_sizer["D"] = df_norm_sizer["D"] / T0

        if per_dataset:
            rows = fit_dataset(
                df=df_norm_sizer,
                grid_size=grid_size,
                tau_min_factor=tau_min_factor,
                tau_max_factor=tau_max_factor,
                bootstrap=bootstrap,
                rng=rng,
            )
            for r in rows:
                r["dataset"] = ds_name
                r["U0"] = U0_sizer
                r["T0"] = T0
                r["units"] = "dimensionless_sizer"
                all_rows_dimensionless_sizer.append(r)
        else:
            for lineage_id, df_lin in df_norm_sizer.groupby("Id", sort=True):
                if len(df_lin) < 3:
                    for hyp in ("sizer", "adder"):
                        all_rows_dimensionless_sizer.append({
                            "dataset": ds_name,
                            "lineage_id": int(lineage_id),
                            "hypothesis": hyp,
                            "n_cycles": int(len(df_lin)),
                            "n_transitions": max(int(len(df_lin) - 1), 0),
                            "mu_hat": np.nan,
                            "tau_hat": np.nan,
                            "sigma_hat": np.nan,
                            "tau_ci_low": np.nan,
                            "tau_ci_high": np.nan,
                            "mu_ci_low": np.nan,
                            "mu_ci_high": np.nan,
                            "sigma_ci_low": np.nan,
                            "sigma_ci_high": np.nan,
                            "ll_max": np.nan,
                            "bounds_method": "insufficient_data",
                            "U0": U0_sizer, "T0": T0, "units": "dimensionless_sizer",
                        })
                    continue

                rows = fit_lineage(
                    df_lin=df_lin,
                    grid_size=grid_size,
                    tau_min_factor=tau_min_factor,
                    tau_max_factor=tau_max_factor,
                    bootstrap=bootstrap,
                    rng=rng,
                )
                for r in rows:
                    r["dataset"] = ds_name
                    r["U0"] = U0_sizer
                    r["T0"] = T0
                    r["units"] = "dimensionless_sizer"
                    all_rows_dimensionless_sizer.append(r)

    out_df_dimensionless_sizer = pd.DataFrame(all_rows_dimensionless_sizer)
    dimensionless_cols = base_cols + ["U0", "T0", "units"]
    cols_dim_sizer = [c for c in dimensionless_cols if c in out_df_dimensionless_sizer.columns] + \
                     [c for c in boot_cols if c in out_df_dimensionless_sizer.columns]
    rest_dim_sizer = [c for c in out_df_dimensionless_sizer.columns if c not in set(cols_dim_sizer)]
    out_df_dimensionless_sizer = out_df_dimensionless_sizer[cols_dim_sizer + rest_dim_sizer]

    base, ext = os.path.splitext(out_path)
    out_path_dimensionless_sizer = f"{base}_dimensionless_sizer{ext}"
    parent_dim_sizer = os.path.dirname(out_path_dimensionless_sizer)
    if parent_dim_sizer:
        os.makedirs(parent_dim_sizer, exist_ok=True)
    out_df_dimensionless_sizer.to_csv(out_path_dimensionless_sizer, index=False)

    # ==========================================================
    # DIMENSIONLESS ANALYSIS — ADDER  (U0 = median(x_d - x_b), T0 = median(T))
    # ==========================================================
    all_rows_dimensionless_adder: List[Dict[str, object]] = []
    for path, ds_name in zip(paths, names):
        df = load_lineage_dataset(path)
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")

        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=list(required_cols)).copy()

        added_size = df["l1.0D"] - df["l0.0D"]
        added_size_clean = added_size[added_size > 0]
        #U0_adder = added_size_clean.median()
        
        xd_clean = df["l1.0D"][df["l1.0D"] > 0]
        U0_adder = float(xd_clean.median())

        T0 = df["D"].median()

        df_norm_adder = df.copy()
        df_norm_adder["l0.0D"] = df_norm_adder["l0.0D"] / U0_adder
        df_norm_adder["l1.0D"] = df_norm_adder["l1.0D"] / U0_adder
        df_norm_adder["D"] = df_norm_adder["D"] / T0

        if per_dataset:
            rows = fit_dataset(
                df=df_norm_adder,
                grid_size=grid_size,
                tau_min_factor=tau_min_factor,
                tau_max_factor=tau_max_factor,
                bootstrap=bootstrap,
                rng=rng,
            )
            for r in rows:
                r["dataset"] = ds_name
                r["U0"] = U0_adder
                r["T0"] = T0
                r["units"] = "dimensionless_adder"
                all_rows_dimensionless_adder.append(r)
        else:
            for lineage_id, df_lin in df_norm_adder.groupby("Id", sort=True):
                if len(df_lin) < 3:
                    for hyp in ("sizer", "adder"):
                        all_rows_dimensionless_adder.append({
                            "dataset": ds_name,
                            "lineage_id": int(lineage_id),
                            "hypothesis": hyp,
                            "n_cycles": int(len(df_lin)),
                            "n_transitions": max(int(len(df_lin) - 1), 0),
                            "mu_hat": np.nan,
                            "tau_hat": np.nan,
                            "sigma_hat": np.nan,
                            "tau_ci_low": np.nan,
                            "tau_ci_high": np.nan,
                            "mu_ci_low": np.nan,
                            "mu_ci_high": np.nan,
                            "sigma_ci_low": np.nan,
                            "sigma_ci_high": np.nan,
                            "ll_max": np.nan,
                            "bounds_method": "insufficient_data",
                            "U0": U0_adder, "T0": T0, "units": "dimensionless_adder",
                        })
                    continue

                rows = fit_lineage(
                    df_lin=df_lin,
                    grid_size=grid_size,
                    tau_min_factor=tau_min_factor,
                    tau_max_factor=tau_max_factor,
                    bootstrap=bootstrap,
                    rng=rng,
                )
                for r in rows:
                    r["dataset"] = ds_name
                    r["U0"] = U0_adder
                    r["T0"] = T0
                    r["units"] = "dimensionless_adder"
                    all_rows_dimensionless_adder.append(r)

    out_df_dimensionless_adder = pd.DataFrame(all_rows_dimensionless_adder)
    cols_dim_adder = [c for c in dimensionless_cols if c in out_df_dimensionless_adder.columns] + \
                     [c for c in boot_cols if c in out_df_dimensionless_adder.columns]
    rest_dim_adder = [c for c in out_df_dimensionless_adder.columns if c not in set(cols_dim_adder)]
    out_df_dimensionless_adder = out_df_dimensionless_adder[cols_dim_adder + rest_dim_adder]

    out_path_dimensionless_adder = f"{base}_dimensionless_adder{ext}"
    parent_dim_adder = os.path.dirname(out_path_dimensionless_adder)
    if parent_dim_adder:
        os.makedirs(parent_dim_adder, exist_ok=True)
    out_df_dimensionless_adder.to_csv(out_path_dimensionless_adder, index=False)

def process_files_PerLineage(paths: List[str],
                  names: List[str],
                  out_path: str,
                  grid_size: int,
                  tau_min_factor: float,
                  tau_max_factor: float,
                  bootstrap: int,
                  seed: int) -> None:
    """Main processing loop across datasets."""

    if len(paths) != len(names):
        raise ValueError("--paths and --names must have the same length")

    rng = np.random.default_rng(seed)

    required_cols = {"time", "Id", "l0.0D", "l1.0D", "D"}
    all_rows: List[Dict[str, object]] = []

    for path, ds_name in zip(paths, names):
        df = load_lineage_dataset(path)
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")

        # Coerce numerics
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=list(required_cols)).copy()

        for lineage_id, df_lin in df.groupby("Id", sort=True):
            if len(df_lin) < 3:
                # Write placeholder rows for both hypotheses
                for hyp in ("sizer", "adder"):
                    all_rows.append({
                        "dataset": ds_name,
                        "lineage_id": int(lineage_id),
                        "hypothesis": hyp,
                        "n_cycles": int(len(df_lin)),
                        "n_transitions": max(int(len(df_lin) - 1), 0),
                        "mu_hat": np.nan,
                        "tau_hat": np.nan,
                        "sigma_hat": np.nan,
                        "tau_ci_low": np.nan,
                        "tau_ci_high": np.nan,
                        "mu_ci_low": np.nan,
                        "mu_ci_high": np.nan,
                        "sigma_ci_low": np.nan,
                        "sigma_ci_high": np.nan,
                        "ll_max": np.nan,
                        "bounds_method": "insufficient_data",
                    })
                continue

            rows = fit_lineage(
                df_lin=df_lin,
                grid_size=grid_size,
                tau_min_factor=tau_min_factor,
                tau_max_factor=tau_max_factor,
                bootstrap=bootstrap,
                rng=rng,
            )

            for r in rows:
                r["dataset"] = ds_name
                all_rows.append(r)

    out_df = pd.DataFrame(all_rows)

    # Column order
    
    base_cols = [
        "dataset", "lineage_id", "hypothesis", "n_cycles", "n_transitions",
    
        # OU(theta_u)
        "mu_hat", "tau_hat", "sigma_hat",
        "tau_ci_low", "tau_ci_high",
        "mu_ci_low", "mu_ci_high",
        "sigma_ci_low", "sigma_ci_high",
        "ll_max", "bounds_method",
    
        # Gamma(alpha)
        "gamma_shape_hat", "gamma_scale_hat",
        "gamma_shape_ci_low", "gamma_shape_ci_high",
        "gamma_scale_ci_low", "gamma_scale_ci_high",
        "n_alpha_samples", "gamma_method", "gamma_ci_method",
    ]
    
    boot_cols = [
        # OU bootstrap (already supported if you used it)
        "mu_boot_low", "mu_boot_high",
        "tau_boot_low", "tau_boot_high",
        "sigma_boot_low", "sigma_boot_high",
    
        # Gamma bootstrap (we piggyback on --bootstrap)
        "gamma_shape_boot_low", "gamma_shape_boot_high",
        "gamma_scale_boot_low", "gamma_scale_boot_high",
    ]


    cols = [c for c in base_cols if c in out_df.columns] + [c for c in boot_cols if c in out_df.columns]
    rest = [c for c in out_df.columns if c not in set(cols)]
    out_df = out_df[cols + rest]

    


    parent = os.path.dirname(out_path)
    if parent:  # parent is '' if out_path is just a filename like 'results.csv'
        os.makedirs(parent, exist_ok=True)


    out_df.to_csv(out_path, index=False)

    # =========================================================================
    # DIMENSIONLESS ANALYSIS - SIZER
    # =========================================================================
    # Run the same analysis with normalized data (each dataset normalized by
    # its median x_d and T values) - SIZER normalization: U0 = median(x_d)
    
    all_rows_dimensionless_sizer: List[Dict[str, object]] = []
    
    for path, ds_name in zip(paths, names):
        df = load_lineage_dataset(path)
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")
        
        # Coerce numerics
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        
        df = df.dropna(subset=list(required_cols)).copy()
        
        # Calculate normalization constants for this dataset - SIZER
        U0_sizer = df["l1.0D"].median()  # Representative size scale (division size)
        T0 = df["D"].median()             # Representative time scale
        
        # Create normalized dataframe
        df_norm_sizer = df.copy()
        df_norm_sizer["l0.0D"] = df_norm_sizer["l0.0D"] / U0_sizer
        df_norm_sizer["l1.0D"] = df_norm_sizer["l1.0D"] / U0_sizer
        df_norm_sizer["D"] = df_norm_sizer["D"] / T0
        
        for lineage_id, df_lin in df_norm_sizer.groupby("Id", sort=True):
            if len(df_lin) < 3:
                # Write placeholder rows for both hypotheses
                for hyp in ("sizer", "adder"):
                    all_rows_dimensionless_sizer.append({
                        "dataset": ds_name,
                        "lineage_id": int(lineage_id),
                        "hypothesis": hyp,
                        "n_cycles": int(len(df_lin)),
                        "n_transitions": max(int(len(df_lin) - 1), 0),
                        "mu_hat": np.nan,
                        "tau_hat": np.nan,
                        "sigma_hat": np.nan,
                        "tau_ci_low": np.nan,
                        "tau_ci_high": np.nan,
                        "mu_ci_low": np.nan,
                        "mu_ci_high": np.nan,
                        "sigma_ci_low": np.nan,
                        "sigma_ci_high": np.nan,
                        "ll_max": np.nan,
                        "bounds_method": "insufficient_data",
                        "U0": U0_sizer,
                        "T0": T0,
                        "units": "dimensionless_sizer",
                    })
                continue
            
            rows = fit_lineage(
                df_lin=df_lin,
                grid_size=grid_size,
                tau_min_factor=tau_min_factor,
                tau_max_factor=tau_max_factor,
                bootstrap=bootstrap,
                rng=rng,
            )
            
            for r in rows:
                r["dataset"] = ds_name
                r["U0"] = U0_sizer
                r["T0"] = T0
                r["units"] = "dimensionless_sizer"
                all_rows_dimensionless_sizer.append(r)
    
    out_df_dimensionless_sizer = pd.DataFrame(all_rows_dimensionless_sizer)
    
    # Column order for dimensionless sizer output
    dimensionless_cols = base_cols + ["U0", "T0", "units"]
    cols_dim_sizer = [c for c in dimensionless_cols if c in out_df_dimensionless_sizer.columns] + \
                     [c for c in boot_cols if c in out_df_dimensionless_sizer.columns]
    rest_dim_sizer = [c for c in out_df_dimensionless_sizer.columns if c not in set(cols_dim_sizer)]
    out_df_dimensionless_sizer = out_df_dimensionless_sizer[cols_dim_sizer + rest_dim_sizer]
    
    # Save dimensionless sizer results to separate CSV
    base, ext = os.path.splitext(out_path)
    out_path_dimensionless_sizer = f"{base}_dimensionless_sizer{ext}"
    
    parent_dim_sizer = os.path.dirname(out_path_dimensionless_sizer)
    if parent_dim_sizer:
        os.makedirs(parent_dim_sizer, exist_ok=True)
    
    out_df_dimensionless_sizer.to_csv(out_path_dimensionless_sizer, index=False)

    # =========================================================================
    # DIMENSIONLESS ANALYSIS - ADDER
    # =========================================================================
    # Run the same analysis with normalized data (each dataset normalized by
    # median of added size per cycle) - ADDER normalization: U0 = median(x_d - x_b)
    
    all_rows_dimensionless_adder: List[Dict[str, object]] = []
    
    for path, ds_name in zip(paths, names):
        df = load_lineage_dataset(path)
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")
        
        # Coerce numerics
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        
        df = df.dropna(subset=list(required_cols)).copy()
        
        # Calculate normalization constants for this dataset - ADDER
        added_size = df["l1.0D"] - df["l0.0D"]  # x_d - x_b
        added_size_clean = added_size[added_size > 0]  # Remove non-positive values
        U0_adder = added_size_clean.median()  # Median of (x_d - x_b)
        T0 = df["D"].median()                  # Representative time scale
        
        # Create normalized dataframe
        df_norm_adder = df.copy()
        df_norm_adder["l0.0D"] = df_norm_adder["l0.0D"] / U0_adder
        df_norm_adder["l1.0D"] = df_norm_adder["l1.0D"] / U0_adder
        df_norm_adder["D"] = df_norm_adder["D"] / T0
        
        for lineage_id, df_lin in df_norm_adder.groupby("Id", sort=True):
            if len(df_lin) < 3:
                # Write placeholder rows for both hypotheses
                for hyp in ("sizer", "adder"):
                    all_rows_dimensionless_adder.append({
                        "dataset": ds_name,
                        "lineage_id": int(lineage_id),
                        "hypothesis": hyp,
                        "n_cycles": int(len(df_lin)),
                        "n_transitions": max(int(len(df_lin) - 1), 0),
                        "mu_hat": np.nan,
                        "tau_hat": np.nan,
                        "sigma_hat": np.nan,
                        "tau_ci_low": np.nan,
                        "tau_ci_high": np.nan,
                        "mu_ci_low": np.nan,
                        "mu_ci_high": np.nan,
                        "sigma_ci_low": np.nan,
                        "sigma_ci_high": np.nan,
                        "ll_max": np.nan,
                        "bounds_method": "insufficient_data",
                        "U0": U0_adder,
                        "T0": T0,
                        "units": "dimensionless_adder",
                    })
                continue
            
            rows = fit_lineage(
                df_lin=df_lin,
                grid_size=grid_size,
                tau_min_factor=tau_min_factor,
                tau_max_factor=tau_max_factor,
                bootstrap=bootstrap,
                rng=rng,
            )
            
            for r in rows:
                r["dataset"] = ds_name
                r["U0"] = U0_adder
                r["T0"] = T0
                r["units"] = "dimensionless_adder"
                all_rows_dimensionless_adder.append(r)
    
    out_df_dimensionless_adder = pd.DataFrame(all_rows_dimensionless_adder)
    
    # Column order for dimensionless adder output
    cols_dim_adder = [c for c in dimensionless_cols if c in out_df_dimensionless_adder.columns] + \
                     [c for c in boot_cols if c in out_df_dimensionless_adder.columns]
    rest_dim_adder = [c for c in out_df_dimensionless_adder.columns if c not in set(cols_dim_adder)]
    out_df_dimensionless_adder = out_df_dimensionless_adder[cols_dim_adder + rest_dim_adder]
    
    # Save dimensionless adder results to separate CSV
    out_path_dimensionless_adder = f"{base}_dimensionless_adder{ext}"
    
    parent_dim_adder = os.path.dirname(out_path_dimensionless_adder)
    if parent_dim_adder:
        os.makedirs(parent_dim_adder, exist_ok=True)
    
    out_df_dimensionless_adder.to_csv(out_path_dimensionless_adder, index=False)


def visualize_results_from_output_csv(
    out_csv_path: str,
    save_dir: str = "results_plots",
    datasets: list[str] | None = None,
    show: bool = False,
    log_tau: bool = True,
    quantiles: tuple[float, float] = (0.05, 0.95),
    max_lineages_for_scatter: int = 400,
    units_type: str = "physical",
    bin_scale_size: float = 1.0,
    bin_scale_time: float = 1.0,
) -> None:
    """
    Load the output CSV produced by this script (ap.out) and create graphical summaries per dataset.

    Produces (per dataset) a multi-panel figure:
      - OU: mu_hat, tau_hat, sigma_hat distributions split by hypothesis
      - OU: CI widths for tau and sigma (optional quick uncertainty view)
      - Gamma: gamma_shape_hat and gamma_scale_hat distributions (deduplicated across hypotheses)
      - Optional: quick scatter mu_hat vs tau_hat (subsampled if many points)

    Parameters
    ----------
    out_csv_path : str
        Path to the output CSV generated by process_files().
    save_dir : str
        Folder where PNG figures will be saved.
    datasets : list[str] or None
        If provided, only plot those dataset names.
    show : bool
        If True, calls plt.show() after saving each dataset plot.
    log_tau : bool
        If True, plot tau on log scale and use log10(tau) histogram.
    quantiles : (float, float)
        Quantiles used to print summary intervals (e.g. 0.05,0.95).
    max_lineages_for_scatter : int
        Subsample points for scatter plots to avoid massive overplotting.
    units_type : str
        Either "physical" (default), "dimensionless_sizer", or "dimensionless_adder". Controls axis labels.

    Notes
    -----
    - The output CSV has one row per (dataset, lineage_id, hypothesis).
    - Gamma estimates are duplicated across hypotheses (same lineage), so we deduplicate by
      taking one hypothesis per (dataset, lineage_id).
    """

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)

    df = pd.read_csv(out_csv_path)

    # Basic sanity
    required = {"dataset", "lineage_id", "hypothesis", "mu_hat", "tau_hat", "sigma_hat"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Output CSV missing required columns: {sorted(missing)}")

    # Filter datasets if requested
    if datasets is not None:
        df = df[df["dataset"].astype(str).isin(datasets)].copy()

    # Ensure numeric
    num_cols = [
        "mu_hat", "tau_hat", "sigma_hat",
        "tau_ci_low", "tau_ci_high",
        "sigma_ci_low", "sigma_ci_high",
        "gamma_shape_hat", "gamma_scale_hat",
        "gamma_shape_ci_low", "gamma_shape_ci_high",
        "gamma_scale_ci_low", "gamma_scale_ci_high",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Helper: robust quantile summary
    def qsummary(x: np.ndarray, qlo: float, qhi: float) -> tuple[float, float, float]:
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return (np.nan, np.nan, np.nan)
        return (float(np.median(x)), float(np.quantile(x, qlo)), float(np.quantile(x, qhi)))

    # Group by dataset
    for ds_name, ds in df.groupby("dataset", sort=True):
        # Skip empty
        if len(ds) == 0:
            continue

        # Split hypotheses
        ds_sizer = ds[ds["hypothesis"].astype(str).str.lower() == "sizer"].copy()
        ds_adder = ds[ds["hypothesis"].astype(str).str.lower() == "adder"].copy()

        # Deduplicate gamma per lineage: take first row per lineage (any hypothesis)
        # (Because gamma estimates should be identical for the same lineage in both hypotheses)
        gamma_cols = ["gamma_shape_hat", "gamma_scale_hat"]
        gamma_available = all(c in ds.columns for c in gamma_cols)
        if gamma_available:
            ds_gamma = ds.sort_values(["lineage_id", "hypothesis"]).drop_duplicates(
                subset=["lineage_id"], keep="first"
            )
        else:
            ds_gamma = None

        # Prepare figure
        fig = plt.figure(figsize=(14, 10))
        
        # Set figure title based on units_type
        if units_type == "dimensionless_sizer":
            fig.suptitle(f"Estimation Summary — Dataset: {ds_name} (sizer-normalized)", fontsize=14)
        elif units_type == "dimensionless_adder":
            fig.suptitle(f"Estimation Summary — Dataset: {ds_name} (adder-normalized)", fontsize=14)
        else:  # physical
            fig.suptitle(f"Estimation Summary — Dataset: {ds_name}", fontsize=14)

        # Layout: 3 rows x 3 cols
        # Row1: mu, tau, sigma hist (by hyp)
        ax_mu = fig.add_subplot(3, 3, 1)
        ax_tau = fig.add_subplot(3, 3, 2)
        ax_sig = fig.add_subplot(3, 3, 3)

        # Row2: tau CI width, sigma CI width, scatter mu vs tau
        ax_tau_ci = fig.add_subplot(3, 3, 4)
        ax_sig_ci = fig.add_subplot(3, 3, 5)
        ax_scatter = fig.add_subplot(3, 3, 6)

        # Row3: gamma shape, gamma scale, notes box
        ax_gshape = fig.add_subplot(3, 3, 7)
        ax_gscale = fig.add_subplot(3, 3, 8)
        ax_note = fig.add_subplot(3, 3, 9)
        ax_note.axis("off")

        # ---------- Hist helpers ----------
        def plot_two_hists(ax, x1, x2, label1="sizer", label2="adder", title="", log=False, bin_scale_factor=1.0):
            x1 = np.asarray(x1, dtype=float)
            x2 = np.asarray(x2, dtype=float)
            x1 = x1[np.isfinite(x1)]
            x2 = x2[np.isfinite(x2)]

            # Scale the number of bins
            n_bins = max(1, int(30 / bin_scale_factor))
            
            if log:
                x1p = np.log10(x1[x1 > 0])
                x2p = np.log10(x2[x2 > 0])
                ax.hist(x1p, bins=n_bins, alpha=0.55, label=label1, density=True)
                ax.hist(x2p, bins=n_bins, alpha=0.55, label=label2, density=True)
                ax.set_xlabel("log10(value)")
            else:
                ax.hist(x1, bins=n_bins, alpha=0.55, label=label1, density=True)
                ax.hist(x2, bins=n_bins, alpha=0.55, label=label2, density=True)

            ax.set_title(title)
            ax.legend(frameon=False)

        # ---------- OU distributions ----------
        plot_two_hists(
            ax_mu,
            ds_sizer["mu_hat"].to_numpy(),
            ds_adder["mu_hat"].to_numpy(),
            title=r"OU $\hat{\mu}_u$ (by hypothesis)",
            log=False,
            bin_scale_factor=bin_scale_size,
        )

        plot_two_hists(
            ax_tau,
            ds_sizer["tau_hat"].to_numpy(),
            ds_adder["tau_hat"].to_numpy(),
            title=r"OU $\hat{\tau}_u$ (by hypothesis)",
            log=log_tau,
            bin_scale_factor=bin_scale_time,
        )

        plot_two_hists(
            ax_sig,
            ds_sizer["sigma_hat"].to_numpy(),
            ds_adder["sigma_hat"].to_numpy(),
            title=r"OU $\hat{\sigma}_u$ (by hypothesis)",
            log=False,
            bin_scale_factor=bin_scale_size,
        )

        # ---------- CI width plots ----------
        def ci_width(ds_sub, low_col, high_col):
            if low_col not in ds_sub.columns or high_col not in ds_sub.columns:
                return np.array([])
            lo = ds_sub[low_col].to_numpy(dtype=float)
            hi = ds_sub[high_col].to_numpy(dtype=float)
            w = hi - lo
            w = w[np.isfinite(w)]
            return w

        tau_w_sizer = ci_width(ds_sizer, "tau_ci_low", "tau_ci_high")
        tau_w_adder = ci_width(ds_adder, "tau_ci_low", "tau_ci_high")
        sig_w_sizer = ci_width(ds_sizer, "sigma_ci_low", "sigma_ci_high")
        sig_w_adder = ci_width(ds_adder, "sigma_ci_low", "sigma_ci_high")

        if len(tau_w_sizer) or len(tau_w_adder):
            plot_two_hists(
                ax_tau_ci,
                tau_w_sizer,
                tau_w_adder,
                title=r"CI width: $\tau_u$ (high-low)",
                log=False,
                bin_scale_factor=bin_scale_time,
            )
        else:
            ax_tau_ci.text(0.5, 0.5, "No tau CI columns in CSV", ha="center", va="center")
            ax_tau_ci.set_axis_off()

        if len(sig_w_sizer) or len(sig_w_adder):
            plot_two_hists(
                ax_sig_ci,
                sig_w_sizer,
                sig_w_adder,
                title=r"CI width: $\sigma_u$ (high-low)",
                log=False,
                bin_scale_factor=bin_scale_size,
            )
        else:
            ax_sig_ci.text(0.5, 0.5, "No sigma CI columns in CSV", ha="center", va="center")
            ax_sig_ci.set_axis_off()

        # ---------- Scatter: mu vs tau ----------
        # Subsample for readability
        def subsample(df_sub):
            if len(df_sub) <= max_lineages_for_scatter:
                return df_sub
            return df_sub.sample(n=max_lineages_for_scatter, random_state=0)

        ss_sizer = subsample(ds_sizer)
        ss_adder = subsample(ds_adder)

        x1 = ss_sizer["mu_hat"].to_numpy()
        y1 = ss_sizer["tau_hat"].to_numpy()
        x2 = ss_adder["mu_hat"].to_numpy()
        y2 = ss_adder["tau_hat"].to_numpy()

        ax_scatter.scatter(x1, y1, s=14, alpha=0.6, label="sizer", edgecolors="none")
        ax_scatter.scatter(x2, y2, s=14, alpha=0.6, label="adder", edgecolors="none")
        
        # Set axis labels based on units_type
        if units_type == "dimensionless_sizer":
            ax_scatter.set_xlabel(r"$\hat{\mu}_u$ (sizer-normalized)")
            ax_scatter.set_ylabel(r"$\hat{\tau}_u$ (sizer-normalized)")
        elif units_type == "dimensionless_adder":
            ax_scatter.set_xlabel(r"$\hat{\mu}_u$ (adder-normalized)")
            ax_scatter.set_ylabel(r"$\hat{\tau}_u$ (adder-normalized)")
        else:  # physical
            ax_scatter.set_xlabel(r"$\hat{\mu}_u$ ($\mu$m)")
            ax_scatter.set_ylabel(r"$\hat{\tau}_u$ (min)")
        
        if log_tau:
            ax_scatter.set_yscale("log")
        ax_scatter.set_title(r"Scatter: $(\hat{\mu}_u,\hat{\tau}_u)$")
        ax_scatter.legend(frameon=False)

        # ---------- Gamma distributions ----------
        if ds_gamma is not None and len(ds_gamma) > 0:
            gshape = ds_gamma["gamma_shape_hat"].to_numpy(dtype=float)
            gscale = ds_gamma["gamma_scale_hat"].to_numpy(dtype=float)

            gshape = gshape[np.isfinite(gshape)]
            gscale = gscale[np.isfinite(gscale)]

            # Scale the number of bins for gamma histograms (use bin_scale_size)
            n_bins_gamma = max(1, int(30 / bin_scale_size))
            
            ax_gshape.hist(gshape, bins=n_bins_gamma, density=True, alpha=0.75, color="#6A5ACD")
            ax_gshape.set_title(r"Gamma $\hat{\gamma}_{shape}$ (deduped)")
            ax_gshape.set_xlabel("shape")

            ax_gscale.hist(gscale, bins=n_bins_gamma, density=True, alpha=0.75, color="#2E8B57")
            ax_gscale.set_title(r"Gamma $\hat{\gamma}_{scale}$ (deduped)")
            ax_gscale.set_xlabel("scale")
        else:
            ax_gshape.text(0.5, 0.5, "No gamma columns found", ha="center", va="center")
            ax_gscale.text(0.5, 0.5, "No gamma columns found", ha="center", va="center")
            ax_gshape.set_axis_off()
            ax_gscale.set_axis_off()

        # ---------- Notes panel: show numeric summaries ----------
        qlo, qhi = quantiles

        # OU summaries per hypothesis
        mu_s = qsummary(ds_sizer["mu_hat"].to_numpy(), qlo, qhi)
        mu_a = qsummary(ds_adder["mu_hat"].to_numpy(), qlo, qhi)
        tau_s = qsummary(ds_sizer["tau_hat"].to_numpy(), qlo, qhi)
        tau_a = qsummary(ds_adder["tau_hat"].to_numpy(), qlo, qhi)
        sig_s = qsummary(ds_sizer["sigma_hat"].to_numpy(), qlo, qhi)
        sig_a = qsummary(ds_adder["sigma_hat"].to_numpy(), qlo, qhi)

        lines = []
        lines.append("OU summaries (median [qlo, qhi]):")
        lines.append(f"  sizer: mu={mu_s[0]:.4g} [{mu_s[1]:.4g},{mu_s[2]:.4g}]  "
                     f"tau={tau_s[0]:.4g} [{tau_s[1]:.4g},{tau_s[2]:.4g}]  "
                     f"sigma={sig_s[0]:.4g} [{sig_s[1]:.4g},{sig_s[2]:.4g}]")
        lines.append(f"  adder: mu={mu_a[0]:.4g} [{mu_a[1]:.4g},{mu_a[2]:.4g}]  "
                     f"tau={tau_a[0]:.4g} [{tau_a[1]:.4g},{tau_a[2]:.4g}]  "
                     f"sigma={sig_a[0]:.4g} [{sig_a[1]:.4g},{sig_a[2]:.4g}]")

        # Gamma summary (deduped)
        if ds_gamma is not None and len(ds_gamma) > 0 and "gamma_shape_hat" in ds_gamma.columns:
            gshape = ds_gamma["gamma_shape_hat"].to_numpy(dtype=float)
            gscale = ds_gamma["gamma_scale_hat"].to_numpy(dtype=float)
            gshape = gshape[np.isfinite(gshape)]
            gscale = gscale[np.isfinite(gscale)]
            gs = qsummary(gshape, qlo, qhi)
            gc = qsummary(gscale, qlo, qhi)
            lines.append("")
            lines.append("Gamma(alpha) summaries (median [qlo,qhi]):")
            lines.append(f"  shape={gs[0]:.4g} [{gs[1]:.4g},{gs[2]:.4g}]")
            lines.append(f"  scale={gc[0]:.4g} [{gc[1]:.4g},{gc[2]:.4g}]")

        # Write notes
        ax_note.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace")

        fig.tight_layout(rect=[0, 0.02, 1, 0.95])

        # Save
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(ds_name))
        out_file = os.path.join(save_dir, f"{safe_name}_summary.png")
        fig.savefig(out_file, dpi=160)
        plt.close(fig)

        if show:
            # If user wants interactive display, re-open by loading file or keep fig open earlier.
            # Simpler: print path and let user open, or comment out plt.close above.
            print(f"Saved plot: {out_file}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Estimate OU theta_u per lineage under sizer/adder hypotheses.")
    
    
    ap.add_argument(
        "--paths",
        nargs="+",
        default=["/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Sassi/Sassi_poor_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Sassi/Sassi_rich_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Salman_PNAS_2018/Salman_lambda_LB_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Salman_PNAS_2018/Salman_MG1655_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Tanouchi/Tanouchi 25/Tanouchi_ts_25.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Tanouchi/Tanouchi 27/Tanouchi_ts_27.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Tanouchi/Tanouchi 37/Tanouchi_ts_37.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_tau_200_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_tau_40_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_tau_2_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_tau_200_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_tau_40_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_tau_2_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_100_generations100_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_100_generations100_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_20_generations100_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_20_generations100_lineages.pt"],
        help="Paths to input .csv or pickled .pt/.pkl files (default: %(default)s)"
    )
    
    ap.add_argument(
        "--names",
        nargs="+",
        default=["Sassi poor", "Sassi rich", "Salman lambda LB", "Salman MG1655", "Tanouchi 25", "Tanouchi 27", "Tanouchi 37", "s_adder_t200", "s_adder_t40", "s_adder_t2", "s_sizer_t200", "s_sizer_t40", "s_sizer_t2", "s_adder_100gen_mixed", "s_sizer_100gen_mixed", "s_adder_20gen_mixed", "s_sizer_20gen_mixed"],
        help="Dataset names aligned with --paths (default: %(default)s)"
    )
    
    ap.add_argument(
        "--out",
        default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates.csv",
        help="Output CSV path (default: %(default)s)"
    )

    
    ap.add_argument("--grid", type=int, default=2500, help="Number of tau grid points (log-spaced)")
    ap.add_argument("--tau-min-factor", type=float, default=0.01, help="tau_min = factor * min(dt)")
    ap.add_argument("--tau-max-factor", type=float, default=30.0, help="tau_max = factor * max(dt)")
    ap.add_argument("--bootstrap", type=int, default=0, help="Bootstrap replicates per lineage (0 disables)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for bootstrap")
    ap.add_argument(
        "--bin-scale-size",
        type=float,
        default=2.0,
        help="Scale factor for size dimension bins (0.5=coarser, 2.0=finer). Default: 1.0"
    )
    ap.add_argument(
        "--bin-scale-time",
        type=float,
        default=8.0,
        help="Scale factor for time dimension bins (0.5=coarser, 2.0=finer). Default: 1.0"
    )
    
    ap.add_argument(
    "--perDataset",
    action="store_true", default=True,
    help="If set, output a single estimate per dataset (one row per hypothesis)."
)
    
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    process_files(
        paths=args.paths,
        names=args.names,
        out_path=args.out,
        grid_size=args.grid,
        tau_min_factor=args.tau_min_factor,
        tau_max_factor=args.tau_max_factor,
        bootstrap=args.bootstrap,
        per_dataset=args.perDataset,
        seed=args.seed,
    )
    
    save_dir = "/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/results_plots"
    
    # 1. Physical units visualizations
    visualize_results_from_output_csv(
        args.out, 
        save_dir=os.path.join(save_dir, 'param_est'), 
        show=False, 
        units_type="physical",
        bin_scale_size=args.bin_scale_size,
        bin_scale_time=args.bin_scale_time,
    )
    
    visualize_xd_T_distributions_from_paths(
        paths=args.paths,
        names=args.names,
        save_dir=os.path.join(save_dir, 'xd_T_distributions'),
        bins_xd="fd", bins_T="fd",
        show=False,
        quantiles=(0.05, 0.95),
        dpi=160,
        bin_scale_size=args.bin_scale_size,
        bin_scale_time=args.bin_scale_time,
    )
    
    # 2. Dimensionless sizer visualizations
    base, ext = os.path.splitext(args.out)
    out_path_dimensionless_sizer = f"{base}_dimensionless_sizer{ext}"
    visualize_results_from_output_csv(
        out_path_dimensionless_sizer, 
        save_dir=os.path.join(save_dir, 'param_est_dimensionless_sizer'), 
        show=False, 
        units_type="dimensionless_sizer",
        bin_scale_size=args.bin_scale_size,
        bin_scale_time=args.bin_scale_time,
    )
    
    visualize_xd_T_distributions_from_paths_dimensionless(
        paths=args.paths,
        names=args.names,
        save_dir=os.path.join(save_dir, 'xd_T_distributions_dimensionless_sizer'),
        normalization_type="sizer",
        bins_xd="fd", bins_T="fd",
        show=False,
        quantiles=(0.05, 0.95),
        dpi=160,
        bin_scale_size=args.bin_scale_size,
        bin_scale_time=args.bin_scale_time,
    )
    
    # 3. Dimensionless adder visualizations
    out_path_dimensionless_adder = f"{base}_dimensionless_adder{ext}"
    visualize_results_from_output_csv(
        out_path_dimensionless_adder, 
        save_dir=os.path.join(save_dir, 'param_est_dimensionless_adder'), 
        show=False, 
        units_type="dimensionless_adder",
        bin_scale_size=args.bin_scale_size,
        bin_scale_time=args.bin_scale_time,
    )
    
    visualize_xd_T_distributions_from_paths_dimensionless(
        paths=args.paths,
        names=args.names,
        save_dir=os.path.join(save_dir, 'xd_T_distributions_dimensionless_adder'),
        normalization_type="adder",
        bins_xd="fd", bins_T="fd",
        show=False,
        quantiles=(0.05, 0.95),
        dpi=160,
        bin_scale_size=args.bin_scale_size,
        bin_scale_time=args.bin_scale_time,
    )



if __name__ == "__main__":
    main()
