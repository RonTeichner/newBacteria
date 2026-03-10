#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar  8 11:09:00 2026

@author: ron.teichner
"""

#!/usr/bin/env python3
"""
Symbolic regression with PySR:
Learn log(mean_T) = g(f, xb_norm, alpha, xb_prev_norm, T_prev)
using operators {+,-,*,/,exp,log,sqrt,abs} and moderate parsimony.

Usage:
  python run_pysr_log_meanT.py --csv fptd_cells_mu_dataset.csv --target y
  python run_pysr_log_meanT.py --csv fptd_cells_mu_dataset.csv --target y_log

Notes:
- PySR uses a Julia backend. Ensure Julia is installed and available in PATH.
- Consider running with fewer iterations first, then increasing.
"""

import argparse
import hashlib
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

# PySR
from pysr import PySRRegressor


# ---------------------------------------------------------------------------
# Canonical variable detection helpers
# ---------------------------------------------------------------------------

CANONICAL = {
    "alpha":            "alpha",
    "log_alpha":        "alpha",
    "xb_norm":          "xb_norm",
    "log_xb_norm":      "xb_norm",
    "T_prev":           "T_prev",
    "log_T_prev":       "T_prev",
    "xb_prev_norm":     "xb_prev_norm",
    "log_xb_prev_norm": "xb_prev_norm",
    "xd_prev_norm":     "xd_prev_norm",
    "log_xd_prev_norm": "xd_prev_norm",
    "f":                "f",
    "alpha_prev":       "alpha_prev",
    "log_alpha_prev":   "alpha_prev",
}

_RAW_LOG = {
    "alpha":        ("alpha",        "log_alpha"),
    "xb_norm":      ("xb_norm",      "log_xb_norm"),
    "T_prev":       ("T_prev",       "log_T_prev"),
    "xb_prev_norm": ("xb_prev_norm", "log_xb_prev_norm"),
    "xd_prev_norm": ("xd_prev_norm", "log_xd_prev_norm"),
    "alpha_prev":   ("alpha_prev",   "log_alpha_prev"),
    "f":            ("f",            "log_f"),
}


def _rename_equation(eq_str, feature_names):
    """Rename x0, x1, ... tokens in eq_str to feature_names."""
    sorted_keys = sorted([f"x{i}" for i in range(len(feature_names))], key=len, reverse=True)
    s = str(eq_str)
    for k in sorted_keys:
        idx = int(k[1:])
        s = s.replace(k, feature_names[idx])
    return s


def plot_two_variable_contours(equation_str, feature_names, X_df_or_array, outdir, target="y", title_str=None):
    """
    If the equation uses exactly two canonical variables, generate 4 contour figures
    (one per axis-form combination) each with a 2x3 subplot.

    Parameters
    ----------
    equation_str : str
        The equation string with feature names substituted (e.g. from _rename_equation).
    feature_names : list of str
        The feature names corresponding to x0, x1, ...
    X_df_or_array : np.ndarray or pd.DataFrame, shape (N, len(feature_names))
        The full feature matrix (used to determine grid ranges).
    outdir : str
        Output directory for saved figures.
    target : str
        Regression target used: 'y' for mode_T (linear), 'y_log' for log(mode_T).
    title_str : str or None
        If provided, used as the figure suptitle instead of equation_str.
        Useful for showing sympy-simplified forms.
    """
    if not equation_str or not equation_str.strip():
        return

    # Step 1: Detect canonical variables used in the equation
    sorted_feats = sorted(feature_names, key=len, reverse=True)
    found_canonical = set()
    for feat in sorted_feats:
        if feat in CANONICAL and re.search(r'\b' + re.escape(feat) + r'\b', equation_str):
            found_canonical.add(CANONICAL[feat])

    if len(found_canonical) != 2:
        return

    canonical_vars = sorted(found_canonical)
    var1, var2 = canonical_vars[0], canonical_vars[1]

    raw1, log1 = _RAW_LOG[var1]
    raw2, log2 = _RAW_LOG[var2]

    # Ensure output directory exists
    os.makedirs(outdir, exist_ok=True)

    # Get X as numpy array and build feature index
    if isinstance(X_df_or_array, pd.DataFrame):
        X_arr = X_df_or_array.values
    else:
        X_arr = np.asarray(X_df_or_array)

    feat_idx = {name: i for i, name in enumerate(feature_names)}

    def get_quantile_range(feat_name):
        idx = feat_idx[feat_name]
        col = X_arr[:, idx]
        return float(np.percentile(col, 5)), float(np.percentile(col, 95))

    def color_range(Z):
        return float(np.nanpercentile(Z, 5)), float(np.nanpercentile(Z, 95))

    grid_size = 200
    np_namespace = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt, "abs": np.abs}
    eq_hash = hashlib.md5(equation_str.encode()).hexdigest()[:8]

    # Step 3: Generate 4 figures — one per (var1_form, var2_form) combination
    for form1, axis1_name in [("raw", raw1), ("log", log1)]:
        for form2, axis2_name in [("raw", raw2), ("log", log2)]:
            mn1, mx1 = get_quantile_range(axis1_name)
            mn2, mx2 = get_quantile_range(axis2_name)
            g1 = np.linspace(mn1, mx1, grid_size)
            g2 = np.linspace(mn2, mx2, grid_size)
            # axis1 varies along columns (x-axis), axis2 along rows (y-axis)
            axis1_2d, axis2_2d = np.meshgrid(g1, g2)

            # Build namespace with both raw and log forms for each canonical variable
            namespace = {}
            if form1 == "raw":
                namespace[raw1] = axis1_2d
                namespace[log1] = np.log(np.maximum(axis1_2d, 1e-8))
            else:
                namespace[log1] = axis1_2d
                namespace[raw1] = np.exp(axis1_2d)

            if form2 == "raw":
                namespace[raw2] = axis2_2d
                namespace[log2] = np.log(np.maximum(axis2_2d, 1e-8))
            else:
                namespace[log2] = axis2_2d
                namespace[raw2] = np.exp(axis2_2d)

            # Evaluate equation on grid
            try:
                Z1 = eval(equation_str, {"__builtins__": {}}, {**namespace, **np_namespace})
                Z1 = np.asarray(Z1, dtype=float)
            except Exception as e:
                print(f"[contour] Could not evaluate equation for {axis1_name} vs {axis2_name}: {e}")
                continue

            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            display_title = title_str if title_str is not None else equation_str
            title_eq = display_title[:120] + ("..." if len(display_title) > 120 else "")
            fig.suptitle(f"Contour: {axis1_name} vs {axis2_name}\n{title_eq}", fontsize=9)

            # Subplot 1: equation output (in target space)
            ax = axes[0, 0]
            vmin_c, vmax_c = color_range(Z1)
            im = ax.pcolormesh(axis1_2d, axis2_2d, Z1, cmap="viridis", shading="auto", vmin=vmin_c, vmax=vmax_c)
            try:
                ax.contour(axis1_2d, axis2_2d, Z1, colors="k", alpha=0.3, linewidths=0.5)
            except Exception:
                pass
            fig.colorbar(im, ax=ax)
            ax.set_title("log(mode_T)" if target == "y_log" else "mode_T")
            ax.set_xlabel(axis1_name)
            ax.set_ylabel(axis2_name)

            # Subplots 2, 3, 4
            if found_canonical == {"alpha", "xb_norm"}:
                # T_grid depends on the target space
                if target == "y_log":
                    T_grid = np.exp(Z1)   # Z1 = log(T), so T = exp(Z1)
                else:
                    T_grid = Z1           # Z1 = T directly
                alpha_grid = namespace["alpha"]
                log_xb_norm_grid = namespace["log_xb_norm"]

                # Subplot 2: log(x_d)
                ax2 = axes[0, 1]
                log_xd = log_xb_norm_grid + alpha_grid * T_grid
                vmin_c, vmax_c = color_range(log_xd)
                im2 = ax2.pcolormesh(axis1_2d, axis2_2d, log_xd, cmap="viridis", shading="auto", vmin=vmin_c, vmax=vmax_c)
                try:
                    ax2.contour(axis1_2d, axis2_2d, log_xd, colors="k", alpha=0.3, linewidths=0.5)
                except Exception:
                    pass
                fig.colorbar(im2, ax=ax2)
                ax2.set_title("log(x_d)")
                ax2.set_xlabel(axis1_name)
                ax2.set_ylabel(axis2_name)

                # Subplot 3: log(x_d / x_b) = alpha * T
                ax3 = axes[1, 0]
                Z3 = alpha_grid * T_grid
                vmin_c, vmax_c = color_range(Z3)
                im3 = ax3.pcolormesh(axis1_2d, axis2_2d, Z3, cmap="viridis", shading="auto", vmin=vmin_c, vmax=vmax_c)
                try:
                    ax3.contour(axis1_2d, axis2_2d, Z3, colors="k", alpha=0.3, linewidths=0.5)
                except Exception:
                    pass
                fig.colorbar(im3, ax=ax3)
                ax3.set_title("log(x_d/x_b) = alpha*T")
                ax3.set_xlabel(axis1_name)
                ax3.set_ylabel(axis2_name)

                # Subplot 4: x_d - x_b
                ax4 = axes[1, 1]
                xb_grid = np.exp(log_xb_norm_grid)
                xd_grid = xb_grid * np.exp(alpha_grid * T_grid)
                Z4 = xd_grid - xb_grid
                vmin_c, vmax_c = color_range(Z4)
                im4 = ax4.pcolormesh(axis1_2d, axis2_2d, Z4, cmap="viridis", shading="auto", vmin=vmin_c, vmax=vmax_c)
                try:
                    ax4.contour(axis1_2d, axis2_2d, Z4, colors="k", alpha=0.3, linewidths=0.5)
                except Exception:
                    pass
                fig.colorbar(im4, ax=ax4)
                ax4.set_title("x_d - x_b")
                ax4.set_xlabel(axis1_name)
                ax4.set_ylabel(axis2_name)

                # Subplot 6: x_d = xb_norm * exp(alpha*T)
                ax6 = axes[1, 2]
                xb_norm_grid = namespace["xb_norm"]
                Z6 = xb_norm_grid * np.exp(alpha_grid * T_grid)
                vmin_c, vmax_c = color_range(Z6)
                im6 = ax6.pcolormesh(axis1_2d, axis2_2d, Z6, cmap="viridis", shading="auto", vmin=vmin_c, vmax=vmax_c)
                try:
                    ax6.contour(axis1_2d, axis2_2d, Z6, colors="k", alpha=0.3, linewidths=0.5)
                except Exception:
                    pass
                fig.colorbar(im6, ax=ax6)
                ax6.set_title("x_d = xb_norm * exp(alpha*T)")
                ax6.set_xlabel(axis1_name)
                ax6.set_ylabel(axis2_name)
            else:
                for ax_na in [axes[0, 1], axes[1, 0], axes[1, 1], axes[1, 2]]:
                    ax_na.set_facecolor("gray")
                    ax_na.text(0.5, 0.5, "N/A", transform=ax_na.transAxes,
                               ha="center", va="center", fontsize=20)
                    ax_na.axis("off")

            # Subplot 5: cross-space conversion — always shown
            ax5 = axes[0, 2]
            if target == "y_log":
                Z5 = np.exp(Z1)
                title5 = "T = exp(log(mode_T))"
            else:
                Z5 = np.log(np.maximum(Z1, 1e-12))
                title5 = "log(T) = log(mode_T)"
            vmin_c, vmax_c = color_range(Z5)
            im5 = ax5.pcolormesh(axis1_2d, axis2_2d, Z5, cmap="viridis", shading="auto", vmin=vmin_c, vmax=vmax_c)
            try:
                ax5.contour(axis1_2d, axis2_2d, Z5, colors="k", alpha=0.3, linewidths=0.5)
            except Exception:
                pass
            fig.colorbar(im5, ax=ax5)
            ax5.set_title(title5)
            ax5.set_xlabel(axis1_name)
            ax5.set_ylabel(axis2_name)

            plt.tight_layout()
            fname = f"contour_{eq_hash}_{axis1_name}_vs_{axis2_name}.png"
            fpath = os.path.join(outdir, fname)
            fig.savefig(fpath, dpi=150)
            plt.close(fig)
            print(f"[contour] Saved -> {fpath}")


def plot_two_variable_scatter(equation_str, feature_names, X_df_or_array, outdir, target="y", title_str=None):
    """
    If the equation uses exactly two canonical variables, generate 4 scatter figures
    (one per axis-form combination), each with a 2×3 subplot layout.  Each point
    corresponds to an actual data row; colour encodes the quantity shown in the subplot title.

    Parameters
    ----------
    equation_str : str
        The equation string with feature names substituted (e.g. from _rename_equation).
    feature_names : list of str
        The feature names corresponding to x0, x1, ...
    X_df_or_array : np.ndarray or pd.DataFrame, shape (N, len(feature_names))
        The full feature matrix (actual data points used for evaluation).
    outdir : str
        Output directory for saved figures.
    target : str
        Regression target used: 'y' for mode_T (linear), 'y_log' for log(mode_T).
    title_str : str or None
        If provided, used as the figure suptitle instead of equation_str.
        Useful for showing sympy-simplified forms.
    """
    if not equation_str or not equation_str.strip():
        return

    # Step 1: Detect canonical variables used in the equation
    sorted_feats = sorted(feature_names, key=len, reverse=True)
    found_canonical = set()
    for feat in sorted_feats:
        if feat in CANONICAL and re.search(r'\b' + re.escape(feat) + r'\b', equation_str):
            found_canonical.add(CANONICAL[feat])

    if len(found_canonical) != 2:
        return

    canonical_vars = sorted(found_canonical)
    var1, var2 = canonical_vars[0], canonical_vars[1]

    raw1, log1 = _RAW_LOG[var1]
    raw2, log2 = _RAW_LOG[var2]

    # Ensure output directory exists
    os.makedirs(outdir, exist_ok=True)

    # Get X as numpy array and build feature index
    if isinstance(X_df_or_array, pd.DataFrame):
        X_arr = X_df_or_array.values
    else:
        X_arr = np.asarray(X_df_or_array)

    feat_idx = {name: i for i, name in enumerate(feature_names)}

    np_namespace = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt, "abs": np.abs}
    eq_hash = hashlib.md5(equation_str.encode()).hexdigest()[:8]

    # Generate 4 figures — one per (var1_form, var2_form) combination
    for form1, axis1_name in [("raw", raw1), ("log", log1)]:
        for form2, axis2_name in [("raw", raw2), ("log", log2)]:
            # Build 1-D arrays from actual data for both axis forms
            if axis1_name in feat_idx:
                axis1_vals = X_arr[:, feat_idx[axis1_name]]
            elif form1 == "log":
                # axis1_name is a log form; derive from the raw column
                axis1_vals = np.log(np.maximum(X_arr[:, feat_idx[raw1]], 1e-8))
            else:
                axis1_vals = np.exp(X_arr[:, feat_idx[log1]])

            if axis2_name in feat_idx:
                axis2_vals = X_arr[:, feat_idx[axis2_name]]
            elif form2 == "log":
                axis2_vals = np.log(np.maximum(X_arr[:, feat_idx[raw2]], 1e-8))
            else:
                axis2_vals = np.exp(X_arr[:, feat_idx[log2]])

            # Build namespace with both raw and log forms for each canonical variable
            namespace = {}
            if form1 == "raw":
                namespace[raw1] = axis1_vals
                namespace[log1] = np.log(np.maximum(axis1_vals, 1e-8))
            else:
                namespace[log1] = axis1_vals
                namespace[raw1] = np.exp(axis1_vals)

            if form2 == "raw":
                namespace[raw2] = axis2_vals
                namespace[log2] = np.log(np.maximum(axis2_vals, 1e-8))
            else:
                namespace[log2] = axis2_vals
                namespace[raw2] = np.exp(axis2_vals)

            # Evaluate equation on actual data points
            try:
                Z1 = eval(equation_str, {"__builtins__": {}}, {**namespace, **np_namespace})
                Z1 = np.asarray(Z1, dtype=float)
                if Z1.ndim == 0:
                    Z1 = np.full(len(axis1_vals), float(Z1))
            except Exception as e:
                print(f"[scatter] Could not evaluate equation for {axis1_name} vs {axis2_name}: {e}")
                continue

            # Compute axis limits once per figure (5th–95th percentile)
            x_lo, x_hi = np.percentile(axis1_vals, [5, 95])
            y_lo, y_hi = np.percentile(axis2_vals, [5, 95])
            mask = (
                (axis1_vals >= x_lo) & (axis1_vals <= x_hi) &
                (axis2_vals >= y_lo) & (axis2_vals <= y_hi)
            )
            mask_any = mask.any()

            def _clim(c_data):
                """Return (vmin, vmax) as 5th–95th percentile of c_data within mask."""
                c_in = c_data[mask] if mask_any else c_data
                return np.percentile(c_in, [5, 95])

            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            display_title = title_str if title_str is not None else equation_str
            title_eq = display_title[:120] + ("..." if len(display_title) > 120 else "")
            fig.suptitle(f"Scatter: {axis1_name} vs {axis2_name}\n{title_eq}", fontsize=9)

            # Subplot 1: equation output (in target space)
            ax = axes[0, 0]
            vmin1, vmax1 = _clim(Z1)
            sc = ax.scatter(axis1_vals, axis2_vals, c=Z1, cmap="viridis", alpha=0.5, s=10,
                            vmin=vmin1, vmax=vmax1)
            fig.colorbar(sc, ax=ax)
            ax.set_title("log(mode_T)" if target == "y_log" else "mode_T")
            ax.set_xlabel(axis1_name)
            ax.set_ylabel(axis2_name)
            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(y_lo, y_hi)

            # Subplots 2, 3, 4, 6
            if found_canonical == {"alpha", "xb_norm"}:
                # T_vals depends on the target space
                if target == "y_log":
                    T_vals = np.exp(Z1)   # Z1 = log(T), so T = exp(Z1)
                else:
                    T_vals = Z1           # Z1 = T directly
                alpha_vals = namespace["alpha"]
                log_xb_norm_vals = namespace["log_xb_norm"]

                # Subplot 2: log(x_d)
                ax2 = axes[0, 1]
                log_xd = log_xb_norm_vals + alpha_vals * T_vals
                vmin2, vmax2 = _clim(log_xd)
                sc2 = ax2.scatter(axis1_vals, axis2_vals, c=log_xd, cmap="viridis", alpha=0.5, s=10,
                                  vmin=vmin2, vmax=vmax2)
                fig.colorbar(sc2, ax=ax2)
                ax2.set_title("log(x_d)")
                ax2.set_xlabel(axis1_name)
                ax2.set_ylabel(axis2_name)
                ax2.set_xlim(x_lo, x_hi)
                ax2.set_ylim(y_lo, y_hi)

                # Subplot 3: log(x_d / x_b) = alpha * T
                ax3 = axes[1, 0]
                Z3 = alpha_vals * T_vals
                vmin3, vmax3 = _clim(Z3)
                sc3 = ax3.scatter(axis1_vals, axis2_vals, c=Z3, cmap="viridis", alpha=0.5, s=10,
                                  vmin=vmin3, vmax=vmax3)
                fig.colorbar(sc3, ax=ax3)
                ax3.set_title("log(x_d/x_b) = alpha*T")
                ax3.set_xlabel(axis1_name)
                ax3.set_ylabel(axis2_name)
                ax3.set_xlim(x_lo, x_hi)
                ax3.set_ylim(y_lo, y_hi)

                # Subplot 4: x_d - x_b
                ax4 = axes[1, 1]
                xb_vals = np.exp(log_xb_norm_vals)
                xd_vals = xb_vals * np.exp(alpha_vals * T_vals)
                Z4 = xd_vals - xb_vals
                vmin4, vmax4 = _clim(Z4)
                sc4 = ax4.scatter(axis1_vals, axis2_vals, c=Z4, cmap="viridis", alpha=0.5, s=10,
                                  vmin=vmin4, vmax=vmax4)
                fig.colorbar(sc4, ax=ax4)
                ax4.set_title("x_d - x_b")
                ax4.set_xlabel(axis1_name)
                ax4.set_ylabel(axis2_name)
                ax4.set_xlim(x_lo, x_hi)
                ax4.set_ylim(y_lo, y_hi)

                # Subplot 6: x_d = xb_norm * exp(alpha*T)
                ax6 = axes[1, 2]
                xb_norm_vals = namespace["xb_norm"]
                Z6 = xb_norm_vals * np.exp(alpha_vals * T_vals)
                vmin6, vmax6 = _clim(Z6)
                sc6 = ax6.scatter(axis1_vals, axis2_vals, c=Z6, cmap="viridis", alpha=0.5, s=10,
                                  vmin=vmin6, vmax=vmax6)
                fig.colorbar(sc6, ax=ax6)
                ax6.set_title("x_d = xb_norm * exp(alpha*T)")
                ax6.set_xlabel(axis1_name)
                ax6.set_ylabel(axis2_name)
                ax6.set_xlim(x_lo, x_hi)
                ax6.set_ylim(y_lo, y_hi)
            else:
                for ax_na in [axes[0, 1], axes[1, 0], axes[1, 1], axes[1, 2]]:
                    ax_na.set_facecolor("gray")
                    ax_na.text(0.5, 0.5, "N/A", transform=ax_na.transAxes,
                               ha="center", va="center", fontsize=20)
                    ax_na.axis("off")

            # Subplot 5: cross-space conversion — always shown
            ax5 = axes[0, 2]
            if target == "y_log":
                Z5 = np.exp(Z1)
                title5 = "T = exp(log(mode_T))"
            else:
                Z5 = np.log(np.maximum(Z1, 1e-12))
                title5 = "log(T) = log(mode_T)"
            vmin5, vmax5 = _clim(Z5)
            sc5 = ax5.scatter(axis1_vals, axis2_vals, c=Z5, cmap="viridis", alpha=0.5, s=10,
                              vmin=vmin5, vmax=vmax5)
            fig.colorbar(sc5, ax=ax5)
            ax5.set_title(title5)
            ax5.set_xlabel(axis1_name)
            ax5.set_ylabel(axis2_name)
            ax5.set_xlim(x_lo, x_hi)
            ax5.set_ylim(y_lo, y_hi)

            plt.tight_layout()
            fname = f"scatter_{eq_hash}_{axis1_name}_vs_{axis2_name}.png"
            fpath = os.path.join(outdir, fname)
            fig.savefig(fpath, dpi=150)
            plt.close(fig)
            print(f"[scatter] Saved -> {fpath}")


def plot_input_distributions(y, y_log, outdir):
    """Save a 2x2 figure: histograms + box-plots of T and log(T)."""

    def _annotate_stats(ax, data):
        n   = len(data)
        mn  = np.mean(data)
        sd  = np.std(data, ddof=1)
        med = np.median(data)
        sk  = float(stats.skew(data))
        ku  = float(stats.kurtosis(data))
        lo  = float(np.min(data))
        hi  = float(np.max(data))
        txt = (f"N={n}\nmean={mn:.4g}\nstd={sd:.4g}\n"
               f"median={med:.4g}\nskew={sk:.3g}\n"
               f"kurt={ku:.3g}\nmin={lo:.4g}\nmax={hi:.4g}")
        ax.text(0.97, 0.97, txt, transform=ax.transAxes,
                fontsize=8, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    def _hist_with_normal(ax, data, xlabel, title):
        ax.hist(data, bins="fd", density=True, alpha=0.6,
                color="steelblue", edgecolor="white", label="data")
        mu_fit, sd_fit = stats.norm.fit(data)
        x_fit = np.linspace(data.min(), data.max(), 300)
        ax.plot(x_fit, stats.norm.pdf(x_fit, mu_fit, sd_fit),
                "r-", lw=2, label=f"Normal fit (mu={mu_fit:.4g}, sigma={sd_fit:.4g})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(fontsize=8)
        _annotate_stats(ax, data)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Input data distributions: T and log(T)", fontsize=14)

    _hist_with_normal(axes[0, 0], y,     xlabel="T  (mode_T)",      title="Histogram of T")
    _hist_with_normal(axes[0, 1], y_log, xlabel="log(T)  (mu_log)", title="Histogram of log(T)")

    axes[1, 0].boxplot(y,     vert=True, patch_artist=True,
                       boxprops=dict(facecolor="steelblue", alpha=0.6))
    axes[1, 0].set_ylabel("T  (mode_T)")
    axes[1, 0].set_title("Box-plot of T")
    axes[1, 0].set_xticks([])

    axes[1, 1].boxplot(y_log, vert=True, patch_artist=True,
                       boxprops=dict(facecolor="steelblue", alpha=0.6))
    axes[1, 1].set_ylabel("log(T)  (mu_log)")
    axes[1, 1].set_title("Box-plot of log(T)")
    axes[1, 1].set_xticks([])

    plt.tight_layout()
    out_path = os.path.join(outdir, "input_T_distributions.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved input distribution figure -> {out_path}")


def annotate_equations(equations_csv_path, var_target, outdir, target="y"):
    """
    Load equations_sorted_by_loss.csv, rename xN tokens to readable variable names,
    add loss_over_var_target = loss / var_target, and save as equations_annotated.csv.
    """
    if not os.path.isfile(equations_csv_path):
        print(f"[annotate] Warning: {equations_csv_path} not found; skipping annotation.")
        return

    eqs = pd.read_csv(equations_csv_path)

    # Variable name substitution mapping
    var_map = {
        "x0":  "f",
        "x1":  "xb",
        "x2":  "alpha",
        "x3":  "xb_prev",
        "x4":  "T_prev",
        "x5":  "log_f",
        "x6":  "log_xb",
        "x7":  "log_alpha",
        "x8":  "log_xb_prev",
        "x9":  "xd_prev",
        "x10": "log_xd_prev",
        "x11": "alpha_prev",
        "x12": "log_alpha_prev",
        "x13": "log_T_prev",
    }
    # Sort by key length descending to avoid partial replacements
    sorted_keys = sorted(var_map.keys(), key=len, reverse=True)

    def _rename(eq_str):
        s = str(eq_str)
        for k in sorted_keys:
            s = s.replace(k, var_map[k])
        return s

    eqs["equation_readable"] = eqs["equation"].apply(_rename)
    eqs["loss_over_var_target"] = eqs["loss"] / var_target

    # Reorder columns: insert equation_readable after equation, loss_over_var_target after loss
    cols = list(eqs.columns)
    # Remove new cols first (they're at the end)
    cols = [c for c in cols if c not in ("equation_readable", "loss_over_var_target")]
    # Insert in desired positions
    eq_idx = cols.index("equation")
    cols.insert(eq_idx + 1, "equation_readable")
    loss_idx = cols.index("loss")
    cols.insert(loss_idx + 1, "loss_over_var_target")
    eqs = eqs[cols]

    out_path = os.path.join(outdir, "equations_annotated.csv")
    eqs.to_csv(out_path, index=False)

    display_cols = [c for c in ["complexity", "loss", "loss_over_var_target", "equation_readable"] if c in eqs.columns]
    print("\n=== Annotated equations (top 20) ===")
    print(eqs[display_cols].head(20).to_string(index=False))
    print(f"\n[annotate] Saved annotated equations -> {out_path}")


def annotate_equations_raw(equations_csv_path, scaler_params_path, feature_names, var_target, outdir, target="y"):
    """
    Load equations_sorted_by_loss.csv and scaler_params.csv, substitute each xN token
    with its z-score expansion ((raw_name - mean_N) / std_N), attempt sympy simplification,
    and save as equations_annotated_raw.csv.
    """
    if not os.path.isfile(scaler_params_path):
        print(f"[annotate_raw] Warning: {scaler_params_path} not found; skipping raw annotation.")
        return

    if not os.path.isfile(equations_csv_path):
        print(f"[annotate_raw] Warning: {equations_csv_path} not found; skipping raw annotation.")
        return

    scaler_params = pd.read_csv(scaler_params_path)
    # Build a dict: index -> (raw_name, mean, std)
    param_lookup = {}
    for i, name in enumerate(feature_names):
        row = scaler_params[scaler_params["feature"] == name]
        if len(row) == 0:
            continue
        param_lookup[i] = (name, float(row["mean"].iloc[0]), float(row["std"].iloc[0]))

    eqs = pd.read_csv(equations_csv_path)

    # Try to import sympy once
    syms = None
    try:
        import sympy
        syms = {name: sympy.Symbol(name) for name in feature_names}
        sympy_available = True
    except Exception:
        sympy_available = False

    def _hash_eq(eq_str):
        readable = _rename_equation(str(eq_str), feature_names)
        return hashlib.md5(readable.encode()).hexdigest()[:8]

    def _substitute_raw(eq_str):
        s = str(eq_str)
        # Process from highest index to lowest to avoid partial replacements
        for i in sorted(param_lookup.keys(), reverse=True):
            name, mean, std = param_lookup[i]
            replacement = f"(({name} - {mean:.6g}) / {std:.6g})"
            s = re.sub(rf'\bx{i}\b', replacement, s)
        return s

    def _simplify(raw_substituted_str):
        if not sympy_available:
            return raw_substituted_str
        try:
            expr = sympy.sympify(raw_substituted_str, locals=syms)
            return str(sympy.simplify(expr))
        except Exception:
            return raw_substituted_str

    eqs["eq_hash"] = eqs["equation"].apply(_hash_eq)
    eqs["equation_raw_substituted"] = eqs["equation"].apply(_substitute_raw)
    eqs["equation_raw_simplified"] = eqs["equation_raw_substituted"].apply(_simplify)
    eqs["loss_over_var_target"] = eqs["loss"] / var_target

    # Reorder columns: insert loss_over_var_target after loss, eq_hash after equation, new cols at end
    cols = list(eqs.columns)
    cols = [c for c in cols if c not in ("eq_hash", "equation_raw_substituted", "equation_raw_simplified", "loss_over_var_target")]
    eq_idx = cols.index("equation")
    cols.insert(eq_idx + 1, "eq_hash")
    loss_idx = cols.index("loss")
    cols.insert(loss_idx + 1, "loss_over_var_target")
    cols.append("equation_raw_substituted")
    cols.append("equation_raw_simplified")
    eqs = eqs[cols]

    out_path = os.path.join(outdir, "equations_annotated_raw.csv")
    eqs.to_csv(out_path, index=False)

    display_cols = [c for c in ["complexity", "loss", "loss_over_var_target", "equation_raw_simplified"] if c in eqs.columns]
    print("\n=== Annotated raw equations (top 20) ===")
    print(eqs[display_cols].head(20).to_string(index=False))
    print(f"\n[annotate_raw] Saved annotated raw equations -> {out_path}")


def _to_latex(eq_str, feature_names):
    """Replace PySR variable names x0, x1, ... with LaTeX equivalents."""
    # Step 1: replace x0..xN with feature names
    for i, name in enumerate(feature_names):
        eq_str = re.sub(rf'\bx{i}\b', name, eq_str)
    # Step 2: apply LaTeX substitutions using word-boundary matching (longest match first)
    # Using word boundaries prevents re-substitution of already-replaced LaTeX text.
    replacements = [
        ("log_alpha_prev", r"\log(\alpha_{-1})"),
        ("log_xd_prev_norm", r"\log(x_{d,-1})"),
        ("log_xb_prev_norm", r"\log(x_{b,-1})"),
        ("log_xd_prev",     r"\log(x_{d,-1})"),
        ("log_xb_prev",     r"\log(x_{b,-1})"),
        ("log_xb_norm",     r"\log(x_b)"),
        ("log_alpha",       r"\log(\alpha)"),
        ("log_T_prev",      r"\log(T_{-1})"),
        ("log_f",           r"\log(f)"),
        ("alpha_prev",      r"\alpha_{-1}"),
        ("xd_prev_norm",    r"x_{d,-1}"),
        ("xb_prev_norm",    r"x_{b,-1}"),
        ("xd_prev",         r"x_{d,-1}"),
        ("xb_prev",         r"x_{b,-1}"),
        ("xb_norm",         r"x_b"),
        ("T_prev",          r"T_{-1}"),
        ("alpha",           r"\alpha"),
        ("xb",              r"x_b"),
    ]
    for src, dst in replacements:
        eq_str = re.sub(r'\b' + re.escape(src) + r'\b', lambda m, d=dst: d, eq_str)
    return eq_str


def save_equations_pdf(eqs_sorted, feature_names, outdir):
    """Save a multi-page PDF where each page shows one equation from the Pareto front."""
    pdf_path = os.path.join(outdir, "equations_report.pdf")
    N = len(eqs_sorted)

    with PdfPages(pdf_path) as pdf:
        for i, (_, row) in enumerate(eqs_sorted.iterrows()):
            raw_eq = str(row["equation"])
            latex_eq = _to_latex(raw_eq, feature_names)
            latex_str = f"${latex_eq}$"

            def _make_fig(latex_line):
                fig = plt.figure(figsize=(10, 4), facecolor="white")
                fig.patch.set_facecolor("white")
                ax = fig.add_axes([0, 0, 1, 1])
                ax.axis("off")
                fig.text(0.5, 0.85, f"Equation {i + 1} of {N}",
                         ha="center", fontsize=16, fontweight="bold",
                         transform=fig.transFigure)
                fig.text(0.5, 0.70,
                         f"Complexity: {row['complexity']}    Loss: {row['loss']:.6g}",
                         ha="center", fontsize=12, transform=fig.transFigure)
                fig.text(0.5, 0.50, latex_line,
                         ha="center", fontsize=14, transform=fig.transFigure,
                         usetex=False)
                fig.text(0.5, 0.25, f"PySR: {raw_eq}",
                         ha="center", fontsize=9, family="monospace", color="gray",
                         transform=fig.transFigure)
                return fig

            fig = _make_fig(latex_str)
            try:
                pdf.savefig(fig)
            except Exception:
                plt.close(fig)
                fig = _make_fig(f"{latex_eq}  (LaTeX render failed)")
                pdf.savefig(fig)
            plt.close(fig)

    print(f"[PDF] Saved equations report ({N} equations) -> {pdf_path}")


def plot_pred_vs_truth_scatter(equations_annotated_raw_path, X_df, y_target, feature_names, outdir, target="y"):
    """
    For each equation in equations_annotated_raw.csv, evaluate the equation over all cells,
    create a scatter plot of predicted vs ground-truth, and save as pred_vs_truth_{eq_hash}.png.

    Parameters
    ----------
    equations_annotated_raw_path : str  — path to equations_annotated_raw.csv
    X_df          : pd.DataFrame — columns are exactly `feature_names`
    y_target      : np.ndarray  — ground-truth target values (full dataset)
    feature_names : list of str
    outdir        : str   — directory where scatter plots are written
    target        : str   — 'y' for mode_T space, 'y_log' for log(mode_T) space
    """
    if not os.path.isfile(equations_annotated_raw_path):
        print(f"[scatter] Warning: {equations_annotated_raw_path} not found; skipping scatter plots.")
        return

    eqs = pd.read_csv(equations_annotated_raw_path)

    if "equation_raw_simplified" not in eqs.columns or "eq_hash" not in eqs.columns:
        print("[scatter] Warning: required columns missing from equations_annotated_raw.csv; skipping.")
        return

    target_label = "log(mode(T))" if target == "y_log" else "mode(T)"

    namespace_base = {name: X_df[name].to_numpy() for name in feature_names}
    namespace_base["np"] = np
    namespace_base["exp"] = np.exp
    namespace_base["log"] = np.log
    namespace_base["sqrt"] = np.sqrt
    namespace_base["abs"] = np.abs

    ss_tot = float(np.sum((y_target - np.mean(y_target)) ** 2))
    if ss_tot == 0.0:
        print("[scatter] Warning: all y_target values are identical; R² is undefined. Skipping scatter plots.")
        return

    for _, row in eqs.iterrows():
        eq_str = str(row["equation_raw_simplified"])
        eq_hash = str(row["eq_hash"])

        try:
            pred = eval(eq_str, {"__builtins__": {}}, dict(namespace_base))
            pred = np.asarray(pred, dtype=float)
        except Exception as exc:
            print(f"[scatter] Warning: could not evaluate equation {eq_hash} ({eq_str[:60]}): {exc}; skipping.")
            continue

        if pred.shape != y_target.shape:
            print(
                f"[scatter] Warning: equation {eq_hash} produced shape {pred.shape} "
                f"but expected {y_target.shape}; skipping."
            )
            continue

        ss_res = float(np.sum((y_target - pred) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot != 0.0 else float("nan")
        rmse = float(np.sqrt(np.mean((y_target - pred) ** 2)))

        fig, ax = plt.subplots(figsize=(8, 8))

        ax.scatter(y_target, pred, s=5, alpha=0.3, color="steelblue")

        data_min = float(min(y_target.min(), pred.min()))
        data_max = float(max(y_target.max(), pred.max()))
        ax.plot([data_min, data_max], [data_min, data_max], "r--", linewidth=1.5, label="y = x")

        ax.set_xlabel(f"Ground truth {target_label}", fontsize=12)
        ax.set_ylabel(f"Predicted {target_label}", fontsize=12)
        ax.set_title(f"eq_hash={eq_hash}", fontsize=12)

        ax.text(
            0.05, 0.95,
            f"R² = {r2:.4f}\nRMSE = {rmse:.4f}",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
        )

        ax.legend(fontsize=9)

        out_path = os.path.join(outdir, f"pred_vs_truth_{eq_hash}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[scatter] Saved scatter plot -> {out_path}")


def validate_equation(equation_str, X_df, y_target, feature_names, var_target, outdir, target="y"):
    """
    Evaluate `equation_str` on every row of X_df, compute loss and
    loss/var_target vs ground-truth y_target, and write results to JSON.

    Parameters
    ----------
    equation_str  : str   — expression in terms of raw feature names
    X_df          : pd.DataFrame — columns are exactly `feature_names`
    y_target      : np.ndarray  — ground-truth target values (full dataset)
    feature_names : list of str
    var_target    : float — pre-computed var(y_target) with ddof=1
    outdir        : str   — directory where the JSON is written
    target        : str   — 'y' for mode_T space, 'y_log' for log(mode_T) space
    """
    if not equation_str or not equation_str.strip():
        print("[validate_equation] Warning: empty equation string; skipping validation.")
        return

    namespace = {name: X_df[name].to_numpy() for name in feature_names}
    namespace["np"] = np
    namespace["exp"] = np.exp
    namespace["log"] = np.log
    namespace["sqrt"] = np.sqrt
    namespace["abs"] = np.abs

    try:
        pred = eval(equation_str, {"__builtins__": {}}, namespace)
        pred = np.asarray(pred, dtype=float)
    except Exception as exc:
        print(f"[validate_equation] Error evaluating equation: {exc}")
        return

    if pred.shape != y_target.shape:
        print(
            f"[validate_equation] Error: equation produced shape {pred.shape} "
            f"but expected {y_target.shape}; skipping validation."
        )
        return

    target_label = "log(mode_T)" if target == "y_log" else "mode_T"

    # Primary metrics — in target space
    mse = float(np.mean((y_target - pred) ** 2))
    loss_over_var = mse / var_target
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_target - pred)))
    ss_res = float(np.sum((y_target - pred) ** 2))
    ss_tot = float(np.sum((y_target - np.mean(y_target)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot != 0.0 else float("nan")
    n_samples = int(len(y_target))

    results = {
        "equation": equation_str,
        "target": target,
        "n_samples": n_samples,
        "mse_loss": mse,
        "loss_over_var_target": loss_over_var,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "var_target": var_target,
    }

    # Cross-space metrics
    if target == "y_log":
        # Convert log-space predictions back to T scale
        y_T = np.exp(y_target)
        pred_T = np.exp(pred)
        rmse_cross = float(np.sqrt(np.mean((y_T - pred_T) ** 2)))
        mae_cross = float(np.mean(np.abs(y_T - pred_T)))
        ss_res_cross = float(np.sum((y_T - pred_T) ** 2))
        ss_tot_cross = float(np.sum((y_T - np.mean(y_T)) ** 2))
        r2_cross = float(1.0 - ss_res_cross / ss_tot_cross) if ss_tot_cross != 0.0 else float("nan")
        results["rmse_T"] = rmse_cross
        results["mae_T"] = mae_cross
        results["r2_T"] = r2_cross
    else:
        # Convert linear-space predictions to log scale
        eps = 1e-12
        log_y = np.log(np.maximum(y_target, eps))
        log_pred = np.log(np.maximum(pred, eps))
        rmse_cross = float(np.sqrt(np.mean((log_y - log_pred) ** 2)))
        mae_cross = float(np.mean(np.abs(log_y - log_pred)))
        ss_res_cross = float(np.sum((log_y - log_pred) ** 2))
        ss_tot_cross = float(np.sum((log_y - np.mean(log_y)) ** 2))
        r2_cross = float(1.0 - ss_res_cross / ss_tot_cross) if ss_tot_cross != 0.0 else float("nan")
        results["rmse_log_T"] = rmse_cross
        results["mae_log_T"] = mae_cross
        results["r2_log_T"] = r2_cross

    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, "validation_results.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=4)

    print("\n=== Equation validation ===")
    print(f"Equation  : {equation_str}")
    print(f"Target    : {target_label}")
    print(f"N samples : {n_samples}")
    print(f"MSE loss  : {mse:.6g}")
    print(f"loss/var  : {loss_over_var:.6g}")
    print(f"RMSE      : {rmse:.6g}")
    print(f"MAE       : {mae:.6g}")
    print(f"R^2       : {r2:.6g}")
    print(f"[validate_equation] Results saved -> {out_path}")


from sklearn.linear_model import LinearRegression

def run_regression(input_csv_path: str, output_json_path: str):
    """
    Loads the CSV dataset and performs a linear regression where:
        X = [log(xb_norm), log(alpha)]
        Y = mode_T

    The regression coefficients, intercept and R² score are saved to a JSON file.

    Parameters
    ----------
    input_csv_path : str
        Path to the input CSV file.
    output_json_path : str
        Path where the JSON results should be written.
    """

    # Load the CSV
    df = pd.read_csv(input_csv_path)

    # Extract the required columns
    xb = df["xb_norm"].values
    alpha = df["alpha"].values
    y = df["mode_T"].values

    # Use natural logarithm (can switch to log10 if preferred)
    X = np.column_stack([np.log(xb), np.log(alpha)])

    # Fit regression
    model = LinearRegression()
    model.fit(X, y)

    # Collect results
    results = {
        "intercept": float(model.intercept_),
        "coefficients": {
            "log_xb_norm": float(model.coef_[0]),
            "log_alpha": float(model.coef_[1])
        },
        "r_squared": float(model.score(X, y)),
        "n_samples": int(len(y))
    }

    # Save to JSON
    with open(output_json_path, "w") as f:
        json.dump(results, f, indent=4)

    return results


def run_regression_log_modeT(input_csv_path: str, output_json_path: str):
    """
    Performs a linear regression where:
        X = [log(mode_T)]
        Y = mode_T

    Saves regression coefficients, intercept, R² score, and sample count to JSON.
    """

    # Load CSV
    df = pd.read_csv(input_csv_path)

    # Extract Y and compute X
    y = df["mode_T"].values
    X = np.log(y).reshape(-1, 1)   # single feature

    # Fit regression model
    model = LinearRegression()
    model.fit(X, y)

    # Collect results
    results = {
        "intercept": float(model.intercept_),
        "coefficient_log_modeT": float(model.coef_[0]),
        "r_squared": float(model.score(X, y)),
        "n_samples": int(len(y))
    }

    # Save results to JSON
    with open(output_json_path, "w") as f:
        json.dump(results, f, indent=4)

    return results

import json
import numpy as np
import pandas as pd
from scipy.stats import gengamma
from scipy.optimize import minimize_scalar
import math
from scipy.stats import gengamma


#!/usr/bin/env python3
"""Fit SciPy generalized-gamma (gengamma) to CSV column mode_T with loc fixed to 0.

What it does
------------
1) Loads a CSV and extracts the target column (default: mode_T)
2) Fits ONLY (a, c, scale) using MLE while fixing loc=0 via floc=0
3) Computes the analytical mode and analytical logpdf at the mode
4) Evaluates logpdf on ALL observed values and reports mean log-likelihood (mean logpdf)
5) Writes results to a JSON file

Usage
-----
python fit_modeT_gengamma_loc0_meanLL.py --csv fptd_cells_mu_dataset.csv --out result.json --col mode_T
"""

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import gengamma


def gengamma_mode_and_logpdf_at_mode(a: float, c: float, scale: float) -> tuple[float, float]:
    """Analytical mode and logpdf at the mode for SciPy's gengamma with loc=0.

    Standardized (loc=0, scale=1) SciPy gengamma pdf:
        f(x; a, c) = |c|/Gamma(a) * x**(a*c - 1) * exp(-x**c),  x >= 0

    With loc=0 and scale>0:
        f(x; a, c, scale) = (1/scale) * f(x/scale; a, c)

    Interior mode exists when rhs=(a*c-1)/c > 0.
    Otherwise, the maximizing point is at the boundary x=0.
    """
    if scale <= 0:
        raise ValueError('scale must be > 0')
    if c == 0:
        raise ValueError('c must be != 0')

    rhs = (a * c - 1.0) / c
    if rhs <= 0:
        # Mode at boundary. logpdf may be infinite; return -inf for a finite JSON value.
        return 0.0, float('-inf')

    mode = scale * (rhs ** (1.0 / c))

    # log f(mode) in closed form
    logpdf_at_mode = (
        math.log(abs(c))
        - math.log(scale)
        - math.lgamma(a)
        + rhs * math.log(rhs)
        - rhs
    )

    return float(mode), float(logpdf_at_mode)


def fit_and_evaluate(csv_path: str, out_json_path: str, col: str = 'mode_T') -> dict:
    df = pd.read_csv(csv_path)
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found. Columns: {list(df.columns)}")

    x = pd.to_numeric(df[col], errors='coerce').to_numpy()
    x = x[np.isfinite(x)]
    if x.size < 5:
        raise ValueError(f"Not enough finite values in '{col}' (got {x.size}).")
    if np.any(x < 0):
        raise ValueError('gengamma support is x>=0. Found negative values.')

    # Fit with loc fixed at 0 (fits only a, c, scale)
    a, c, loc, scale = gengamma.fit(x, floc=0)

    # Analytical mode and logpdf at mode
    mode, logpdf_at_mode = gengamma_mode_and_logpdf_at_mode(a, c, scale)

    # Evaluate log-likelihoods for ALL observations
    rv = gengamma(a, c, loc=0, scale=scale)
    logpdf_values = rv.logpdf(x)

    total_loglik = float(np.sum(logpdf_values))
    mean_loglik = float(np.mean(logpdf_values))

    result = {
        'distribution': 'scipy.stats.gengamma (generalized gamma)',
        'column': col,
        'n_samples': int(x.size),
        'constraints': {'loc_fixed': 0.0},
        'fitted_parameters': {
            'a': float(a),
            'c': float(c),
            'scale': float(scale),
            'loc': 0.0
        },
        'mode': float(mode),
        'logpdf_at_mode': float(logpdf_at_mode),
        'log_likelihood': {
            'total': total_loglik,
            'mean': mean_loglik
        },
        'data_summary': {
            'min': float(np.min(x)),
            'max': float(np.max(x)),
            'mean': float(np.mean(x)),
            'std': float(np.std(x, ddof=1))
        }
    }

    with open(out_json_path, 'w') as f:
        json.dump(result, f, indent=2)

    return result



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_cells_mu_dataset.csv",
                        help="Path to CSV file.")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Fraction for test split.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed.")
    parser.add_argument("--niterations", type=int, default=300,
                        help="Number of PySR iterations (increase for better search).")
    parser.add_argument("--populations", type=int, default=20,
                        help="Number of populations.")
    parser.add_argument("--population_size", type=int, default=1000,
                        help="Population size per population.")
    parser.add_argument("--maxsize", type=int, default=30,
                        help="Max expression size (controls complexity).")
    parser.add_argument("--parsimony", type=float, default=1e-4,
                        help="Complexity penalty (moderate default).")
    parser.add_argument("--outdir", type=str, default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/pysr_out",
                        help="Output directory for equations/logs.")
    parser.add_argument(
        "--validate_equation",
        type=str,
        default="0.2945 - 0.58*log_alpha - 0.73*log_xb_norm",#"-(1/alpha) * log_xb_norm",#"(1/alpha) * log(1/(2*xb_norm) + 1)",
        help=(
            "A string expression in terms of the raw feature names "
            "(f, xb_norm, alpha, xb_prev_norm, T_prev, log_f, log_xb_norm, "
            "log_alpha, log_xb_prev_norm, xd_prev_norm, log_xd_prev_norm, "
            "alpha_prev, log_alpha_prev, log_T_prev) that will be evaluated "
            "row-by-row to produce an estimate of mode_T if --target y or "
            "log(mode_T) if --target y_log. "
            "Pass an empty string to skip validation."
        ),
    )
    parser.add_argument(
        "--target",
        type=str,
        default="y",
        choices=["y", "y_log"],
        help="Regression target: 'y' for raw mode_T (default), 'y_log' for log(mode_T)."
    )
    args = parser.parse_args()
    
    run_regression(args.csv, args.outdir + '/log_xb_log_alpha_regression.json')
    run_regression_log_modeT(args.csv, args.outdir + '/log_mode_T_regression.json')
    fit_and_evaluate(args.csv, args.outdir + '/mode_T_fitted_genGamma.json')
    

    # ---------- Load data ----------
    df = pd.read_csv(args.csv)

    required_cols = ["f", "xb_norm", "alpha", "xb_prev_norm", "T_prev", "mode_T"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nFound: {list(df.columns)}")

    feature_names = [
        "f", "xb_norm", "alpha", "xb_prev_norm", "T_prev",
        "log_f", "log_xb_norm", "log_alpha", "log_xb_prev_norm",
        "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
        "log_T_prev",
    ]

    base_names = ["f", "xb_norm", "alpha", "xb_prev_norm", "T_prev"]
    X_base = df[base_names].to_numpy(dtype=float)

    f_arr        = X_base[:, 0]
    xb_norm_arr  = X_base[:, 1]
    alpha_arr    = X_base[:, 2]
    xb_prev_arr  = X_base[:, 3]
    T_prev_arr   = X_base[:, 4]

    alpha_cap = 50.0

    log_f             = np.log(np.maximum(f_arr,       1e-8))
    log_xb_norm       = np.log(np.maximum(xb_norm_arr, 1e-8))
    log_alpha         = np.log(np.maximum(alpha_arr,   1e-8))
    log_xb_prev_norm  = np.log(np.maximum(xb_prev_arr, 1e-8))

    xd_prev_norm      = xb_norm_arr / np.maximum(f_arr, 1e-8)
    log_xd_prev_norm  = np.log(np.maximum(xd_prev_norm, 1e-8))

    alpha_prev = np.clip(
        np.log(np.maximum(xd_prev_norm, 1e-8) / np.maximum(xb_prev_arr, 1e-8))
        / np.maximum(T_prev_arr, 1e-8),
        1e-8, alpha_cap,
    )
    log_alpha_prev = np.log(np.maximum(alpha_prev, 1e-8))
    log_T_prev     = np.log(np.maximum(T_prev_arr, 1e-8))

    X = np.column_stack([
        f_arr, xb_norm_arr, alpha_arr, xb_prev_arr, T_prev_arr,
        log_f, log_xb_norm, log_alpha, log_xb_prev_norm,
        xd_prev_norm, log_xd_prev_norm, alpha_prev, log_alpha_prev,
        log_T_prev,
    ])
    y = df["mode_T"].to_numpy(dtype=float)

    # Always compute log(y) for cross-space use
    eps = 1e-12
    if np.any(y <= 0):
        raise ValueError("mode_T contains non-positive values; cannot take log safely.")
    y_log = np.log(y + eps)

    # Select regression target
    y_target = y_log if args.target == "y_log" else y
    target_label = "log(mode_T)" if args.target == "y_log" else "mode_T"

    # Variance of the chosen target (for normalised loss metrics)
    var_target = float(np.var(y_target, ddof=1))
    print(f"[info] var({target_label}) = {var_target:.6g}")

    # ---------- Split ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_target, test_size=args.test_size, random_state=args.seed
    )

    # ---------- Standardize inputs ----------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print("\n=== Input feature standardization ===")
    for name, mean, std in zip(feature_names, scaler.mean_, scaler.scale_):
        print(f"  {name}: mean={mean:.6g}, std={std:.6g}")
    print("  (Equation inputs are z-scored: z = (x - mean) / std)\n")

    scaler_params_df = pd.DataFrame({
        "feature": feature_names,
        "mean": scaler.mean_,
        "std": scaler.scale_,
    })

    # ---------- Fit PySR ----------
    os.makedirs(args.outdir, exist_ok=True)

    def _compute_simplified_title(raw_eq, scaler_params_df, feature_names):
        """Substitute z-score expansions into raw_eq and attempt sympy simplification."""
        s = str(raw_eq)
        param_lookup = {}
        for i, name in enumerate(feature_names):
            row = scaler_params_df[scaler_params_df["feature"] == name]
            if len(row) == 0:
                continue
            param_lookup[i] = (name, float(row["mean"].iloc[0]), float(row["std"].iloc[0]))
        for i in sorted(param_lookup.keys(), reverse=True):
            name, mean, std = param_lookup[i]
            replacement = f"(({name} - {mean:.6g}) / {std:.6g})"
            s = re.sub(rf'\bx{i}\b', replacement, s)
        try:
            import sympy
            syms = {name: sympy.Symbol(name) for name in feature_names}
            expr = sympy.sympify(s, locals=syms)
            s = str(sympy.simplify(expr))
        except Exception:
            pass
        return s

    equations_out_path = os.path.join(args.outdir, "equations_sorted_by_loss.csv")
    if os.path.isfile(equations_out_path):
        print(f"[skip] Output file already exists: {equations_out_path}")
        print("[skip] Symbolic regression will not be re-run. Delete the file to force a new run.")
        eqs_existing = pd.read_csv(equations_out_path)
        for _, eq_row in eqs_existing.iterrows():
            raw_eq = str(eq_row["equation"])
            try:
                simplified_eq = _compute_simplified_title(raw_eq, scaler_params_df, feature_names)
                plot_two_variable_contours(simplified_eq, feature_names, X, args.outdir, target=args.target, title_str=simplified_eq)
                plot_two_variable_scatter(simplified_eq, feature_names, X, args.outdir, target=args.target, title_str=simplified_eq)
            except Exception as e:
                print(f"[plotting] Warning: could not generate contour/scatter plots: {e}")
    else:

        scaler_params_df.to_csv(os.path.join(args.outdir, "scaler_params.csv"), index=False)
    
        # -- Plot input distributions before the long PySR run --
        plot_input_distributions(y, y_log, args.outdir)
    
        model = PySRRegressor(
            niterations=args.niterations,
            populations=args.populations,
            population_size=args.population_size,
            maxsize=args.maxsize,
            # Operators requested:
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["exp", "log", "sqrt", "abs"],
            # Moderate constraints to reduce pathological expressions:
            # - Limits how often these ops can appear in one expression.
            constraints={
                "exp": 4,
                "log": 4,
                "sqrt": 4,
                "abs": 6,
            },
            # Optional: limit nesting depth to keep expressions readable.
            maxdepth=10,
    
            # Moderate parsimony pressure (increase to simplify more, decrease to fit harder).
            parsimony=args.parsimony,
    
            # Loss in log-space:
            elementwise_loss="loss(x, y) = (x - y)^2",
    
            # Reproducibility:
            random_state=args.seed,
    
            # Logging / outputs:
            #equation_file=os.path.join(args.outdir, "equations.csv"),
            temp_equation_file=True,
            progress=True,
            verbosity=1,
        )
    
        model.fit(X_train_scaled, y_train)
    
        # ---------- Evaluate in target space ----------
        pred = model.predict(X_test_scaled)
    
        rmse_primary = np.sqrt(mean_squared_error(y_test, pred))
        mae_primary = mean_absolute_error(y_test, pred)
        r2_primary = r2_score(y_test, pred)
    
        print(f"\n=== Test metrics ({target_label} space) ===")
        print(f"RMSE({target_label}): {rmse_primary:.6f}")
        print(f"MAE ({target_label}): {mae_primary:.6f}")
        print(f"R^2 ({target_label}): {r2_primary:.6f}")
    
        if args.target == "y_log":
            # ---------- Evaluate back on mode_T scale ----------
            y_test_T = np.exp(y_test)
            pred_T = np.exp(pred)
            rmse_T = np.sqrt(mean_squared_error(y_test_T, pred_T))
            mae_T = mean_absolute_error(y_test_T, pred_T)
            r2_T = r2_score(y_test_T, pred_T)
            print("\n=== Test metrics (original mode_T scale) ===")
            print(f"RMSE(mode_T): {rmse_T:.6f}")
            print(f"MAE (mode_T): {mae_T:.6f}")
            print(f"R^2 (mode_T): {r2_T:.6f}")
        else:
            # ---------- Evaluate on log scale ----------
            eps = 1e-12
            y_test_log = np.log(np.maximum(y_test, eps))
            pred_log = np.log(np.maximum(pred, eps))
            rmse_log = np.sqrt(mean_squared_error(y_test_log, pred_log))
            mae_log = mean_absolute_error(y_test_log, pred_log)
            r2_log = r2_score(y_test_log, pred_log)
            print("\n=== Test metrics (log scale) ===")
            print(f"RMSE(log(mode_T)): {rmse_log:.6f}")
            print(f"MAE (log(mode_T)): {mae_log:.6f}")
            print(f"R^2 (log(mode_T)): {r2_log:.6f}")
    
        # ---------- Show best equations ----------
        # PySR stores a Pareto front of equations (accuracy vs complexity).
        print("\n=== Discovered equations (Pareto front) ===")
        try:
            eqs = model.equations_
            # Sort by loss (lower is better)
            eqs_sorted = eqs.sort_values("loss")
            print(eqs_sorted[["complexity", "loss", "equation"]].head(20).to_string(index=False))
            # Save a nicely sorted copy
            eqs_sorted.to_csv(os.path.join(args.outdir, "equations_sorted_by_loss.csv"), index=False)
            for _, eq_row in eqs_sorted.iterrows():
                raw_eq = str(eq_row["equation"])
                try:
                    simplified_eq = _compute_simplified_title(raw_eq, scaler_params_df, feature_names)
                    plot_two_variable_contours(simplified_eq, feature_names, X, args.outdir, target=args.target, title_str=simplified_eq)
                    plot_two_variable_scatter(simplified_eq, feature_names, X, args.outdir, target=args.target, title_str=simplified_eq)
                except Exception as e:
                    print(f"[plotting] Warning: could not generate contour/scatter plots for equation '{raw_eq[:60]}': {e}")
        except Exception as e:
            print(f"Could not print equations_ nicely: {e}")
            print("Model object:", model)

        try:
            save_equations_pdf(eqs_sorted, feature_names, args.outdir)
        except Exception as e:
            print(f"[PDF] Warning: could not save equations PDF: {e}")
    
        print(f"\nSaved outputs to: {args.outdir}")
        print("Done.")

    annotate_equations(equations_out_path, var_target, args.outdir, target=args.target)
    annotate_equations_raw(equations_out_path, os.path.join(args.outdir, "scaler_params.csv"), feature_names, var_target, args.outdir, target=args.target)

    X_df = pd.DataFrame(X, columns=feature_names)
    plot_pred_vs_truth_scatter(
        os.path.join(args.outdir, "equations_annotated_raw.csv"),
        X_df, y_target, feature_names, args.outdir, target=args.target,
    )
    validate_equation(args.validate_equation, X_df, y_target, feature_names, var_target, args.outdir, target=args.target)

    # Generate plots for the validate_equation if it's not empty
    if args.validate_equation and args.validate_equation.strip():
        try:
            plot_two_variable_contours(
                args.validate_equation, feature_names, X, args.outdir,
                target=args.target, title_str=args.validate_equation,
            )
            plot_two_variable_scatter(
                args.validate_equation, feature_names, X, args.outdir,
                target=args.target, title_str=args.validate_equation,
            )
        except Exception as e:
            print(f"[plotting] Warning: could not generate contour/scatter plots for validate_equation: {e}")

        # Pred-vs-truth scatter for the validate equation
        try:
            namespace = {name: X_df[name].to_numpy() for name in feature_names}
            namespace["exp"] = np.exp
            namespace["log"] = np.log
            namespace["sqrt"] = np.sqrt
            namespace["abs"] = np.abs
            pred = eval(args.validate_equation, {"__builtins__": {}}, namespace)
            pred = np.asarray(pred, dtype=float)

            eq_hash = hashlib.md5(args.validate_equation.encode()).hexdigest()[:8]
            target_label = "log(mode(T))" if args.target == "y_log" else "mode(T)"

            # Compute metrics
            ss_res = np.sum((y_target - pred) ** 2)
            ss_tot = np.sum((y_target - np.mean(y_target)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else float("nan")
            rmse = np.sqrt(np.mean((y_target - pred) ** 2))

            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
            ax.scatter(y_target, pred, s=5, alpha=0.3, c="steelblue", edgecolors="none")

            # Diagonal reference line
            lo = min(np.min(y_target), np.min(pred))
            hi = max(np.max(y_target), np.max(pred))
            ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="y = x")

            ax.set_xlabel(f"Ground truth {target_label}", fontsize=12)
            ax.set_ylabel(f"Predicted {target_label}", fontsize=12)
            ax.set_title(f"Validate eq [{eq_hash}]", fontsize=11)
            ax.text(
                0.05, 0.95, f"RMSE={rmse:.4g}\nR\u00b2={r2:.4g}\nN={len(y_target)}",
                transform=ax.transAxes, fontsize=10, va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5),
            )
            ax.legend(fontsize=10)
            ax.set_aspect("equal", adjustable="datalim")
            plt.tight_layout()

            fpath = os.path.join(args.outdir, f"pred_vs_truth_validate_{eq_hash}.png")
            fig.savefig(fpath, dpi=150)
            plt.close(fig)
            print(f"[pred_vs_truth] Saved validate equation scatter -> {fpath}")
        except Exception as e:
            print(f"[pred_vs_truth] Warning: could not generate pred-vs-truth plot for validate_equation: {e}")


if __name__ == "__main__":
    main()