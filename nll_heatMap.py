#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 28 21:50:00 2025

@author: ronteichner
"""

import pickle
import pandas as pd

sizer_mechanism = False
if sizer_mechanism:
    data = pickle.load(open('sizer_Mechanism_sizerEst_detailedResSingleLineage100_.pt.pt', 'rb'))
    
    gtDict = data['gtDict']
    sizer_est_dict = data['sizer_est_dict']
    nll_df = data['df']
    nll_df.to_csv('sizer_Mechanism_nll_df_full_sizer.csv')
    
    data = pickle.load(open('sizer_Mechanism_adderEst_detailedResSingleLineage100_.pt.pt', 'rb'))
    
    gtDict = data['gtDict']
    adder_est_dict = data['adder_est_dict']
    nll_df = data['df']
    nll_df.to_csv('sizer_Mechanism_nll_df_full_adder.csv')
else:
    data = pickle.load(open('adder_Mechanism_sizerEst_detailedResSingleLineage100_.pt', 'rb'))
    
    gtDict = data['gtDict']
    sizer_est_dict = data['sizer_est_dict']
    nll_df = data['df']
    nll_df.to_csv('adder_Mechanism_nll_df_full_sizer.csv')
    
    data = pickle.load(open('adder_Mechanism_adderEst_detailedResSingleLineage100_.pt', 'rb'))
    
    gtDict = data['gtDict']
    adder_est_dict = data['adder_est_dict']
    nll_df = data['df']
    nll_df.to_csv('adder_Mechanism_nll_df_full_adder.csv')


# analyze_theta_u_profiles.py
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------
# Configuration
# -------------------------
CSV_PATH = Path("nll_df_full.csv")
OUT_DIR = Path(".")               # change if you want a subfolder
MAKE_HEATMAPS = True              # set False if you only want 1D profiles
DPI = 300
DELTA_NLL_95 = 1.92               # 95% profile-LR cutoff for 1 dof

plt.rcParams.update({
    "pdf.fonttype": 42,           # editable text in Illustrator
    "ps.fonttype": 42,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12
})

# -------------------------
# Load and clean
# -------------------------
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip() for c in df.columns]  # make sure headers have no trailing spaces

# Basic checks
required = {"mu_u", "sigma_u", "tau_u", "nll"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# -------------------------
# Global MLE
# -------------------------
i_min = df["nll"].idxmin()
mle = df.loc[i_min, ["mu_u", "sigma_u", "tau_u", "nll"]].to_dict()
nll_star = float(mle["nll"])  # minimum NLL
thr_95 = nll_star + DELTA_NLL_95

# -------------------------
# Helper: profile + 95% CI via linear interpolation
# -------------------------
def profile_curve_and_ci(df: pd.DataFrame, param: str, delta_nll=DELTA_NLL_95):
    """Return (profile_df, ci_low, ci_high) for param \in {'mu_u','sigma_u','tau_u'}."""
    prof = df.groupby(param)["nll"].min().reset_index().sort_values(param) # That one-liner builds the profile likelihood for a chosen parameter by taking, for each unique value of that parameter, the minimum NLL across all the other parameters—then it formats the result so it’s easy to plot. 
    x = prof[param].values
    y = prof["nll"].values

    # locate crossings with NLL* + delta
    target = nll_star + delta_nll
    k = y.argmin()

    def interp_cross(x1, y1, x2, y2, target):
        if y2 == y1:
            return 0.5 * (x1 + x2)
        t = (target - y1) / (y2 - y1)
        return x1 + t * (x2 - x1)

    # left crossing
    ci_lo = None
    for i in range(k, 0, -1):
        if (y[i] - target) * (y[i - 1] - target) <= 0:
            ci_lo = interp_cross(x[i - 1], y[i - 1], x[i], y[i], target)
            break

    # right crossing
    ci_hi = None
    for i in range(k, len(x) - 1):
        if (y[i] - target) * (y[i + 1] - target) <= 0:
            ci_hi = interp_cross(x[i], y[i], x[i + 1], y[i + 1], target)
            break

    out = prof.copy()
    out["is_mle_line"] = out[param] == df.loc[df["nll"].idxmin(), param]
    return out, ci_lo, ci_hi

# -------------------------
# Compute profiles + CIs
# -------------------------
prof_mu, ci_mu_lo, ci_mu_hi = profile_curve_and_ci(df, "mu_u")
prof_sigma, ci_sigma_lo, ci_sigma_hi = profile_curve_and_ci(df, "sigma_u")
prof_tau, ci_tau_lo, ci_tau_hi = profile_curve_and_ci(df, "tau_u")

# -------------------------
# Plotting utilities
# -------------------------
def plot_profile(prof_df, param, mle_val, thr, ci_lo, ci_hi, fname_base):
    x = prof_df[param].values
    y = prof_df["nll"].values

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    ax.plot(x, y, "o-", lw=1.7, ms=3.5, color="#1f77b4")
    ax.axhline(thr, color="crimson", ls="--", lw=1.2, label=r"$\text{NLL}_\min + 1.92$")
    ax.axvline(mle_val, color="k", ls=":", lw=1.0, label=f"MLE {param}={mle_val:.4g}")

    if ci_lo is not None and ci_hi is not None:
        ax.axvspan(ci_lo, ci_hi, color="orange", alpha=0.2, label="95% profile CI")
        ax.plot([ci_lo, ci_hi], [thr, thr], "|", color="crimson", ms=10, mew=1.2)

    ax.set_xlabel(param.replace("_", r"\_"))
    ax.set_ylabel("Negative log-likelihood")
    ax.set_title(f"Profile in {param}")
    ax.legend(frameon=False)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{fname_base}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

plot_profile(prof_mu,    "mu_u",    mle["mu_u"],    thr_95, ci_mu_lo,    ci_mu_hi,    "profile_mu")
plot_profile(prof_sigma, "sigma_u", mle["sigma_u"], thr_95, ci_sigma_lo, ci_sigma_hi, "profile_sigma")
plot_profile(prof_tau,   "tau_u",   mle["tau_u"],   thr_95, ci_tau_lo,   ci_tau_hi,   "profile_tau")

# -------------------------
# Optional: 2D heatmaps around the MLE
# -------------------------
def heatmap(df, xcol, ycol, fname_base, vmax=None):
    # pivot to dense grid; we assume a rectilinear grid in CSV
    piv = df.pivot_table(index=ycol, columns=xcol, values="nll", aggfunc="min")
    X = np.array(piv.columns)
    Y = np.array(piv.index)
    Z = piv.values
    
    plt.hist(Z.flatten(), bins=100, cumulative=True, density=True, histtype='step', linewidth=2)
    plt.xlabel("Negative Log-Likelihood (NLL)")
    plt.ylabel("Empirical CDF")
    plt.title("Empirical CDF of NLL values")
    plt.grid(True)
    plt.show()

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    im = ax.pcolormesh(X, Y, Z, shading="auto", cmap="viridis")
    if vmax is None:
        vmax = np.quantile(Z, 90/100)
    if vmax is not None:
        im.set_clim(vmin=np.nanmin(Z), vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, label="NLL")
    ax.set_xlabel(xcol.replace("_", r"\_"))
    ax.set_ylabel(ycol.replace("_", r"\_"))
    ax.set_title(f"NLL grid: {ycol} vs {xcol}")
    # mark the MLE
    ax.plot(mle[xcol], mle[ycol], "r*", ms=12, mew=1.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{fname_base}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

if MAKE_HEATMAPS:
    heatmap(df, "sigma_u", "tau_u", "heatmap_tau_sigma")
    heatmap(df, "mu_u", "tau_u",   "heatmap_tau_mu")
    heatmap(df, "mu_u", "sigma_u",   "heatmap_sigma_mu")

# -------------------------
# Print + save summary
# -------------------------
summary = {
    "global_mle": {
        "mu_u": float(mle["mu_u"]),
        "sigma_u": float(mle["sigma_u"]),
        "tau_u": float(mle["tau_u"]),
        "nll": float(mle["nll"]),
    },
    "profile_95pct": {
        "mu_u": [None if ci_mu_lo is None else float(ci_mu_lo),
                 None if ci_mu_hi is None else float(ci_mu_hi)],
        "sigma_u": [None if ci_sigma_lo is None else float(ci_sigma_lo),
                    None if ci_sigma_hi is None else float(ci_sigma_hi)],
        "tau_u": [None if ci_tau_lo is None else float(ci_tau_lo),
                  None if ci_tau_hi is None else float(ci_tau_hi)],
    },
    "cutoff_delta_nll": DELTA_NLL_95
}
print(json.dumps(summary, indent=2))
(Path("profile_summary.json")).write_text(json.dumps(summary, indent=2))
print("\nSaved profile plots and (if enabled) heatmaps.")

####################
# contour_profiles.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2

# -------------------------
# I/O
# -------------------------
CSV_PATH = Path("nll_df_full.csv")
OUT_DIR  = Path(".")
OUT_DIR.mkdir(exist_ok=True, parents=True)

# -------------------------
# Load, clean, and MLE
# -------------------------
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip() for c in df.columns]

# Global MLE from the grid
imin = df["nll"].idxmin()
MLE = df.loc[imin, ["mu_u","sigma_u","tau_u","nll"]].to_dict()
nll_star = float(MLE["nll"])

print("Global MLE (from grid):", MLE)

# -------------------------
# ΔNLL contour levels for 2-parameter joint regions
# (2*ΔNLL ~ χ²_{df=2}  ⇒  ΔNLL = χ²/2)
# -------------------------
probs   = [0.683, 0.90, 0.95, 0.99]
levels  = chi2.ppf(probs, df=2) / 2.0
labels  = [f"{int(p*100)}%" for p in probs]     # ["68%", "90%", "95%", "99%"]

# -------------------------
# Make 2D profiled surface and plot contours
# -------------------------
def make_contour(df, xcol, ycol, fname_base, xscale="linear", yscale="linear"):
    """
    Build a 2D grid over (xcol, ycol) by profiling out the remaining parameter (min NLL),
    then plot ΔNLL contours at the canonical LR cutoffs for 2 dof.
    """
    # Profile over the third parameter by taking min NLL within each (x, y) cell
    piv = df.pivot_table(index=ycol, columns=xcol, values="nll", aggfunc="min")  # rows=y, cols=x
    X = np.asarray(piv.columns, dtype=float)      # unique x values (sorted)
    Y = np.asarray(piv.index,   dtype=float)      # unique y values (sorted)
    Z = piv.values                                # NLL(x,y), profiled over the third parameter

    # ΔNLL relative to the global minimum
    dZ = Z - nll_star

    # Plot
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    CS = ax.contour(X, Y, dZ, levels=levels, colors=["#2ca02c","#ff7f0e","#d62728","#9467bd"],
                    linewidths=1.8)
    # Nice contour labels
    fmt = {lev: f"ΔNLL={lev:.2f} ({lab})" for lev, lab in zip(levels, labels)}
    ax.clabel(CS, CS.levels, inline=True, fmt=fmt, fontsize=9)

    # Mark the MLE (projected into this plane)
    ax.plot(MLE[xcol], MLE[ycol], marker="*", ms=12, color="crimson", mec="k", mew=0.6,
            label="Global MLE")

    # Axes, scales, cosmetics
    ax.set_xlabel(xcol.replace("_", r"\_"))
    ax.set_ylabel(ycol.replace("_", r"\_"))
    if xscale != "linear": ax.set_xscale(xscale)
    if yscale != "linear": ax.set_yscale(yscale)

    ax.set_title(f"ΔNLL contours (profiled over the third parameter)\n"
                 f"{ycol} vs {xcol}")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    for ext in ("pdf","png"):
        fig.savefig(OUT_DIR / f"{fname_base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

# -------------------------
# Produce three contour figures
# -------------------------
# 1) tau_u vs sigma_u (often useful; optional log-x for tau if you want)
make_contour(df, xcol="sigma_u", ycol="tau_u",
             fname_base="contour_tau_vs_sigma",
             xscale="linear", yscale="linear")  # set yscale="log" if tau grid is wide

# 2) tau_u vs mu_u
make_contour(df, xcol="mu_u",    ycol="tau_u",
             fname_base="contour_tau_vs_mu",
             xscale="linear", yscale="linear")

# 3) sigma_u vs mu_u
make_contour(df, xcol="mu_u",    ycol="sigma_u",
             fname_base="contour_sigma_vs_mu",
             xscale="linear", yscale="linear")

print("Saved contour figures: contour_tau_vs_sigma.*, contour_tau_vs_mu.*, contour_sigma_vs_mu.*")
###################
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def make_contour_delta1(
    df,
    xcol,
    ycol,
    nll_star,
    mle_dict,
    fname_base,
    xscale="linear",
    yscale="linear",
    delta_step=1.0,
    max_delta=None,    # e.g., 10.0 to cap the outermost contour
    n_levels=None,     # alternatively, set a fixed number of levels (overrides max_delta)
    cmap_lines=("tab:blue","tab:orange","tab:green","tab:red","tab:purple",
                "tab:brown","tab:pink","tab:gray","tab:olive","tab:cyan"),
    linewidth=1.0
):
    """
    Build a ΔNLL surface (profiled over the third parameter) and plot contour lines
    spaced by delta_step in ΔNLL. Each contour is labeled with absolute NLL (NLL* + Δ).

    Parameters
    ----------
    df : DataFrame with columns [mu_u, sigma_u, tau_u, nll]
    xcol, ycol : str, the parameters to plot on x and y axes
    nll_star : float, global minimum NLL
    mle_dict : dict, e.g. {'mu_u':..., 'sigma_u':..., 'tau_u':..., 'nll':...}
    fname_base : str, output file base name (pdf/png saved)
    xscale, yscale : 'linear' or 'log'
    delta_step : float, spacing of ΔNLL contours
    max_delta : float or None, cap the largest ΔNLL contour drawn
    n_levels : int or None, number of ΔNLL levels starting at delta_step
    cmap_lines : tuple of color strings for cycling contour colors
    linewidth : float, line width of contour lines
    """
    # Profile over the third parameter via min across duplicates:
    piv = df.pivot_table(index=ycol, columns=xcol, values="nll", aggfunc="min")
    X = np.asarray(piv.columns, dtype=float)    # unique x values
    Y = np.asarray(piv.index,   dtype=float)    # unique y values
    Z = piv.values                              # absolute NLL
    dZ = np.ma.masked_invalid(Z - nll_star)     # ΔNLL surface (mask NaNs if any)

    # Decide contour levels in ΔNLL:
    # Compute the maximum finite ΔNLL on the grid
    if np.ma.is_masked(dZ):
        max_dZ = float(dZ.max())
    else:
        max_dZ = float(np.nanmax(dZ))

    if max_delta is not None:
        max_dZ = min(max_dZ, float(max_delta))

    if n_levels is not None:
        # Δ = step, 2*step, ..., n_levels*step, truncated at max_dZ
        levels = delta_step * np.arange(1, n_levels + 1, dtype=float)
        levels = levels[levels <= max_dZ + 1e-12]
    else:
        # Δ = step, 2*step, ..., floor(max_dZ)
        top = np.floor(max_dZ)
        if top < 1:
            # Ensure at least one line if max_dZ is small but positive
            top = 1.0
        levels = delta_step * np.arange(1, int(top) + 1, dtype=float)

    if levels.size == 0:
        print(f"[make_contour_delta1] No positive ΔNLL levels found for {fname_base}. Skipping.")
        return

    # Build label formatter: show ABSOLUTE NLL on the lines (no percentages)
    fmt = {lev: f"NLL={nll_star + lev:.2f}" for lev in levels}

    # Cycle colors if user passed a tuple
    colors = [cmap_lines[i % len(cmap_lines)] for i in range(len(levels))]

    # Plot
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    CS = ax.contour(
        X, Y, dZ, levels=levels,
        colors=colors, linewidths=linewidth
    )
    ax.clabel(CS, CS.levels, inline=True, fmt=fmt, fontsize=9)

    # Mark the MLE (projected into this plane)
    ax.plot(
        mle_dict.get(xcol, np.nan), mle_dict.get(ycol, np.nan),
        marker="*", ms=12, color="crimson", mec="k", mew=0.6, label="Global MLE"
    )

    # Axes and scales
    ax.set_xlabel(xcol.replace("_", r"\_"))
    ax.set_ylabel(ycol.replace("_", r"\_"))
    if xscale != "linear": ax.set_xscale(xscale)
    if yscale != "linear": ax.set_yscale(yscale)

    ax.set_title(f"ΔNLL contours (1-step), labels are absolute NLL\n{ycol} vs {xcol}")
    ax.legend(frameon=False, loc="best")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(f"{fname_base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

# Assuming you already computed:
# - df (full grid)
# - MLE = df.loc[df['nll'].idxmin(), ['mu_u','sigma_u','tau_u','nll']].to_dict()
# - nll_star = float(MLE['nll'])

# 1) τ_u vs σ_u
make_contour_delta1(
    df, xcol="sigma_u", ycol="tau_u",
    nll_star=nll_star, mle_dict=MLE,
    fname_base="contour_tau_vs_sigma_delta1",
    xscale="linear", yscale="linear",   # set yscale="log" if you prefer
    delta_step=1.0, max_delta=10.0      # draw Δ=1,2,...,10 (cap at available)
)

# 2) τ_u vs μ_u
make_contour_delta1(
    df, xcol="mu_u", ycol="tau_u",
    nll_star=nll_star, mle_dict=MLE,
    fname_base="contour_tau_vs_mu_delta1",
    delta_step=1.0, max_delta=10.0
)

# 3) σ_u vs μ_u
make_contour_delta1(
    df, xcol="mu_u", ycol="sigma_u",
    nll_star=nll_star, mle_dict=MLE,
    fname_base="contour_sigma_vs_mu_delta1",
    delta_step=1.0, max_delta=10.0
)