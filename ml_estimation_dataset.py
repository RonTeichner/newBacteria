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

from ml_estimation_dataset_algorithm import (
    _safe_name,
    ALL_MECHANISMS,
    SurrogateGengamma,
    SurrogateGamma,
    SurrogateGaussian,
    SurrogateLogNormal,
    SurrogateLassoLogNormal,
    SurrogateGengammaOLS,
    load_observations_and_gt,
    normalize_dataset,
    lineage_tensors,
    loglik_dataset,
    per_cell_contribs_for_lineage,
    fit_theta_mle_dataset,
    fit_lfc_mle_dataset,
    presample_seeds_dataset,
    deduce_theta_bounds,
    infer_truth_from_name,
    _try_dataset_gt,
    _lfc_per_cell_contribs,
    fptd_ll_dataset,
    gamma_ll_dataset,
    gaussian_ll_dataset,
    lognormal_ll_dataset,
    gengamma_ols_ll_dataset,
    lognormal_lasso_C_ll_dataset,
    lognormal_reduced_ll_dataset,
    fptd_loglik_per_cell,
    gamma_loglik_per_cell,
    gaussian_loglik_per_cell,
    gengamma_ols_loglik_per_cell,
    lognormal_loglik_per_cell,
    lognormal_lasso_C_loglik_per_cell,
    lognormal_reduced_loglik_per_cell,
    fit_baseline_gengamma,
    baseline_loglik_per_cell,
    baseline_ll_dataset,
)

from ml_estimation_dataset_plotting import (
    plot_ml_summary_from_csv,
    _plot_cell_ll_distributions,
    _plot_theta_u_scatter_pairs_lineage,
    _plot_gt_vs_mle_lineage,
    plot_per_cell_ll_distributions_dataset_level,
    plot_per_cell_ll_overlay_dataset_level,
    plot_per_cell_ll_ratio_distributions_dataset_level,
    plot_per_cell_ll_ratio_with_dataset_curves_dataset_level,
    plot_theta_u_scatter_pairs_dataset_level,
    plot_gt_vs_hat_theta_u_dataset_level_if_identical_gt,
    plot_pooled_dataset_overview,
    plot_pooled_dataset_overview_physical,
    plot_loglik_contours_around_mle_per_dataset,
    plot_model_comparison,
)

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
    ap.add_argument("--fptd-cell-split", default=None, help="Path to cell_split.csv from FPTD training. When provided, FPTD LL is computed only on validation cells.")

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
                    help="Lower percentile cut: per-cell LLs below this percentile are excluded from the dataset-level objective. "
                         "E.g. 15.0 means the bottom 15%% of cells are dropped and the mean of the top 85%% is used.")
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
        "--fix-mu-sizer",
        type=float,
        default=None,
        help=(
            "When provided, the MLE optimization for sizer fixes mu "
            "to the given value and optimizes only over tau and sigma. "
            "Example: --fix-mu-sizer 1.0 fixes mu=1.0 for sizer. "
            "Default: None (optimize over all three: mu, tau, sigma)."
        ),
    )
    ap.add_argument(
        "--fix-mu-adder",
        type=float,
        default=None,
        help=(
            "When provided, the MLE optimization for adder fixes mu "
            "to the given value and optimizes only over tau and sigma. "
            "Example: --fix-mu-adder 0.5 fixes mu=0.5 for adder. "
            "Default: None (optimize over all three: mu, tau, sigma)."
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
    ap.add_argument(
        "--out-cell-ll-baseline",
        default=None,
        help=(
            "Output CSV for per-cell log-likelihood under the baseline model "
            "(default: <outdirName>/ml_per_lineage_cell_ll_baseline.csv). "
            "Only written when --perLineage is active and 'baseline' is in active mechanisms."
        ),
    )
    ap.add_argument(
        "--precomputed_csv",
        type=str,
        default=None,
        help=(
            "Path to a CSV file containing pre-computed MLE solutions. "
            "When provided, the MLE optimizations for sizer, adder, and/or lfc are skipped "
            "for any dataset whose name matches a row in this CSV. "
            "The CSV must have a 'dataset' column and the relevant parameter columns: "
            "mu_hat_sizer, tau_hat_sizer, sigma_hat_sizer (for sizer), "
            "mu_hat_adder, tau_hat_adder, sigma_hat_adder (for adder), "
            "beta_hat_lfc, sigma2_zeta_hat_lfc (for lfc). "
            "If a dataset is not found or required columns are missing/NaN, "
            "optimization runs normally as a fallback."
        ),
    )
    
    ap.add_argument(
        "--ll-stats-json",
        default="ml_ll_statistics.json",
        help="Output filename for the ll_* column statistical summary JSON. Placed inside --outdirName.",
    )
    ap.add_argument(
        "--skip-heavy-plots",
        action="store_true",
        default=False,
        help=(
            "Skip expensive figure-generation steps that are not needed for core results: "
            "per-dataset overview plots, per-cell LL distribution plots, LL-ratio plots, "
            "LL contour plots, and per-lineage overlay figures. "
            "The POOLED figures (gt_vs_hat_theta_u, per_cell_ll_pdf_cdf_overlay_core4) "
            "and the scatter-pair / summary plots are still produced."
        ),
    )
    args = ap.parse_args()
    args.synth_stats_csv = args.out

    active_mechanisms = set(args.mechanisms) if args.mechanisms is not None else set(ALL_MECHANISMS)

    # --- precomputed CSV lookup ---
    precomputed_lookup: dict = {}
    precomputed_first_row = None
    if args.precomputed_csv is not None:
        try:
            _precomp_df = pd.read_csv(args.precomputed_csv)
            if "dataset" in _precomp_df.columns:
                for _, _row in _precomp_df.iterrows():
                    _key = str(_row["dataset"]).strip()
                    precomputed_lookup[_key] = _row
                if precomputed_lookup:
                    precomputed_first_row = next(iter(precomputed_lookup.values()))
                print(f"[precomputed_csv] Loaded {len(precomputed_lookup)} rows from {args.precomputed_csv}")
            else:
                print(f"[precomputed_csv] WARNING: CSV '{args.precomputed_csv}' has no 'dataset' column; precomputed lookup disabled.")
        except Exception as _e_precomp:
            print(f"[precomputed_csv] WARNING: Could not load precomputed CSV '{args.precomputed_csv}': {_e_precomp}; running all optimizations.")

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
    if args.out_cell_ll_baseline is None:
        args.out_cell_ll_baseline = os.path.join(plot_save_dir, "ml_per_lineage_cell_ll_baseline.csv")

    # Build val_cells lookup from cell_split.csv if provided
    # Structure: {csv_dataset_name: {lineage_idx: set(cell_indices)}}
    _fptd_val_cells_by_ds: dict | None = None
    if getattr(args, "fptd_cell_split", None) and os.path.exists(args.fptd_cell_split):
        _split_df = pd.read_csv(args.fptd_cell_split)
        _val_df = _split_df[_split_df["split"] == "val"]
        _fptd_val_cells_by_ds = {}
        for _, _row in _val_df.iterrows():
            _ds_key = str(_row["dataset"])
            _lid_key = int(_row["lineage_idx"])
            _fptd_val_cells_by_ds.setdefault(_ds_key, {}).setdefault(_lid_key, set()).add(int(_row["cell_idx"]))
        print(f"[FPTD val-only] Loaded cell split from {args.fptd_cell_split}; FPTD LL restricted to val cells.")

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
    if not args.skip_heavy_plots:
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
    bounds_all = {
        "sizer": {"mu": (0.92, 1.08), "tau": (0.06, 7.9), "sigma": (0.06, 0.49)},
        "adder": {"mu": (0.42, 0.63), "tau": (0.06, 7.9), "sigma": (0.06, 0.49)},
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

                # Resolve val_cells for this dataset (matched by CSV key appearing in ds_path)
                _val_cells_this_ds: dict | None = None
                if _fptd_val_cells_by_ds is not None:
                    for _csv_key, _lin_dict in _fptd_val_cells_by_ds.items():
                        if _csv_key in ds_path:
                            _val_cells_this_ds = _lin_dict
                            break
    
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
                        "ll_baseline": np.nan,
                        "baseline_a": np.nan,
                        "baseline_c": np.nan,
                        "baseline_scale": np.nan,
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
                # Check precomputed lookup for this dataset
                _ds_key = str(ds_display).strip()
                _precomp_row = precomputed_lookup.get(_ds_key) if precomputed_lookup else None
                if precomputed_lookup and _precomp_row is None:
                    if precomputed_first_row is not None:
                        print(f"[precomputed_csv] Dataset '{_ds_key}' not found in precomputed CSV; using first row parameters as fallback.")
                        _precomp_row = precomputed_first_row
                    else:
                        print(f"[precomputed_csv] Dataset '{_ds_key}' not found in precomputed CSV; no fallback row available.")

                if "sizer" in active_mechanisms:
                    _sizer_bypassed = False
                    if _precomp_row is not None:
                        try:
                            _mu_s = float(_precomp_row.get("mu_hat_sizer", np.nan))
                            _tau_s = float(_precomp_row.get("tau_hat_sizer", np.nan))
                            _sig_s = float(_precomp_row.get("sigma_hat_sizer", np.nan))
                            if np.isfinite(_mu_s) and np.isfinite(_tau_s) and np.isfinite(_sig_s) and _tau_s > 0 and _sig_s > 0:
                                print(f"[precomputed_csv] Using precomputed sizer MLE for dataset '{_ds_key}': mu={_mu_s}, tau={_tau_s}, sigma={_sig_s}")
                                _dev_s = lineages[0]["xb"].device
                                _dtype_s = torch.get_default_dtype()
                                _mu_t = torch.tensor(_mu_s, device=_dev_s, dtype=_dtype_s)
                                _tau_t = torch.tensor(_tau_s, device=_dev_s, dtype=_dtype_s)
                                _sig_t = torch.tensor(_sig_s, device=_dev_s, dtype=_dtype_s)
                                with torch.no_grad():
                                    _ll_s = loglik_dataset((_mu_t, _tau_t, _sig_t), "sizer", lineages, sur_sizer, batch_size=int(args.batch_size), percentile=args.ll_percentile)
                                    ll_s = float(_ll_s.detach().cpu())
                                th_s = (_mu_s, _tau_s, _sig_s)
                                _sizer_bypassed = True
                            else:
                                print(f"[precomputed_csv] WARNING: precomputed sizer values for dataset '{_ds_key}' are not valid (NaN or non-positive); skipping MLE optimization.")
                        except (KeyError, ValueError, TypeError) as _e_pc_s:
                            print(f"[precomputed_csv] WARNING: Could not read precomputed sizer values for dataset '{_ds_key}' ({_e_pc_s}); skipping MLE optimization.")
                    if not _sizer_bypassed:
                        if args.precomputed_csv is None:
                            ll_s, th_s = fit_theta_mle_dataset(
                                lineages, "sizer", sur_sizer, bounds_all["sizer"],
                                steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                                restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                                rng=rng, verbose=args.verbose, batch_size=int(args.batch_size), percentile=args.ll_percentile,
                                fix_mu=args.fix_mu_sizer,
                            )
                        else:
                            ll_s, th_s = np.nan, None
                else:
                    ll_s, th_s = np.nan, None

                if "adder" in active_mechanisms:
                    _adder_bypassed = False
                    if _precomp_row is not None:
                        try:
                            _mu_a = float(_precomp_row.get("mu_hat_adder", np.nan))
                            _tau_a = float(_precomp_row.get("tau_hat_adder", np.nan))
                            _sig_a = float(_precomp_row.get("sigma_hat_adder", np.nan))
                            if np.isfinite(_mu_a) and np.isfinite(_tau_a) and np.isfinite(_sig_a) and _tau_a > 0 and _sig_a > 0:
                                print(f"[precomputed_csv] Using precomputed adder MLE for dataset '{_ds_key}': mu={_mu_a}, tau={_tau_a}, sigma={_sig_a}")
                                _dev_a = lineages[0]["xb"].device
                                _dtype_a = torch.get_default_dtype()
                                _mu_at = torch.tensor(_mu_a, device=_dev_a, dtype=_dtype_a)
                                _tau_at = torch.tensor(_tau_a, device=_dev_a, dtype=_dtype_a)
                                _sig_at = torch.tensor(_sig_a, device=_dev_a, dtype=_dtype_a)
                                with torch.no_grad():
                                    _ll_a = loglik_dataset((_mu_at, _tau_at, _sig_at), "adder", lineages, sur_adder, batch_size=int(args.batch_size), percentile=args.ll_percentile)
                                    ll_a = float(_ll_a.detach().cpu())
                                th_a = (_mu_a, _tau_a, _sig_a)
                                _adder_bypassed = True
                            else:
                                print(f"[precomputed_csv] WARNING: precomputed adder values for dataset '{_ds_key}' are not valid (NaN or non-positive); skipping MLE optimization.")
                        except (KeyError, ValueError, TypeError) as _e_pc_a:
                            print(f"[precomputed_csv] WARNING: Could not read precomputed adder values for dataset '{_ds_key}' ({_e_pc_a}); skipping MLE optimization.")
                    if not _adder_bypassed:
                        if args.precomputed_csv is None:
                            ll_a, th_a = fit_theta_mle_dataset(
                                lineages, "adder", sur_adder, bounds_all["adder"],
                                steps=args.steps, lr=args.lr, lbfgs_steps=args.lbfgs_steps,
                                restarts=args.restarts, presample=args.presample, presample_topk=args.presample_topk,
                                rng=rng, verbose=args.verbose, batch_size=int(args.batch_size), percentile=args.ll_percentile,
                                fix_mu=args.fix_mu_adder,
                            )
                        else:
                            ll_a, th_a = np.nan, None
                else:
                    ll_a, th_a = np.nan, None

                if "lfc" in active_mechanisms:
                    _lfc_bypassed = False
                    if _precomp_row is not None:
                        try:
                            _beta_lfc = float(_precomp_row.get("beta_hat_lfc", np.nan))
                            _sigma2_lfc = float(_precomp_row.get("sigma2_zeta_hat_lfc", np.nan))
                            if np.isfinite(_beta_lfc) and np.isfinite(_sigma2_lfc) and _sigma2_lfc > 0:
                                print(f"[precomputed_csv] Using precomputed lfc MLE for dataset '{_ds_key}': beta={_beta_lfc}, sigma2_zeta={_sigma2_lfc}")
                                _contribs_lfc = _lfc_per_cell_contribs(lineages, _beta_lfc, _sigma2_lfc)
                                _fin_lfc = _contribs_lfc[np.isfinite(_contribs_lfc)]
                                if len(_fin_lfc) > 0:
                                    _thresh_lfc = np.percentile(_fin_lfc, args.ll_percentile)
                                    _above_lfc = _fin_lfc[_fin_lfc > _thresh_lfc]
                                    ll_lfc = float(np.mean(_above_lfc)) if len(_above_lfc) > 0 else -1e30
                                else:
                                    ll_lfc = -1e30
                                th_lfc = (_beta_lfc, _sigma2_lfc)
                                _lfc_bypassed = True
                            else:
                                print(f"[precomputed_csv] WARNING: precomputed lfc values for dataset '{_ds_key}' are not valid (NaN or non-positive sigma2_zeta); skipping MLE optimization.")
                        except (KeyError, ValueError, TypeError) as _e_pc_lfc:
                            print(f"[precomputed_csv] WARNING: Could not read precomputed lfc values for dataset '{_ds_key}' ({_e_pc_lfc}); skipping MLE optimization.")
                    if not _lfc_bypassed:
                        if args.precomputed_csv is None:
                            ll_lfc, th_lfc = fit_lfc_mle_dataset(lineages, bounds_lfc=bounds_all["lfc"], percentile=args.ll_percentile)
                        else:
                            ll_lfc, th_lfc = np.nan, None
                else:
                    ll_lfc, th_lfc = np.nan, None

                # FPTD model — no optimization needed
                ll_fptd = np.nan
                if sur_fptd_main is not None:
                    _f_vals = np.concatenate([lin["f"].cpu().numpy() for lin in lineages])
                    if np.all(~np.isfinite(_f_vals)):
                        print(f"  [FPTD] Dataset {ds_display}: f is all NaN — skipping FPTD")
                    else:
                        ll_fptd = fptd_ll_dataset(lineages, sur_fptd_main, percentile=args.ll_percentile, val_cells=_val_cells_this_ds)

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

                # --- Baseline: fit generalized-gamma to empirical T distribution of this dataset ---
                ll_baseline = np.nan
                baseline_params_ds = None
                if "baseline" in active_mechanisms:
                    _baseline_loaded = False
                    if _precomp_row is not None:
                        try:
                            _bl_a = float(_precomp_row.get("baseline_a", np.nan))
                            _bl_c = float(_precomp_row.get("baseline_c", np.nan))
                            _bl_sc = float(_precomp_row.get("baseline_scale", np.nan))
                            if np.isfinite(_bl_a) and np.isfinite(_bl_c) and np.isfinite(_bl_sc) and _bl_a > 0 and _bl_c > 0 and _bl_sc > 0:
                                baseline_params_ds = (_bl_a, _bl_c, _bl_sc)
                                _baseline_loaded = True
                                print(f"[precomputed_csv] Using precomputed baseline params for dataset '{_ds_key}': a={_bl_a}, c={_bl_c}, scale={_bl_sc}")
                            else:
                                print(f"[precomputed_csv] baseline params not found for dataset '{_ds_key}'; fitting fresh.")
                        except Exception:
                            print(f"[precomputed_csv] baseline params not found for dataset '{_ds_key}'; fitting fresh.")
                    if not _baseline_loaded:
                        baseline_params_ds = fit_baseline_gengamma(lineages)
                    if baseline_params_ds is not None:
                        ll_baseline = baseline_ll_dataset(lineages, baseline_params_ds, percentile=args.ll_percentile)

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
                ok_baseline = (baseline_params_ds is not None) and np.isfinite(ll_baseline) and (ll_baseline > -1e20)
                if ok_baseline:
                    valid_lls["baseline"] = ll_baseline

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
                    "ll_baseline": ll_baseline,
                    "baseline_a": (baseline_params_ds[0] if baseline_params_ds is not None else np.nan),
                    "baseline_c": (baseline_params_ds[1] if baseline_params_ds is not None else np.nan),
                    "baseline_scale": (baseline_params_ds[2] if baseline_params_ds is not None else np.nan),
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
                _ll_baseline_str = f"{ll_baseline:.3f}" if np.isfinite(ll_baseline) else str(ll_baseline)
                print(f"Dataset prediction: pred={pred}, log_r={log_r}, ll_s={ll_s:.3f}, ll_a={ll_a:.3f}, ll_lfc={ll_lfc:.3f}, ll_fptd={_ll_fptd_str}, ll_gamma={_ll_gamma_str}, ll_gaussian={_ll_gaussian_str}, ll_lognormal={_ll_lognormal_str}, ll_lognormal_lasso_C={_ll_lognormal_lasso_C_str}, ll_lognormal_ols_C={_ll_lognormal_ols_C_str}, ll_lognormal_reduced={_ll_lognormal_reduced_str}, ll_gengamma_ols={_ll_gengamma_ols_str}, ll_baseline={_ll_baseline_str}")
    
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

            # Compute ll_* statistics from the synth-stats CSV
            _synth_csv = args.synth_stats_csv
            if not os.path.isabs(_synth_csv) and not os.path.exists(_synth_csv):
                _synth_csv_candidate = os.path.join(plot_save_dir, _synth_csv)
                if os.path.exists(_synth_csv_candidate):
                    _synth_csv = _synth_csv_candidate
            if os.path.exists(_synth_csv):
                try:
                    _ll_stats = compute_ll_statistics(_synth_csv)
                    # Always place the JSON inside plot_save_dir (basename strips any user-supplied directory)
                    _ll_stats_path = os.path.join(plot_save_dir, os.path.basename(args.ll_stats_json))
                    with open(_ll_stats_path, "w") as _f_ll:
                        json.dump(_ll_stats, _f_ll, indent=2)
                    print(f"Saved ll_* statistics to: {_ll_stats_path}")
                except Exception as _e_ll:
                    print(f"Warning: could not compute ll_* statistics from '{_synth_csv}': {_e_ll}")
            else:
                print(f"[ll-stats] CSV not found, skipping ll_* statistics: {_synth_csv}")

        else:
            # Compute ll_* statistics from the synth-stats CSV
            _synth_csv = args.synth_stats_csv
            if not os.path.isabs(_synth_csv) and not os.path.exists(_synth_csv):
                _synth_csv_candidate = os.path.join(plot_save_dir, _synth_csv)
                if os.path.exists(_synth_csv_candidate):
                    _synth_csv = _synth_csv_candidate
            if os.path.exists(_synth_csv):
                try:
                    _ll_stats = compute_ll_statistics(_synth_csv)
                    # Always place the JSON inside plot_save_dir (basename strips any user-supplied directory)
                    _ll_stats_path = os.path.join(plot_save_dir, os.path.basename(args.ll_stats_json))
                    with open(_ll_stats_path, "w") as _f_ll:
                        json.dump(_ll_stats, _f_ll, indent=2)
                    print(f"Saved ll_* statistics to: {_ll_stats_path}")
                except Exception as _e_ll:
                    print(f"Warning: could not compute ll_* statistics from '{_synth_csv}': {_e_ll}")
            else:
                print(f"[ll-stats] CSV not found, skipping ll_* statistics: {_synth_csv}")
            print(f"[dataset-level] Skipping MLE (summary exists): {args.summary}")

            # --- Baseline update in skip mode: always recompute ll_baseline and write all four columns ---
            if "baseline" in active_mechanisms and os.path.exists(args.out):
                _existing_df = pd.read_csv(args.out)
                print("[baseline] Skip mode: updating baseline columns in --out CSV (using precomputed params if available)...")
                _dev_bl = torch.device(args.device)
                _bl_a_list: List[float] = []
                _bl_c_list: List[float] = []
                _bl_sc_list: List[float] = []
                _bl_ll_list: List[float] = []
                # Build precomputed lookup for baseline params if --precomputed_csv was provided
                _skip_precomp_lookup = precomputed_lookup  # already built during arg parsing
                for _ds_path_bl, _ds_display_bl in zip(args.datasets, names):
                    _skip_bp = None
                    # Try to load from precomputed_csv first
                    if _skip_precomp_lookup:
                        _skip_key = str(_ds_display_bl).strip()
                        _skip_row = _skip_precomp_lookup.get(_skip_key)
                        if _skip_row is None and precomputed_first_row is not None:
                            print(f"[precomputed_csv] Dataset '{_skip_key}' not found in precomputed CSV for baseline; using first row as fallback.")
                            _skip_row = precomputed_first_row
                        if _skip_row is not None:
                            try:
                                _sk_a = float(_skip_row.get("baseline_a", np.nan))
                                _sk_c = float(_skip_row.get("baseline_c", np.nan))
                                _sk_sc = float(_skip_row.get("baseline_scale", np.nan))
                                if np.isfinite(_sk_a) and np.isfinite(_sk_c) and np.isfinite(_sk_sc) and _sk_a > 0 and _sk_c > 0 and _sk_sc > 0:
                                    _skip_bp = (_sk_a, _sk_c, _sk_sc)
                                    print(f"[precomputed_csv] Using precomputed baseline params for dataset '{_skip_key}': a={_sk_a}, c={_sk_c}, scale={_sk_sc}")
                                else:
                                    print(f"[precomputed_csv] baseline params not found for dataset '{_skip_key}'; fitting fresh.")
                            except Exception:
                                print(f"[precomputed_csv] baseline params not found for dataset '{_skip_key}'; fitting fresh.")
                    if _skip_bp is None:
                        try:
                            _obs_bl, _, _ = load_observations_and_gt(_ds_path_bl)
                            _obs_n_bl, _U0_bl, _T0_bl = normalize_dataset(_obs_bl)
                        except Exception as _e_bl:
                            print(f"[baseline] Cannot load {_ds_display_bl}: {_e_bl}")
                            _bl_a_list.append(np.nan)
                            _bl_c_list.append(np.nan)
                            _bl_sc_list.append(np.nan)
                            _bl_ll_list.append(np.nan)
                            continue
                        _lineages_bl = []
                        for _lid_bl in range(min(_obs_n_bl.shape[0], int(args.max_lineages))):
                            _lin_bl = lineage_tensors(_obs_n_bl[_lid_bl], device=_dev_bl, alpha_cap=float(args.alpha_cap))
                            if _lin_bl:
                                _lineages_bl.append(_lin_bl)
                        if not _lineages_bl:
                            _bl_a_list.append(np.nan)
                            _bl_c_list.append(np.nan)
                            _bl_sc_list.append(np.nan)
                            _bl_ll_list.append(np.nan)
                            continue
                        _skip_bp = fit_baseline_gengamma(_lineages_bl)
                        if _skip_bp is None:
                            _bl_a_list.append(np.nan)
                            _bl_c_list.append(np.nan)
                            _bl_sc_list.append(np.nan)
                            _bl_ll_list.append(np.nan)
                            continue
                        _lineages_for_ll = _lineages_bl
                    else:
                        # Need lineages for ll computation
                        try:
                            _obs_bl, _, _ = load_observations_and_gt(_ds_path_bl)
                            _obs_n_bl, _U0_bl, _T0_bl = normalize_dataset(_obs_bl)
                        except Exception as _e_bl:
                            print(f"[baseline] Cannot load {_ds_display_bl}: {_e_bl}")
                            _bl_a_list.append(_skip_bp[0])
                            _bl_c_list.append(_skip_bp[1])
                            _bl_sc_list.append(_skip_bp[2])
                            _bl_ll_list.append(np.nan)
                            continue
                        _lineages_for_ll = []
                        for _lid_bl in range(min(_obs_n_bl.shape[0], int(args.max_lineages))):
                            _lin_bl = lineage_tensors(_obs_n_bl[_lid_bl], device=_dev_bl, alpha_cap=float(args.alpha_cap))
                            if _lin_bl:
                                _lineages_for_ll.append(_lin_bl)
                        if not _lineages_for_ll:
                            _bl_a_list.append(_skip_bp[0])
                            _bl_c_list.append(_skip_bp[1])
                            _bl_sc_list.append(_skip_bp[2])
                            _bl_ll_list.append(np.nan)
                            continue
                    _bl_a_list.append(_skip_bp[0])
                    _bl_c_list.append(_skip_bp[1])
                    _bl_sc_list.append(_skip_bp[2])
                    _bl_ll_list.append(baseline_ll_dataset(_lineages_for_ll, _skip_bp, percentile=args.ll_percentile))
                _existing_df["baseline_a"] = _bl_a_list
                _existing_df["baseline_c"] = _bl_c_list
                _existing_df["baseline_scale"] = _bl_sc_list
                _existing_df["ll_baseline"] = _bl_ll_list
                _existing_df.to_csv(args.out, index=False)
                print(f"[baseline] Updated baseline_a/c/scale/ll_baseline in {args.out}")

            # --- Incremental baseline update for per-cell LL CSV ---
            if "baseline" in active_mechanisms and os.path.exists(args.out_cell_ll_dataset):
                _cell_df_bl = pd.read_csv(args.out_cell_ll_dataset)
                if "ll_cell_baseline" not in _cell_df_bl.columns:
                    print("[baseline] ll_cell_baseline column missing from cell LL CSV; recomputing...")
                    _dev_bl2 = torch.device(args.device)
                    _cell_bl_vals: List[float] = []
                    # We need to iterate over every row; the CSV is indexed by (dataset, lineage_idx, cell_idx).
                    # Strategy: fit baseline per dataset, then evaluate per cell.
                    _ds_params_cache: Dict[str, Optional[Tuple[float, float, float]]] = {}
                    for _ds_path_bl2, _ds_display_bl2 in zip(args.datasets, names):
                        # Try precomputed CSV first
                        _pc2_bp = None
                        if precomputed_lookup:
                            _pc2_key = str(_ds_display_bl2).strip()
                            _pc2_row = precomputed_lookup.get(_pc2_key)
                            if _pc2_row is not None:
                                try:
                                    _pc2_a = float(_pc2_row.get("baseline_a", np.nan))
                                    _pc2_c = float(_pc2_row.get("baseline_c", np.nan))
                                    _pc2_sc = float(_pc2_row.get("baseline_scale", np.nan))
                                    if np.isfinite(_pc2_a) and np.isfinite(_pc2_c) and np.isfinite(_pc2_sc) and _pc2_a > 0 and _pc2_c > 0 and _pc2_sc > 0:
                                        _pc2_bp = (_pc2_a, _pc2_c, _pc2_sc)
                                except Exception:
                                    pass
                        if _pc2_bp is not None:
                            _ds_params_cache[_ds_display_bl2] = _pc2_bp
                            continue
                        try:
                            _obs_bl2, _, _ = load_observations_and_gt(_ds_path_bl2)
                            _obs_n_bl2, _, _ = normalize_dataset(_obs_bl2)
                        except Exception:
                            _ds_params_cache[_ds_display_bl2] = None
                            continue
                        _lineages_bl2 = []
                        for _lid_bl2 in range(min(_obs_n_bl2.shape[0], int(args.max_lineages))):
                            _lin_bl2 = lineage_tensors(_obs_n_bl2[_lid_bl2], device=_dev_bl2, alpha_cap=float(args.alpha_cap))
                            if _lin_bl2:
                                _lineages_bl2.append(_lin_bl2)
                        _ds_params_cache[_ds_display_bl2] = fit_baseline_gengamma(_lineages_bl2) if _lineages_bl2 else None
                    # Also cache normalized obs arrays for per-cell computation
                    _obs_n_cache_bl: Dict[str, Optional[np.ndarray]] = {}
                    for _ds_path_bl2, _ds_display_bl2 in zip(args.datasets, names):
                        try:
                            _obs_bl2, _, _ = load_observations_and_gt(_ds_path_bl2)
                            _obs_n_bl2, _, _ = normalize_dataset(_obs_bl2)
                            _obs_n_cache_bl[_ds_display_bl2] = _obs_n_bl2
                        except Exception:
                            _obs_n_cache_bl[_ds_display_bl2] = None
                    for _, _crow in _cell_df_bl.iterrows():
                        _ds_n = str(_crow["dataset"])
                        _bp2 = _ds_params_cache.get(_ds_n)
                        if _bp2 is None:
                            _cell_bl_vals.append(np.nan)
                            continue
                        _obs_n_arr = _obs_n_cache_bl.get(_ds_n)
                        if _obs_n_arr is None:
                            _cell_bl_vals.append(np.nan)
                            continue
                        _lid2 = int(_crow["lineage_idx"])
                        _cidx2 = int(_crow["cell_idx"])
                        if _lid2 >= _obs_n_arr.shape[0]:
                            _cell_bl_vals.append(np.nan)
                            continue
                        _lin2 = lineage_tensors(_obs_n_arr[_lid2], device=_dev_bl2, alpha_cap=float(args.alpha_cap))
                        if not _lin2:
                            _cell_bl_vals.append(np.nan)
                            continue
                        _ll2 = baseline_loglik_per_cell(_lin2, _bp2)
                        if _cidx2 < len(_ll2):
                            _cell_bl_vals.append(float(_ll2[_cidx2]))
                        else:
                            _cell_bl_vals.append(np.nan)
                    _cell_df_bl["ll_cell_baseline"] = _cell_bl_vals
                    _cell_df_bl.to_csv(args.out_cell_ll_dataset, index=False)
                    print(f"[baseline] Patched ll_cell_baseline into {args.out_cell_ll_dataset}")

        # Plots (saved to a different folder name than lineage-level)
        plot_dir = plot_ml_summary_from_csv(args.out, save_dir=plot_save_dir, show=False, dpi=160)
        # Existing basic summary plots
    

        if not args.skip_heavy_plots:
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
                include_initial=False,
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

        # (6) Overlay LL distributions (1x2) — always run: generates POOLED/per_cell_ll_pdf_cdf_overlay_core4_POOLED.png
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

        if not args.skip_heavy_plots:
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
                include_initial=True,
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
                include_initial=True,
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
    
        if not args.skip_heavy_plots:
            plot_loglik_contours_around_mle_per_dataset(
                results_csv_path=args.out,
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
                save_dir=plot_save_dir,
                percentile=args.ll_percentile,
                normalize_per_lineage=args.normalize_per_lineage,
            )

        print(f"Saved dataset-level summary plots to: {plot_dir}")

        # Model-comparison summary figures (grouped bar, ΔLL heatmap, rank-lines)
        # Always run — includes ll_grouped_bar_core.png which is needed for the notebook.
        plot_model_comparison(pd.read_csv(args.out), plot_save_dir, ll_percentile=args.ll_percentile)

        # Generate per_cell_ll_overlay.png for each lineage using dataset-level MLE params
        _dpl_ds = 160
        _sur_sizer_ds = SurrogateGengamma(args.model_sizer, args.scaler_sizer, device=args.device) if "sizer" in active_mechanisms else None
        _sur_adder_ds = SurrogateGengamma(args.model_adder, args.scaler_adder, device=args.device) if "adder" in active_mechanisms else None
        _dev_ds = torch.device(args.device)
        _ds_results_df = pd.read_csv(args.out)

        for _ds_path, _ds_display in zip(args.datasets, names):
            if args.skip_heavy_plots:
                continue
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

            # Fit baseline gengamma once per dataset for per_cell_ll_overlay plots
            _baseline_params_ds_ovl = None
            if "baseline" in active_mechanisms:
                _lineages_ovl_bl = []
                for _lid_ovl_bl in range(_n_use_ds):
                    _lin_ovl_bl = lineage_tensors(_obs_n_ds[_lid_ovl_bl], device=_dev_ds, alpha_cap=float(args.alpha_cap))
                    if _lin_ovl_bl:
                        _lineages_ovl_bl.append(_lin_ovl_bl)
                if _lineages_ovl_bl:
                    _baseline_params_ds_ovl = fit_baseline_gengamma(_lineages_ovl_bl)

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
                _ll_baseline_ds = None
                if _baseline_params_ds_ovl is not None:
                    try:
                        _ll_baseline_ds = baseline_loglik_per_cell(_lin_ds, _baseline_params_ds_ovl)
                    except Exception:
                        _ll_baseline_ds = None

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
                _pct_ll_baseline_ds = None
                _fin_baseline_ds = np.array([], dtype=float)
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

                if _ll_baseline_ds is not None:
                    _n_baseline_ds = min(len(_t_births_ds), len(_ll_baseline_ds))
                    _lik_baseline_ds = _ll_baseline_ds[:_n_baseline_ds]
                    _mask_baseline_ds = np.isfinite(_lik_baseline_ds)
                    _fin_baseline_ds = _ll_baseline_ds[np.isfinite(_ll_baseline_ds)]
                    if _fin_baseline_ds.size > 0:
                        _pct_ll_baseline_ds = float(np.percentile(_fin_baseline_ds, args.ll_percentile))
                        _lbl_baseline_ds = (
                            f"baseline  (mean ll={np.mean(_fin_baseline_ds):.2f},"
                            f" median ll={np.median(_fin_baseline_ds):.2f})"
                        )
                    else:
                        _pct_ll_baseline_ds = None
                        _lbl_baseline_ds = "baseline"
                    _ax_ds.plot(
                        _t_births_ds[:_n_baseline_ds][_mask_baseline_ds],
                        _lik_baseline_ds[_mask_baseline_ds],
                        label=_lbl_baseline_ds, marker="d", color="black",
                    )
                    if _pct_ll_baseline_ds is not None:
                        _ax_ds.axhline(_pct_ll_baseline_ds, color="black", linestyle="--", linewidth=1.2)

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
                                            _pct_ll_gengamma_ols_ds,
                                            _pct_ll_baseline_ds)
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
                    if _ll_baseline_ds is not None:
                        _ax_zoom_ds.plot(
                            _t_births_ds[:_n_baseline_ds][_mask_baseline_ds],
                            _lik_baseline_ds[_mask_baseline_ds],
                            label=_lbl_baseline_ds, marker="d", color="black",
                        )
                        if _pct_ll_baseline_ds is not None:
                            _ax_zoom_ds.axhline(_pct_ll_baseline_ds, color="black", linestyle="--", linewidth=1.2)
                    _zoom_bottom_ds = min(_all_pcts_ds)
                    _zoom_fin_parts_ds = [
                        arr for arr in (
                            _fin_s_ds, _fin_a_ds, _fin_lfc_ds,
                            _fin_fptd_ds, _fin_gamma_ds, _fin_gaussian_ds, _fin_lognormal_ds,
                            _fin_lognormal_lasso_C_ds, _fin_lognormal_reduced_ds, _fin_gengamma_ols_ds,
                            _fin_baseline_ds,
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

                    # Fit baseline gengamma once per dataset for the per-cell LL CSV
                    _baseline_params_c = None
                    if "baseline" in active_mechanisms:
                        _lineages_for_bl_c = []
                        for _lid_bl_c in range(_n_use_c):
                            if args.normalize_per_lineage:
                                try:
                                    _obs_n_lin_bl_c, _, _ = normalize_dataset(_obs_c[_lid_bl_c : _lid_bl_c + 1])
                                except ValueError:
                                    continue
                                _lin_bl_c = lineage_tensors(_obs_n_lin_bl_c[0], device=_dev_ds, alpha_cap=float(args.alpha_cap))
                            else:
                                _lin_bl_c = lineage_tensors(_obs_n_c[_lid_bl_c], device=_dev_ds, alpha_cap=float(args.alpha_cap))
                            if _lin_bl_c:
                                _lineages_for_bl_c.append(_lin_bl_c)
                        if _lineages_for_bl_c:
                            _baseline_params_c = fit_baseline_gengamma(_lineages_for_bl_c)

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
                        _ll_baseline_c = None
                        if _baseline_params_c is not None:
                            _ll_baseline_c = baseline_loglik_per_cell(_lin_c, _baseline_params_c)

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
                            if _ll_baseline_c is not None and _cell_idx_c < len(_ll_baseline_c):
                                _row_c["ll_cell_baseline"] = float(_ll_baseline_c[_cell_idx_c])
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
                            fix_mu=args.fix_mu_sizer,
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
                            fix_mu=args.fix_mu_adder,
                        )
                    else:
                        ll_a, th_a = np.nan, None
                    if "lfc" in active_mechanisms:
                        ll_lfc, th_lfc = fit_lfc_mle_dataset([lin], bounds_lfc=bounds_all["lfc"], percentile=args.ll_percentile)
                    else:
                        ll_lfc, th_lfc = np.nan, None

                    # Baseline: fit generalized-gamma to this single lineage's T values
                    ll_baseline_lin = np.nan
                    baseline_params_lin = None
                    if "baseline" in active_mechanisms:
                        _bl_lin_loaded = False
                        if precomputed_lookup:
                            _bl_lin_key = str(ds_display).strip()
                            _bl_lin_precomp_row = precomputed_lookup.get(_bl_lin_key)
                            if _bl_lin_precomp_row is not None:
                                try:
                                    _bl_lin_a = float(_bl_lin_precomp_row.get("baseline_a", np.nan))
                                    _bl_lin_c = float(_bl_lin_precomp_row.get("baseline_c", np.nan))
                                    _bl_lin_sc = float(_bl_lin_precomp_row.get("baseline_scale", np.nan))
                                    if np.isfinite(_bl_lin_a) and np.isfinite(_bl_lin_c) and np.isfinite(_bl_lin_sc) and _bl_lin_a > 0 and _bl_lin_c > 0 and _bl_lin_sc > 0:
                                        baseline_params_lin = (_bl_lin_a, _bl_lin_c, _bl_lin_sc)
                                        _bl_lin_loaded = True
                                        print(f"[precomputed_csv] Using precomputed baseline params for dataset '{_bl_lin_key}': a={_bl_lin_a}, c={_bl_lin_c}, scale={_bl_lin_sc}")
                                    else:
                                        print(f"[precomputed_csv] baseline params not found for dataset '{_bl_lin_key}'; fitting fresh.")
                                except Exception:
                                    print(f"[precomputed_csv] baseline params not found for dataset '{_bl_lin_key}'; fitting fresh.")
                        if not _bl_lin_loaded:
                            baseline_params_lin = fit_baseline_gengamma([lin])
                        if baseline_params_lin is not None:
                            ll_baseline_lin = baseline_ll_dataset([lin], baseline_params_lin, percentile=args.ll_percentile)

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
                    ok_baseline_lin = (baseline_params_lin is not None) and np.isfinite(ll_baseline_lin) and (ll_baseline_lin > -1e20)
                    if ok_baseline_lin:
                        _valid_lls["baseline"] = ll_baseline_lin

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
                        "ll_baseline": ll_baseline_lin,
                        "baseline_a": (baseline_params_lin[0] if baseline_params_lin is not None else np.nan),
                        "baseline_c": (baseline_params_lin[1] if baseline_params_lin is not None else np.nan),
                        "baseline_scale": (baseline_params_lin[2] if baseline_params_lin is not None else np.nan),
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
                        _ll_baseline_cells = None
                        if baseline_params_lin is not None:
                            try:
                                _ll_baseline_cells = baseline_loglik_per_cell(lin, baseline_params_lin)
                            except Exception:
                                _ll_baseline_cells = None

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
                        _pct_ll_baseline = None
                        _fin_baseline = np.array([], dtype=float)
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

                        if _ll_baseline_cells is not None:
                            _n_baseline = min(len(_t_births), len(_ll_baseline_cells))
                            _lik_baseline = _ll_baseline_cells[:_n_baseline]
                            _mask_baseline = np.isfinite(_lik_baseline)
                            _fin_baseline = _ll_baseline_cells[np.isfinite(_ll_baseline_cells)]
                            if _fin_baseline.size > 0:
                                _pct_ll_baseline = float(np.percentile(_fin_baseline, args.ll_percentile))
                                _lbl_baseline = (
                                    f"baseline  (mean ll={np.mean(_fin_baseline):.2f},"
                                    f" median ll={np.median(_fin_baseline):.2f})"
                                )
                            else:
                                _pct_ll_baseline = None
                                _lbl_baseline = "baseline"
                            _ax.plot(
                                _t_births[:_n_baseline][_mask_baseline],
                                _lik_baseline[_mask_baseline],
                                label=_lbl_baseline, marker="d", color="black",
                            )
                            if _pct_ll_baseline is not None:
                                _ax.axhline(_pct_ll_baseline, color="black", linestyle="--", linewidth=1.2)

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
                                                  _pct_ll_lognormal_reduced,
                                                  _pct_ll_baseline)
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
                            if _ll_baseline_cells is not None:
                                _ax_zoom.plot(
                                    _t_births[:_n_baseline][_mask_baseline],
                                    _lik_baseline[_mask_baseline],
                                    label=_lbl_baseline, marker="d", color="black",
                                )
                                if _pct_ll_baseline is not None:
                                    _ax_zoom.axhline(_pct_ll_baseline, color="black", linestyle="--", linewidth=1.2)
                            _zoom_bottom = min(_all_pcts)
                            _zoom_fin_parts = [
                                arr for arr in (
                                    _fin_s, _fin_a, _fin_lfc,
                                    _fin_fptd, _fin_gamma, _fin_gaussian, _fin_lognormal,
                                    _fin_lognormal_lasso_C, _fin_lognormal_reduced,
                                    _fin_baseline,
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

                # --- Baseline update in per-lineage skip mode: always recompute ll_baseline and all four columns ---
                if "baseline" in active_mechanisms:
                    print("[baseline] Per-lineage skip mode: updating baseline columns in CSV (using precomputed params if available)...")
                    _dev_bl_pl = torch.device(args.device)
                    _bl_pl_a_list: List[float] = []
                    _bl_pl_c_list: List[float] = []
                    _bl_pl_sc_list: List[float] = []
                    _bl_ll_pl_list: List[float] = []
                    for _, _pl_row in _replot_df.iterrows():
                        _pl_ds = str(_pl_row["dataset"])
                        _pl_lid = int(_pl_row["lineage_idx"])
                        _pl_bp = None
                        # Try precomputed CSV first
                        if precomputed_lookup:
                            _pl_bl_key = _pl_ds.strip()
                            _pl_bl_pc_row = precomputed_lookup.get(_pl_bl_key)
                            if _pl_bl_pc_row is None and precomputed_first_row is not None:
                                print(f"[precomputed_csv] Dataset '{_pl_bl_key}' not found in precomputed CSV for baseline; using first row as fallback.")
                                _pl_bl_pc_row = precomputed_first_row
                            if _pl_bl_pc_row is not None:
                                try:
                                    _pl_a = float(_pl_bl_pc_row.get("baseline_a", np.nan))
                                    _pl_c = float(_pl_bl_pc_row.get("baseline_c", np.nan))
                                    _pl_sc = float(_pl_bl_pc_row.get("baseline_scale", np.nan))
                                    if np.isfinite(_pl_a) and np.isfinite(_pl_c) and np.isfinite(_pl_sc) and _pl_a > 0 and _pl_c > 0 and _pl_sc > 0:
                                        _pl_bp = (_pl_a, _pl_c, _pl_sc)
                                        print(f"[precomputed_csv] Using precomputed baseline params for dataset '{_pl_bl_key}': a={_pl_a}, c={_pl_c}, scale={_pl_sc}")
                                    else:
                                        print(f"[precomputed_csv] baseline params not found for dataset '{_pl_bl_key}'; fitting fresh.")
                                except Exception:
                                    print(f"[precomputed_csv] baseline params not found for dataset '{_pl_bl_key}'; fitting fresh.")
                        try:
                            _pl_ds_path = next(
                                p for p, n in zip(args.datasets, names) if n == _pl_ds
                            )
                            _pl_obs, _, _ = load_observations_and_gt(_pl_ds_path)
                            if args.normalize_per_lineage:
                                _pl_obs_lin, _, _ = normalize_dataset(_pl_obs[_pl_lid : _pl_lid + 1])
                                _pl_lin_np = _pl_obs_lin[0]
                            else:
                                _pl_obs_n, _, _ = normalize_dataset(_pl_obs)
                                _pl_lin_np = _pl_obs_n[_pl_lid]
                            _pl_lin = lineage_tensors(_pl_lin_np, device=_dev_bl_pl, alpha_cap=float(args.alpha_cap))
                            if not _pl_lin:
                                _bl_pl_a_list.append(np.nan)
                                _bl_pl_c_list.append(np.nan)
                                _bl_pl_sc_list.append(np.nan)
                                _bl_ll_pl_list.append(np.nan)
                                continue
                            if _pl_bp is None:
                                _pl_bp = fit_baseline_gengamma([_pl_lin])
                            if _pl_bp is None:  # fitting also failed
                                _bl_pl_a_list.append(np.nan)
                                _bl_pl_c_list.append(np.nan)
                                _bl_pl_sc_list.append(np.nan)
                                _bl_ll_pl_list.append(np.nan)
                            else:
                                _bl_pl_a_list.append(_pl_bp[0])
                                _bl_pl_c_list.append(_pl_bp[1])
                                _bl_pl_sc_list.append(_pl_bp[2])
                                _bl_ll_pl_list.append(baseline_ll_dataset([_pl_lin], _pl_bp, percentile=args.ll_percentile))
                        except Exception as _e_bl_pl:
                            _bl_pl_a_list.append(np.nan if _pl_bp is None else _pl_bp[0])
                            _bl_pl_c_list.append(np.nan if _pl_bp is None else _pl_bp[1])
                            _bl_pl_sc_list.append(np.nan if _pl_bp is None else _pl_bp[2])
                            _bl_ll_pl_list.append(np.nan)
                    _replot_df["baseline_a"] = _bl_pl_a_list
                    _replot_df["baseline_c"] = _bl_pl_c_list
                    _replot_df["baseline_scale"] = _bl_pl_sc_list
                    _replot_df["ll_baseline"] = _bl_ll_pl_list
                    _replot_df.to_csv(pl_out, index=False)
                    print(f"[baseline] Updated baseline_a/c/scale/ll_baseline in {pl_out}")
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
                baseline_cell_rows: List[dict] = []
                # Cache fitted baseline params per dataset for per-lineage CSV
                _bl_params_cache_pl: Dict[str, Optional[Tuple[float, float, float]]] = {}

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
                        _fptd_allowed_cells = (
                            _val_cells_this_ds.get(_lid, set()) if _val_cells_this_ds is not None else None
                        )
                        for _cell_idx, _ll_val in enumerate(_ll_fptd_pc):
                            if _fptd_allowed_cells is not None and _cell_idx not in _fptd_allowed_cells:
                                continue
                            fptd_cell_rows.append({
                                "dataset": _ds_display,
                                "lineage_id": _lineage_id,
                                "lineage_idx": _lid,
                                "cell_idx": _cell_idx,
                                "ll_cell_fptd": float(_ll_val),
                            })

                    # Baseline per-cell LL (fit per lineage, or use precomputed params per dataset)
                    if "baseline" in active_mechanisms:
                        # Fit per-lineage baseline params (cache by dataset+lineage key)
                        _bl_key = f"{_ds_display}:{_lid}"
                        if _bl_key not in _bl_params_cache_pl:
                            # Try precomputed CSV first (keyed by dataset)
                            _bl_pc_loaded = False
                            if precomputed_lookup:
                                _bl_pc_row = precomputed_lookup.get(str(_ds_display).strip())
                                if _bl_pc_row is not None:
                                    try:
                                        _bl_pc_a = float(_bl_pc_row.get("baseline_a", np.nan))
                                        _bl_pc_c = float(_bl_pc_row.get("baseline_c", np.nan))
                                        _bl_pc_sc = float(_bl_pc_row.get("baseline_scale", np.nan))
                                        if np.isfinite(_bl_pc_a) and np.isfinite(_bl_pc_c) and np.isfinite(_bl_pc_sc) and _bl_pc_a > 0 and _bl_pc_c > 0 and _bl_pc_sc > 0:
                                            _bl_params_cache_pl[_bl_key] = (_bl_pc_a, _bl_pc_c, _bl_pc_sc)
                                            _bl_pc_loaded = True
                                    except Exception:
                                        pass
                            if not _bl_pc_loaded:
                                _bl_params_cache_pl[_bl_key] = fit_baseline_gengamma([_lin])
                        _bp_pc = _bl_params_cache_pl[_bl_key]
                        if _bp_pc is not None:
                            _ll_bl_pc = baseline_loglik_per_cell(_lin, _bp_pc)
                            for _cell_idx, _ll_val in enumerate(_ll_bl_pc):
                                baseline_cell_rows.append({
                                    "dataset": _ds_display,
                                    "lineage_id": _lineage_id,
                                    "lineage_idx": _lid,
                                    "cell_idx": _cell_idx,
                                    "truth": _truth,
                                    "U0": _U0_lin,
                                    "T0": _T0_lin,
                                    "ll_cell_baseline": float(_ll_val),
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
                if "baseline" in active_mechanisms and baseline_cell_rows:
                    os.makedirs(os.path.dirname(os.path.abspath(args.out_cell_ll_baseline)), exist_ok=True)
                    pd.DataFrame(baseline_cell_rows).to_csv(args.out_cell_ll_baseline, index=False)
                    print(f"[per-cell LL] Saved baseline CSV: {args.out_cell_ll_baseline} ({len(baseline_cell_rows)} rows)")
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


def compute_ll_statistics(csv_path: str) -> dict:
    """Read a CSV and return statistical summaries for all ll_* columns.

    Parameters
    ----------
    csv_path:
        Path to the CSV file to read.

    Returns
    -------
    dict with keys:
        - ``source_csv``: the CSV path as a string
        - ``n_rows_total``: total number of rows in the CSV
        - ``ll_columns_found``: list of column names that start with ``ll_``
        - ``statistics``: dict mapping each column name to a statistics dict
    """
    df = pd.read_csv(csv_path)
    n_rows_total = int(len(df))
    ll_cols = [c for c in df.columns if c.startswith("ll_")]

    statistics = {}
    for col in ll_cols:
        values = df[col].to_numpy(dtype=float)
        finite_mask = np.isfinite(values)
        finite_vals = values[finite_mask]
        count_finite = int(finite_mask.sum())
        count_nan_or_inf = n_rows_total - count_finite

        if count_finite == 0:
            statistics[col] = {
                "count_total": n_rows_total,
                "count_finite": 0,
                "count_nan_or_inf": count_nan_or_inf,
                "mean": None,
                "std": None,
                "median": None,
                "min": None,
                "max": None,
                "q05": None,
                "q25": None,
                "q75": None,
                "q95": None,
            }
        else:
            ddof = 1 if count_finite > 1 else 0  # delta degrees of freedom for np.std
            statistics[col] = {
                "count_total": n_rows_total,
                "count_finite": count_finite,
                "count_nan_or_inf": count_nan_or_inf,
                "mean": float(np.mean(finite_vals)),
                "std": float(np.std(finite_vals, ddof=ddof)),
                "median": float(np.median(finite_vals)),
                "min": float(np.min(finite_vals)),
                "max": float(np.max(finite_vals)),
                "q05": float(np.percentile(finite_vals, 5)),
                "q25": float(np.percentile(finite_vals, 25)),
                "q75": float(np.percentile(finite_vals, 75)),
                "q95": float(np.percentile(finite_vals, 95)),
            }

    return {
        "source_csv": str(csv_path),
        "n_rows_total": n_rows_total,
        "ll_columns_found": ll_cols,
        "statistics": statistics,
    }


if __name__ == "__main__":
    main()
