#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze and Fit Parametric Distributions to FPTDs

This script loads First Passage Time Distributions (FPTDs) from cached datasets
and fits multiple parametric distributions to identify the best model for
replacing the current 721-dimensional histogram approach.

Usage:
    python analyze_distributions.py --mechanism sizer --n_samples 100
    python analyze_distributions.py --mechanism adder --n_samples 100
    python analyze_distributions.py --mechanism both --n_samples 500
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import argparse
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

from main_func import FPTDDataset, get_FTPD_bins
from distribution_utils import DistributionFitter, compute_summary_statistics



def plot_parameter_support_vs_samples(
    mechanism: str,
    dirs: dict,
    *,
    use_bootstrap_if_available: bool = True,
    alpha_quantiles: tuple = (0.05, 0.95),
    adder_xb_lim: tuple = (0.2, 2.0),
    sizer_xb_frac: tuple = (0.3, 0.7),
    per_dataset_spans: bool = True,
    analyzed_save_name: str = "parameter_support_vs_analyzed_samples.png",
    full_save_name: str = "parameter_support_vs_full_dataset.png",
    conclusions_csv_name: str = "parameter_support_conclusions.csv",
    conclusions_txt_name: str = "parameter_support_conclusions.txt",
    warn_threshold: float = 0.95,
    rng_seed: int = 1234,
) -> None:
    """
    Produce TWO figures and TWO conclusion files (CSV + TXT):
      (A) Parameter support vs empirical distributions from analyzed subset
      (B) Parameter support vs empirical distributions from the full cached dataset

    CSV includes, per parameter and per view ('analyzed'/'full'):
      view, parameter, n, env_low, env_high, sample_min, q01, median, q99, sample_max,
      frac_in_env, n_below, n_above

    TXT is a human-readable summary with warnings when frac_in_env < warn_threshold.
    """
    mechanism = str(mechanism).lower()
    assert mechanism in ("sizer", "adder"), "mechanism must be 'sizer' or 'adder'"

    # ----------------------------------------------------------------------
    # Paths (follow your repo structure)  [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/analyze_distributions.py)
    # ----------------------------------------------------------------------
    samples_csv = os.path.join(dirs['mechanism'], 'all_samples_all_distributions.csv')
    ref_csv = os.path.join('distribution_analysis_results', 'datasets_analysis',
                           f'datasets_theta_u_estimates_dimensionless_{mechanism}.csv')
    full_pkl = f"{mechanism}_trainData.pkl"  # written by FPTDDataset  [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/analyze_distributions.py)

    # ----------------- Load reference CSV and compute support bands -----------------
    if not os.path.exists(ref_csv):
        print(f"[WARN] Reference CSV not found: {ref_csv}")
        return
    df_ref = pd.read_csv(ref_csv)
    if 'hypothesis' in df_ref.columns:
        df_ref = df_ref[df_ref['hypothesis'].astype(str).str.lower() == mechanism].copy()

    def _pick_bounds(row, base):
        """(lo, hi, source) for {'mu','tau','sigma'} with boot -> ci -> hat fallback."""
        if use_bootstrap_if_available:
            lo_k, hi_k = f"{base}_boot_low", f"{base}_boot_high"
            if lo_k in row and hi_k in row:
                lo, hi = row[lo_k], row[hi_k]
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    return float(lo), float(hi), "boot"
        lo_k, hi_k = f"{base}_ci_low", f"{base}_ci_high"
        if lo_k in row and hi_k in row:
            lo, hi = row[lo_k], row[hi_k]
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                return float(lo), float(hi), "ci"
        hat = float(row.get(f"{base}_hat", np.nan))
        if base in ("tau", "sigma") and not (np.isfinite(hat) and hat > 0):
            hat = abs(hat) if np.isfinite(hat) else 1.0
        return hat, hat, "hat"

    mu_spans, tau_spans, sig_spans = [], [], []
    for _, r in df_ref.iterrows():
        mu_spans.append(_pick_bounds(r, "mu")[:2])
        tau_spans.append(_pick_bounds(r, "tau")[:2])
        sig_spans.append(_pick_bounds(r, "sigma")[:2])

    rng = np.random.default_rng(rng_seed)
    q_lo, q_hi = alpha_quantiles
    alpha_spans = []
    if {"gamma_shape_hat","gamma_scale_hat"} <= set(df_ref.columns):
        for _, r in df_ref.iterrows():
            k = float(r["gamma_shape_hat"]) if pd.notnull(r["gamma_shape_hat"]) else np.nan
            th = float(r["gamma_scale_hat"]) if pd.notnull(r["gamma_scale_hat"]) else np.nan
            if np.isfinite(k) and np.isfinite(th) and k > 0 and th > 0:
                samp = rng.gamma(shape=k, scale=th, size=20000)
                alpha_spans.append((float(np.quantile(samp, q_lo)),
                                    float(np.quantile(samp, q_hi))))
            else:
                alpha_spans.append((np.nan, np.nan))
    else:
        alpha_spans = [(np.nan, np.nan) for _ in range(len(df_ref))]

    u0_spans = []
    if {"mu_hat","sigma_hat"} <= set(df_ref.columns):
        mu_hat = pd.to_numeric(df_ref["mu_hat"], errors="coerce").to_numpy(float)
        sig_hat = pd.to_numeric(df_ref["sigma_hat"], errors="coerce").to_numpy(float)
        lo = np.maximum(mu_hat - 3*sig_hat, 1e-12)
        hi = np.maximum(mu_hat + 3*sig_hat, lo + 1e-12)
        u0_spans = list(zip(lo, hi))
    else:
        u0_spans = [(np.nan, np.nan) for _ in range(len(df_ref))]

    xb_spans = []
    if "mu_hat" in df_ref.columns:
        mu_hat = pd.to_numeric(df_ref["mu_hat"], errors="coerce").to_numpy(float)
        if mechanism == "sizer":
            fmin, fmax = min(sizer_xb_frac), max(sizer_xb_frac)
            lo = np.maximum(fmin * mu_hat, 1e-12)
            hi = np.maximum(fmax * mu_hat, lo + 1e-12)
        else:
            xbmin, xbmax = adder_xb_lim
            lo = np.maximum(xbmin + mu_hat, 1e-12)
            hi = np.maximum(xbmax + mu_hat, lo + 1e-12)
        xb_spans = list(zip(lo, hi))
    else:
        xb_spans = [(np.nan, np.nan) for _ in range(len(df_ref))]

    def _envelope(spans):
        spans = [(l, h) for (l, h) in spans if np.isfinite(l) and np.isfinite(h) and h >= l]
        if not spans:
            return (np.nan, np.nan)
        lows, highs = zip(*spans)
        return (float(np.min(lows)), float(np.max(highs)))

    env_mu   = _envelope(mu_spans)
    env_tau  = _envelope(tau_spans)
    env_sig  = _envelope(sig_spans)
    env_alpha= _envelope(alpha_spans)
    env_u0   = _envelope(u0_spans)
    env_xb   = _envelope(xb_spans)

    param_spans = {
        "mu_u":    (mu_spans,    env_mu,    "blue"),
        "tau_u":   (tau_spans,   env_tau,   "green"),
        "sigma_u": (sig_spans,   env_sig,   "purple"),
        "alpha":   (alpha_spans, env_alpha, "orange"),
        "u0":      (u0_spans,    env_u0,    "teal"),
        "xb":      (xb_spans,    env_xb,    "brown"),
    }

    # ----------------- helpers for plotting & summarizing -----------------
    def _render(values_dict, title_suffix, save_name):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        axes = axes.ravel()
        params = [
            ("mu_u",    r"$\mu_u$"),
            ("tau_u",   r"$\tau_u$"),
            ("sigma_u", r"$\sigma_u$"),
            ("alpha",   r"$\alpha$"),
            ("u0",      r"$u_0$"),
            ("xb",      r"$x_b$"),
        ]
        bins = 40
        summaries = []  # rows for CSV

        for ax, (col, label) in zip(axes, params):
            vals = values_dict.get(col, None)
            if vals is None or len(vals) == 0:
                ax.text(0.5, 0.5, f"No data for '{col}'", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_axis_off()
                summaries.append({
                    "parameter": col, "n": 0, "env_low": np.nan, "env_high": np.nan,
                    "sample_min": np.nan, "q01": np.nan, "median": np.nan, "q99": np.nan,
                    "sample_max": np.nan, "frac_in_env": np.nan, "n_below": 0, "n_above": 0
                })
                continue

            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                ax.text(0.5, 0.5, f"No finite data for '{col}'", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_axis_off()
                summaries.append({
                    "parameter": col, "n": 0, "env_low": np.nan, "env_high": np.nan,
                    "sample_min": np.nan, "q01": np.nan, "median": np.nan, "q99": np.nan,
                    "sample_max": np.nan, "frac_in_env": np.nan, "n_below": 0, "n_above": 0
                })
                continue

            # Histogram
            v_lo, v_hi = np.quantile(vals, [0.01, 0.99])
            ax.hist(vals, bins=bins, color="lightgray", edgecolor="black",
                    alpha=0.7, density=True, label="Empirical")

            # Spans and envelope
            spans, env, color = param_spans[col]
            if per_dataset_spans:
                for (l, h) in spans:
                    if np.isfinite(l) and np.isfinite(h) and h >= l:
                        ax.axvspan(l, h, color=color, alpha=0.10, lw=0)
            l_env, h_env = env
            if np.isfinite(l_env) and np.isfinite(h_env) and h_env >= l_env:
                ax.axvspan(l_env, h_env, color=color, alpha=0.25, lw=0,
                           label="Required support (envelope)")

            # Axes cosmetics
            ax.set_title(f"{label}", fontsize=12, fontweight="bold")
            ax.set_xlabel(label)
            ax.set_ylabel("Density")
            x_min = min(v_lo, l_env) if np.isfinite(l_env) else v_lo
            x_max = max(v_hi, h_env) if np.isfinite(h_env) else v_hi
            ax.set_xlim(x_min, x_max)
            ax.grid(alpha=0.3)
            ax.legend(loc="best", fontsize=8)

            # ------- numeric summary for CSV/TXT -------
            n = len(vals)
            smin, smax = float(np.min(vals)), float(np.max(vals))
            q01, med, q99 = np.quantile(vals, [0.01, 0.5, 0.99])
            if np.isfinite(l_env) and np.isfinite(h_env) and h_env >= l_env:
                in_env = (vals >= l_env) & (vals <= h_env)
                frac_in = float(np.mean(in_env)) if n > 0 else np.nan
                n_below = int((vals < l_env).sum())
                n_above = int((vals > h_env).sum())
            else:
                frac_in, n_below, n_above = np.nan, 0, 0

            summaries.append({
                "parameter": col,
                "n": int(n),
                "env_low": float(l_env) if np.isfinite(l_env) else np.nan,
                "env_high": float(h_env) if np.isfinite(h_env) else np.nan,
                "sample_min": smin, "q01": float(q01), "median": float(med),
                "q99": float(q99), "sample_max": smax,
                "frac_in_env": frac_in, "n_below": n_below, "n_above": n_above
            })

        fig.suptitle(f"Parameter Support vs Empirical Distributions — {mechanism.upper()} ({title_suffix})",
                     fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()
        out_path = os.path.join(dirs['mechanism'], save_name)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved: {out_path}")
        return summaries

    # ----------------- (A) Analyzed samples -----------------
    analyzed_vals = {}
    analyzed_summ = None
    if os.path.exists(samples_csv):
        df_samples = pd.read_csv(samples_csv)  # u0, xb, alpha, mu_u, sigma_u, tau_u  [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/analyze_distributions.py)
        for k in ["mu_u", "tau_u", "sigma_u", "alpha", "u0", "xb"]:
            if k in df_samples.columns:
                analyzed_vals[k] = pd.to_numeric(df_samples[k], errors="coerce").dropna().to_numpy(float)
            else:
                analyzed_vals[k] = np.array([])
        analyzed_summ = _render(analyzed_vals, "analyzed samples", analyzed_save_name)
    else:
        print(f"[WARN] Analyzed-samples CSV not found: {samples_csv}")

    # ----------------- (B) Full dataset (pkl) -----------------
    full_vals, full_summ = {}, None
    if os.path.exists(full_pkl):
        try:
            with open(full_pkl, "rb") as f:
                data = pickle.load(f)  # {'params_list', 'hist_list', 'FTPs_list'}  [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/analyze_distributions.py)
            params_list = data.get("params_list", [])
            # Reuse the structure documented in extract_theta_from_params_list  [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/analyze_distributions.py)
            def _to_scalar(x):
                try:
                    if hasattr(x, "detach"): x = x.detach()
                    if hasattr(x, "cpu"): x = x.cpu()
                    if hasattr(x, "numpy"): x = x.numpy()
                    if isinstance(x, (list, tuple, np.ndarray)):
                        x = np.asarray(x).reshape(-1)
                        if x.size == 0: return np.nan
                        x = x[0]
                    return float(x)
                except Exception:
                    return np.nan

            full_mu, full_tau, full_sig = [], [], []
            full_alp, full_u0, full_xb = [], [], []
            for p in params_list:
                # expected:
                # {'u0': tensor, 'barrier': {'xb': tensor, 'alpha': tensor, 'mechanismType': ...},
                #  'theta_u': {'mu_u': tensor, 'sigma_u': tensor, 'tau_u': tensor}}  [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/analyze_distributions.py)
                u0 = _to_scalar(p.get("u0", np.nan))
                bar = p.get("barrier", {}) if isinstance(p, dict) else {}
                th  = p.get("theta_u", {}) if isinstance(p, dict) else {}
                xb  = _to_scalar(bar.get("xb", np.nan))
                alp = _to_scalar(bar.get("alpha", np.nan))
                mu  = _to_scalar(th.get("mu_u", np.nan))
                sig = _to_scalar(th.get("sigma_u", np.nan))
                tau = _to_scalar(th.get("tau_u", np.nan))
                if np.isfinite(mu):    full_mu.append(mu)
                if np.isfinite(tau):   full_tau.append(tau)
                if np.isfinite(sig):   full_sig.append(sig)
                if np.isfinite(alp):   full_alp.append(alp)
                if np.isfinite(u0) and u0 > 0: full_u0.append(u0)
                if np.isfinite(xb) and xb > 0: full_xb.append(xb)

            full_vals = {
                "mu_u":    np.asarray(full_mu, dtype=float),
                "tau_u":   np.asarray(full_tau, dtype=float),
                "sigma_u": np.asarray(full_sig, dtype=float),
                "alpha":   np.asarray(full_alp, dtype=float),
                "u0":      np.asarray(full_u0, dtype=float),
                "xb":      np.asarray(full_xb, dtype=float),
            }
            full_summ = _render(full_vals, "complete dataset", full_save_name)
        except Exception as e:
            print(f"[WARN] Failed to load '{full_pkl}': {e}")
    else:
        print(f"[WARN] Full dataset pickle not found: {full_pkl}")

    # ----------------- (C) Write conclusions to CSV + TXT -----------------
    conclusions = []
    def _append_rows(view_label, rows):
        if rows is None: return
        for r in rows:
            row = {"view": view_label}
            row.update(r)
            conclusions.append(row)

    _append_rows("analyzed", analyzed_summ)
    _append_rows("full", full_summ)

    if conclusions:
        concl_df = pd.DataFrame(conclusions, columns=[
            "view", "parameter", "n", "env_low", "env_high",
            "sample_min", "q01", "median", "q99", "sample_max",
            "frac_in_env", "n_below", "n_above"
        ])
        out_csv = os.path.join(dirs['mechanism'], conclusions_csv_name)
        concl_df.to_csv(out_csv, index=False)
        print(f"✓ Saved conclusions CSV: {out_csv}")

        # TXT summary with warnings
        out_txt = os.path.join(dirs['mechanism'], conclusions_txt_name)
        with open(out_txt, "w") as f:
            f.write(f"Parameter Support vs Samples — {mechanism.upper()}\n")
            f.write("="*72 + "\n\n")
            for view in ["analyzed", "full"]:
                sub = concl_df[concl_df["view"] == view]
                if len(sub) == 0: continue
                f.write(f"[{view.upper()} VIEW]\n")
                for _, r in sub.iterrows():
                    warn = ""
                    if np.isfinite(r["frac_in_env"]) and r["frac_in_env"] < warn_threshold:
                        warn = f"  <-- WARNING: coverage {r['frac_in_env']:.3f} < {warn_threshold}"
                    f.write(
                        f" - {r['parameter']}: n={int(r['n'])}, "
                        f"env=[{r['env_low']:.5g}, {r['env_high']:.5g}], "
                        f"min/01%/med/99%/max="
                        f"[{r['sample_min']:.5g}, {r['q01']:.5g}, {r['median']:.5g}, {r['q99']:.5g}, {r['sample_max']:.5g}], "
                        f"frac_in_env={r['frac_in_env']:.3f}, "
                        f"n_below={int(r['n_below'])}, n_above={int(r['n_above'])}{warn}\n"
                    )
                f.write("\n")
        print(f"✓ Saved conclusions TXT:  {out_txt}")
    else:
        print("[INFO] No conclusions written (no data available).")

def create_output_directories(mechanism):
    """Create directory structure for results"""
    base_dir = 'distribution_analysis_results'
    mechanism_dir = os.path.join(base_dir, mechanism)
    plots_dir = os.path.join(mechanism_dir, 'sample_plots')
    
    os.makedirs(plots_dir, exist_ok=True)
    
    return {
        'base': base_dir,
        'mechanism': mechanism_dir,
        'plots': plots_dir
    }




def _to_scalar(x):
    """
    Convert common scalar containers (torch tensor, numpy scalar/array, list) to Python float.
    Returns np.nan if conversion fails.
    """
    try:
        # torch.Tensor: detach -> cpu -> numpy
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        if hasattr(x, "numpy"):
            x = x.numpy()

        # numpy array / list / tuple
        if isinstance(x, (list, tuple, np.ndarray)):
            x = np.asarray(x).reshape(-1)
            if x.size == 0:
                return np.nan
            x = x[0]

        # numpy scalar or python numeric
        return float(x)
    except Exception:
        return np.nan


def extract_theta_from_params_list(training_data, i):
    """
    Extract θ = (u0, xb, alpha, mu_u, sigma_u, tau_u) for sample i from training_data.params_list[i].

    Expected structure (your example):
      {
        'u0': tensor([..]),
        'barrier': {'xb': tensor([..]), 'alpha': tensor([..]), 'mechanismType': 'sizer'},
        'theta_u': {'mu_u': tensor([..]), 'sigma_u': tensor([..]), 'tau_u': tensor([..])}
      }
    """
    p = training_data.params_list[i]

    barrier = p.get("barrier", {}) if isinstance(p, dict) else {}
    theta_u = p.get("theta_u", {}) if isinstance(p, dict) else {}

    theta = {
        "u0": _to_scalar(p.get("u0", np.nan)) if isinstance(p, dict) else np.nan,
        "xb": _to_scalar(barrier.get("xb", np.nan)),
        "alpha": _to_scalar(barrier.get("alpha", np.nan)),
        "mu_u": _to_scalar(theta_u.get("mu_u", np.nan)),
        "sigma_u": _to_scalar(theta_u.get("sigma_u", np.nan)),
        "tau_u": _to_scalar(theta_u.get("tau_u", np.nan)),
        # Optional extra column (often handy):
        "mechanismType": barrier.get("mechanismType", np.nan),
    }
    return theta


def flatten_sample_to_csv_row(sample_idx, theta_dict, fit_results):
    """
    Flatten one sample's fit_results into one wide CSV row:
    - θ columns
    - fitted parameters per distribution
    - metrics per distribution

    fit_results is the dict returned by DistributionFitter.fit_all_distributions(). [1](https://technionmail.sharepoint.com/:fl:/r/contentstorage/x8FNO-xtskuCRX2_fMTHLcLDcgxHGNhApDet7IZ3UXM/Document%20Library/Copilot/temp.page?d=wf5eb5d931fca45ae9b125e36a2df8a5c&csf=1&web=1&nav=cz0lMkZjb250ZW50c3RvcmFnZSUyRng4Rk5PLXh0c2t1Q1JYMl9mTVRITGNMRGNneEhHTmhBcERldDdJWjNVWE0mZD1iIUg3eVFpWk1FUEUyeFVwX3VGQmU2S2hpS3lNWnJxbE5Fb1YtWmRMSVQtSW0zQlZLSW5wNmtUb2tLOWdDWVhtb1EmZj0wMTNESkNBNk1UTFhWN0xTUTdWWkNaV0VTNkcyUk43Q1M0JmM9JTJGJmZsdWlkPTEmcD0lNDBmbHVpZHglMkZsb29wLXBhZ2UtY29udGFpbmVy)
    """
    row = {"sample_idx": sample_idx, **theta_dict}

    metric_keys = [
        "nll", "aic", "bic", "w1_distance",
        "ks_statistic", "ks_pvalue", "ad_statistic",
        "n_params"
    ]

    for dist_name, r in fit_results.items():
        # -------- Parameters --------
        if dist_name == "gaussian_mixture_2":
            # GMM params_full is a dict with means/stds/weights. [1](https://technionmail.sharepoint.com/:fl:/r/contentstorage/x8FNO-xtskuCRX2_fMTHLcLDcgxHGNhApDet7IZ3UXM/Document%20Library/Copilot/temp.page?d=wf5eb5d931fca45ae9b125e36a2df8a5c&csf=1&web=1&nav=cz0lMkZjb250ZW50c3RvcmFnZSUyRng4Rk5PLXh0c2t1Q1JYMl9mTVRITGNMRGNneEhHTmhBcERldDdJWjNVWE0mZD1iIUg3eVFpWk1FUEUyeFVwX3VGQmU2S2hpS3lNWnJxbE5Fb1YtWmRMSVQtSW0zQlZLSW5wNmtUb2tLOWdDWVhtb1EmZj0wMTNESkNBNk1UTFhWN0xTUTdWWkNaV0VTNkcyUk43Q1M0JmM9JTJGJmZsdWlkPTEmcD0lNDBmbHVpZHglMkZsb29wLXBhZ2UtY29udGFpbmVy)
            p = r.get("params_full", {}) or {}
            means = np.asarray(p.get("means", []), dtype=float)
            stds = np.asarray(p.get("stds", []), dtype=float)
            weights = np.asarray(p.get("weights", []), dtype=float)

            for j, val in enumerate(means, start=1):
                row[f"{dist_name}_param_mean{j}"] = _to_scalar(val)
            for j, val in enumerate(stds, start=1):
                row[f"{dist_name}_param_std{j}"] = _to_scalar(val)
            for j, val in enumerate(weights, start=1):
                row[f"{dist_name}_param_weight{j}"] = _to_scalar(val)

        else:
            # Prefer params_free + free_param_names (loc fixed via floc=0 for most) [1](https://technionmail.sharepoint.com/:fl:/r/contentstorage/x8FNO-xtskuCRX2_fMTHLcLDcgxHGNhApDet7IZ3UXM/Document%20Library/Copilot/temp.page?d=wf5eb5d931fca45ae9b125e36a2df8a5c&csf=1&web=1&nav=cz0lMkZjb250ZW50c3RvcmFnZSUyRng4Rk5PLXh0c2t1Q1JYMl9mTVRITGNMRGNneEhHTmhBcERldDdJWjNVWE0mZD1iIUg3eVFpWk1FUEUyeFVwX3VGQmU2S2hpS3lNWnJxbE5Fb1YtWmRMSVQtSW0zQlZLSW5wNmtUb2tLOWdDWVhtb1EmZj0wMTNESkNBNk1UTFhWN0xTUTdWWkNaV0VTNkcyUk43Q1M0JmM9JTJGJmZsdWlkPTEmcD0lNDBmbHVpZHglMkZsb29wLXBhZ2UtY29udGFpbmVy)
            free_names = r.get("free_param_names", [])
            free_vals = r.get("params_free", None)

            if free_vals is not None and len(free_names) == len(free_vals):
                for name, val in zip(free_names, free_vals):
                    row[f"{dist_name}_param_{name}"] = _to_scalar(val)
            else:
                # fallback to full params tuple + full_param_names [1](https://technionmail.sharepoint.com/:fl:/r/contentstorage/x8FNO-xtskuCRX2_fMTHLcLDcgxHGNhApDet7IZ3UXM/Document%20Library/Copilot/temp.page?d=wf5eb5d931fca45ae9b125e36a2df8a5c&csf=1&web=1&nav=cz0lMkZjb250ZW50c3RvcmFnZSUyRng4Rk5PLXh0c2t1Q1JYMl9mTVRITGNMRGNneEhHTmhBcERldDdJWjNVWE0mZD1iIUg3eVFpWk1FUEUyeFVwX3VGQmU2S2hpS3lNWnJxbE5Fb1YtWmRMSVQtSW0zQlZLSW5wNmtUb2tLOWdDWVhtb1EmZj0wMTNESkNBNk1UTFhWN0xTUTdWWkNaV0VTNkcyUk43Q1M0JmM9JTJGJmZsdWlkPTEmcD0lNDBmbHVpZHglMkZsb29wLXBhZ2UtY29udGFpbmVy)
                full_names = r.get("full_param_names", [])
                full_vals = r.get("params_full", None)
                if full_vals is not None and hasattr(full_vals, "__len__") and len(full_names) == len(full_vals):
                    for name, val in zip(full_names, full_vals):
                        row[f"{dist_name}_param_{name}"] = _to_scalar(val)

        # -------- Metrics --------
        # These metrics are computed/stored in fit_all_distributions(). [1](https://technionmail.sharepoint.com/:fl:/r/contentstorage/x8FNO-xtskuCRX2_fMTHLcLDcgxHGNhApDet7IZ3UXM/Document%20Library/Copilot/temp.page?d=wf5eb5d931fca45ae9b125e36a2df8a5c&csf=1&web=1&nav=cz0lMkZjb250ZW50c3RvcmFnZSUyRng4Rk5PLXh0c2t1Q1JYMl9mTVRITGNMRGNneEhHTmhBcERldDdJWjNVWE0mZD1iIUg3eVFpWk1FUEUyeFVwX3VGQmU2S2hpS3lNWnJxbE5Fb1YtWmRMSVQtSW0zQlZLSW5wNmtUb2tLOWdDWVhtb1EmZj0wMTNESkNBNk1UTFhWN0xTUTdWWkNaV0VTNkcyUk43Q1M0JmM9JTJGJmZsdWlkPTEmcD0lNDBmbHVpZHglMkZsb29wLXBhZ2UtY29udGFpbmVy)
        for mk in metric_keys:
            
            val = r.get(mk, np.nan)
            val = _to_scalar(val)
            row[f"{dist_name}_{mk}"] = val if np.isfinite(val) else np.nan


    return row


def analyze_mechanism(mechanism, n_samples=100, max_plots=10, onlyGenGamma=False):
    """
    Analyze distribution fits for a single mechanism
    
    Args:
        mechanism: 'sizer' or 'adder'
        n_samples: number of samples to analyze
        max_plots: maximum number of individual plots to generate
    
    Returns:
        aggregate_results: dict with aggregate statistics
    """
    print(f"\n{'='*60}")
    print(f"ANALYZING {mechanism.upper()} MECHANISM")
    print(f"{'='*60}\n")
    
    # Create output directories
    dirs = create_output_directories(mechanism)
    
    # Load training data
    print(f"Loading {mechanism} training data...")
    try:
        training_data = FPTDDataset(mechanism, 'train')
        print(f"✓ Loaded dataset with {len(training_data)} samples")
        print(f"  Each sample contains {training_data.FTPs_list[0].shape[0]} FPTs")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        print(f"  Note: Dataset will be generated on first run (may take time)")
        return None
    
    # Limit number of samples to analyze
    n_samples = min(n_samples, len(training_data))
    print(f"\nAnalyzing {n_samples} samples...")
    
    # Initialize fitter
    fitter = DistributionFitter(onlyGenGamma=onlyGenGamma)
    
    # Storage for results
    all_results = []
    csv_rows = []
    # Analyze each sample
    for i in tqdm(range(n_samples), desc="Fitting distributions"):
        # Get FPTs for this sample
        FPTs = training_data.FTPs_list[i]
        
        # Skip if data is invalid
        if FPTs is None or len(FPTs) == 0:
            continue
        
        # Fit all distributions
        try:
            results = fitter.fit_all_distributions(FPTs, include_gmm=False)
            
            if len(results) > 0:
                all_results.append({
                    'sample_idx': i,
                    'results': results,
                    'summary_stats': compute_summary_statistics(FPTs)
                })
                
                
                
                theta_dict = extract_theta_from_params_list(training_data, i)
                csv_rows.append(flatten_sample_to_csv_row(i, theta_dict, results))


                
                # Generate plot for first few samples
                if i < max_plots:
                    plot_path = os.path.join(dirs['plots'], f'sample_{i}_fit.png')
                    #print("keys per dist:", {k: list(v.keys()) for k, v in results.items()})
                    fitter.plot_fit_comparison(FPTs, results, save_path=plot_path, show_title=True)
        
        except Exception as e:
            print(f"\n  Warning: Failed to analyze sample {i}: {e}")
            continue
    
    print(f"\n✓ Successfully analyzed {len(all_results)} samples")
    
    
    
    # NEW: Save a single CSV with ALL per-sample results
    all_csv_file = os.path.join(dirs['mechanism'], 'all_samples_all_distributions.csv')
    df_all = pd.DataFrame(csv_rows)
    df_all.to_csv(all_csv_file, index=False)
    print(f"✓ Saved full per-sample results CSV to: {all_csv_file}")


    
    # Compute aggregate statistics
    print("\nComputing aggregate statistics...")
    aggregate_stats = compute_aggregate_statistics(all_results)
    
    # Save detailed results
    results_file = os.path.join(dirs['mechanism'], 'detailed_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump({'all_results': all_results, 'aggregate_stats': aggregate_stats}, f)
    print(f"✓ Saved detailed results to: {results_file}")
    
    # Create ranking table
    ranking_df = create_ranking_table(aggregate_stats, all_results)
    
    # Save ranking CSV
    csv_file = os.path.join(dirs['mechanism'], 'aggregate_ranking.csv')
    ranking_df.to_csv(csv_file, index=False)
    print(f"✓ Saved ranking table to: {csv_file}")
    
    # Generate summary report
    report_file = os.path.join(dirs['mechanism'], 'summary_report.txt')
    generate_summary_report(mechanism, ranking_df, all_results, aggregate_stats, report_file)
    print(f"✓ Saved summary report to: {report_file}")
    
    # Display results
    print("\n" + "="*60)
    print(f"AGGREGATE RANKING - {mechanism.upper()} MECHANISM ({n_samples} samples)")
    print("="*60 + "\n")
    print(ranking_df.to_string(index=False))
    
    # Print recommendation
    print("\n" + "="*60)
    best_dist = ranking_df.iloc[0]['distribution']
    best_rank = ranking_df.iloc[0]['overall_rank']
    best_aic = ranking_df.iloc[0]['mean_aic']
    best_w1 = ranking_df.iloc[0]['mean_w1']
    times_first = ranking_df.iloc[0]['times_ranked_1st']
    
    print(f"RECOMMENDATION: {best_dist}")
    print(f"- Ranked #1 in {times_first}/{n_samples} samples ({100*times_first/n_samples:.1f}%)")
    print(f"- Mean AIC: {best_aic:.0f}")
    print(f"- Mean W1 distance: {best_w1:.2f}")
    
    if best_dist == 'invgauss':
        print("- Theoretically motivated for first passage times")
    
    print(f"\nResults saved to: {dirs['mechanism']}/")
    print("="*60 + "\n")
    
    return {
        'mechanism': mechanism,
        'n_samples': n_samples,
        'ranking': ranking_df,
        'dirs': dirs
    }


def compute_aggregate_statistics(all_results):
    """
    Compute aggregate statistics across all samples
    
    Returns dict with mean, std, etc. for each metric across all samples
    """
    # Collect all distribution names
    dist_names = set()
    for result in all_results:
        dist_names.update(result['results'].keys())
    
    dist_names = sorted(list(dist_names))
    
    # Initialize storage
    aggregate = {dist: {
        'aic': [],
        'bic': [],
        'w1_distance': [],
        'ks_statistic': [],
        'ad_statistic': [],
        'nll': [],
        'n_params': None,
        'rank_by_aic': [],
        'rank_by_bic': [],
        'rank_by_w1': [],
        'rank_by_ks': []
    } for dist in dist_names}
    
    # Collect metrics from each sample
    for result in all_results:
        sample_results = result['results']
        
        # Collect metrics
        for dist in dist_names:
            if dist in sample_results:
                r = sample_results[dist]
                aggregate[dist]['aic'].append(r['aic'])
                aggregate[dist]['bic'].append(r['bic'])
                aggregate[dist]['w1_distance'].append(r['w1_distance'])
                aggregate[dist]['ks_statistic'].append(r['ks_statistic'])
                aggregate[dist]['ad_statistic'].append(r['ad_statistic'])
                aggregate[dist]['nll'].append(r['nll'])
                aggregate[dist]['n_params'] = r['n_params']
        
        # Rank distributions for this sample
        sample_df = pd.DataFrame([
            {
                'dist': dist,
                'aic': sample_results[dist]['aic'],
                'bic': sample_results[dist]['bic'],
                'w1': sample_results[dist]['w1_distance'],
                'ks': sample_results[dist]['ks_statistic']
            }
            for dist in sample_results.keys()
        ])
        
        sample_df['rank_aic'] = sample_df['aic'].rank()
        sample_df['rank_bic'] = sample_df['bic'].rank()
        sample_df['rank_w1'] = sample_df['w1'].rank()
        sample_df['rank_ks'] = sample_df['ks'].rank()
        
        for _, row in sample_df.iterrows():
            dist = row['dist']
            aggregate[dist]['rank_by_aic'].append(row['rank_aic'])
            aggregate[dist]['rank_by_bic'].append(row['rank_bic'])
            aggregate[dist]['rank_by_w1'].append(row['rank_w1'])
            aggregate[dist]['rank_by_ks'].append(row['rank_ks'])
    
    # Compute summary statistics
    for dist in dist_names:
        for metric in ['aic', 'bic', 'w1_distance', 'ks_statistic', 'ad_statistic', 'nll']:
            values = aggregate[dist][metric]
            # Remove NaN values for statistics
            clean_values = [v for v in values if not (np.isnan(v) if isinstance(v, float) else False)]
            if len(clean_values) > 0:
                aggregate[dist][f'{metric}_mean'] = np.mean(clean_values)
                aggregate[dist][f'{metric}_std'] = np.std(clean_values)
                aggregate[dist][f'{metric}_median'] = np.median(clean_values)
            else:
                aggregate[dist][f'{metric}_mean'] = np.nan
                aggregate[dist][f'{metric}_std'] = np.nan
                aggregate[dist][f'{metric}_median'] = np.nan
    
    return aggregate


def create_ranking_table(aggregate_stats, all_results):
    """Create a ranking table for all distributions"""
    
    ranking_data = []
    
    for dist, stats in aggregate_stats.items():
        # Count how many times this distribution ranked #1 by AIC
        times_ranked_1st = sum(1 for r in stats['rank_by_aic'] if r == 1.0)
        
        ranking_data.append({
            'distribution': dist,
            'n_params': stats['n_params'],
            'mean_aic': stats['aic_mean'],
            'std_aic': stats['aic_std'],
            'mean_bic': stats['bic_mean'],
            'std_bic': stats['bic_std'],
            'mean_w1': stats['w1_distance_mean'],
            'std_w1': stats['w1_distance_std'],
            'mean_ks': stats['ks_statistic_mean'],
            'std_ks': stats['ks_statistic_std'],
            'times_ranked_1st': times_ranked_1st
        })
    
    df = pd.DataFrame(ranking_data)
    
    # Compute overall ranking
    df['rank_by_aic'] = df['mean_aic'].rank()
    df['rank_by_bic'] = df['mean_bic'].rank()
    df['rank_by_w1'] = df['mean_w1'].rank()
    df['rank_by_ks'] = df['mean_ks'].rank()
    
    # Overall rank (average of individual ranks, ignoring NaN)
    rank_cols = ['rank_by_aic', 'rank_by_bic', 'rank_by_w1', 'rank_by_ks']
    df['overall_rank'] = df[rank_cols].mean(axis=1, skipna=True)
    
    # Sort by overall rank
    df = df.sort_values('overall_rank')
    
    return df


def generate_summary_report(mechanism, ranking_df, all_results, aggregate_stats, output_file):
    """Generate a comprehensive text summary report"""
    
    with open(output_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write(f"DISTRIBUTION ANALYSIS REPORT - {mechanism.upper()} MECHANISM\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of Samples Analyzed: {len(all_results)}\n")
        f.write(f"FPTs per Sample: {all_results[0]['summary_stats']['n_samples']}\n\n")
        
        f.write("-"*70 + "\n")
        f.write("AGGREGATE RANKING TABLE\n")
        f.write("-"*70 + "\n\n")
        f.write(ranking_df.to_string(index=False))
        f.write("\n\n")
        
        f.write("-"*70 + "\n")
        f.write("DETAILED DISTRIBUTION STATISTICS\n")
        f.write("-"*70 + "\n\n")
        
        for _, row in ranking_df.iterrows():
            dist = row['distribution']
            f.write(f"\n{dist.upper()}:\n")
            f.write(f"  Parameters: {row['n_params']}\n")
            f.write(f"  Mean AIC: {row['mean_aic']:.2f} ± {row['std_aic']:.2f}\n")
            f.write(f"  Mean BIC: {row['mean_bic']:.2f} ± {row['std_bic']:.2f}\n")
            f.write(f"  Mean W1 distance: {row['mean_w1']:.3f} ± {row['std_w1']:.3f} \n")
            f.write(f"  Mean KS statistic: {row['mean_ks']:.5f} ± {row['std_ks']:.5f}\n")
            f.write(f"  Times ranked #1 (by AIC): {row['times_ranked_1st']}/{len(all_results)}\n")
            f.write(f"  Overall rank: {row['overall_rank']:.2f}\n")
        
        f.write("\n" + "-"*70 + "\n")
        f.write("RECOMMENDATION\n")
        f.write("-"*70 + "\n\n")
        
        best_dist = ranking_df.iloc[0]['distribution']
        best_row = ranking_df.iloc[0]
        
        f.write(f"Best Distribution: {best_dist.upper()}\n\n")
        f.write(f"Justification:\n")
        f.write(f"  - Lowest mean AIC: {best_row['mean_aic']:.2f}\n")
        f.write(f"  - Lowest mean BIC: {best_row['mean_bic']:.2f}\n")
        f.write(f"  - Ranked #1 in {best_row['times_ranked_1st']}/{len(all_results)} samples ")
        f.write(f"({100*best_row['times_ranked_1st']/len(all_results):.1f}%)\n")
        f.write(f"  - Number of parameters: {best_row['n_params']}\n")
        
        if best_dist == 'invgauss':
            f.write("\nTheoretical Motivation:\n")
            f.write("  The Inverse Gaussian (Wald) distribution is theoretically motivated\n")
            f.write("  for first passage times. Cell growth follows an Ornstein-Uhlenbeck\n")
            f.write("  stochastic differential equation, and division occurs when size\n")
            f.write("  crosses a threshold. For Brownian motion with drift, the first\n")
            f.write("  passage time follows an Inverse Gaussian distribution.\n")
        
        f.write("\n" + "-"*70 + "\n")
        f.write("SUMMARY STATISTICS OF FPT DATA\n")
        f.write("-"*70 + "\n\n")
        
        # Average summary statistics across all samples
        avg_stats = {key: np.mean([r['summary_stats'][key] for r in all_results])
                    for key in all_results[0]['summary_stats'].keys() if key != 'n_samples'}
        
        f.write(f"Mean of means: {avg_stats['mean']:.2f} \n")
        f.write(f"Mean of std devs: {avg_stats['std']:.2f} \n")
        f.write(f"Mean of medians: {avg_stats['median']:.2f} \n")
        f.write(f"Mean skewness: {avg_stats['skewness']:.3f}\n")
        f.write(f"Mean kurtosis: {avg_stats['kurtosis']:.3f}\n")
        f.write(f"Mean CV: {avg_stats['cv']:.3f}\n")
        
        f.write("\n" + "-"*70 + "\n")
        f.write("NEXT STEPS\n")
        f.write("-"*70 + "\n\n")
        f.write("1. Use the recommended distribution for neural network training\n")
        f.write("2. Update network output layer to predict distribution parameters\n")
        f.write(f"3. Replace 721-dimensional histogram with {best_row['n_params']}-parameter model\n")
        f.write("4. Train network to predict parameters using MLE-based loss\n")
        f.write("5. Compare performance with histogram-based approach\n\n")
        
        f.write("="*70 + "\n")


def plot_w1_distance_comparison(mechanism, dirs):
    """
    Create visualization comparing W1 distances across all fitted distributions.
    
    This function loads the comprehensive results CSV and creates a figure with two subplots:
    - Left: Histogram (probability density) of W1 distances for each distribution
    - Right: Empirical CDF of W1 distances for each distribution
    
    Args:
        mechanism: str, mechanism name ('sizer' or 'adder')
        dirs: dict with directory paths including 'mechanism' key
    
    Returns:
        None (saves figure to disk)
    """
    # Path to the comprehensive CSV file
    csv_file = os.path.join(dirs['mechanism'], 'all_samples_all_distributions.csv')
    
    # Check if CSV exists
    if not os.path.exists(csv_file):
        print(f"Warning: CSV file not found: {csv_file}")
        return
    
    # Load the CSV
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return
    
    # Extract W1 distance columns (columns ending with '_w1_distance')
    w1_cols = [col for col in df.columns if col.endswith('_w1_distance')]
    
    if len(w1_cols) == 0:
        print(f"Warning: No W1 distance columns found in {csv_file}")
        return
    
    # Extract distribution names from column names
    dist_names = [col.replace('_w1_distance', '') for col in w1_cols]
    
    # Prepare data and filter out NaN values
    # Also extract n_params for each distribution
    w1_data = {}
    n_params_data = {}
    for dist_name, col in zip(dist_names, w1_cols):
        values = df[col].dropna().values
        if len(values) > 0:
            w1_data[dist_name] = values
            
            # Try to extract n_params for this distribution
            n_params_col = f'{dist_name}_n_params'
            if n_params_col in df.columns:
                # Get the first valid (non-NaN) n_params value
                n_params_values = df[n_params_col].dropna().values
                if len(n_params_values) > 0:
                    try:
                        n_params = int(n_params_values[0])
                        n_params_data[dist_name] = n_params
                    except (ValueError, TypeError):
                        n_params_data[dist_name] = None
                else:
                    n_params_data[dist_name] = None
            else:
                n_params_data[dist_name] = None
    
    if len(w1_data) == 0:
        print(f"Warning: No valid W1 distance data found after filtering NaNs")
        return
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Define colors for consistency across subplots
    # Use tab20 for up to 20 distributions, otherwise use a continuous colormap
    if len(w1_data) <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, len(w1_data)))
    elif len(w1_data) <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, len(w1_data)))
    else:
        colors = plt.cm.viridis(np.linspace(0, 1, len(w1_data)))
    
    # Left subplot: Histogram (probability density)
    for (dist_name, values), color in zip(w1_data.items(), colors):
        # Create label with parameter count if available
        n_params = n_params_data.get(dist_name)
        if n_params is not None:
            label = f'{dist_name} (n={n_params})'
        else:
            label = dist_name
        
        ax1.hist(values, bins='auto', alpha=0.5, label=label, 
                density=True, color=color, edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Wasserstein-1 Distance', fontsize=12)
    ax1.set_xlim([0, 0.05])
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title('Probability Density of W1 Distances', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Right subplot: Empirical CDF
    for (dist_name, values), color in zip(w1_data.items(), colors):
        # Create label with parameter count if available
        n_params = n_params_data.get(dist_name)
        if n_params is not None:
            label = f'{dist_name} (n={n_params})'
        else:
            label = dist_name
        
        # Sort values for ECDF
        sorted_values = np.sort(values)
        # Calculate cumulative probabilities
        cumulative_prob = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        ax2.plot(sorted_values, cumulative_prob, label=label, 
                color=color, linewidth=2, alpha=0.8)
    
    ax2.set_xlabel('Wasserstein-1 Distance', fontsize=12)
    ax2.set_xlim([0, 0.05])
    ax2.set_ylabel('Cumulative Probability', fontsize=12)
    ax2.set_title('Empirical CDF of W1 Distances', fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.02])
    
    # Overall title
    fig.suptitle(f'W1 Distance Comparison - {mechanism.upper()} Mechanism', 
                fontsize=15, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(dirs['mechanism'], 'w1_distance_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved W1 distance comparison plot to: {output_path}")


def plot_fpt_distribution_comparison_from_FPTs(
    *,
    k_per_entry: int = 100,
    max_entries: int | None = None,
    seed: int = 0,
    base_dir: str = "distribution_analysis_results",
    out_name: str = "fpt_distribution_comparison.png",
    # xd controls
    xd_bins: int | str = "auto",
    xd_clip_quantiles: tuple = (0.01, 0.99),
    xd_log_x: bool = False,
    exp_clip: float = 700.0,  # prevents overflow in exp(alpha*T)
    # parameter histogram controls
    param_bins: int | str = 40,
    param_clip_quantiles: tuple = (0.01, 0.99),
    param_log_x: dict | None = None,  # e.g. {"u0": True, "tau_u": True}
) -> None:
    """
    Compare overall distributions between sizer and adder using *raw FPT samples* and
    per-entry parameters, producing a 3x3 panel figure:

      (1) FPT PDF (sampled raw FPTs)
      (2) FPT CDF (sampled raw FPTs)
      (3) xd distribution, computed per sampled FPT as:
            xd = xb * exp(alpha * T)
          where xb, alpha are per-entry parameters and T is the sampled FPT.

      (4) xb distribution (per-entry)
      (5) alpha distribution (per-entry)
      (6) u0 distribution (per-entry)   [MOD: adder shows 2*u0]
      (7) mu_u distribution (per-entry)
      (8) sigma_u distribution (per-entry) [MOD: adder shows 2*sigma_u]
      (9) tau_u distribution (per-entry)

    Notes:
      - We sample k_per_entry FPT values from each entry in FTPs_list[i]. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/sparse_affine_lasso_exclusive_equations.txt)
      - We read per-entry parameters from params_list[i] with expected structure:
          p['u0'], p['barrier']['xb'], p['barrier']['alpha'], p['theta_u']['mu_u'],
          p['theta_u']['sigma_u'], p['theta_u']['tau_u'] [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/sparse_affine_lasso_exclusive_equations.txt)
      - For adder only, histogram plots use 2*u0 and 2*sigma_u (labels indicate this).
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    print("\n" + "=" * 70)
    print("GENERATING FPT + xd + PARAM DISTRIBUTION COMPARISON (RAW SAMPLING): SIZER VS ADDER")
    print("=" * 70 + "\n")

    os.makedirs(base_dir, exist_ok=True)

    # Bin edges identical to your previous approach (for FPT PDF/CDF)
    bin_edges = get_FTPD_bins()  # e.g., np.arange(0, 360 + 0.5, 0.5) [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/sparse_affine_lasso_exclusive_equations.txt)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = float(bin_edges[1] - bin_edges[0])

    rng = np.random.default_rng(seed)

    def _to_scalar(x):
        try:
            if hasattr(x, "detach"): x = x.detach()
            if hasattr(x, "cpu"): x = x.cpu()
            if hasattr(x, "numpy"): x = x.numpy()
            if isinstance(x, (list, tuple, np.ndarray)):
                x = np.asarray(x).reshape(-1)
                if x.size == 0:
                    return np.nan
                x = x[0]
            return float(x)
        except Exception:
            return np.nan

    def _clip_for_display(x, q=(0.01, 0.99)):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return x
        qlo, qhi = q
        if qlo is None or qhi is None:
            return x
        if not (0.0 <= qlo < qhi <= 1.0):
            return x
        lo = np.quantile(x, qlo)
        hi = np.quantile(x, qhi)
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            return x[(x >= lo) & (x <= hi)]
        return x

    if param_log_x is None:
        param_log_x = {}

    # Storage
    fpt_samples = {}
    xd_samples = {}
    param_samples = {}  # per mechanism dict of lists for each param

    wanted_params = ["xb", "alpha", "u0", "mu_u", "sigma_u", "tau_u"]
    for mech in ["sizer", "adder"]:
        param_samples[mech] = {k: [] for k in wanted_params}

    # -------- Load and aggregate per mechanism --------
    for mechanism in ["sizer", "adder"]:
        print(f"Loading {mechanism} training data...")
        try:
            training_data = FPTDDataset(mechanism, "train")
            n_entries = len(training_data)
            print(f"✓ Loaded {n_entries} entries for {mechanism}")

            n_use = n_entries if max_entries is None else min(max_entries, n_entries)
            if n_use < n_entries:
                print(f"  Using only first {n_use} entries (max_entries={max_entries})")

            # Require FTPs_list and params_list
            if not hasattr(training_data, "FTPs_list") or len(training_data.FTPs_list) == 0:
                print(f"✗ No FTPs_list found for {mechanism}; skipping.")
                continue
            if not hasattr(training_data, "params_list") or len(training_data.params_list) == 0:
                print(f"✗ No params_list found for {mechanism}; skipping.")
                continue

            fpt_collected = []
            xd_collected = []

            for i in range(n_use):
                p = training_data.params_list[i]
                if not isinstance(p, dict):
                    continue

                # expected structure: barrier + theta_u [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/sparse_affine_lasso_exclusive_equations.txt)
                barrier = p.get("barrier", {}) if isinstance(p.get("barrier", {}), dict) else {}
                theta_u = p.get("theta_u", {}) if isinstance(p.get("theta_u", {}), dict) else {}

                u0 = _to_scalar(p.get("u0", np.nan))
                xb = _to_scalar(barrier.get("xb", np.nan))
                alpha = _to_scalar(barrier.get("alpha", np.nan))
                mu_u = _to_scalar(theta_u.get("mu_u", np.nan))
                sigma_u = _to_scalar(theta_u.get("sigma_u", np.nan))
                tau_u = _to_scalar(theta_u.get("tau_u", np.nan))

                # store per-entry params (raw values)
                if np.isfinite(xb): param_samples[mechanism]["xb"].append(xb)
                if np.isfinite(alpha): param_samples[mechanism]["alpha"].append(alpha)
                if np.isfinite(u0) and u0 > 0: param_samples[mechanism]["u0"].append(u0)
                if np.isfinite(mu_u): param_samples[mechanism]["mu_u"].append(mu_u)
                if np.isfinite(sigma_u): param_samples[mechanism]["sigma_u"].append(sigma_u)
                if np.isfinite(tau_u): param_samples[mechanism]["tau_u"].append(tau_u)

                # Need xb and alpha to compute xd
                if not (np.isfinite(xb) and xb > 0 and np.isfinite(alpha)):
                    continue

                # FPT array
                arr = training_data.FTPs_list[i]  # raw FPTs for entry i [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/sparse_affine_lasso_exclusive_equations.txt)
                if hasattr(arr, "detach"): arr = arr.detach()
                if hasattr(arr, "cpu"): arr = arr.cpu()
                if hasattr(arr, "numpy"): arr = arr.numpy()

                arr = np.asarray(arr, dtype=float).reshape(-1)
                arr = arr[np.isfinite(arr) & (arr > 0)]
                if arr.size == 0:
                    continue

                # Sample k_per_entry FPTs
                if arr.size >= k_per_entry:
                    T_pick = rng.choice(arr, size=k_per_entry, replace=False)
                else:
                    T_pick = rng.choice(arr, size=k_per_entry, replace=True)

                fpt_collected.append(T_pick)

                # Compute xd = xb * exp(alpha * T)
                expo = np.clip(alpha * T_pick, -exp_clip, exp_clip)
                xd = xb * np.exp(expo)
                xd = xd[np.isfinite(xd) & (xd > 0)]
                if xd.size > 0:
                    xd_collected.append(xd)

            if len(fpt_collected) == 0:
                print(f"✗ No valid FPT samples collected for {mechanism}; skipping.")
                continue

            fpt_all = np.concatenate(fpt_collected, axis=0)
            fpt_samples[mechanism] = fpt_all
            print(f"✓ Collected {fpt_all.size} sampled FPTs for {mechanism} "
                  f"({k_per_entry} per entry × ~{len(fpt_all)//k_per_entry} entries)")

            if len(xd_collected) == 0:
                print(f"✗ No valid xd samples computed for {mechanism}; xd panel may be empty.")
            else:
                xd_all = np.concatenate(xd_collected, axis=0)
                xd_samples[mechanism] = xd_all
                print(f"✓ Collected {xd_all.size} sampled xd values for {mechanism}")

        except Exception as e:
            print(f"✗ Error loading {mechanism} data: {e}")
            print(f"  Skipping {mechanism} mechanism")
            continue

    if len(fpt_samples) < 2:
        print("\n✗ Could not load FPT samples for both mechanisms. Skipping plot.")
        return

    # -------- FPT PDF/CDF --------
    hist_data = {}
    stats_text_fpt = {}
    for mechanism in ["sizer", "adder"]:
        x = fpt_samples[mechanism]
        counts, _ = np.histogram(x, bins=bin_edges)
        pdf = counts.astype(float) / (np.sum(counts) * bin_width)
        cdf = np.cumsum(pdf * bin_width)
        hist_data[mechanism] = (pdf, cdf)

        mean_val = float(np.mean(x))
        median_val = float(np.median(x))
        std_val = float(np.std(x, ddof=1))
        cv_val = std_val / mean_val if mean_val != 0 else 0.0
        stats_text_fpt[mechanism] = (
            f"{mechanism.capitalize()}: μ={mean_val:.1f}, med={median_val:.1f}, "
            f"σ={std_val:.1f}, CV={cv_val:.2f}, N={x.size}"
        )

    # -------- xd stats --------
    stats_text_xd = {}
    for mechanism in ["sizer", "adder"]:
        if mechanism not in xd_samples:
            stats_text_xd[mechanism] = f"{mechanism.capitalize()}: (no xd data)"
            continue
        x = xd_samples[mechanism]
        mean_val = float(np.mean(x))
        median_val = float(np.median(x))
        std_val = float(np.std(x, ddof=1))
        cv_val = std_val / mean_val if mean_val != 0 else 0.0
        stats_text_xd[mechanism] = (
            f"{mechanism.capitalize()}: μ={mean_val:.3g}, med={median_val:.3g}, "
            f"σ={std_val:.3g}, CV={cv_val:.2f}, N={x.size}"
        )

    # -------- param stats (note: adder plotted as 2*u0 and 2*sigma_u, but stats box matches plotted values) --------
    stats_text_param = {mech: {} for mech in ["sizer", "adder"]}

    def _get_plotted_param(mech: str, key: str):
        """Return array for plotting, applying adder-specific scaling for u0, mu_u, and sigma_u."""
        vals = np.asarray(param_samples[mech][key], float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return vals
        if mech == "adder" and key in ("u0", "mu_u", "sigma_u"):
            return 2.0 * vals
        return vals

    def _legend_name(mech: str, key: str):
        """Legend label: mention scaling for adder on u0, mu_u, and sigma_u."""
        if mech == "adder" and key == "u0":
            return "Adder (2·u0)"
        if mech == "adder" and key == "mu_u":
            return "Adder (2·μu)"
        if mech == "adder" and key == "sigma_u":
            return "Adder (2·σu)"
        return mech.capitalize()

    def _axis_label(key: str):
        """Axis label: reflect scaling in label for u0, mu_u, and sigma_u panels."""
        if key == "u0":
            return "u0 (sizer) / 2·u0 (adder)"
        if key == "mu_u":
            return "mu_u (sizer) / 2·mu_u (adder)"
        if key == "sigma_u":
            return "sigma_u (sizer) / 2·sigma_u (adder)"
        return key

    for mech in ["sizer", "adder"]:
        for k in ["xb", "alpha", "u0", "mu_u", "sigma_u", "tau_u"]:
            vals_plot = _get_plotted_param(mech, k)
            if vals_plot.size == 0:
                stats_text_param[mech][k] = f"{mech.capitalize()}: (no {k})"
            else:
                stats_text_param[mech][k] = (
                    f"{_legend_name(mech, k)}: μ={np.mean(vals_plot):.3g}, med={np.median(vals_plot):.3g}, N={vals_plot.size}"
                )

    # -------- Plot 3x3 --------
    fig, axes = plt.subplots(3, 3, figsize=(21, 15))
    colors = {"sizer": "steelblue", "adder": "darkorange"}

    ax_fpt_pdf = axes[0, 0]
    ax_fpt_cdf = axes[0, 1]
    ax_xd = axes[0, 2]
    ax_xb = axes[1, 0]
    ax_alpha = axes[1, 1]
    ax_u0 = axes[1, 2]
    ax_mu = axes[2, 0]
    ax_sig = axes[2, 1]
    ax_tau = axes[2, 2]

    # ---- FPT PDF/CDF ----
    for mechanism in ["sizer", "adder"]:
        pdf, cdf = hist_data[mechanism]
        color = colors[mechanism]
        ax_fpt_pdf.plot(bin_centers, pdf, label=mechanism.capitalize(), color=color, linewidth=2)
        ax_fpt_cdf.plot(bin_centers, cdf, label=mechanism.capitalize(), color=color, linewidth=2)

    ax_fpt_pdf.set_xlabel("First Passage Time", fontsize=11)
    ax_fpt_pdf.set_ylabel("Probability Density", fontsize=11)
    ax_fpt_pdf.set_title("FPT PDF (sampled raw FPTs)", fontsize=12, fontweight="bold")
    ax_fpt_pdf.grid(True, alpha=0.3)
    ax_fpt_pdf.legend(loc="best", fontsize=9)

    text_y_pos = 0.35
    for mechanism in ["sizer", "adder"]:
        ax_fpt_pdf.text(
            0.02, text_y_pos, stats_text_fpt[mechanism],
            transform=ax_fpt_pdf.transAxes, fontsize=8,
            verticalalignment="top", horizontalalignment="left",
            bbox=dict(boxstyle="round", facecolor=colors[mechanism], alpha=0.2)
        )
        text_y_pos -= 0.12

    ax_fpt_cdf.set_xlabel("First Passage Time", fontsize=11)
    ax_fpt_cdf.set_ylabel("Cumulative Probability", fontsize=11)
    ax_fpt_cdf.set_title("FPT CDF (sampled raw FPTs)", fontsize=12, fontweight="bold")
    ax_fpt_cdf.grid(True, alpha=0.3)
    ax_fpt_cdf.set_ylim([0, 1.02])
    ax_fpt_cdf.legend(loc="lower right", fontsize=9)

    # ---- xd ----
    for mechanism in ["sizer", "adder"]:
        if mechanism not in xd_samples:
            continue
        x = _clip_for_display(xd_samples[mechanism], xd_clip_quantiles)
        ax_xd.hist(
            x, bins=xd_bins, density=True, alpha=0.45, color=colors[mechanism],
            edgecolor="black", linewidth=0.5, label=mechanism.capitalize()
        )

    ax_xd.set_xlabel(r"$x_d = x_b \exp(\alpha T)$", fontsize=11)
    ax_xd.set_ylabel("Density", fontsize=11)
    ax_xd.set_title("xd distribution (from sampled T)", fontsize=12, fontweight="bold")
    ax_xd.grid(True, alpha=0.3)
    ax_xd.legend(loc="best", fontsize=9)
    if xd_log_x:
        ax_xd.set_xscale("log")

    text_y_pos = 0.35
    for mechanism in ["sizer", "adder"]:
        ax_xd.text(
            0.02, text_y_pos, stats_text_xd.get(mechanism, ""),
            transform=ax_xd.transAxes, fontsize=8,
            verticalalignment="top", horizontalalignment="left",
            bbox=dict(boxstyle="round", facecolor=colors[mechanism], alpha=0.2)
        )
        text_y_pos -= 0.12

    # ---- Parameter histogram helper (adder scaling applied for u0, sigma_u) ----
    def _param_panel(ax, key, title, *, logx=False):
        for mechanism in ["sizer", "adder"]:
            vals = _get_plotted_param(mechanism, key)
            if vals.size == 0:
                continue
            vals_plot = _clip_for_display(vals, param_clip_quantiles)
            ax.hist(
                vals_plot, bins=param_bins, density=True, alpha=0.45,
                color=colors[mechanism], edgecolor="black", linewidth=0.5,
                label=_legend_name(mechanism, key)
            )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(_axis_label(key), fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9)
        if logx:
            ax.set_xscale("log")

        # annotate
        text_y_pos = 0.35
        for mechanism in ["sizer", "adder"]:
            ax.text(
                0.02, text_y_pos, stats_text_param[mechanism][key],
                transform=ax.transAxes, fontsize=8,
                verticalalignment="top", horizontalalignment="left",
                bbox=dict(boxstyle="round", facecolor=colors[mechanism], alpha=0.2)
            )
            text_y_pos -= 0.12

    _param_panel(ax_xb, "xb", r"$x_b$ distribution", logx=bool(param_log_x.get("xb", False)))
    _param_panel(ax_alpha, "alpha", r"$\alpha$ distribution", logx=bool(param_log_x.get("alpha", False)))
    _param_panel(ax_u0, "u0", r"$u_0$ distribution (Adder shown as $2u_0$)", logx=bool(param_log_x.get("u0", False)))
    _param_panel(ax_mu, "mu_u", r"$\mu_u$ distribution (Adder shown as $2\mu_u$)", logx=bool(param_log_x.get("mu_u", False)))
    _param_panel(ax_sig, "sigma_u", r"$\sigma_u$ distribution (Adder shown as $2\sigma_u$)", logx=bool(param_log_x.get("sigma_u", False)))
    _param_panel(ax_tau, "tau_u", r"$\tau_u$ distribution", logx=bool(param_log_x.get("tau_u", False)))

    fig.suptitle(
        "Sizer vs Adder: FPT PDF/CDF + xd + parameter distributions (raw sampling)\n"
        "Note: Adder plotted with 2·u0, 2·μ_u and 2·σu",
        fontsize=16, fontweight="bold", y=0.995
    )
    plt.tight_layout()

    output_path = os.path.join(base_dir, out_name)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n✓ Saved figure to: {output_path}")
    print("=" * 70 + "\n")
def export_gengamma_with_log_params(
    mechanism: str,
    dirs: dict,
    *,
    in_name: str = "all_samples_all_distributions.csv",
    out_name: str = "gengamma_with_logparams.csv",
) -> str:
    """
    Load the per-sample results CSV and export a new CSV with:
      - core sample metadata columns
      - *all* gengamma-related columns already present
      - computed interpretable parameters (mu_log, sigma2_log, p)

    Columns copied verbatim if present:
      ['sample_idx','u0','xb','alpha','mu_u','sigma_u','tau_u','mechanismType']

    Gengamma parameters are expected as:
      gengamma_param_a, gengamma_param_c, gengamma_param_scale
    (loc is optional; if present and != 0 a warning row entry is kept.)

    Returns: path to written CSV.
    """
    # --- robust digamma/trigamma support (SciPy preferred; mpmath fallback)
    try:
        from scipy.special import digamma as _digamma, polygamma as _polygamma
        def _psi(a):    return _digamma(a)
        def _psi1(a):   return _polygamma(1, a)
    except Exception:
        try:
            import mpmath as mp
            def _psi(a):    return float(mp.digamma(a))
            def _psi1(a):   return float(mp.dpsi(1, a))
        except Exception as e:
            raise RuntimeError("Need scipy.special or mpmath for digamma/trigamma") from e

    # --- load the per-sample CSV
    in_csv = os.path.join(dirs['mechanism'], in_name)
    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")
    df = pd.read_csv(in_csv)

    # --- core columns to preserve (if present)
    core_cols = ["sample_idx", "u0", "xb", "alpha", "mu_u", "sigma_u", "tau_u", "mechanismType"]
    present_core = [c for c in core_cols if c in df.columns]

    # --- collect gengamma-related columns
    gg_cols = [c for c in df.columns if c.startswith("gengamma_")]
    # prefer standard SciPy parameter names; keep all others as pass-through
    cand_a     = [c for c in gg_cols if c.lower() == "gengamma_param_a"]
    cand_c     = [c for c in gg_cols if c.lower() == "gengamma_param_c"]
    cand_scale = [c for c in gg_cols if c.lower() == "gengamma_param_scale"]
    cand_loc   = [c for c in gg_cols if c.lower() == "gengamma_param_loc"]

    if not (cand_a and cand_c and cand_scale):
        # try to guess from any gengamma_param_* naming
        # (fallback to first 3 param columns if exact names missing)
        guess_params = [c for c in gg_cols if c.startswith("gengamma_param_")]
        # keep stable order
        guess_params = sorted(guess_params)
        # try to map synonyms
        amap = { "a": None, "c": None, "scale": None, "loc": None }
        for g in guess_params:
            low = g.lower()
            if amap["a"] is None and ("_a" in low or "_shape" in low or low.endswith("_k")):
                amap["a"] = g
            elif amap["c"] is None and ("_c" in low or "_shape2" in low):
                amap["c"] = g
            elif amap["scale"] is None and ("_scale" in low):
                amap["scale"] = g
            elif amap["loc"] is None and ("_loc" in low):
                amap["loc"] = g
        # finalize
        a_col = amap["a"]
        c_col = amap["c"]
        s_col = amap["scale"]
        l_col = amap["loc"]
    else:
        a_col = cand_a[0]; c_col = cand_c[0]; s_col = cand_scale[0]
        l_col = cand_loc[0] if cand_loc else None

    missing = [name for name, col in [("a",a_col),("c",c_col),("scale",s_col)] if col is None or col not in df.columns]
    if missing:
        raise ValueError(f"Could not find gengamma parameter columns for {missing} in {in_csv}")

    # --- compute (mu, sigma^2, p) for each row
    a = pd.to_numeric(df[a_col], errors="coerce").to_numpy(float)
    c = pd.to_numeric(df[c_col], errors="coerce").to_numpy(float)
    s = pd.to_numeric(df[s_col], errors="coerce").to_numpy(float)
    if l_col and l_col in df.columns:
        loc = pd.to_numeric(df[l_col], errors="coerce").to_numpy(float)
    else:
        loc = np.zeros_like(a)

    # we assume loc == 0; if not, we still compute using y=(x-loc)/s
    # interpretable parameters on log scale:
    # mu = log s + psi(a)/c ; sigma^2 = psi1(a)/c^2 ; p = 1/sqrt(c)   (loc=0)  [1](https://brilliant.org/wiki/digamma-function/)[2](https://coderspacket.com/posts/generalized-gamma-distribution-in-python/)
    mu_log    = np.log(np.maximum(s, 1e-300)) + np.array([_psi(ai) for ai in a]) / c
    sigma2_log= np.array([_psi1(ai) for ai in a]) / (c**2)
    p_shape   = 1.0/np.sqrt(np.maximum(c, 1e-300))

    # --- assemble export dataframe
    keep_cols = list(dict.fromkeys(present_core + gg_cols))  # de-dup, keep order
    out = df[keep_cols].copy()
    out["gengamma_mu_log"]     = mu_log
    out["gengamma_sigma2_log"] = sigma2_log
    out["gengamma_p"]          = p_shape
    if l_col and (out[l_col].abs() > 1e-12).any():
        # keep an explicit note in case some fits had nonzero loc
        out["gengamma_loc_warning_nonzero"] = (out[l_col].abs() > 1e-12).astype(int)

    out_csv = os.path.join(dirs['mechanism'], out_name)
    out.to_csv(out_csv, index=False)
    print(f"✓ Saved gengamma + (mu,sigma^2,p) export to: {out_csv}")
    return out_csv


def validate_gengamma_transform(
    mechanism: str,
    dirs: dict,
    *,
    in_name: str = "gengamma_with_logparams.csv",
    n_samples: int = 20000,
    seed: int = 0,
    # W1 acceptance (absolute and normalized by median):
    w1_abs_tol: float = 5e-4,
    w1_rel_tol: float = 5e-4,
    out_report_name: str = "gengamma_transform_validation.txt",
) -> str:
    """
    Validate the equivalence between SciPy's gengamma(a, c, loc=0, scale=s) parameterization
    and the interpretable (mu, sigma^2, p) parameterization by Monte-Carlo Wasserstein-1 (W1)
    distances per row of the input CSV produced by export_gengamma_with_log_params().

    Procedure per row:
      (1) Draw xA ~ gengamma(a, c, scale=s, loc=0) with n_samples iid variates.
      (2) Convert (mu, sigma^2, p) -> (aB, cB, sB):
            cB = 1/p^2
            solve aB > 0 from psi1(aB) = sigma^2 * cB^2   (trigamma inversion; monotone 1D)
            sB = exp( mu - psi(aB) / cB )
          Then draw xB ~ gengamma(aB, cB, scale=sB, loc=0).
      (3) Compute empirical 1D W1 distance between xA and xB.
    Summarize W1 statistics across rows and report PASS rate under given tolerances.

    Notes
    -----
    * SciPy's generalized gamma takes shape parameters in order (a, c) for all methods
      including rvs/pdf (this function asserts that at runtime).  (SciPy docs)   [1]
    * psi  := digamma  = d/dx logGamma(x)
      psi1 := trigamma = d^2/dx^2 logGamma(x) = d(psi)/dx (NIST DLMF §5.15)   [2]

    [1] https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gengamma.html
    [2] https://dlmf.nist.gov/5.15
    """
    # --- SciPy RNG + special
    try:
        from scipy.stats import gengamma as _gengamma
        from scipy.special import digamma as _digamma, polygamma as _polygamma
    except Exception as e:
        raise RuntimeError(
            "SciPy is required (scipy.stats.gengamma and scipy.special)."
        ) from e

    # shapes sanity check: SciPy gengamma must expose "a, c"
    assert getattr(_gengamma, "shapes", "") == "a, c", \
        f"Unexpected gengamma.shapes={_gengamma.shapes}; expected 'a, c' (SciPy)."

    # aliases
    def _psi(a):  # digamma
        return _digamma(a)

    def _psi1(a):  # trigamma
        return _polygamma(1, a)

    # simple 1D Wasserstein-1: mean absolute diff of sorted samples
    def _w1(x, y):
        x = np.sort(np.asarray(x, float))
        y = np.sort(np.asarray(y, float))
        n = min(len(x), len(y))
        return float(np.mean(np.abs(x[:n] - y[:n])))

    # invert trigamma: solve psi1(a) = target for a>0 using bisection (psi1 strictly decreasing)
    def _solve_for_a(target, a_lo=1e-8, a_hi=1e8, tol=1e-12, max_iter=120):
        if not (np.isfinite(target) and target > 0):
            raise ValueError(f"Target for trigamma inversion must be positive; got {target}")
        f_lo = _psi1(a_lo) - target  # -> +inf as a_lo->0+
        f_hi = _psi1(a_hi) - target  # ~ 1/a_hi - target < 0 for large a_hi
        # widen hi if needed until sign change
        iters_guard = 0
        while f_lo * f_hi > 0 and iters_guard < 60:
            a_hi *= 2.0
            f_hi = _psi1(a_hi) - target
            iters_guard += 1
        lo, hi, flo, fhi = a_lo, a_hi, f_lo, f_hi
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            fm = _psi1(mid) - target
            if abs(fm) < tol:
                return float(mid)
            if flo * fm > 0:
                lo, flo = mid, fm
            else:
                hi, fhi = mid, fm
        return float(0.5 * (lo + hi))

    # --- load the export CSV
    in_csv = os.path.join(dirs['mechanism'], in_name)
    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")
    df = pd.read_csv(in_csv)

    # tolerant accessor (case-insensitive)
    def _get(col_name):
        if col_name in df.columns:
            return df[col_name]
        low = col_name.lower()
        for c in df.columns:
            if c.lower() == low:
                return df[c]
        raise KeyError(col_name)

    # required columns from exporter
    a = pd.to_numeric(_get("gengamma_param_a"), errors="coerce").to_numpy(float)
    c = pd.to_numeric(_get("gengamma_param_c"), errors="coerce").to_numpy(float)
    s = pd.to_numeric(_get("gengamma_param_scale"), errors="coerce").to_numpy(float)
    mu_log     = pd.to_numeric(_get("gengamma_mu_log"), errors="coerce").to_numpy(float)
    sigma2_log = pd.to_numeric(_get("gengamma_sigma2_log"), errors="coerce").to_numpy(float)
    p_shape    = pd.to_numeric(_get("gengamma_p"), errors="coerce").to_numpy(float)

    # RNG
    rng = np.random.default_rng(seed)

    w1_list, w1_rel_list = [], []
    n_rows = len(df)

    for i in range(n_rows):
        ai, ci, si = a[i], c[i], s[i]
        mu_i, sig2_i, p_i = mu_log[i], sigma2_log[i], p_shape[i]

        # basic validity
        if not (np.isfinite(ai) and ai > 0 and np.isfinite(ci) and ci > 0 and np.isfinite(si) and si > 0):
            continue
        if not (np.isfinite(mu_i) and np.isfinite(sig2_i) and sig2_i > 0 and np.isfinite(p_i) and p_i > 0):
            continue

        # (A) direct from (a, c, s) -- CORRECT SHAPE ORDER: rvs(a, c, ...)
        xA = _gengamma.rvs(ai, ci, scale=si, loc=0.0, size=n_samples, random_state=rng)

        # (B) from (mu, sigma^2, p) => (aB, cB, sB)
        cB = 1.0 / (p_i**2)
        aB = _solve_for_a(sig2_i * (cB**2))
        sB = np.exp(mu_i - _psi(aB) / cB)
        xB = _gengamma.rvs(aB, cB, scale=sB, loc=0.0, size=n_samples, random_state=rng)

        # empirical W1
        w1 = _w1(xA, xB)
        med = float(np.median(xA))
        denom = med if med > 0 else (float(np.mean(xA)) + 1e-12)
        w1_rel = w1 / denom

        w1_list.append(w1)
        w1_rel_list.append(w1_rel)

    w1_arr = np.array(w1_list, float)
    w1r_arr = np.array(w1_rel_list, float)
    n_ok = int(np.sum((w1_arr <= w1_abs_tol) | (w1r_arr <= w1_rel_tol)))
    frac_ok = n_ok / max(1, len(w1_arr))

    # report
    lines = []
    lines.append(f"Validation of gengamma <-> (mu,sigma^2,p) ({mechanism})")
    lines.append(f"Rows validated: {len(w1_arr)} / {n_rows}")
    if len(w1_arr) > 0:
        q = np.quantile
        lines.append(f"W1 abs:   mean={w1_arr.mean():.3e}, median={np.median(w1_arr):.3e}, "
                     f"q95={q(w1_arr,0.95):.3e}, max={w1_arr.max():.3e}")
        lines.append(f"W1 rel:   mean={w1r_arr.mean():.3e}, median={np.median(w1r_arr):.3e}, "
                     f"q95={q(w1r_arr,0.95):.3e}, max={w1r_arr.max():.3e}")
        lines.append(f"PASS rows (W1 <= {w1_abs_tol:g} or W1_rel <= {w1_rel_tol:g}): "
                     f"{n_ok}/{len(w1_arr)} ({100*frac_ok:.1f}%)")
        if frac_ok >= 0.99:
            lines.append("Conclusion: ✅ Transformation is consistent (empirical W1 near Monte‑Carlo error).")
        elif frac_ok >= 0.95:
            lines.append("Conclusion: ⚠️ Mostly consistent; a few rows exceed tolerance (increase n_samples or relax tolerances).")
        else:
            lines.append("Conclusion: ❌ Many rows exceed tolerance — re-check input columns or investigate outliers.")
    else:
        lines.append("No valid rows to validate.")

    out_path = os.path.join(dirs['mechanism'], out_report_name)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    # console summary
    print("—"*72)
    print("\n".join(lines))
    print("—"*72)
    print(f"✓ Saved validation report to: {out_path}")

    return out_path

def plot_gengamma_logparams_histograms(
    mechanism: str,
    dirs: dict,
    *,
    in_name: str = "gengamma_with_logparams.csv",
    out_name: str = "gengamma_logparams_histograms.png",
    bins: int = 40,
    clip_quantiles: tuple = (0.01, 0.99),
    density: bool = True,
    ncols: int = 3,
    figsize_per_row: tuple = (16, 3.6),
    prefer_alt_names: bool = True,
) -> str:
    """
    Load gengamma_with_logparams.csv and save a figure with histograms for:
      u0, xb, alpha, mu_u, sigma_u, tau_u,
      T, xd,
      gengamma_mu_log, gengamma_sigma2_log, gengamma_p

    Notes:
      - If T/xd are missing (or named differently), we skip them with a warning.
      - If prefer_alt_names=True, we also try a few common alternatives for T/xd:
          T alternatives: ["T", "t", "time", "division_time"]
          xd alternatives: ["xd", "x_d", "xdiv", "x_div", "xdivision"]

    Returns:
      Path to the saved figure.
    """
    import os
    import math
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    in_csv = os.path.join(dirs["mechanism"], in_name)
    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")

    df = pd.read_csv(in_csv)

    # Base columns you requested
    requested = [
        "u0", "xb", "alpha", "mu_u", "sigma_u", "tau_u",
        "T", "xd",
        "gengamma_mu_log", "gengamma_sigma2_log", "gengamma_p",
    ]

    # Optionally try alternative names for T and xd
    if prefer_alt_names:
        alt_T = ["T", "t", "time", "division_time"]
        alt_xd = ["xd", "x_d", "xdiv", "x_div", "xdivision", "x_division"]

        def pick_existing(candidates):
            for c in candidates:
                if c in df.columns:
                    return c
            # case-insensitive match
            low_map = {c.lower(): c for c in df.columns}
            for c in candidates:
                if c.lower() in low_map:
                    return low_map[c.lower()]
            return None

        T_col = pick_existing(alt_T)
        xd_col = pick_existing(alt_xd)

        # Replace "T"/"xd" placeholders with the actually-found column names (if any)
        final_cols = []
        for c in requested:
            if c == "T":
                if T_col is not None:
                    final_cols.append(T_col)
                else:
                    final_cols.append("T")  # will be filtered out below
            elif c == "xd":
                if xd_col is not None:
                    final_cols.append(xd_col)
                else:
                    final_cols.append("xd")  # will be filtered out below
            else:
                final_cols.append(c)
        requested = final_cols

    # Keep only columns that exist
    missing = [c for c in requested if c not in df.columns]
    if missing:
        print(f"[WARN] Missing columns in {in_csv}: {missing}")

    cols = [c for c in requested if c in df.columns]
    if len(cols) == 0:
        raise ValueError(f"No requested columns found in: {in_csv}")

    # Figure grid sizing
    n = len(cols)
    nrows = int(math.ceil(n / ncols))
    figsize = (figsize_per_row[0], figsize_per_row[1] * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    # axes could be 1D if nrows==1
    axes = np.array(axes).reshape(-1)

    qlo, qhi = clip_quantiles if clip_quantiles is not None else (None, None)

    for ax, col in zip(axes, cols):
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        if vals.size == 0:
            ax.text(0.5, 0.5, f"No finite data\n{col}", ha="center", va="center")
            ax.set_axis_off()
            continue

        # Optional clipping (for visualization only)
        vals_plot = vals
        if qlo is not None and qhi is not None and 0.0 <= qlo < qhi <= 1.0:
            lo = np.quantile(vals, qlo)
            hi = np.quantile(vals, qhi)
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                vals_plot = vals[(vals >= lo) & (vals <= hi)]

        ax.hist(
            vals_plot,
            bins=bins,
            density=density,
            color="lightgray",
            edgecolor="black",
            linewidth=0.8,
        )

        # Summary stats
        med = float(np.median(vals))
        mean = float(np.mean(vals))
        ax.set_title(col, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.text(
            0.98, 0.98,
            f"n={vals.size}\nmean={mean:.4g}\nmed={med:.4g}",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="none"),
        )
        ax.set_xlabel(col)
        ax.set_ylabel("Density" if density else "Count")

    # Turn off unused axes
    for ax in axes[len(cols):]:
        ax.set_axis_off()

    fig.suptitle(
        f"{mechanism.upper()} — Histograms of θ, (T, xd) and gengamma log-params",
        fontsize=14, fontweight="bold", y=0.995
    )
    plt.tight_layout()

    out_path = os.path.join(dirs["mechanism"], out_name)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"✓ Saved histogram figure to: {out_path}")
    return out_path

def fit_sparse_affine_relations_lasso_1se(
    mechanism: str,
    dirs: dict,
    *,
    in_name: str = "gengamma_with_logparams.csv",
    out_prefix: str = "sparse_affine_lasso_exclusive",
    base_features: tuple = ("u0", "xb", "alpha", "mu_u", "sigma_u", "tau_u"),
    targets: tuple = ("gengamma_mu_log", "gengamma_sigma2_log", "gengamma_p"),
    k_folds: int = 5,
    seed: int = 0,
    eps: float = 1e-12,
    n_alphas: int = 80,
    alpha_ratio: float = 1e-4,
    max_iter: int = 20000,
    coef_tol: float = 1e-12,
    plot_xlim: tuple = None,    # e.g. (1e-5, 1e0)
    save_per_alpha_details: bool = True,
) -> dict:
    """
    Pure Lasso + 1SE rule with an enforced exclusivity constraint:
      For each base parameter in {u0, xb, alpha, mu_u, sigma_u, tau_u},
      use either its raw version OR its log version, but not both.

    For each target and each alpha:
      - enumerate all 2^6 = 64 feature-sets (choose raw or log per base feature)
      - run K-fold CV for each feature-set
      - select the feature-set with minimal mean CV-MSE for this alpha
      - record (best mean CV-MSE, SE, best feature-set)

    Additionally, plots include BOTH:
      - CV-MSE(alpha)  (left y-axis)
      - CV-NRMSE(alpha)= mean(RMSE_fold)/std(y)  (right y-axis)

    Then apply the 1SE rule over alpha using the *best-per-alpha* CV curve.
    """
    import os
    import itertools
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    try:
        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Lasso
        from sklearn.metrics import mean_squared_error, r2_score
    except Exception as e:
        raise RuntimeError(
            "scikit-learn is required for this function. "
            "Install it (e.g., pip install scikit-learn) and retry."
        ) from e

    in_csv = os.path.join(dirs["mechanism"], in_name)
    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")

    df = pd.read_csv(in_csv)

    # Validate required columns
    req_cols = list(base_features) + list(targets)
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {in_csv}: {missing}")

    # Build raw matrix
    X_raw = df.loc[:, base_features].apply(pd.to_numeric, errors="coerce")
    X_raw_np = X_raw.to_numpy(dtype=float)

    # Build log matrix safely
    X_log_np = np.log(np.maximum(X_raw_np, eps))

    raw_names = list(base_features)
    log_names = [f"log_{c}" for c in base_features]

    # Full 12-feature matrix (for convenience / coefficient expansion)
    X_all_12 = np.concatenate([X_raw_np, X_log_np], axis=1)
    feature_names_12 = raw_names + log_names  # length 12

    def finite_rows(X):
        return np.all(np.isfinite(X), axis=1)

    out_dir = dirs["mechanism"]
    os.makedirs(out_dir, exist_ok=True)

    # Create 2^6 combinations: for each base feature pick raw (0) or log (1)
    combos = list(itertools.product([0, 1], repeat=len(base_features)))  # 64 combos
    combo_masks = []          # indices into 12-feature vector
    combo_feature_names = []  # names of chosen 6 features
    combo_desc = []           # human-readable description

    for bits in combos:
        idxs = []
        names = []
        for j, b in enumerate(bits):
            if b == 0:
                idxs.append(j)  # raw index
                names.append(raw_names[j])
            else:
                idxs.append(j + len(base_features))  # log index
                names.append(log_names[j])
        combo_masks.append(np.array(idxs, dtype=int))
        combo_feature_names.append(names)
        combo_desc.append(", ".join(names))

    # Storage for outputs (final models only)
    coef_rows = []
    summary_rows = []
    equations_lines = []

    results = {"mechanism": mechanism, "per_target": {}, "paths": {}}

    # CV splitter
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=seed)

    for tgt in targets:
        y = pd.to_numeric(df[tgt], errors="coerce").to_numpy(dtype=float)

        # mask invalid rows
        mask = finite_rows(X_all_12) & np.isfinite(y)
        X12 = X_all_12[mask]
        yv = y[mask]

        if X12.shape[0] < max(30, k_folds * 5):
            print(f"[WARN] Too few valid rows for target={tgt}: n={X12.shape[0]}. Skipping.")
            continue

        n = X12.shape[0]

        # std(y) for NRMSE normalization (use ddof=1)
        y_std = float(np.std(yv, ddof=1))
        if not np.isfinite(y_std) or y_std <= 0:
            y_std = 1.0  # fallback to avoid division by zero

        # Alpha grid: estimate alpha_max on standardized 12 features (grid selection only)
        scaler0 = StandardScaler()
        Xs0 = scaler0.fit_transform(X12)
        yc = yv - np.mean(yv)
        alpha_max = float(np.max(np.abs(Xs0.T @ yc)) / max(1, n))
        if not np.isfinite(alpha_max) or alpha_max <= 0:
            alpha_max = 1.0

        alphas = alpha_max * np.logspace(0, np.log10(alpha_ratio), n_alphas)
        alphas = np.sort(alphas)[::-1]  # descending: large -> small

        # For each alpha: find best combo among 64 by CV MSE
        best_mse_mean = np.full(len(alphas), np.nan, dtype=float)
        best_mse_se   = np.full(len(alphas), np.nan, dtype=float)
        best_combo_idx = np.full(len(alphas), -1, dtype=int)
        best_fold_mse = [None] * len(alphas)

        # Also track sparsity (#nonzero) for best combo at each alpha (fit on full data)
        best_nnz = np.full(len(alphas), np.nan, dtype=float)

        for ai, alpha in enumerate(alphas):
            best_mean = np.inf
            best_se = np.inf
            best_ci = -1
            best_fmse = None

            # Enumerate all 64 combos
            for ci, idxs6 in enumerate(combo_masks):
                X6 = X12[:, idxs6]  # shape (n, 6)

                fold_mse = np.zeros(k_folds, dtype=float)

                # K-fold CV
                for fi, (tr, va) in enumerate(kf.split(X6)):
                    Xtr, Xva = X6[tr], X6[va]
                    ytr, yva2 = yv[tr], yv[va]

                    scaler = StandardScaler()
                    Xtr_s = scaler.fit_transform(Xtr)
                    Xva_s = scaler.transform(Xva)

                    model = Lasso(alpha=float(alpha), fit_intercept=True, max_iter=max_iter)
                    model.fit(Xtr_s, ytr)
                    pred = model.predict(Xva_s)
                    fold_mse[fi] = mean_squared_error(yva2, pred)

                mean_mse = float(np.mean(fold_mse))
                se_mse = float(np.std(fold_mse, ddof=1) / np.sqrt(k_folds)) if k_folds > 1 else 0.0

                if mean_mse < best_mean:
                    best_mean = mean_mse
                    best_se = se_mse
                    best_ci = ci
                    best_fmse = fold_mse.copy()

            best_mse_mean[ai] = best_mean
            best_mse_se[ai] = best_se
            best_combo_idx[ai] = best_ci
            best_fold_mse[ai] = best_fmse

            # compute nnz on full data using best combo (for sparsity curve)
            idxs6 = combo_masks[best_ci]
            X6 = X12[:, idxs6]
            scaler_full = StandardScaler()
            X6s = scaler_full.fit_transform(X6)

            m = Lasso(alpha=float(alpha), fit_intercept=True, max_iter=max_iter)
            m.fit(X6s, yv)

            # unscale for nnz counting
            scale = scaler_full.scale_.astype(float)
            coef_unscaled_6 = m.coef_.astype(float) / scale
            best_nnz[ai] = int(np.sum(np.abs(coef_unscaled_6) > coef_tol))

        # ---- NEW: compute CV-NRMSE curve (+ SE) from fold-wise RMSE ----
        best_nrmse_mean = np.full(len(alphas), np.nan, dtype=float)
        best_nrmse_se   = np.full(len(alphas), np.nan, dtype=float)
        for ai in range(len(alphas)):
            fmse = best_fold_mse[ai]
            if fmse is None:
                continue
            frmse = np.sqrt(np.maximum(fmse, 0.0))
            best_nrmse_mean[ai] = float(np.mean(frmse) / y_std)
            best_nrmse_se[ai] = float((np.std(frmse, ddof=1) / np.sqrt(k_folds)) / y_std) if k_folds > 1 else 0.0

        # alpha_min (best predictive by CV-MSE)
        idx_min = int(np.nanargmin(best_mse_mean))
        mse_min = float(best_mse_mean[idx_min])
        se_at_min = float(best_mse_se[idx_min]) if np.isfinite(best_mse_se[idx_min]) else 0.0

        # 1SE rule threshold
        thresh = mse_min + se_at_min

        # Choose largest alpha with mean <= thresh (alphas descending => smallest index among ok)
        ok = np.where(best_mse_mean <= thresh)[0]
        idx_1se = int(np.min(ok)) if len(ok) else idx_min

        alpha_min = float(alphas[idx_min])
        alpha_1se = float(alphas[idx_1se])

        # Final choice at alpha_1se
        ci_1se = int(best_combo_idx[idx_1se])
        idxs6_1se = combo_masks[ci_1se]
        chosen_desc_1se = combo_desc[ci_1se]

        # Fit final model on full data with the chosen 6 features
        X6 = X12[:, idxs6_1se]
        scaler_full = StandardScaler()
        X6s = scaler_full.fit_transform(X6)

        final = Lasso(alpha=alpha_1se, fit_intercept=True, max_iter=max_iter)
        final.fit(X6s, yv)

        coef_scaled_6 = final.coef_.astype(float)
        intercept_scaled = float(final.intercept_)

        scale = scaler_full.scale_.astype(float)
        mean = scaler_full.mean_.astype(float)

        # Unscale coefficients to original units of the chosen 6 features
        coef_unscaled_6 = coef_scaled_6 / scale
        intercept_unscaled = intercept_scaled - float(np.sum(coef_scaled_6 * mean / scale))

        # Expand to 12-length coefficient vector with zeros for unused features
        coef_unscaled_12 = np.zeros(12, dtype=float)
        for j, idx12 in enumerate(idxs6_1se):
            coef_unscaled_12[idx12] = coef_unscaled_6[j]

        # Train metrics using the chosen 6 features (original units)
        yhat = intercept_unscaled + X6 @ coef_unscaled_6
        mse_train = float(mean_squared_error(yv, yhat))
        r2_train = float(r2_score(yv, yhat))

        # Sparsity at 1SE
        nonzero_mask_12 = np.abs(coef_unscaled_12) > coef_tol
        n_nonzero_1se = int(np.sum(nonzero_mask_12))

        # Save coefficients (intercept + all 12 features)
        coef_rows.append({"mechanism": mechanism, "target": tgt, "feature": "(intercept)", "coef": intercept_unscaled})
        for name, c in zip(feature_names_12, coef_unscaled_12):
            coef_rows.append({"mechanism": mechanism, "target": tgt, "feature": name, "coef": float(c)})

        # Summary row (include choice description)
        summary_rows.append({
            "mechanism": mechanism,
            "target": tgt,
            "n_rows": int(n),
            "y_std": y_std,
            "n_features_total": 12,
            "n_features_used": 6,
            "alpha_min": alpha_min,
            "alpha_1se": alpha_1se,
            "cv_mse_min": mse_min,
            "cv_mse_1se": float(best_mse_mean[idx_1se]),
            "cv_se_at_min": se_at_min,
            "cv_nrmse_min": float(best_nrmse_mean[idx_min]),
            "cv_nrmse_1se": float(best_nrmse_mean[idx_1se]),
            "n_nonzero_1se": n_nonzero_1se,
            "train_mse_1se": mse_train,
            "train_r2_1se": r2_train,
            "choice_mask_1se": int(ci_1se),
            "choice_features_1se": chosen_desc_1se,
        })

        # Equation (only nonzero terms, sorted by |coef|)
        terms = [(feature_names_12[j], float(coef_unscaled_12[j])) for j in range(12) if nonzero_mask_12[j]]
        terms = sorted(terms, key=lambda t: abs(t[1]), reverse=True)

        eq = [f"{tgt} = {intercept_unscaled:.6g}"]
        for name, c in terms:
            sign = "+" if c >= 0 else "-"
            eq.append(f"  {sign} {abs(c):.6g} * {name}")
        if len(terms) == 0:
            eq.append("  (all coefficients zero at this alpha_1se)")

        equations_lines.append(f"[{mechanism.upper()}] target={tgt}")
        equations_lines.append(f"Chosen feature-set (one of each raw/log): {chosen_desc_1se}")
        equations_lines.extend(eq)
        equations_lines.append("")

        # --- Plot: CV MSE vs alpha (left axis) AND CV-NRMSE vs alpha (right axis) + NNZ vs alpha ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # MSE (left y-axis)
        ax1.errorbar(alphas, best_mse_mean, yerr=best_mse_se, fmt="-o", ms=3, lw=1.5, capsize=2,
                     label="CV-MSE (best over 2^6)")
        ax1.axvline(alpha_min, color="tab:green", ls="--", lw=2, label=f"alpha_min={alpha_min:.2g}")
        ax1.axvline(alpha_1se, color="tab:red", ls="--", lw=2, label=f"alpha_1se={alpha_1se:.2g}")
        ax1.set_xscale("log")
        ax1.set_xlabel("Lasso alpha (log scale)")
        ax1.set_ylabel("CV-MSE")
        ax1.set_title(f"{tgt}: CV-MSE and CV-NRMSE vs alpha (exclusive raw/log, 1SE)")
        ax1.grid(alpha=0.3)
        if plot_xlim is not None:
            ax1.set_xlim(plot_xlim)

        # NRMSE (right y-axis)
        ax1b = ax1.twinx()
        ax1b.errorbar(alphas, best_nrmse_mean, yerr=best_nrmse_se, fmt="--s", ms=3, lw=1.2, capsize=2,
                      color="tab:purple", label="CV-NRMSE (RMSE/std(y))")
        ax1b.set_ylabel("CV-NRMSE (unitless)")

        # Combine legends from both axes
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1b.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)

        # sparsity curve (best combo per alpha)
        ax2.plot(alphas, best_nnz, "-o", ms=3, lw=1.5)
        ax2.axvline(alpha_1se, color="tab:red", ls="--", lw=2)
        ax2.set_xscale("log")
        ax2.set_xlabel("Lasso alpha (log scale)")
        ax2.set_ylabel("# nonzero coefficients")
        ax2.set_title(f"{tgt}: sparsity vs alpha (best combo per alpha)")
        ax2.grid(alpha=0.3)
        if plot_xlim is not None:
            ax2.set_xlim(plot_xlim)

        fig.suptitle(
            f"{mechanism.upper()} — Lasso + 1SE with raw/log exclusivity for {tgt}",
            fontweight="bold", y=1.02
        )
        plt.tight_layout()

        plot_path = os.path.join(out_dir, f"{out_prefix}_{tgt}_cv.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Optional: per-alpha details CSV for this target
        if save_per_alpha_details:
            per_alpha_path = os.path.join(out_dir, f"{out_prefix}_{tgt}_per_alpha.csv")
            det = pd.DataFrame({
                "alpha": alphas,
                "cv_mse_best": best_mse_mean,
                "cv_se_best": best_mse_se,
                "cv_nrmse_best": best_nrmse_mean,
                "cv_nrmse_se_best": best_nrmse_se,
                "nnz_best": best_nnz.astype(int),
                "choice_mask": best_combo_idx.astype(int),
                "choice_features": [combo_desc[int(ci)] for ci in best_combo_idx],
            })
            det.to_csv(per_alpha_path, index=False)

        results["per_target"][tgt] = {
            "alpha_min": alpha_min,
            "alpha_1se": alpha_1se,
            "cv_mse_min": mse_min,
            "cv_mse_1se": float(best_mse_mean[idx_1se]),
            "cv_nrmse_min": float(best_nrmse_mean[idx_min]),
            "cv_nrmse_1se": float(best_nrmse_mean[idx_1se]),
            "n_nonzero_1se": n_nonzero_1se,
            "train_mse_1se": mse_train,
            "train_r2_1se": r2_train,
            "choice_mask_1se": int(ci_1se),
            "choice_features_1se": chosen_desc_1se,
            "plot_path": plot_path,
        }

    # Write outputs
    coef_df = pd.DataFrame(coef_rows)
    coef_csv = os.path.join(out_dir, f"{out_prefix}_coefficients.csv")
    coef_df.to_csv(coef_csv, index=False)

    summ_df = pd.DataFrame(summary_rows)
    summ_csv = os.path.join(out_dir, f"{out_prefix}_summary.csv")
    summ_df.to_csv(summ_csv, index=False)

    eq_txt = os.path.join(out_dir, f"{out_prefix}_equations.txt")
    with open(eq_txt, "w") as f:
        f.write("\n".join(equations_lines) + "\n")

    print(f"✓ Saved coefficients: {coef_csv}")
    print(f"✓ Saved summary:      {summ_csv}")
    print(f"✓ Saved equations:    {eq_txt}")

    results["paths"]["coefficients_csv"] = coef_csv
    results["paths"]["summary_csv"] = summ_csv
    results["paths"]["equations_txt"] = eq_txt

    return results
def validate_sparse_affine_gengamma_w1(
    mechanism: str,
    dirs: dict,
    *,
    in_name: str = "gengamma_with_logparams.csv",
    equations_name: str = "sparse_affine_lasso_exclusive_equations.txt",
    pkl_name: str | None = None,          # default -> f"{mechanism}_trainData.pkl"
    empirical_n: int = 100000,            # number of empirical FPT samples per row (from PKL)
    n_samples: int = 20000,               # MC samples per distribution for (true vs predicted)
    seed: int = 0,
    w1_abs_tol: float = 5e-4,
    w1_rel_tol: float = 5e-4,
    eps: float = 1e-12,
    max_rows: int | None = None,          # None => use all valid rows
    row_sample_seed: int = 0,
    out_plot_name: str = "sparse_affine_gengamma_w1_two_curves.png",
    out_report_name: str = "sparse_affine_gengamma_w1_two_curves_report.txt",
) -> dict:
    """
    Computes TWO Wasserstein-1 (W1) distances per CSV row:

    (A) W1_true_pred:
        W1 between gengamma distribution from TRUE parameters:
            (gengamma_mu_log, gengamma_sigma2_log, gengamma_p)
        and gengamma distribution from PREDICTED parameters computed from equations file.

    (B) W1_emp_pred:
        W1 between EMPIRICAL FPT sample distribution from PKL (FTPs_list[sample_idx])
        and gengamma distribution from PREDICTED parameters computed from equations file.

    The function overlays both W1 distributions in:
      - Histogram (density)
      - ECDF plot

    Also writes a TXT report summarizing both W1 distributions.

    Requirements:
      - gengamma_with_logparams.csv has 'sample_idx' + base cols + true gengamma cols.
      - equations file provides equations for gengamma_mu_log, gengamma_sigma2_log, gengamma_p
      - PKL contains 'FTPs_list' indexed by sample_idx (as produced by your dataset cache).
    """
    import os
    import re
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # optional progress bar
    try:
        from tqdm import tqdm
        _tqdm = tqdm
    except Exception:
        def _tqdm(x, **kwargs): return x

    # SciPy required (same pattern as your gengamma validation)
    try:
        from scipy.stats import gengamma as _gengamma
        from scipy.special import digamma as _digamma, polygamma as _polygamma
    except Exception as e:
        raise RuntimeError("SciPy is required: scipy.stats.gengamma and scipy.special") from e

    import pickle

    # sanity check for SciPy gengamma shape order
    if getattr(_gengamma, "shapes", "") != "a, c":
        raise RuntimeError(f"Unexpected scipy.stats.gengamma.shapes={_gengamma.shapes} (expected 'a, c').")

    def _psi(a):
        return _digamma(a)

    def _psi1(a):
        return _polygamma(1, a)

    # empirical 1D W1: mean absolute difference of sorted samples
    def _w1(x, y):
        x = np.sort(np.asarray(x, float))
        y = np.sort(np.asarray(y, float))
        n = min(len(x), len(y))
        if n == 0:
            return np.nan
        return float(np.mean(np.abs(x[:n] - y[:n])))

    # invert trigamma: solve psi1(a) = target for a>0 (psi1 strictly decreasing)
    def _solve_for_a(target, a_lo=1e-10, a_hi=1e8, tol=1e-12, max_iter=120):
        target = float(target)
        if not (np.isfinite(target) and target > 0):
            raise ValueError(f"Target for trigamma inversion must be positive; got {target}")

        f_lo = float(_psi1(a_lo) - target)
        f_hi = float(_psi1(a_hi) - target)

        guard = 0
        while f_lo * f_hi > 0 and guard < 60:
            a_hi *= 2.0
            f_hi = float(_psi1(a_hi) - target)
            guard += 1

        lo, hi = a_lo, a_hi
        flo = f_lo
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            fm = float(_psi1(mid) - target)
            if abs(fm) < tol:
                return float(mid)
            if flo * fm > 0:
                lo, flo = mid, fm
            else:
                hi = mid
        return float(0.5 * (lo + hi))

    # convert (mu_log, sigma2_log, p) -> SciPy gengamma(a, c, scale)
    def _msc_to_acs(mu_log, sigma2_log, p):
        mu_log = float(mu_log)
        sigma2_log = float(sigma2_log)
        p = float(p)
        if not (np.isfinite(mu_log) and np.isfinite(sigma2_log) and sigma2_log > 0 and np.isfinite(p) and p > 0):
            raise ValueError("Invalid (mu_log, sigma2_log, p). Need sigma2_log>0 and p>0.")
        c = 1.0 / (p * p)
        a = _solve_for_a(sigma2_log * (c * c))
        scale = float(np.exp(mu_log - _psi(a) / c))
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError("Computed scale invalid.")
        return float(a), float(c), float(scale)

    # parse equations file into target -> (intercept, {feature:coef})
    def _parse_equations(txt_path, mechanism_lower: str):
        with open(txt_path, "r") as f:
            lines = [ln.rstrip("\n") for ln in f]

        eqs = {}
        current_mech = None
        current_target = None

        def norm(s): return s.replace("−", "-").strip()

        mech_pat = re.compile(r"^\[(.*?)\]\s*target\s*=\s*([A-Za-z0-9_]+)\s*$", re.IGNORECASE)
        intercept_pat = re.compile(r"^([A-Za-z0-9_]+)\s*=\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*$")
        term_pat = re.compile(r"^([+-])\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)\s*\*\s*([A-Za-z0-9_]+)\s*$")

        for raw in lines:
            s = norm(raw)
            if not s:
                continue

            m = mech_pat.match(s)
            if m:
                current_mech = m.group(1).strip().lower()
                current_target = m.group(2).strip()
                continue

            if s.lower().startswith("chosen feature-set"):
                continue

            m2 = intercept_pat.match(s)
            if m2:
                t = m2.group(1)
                b0 = float(m2.group(2))
                if current_mech is not None and current_mech != mechanism_lower:
                    current_target = None
                    continue
                current_target = t
                eqs[current_target] = {"intercept": b0, "coefs": {}}
                continue

            m3 = term_pat.match(s)
            if m3 and current_target in eqs:
                sign = 1.0 if m3.group(1) == "+" else -1.0
                mag = float(m3.group(2))
                feat = m3.group(3)
                eqs[current_target]["coefs"][feat] = eqs[current_target]["coefs"].get(feat, 0.0) + sign * mag

        out = {}
        for t, d in eqs.items():
            out[t] = (float(d["intercept"]), {k: float(v) for k, v in d["coefs"].items()})
        return out

    mechanism_lower = str(mechanism).lower()

    in_csv = os.path.join(dirs["mechanism"], in_name)
    eq_path = os.path.join(dirs["mechanism"], equations_name)

    if pkl_name is None:
        pkl_name = f"{mechanism_lower}_trainData.pkl"
    pkl_path = pkl_name if os.path.isabs(pkl_name) else os.path.join(os.getcwd(), pkl_name)

    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")
    if not os.path.exists(eq_path):
        raise FileNotFoundError(f"Missing equations file: {eq_path}")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Missing PKL file: {pkl_path}")

    df = pd.read_csv(in_csv)

    # required columns
    base_cols = ["u0", "xb", "alpha", "mu_u", "sigma_u", "tau_u"]
    true_cols = ["gengamma_mu_log", "gengamma_sigma2_log", "gengamma_p"]

    if "sample_idx" not in df.columns:
        raise ValueError(f"'sample_idx' column is required in {in_csv} to map rows to PKL samples.")

    missing = [c for c in base_cols + true_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {in_csv}: {missing}")

    eqs = _parse_equations(eq_path, mechanism_lower)
    if not set(true_cols).issubset(set(eqs.keys())):
        raise ValueError(
            f"Equations file does not contain all targets {true_cols}. Found: {sorted(eqs.keys())}"
        )

    # load PKL and access FTPs_list
    with open(pkl_path, "rb") as f:
        pkl_data = pickle.load(f)
    FTPs_list = pkl_data.get("FTPs_list", None)
    if FTPs_list is None:
        raise ValueError(f"PKL {pkl_path} does not contain 'FTPs_list'.")

    # feature arrays (raw + log)
    Xraw = df[base_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    Xlog = np.log(np.maximum(Xraw, eps))
    feat_map = {
        "u0": Xraw[:, 0], "xb": Xraw[:, 1], "alpha": Xraw[:, 2],
        "mu_u": Xraw[:, 3], "sigma_u": Xraw[:, 4], "tau_u": Xraw[:, 5],
        "log_u0": Xlog[:, 0], "log_xb": Xlog[:, 1], "log_alpha": Xlog[:, 2],
        "log_mu_u": Xlog[:, 3], "log_sigma_u": Xlog[:, 4], "log_tau_u": Xlog[:, 5],
    }

    y_true = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in true_cols}
    sample_idx_arr = pd.to_numeric(df["sample_idx"], errors="coerce").to_numpy(dtype=float)

    # valid rows: finite features + finite targets + finite sample_idx
    valid = np.all(np.isfinite(Xraw), axis=1)
    for c in true_cols:
        valid &= np.isfinite(y_true[c])
    valid &= np.isfinite(sample_idx_arr)

    idx = np.where(valid)[0]
    if idx.size == 0:
        raise ValueError("No valid rows after filtering finite values.")

    # optional subsample of rows
    if max_rows is not None and idx.size > max_rows:
        rng_rows = np.random.default_rng(row_sample_seed)
        idx = rng_rows.choice(idx, size=max_rows, replace=False)

    rng = np.random.default_rng(seed)

    # arrays for the two W1 curves
    w1_true_pred = []
    w1_emp_pred = []
    w1_true_pred_rel = []
    w1_emp_pred_rel = []
    bad_rows = 0

    for i in _tqdm(idx, desc=f"W1 rows ({mechanism_lower})"):
        try:
            # predict targets from equations
            pred = {}
            for t in true_cols:
                b0, coefs = eqs[t]
                val = b0
                for feat, coef in coefs.items():
                    if feat not in feat_map:
                        raise KeyError(f"Unknown feature '{feat}' in equation for {t}.")
                    val += coef * float(feat_map[feat][i])
                pred[t] = float(val)

            # true and predicted params
            muA, s2A, pA = float(y_true["gengamma_mu_log"][i]), float(y_true["gengamma_sigma2_log"][i]), float(y_true["gengamma_p"][i])
            muB, s2B, pB = float(pred["gengamma_mu_log"]), float(pred["gengamma_sigma2_log"]), float(pred["gengamma_p"])

            # ensure predicted sigma2 and p are valid
            if not (np.isfinite(s2B) and s2B > 0 and np.isfinite(pB) and pB > 0):
                bad_rows += 1
                continue

            # --- (A) true vs predicted gengamma ---
            aA, cA, scA = _msc_to_acs(muA, s2A, pA)
            aB, cB, scB = _msc_to_acs(muB, s2B, pB)

            xA = _gengamma.rvs(aA, cA, scale=scA, loc=0.0, size=n_samples, random_state=rng)
            xB = _gengamma.rvs(aB, cB, scale=scB, loc=0.0, size=n_samples, random_state=rng)

            w1A = _w1(xA, xB)
            medA = float(np.median(xA))
            denomA = medA if medA > 0 else (float(np.mean(xA)) + 1e-12)
            w1A_rel = w1A / denomA

            # --- (B) empirical FPT (from PKL) vs predicted gengamma ---
            si = int(sample_idx_arr[i])
            if si < 0 or si >= len(FTPs_list):
                bad_rows += 1
                continue

            emp = FTPs_list[si]
            # convert torch tensor / numpy / list to numpy array
            if hasattr(emp, "detach"): emp = emp.detach()
            if hasattr(emp, "cpu"): emp = emp.cpu()
            if hasattr(emp, "numpy"): emp = emp.numpy()
            emp = np.asarray(emp, dtype=float).reshape(-1)
            emp = emp[np.isfinite(emp) & (emp > 0)]
            if emp.size == 0:
                bad_rows += 1
                continue

            # take empirical_n samples (with replacement if needed)
            m = min(empirical_n, emp.size)
            if emp.size >= empirical_n:
                emp_samp = rng.choice(emp, size=empirical_n, replace=False)
                m = empirical_n
            else:
                emp_samp = rng.choice(emp, size=empirical_n, replace=True)
                m = empirical_n

            # sample predicted gengamma with same size for fair W1
            xB2 = _gengamma.rvs(aB, cB, scale=scB, loc=0.0, size=m, random_state=rng)

            w1B = _w1(emp_samp, xB2)
            medE = float(np.median(emp_samp))
            denomE = medE if medE > 0 else (float(np.mean(emp_samp)) + 1e-12)
            w1B_rel = w1B / denomE

            # store
            w1_true_pred.append(w1A)
            w1_true_pred_rel.append(w1A_rel)
            w1_emp_pred.append(w1B)
            w1_emp_pred_rel.append(w1B_rel)

        except Exception:
            bad_rows += 1
            continue

    w1A = np.asarray(w1_true_pred, dtype=float)
    w1B = np.asarray(w1_emp_pred, dtype=float)
    w1Ar = np.asarray(w1_true_pred_rel, dtype=float)
    w1Br = np.asarray(w1_emp_pred_rel, dtype=float)

    def _q(arr, p):
        return float(np.quantile(arr, p)) if arr.size else float("nan")

    # pass masks
    passA = (w1A <= w1_abs_tol) | (w1Ar <= w1_rel_tol)
    passB = (w1B <= w1_abs_tol) | (w1Br <= w1_rel_tol)

    n_ok_A = int(np.sum(passA)) if w1A.size else 0
    n_ok_B = int(np.sum(passB)) if w1B.size else 0
    frac_ok_A = float(n_ok_A / w1A.size) if w1A.size else 0.0
    frac_ok_B = float(n_ok_B / w1B.size) if w1B.size else 0.0

    # ---- Plot: overlay histogram + overlay ECDF ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    if w1A.size:
        bins = "auto"
        ax1.hist(w1A, bins=bins, density=True, alpha=0.45, color="tab:blue",
                 edgecolor="black", linewidth=0.5, label="W1: true gengamma vs predicted gengamma")
    if w1B.size:
        ax1.hist(w1B, bins="auto", density=True, alpha=0.45, color="tab:orange",
                 edgecolor="black", linewidth=0.5, label=f"W1: empirical FPT (n={empirical_n}) vs predicted gengamma")

    ax1.set_xlabel("Wasserstein-1 distance (W1)")
    ax1.set_ylabel("Density")
    ax1.set_title("W1 distributions (overlay)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="best", fontsize=9)

    # ECDFs
    if w1A.size:
        xs = np.sort(w1A)
        ys = np.arange(1, xs.size + 1) / xs.size
        ax2.plot(xs, ys, color="tab:blue", lw=2, label="ECDF: true vs predicted")
    if w1B.size:
        xs = np.sort(w1B)
        ys = np.arange(1, xs.size + 1) / xs.size
        ax2.plot(xs, ys, color="tab:orange", lw=2, label="ECDF: empirical vs predicted")

    ax2.set_xlabel("Wasserstein-1 distance (W1)")
    ax2.set_ylabel("Cumulative probability")
    ax2.set_title("W1 ECDFs (two curves)")
    ax2.grid(alpha=0.3)
    ax2.set_ylim([0, 1.02])
    ax2.legend(loc="best", fontsize=9)

    fig.suptitle(
        f"{mechanism.upper()} — W1: (true vs predicted) and (empirical vs predicted)",
        fontweight="bold", y=1.03
    )
    plt.tight_layout()

    out_plot = os.path.join(dirs["mechanism"], out_plot_name)
    plt.savefig(out_plot, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Report ----
    lines = []
    lines.append(f"W1 validation (two curves) — {mechanism.upper()}")
    lines.append(f"CSV: {os.path.join(dirs['mechanism'], in_name)}")
    lines.append(f"Equations: {os.path.join(dirs['mechanism'], equations_name)}")
    lines.append(f"PKL: {pkl_path} (using FTPs_list[sample_idx])")
    lines.append(f"Rows requested: {len(idx)}")
    lines.append(f"Rows with valid W1 (true vs pred): {w1A.size}")
    lines.append(f"Rows with valid W1 (empirical vs pred): {w1B.size}")
    lines.append(f"Rows skipped/errors: {bad_rows}")
    lines.append(f"n_samples for gengamma-vs-gengamma: {n_samples}")
    lines.append(f"empirical_n (FPT samples per row): {empirical_n}")
    lines.append("")

    if w1A.size:
        lines.append("[A] W1 true gengamma vs predicted gengamma")
        lines.append(f"W1 abs: mean={w1A.mean():.3e}, median={np.median(w1A):.3e}, q95={_q(w1A,0.95):.3e}, max={w1A.max():.3e}")
        lines.append(f"W1 rel: mean={w1Ar.mean():.3e}, median={np.median(w1Ar):.3e}, q95={_q(w1Ar,0.95):.3e}, max={w1Ar.max():.3e}")
        lines.append(f"PASS (W1 <= {w1_abs_tol:g} OR W1_rel <= {w1_rel_tol:g}): {n_ok_A}/{w1A.size} ({100*frac_ok_A:.1f}%)")
        lines.append("")
    else:
        lines.append("[A] No valid rows for true vs predicted.")
        lines.append("")

    if w1B.size:
        lines.append("[B] W1 empirical FPT vs predicted gengamma")
        lines.append(f"W1 abs: mean={w1B.mean():.3e}, median={np.median(w1B):.3e}, q95={_q(w1B,0.95):.3e}, max={w1B.max():.3e}")
        lines.append(f"W1 rel: mean={w1Br.mean():.3e}, median={np.median(w1Br):.3e}, q95={_q(w1Br,0.95):.3e}, max={w1Br.max():.3e}")
        lines.append(f"PASS (W1 <= {w1_abs_tol:g} OR W1_rel <= {w1_rel_tol:g}): {n_ok_B}/{w1B.size} ({100*frac_ok_B:.1f}%)")
    else:
        lines.append("[B] No valid rows for empirical vs predicted.")

    out_report = os.path.join(dirs["mechanism"], out_report_name)
    with open(out_report, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"✓ Saved W1 plot:   {out_plot}")
    print(f"✓ Saved W1 report: {out_report}")

    return {
        "mechanism": mechanism,
        "n_rows_requested": int(len(idx)),
        "n_rows_valid_true_pred": int(w1A.size),
        "n_rows_valid_emp_pred": int(w1B.size),
        "n_rows_skipped": int(bad_rows),
        "n_samples_true_pred": int(n_samples),
        "empirical_n": int(empirical_n),
        "w1_true_pred_mean": float(w1A.mean()) if w1A.size else np.nan,
        "w1_true_pred_median": float(np.median(w1A)) if w1A.size else np.nan,
        "w1_emp_pred_mean": float(w1B.mean()) if w1B.size else np.nan,
        "w1_emp_pred_median": float(np.median(w1B)) if w1B.size else np.nan,
        "pass_frac_true_pred": float(frac_ok_A),
        "pass_frac_emp_pred": float(frac_ok_B),
        "plot_path": out_plot,
        "report_path": out_report,
    }

import torch

def kl_gengamma_scipy_params(
    a1, c1, s1,     # "true" SciPy gengamma params: a, c, scale
    a2, c2, s2,     # "pred" SciPy gengamma params: a, c, scale
    eps=1e-12
):
    """
    KL( GG1 || GG2 ) for SciPy's gengamma(a, c, scale=s), assuming c>0.
    Returns tensor of shape broadcastable to inputs.

    Uses mapping to Stacy generalized gamma:
        p = c
        d = a*c
        scale = s
    and closed form KL from Bauckhage (2014).  [1](https://www.mathway.com/Calculator/integral-calculator)[2](https://stm1.bookpi.org/index.php/amacs-v3/article/view/510)
    """

    # Ensure positivity (and avoid NaNs)
    a1 = torch.clamp(a1, min=eps)
    c1 = torch.clamp(c1, min=eps)
    s1 = torch.clamp(s1, min=eps)
    a2 = torch.clamp(a2, min=eps)
    c2 = torch.clamp(c2, min=eps)
    s2 = torch.clamp(s2, min=eps)

    # Map SciPy -> Stacy
    p1 = c1
    d1 = a1 * c1
    A1 = s1

    p2 = c2
    d2 = a2 * c2
    A2 = s2

    # Useful terms
    # term0 = log( p1 * A2^d2 * Gamma(d2/p2) / (p2 * A1^d1 * Gamma(d1/p1)) )
    # Use log-space:
    term0 = (
        torch.log(p1) - torch.log(p2)
        + d2 * torch.log(A2) - d1 * torch.log(A1)
        + torch.special.gammaln(d2 / p2) - torch.special.gammaln(d1 / p1)
    )

    # term1 = (d1 - d2) * ( log(A1) + (1/p1) * psi(d1/p1) )
    term1 = (d1 - d2) * (torch.log(A1) + (1.0 / p1) * torch.digamma(d1 / p1))

    # term2 = Gamma((d1+p2)/p1) / Gamma(d1/p1) * (A1/A2)^p2
    # Do ratio in log-space for stability:
    log_ratio = torch.special.gammaln((d1 + p2) / p1) - torch.special.gammaln(d1 / p1)
    term2 = torch.exp(log_ratio + p2 * (torch.log(A1) - torch.log(A2)))

    # term3 = - d1/p1
    term3 = -(d1 / p1)

    return term0 + term1 + term2 + term3


def w1_gengamma_loss(
    a_true, c_true, s_true,   # (B,) true params — treated as constants (detached)
    a_pred, c_pred, s_pred,   # (B,) predicted params — gradients flow through these
    n_samples=500,
    eps=1e-12,
):
    """
    Differentiable W1 distance between two generalized gamma distributions
    using the reparameterization trick.

    GenGamma(a, c, s) samples: X = s * Z^(1/c) where Z ~ Gamma(a, 1)

    W1 is computed as mean(|sort(x_pred) - sort(x_true)|) per sample pair,
    then averaged across the batch.
    """
    # Detach true params — no gradient through these
    a_true = a_true.detach()
    c_true = c_true.detach()
    s_true = s_true.detach()

    # Clamp for numerical safety
    a_true = torch.clamp(a_true, min=eps)
    c_true = torch.clamp(c_true, min=eps)
    s_true = torch.clamp(s_true, min=eps)
    a_pred = torch.clamp(a_pred, min=eps)
    c_pred = torch.clamp(c_pred, min=eps)
    s_pred = torch.clamp(s_pred, min=eps)

    # Sample from true generalized gamma (no gradient needed)
    with torch.no_grad():
        z_true = torch.distributions.Gamma(a_true, rate=torch.ones_like(a_true)).sample((n_samples,))  # (n_samples, B)
        x_true = s_true.unsqueeze(0) * z_true.pow(1.0 / c_true.unsqueeze(0))  # (n_samples, B)
        x_true_sorted = torch.sort(x_true, dim=0).values  # (n_samples, B)

    # Sample from predicted generalized gamma (differentiable via rsample)
    z_pred = torch.distributions.Gamma(a_pred, rate=torch.ones_like(a_pred)).rsample((n_samples,))  # (n_samples, B)
    x_pred = s_pred.unsqueeze(0) * z_pred.pow(1.0 / c_pred.unsqueeze(0))  # (n_samples, B)
    x_pred_sorted = torch.sort(x_pred, dim=0).values  # (n_samples, B)

    # W1 = mean |sorted_pred - sorted_true| per batch element, then mean over batch
    w1_per_sample = (x_pred_sorted - x_true_sorted).abs().mean(dim=0)  # (B,)

    return w1_per_sample.mean()


def train_mlp_and_plot_gengamma_w1(
    mechanism: str,
    dirs: dict,
    *,
    in_name: str = "gengamma_with_logparams.csv",
    # --- Training setup
    val_frac: float = 0.2,
    batch_size: int = 128,
    max_epochs: int = 500,
    patience: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    hidden_sizes: tuple = (64, 64),
    dropout: float = 0.0,
    # --- Phase 2 (W1 loss)
    phase2_epochs: int = 200,
    phase2_lr: float = 1e-4,
    phase2_patience: int = 50,
    n_samples_w1: int = 500,
    w1_alpha: float = 1.0,
    # --- Numerical safety
    eps: float = 1e-12,
    # --- Outputs
    model_out_name: str = "mlp_gengamma_predictor.pt",
    scalers_out_name: str = "mlp_gengamma_scalers.npz",
    val_predictions_out_name: str = "mlp_gengamma_val_predictions.csv",
    train_predictions_out_name: str = "mlp_gengamma_train_predictions.csv",
) -> dict:
    """
    Trains a single MLP to perform MSE regression on generalized gamma parameters
    (log a, log c, log scale).  Saves model checkpoint, scalers, and a validation
    predictions CSV.  No W1 evaluation, no plots, no multi-start logic.

    NOTE: This implementation assumes your CSV contains:
      gengamma_param_a, gengamma_param_c, gengamma_param_scale
    and trains on log(a), log(c), log(scale) to enforce positivity.
    """
    import os
    import numpy as np
    import pandas as pd

    # sklearn for scalers/split
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
    except Exception as e:
        raise RuntimeError("scikit-learn is required for this function (StandardScaler, train_test_split).") from e

    # torch for MLP
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader
    except Exception as e:
        raise RuntimeError("PyTorch is required for this function (torch).") from e

    seed = int.from_bytes(os.urandom(4), "little")
    out_dir = dirs["mechanism"]
    os.makedirs(out_dir, exist_ok=True)

    in_csv = os.path.join(out_dir, in_name)
    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")

    # ------------------------ Load data ------------------------
    df = pd.read_csv(in_csv)

    base_cols = ["u0", "xb", "alpha", "mu_u", "sigma_u", "tau_u"]
    true_cols = ["gengamma_param_a", "gengamma_param_c", "gengamma_param_scale"]

    missing = [c for c in base_cols + true_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {in_csv}: {missing}")

    # raw + log features
    Xraw = df[base_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    Xlog = np.log(np.maximum(Xraw, eps))
    X = np.concatenate([Xraw, Xlog], axis=1)  # (N, 12)

    a_true = pd.to_numeric(df["gengamma_param_a"], errors="coerce").to_numpy(dtype=float)
    c_true = pd.to_numeric(df["gengamma_param_c"], errors="coerce").to_numpy(dtype=float)
    s_true = pd.to_numeric(df["gengamma_param_scale"], errors="coerce").to_numpy(dtype=float)

    valid = np.all(np.isfinite(X), axis=1) & np.isfinite(a_true) & np.isfinite(c_true) & np.isfinite(s_true)
    valid &= (a_true > 0) & (c_true > 0) & (s_true > 0)

    df_valid = df.loc[valid].reset_index(drop=True)
    X = X[valid]
    a_true = a_true[valid]
    c_true = c_true[valid]
    s_true = s_true[valid]

    if X.shape[0] < 50:
        raise ValueError(f"Too few valid rows after filtering: n={X.shape[0]}")

    # Targets in log-space to enforce positivity
    Y = np.stack([np.log(a_true), np.log(c_true), np.log(s_true)], axis=1)

    # ------------------------ Train/Val split ------------------------
    idx_all = np.arange(X.shape[0])
    idx_tr, idx_va = train_test_split(idx_all, test_size=val_frac, random_state=seed, shuffle=True)

    # Scalers fit on training split
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    Xtr = x_scaler.fit_transform(X[idx_tr])
    Xva = x_scaler.transform(X[idx_va])
    Ytr = y_scaler.fit_transform(Y[idx_tr])
    Yva = y_scaler.transform(Y[idx_va])

    # torch tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Ytr_t = torch.tensor(Ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Yva_t = torch.tensor(Yva, dtype=torch.float32)

    # ------------------------ Model ------------------------
    class MLP3HeadDeep(nn.Module):
        def __init__(self, in_dim=12, hidden=(64, 64), head_hidden=32, dropout=0.0, out_dim=3):
            super().__init__()
            layers = []
            d = in_dim
            for h in hidden:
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

        def forward(self, x):
            z = self.trunk(x)
            return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)

    # ------------------------ Training ------------------------
    train_loader = DataLoader(
        TensorDataset(Xtr_t, Ytr_t),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(Xva_t, Yva_t),
        batch_size=batch_size, shuffle=False, drop_last=False,
    )

    head_hidden = 32
    model = MLP3HeadDeep(in_dim=X.shape[1], hidden=hidden_sizes, head_hidden=head_hidden, dropout=dropout, out_dim=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_sum = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(loss.item()) * xb.shape[0]
            tr_n += xb.shape[0]

        model.eval()
        va_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_sum += float(loss_fn(model(xb), yb).item()) * xb.shape[0]
                va_n += xb.shape[0]

        val_loss = va_sum / max(1, va_n)
        #print(f"epoch = {epoch}, val_loss = {val_loss:.6g}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"Phase 1 complete (best_epoch={best_epoch}, best_val_mse={best_val:.6g}). "
        f"Starting Phase 2 (W1 loss)..."
    )

    # ------------------------ Phase 2: W1 loss ------------------------
    phase2_best_epoch = None
    phase2_best_val_loss = None

    if phase2_epochs > 0:
        print(f"Phase 2 (W1 loss): starting {phase2_epochs} epochs with lr={phase2_lr} (cosine annealing to 0)")

        y_mean_t = torch.tensor(y_scaler.mean_, dtype=torch.float32).to(device)
        y_scale_t = torch.tensor(y_scaler.scale_, dtype=torch.float32).to(device)

        opt2 = torch.optim.Adam(model.parameters(), lr=phase2_lr, weight_decay=weight_decay)
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=phase2_epochs, eta_min=0)
        p2_best_val = float("inf")
        p2_best_state = None
        p2_wait = 0
        use_mixed_loss = w1_alpha < 1.0

        for epoch2 in range(1, phase2_epochs + 1):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt2.zero_grad()
                yhat_scaled = model(xb)
                # Inverse-transform to log-space params
                yhat = yhat_scaled * y_scale_t + y_mean_t
                a_p = torch.exp(yhat[:, 0])
                c_p = torch.exp(yhat[:, 1])
                s_p = torch.exp(yhat[:, 2])
                y_true = yb * y_scale_t + y_mean_t
                a_t = torch.exp(y_true[:, 0])
                c_t = torch.exp(y_true[:, 1])
                s_t = torch.exp(y_true[:, 2])
                w1_loss = w1_gengamma_loss(a_t, c_t, s_t, a_p, c_p, s_p, n_samples=n_samples_w1)
                if use_mixed_loss:
                    mse_loss = loss_fn(yhat_scaled, yb)
                    loss = w1_alpha * w1_loss + (1.0 - w1_alpha) * mse_loss
                else:
                    loss = w1_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()

            model.eval()
            va_w1_sum = 0.0
            va_w1_n = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    yhat_scaled = model(xb)
                    yhat = yhat_scaled * y_scale_t + y_mean_t
                    a_p = torch.exp(yhat[:, 0])
                    c_p = torch.exp(yhat[:, 1])
                    s_p = torch.exp(yhat[:, 2])
                    y_true = yb * y_scale_t + y_mean_t
                    a_t = torch.exp(y_true[:, 0])
                    c_t = torch.exp(y_true[:, 1])
                    s_t = torch.exp(y_true[:, 2])
                    batch_w1 = w1_gengamma_loss(a_t, c_t, s_t, a_p, c_p, s_p, n_samples=n_samples_w1)
                    va_w1_sum += float(batch_w1.item()) * xb.shape[0]
                    va_w1_n += xb.shape[0]

            val_w1 = va_w1_sum / max(1, va_w1_n)

            scheduler2.step()

            if val_w1 < p2_best_val - 1e-6:
                p2_best_val = val_w1
                p2_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                phase2_best_epoch = epoch2
                phase2_best_val_loss = p2_best_val
                p2_wait = 0
            else:
                p2_wait += 1
                if p2_wait >= phase2_patience:
                    break

        if p2_best_state is not None:
            model.load_state_dict(p2_best_state)
            phase2_best_val_loss = p2_best_val

        print(f"Phase 2 complete (best_epoch={phase2_best_epoch}, best_val_w1={phase2_best_val_loss:.6g}).")


    model_path = os.path.join(out_dir, model_out_name)
    torch.save({
        "state_dict": model.state_dict(),
        "in_dim": int(X.shape[1]),
        "hidden_sizes": tuple(hidden_sizes),
        "dropout": float(dropout),
        "head_hidden": int(head_hidden),
    }, model_path)

    scaler_path = os.path.join(out_dir, scalers_out_name)
    np.savez(
        scaler_path,
        x_mean=x_scaler.mean_, x_scale=x_scaler.scale_,
        y_mean=y_scaler.mean_, y_scale=y_scaler.scale_,
        feature_names=np.array(base_cols + [f"log_{c}" for c in base_cols], dtype=object),
        target_names=np.array(["log_a", "log_c", "log_scale"], dtype=object),
    )

    # ------------------------ Validation predictions CSV ------------------------
    model.eval()
    with torch.no_grad():
        Yhat_scaled = model(Xva_t.to(device)).cpu().numpy()
    Yhat = y_scaler.inverse_transform(Yhat_scaled)  # [log_a, log_c, log_scale]
    a_pred = np.exp(Yhat[:, 0])
    c_pred = np.exp(Yhat[:, 1])
    s_pred = np.exp(Yhat[:, 2])

    val_df = df_valid.iloc[idx_va][base_cols].copy().reset_index(drop=True)
    val_df["a"] = a_true[idx_va]
    val_df["c"] = c_true[idx_va]
    val_df["scale"] = s_true[idx_va]
    val_df["a_pred"] = a_pred
    val_df["c_pred"] = c_pred
    val_df["scale_pred"] = s_pred

    val_pred_path = os.path.join(out_dir, val_predictions_out_name)
    val_df.to_csv(val_pred_path, index=False)

    # ------------------------ Training predictions CSV ------------------------
    model.eval()
    with torch.no_grad():
        Yhat_tr_scaled = model(Xtr_t.to(device)).cpu().numpy()
    Yhat_tr = y_scaler.inverse_transform(Yhat_tr_scaled)  # [log_a, log_c, log_scale]
    a_pred_tr = np.exp(Yhat_tr[:, 0])
    c_pred_tr = np.exp(Yhat_tr[:, 1])
    s_pred_tr = np.exp(Yhat_tr[:, 2])

    train_df = df_valid.iloc[idx_tr][base_cols].copy().reset_index(drop=True)
    train_df["a"] = a_true[idx_tr]
    train_df["c"] = c_true[idx_tr]
    train_df["scale"] = s_true[idx_tr]
    train_df["a_pred"] = a_pred_tr
    train_df["c_pred"] = c_pred_tr
    train_df["scale_pred"] = s_pred_tr

    train_pred_path = os.path.join(out_dir, train_predictions_out_name)
    train_df.to_csv(train_pred_path, index=False)

    print(f"✓ Saved model:            {model_path}")
    print(f"✓ Saved scalers:          {scaler_path}")
    print(f"✓ Saved val predictions:  {val_pred_path}")
    print(f"✓ Saved train predictions: {train_pred_path}")

    return {
        "mechanism": mechanism,
        "model_path": model_path,
        "scalers_path": scaler_path,
        "val_predictions_path": val_pred_path,
        "train_predictions_path": train_pred_path,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "phase2_best_epoch": int(phase2_best_epoch) if phase2_best_epoch is not None else None,
        "phase2_best_val_loss": float(phase2_best_val_loss) if phase2_best_val_loss is not None else None,
    }


def train_mlp_NLL(
    mechanism: str,
    dirs: dict,
    *,
    in_name: str = "gengamma_with_logparams.csv",
    pkl_name: str | None = None,  # defaults to f"{mechanism}_trainData.pkl"
    val_frac: float = 0.2,
    batch_size: int = 64,
    n_fpt_per_entry: int = 1000,
    max_epochs: int = 500,
    patience: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    hidden_sizes: tuple = (64, 64),
    dropout: float = 0.0,
    # Phase 2 NLL
    phase2_epochs: int = 200,
    phase2_lr: float = 1e-4,
    phase2_patience: int = 50,
    # Numerical safety
    eps: float = 1e-12,
    # Outputs
    model_out_name: str = "mlp_gengamma_predictor.pt",
    scalers_out_name: str = "mlp_gengamma_scalers.npz",
    val_predictions_out_name: str = "mlp_gengamma_val_predictions.csv",
    train_predictions_out_name: str = "mlp_gengamma_train_predictions.csv",
) -> dict:
    """
    Trains a 3-head MLP to predict generalized gamma parameters (a, c, scale) using:
    - Phase 1: MSE warm-start on log-space gengamma parameters from the CSV.
    - Phase 2: NLL fine-tuning directly on FPT samples from the PKL file.

    Saves model checkpoint, scalers, and validation/training predictions CSVs with
    the same format as train_mlp_and_plot_gengamma_w1, so SurrogateGengamma can load
    the output unchanged.
    """
    import os
    import pickle
    import numpy as np
    import pandas as pd

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
    except Exception as e:
        raise RuntimeError("scikit-learn is required for this function.") from e

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader
    except Exception as e:
        raise RuntimeError("PyTorch is required for this function.") from e

    def gengamma_logpdf(T, a, c, scale, _eps=1e-12):
        T = torch.clamp(T, min=_eps)
        a = torch.clamp(a, min=_eps)
        c = torch.clamp(c, min=_eps)
        scale = torch.clamp(scale, min=_eps)
        x_over_s = torch.clamp(T / scale, min=_eps, max=1e12)
        log_x_over_s = torch.log(x_over_s)
        pow_term = torch.clamp(torch.pow(x_over_s, c), max=1e12)
        logpdf = torch.log(c) - torch.log(scale) - torch.lgamma(a)
        logpdf = logpdf + (a * c - 1.0) * log_x_over_s - pow_term
        return logpdf

    seed = int.from_bytes(os.urandom(4), "little")
    out_dir = dirs["mechanism"]
    os.makedirs(out_dir, exist_ok=True)

    in_csv = os.path.join(out_dir, in_name)
    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")

    if pkl_name is None:
        pkl_name = f"{mechanism}_trainData.pkl"
    pkl_path = pkl_name if os.path.isabs(pkl_name) else os.path.join(os.getcwd(), pkl_name)
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Missing training PKL: {pkl_path}")

    # ------------------------ Load CSV data ------------------------
    df = pd.read_csv(in_csv)
    base_cols = ["u0", "xb", "alpha", "mu_u", "sigma_u", "tau_u"]
    true_cols = ["gengamma_param_a", "gengamma_param_c", "gengamma_param_scale"]

    missing = [c for c in base_cols + true_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {in_csv}: {missing}")

    Xraw = df[base_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    Xlog = np.log(np.maximum(Xraw, eps))
    X = np.concatenate([Xraw, Xlog], axis=1)  # (N, 12)

    a_true = pd.to_numeric(df["gengamma_param_a"], errors="coerce").to_numpy(dtype=float)
    c_true = pd.to_numeric(df["gengamma_param_c"], errors="coerce").to_numpy(dtype=float)
    s_true = pd.to_numeric(df["gengamma_param_scale"], errors="coerce").to_numpy(dtype=float)

    valid = (
        np.all(np.isfinite(X), axis=1)
        & np.isfinite(a_true) & np.isfinite(c_true) & np.isfinite(s_true)
        & (a_true > 0) & (c_true > 0) & (s_true > 0)
    )

    # Track original CSV indices so we can align with PKL FTPs_list
    orig_indices = np.where(valid)[0]
    df_valid = df.loc[valid].reset_index(drop=True)
    X = X[valid]
    a_true = a_true[valid]
    c_true = c_true[valid]
    s_true = s_true[valid]

    if X.shape[0] < 50:
        raise ValueError(f"Too few valid rows after filtering: n={X.shape[0]}")

    # ------------------------ Load PKL FPT samples ------------------------
    with open(pkl_path, "rb") as f:
        training_data = pickle.load(f)
    fpts_list_raw = training_data["FTPs_list"]

    # Build aligned FPTs list (one entry per valid CSV row, by original index)
    fpts_list = []
    for orig_i in orig_indices:
        if orig_i < len(fpts_list_raw):
            arr = fpts_list_raw[orig_i]
            if isinstance(arr, torch.Tensor):
                arr = arr.detach().cpu().numpy()
            else:
                arr = np.asarray(arr, dtype=float)
            arr = arr[np.isfinite(arr) & (arr > 0)]
        else:
            arr = np.array([], dtype=float)
        fpts_list.append(arr)

    # Targets in log-space
    Y = np.stack([np.log(a_true), np.log(c_true), np.log(s_true)], axis=1)

    # ------------------------ Train/Val split ------------------------
    idx_all = np.arange(X.shape[0])
    idx_tr, idx_va = train_test_split(idx_all, test_size=val_frac, random_state=seed, shuffle=True)

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    Xtr = x_scaler.fit_transform(X[idx_tr])
    Xva = x_scaler.transform(X[idx_va])
    Ytr = y_scaler.fit_transform(Y[idx_tr])
    Yva = y_scaler.transform(Y[idx_va])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Ytr_t = torch.tensor(Ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Yva_t = torch.tensor(Yva, dtype=torch.float32)

    # ------------------------ Model ------------------------
    class MLP3HeadDeep(nn.Module):
        def __init__(self, in_dim=12, hidden=(64, 64), head_hidden=32, dropout=0.0, out_dim=3):
            super().__init__()
            layers = []
            d = in_dim
            for h in hidden:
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

        def forward(self, x):
            z = self.trunk(x)
            return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)

    # ------------------------ Phase 1: MSE warm-start ------------------------
    train_loader = DataLoader(
        TensorDataset(Xtr_t, Ytr_t),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(Xva_t, Yva_t),
        batch_size=batch_size, shuffle=False, drop_last=False,
    )

    head_hidden = 64
    model = MLP3HeadDeep(in_dim=X.shape[1], hidden=hidden_sizes, head_hidden=head_hidden, dropout=dropout, out_dim=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        va_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_sum += float(loss_fn(model(xb), yb).item()) * xb.shape[0]
                va_n += xb.shape[0]

        val_loss = va_sum / max(1, va_n)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"Phase 1 complete (best_epoch={best_epoch}, best_val_mse={best_val:.6g}). "
        f"Starting Phase 2 (NLL loss)..."
    )

    # ------------------------ Phase 2: NLL fine-tuning ------------------------
    phase2_best_epoch = None
    phase2_best_val_loss = None

    if phase2_epochs > 0:
        print(f"Phase 2 (NLL loss): starting {phase2_epochs} epochs with lr={phase2_lr} (cosine annealing to 0)")

        y_mean_t = torch.tensor(y_scaler.mean_, dtype=torch.float32).to(device)
        y_scale_t = torch.tensor(y_scaler.scale_, dtype=torch.float32).to(device)

        opt2 = torch.optim.Adam(model.parameters(), lr=phase2_lr, weight_decay=weight_decay)
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=phase2_epochs, eta_min=0)
        p2_best_val = float("inf")
        p2_best_state = None
        p2_wait = 0

        rng = np.random.default_rng(seed)

        for epoch2 in range(1, phase2_epochs + 1):
            model.train()
            # Shuffle training indices each epoch
            epoch_order = rng.permutation(len(idx_tr))
            batch_start = 0
            tr_nll_sum = 0.0
            tr_nll_n = 0
            while batch_start < len(epoch_order):
                batch_idx = epoch_order[batch_start: batch_start + batch_size]
                batch_start += batch_size

                xb_np = Xtr[batch_idx]
                xb = torch.tensor(xb_np, dtype=torch.float32).to(device)

                opt2.zero_grad()
                yhat_scaled = model(xb)
                yhat = yhat_scaled * y_scale_t + y_mean_t
                a_p = torch.exp(yhat[:, 0])
                c_p = torch.exp(yhat[:, 1])
                s_p = torch.exp(yhat[:, 2])

                # Collect subsampled FPTs for each entry in the batch
                all_T = []
                all_a = []
                all_c = []
                all_s = []
                for local_j, global_j in enumerate(idx_tr[batch_idx]):
                    arr = fpts_list[global_j]
                    if len(arr) == 0:
                        continue
                    n_sub = min(n_fpt_per_entry, len(arr))
                    chosen = rng.choice(len(arr), size=n_sub, replace=False)
                    T_sub = torch.tensor(arr[chosen], dtype=torch.float32).to(device)
                    all_T.append(T_sub)
                    all_a.append(a_p[local_j].expand(n_sub))
                    all_c.append(c_p[local_j].expand(n_sub))
                    all_s.append(s_p[local_j].expand(n_sub))

                if not all_T:
                    continue

                T_cat = torch.cat(all_T)
                a_cat = torch.cat(all_a)
                c_cat = torch.cat(all_c)
                s_cat = torch.cat(all_s)

                nll = -gengamma_logpdf(T_cat, a_cat, c_cat, s_cat, _eps=eps).mean()
                tr_nll_sum += float(nll.item()) * len(T_cat)
                tr_nll_n += len(T_cat)
                nll.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()

            # Validation NLL
            model.eval()
            va_nll_sum = 0.0
            va_nll_n = 0
            with torch.no_grad():
                for local_j, global_j in enumerate(idx_va):
                    arr = fpts_list[global_j]
                    if len(arr) == 0:
                        continue
                    xv = torch.tensor(Xva[local_j: local_j + 1], dtype=torch.float32).to(device)
                    yhat_scaled_v = model(xv)
                    yhat_v = yhat_scaled_v * y_scale_t + y_mean_t
                    a_v = torch.exp(yhat_v[0, 0])
                    c_v = torch.exp(yhat_v[0, 1])
                    s_v = torch.exp(yhat_v[0, 2])
                    n_sub = min(n_fpt_per_entry, len(arr))
                    chosen = rng.choice(len(arr), size=n_sub, replace=False)
                    T_sub = torch.tensor(arr[chosen], dtype=torch.float32).to(device)
                    nll_v = -gengamma_logpdf(T_sub, a_v.expand(n_sub), c_v.expand(n_sub), s_v.expand(n_sub), _eps=eps).mean()
                    va_nll_sum += float(nll_v.item()) * n_sub
                    va_nll_n += n_sub

            val_nll = va_nll_sum / max(1, va_nll_n)
            train_nll = tr_nll_sum / max(1, tr_nll_n)
            scheduler2.step()

            if val_nll < p2_best_val - 1e-6:
                p2_best_val = val_nll
                p2_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                phase2_best_epoch = epoch2
                phase2_best_val_loss = p2_best_val
                p2_wait = 0
            else:
                p2_wait += 1
                if p2_wait >= phase2_patience:
                    break

            current_lr = opt2.param_groups[0]['lr']
            print(
                f"Phase 2 epoch {epoch2}/{phase2_epochs}: "
                f"train_nll={train_nll:.6g}, val_nll={val_nll:.6g}, "
                f"best_val_nll={p2_best_val:.6g}, lr={current_lr:.3e}, "
                f"patience={p2_wait}/{phase2_patience}"
            )

        if p2_best_state is not None:
            model.load_state_dict(p2_best_state)
            phase2_best_val_loss = p2_best_val

        print(f"Phase 2 complete (best_epoch={phase2_best_epoch}, best_val_nll={phase2_best_val_loss:.6g}).")

    # ------------------------ Save model & scalers ------------------------
    model_path = os.path.join(out_dir, model_out_name)
    torch.save({
        "state_dict": model.state_dict(),
        "in_dim": int(X.shape[1]),
        "hidden_sizes": tuple(hidden_sizes),
        "dropout": float(dropout),
        "head_hidden": int(head_hidden),
    }, model_path)

    scaler_path = os.path.join(out_dir, scalers_out_name)
    np.savez(
        scaler_path,
        x_mean=x_scaler.mean_, x_scale=x_scaler.scale_,
        y_mean=y_scaler.mean_, y_scale=y_scaler.scale_,
        feature_names=np.array(base_cols + [f"log_{c}" for c in base_cols], dtype=object),
        target_names=np.array(["log_a", "log_c", "log_scale"], dtype=object),
    )

    # ------------------------ Validation predictions CSV ------------------------
    model.eval()
    with torch.no_grad():
        Yhat_scaled = model(Xva_t.to(device)).cpu().numpy()
    Yhat = y_scaler.inverse_transform(Yhat_scaled)
    a_pred = np.exp(Yhat[:, 0])
    c_pred = np.exp(Yhat[:, 1])
    s_pred = np.exp(Yhat[:, 2])

    val_df = df_valid.iloc[idx_va][base_cols].copy().reset_index(drop=True)
    val_df["a"] = a_true[idx_va]
    val_df["c"] = c_true[idx_va]
    val_df["scale"] = s_true[idx_va]
    val_df["a_pred"] = a_pred
    val_df["c_pred"] = c_pred
    val_df["scale_pred"] = s_pred

    val_pred_path = os.path.join(out_dir, val_predictions_out_name)
    val_df.to_csv(val_pred_path, index=False)

    # ------------------------ Training predictions CSV ------------------------
    model.eval()
    with torch.no_grad():
        Yhat_tr_scaled = model(Xtr_t.to(device)).cpu().numpy()
    Yhat_tr = y_scaler.inverse_transform(Yhat_tr_scaled)
    a_pred_tr = np.exp(Yhat_tr[:, 0])
    c_pred_tr = np.exp(Yhat_tr[:, 1])
    s_pred_tr = np.exp(Yhat_tr[:, 2])

    train_df = df_valid.iloc[idx_tr][base_cols].copy().reset_index(drop=True)
    train_df["a"] = a_true[idx_tr]
    train_df["c"] = c_true[idx_tr]
    train_df["scale"] = s_true[idx_tr]
    train_df["a_pred"] = a_pred_tr
    train_df["c_pred"] = c_pred_tr
    train_df["scale_pred"] = s_pred_tr

    train_pred_path = os.path.join(out_dir, train_predictions_out_name)
    train_df.to_csv(train_pred_path, index=False)

    print(f"✓ Saved model:            {model_path}")
    print(f"✓ Saved scalers:          {scaler_path}")
    print(f"✓ Saved val predictions:  {val_pred_path}")
    print(f"✓ Saved train predictions: {train_pred_path}")

    return {
        "mechanism": mechanism,
        "model_path": model_path,
        "scalers_path": scaler_path,
        "val_predictions_path": val_pred_path,
        "train_predictions_path": train_pred_path,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "phase2_best_epoch": int(phase2_best_epoch) if phase2_best_epoch is not None else None,
        "phase2_best_val_loss": float(phase2_best_val_loss) if phase2_best_val_loss is not None else None,
    }


def plot_w1_from_val_predictions(
    mechanism: str,
    dirs: dict,
    *,
    val_predictions_name: str = "mlp_gengamma_val_predictions.csv",
    train_predictions_name: str = "mlp_gengamma_train_predictions.csv",
    n_samples: int = 100_000,
    use_true_vs_true: bool = False,
    plot_name: str = "mlp_gengamma_w1_val_analysis.png",
    equations_name: str = "sparse_affine_lasso_exclusive_equations.txt",
) -> dict:
    """
    Load the validation predictions CSV produced by train_mlp_and_plot_gengamma_w1,
    compute the Wasserstein-1 distance distribution between true and NN-predicted
    generalized gamma distributions, and plot the results.

    When use_true_vs_true=False, also overlays the W1 performance of the learned
    linear regression (from equations_name) on the same subplots.

    Parameters
    ----------
    mechanism : str
        Mechanism name (e.g. 'sizer' or 'adder').
    dirs : dict
        Directory dict as returned by create_output_directories.
    val_predictions_name : str
        Filename of the validation predictions CSV inside dirs['mechanism'].
    train_predictions_name : str
        Filename of the training predictions CSV inside dirs['mechanism'].
        If the file does not exist, the train curve is skipped gracefully.
    n_samples : int
        Number of random samples to draw per distribution pair for W1 estimation.
    use_true_vs_true : bool
        If True, compare two independent samples from the true distribution
        (noise-floor / Monte Carlo sampling noise calibration).
        If False (default), compare true vs NN-predicted and overlay linear regression.
    plot_name : str
        Filename for the output plot inside dirs['mechanism'].
    equations_name : str
        Filename of the sparse affine Lasso equations inside dirs['mechanism'].

    Returns
    -------
    dict with keys: mechanism, plot_path, use_true_vs_true, n_samples,
                    n_valid, n_skipped, w1_mean, w1_median, w1_q95, w1_values,
                    and optionally lr_n_valid, lr_n_skipped, lr_w1_mean,
                    lr_w1_median, lr_w1_q95, lr_w1_values,
                    train_n_valid, train_n_skipped, train_w1_mean,
                    train_w1_median, train_w1_q95, train_w1_values.
    """
    import re
    import scipy.stats
    from scipy.special import digamma as _digamma, polygamma as _polygamma

    mechanism = str(mechanism).lower()
    out_dir = dirs["mechanism"]
    csv_path = os.path.join(out_dir, val_predictions_name)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Validation predictions CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    w1_values = []
    n_skipped = 0

    # Per-row true samples are stored so that the same true samples can be reused
    # for the linear regression comparison.
    true_samples_cache = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"W1 val ({mechanism})"):
        try:
            a = float(row["a"])
            c = float(row["c"])
            scale = float(row["scale"])

            samples_1 = scipy.stats.gengamma.rvs(a, c, scale=scale, size=n_samples)

            if use_true_vs_true:
                samples_2 = scipy.stats.gengamma.rvs(a, c, scale=scale, size=n_samples)
                true_samples_cache.append(None)
            else:
                a_pred = float(row["a_pred"])
                c_pred = float(row["c_pred"])
                scale_pred = float(row["scale_pred"])
                samples_2 = scipy.stats.gengamma.rvs(a_pred, c_pred, scale=scale_pred, size=n_samples)
                true_samples_cache.append(samples_1)

            w1 = float(np.mean(np.abs(np.sort(samples_1) - np.sort(samples_2))))
            w1_values.append(w1)
        except Exception:
            n_skipped += 1
            true_samples_cache.append(None)

    w1_arr = np.array(w1_values, dtype=float)
    n_valid = len(w1_arr)

    w1_mean = float(np.mean(w1_arr)) if n_valid > 0 else float("nan")
    w1_median = float(np.median(w1_arr)) if n_valid > 0 else float("nan")
    w1_q95 = float(np.percentile(w1_arr, 95)) if n_valid > 0 else float("nan")

    # ---- Linear regression overlay (only when use_true_vs_true=False) ----
    w1_lr_arr = None
    lr_n_valid = 0
    lr_n_skipped = 0

    if not use_true_vs_true:
        eq_path = os.path.join(out_dir, equations_name)
        if not os.path.exists(eq_path):
            print(f"Warning: equations file not found: {eq_path}. Skipping linear regression overlay.")
        else:
            # Helper: digamma and trigamma
            def _psi(a):
                return _digamma(a)

            def _psi1(a):
                return _polygamma(1, a)

            # Invert trigamma: solve psi1(a) = target for a>0
            def _solve_for_a(target, a_lo=1e-10, a_hi=1e8, tol=1e-12, max_iter=120):
                target = float(target)
                if not (np.isfinite(target) and target > 0):
                    raise ValueError(f"Target for trigamma inversion must be positive; got {target}")
                f_lo = float(_psi1(a_lo) - target)
                f_hi = float(_psi1(a_hi) - target)
                guard = 0
                while f_lo * f_hi > 0 and guard < 60:
                    a_hi *= 2.0
                    f_hi = float(_psi1(a_hi) - target)
                    guard += 1
                lo, hi = a_lo, a_hi
                flo = f_lo
                for _ in range(max_iter):
                    mid = 0.5 * (lo + hi)
                    fm = float(_psi1(mid) - target)
                    if abs(fm) < tol:
                        return float(mid)
                    if flo * fm > 0:
                        lo, flo = mid, fm
                    else:
                        hi = mid
                return float(0.5 * (lo + hi))

            # Convert (mu_log, sigma2_log, p) -> SciPy gengamma(a, c, scale)
            def _msc_to_acs(mu_log, sigma2_log, p):
                mu_log = float(mu_log)
                sigma2_log = float(sigma2_log)
                p = float(p)
                if not (np.isfinite(mu_log) and np.isfinite(sigma2_log) and sigma2_log > 0
                        and np.isfinite(p) and p > 0):
                    raise ValueError("Invalid (mu_log, sigma2_log, p). Need sigma2_log>0 and p>0.")
                c = 1.0 / (p * p)
                a = _solve_for_a(sigma2_log * (c * c))
                scale = float(np.exp(mu_log - _psi(a) / c))
                if not (np.isfinite(scale) and scale > 0):
                    raise ValueError("Computed scale invalid.")
                return float(a), float(c), float(scale)

            # Parse equations file into target -> (intercept, {feature: coef})
            def _parse_equations(txt_path, mechanism_lower):
                with open(txt_path, "r") as f:
                    lines = [ln.rstrip("\n") for ln in f]
                eqs = {}
                current_mech = None
                current_target = None

                def norm(s):
                    return s.replace("\u2212", "-").strip()

                mech_pat = re.compile(
                    r"^\[(.*?)\]\s*target\s*=\s*([A-Za-z0-9_]+)\s*$", re.IGNORECASE
                )
                intercept_pat = re.compile(
                    r"^([A-Za-z0-9_]+)\s*=\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*$"
                )
                term_pat = re.compile(
                    r"^([+-])\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)\s*\*\s*([A-Za-z0-9_]+)\s*$"
                )
                for raw in lines:
                    s = norm(raw)
                    if not s:
                        continue
                    m = mech_pat.match(s)
                    if m:
                        current_mech = m.group(1).strip().lower()
                        current_target = m.group(2).strip()
                        continue
                    if s.lower().startswith("chosen feature-set"):
                        continue
                    m2 = intercept_pat.match(s)
                    if m2:
                        t = m2.group(1)
                        b0 = float(m2.group(2))
                        if current_mech is not None and current_mech != mechanism_lower:
                            current_target = None
                            continue
                        current_target = t
                        eqs[current_target] = {"intercept": b0, "coefs": {}}
                        continue
                    m3 = term_pat.match(s)
                    if m3 and current_target in eqs:
                        sign = 1.0 if m3.group(1) == "+" else -1.0
                        mag = float(m3.group(2))
                        feat = m3.group(3)
                        eqs[current_target]["coefs"][feat] = (
                            eqs[current_target]["coefs"].get(feat, 0.0) + sign * mag
                        )
                out = {}
                for t, d in eqs.items():
                    out[t] = (float(d["intercept"]), {k: float(v) for k, v in d["coefs"].items()})
                return out

            try:
                eqs = _parse_equations(eq_path, mechanism)
            except Exception as exc:
                print(f"Warning: failed to parse equations file ({exc}). Skipping linear regression overlay.")
                eqs = None

            if eqs is not None:
                base_cols = ["u0", "xb", "alpha", "mu_u", "sigma_u", "tau_u"]
                eps = 1e-12
                Xraw = df[base_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                Xlog = np.log(np.maximum(Xraw, eps))
                feat_map = {
                    "u0": Xraw[:, 0], "xb": Xraw[:, 1], "alpha": Xraw[:, 2],
                    "mu_u": Xraw[:, 3], "sigma_u": Xraw[:, 4], "tau_u": Xraw[:, 5],
                    "log_u0": Xlog[:, 0], "log_xb": Xlog[:, 1], "log_alpha": Xlog[:, 2],
                    "log_mu_u": Xlog[:, 3], "log_sigma_u": Xlog[:, 4], "log_tau_u": Xlog[:, 5],
                }

                lr_w1_values = []
                for row_idx, (_, row) in enumerate(
                    tqdm(df.iterrows(), total=len(df), desc=f"W1 LR val ({mechanism})")
                ):
                    cached_true = true_samples_cache[row_idx]
                    if cached_true is None:
                        lr_n_skipped += 1
                        continue
                    try:
                        pred = {}
                        for t, (b0, coefs) in eqs.items():
                            val = b0
                            for feat, coef in coefs.items():
                                if feat not in feat_map:
                                    raise KeyError(f"Unknown feature '{feat}' in equation for {t}.")
                                val += coef * float(feat_map[feat][row_idx])
                            pred[t] = float(val)

                        mu_log = pred["gengamma_mu_log"]
                        sigma2_log = pred["gengamma_sigma2_log"]
                        p = pred["gengamma_p"]

                        a_lr, c_lr, scale_lr = _msc_to_acs(mu_log, sigma2_log, p)
                        samples_lr = scipy.stats.gengamma.rvs(a_lr, c_lr, scale=scale_lr, size=n_samples)
                        w1_lr = float(np.mean(np.abs(np.sort(cached_true) - np.sort(samples_lr))))
                        lr_w1_values.append(w1_lr)
                    except Exception:
                        lr_n_skipped += 1

                w1_lr_arr = np.array(lr_w1_values, dtype=float)
                lr_n_valid = len(w1_lr_arr)

    # ---- Train predictions W1 ----
    w1_train_arr = None
    train_n_valid = 0
    train_n_skipped = 0

    train_csv_path = os.path.join(out_dir, train_predictions_name)
    if os.path.exists(train_csv_path):
        df_train = pd.read_csv(train_csv_path)
        train_w1_values = []
        for _, row in tqdm(df_train.iterrows(), total=len(df_train), desc=f"W1 train ({mechanism})"):
            try:
                a = float(row["a"])
                c = float(row["c"])
                scale = float(row["scale"])

                samples_1 = scipy.stats.gengamma.rvs(a, c, scale=scale, size=n_samples)

                if use_true_vs_true:
                    samples_2 = scipy.stats.gengamma.rvs(a, c, scale=scale, size=n_samples)
                else:
                    a_pred = float(row["a_pred"])
                    c_pred = float(row["c_pred"])
                    scale_pred = float(row["scale_pred"])
                    samples_2 = scipy.stats.gengamma.rvs(a_pred, c_pred, scale=scale_pred, size=n_samples)

                w1 = float(np.mean(np.abs(np.sort(samples_1) - np.sort(samples_2))))
                train_w1_values.append(w1)
            except Exception:
                train_n_skipped += 1

        w1_train_arr = np.array(train_w1_values, dtype=float)
        train_n_valid = len(w1_train_arr)

    # ---- Plot ----
    mode_label = "true vs true (noise floor)" if use_true_vs_true else "true vs predicted"
    mech_upper = mechanism.upper()
    title = f"{mech_upper} \u2014 W1: {mode_label}"

    fig, (ax_pdf, ax_cdf) = plt.subplots(1, 2, figsize=(12, 5))

    if n_valid > 0:
        arrays_to_concat = [w1_arr]
        if w1_lr_arr is not None and lr_n_valid > 0:
            arrays_to_concat.append(w1_lr_arr)
        if w1_train_arr is not None and train_n_valid > 0:
            arrays_to_concat.append(w1_train_arr)
        if len(arrays_to_concat) > 1:
            shared_bins = np.histogram_bin_edges(
                np.concatenate(arrays_to_concat), bins="auto"
            )
        else:
            shared_bins = "auto"
        ax_pdf.hist(w1_arr, bins=shared_bins, density=True, color="tab:blue", label=f"NN val (n={n_valid})", alpha=0.7)
    if w1_lr_arr is not None and lr_n_valid > 0:
        ax_pdf.hist(w1_lr_arr, bins=shared_bins, density=True, color="tab:orange",
                    label=f"Linear reg. (n={lr_n_valid})", alpha=0.7)
    if w1_train_arr is not None and train_n_valid > 0:
        ax_pdf.hist(w1_train_arr, bins=shared_bins, density=True, color="tab:green",
                    label=f"NN train (n={train_n_valid})", alpha=0.7)
    ax_pdf.set_xlabel("Wasserstein-1 distance (W1)")
    ax_pdf.set_ylabel("Density")
    ax_pdf.set_title("PDF")
    ax_pdf.grid(True)
    ax_pdf.set_xlim([0, 0.2])
    ax_pdf.legend()

    if n_valid > 0:
        sorted_w1 = np.sort(w1_arr)
        cdf_y = np.arange(1, n_valid + 1) / n_valid
        ax_cdf.plot(sorted_w1, cdf_y, color="tab:blue", label=f"NN val (n={n_valid})")
    if w1_lr_arr is not None and lr_n_valid > 0:
        sorted_lr = np.sort(w1_lr_arr)
        cdf_y_lr = np.arange(1, lr_n_valid + 1) / lr_n_valid
        ax_cdf.plot(sorted_lr, cdf_y_lr, color="tab:orange", label=f"Linear reg. (n={lr_n_valid})")
    if w1_train_arr is not None and train_n_valid > 0:
        sorted_train = np.sort(w1_train_arr)
        cdf_y_train = np.arange(1, train_n_valid + 1) / train_n_valid
        ax_cdf.plot(sorted_train, cdf_y_train, color="tab:green", label=f"NN train (n={train_n_valid})")
    ax_cdf.set_xlabel("Wasserstein-1 distance (W1)")
    ax_cdf.set_ylabel("Cumulative probability")
    ax_cdf.set_ylim([0, 1.02])
    ax_cdf.set_xlim([0, 0.2])
    ax_cdf.set_title("CDF")
    ax_cdf.grid(True)
    ax_cdf.legend()

    fig.suptitle(title, fontweight="bold")
    plt.tight_layout()

    plot_path = os.path.join(out_dir, plot_name)
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"✓ Saved W1 val analysis plot: {plot_path}")
    print(f"  n_valid={n_valid}, n_skipped={n_skipped}, w1_mean={w1_mean:.4g}, w1_median={w1_median:.4g}, w1_q95={w1_q95:.4g}")

    result = {
        "mechanism": mechanism,
        "plot_path": plot_path,
        "use_true_vs_true": use_true_vs_true,
        "n_samples": n_samples,
        "n_valid": n_valid,
        "n_skipped": n_skipped,
        "w1_mean": w1_mean,
        "w1_median": w1_median,
        "w1_q95": w1_q95,
        "w1_values": w1_arr,
    }

    if w1_lr_arr is not None:
        result["lr_n_valid"] = lr_n_valid
        result["lr_n_skipped"] = lr_n_skipped
        result["lr_w1_mean"] = float(np.mean(w1_lr_arr)) if lr_n_valid > 0 else float("nan")
        result["lr_w1_median"] = float(np.median(w1_lr_arr)) if lr_n_valid > 0 else float("nan")
        result["lr_w1_q95"] = float(np.percentile(w1_lr_arr, 95)) if lr_n_valid > 0 else float("nan")
        result["lr_w1_values"] = w1_lr_arr

    if w1_train_arr is not None:
        result["train_n_valid"] = train_n_valid
        result["train_n_skipped"] = train_n_skipped
        result["train_w1_mean"] = float(np.mean(w1_train_arr)) if train_n_valid > 0 else float("nan")
        result["train_w1_median"] = float(np.median(w1_train_arr)) if train_n_valid > 0 else float("nan")
        result["train_w1_q95"] = float(np.percentile(w1_train_arr, 95)) if train_n_valid > 0 else float("nan")
        result["train_w1_values"] = w1_train_arr

    return result


def plot_nn_fptd_contour_comparison_adder_vs_sizer(
    *,
    base_results_dir: str = "distribution_analysis_results",
    # tau settings -> rows
    tau_values: tuple = (0.5, 5.0),
    # fixed mu/sigma per mechanism
    sizer_mu_sigma: tuple = (1.0, 0.1),
    adder_mu_sigma: tuple = (0.5, 0.05),
    # u0 rule
    u0_equals_mu: bool = True,
    # grid settings
    n_alpha: int = 80,
    n_xb: int = 80,
    alpha_range: tuple | None = None,
    xb_range: tuple | None = None,
    auto_ranges_from_pkl: bool = True,
    range_quantiles: tuple = (0.01, 0.99),
    # plotting settings
    levels: int = 25,
    cmap: str = "viridis",
    share_color_scale_per_row: bool = True,
    save_prefix: str | None = None,   # prefix (without suffix)
    dpi: int = 160,
    show: bool = False,
):
    """
    Create THREE 2x2 contour-figures comparing NN-predicted FPTDs between:
      - Sizer (mu_u=1, sigma_u=0.1)
      - Adder (mu_u=0.5, sigma_u=0.05)
    with u0 = mu_u, and tau_u in two rows: tau_values[0], tau_values[1].

    The contour axes are (alpha, xb).
    Figures:
      1) mean of predicted FPTD
      2) variance of predicted FPTD
      3) CV of predicted FPTD = std/mean

    Assumptions consistent with your training pipeline:
      - Inputs are 12-dim: [u0, xb, alpha, mu_u, sigma_u, tau_u, log(u0), ..., log(tau_u)].
      - NN outputs are standardized then inverse-transformed using saved y-scaler;
        targets are log(a), log(c), log(scale) so that a,c,scale > 0.
      - Saved files:
          <base_results_dir>/<mechanism>/mlp_gengamma_predictor.pt
          <base_results_dir>/<mechanism>/mlp_gengamma_scalers.npz
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    # torch + scipy are required here
    try:
        import torch
        import torch.nn as nn
    except Exception as e:
        raise RuntimeError("PyTorch is required (import torch failed).") from e

    try:
        from scipy.stats import gengamma as _gengamma
    except Exception as e:
        raise RuntimeError("SciPy is required (scipy.stats.gengamma).") from e

    # --------------------- helpers ---------------------
    def _load_scalers_npz(npz_path: str):
        z = np.load(npz_path, allow_pickle=True)
        x_mean = z["x_mean"].astype(float)
        x_scale = z["x_scale"].astype(float)
        y_mean = z["y_mean"].astype(float)
        y_scale = z["y_scale"].astype(float)
        return x_mean, x_scale, y_mean, y_scale

    class _MLP(nn.Module):
        def __init__(self, in_dim=12, hidden=(64, 64), head_hidden=32, dropout=0.0, out_dim=3):
            super().__init__()
            layers = []
            d = in_dim
            for h in hidden:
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

        def forward(self, x):
            z = self.trunk(x)
            return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)

    def _load_model(model_path: str):
        ckpt = torch.load(model_path, map_location="cpu")
        in_dim = int(ckpt.get("in_dim", 12))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))
        model = _MLP(in_dim=in_dim, hidden=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    def _extract_alpha_xb_ranges_from_pkl(mechanism: str):
        """
        Optional: use cached <mechanism>_trainData.pkl to set alpha/xb ranges from
        empirical quantiles of params_list.
        """
        import pickle

        pkl_name = f"{mechanism.lower()}_trainData.pkl"
        candidates = [
            os.path.join(os.getcwd(), pkl_name),
            os.path.join(base_results_dir, mechanism.lower(), pkl_name),
            os.path.join(base_results_dir, pkl_name),
        ]
        pkl_path = next((p for p in candidates if os.path.exists(p)), None)
        if pkl_path is None:
            return None

        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        params_list = data.get("params_list", [])
        if not params_list:
            return None

        def _to_scalar(x):
            try:
                if hasattr(x, "detach"):
                    x = x.detach()
                if hasattr(x, "cpu"):
                    x = x.cpu()
                if hasattr(x, "numpy"):
                    x = x.numpy()
                x = np.asarray(x).reshape(-1)
                return float(x[0]) if x.size else np.nan
            except Exception:
                return np.nan

        alpha_vals, xb_vals = [], []
        for p in params_list:
            if not isinstance(p, dict):
                continue
            bar = p.get("barrier", {}) if isinstance(p.get("barrier", {}), dict) else {}
            a = _to_scalar(bar.get("alpha", np.nan))
            x = _to_scalar(bar.get("xb", np.nan))
            if np.isfinite(a):
                alpha_vals.append(a)
            if np.isfinite(x) and x > 0:
                xb_vals.append(x)

        alpha_vals = np.asarray(alpha_vals, float)
        xb_vals = np.asarray(xb_vals, float)
        if alpha_vals.size < 10 or xb_vals.size < 10:
            return None

        qlo, qhi = range_quantiles
        a_lo, a_hi = np.quantile(alpha_vals, [qlo, qhi])
        x_lo, x_hi = np.quantile(xb_vals, [qlo, qhi])
        if not (np.isfinite(a_lo) and np.isfinite(a_hi) and a_hi > a_lo):
            return None
        if not (np.isfinite(x_lo) and np.isfinite(x_hi) and x_hi > x_lo):
            return None
        return (float(a_lo), float(a_hi)), (float(x_lo), float(x_hi))

    def _build_X12(u0, xb, alpha, mu_u, sigma_u, tau_u, eps=1e-12):
        raw = np.array([u0, xb, alpha, mu_u, sigma_u, tau_u], dtype=float)
        log = np.log(np.maximum(raw, eps))
        return np.concatenate([raw, log], axis=0)

    def _predict_gengamma_params_grid(model, x_mean, x_scale, y_mean, y_scale,
                                     A_grid, Xb_grid, mu_u, sigma_u, tau_u):
        eps = 1e-12
        u0 = mu_u if u0_equals_mu else mu_u

        H, W = A_grid.shape
        X = np.zeros((H * W, 12), dtype=float)
        k = 0
        for i in range(H):
            for j in range(W):
                X[k, :] = _build_X12(
                    u0, Xb_grid[i, j], A_grid[i, j],
                    mu_u, sigma_u, tau_u, eps=eps
                )
                k += 1

        # Standardize like StandardScaler: (X - mean)/scale
        Xs = (X - x_mean) / np.maximum(x_scale, 1e-12)

        with torch.no_grad():
            Xt = torch.tensor(Xs, dtype=torch.float32)
            Yhat_s = model(Xt).cpu().numpy()

        # inverse transform: Y = Y_s * y_scale + y_mean
        Yhat = Yhat_s * np.maximum(y_scale, 1e-12) + y_mean

        # outputs are log(a), log(c), log(scale)
        a_hat = np.exp(Yhat[:, 0])
        c_hat = np.exp(Yhat[:, 1])
        s_hat = np.exp(Yhat[:, 2])

        return a_hat.reshape(H, W), c_hat.reshape(H, W), s_hat.reshape(H, W)

    def _metric_from_gengamma(a, c, s, which: str):
        """
        Scalar summary from gengamma(a,c,scale=s,loc=0).
        Supports: mean, var/variance, std, cv, median, qXX.
        """
        which = str(which).lower()
        dist = _gengamma(a, c, loc=0.0, scale=s)

        if which == "mean":
            return dist.mean()
        if which in ("var", "variance"):
            return dist.var()
        if which == "std":
            return dist.std()
        if which == "cv":
            m = dist.mean()
            v = dist.var()
            if not (np.isfinite(m) and m > 0 and np.isfinite(v) and v >= 0):
                return np.nan
            return np.sqrt(v) / m
        if which == "median":
            return dist.ppf(0.5)
        if which.startswith("q"):
            q = float(which[1:]) / 100.0
            return dist.ppf(q)

        raise ValueError(f"Unknown metric='{which}'. Use mean/var/std/cv/median/q10/q90 etc.")

    def _compute_Z(a_grid, c_grid, s_grid, which: str):
        H, W = a_grid.shape
        Z = np.full((H, W), np.nan, dtype=float)
        for i in range(H):
            for j in range(W):
                a = float(a_grid[i, j])
                c = float(c_grid[i, j])
                s = float(s_grid[i, j])
                if not (np.isfinite(a) and a > 0 and np.isfinite(c) and c > 0 and np.isfinite(s) and s > 0):
                    continue
                try:
                    Z[i, j] = _metric_from_gengamma(a, c, s, which)
                except Exception:
                    Z[i, j] = np.nan
        return Z

    def _paths_for_mech(mech: str):
        mech_dir = os.path.join(base_results_dir, mech.lower())
        model_path = os.path.join(mech_dir, "mlp_gengamma_predictor.pt")
        scaler_path = os.path.join(mech_dir, "mlp_gengamma_scalers.npz")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Missing model: {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Missing scalers: {scaler_path}")
        return model_path, scaler_path

    # --------------------- load models/scalers ---------------------
    model_sizer_path, scaler_sizer_path = _paths_for_mech("sizer")
    model_adder_path, scaler_adder_path = _paths_for_mech("adder")

    model_sizer = _load_model(model_sizer_path)
    model_adder = _load_model(model_adder_path)

    xs_mean_s, xs_scale_s, ys_mean_s, ys_scale_s = _load_scalers_npz(scaler_sizer_path)
    xs_mean_a, xs_scale_a, ys_mean_a, ys_scale_a = _load_scalers_npz(scaler_adder_path)

    # --------------------- set alpha/xb ranges ---------------------
    if auto_ranges_from_pkl and (alpha_range is None or xb_range is None):
        r_s = _extract_alpha_xb_ranges_from_pkl("sizer")
        r_a = _extract_alpha_xb_ranges_from_pkl("adder")

        if r_s is not None and r_a is not None:
            (a_lo_s, a_hi_s), (x_lo_s, x_hi_s) = r_s
            (a_lo_a, a_hi_a), (x_lo_a, x_hi_a) = r_a
            alpha_range = alpha_range or (min(a_lo_s, a_lo_a), max(a_hi_s, a_hi_a))
            xb_range = xb_range or (min(x_lo_s, x_lo_a), max(x_hi_s, x_hi_a))
        elif r_s is not None:
            alpha_range = alpha_range or r_s[0]
            xb_range = xb_range or r_s[1]
        elif r_a is not None:
            alpha_range = alpha_range or r_a[0]
            xb_range = xb_range or r_a[1]

    # fallbacks
    if alpha_range is None:
        alpha_range = (0.0, 0.02)
    if xb_range is None:
        xb_range = (0.2, 2.0)

    a_min, a_max = map(float, alpha_range)
    x_min, x_max = map(float, xb_range)

    alpha_vec = np.linspace(a_min, a_max, n_alpha)
    xb_vec = np.linspace(x_min, x_max, n_xb)

    # mesh with xb as x-axis, alpha as y-axis
    Xb_grid, A_grid = np.meshgrid(xb_vec, alpha_vec)

    # fixed params
    mu_s, sig_s = map(float, sizer_mu_sigma)
    mu_a, sig_a = map(float, adder_mu_sigma)

    tau_values = tuple(float(t) for t in tau_values)
    if len(tau_values) != 2:
        raise ValueError("tau_values must have length 2 (for 2 rows).")

    mechs = ["sizer", "adder"]
    metrics_to_plot = ["mean", "var", "cv"]  # <-- UPDATED: now includes CV

    # Compute all Z grids for all metrics
    Z = {(metric, mech, tau): None for metric in metrics_to_plot for mech in mechs for tau in tau_values}

    for tau_u in tau_values:
        # sizer
        a_hat_s, c_hat_s, s_hat_s = _predict_gengamma_params_grid(
            model_sizer, xs_mean_s, xs_scale_s, ys_mean_s, ys_scale_s,
            A_grid, Xb_grid, mu_s, sig_s, tau_u
        )
        for metric in metrics_to_plot:
            Z[(metric, "sizer", tau_u)] = _compute_Z(a_hat_s, c_hat_s, s_hat_s, metric)

        # adder
        a_hat_a, c_hat_a, s_hat_a = _predict_gengamma_params_grid(
            model_adder, xs_mean_a, xs_scale_a, ys_mean_a, ys_scale_a,
            A_grid, Xb_grid, mu_a, sig_a, tau_u
        )
        for metric in metrics_to_plot:
            Z[(metric, "adder", tau_u)] = _compute_Z(a_hat_a, c_hat_a, s_hat_a, metric)

    # --------------------- plotting helper (one figure per metric) ---------------------
    def _plot_one_metric(which: str, out_path: str):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)

        for r, tau_u in enumerate(tau_values):
            # share color scale across the two mechanisms for the row (optional)
            if share_color_scale_per_row:
                row_vals = []
                for mech in mechs:
                    zz = Z[(which, mech, tau_u)]
                    if zz is not None:
                        row_vals.append(zz[np.isfinite(zz)])
                if row_vals:
                    row_vals = np.concatenate(row_vals)
                    vmin, vmax = float(np.nanmin(row_vals)), float(np.nanmax(row_vals))
                else:
                    vmin, vmax = None, None
            else:
                vmin, vmax = None, None

            for c, mech in enumerate(mechs):
                ax = axes[r, c]
                zz = Z[(which, mech, tau_u)]

                if vmin is not None and vmax is not None and np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
                    lvls = np.linspace(vmin, vmax, levels)
                else:
                    lvls = levels

                cf = ax.contourf(Xb_grid, A_grid, zz, levels=lvls, cmap=cmap)

                if mech == "sizer":
                    title_line = f"SIZER | mu_u={mu_s:g}, sigma_u={sig_s:g}"
                else:
                    title_line = f"ADDER | mu_u={mu_a:g}, sigma_u={sig_a:g}"

                ax.set_title(
                    f"{title_line}\n" + r"$\tau_u$" + f"={tau_u:g} | metric={which}",
                    fontweight="bold"
                )

                ax.set_xlabel(r"$x_b$")
                ax.set_ylabel(r"$\alpha$")
                ax.grid(alpha=0.2)

                cb = fig.colorbar(cf, ax=ax, shrink=0.92)
                cb.set_label(f"FPTD {which}")

        fig.suptitle(
            f"NN-predicted FPTD {which} contours vs (alpha, xb)\n"
            "Rows: tau_u settings | Cols: mechanism | u0=mu_u",
            fontweight="bold", y=0.98
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

    # output paths
    if save_prefix is None:
        save_prefix = os.path.join(base_results_dir, "nn_fptd_contours_adder_vs_sizer")

    out_paths = {}
    for metric in metrics_to_plot:
        out_paths[metric] = f"{save_prefix}_{metric}.png"
        _plot_one_metric(metric, out_paths[metric])

    print("✓ Saved contour comparison figures:")
    for k, v in out_paths.items():
        print(f"  - {k}: {v}")

    return out_paths

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Analyze parametric distributions for FPTDs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze sizer mechanism with 100 samples
  python analyze_distributions.py --mechanism sizer --n_samples 100
  
  # Analyze adder mechanism with 100 samples
  python analyze_distributions.py --mechanism adder --n_samples 100
  
  # Analyze both mechanisms with 500 samples each
  python analyze_distributions.py --mechanism both --n_samples 500
  
  # Quick test with 5 samples
  python analyze_distributions.py --mechanism sizer --n_samples 5
        """
    )
    
    parser.add_argument('--mechanism', type=str, default='both', required=False,
                       choices=['sizer', 'adder', 'both'],
                       help='Which mechanism to analyze')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of samples to analyze (default: 100)')
    parser.add_argument('--max_plots', type=int, default=30,
                       help='Maximum number of individual plots to generate (default: 10)')    
    parser.add_argument("--onlyGenGamma", action="store_true",
                    help="Enable fitting only generalized gamma distribution.")
    parser.add_argument("--forceRecomputeAll", action="store_true",
                    help="Enable fitting only generalized gamma distribution.")
    parser.add_argument("--forceMLPtrain", action="store_true",
                    help="Enable fitting only generalized gamma distribution.")
    parser.add_argument("--mlp_train_mode", type=str, default="nll",
                    choices=["nll", "w1"],
                    help="MLP training method: 'nll' (negative log-likelihood on FPT samples, default) or 'w1' (W1 distance on gengamma params).")

    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("FPTD PARAMETRIC DISTRIBUTION ANALYSIS")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Mechanism(s): {args.mechanism}")
    print(f"  Samples to analyze: {args.n_samples}")
    print(f"  Max individual plots: {args.max_plots}")
    
    # Run analysis
    if args.mechanism == 'both':
        mechanisms = ['sizer', 'adder']
    else:
        mechanisms = [args.mechanism]
    
    results = {}
    for mechanism in mechanisms:
        dirs = create_output_directories(mechanism)
        all_csv_file = os.path.join(dirs['mechanism'], 'all_samples_all_distributions.csv')
        if not(args.forceRecomputeAll) and os.path.exists(all_csv_file):
            print(f'{all_csv_file} already exists')
            results[mechanism] = None
        else:
            result = analyze_mechanism(mechanism, args.n_samples, args.max_plots, args.onlyGenGamma)
            if result is not None:
                results[mechanism] = result
        
        # Generate W1 distance comparison plot (whether results were just generated or already exist)
        plot_w1_distance_comparison(mechanism, dirs)
        plot_parameter_support_vs_samples(mechanism, dirs)
        
        # 1) Build/export gengamma + (mu, sigma^2, p)
        export_csv = export_gengamma_with_log_params(mechanism, dirs)
        
        # 2) Validate the transformation empirically with Wasserstein-1
        if False and args.forceRecomputeAll or not(os.path.exists(os.path.join(dirs['mechanism'], 'gengamma_transform_validation.txt'))):
            validate_gengamma_transform(mechanism, dirs, in_name=os.path.basename(export_csv), n_samples=2000000, seed=0, w1_abs_tol=5e-4, w1_rel_tol=5e-4)
        
        # After export_gengamma_with_log_params(...)
        plot_gengamma_logparams_histograms(mechanism, dirs)
        
        if args.forceRecomputeAll or not(os.path.exists(os.path.join(dirs['mechanism'], 'sparse_affine_gengamma_w1_two_curves_report.txt'))):
            
            # After export_gengamma_with_log_params(...)
            fit_sparse_affine_relations_lasso_1se(mechanism, dirs)
            
            validate_sparse_affine_gengamma_w1(
                mechanism, dirs,
                in_name="gengamma_with_logparams.csv",
                equations_name="sparse_affine_lasso_exclusive_equations.txt",
                n_samples=2000000,   # start moderate; increase later
                seed=0,
                w1_abs_tol=5e-4,
                w1_rel_tol=5e-4,
                max_rows=None      # set e.g. 200 for quick test
            )
        
        if args.forceRecomputeAll or args.forceMLPtrain or not(os.path.exists(os.path.join(dirs['mechanism'], 'mlp_gengamma_predictor.pt'))):
            if args.mlp_train_mode == "nll":
                train_mlp_NLL(
                    mechanism, dirs,
                    val_frac=0.2,
                    hidden_sizes=(128, 128, 64),
                    lr=1e-3,
                    weight_decay=1e-5,
                    dropout=0.02,
                    batch_size=64,
                    max_epochs=50,
                    patience=20,
                    # Phase 2 NLL
                    phase2_epochs=1000,
                    phase2_lr=1e-3,
                    phase2_patience=200,
                    n_fpt_per_entry=1000,
                )
            else:
                train_mlp_and_plot_gengamma_w1(
                    mechanism, dirs,
                    val_frac=0.2,
                    hidden_sizes=(128, 128, 64),
                    lr=3e-4,
                    weight_decay=1e-5,
                    dropout=0.02,
                    batch_size=64,
                    max_epochs=50,
                    patience=20,
                    # Phase 2 (W1 loss)
                    phase2_epochs=1000,
                    phase2_lr=1e-3,
                    phase2_patience=200,
                    n_samples_w1=20000,
                    w1_alpha=1.0,
                )

        val_pred_csv = os.path.join(dirs['mechanism'], 'mlp_gengamma_val_predictions.csv')
        if os.path.exists(val_pred_csv):
            plot_w1_from_val_predictions(mechanism, dirs)
            plot_w1_from_val_predictions(mechanism, dirs, use_true_vs_true=True,
                                         plot_name="mlp_gengamma_w1_val_noise_floor.png")

            
    # Generate FPT distribution comparison plot if both mechanisms are being analyzed
    if len(mechanisms) == 2:
        plot_fpt_distribution_comparison_from_FPTs()
        
        # Example usage (in main or interactive):
        plot_nn_fptd_contour_comparison_adder_vs_sizer(
            #metric="mean",
            tau_values=(0.5, 5.0),
            n_alpha=100,
            n_xb=100,
            auto_ranges_from_pkl=True,
            show=False,
        )

    
    # Final summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    
    for mechanism in mechanisms:
        if mechanism in results:
            if not(results[mechanism] is None):
                print(f"\n{mechanism.upper()} results: {results[mechanism]['dirs']['mechanism']}/")
    
    print("\n")


if __name__ == '__main__':
    main()
