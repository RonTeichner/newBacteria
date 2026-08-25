"""
distribution_plotting.py
All plot_* functions for parametric FPTD distribution analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from tqdm import tqdm
from main_func import FPTDDataset, get_FTPD_bins
from distribution_algorithms import create_output_directories, _to_scalar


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
    # Paths (follow your repo structure)
    # ----------------------------------------------------------------------
    samples_csv = os.path.join(dirs['mechanism'], 'all_samples_all_distributions.csv')
    ref_csv = os.path.join('distribution_analysis_results', 'datasets_analysis',
                           f'datasets_theta_u_estimates_dimensionless_{mechanism}.csv')
    full_pkl = f"{mechanism}_trainData.pkl"  # written by FPTDDataset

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
        df_samples = pd.read_csv(samples_csv)  # u0, xb, alpha, mu_u, sigma_u, tau_u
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
                data = pickle.load(f)  # {'params_list', 'hist_list', 'FTPs_list'}
            params_list = data.get("params_list", [])
            # Reuse the structure documented in extract_theta_from_params_list
            def _to_scalar_local(x):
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
                u0 = _to_scalar_local(p.get("u0", np.nan))
                bar = p.get("barrier", {}) if isinstance(p, dict) else {}
                th  = p.get("theta_u", {}) if isinstance(p, dict) else {}
                xb  = _to_scalar_local(bar.get("xb", np.nan))
                alp = _to_scalar_local(bar.get("alpha", np.nan))
                mu  = _to_scalar_local(th.get("mu_u", np.nan))
                sig = _to_scalar_local(th.get("sigma_u", np.nan))
                tau = _to_scalar_local(th.get("tau_u", np.nan))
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
      - We sample k_per_entry FPT values from each entry in FTPs_list[i].
      - We read per-entry parameters from params_list[i] with expected structure:
          p['u0'], p['barrier']['xb'], p['barrier']['alpha'], p['theta_u']['mu_u'],
          p['theta_u']['sigma_u'], p['theta_u']['tau_u']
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
    bin_edges = get_FTPD_bins()  # e.g., np.arange(0, 360 + 0.5, 0.5)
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

                # expected structure: barrier + theta_u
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
                arr = training_data.FTPs_list[i]  # raw FPTs for entry i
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
    colors = {"sizer": "steelblue", "adder": "tab:purple"}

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
                    return s.replace("−", "-").strip()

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
    title = f"{mech_upper} — W1: {mode_label}"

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
