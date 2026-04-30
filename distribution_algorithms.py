"""
distribution_algorithms.py
Computation, fitting, training, analysis, export, and validation functions
for parametric FPTD distribution analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import json
import warnings
warnings.filterwarnings('ignore')

from main_func import FPTDDataset
from distribution_utils import DistributionFitter, compute_summary_statistics


def create_output_directories(mechanism, base_dir):
    """Create directory structure for results"""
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

    fit_results is the dict returned by DistributionFitter.fit_all_distributions().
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
            # GMM params_full is a dict with means/stds/weights.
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
            # Prefer params_free + free_param_names (loc fixed via floc=0 for most)
            free_names = r.get("free_param_names", [])
            free_vals = r.get("params_free", None)

            if free_vals is not None and len(free_names) == len(free_vals):
                for name, val in zip(free_names, free_vals):
                    row[f"{dist_name}_param_{name}"] = _to_scalar(val)
            else:
                # fallback to full params tuple + full_param_names
                full_names = r.get("full_param_names", [])
                full_vals = r.get("params_full", None)
                if full_vals is not None and hasattr(full_vals, "__len__") and len(full_names) == len(full_vals):
                    for name, val in zip(full_names, full_vals):
                        row[f"{dist_name}_param_{name}"] = _to_scalar(val)

        # -------- Metrics --------
        # These metrics are computed/stored in fit_all_distributions().
        for mk in metric_keys:

            val = r.get(mk, np.nan)
            val = _to_scalar(val)
            row[f"{dist_name}_{mk}"] = val if np.isfinite(val) else np.nan


    return row


def _worker_init():
    """
    ProcessPoolExecutor initializer: redirect fd 2 to /dev/null in each worker.
    This silences low-level OS messages (e.g. macOS MallocStackLogging) that
    are written directly to the file descriptor and cannot be caught via sys.stderr.
    """
    import os
    devnull = open(os.devnull, 'w')
    os.dup2(devnull.fileno(), 2)


def _fit_one_sample(args):
    """
    Module-level worker for parallel distribution fitting.
    Must be at module level (not nested) to be picklable by multiprocessing.

    Args:
        args: (i, FPTs, theta_dict, onlyGenGamma)

    Returns:
        (i, results, summary_stats, csv_row)  or  None on failure.
    """
    i, FPTs, theta_dict, onlyGenGamma = args
    try:
        fitter = DistributionFitter(onlyGenGamma=onlyGenGamma)
        results = fitter.fit_all_distributions(FPTs, include_gmm=False)
        if not results:
            return None
        summary_stats = compute_summary_statistics(FPTs)
        csv_row = flatten_sample_to_csv_row(i, theta_dict, results)
        return (i, results, summary_stats, csv_row)
    except Exception as e:
        return None


def analyze_mechanism(mechanism, n_samples=100, max_plots=10, onlyGenGamma=False,
                      analysisFolderName='distribution_analysis_results', n_workers=None):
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
    dirs = create_output_directories(mechanism, analysisFolderName)

    # Load training data
    print(f"Loading {mechanism} training data...")
    try:
        training_data = FPTDDataset(mechanism, 'train', analysisFolderName)
        print(f"✓ Loaded dataset with {len(training_data)} samples")
        print(f"  Each sample contains {training_data.FTPs_list[0].shape[0]} FPTs")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        print(f"  Note: Dataset will be generated on first run (may take time)")
        return None

    # Limit number of samples to analyze
    n_samples = min(n_samples, len(training_data))
    import multiprocessing, os as _os
    if n_workers is None:
        n_workers = _os.cpu_count() or 1
    print(f"\nAnalyzing {n_samples} samples using {n_workers} workers...")

    # Build work items (filter invalid FPTs upfront)
    work_items = []
    for i in range(n_samples):
        FPTs = training_data.FTPs_list[i]
        if FPTs is None or len(FPTs) == 0:
            continue
        theta_dict = extract_theta_from_params_list(training_data, i)
        work_items.append((i, FPTs, theta_dict, onlyGenGamma))

    # ---- Parallel fitting ----
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from tqdm import tqdm

    raw_results = {}   # i -> (results, summary_stats, csv_row)
    with ProcessPoolExecutor(max_workers=n_workers,
                             initializer=_worker_init) as executor:
        futures = {executor.submit(_fit_one_sample, item): item[0]
                   for item in work_items}
        for future in tqdm(as_completed(futures), total=len(futures),
                           desc="Fitting distributions"):
            idx = futures[future]
            outcome = future.result()   # returns None on internal failure
            if outcome is not None:
                raw_results[idx] = outcome[1:]  # (results, summary_stats, csv_row)

    # ---- Sequential plotting + result collection (matplotlib not fork-safe) ----
    all_results = []
    csv_rows = []
    fitter = DistributionFitter(onlyGenGamma=onlyGenGamma)
    for i in sorted(raw_results.keys()):
        results, summary_stats, csv_row = raw_results[i]
        all_results.append({'sample_idx': i, 'results': results,
                            'summary_stats': summary_stats})
        csv_rows.append(csv_row)
        if i < max_plots:
            FPTs = training_data.FTPs_list[i]
            plot_path = os.path.join(dirs['plots'], f'sample_{i}_fit.png')
            fitter.plot_fit_comparison(FPTs, results, save_path=plot_path,
                                       show_title=True)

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
    # mu = log s + psi(a)/c ; sigma^2 = psi1(a)/c^2 ; p = 1/sqrt(c)   (loc=0)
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
    # Multi-run
    n_runs: int = 5,
    # Trimmed NLL loss
    ll_percentile: float = 15,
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

    Repeats training n_runs times with different random initialisations (the
    train/val split is fixed across runs so comparisons are fair) and saves
    only the run that achieved the best Phase 2 val NLL (or Phase 1 val MSE
    when phase2_epochs == 0).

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

    # Master seed — fixes the train/val split; each run gets seed + run_idx
    master_seed = int.from_bytes(os.urandom(4), "little")
    out_dir = dirs["mechanism"]
    os.makedirs(out_dir, exist_ok=True)

    in_csv = os.path.join(out_dir, in_name)
    if not os.path.exists(in_csv):
        raise FileNotFoundError(f"Missing input CSV: {in_csv}")

    if pkl_name is None:
        pkl_name = os.path.join(dirs['base'], f"{mechanism}_trainData.pkl")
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

    # ------------------------ Train/Val split (fixed across all runs) ------------------------
    idx_all = np.arange(X.shape[0])
    idx_tr, idx_va = train_test_split(idx_all, test_size=val_frac, random_state=master_seed, shuffle=True)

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

    # ------------------------ Model factory ------------------------
    # Each head is a single hidden layer (trunk_out -> head_hidden -> 1).
    # Capacity is concentrated in the shared trunk where cross-feature
    # interactions are learned; the heads are lightweight projections.
    head_hidden = 32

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
                    nn.Linear(head_hidden, 1),
                )

            self.head_a = head()
            self.head_c = head()
            self.head_s = head()

        def forward(self, x):
            z = self.trunk(x)
            return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)

    train_loader = DataLoader(
        TensorDataset(Xtr_t, Ytr_t),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(Xva_t, Yva_t),
        batch_size=batch_size, shuffle=False, drop_last=False,
    )
    loss_fn = nn.MSELoss()

    # ======================== Multi-run loop ========================
    global_best_score = float("inf")   # lower is better (val NLL or val MSE)
    global_best_state = None
    global_best_run_info = {}

    for run in range(1, n_runs + 1):
        run_seed = (master_seed + run) & 0xFFFFFFFF
        torch.manual_seed(run_seed)
        np.random.seed(run_seed & 0x7FFFFFFF)

        print(f"\n--- Run {run}/{n_runs} (seed={run_seed}) ---")

        # ---- Phase 1: MSE warm-start ----
        model = MLP3HeadDeep(
            in_dim=X.shape[1], hidden=hidden_sizes,
            head_hidden=head_hidden, dropout=dropout, out_dim=3,
        ).float().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        p1_best_val = float("inf")
        p1_best_state = None
        p1_best_epoch = -1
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

            if val_loss < p1_best_val - 1e-6:
                p1_best_val = val_loss
                p1_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                p1_best_epoch = epoch
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if p1_best_state is not None:
            model.load_state_dict(p1_best_state)

        print(
            f"Phase 1 complete (best_epoch={p1_best_epoch}, best_val_mse={p1_best_val:.6g}). "
            f"Starting Phase 2 (NLL loss)..."
        )

        # ---- Phase 2: NLL fine-tuning ----
        p2_best_epoch = None
        p2_best_val_loss = None
        run_score = p1_best_val  # fallback if phase2_epochs == 0

        if phase2_epochs > 0:
            print(f"Phase 2 (W1 loss): starting {phase2_epochs} epochs with lr={phase2_lr} (cosine annealing to 0)")

            # Freeze BatchNorm layers: keep running stats from Phase 1 fixed
            # throughout Phase 2 to avoid instability from train/eval switching.
            for m in model.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()
                    m.weight.requires_grad_(False)
                    m.bias.requires_grad_(False)

            y_mean_t = torch.tensor(y_scaler.mean_, dtype=torch.float32).to(device)
            y_scale_t = torch.tensor(y_scaler.scale_, dtype=torch.float32).to(device)

            opt2 = torch.optim.Adam(model.parameters(), lr=phase2_lr, weight_decay=weight_decay)
            scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=phase2_epochs, eta_min=0)
            p2_best_w1 = float("inf")
            p2_best_state = None
            p2_wait = 0

            rng = np.random.default_rng(run_seed)

            for epoch2 in range(1, phase2_epochs + 1):
                model.train()
                epoch_order = rng.permutation(len(idx_tr))
                batch_start = 0
                tr_w1_sum = 0.0
                tr_w1_n = 0
                while batch_start < len(epoch_order):
                    batch_idx = epoch_order[batch_start: batch_start + batch_size]
                    batch_start += batch_size

                    xb_np = Xtr[batch_idx]
                    xb = torch.tensor(xb_np, dtype=torch.float32).to(device)

                    opt2.zero_grad()
                    yhat_scaled = model(xb)
                    yhat = yhat_scaled * y_scale_t + y_mean_t
                    a_p = torch.exp(yhat[:, 0]).clamp(min=1e-6)
                    c_p = torch.exp(yhat[:, 1]).clamp(min=1e-6)
                    s_p = torch.exp(yhat[:, 2]).clamp(min=1e-6)

                    # Per-group W1: reparameterized GenGamma samples vs FPT samples
                    group_w1 = []
                    for local_j, global_j in enumerate(idx_tr[batch_idx]):
                        arr = fpts_list[global_j]
                        if len(arr) == 0:
                            continue
                        n_sub = min(n_fpt_per_entry, len(arr))
                        chosen = rng.choice(len(arr), size=n_sub, replace=False)
                        # True: sorted FPT subsample (no gradient)
                        true_sorted = torch.tensor(
                            np.sort(arr[chosen]), dtype=torch.float32, device=device
                        )
                        # Predicted: reparameterized GenGamma samples
                        # GenGamma(a,c,scale) = scale * Gamma(a,1)^(1/c)
                        a_j = a_p[local_j]
                        c_j = c_p[local_j]
                        s_j = s_p[local_j]
                        g = torch.distributions.Gamma(
                            a_j, torch.ones(1, device=device)
                        ).rsample((n_sub,)).squeeze(-1)
                        pred_sorted = torch.sort(
                            s_j * g.clamp(min=1e-12) ** (1.0 / c_j)
                        ).values
                        group_w1.append((true_sorted - pred_sorted).abs().mean())

                    if not group_w1:
                        continue

                    # Rank groups by W1; drop top ll_percentile% groups
                    if ll_percentile > 0:
                        n_groups = len(group_w1)
                        k_groups = max(1, int(round((1.0 - ll_percentile / 100.0) * n_groups)))
                        group_scores = torch.stack([w.detach() for w in group_w1])
                        kept_idx = torch.argsort(group_scores)[:k_groups].tolist()
                    else:
                        kept_idx = list(range(len(group_w1)))

                    w1_loss = torch.stack([group_w1[i] for i in kept_idx]).mean()
                    tr_w1_sum += float(w1_loss.item()) * len(kept_idx)
                    tr_w1_n += len(kept_idx)
                    w1_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt2.step()

                # Validation W1: same reparameterized estimator, group-trimmed
                model.eval()
                va_w1_groups = []
                with torch.no_grad():
                    for local_j, global_j in enumerate(idx_va):
                        arr = fpts_list[global_j]
                        if len(arr) == 0:
                            continue
                        n_sub = min(n_fpt_per_entry, len(arr))
                        chosen = rng.choice(len(arr), size=n_sub, replace=False)
                        true_sorted = torch.tensor(
                            np.sort(arr[chosen]), dtype=torch.float32, device=device
                        )
                        xv = torch.tensor(
                            Xva[local_j: local_j + 1], dtype=torch.float32, device=device
                        )
                        yhat_scaled_v = model(xv)
                        yhat_v = yhat_scaled_v * y_scale_t + y_mean_t
                        a_v = torch.exp(yhat_v[0, 0]).clamp(min=1e-6)
                        c_v = torch.exp(yhat_v[0, 1]).clamp(min=1e-6)
                        s_v = torch.exp(yhat_v[0, 2]).clamp(min=1e-6)
                        g = torch.distributions.Gamma(
                            a_v, torch.ones(1, device=device)
                        ).rsample((n_sub,)).squeeze(-1)
                        pred_sorted = torch.sort(
                            s_v * g.clamp(min=1e-12) ** (1.0 / c_v)
                        ).values
                        va_w1_groups.append((true_sorted - pred_sorted).abs().mean())

                if va_w1_groups:
                    if ll_percentile > 0:
                        n_groups = len(va_w1_groups)
                        k_groups = max(1, int(round((1.0 - ll_percentile / 100.0) * n_groups)))
                        group_scores = torch.stack(va_w1_groups)
                        kept_idx = torch.argsort(group_scores)[:k_groups].tolist()
                    else:
                        kept_idx = list(range(len(va_w1_groups)))
                    val_w1 = torch.stack([va_w1_groups[i] for i in kept_idx]).mean().item()
                else:
                    val_w1 = 0.0

                train_w1 = tr_w1_sum / max(1, tr_w1_n)
                scheduler2.step()

                if val_w1 < p2_best_w1 - 1e-8:
                    p2_best_w1 = val_w1
                    p2_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    p2_best_epoch = epoch2
                    p2_best_val_loss = p2_best_w1
                    p2_wait = 0
                else:
                    p2_wait += 1
                    if p2_wait >= phase2_patience:
                        break

                current_lr = opt2.param_groups[0]['lr']
                print(
                    f"\rPhase 2 epoch {epoch2}/{phase2_epochs}: "
                    f"train_w1={train_w1:.6g}, val_w1={val_w1:.6g}, "
                    f"best_val_w1={p2_best_w1:.6g}, lr={current_lr:.3e}, "
                    f"patience={p2_wait}/{phase2_patience}",
                    end='', flush=True
                )

            if p2_best_state is not None:
                model.load_state_dict(p2_best_state)

            print(f"\nPhase 2 complete (best_epoch={p2_best_epoch}, best_val_w1={p2_best_val_loss:.6g}).")
            run_score = p2_best_w1  # use W1 as the cross-run comparison criterion

        # ---- Update global best ----
        if run_score < global_best_score:
            global_best_score = run_score
            global_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            global_best_run_info = {
                "run": run,
                "run_seed": run_seed,
                "p1_best_epoch": p1_best_epoch,
                "p1_best_val_mse": p1_best_val,
                "p2_best_epoch": p2_best_epoch,
                "p2_best_val_w1": p2_best_val_loss,
            }
            print(f"  ✓ New best run (score={run_score:.6g})")
        else:
            print(f"  ✗ Not better than best so far (score={run_score:.6g} vs best={global_best_score:.6g})")

    # ======================== Load global best and save ========================
    print(
        f"\n{'='*60}\n"
        f"Best run: {global_best_run_info['run']}/{n_runs}  "
        f"(score={global_best_score:.6g})\n"
        f"{'='*60}"
    )

    model = MLP3HeadDeep(
        in_dim=X.shape[1], hidden=hidden_sizes,
        head_hidden=head_hidden, dropout=dropout, out_dim=3,
    ).float().to(device)
    model.load_state_dict(global_best_state)
    model.eval()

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

    best_epoch = global_best_run_info.get("p1_best_epoch", -1)
    best_val = global_best_run_info.get("p1_best_val_mse", float("nan"))
    phase2_best_epoch = global_best_run_info.get("p2_best_epoch")
    phase2_best_val_loss = global_best_run_info.get("p2_best_val_w1")

    return {
        "mechanism": mechanism,
        "model_path": model_path,
        "scalers_path": scaler_path,
        "val_predictions_path": val_pred_path,
        "train_predictions_path": train_pred_path,
        "n_runs": n_runs,
        "best_run": global_best_run_info.get("run"),
        "best_run_seed": global_best_run_info.get("run_seed"),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "phase2_best_epoch": int(phase2_best_epoch) if phase2_best_epoch is not None else None,
        "phase2_best_val_loss": float(phase2_best_val_loss) if phase2_best_val_loss is not None else None,
    }
