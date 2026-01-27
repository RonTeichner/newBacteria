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


def analyze_mechanism(mechanism, n_samples=100, max_plots=10):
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
    fitter = DistributionFitter()
    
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
            results = fitter.fit_all_distributions(FPTs, include_gmm=True)
            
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
    print(f"- Mean W1 distance: {best_w1:.2f} min")
    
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
            f.write(f"  Mean W1 distance: {row['mean_w1']:.3f} ± {row['std_w1']:.3f} min\n")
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
        
        f.write(f"Mean of means: {avg_stats['mean']:.2f} min\n")
        f.write(f"Mean of std devs: {avg_stats['std']:.2f} min\n")
        f.write(f"Mean of medians: {avg_stats['median']:.2f} min\n")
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
    
    ax1.set_xlabel('Wasserstein-1 Distance (minutes)', fontsize=12)
    ax1.set_xlim([0, 1])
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
    
    ax2.set_xlabel('Wasserstein-1 Distance (minutes)', fontsize=12)
    ax2.set_xlim([0, 1])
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


def plot_fpt_distribution_comparison():
    """
    Create a memory-efficient visualization comparing the overall distribution of 
    First Passage Time (FPT) values between sizer and adder mechanisms using 
    pre-computed histograms.
    
    This function uses a histogram-based aggregation approach:
    - Loads training data for both sizer and adder mechanisms
    - Accesses pre-computed histograms from training_data.hist_list
    - Computes average histogram across all samples for each mechanism
    - Creates a figure with 2 side-by-side subplots:
        * Left: PDF showing averaged probability density
        * Right: CDF computed from averaged histogram
    - Computes and displays summary statistics (mean, median, std, CV)
    - Saves the figure to distribution_analysis_results/fpt_distribution_comparison.png
    
    This approach is memory-efficient because we only aggregate 720-dimensional 
    histograms, not millions of individual FPT values.
    
    Returns:
        None (saves figure to disk)
    """
    print("\n" + "="*70)
    print("GENERATING FPT DISTRIBUTION COMPARISON: SIZER VS ADDER")
    print("="*70 + "\n")
    
    # Create base directory if it doesn't exist
    base_dir = 'distribution_analysis_results'
    os.makedirs(base_dir, exist_ok=True)
    
    # Get bin information
    bin_edges = get_FTPD_bins()  # Returns np.arange(0, 360 + 0.5, 0.5)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2  # Shape: (720,)
    bin_width = 0.5  # minutes
    
    # Storage for histogram data
    hist_data = {}
    
    # Load data for both mechanisms
    for mechanism in ['sizer', 'adder']:
        print(f"Loading {mechanism} training data...")
        try:
            training_data = FPTDDataset(mechanism, 'train')
            n_samples = len(training_data)
            print(f"✓ Loaded {n_samples} samples for {mechanism}")
            
            # Validate hist_list exists and is non-empty
            if not hasattr(training_data, 'hist_list') or len(training_data.hist_list) == 0:
                print(f"✗ No histogram data found for {mechanism}")
                print(f"  Skipping {mechanism} mechanism")
                continue
            
            # Convert all histograms to numpy arrays and compute average
            print(f"Computing aggregated histograms...")
            all_hists = []
            for hist in training_data.hist_list:
                # Convert to numpy if needed
                if hasattr(hist, 'numpy'):
                    hist_np = hist.numpy()
                else:
                    hist_np = np.asarray(hist)
                all_hists.append(hist_np)
            
            # Compute average histogram
            all_hists = np.array(all_hists)
            avg_hist = np.mean(all_hists, axis=0)  # Shape: (720,)
            
            # Normalize to ensure valid probability density (integral = 1)
            integral = np.sum(avg_hist * bin_width)
            if integral > 0:
                avg_hist = avg_hist / integral
            
            # Store averaged histogram
            hist_data[mechanism] = avg_hist
            
        except Exception as e:
            print(f"✗ Error loading {mechanism} data: {e}")
            print(f"  Skipping {mechanism} mechanism")
            continue
    
    # Check if we have data for both mechanisms
    if len(hist_data) < 2:
        print("\n✗ Could not load data for both mechanisms. Skipping comparison plot.")
        return None
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Define colors for sizer and adder (accessible colors)
    colors = {'sizer': 'steelblue', 'adder': 'darkorange'}
    
    # Process each mechanism
    stats_text = {}
    for mechanism in ['sizer', 'adder']:
        avg_hist = hist_data[mechanism]
        color = colors[mechanism]
        
        # Compute summary statistics from averaged histogram
        mean_val = np.sum(bin_centers * avg_hist * bin_width)
        
        # Compute CDF for median calculation
        cdf = np.cumsum(avg_hist * bin_width)
        
        # Find median (bin center where CDF ≈ 0.5)
        median_idx = np.argmin(np.abs(cdf - 0.5))
        median_val = bin_centers[median_idx]
        
        # Compute standard deviation
        std_val = np.sqrt(np.sum((bin_centers**2) * avg_hist * bin_width) - mean_val**2)
        
        # Compute coefficient of variation
        cv_val = std_val / mean_val if mean_val != 0 else 0
        
        # Store stats for annotation
        stats_text[mechanism] = f"{mechanism.capitalize()}: μ={mean_val:.1f}, med={median_val:.1f}, σ={std_val:.1f}, CV={cv_val:.2f}"
        
        # Left subplot: PDF
        ax1.plot(bin_centers, avg_hist, label=mechanism.capitalize(), 
                color=color, linewidth=2)
        
        # Right subplot: CDF
        ax2.plot(bin_centers, cdf, label=mechanism.capitalize(), 
                color=color, linewidth=2)
    
    # Configure left subplot (PDF)
    ax1.set_xlabel('First Passage Time (minutes)', fontsize=12)
    ax1.set_ylabel('Probability Density (1/min)', fontsize=12)
    ax1.set_title('PDF', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Add summary statistics as text on left subplot (lower left to avoid legend)
    text_y_pos = 0.35
    for mechanism in ['sizer', 'adder']:
        ax1.text(0.02, text_y_pos, stats_text[mechanism], 
                transform=ax1.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor=colors[mechanism], alpha=0.2))
        text_y_pos -= 0.12
    
    # Configure right subplot (CDF)
    ax2.set_xlabel('First Passage Time (minutes)', fontsize=12)
    ax2.set_ylabel('Cumulative Probability', fontsize=12)
    ax2.set_title('CDF', fontsize=13, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.02])
    
    # Overall title
    fig.suptitle('FPT Distribution Comparison: Sizer vs Adder', 
                fontsize=15, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(base_dir, 'fpt_distribution_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved figure to: {output_path}")
    print("="*70 + "\n")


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
    parser.add_argument('--n_samples', type=int, default=10,
                       help='Number of samples to analyze (default: 100)')
    parser.add_argument('--max_plots', type=int, default=10,
                       help='Maximum number of individual plots to generate (default: 10)')
    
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
        if os.path.exists(all_csv_file):
            print(f'{all_csv_file} already exists')
            results[mechanism] = None
        else:
            result = analyze_mechanism(mechanism, args.n_samples, args.max_plots)
            if result is not None:
                results[mechanism] = result
        
        # Generate W1 distance comparison plot (whether results were just generated or already exist)
        plot_w1_distance_comparison(mechanism, dirs)
    
    # Generate FPT distribution comparison plot if both mechanisms are being analyzed
    if len(mechanisms) == 2:
        plot_fpt_distribution_comparison()
    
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
