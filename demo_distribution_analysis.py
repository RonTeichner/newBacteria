#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo: Distribution Analysis with Synthetic FPTD Data

This demo shows the distribution analysis workflow without requiring
the full training dataset (which takes 2-4 hours to generate).

It creates synthetic FPT data that mimics the characteristics of
real cell division data and demonstrates:
1. Fitting all candidate distributions
2. Generating comparison plots
3. Creating ranking tables
4. Generating summary reports
"""

import numpy as np
from scipy import stats
import os
import pickle
from distribution_utils import DistributionFitter, compute_summary_statistics
import matplotlib.pyplot as plt

# Use non-interactive backend
import matplotlib
matplotlib.use('Agg')

print("="*70)
print("DISTRIBUTION ANALYSIS DEMO - SYNTHETIC FPTD DATA")
print("="*70)
print("\nThis demo simulates the full analysis workflow using synthetic data")
print("that mimics real cell division first passage times.\n")

# Create output directory
output_dir = 'demo_distribution_analysis'
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, 'sample_plots'), exist_ok=True)

print(f"Output directory: {output_dir}/\n")

# Generate synthetic FPTD samples
print("Step 1: Generating synthetic FPTD samples...")
print("-" * 70)

np.random.seed(42)
n_samples = 10  # Analyze 10 synthetic samples
n_fpts_per_sample = 10000  # 10k FPTs per sample (real data has 100k)

# Simulate realistic parameter ranges for sizer mechanism
# Based on the parameter ranges in main_func.py:
# mu_u in [0.1, 2.5], sigma_u in [0.01, 0.25], tau_u in [1, 450]

synthetic_samples = []

for i in range(n_samples):
    # Sample parameters from realistic ranges
    mu_param = np.random.uniform(0.5, 1.5)  # Mean threshold parameter
    sigma_param = np.random.uniform(0.05, 0.2)  # Noise parameter
    
    # Generate FPTs from Inverse Gaussian (theoretically motivated)
    # FPT mean ≈ 20-50 minutes is realistic for bacterial division
    mean_fpt = np.random.uniform(25, 40)
    lambda_param = mean_fpt**2 / (sigma_param**2 * 10)
    
    # Generate FPTs
    FPTs = stats.invgauss.rvs(mu=mean_fpt/lambda_param, scale=lambda_param, 
                               size=n_fpts_per_sample)
    
    synthetic_samples.append({
        'sample_idx': i,
        'FPTs': FPTs,
        'true_dist': 'invgauss',
        'true_params': {'mean': mean_fpt, 'lambda': lambda_param}
    })
    
    print(f"  Sample {i}: mean={mean_fpt:.2f} min, "
          f"std={FPTs.std():.2f} min, n={len(FPTs)}")

print(f"\n✓ Generated {n_samples} synthetic FPTD samples\n")

# Analyze each sample
print("Step 2: Fitting distributions to each sample...")
print("-" * 70)

fitter = DistributionFitter()
all_results = []

for sample in synthetic_samples:
    i = sample['sample_idx']
    FPTs = sample['FPTs']
    
    # Fit all distributions
    results = fitter.fit_all_distributions(FPTs, include_gmm=True)
    
    # Store results
    all_results.append({
        'sample_idx': i,
        'results': results,
        'summary_stats': compute_summary_statistics(FPTs)
    })
    
    # Get ranking for this sample
    ranking = fitter.rank_distributions(results)
    best_dist = ranking.iloc[0]['distribution']
    
    print(f"  Sample {i}: Best fit = {best_dist} "
          f"(AIC={ranking.iloc[0]['aic']:.0f})")
    
    # Generate plot for first 5 samples
    if i < 5:
        plot_path = os.path.join(output_dir, 'sample_plots', f'sample_{i}_fit.png')
        fitter.plot_fit_comparison(FPTs, results, save_path=plot_path, show_title=True)

print(f"\n✓ Fitted distributions to all {n_samples} samples")
print(f"✓ Generated plots for first 5 samples in {output_dir}/sample_plots/\n")

# Compute aggregate statistics
print("Step 3: Computing aggregate statistics...")
print("-" * 70)

# Collect metrics across all samples
dist_names = ['gamma', 'lognorm', 'invgauss', 'weibull_min', 'skewnorm', 'gaussian_mixture_2']

aggregate = {dist: {
    'aic': [],
    'bic': [],
    'w1_distance': [],
    'ks_statistic': [],
    'n_params': None,
    'times_ranked_1st': 0
} for dist in dist_names}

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
            aggregate[dist]['n_params'] = r['n_params']
    
    # Count times ranked #1
    best_aic = min(sample_results[d]['aic'] for d in sample_results if not np.isnan(sample_results[d]['aic']))
    for dist in sample_results:
        if sample_results[dist]['aic'] == best_aic:
            aggregate[dist]['times_ranked_1st'] += 1
            break

# Compute means
import pandas as pd

ranking_data = []
for dist in dist_names:
    if len(aggregate[dist]['aic']) > 0:
        ranking_data.append({
            'distribution': dist,
            'n_params': aggregate[dist]['n_params'],
            'mean_aic': np.mean(aggregate[dist]['aic']),
            'mean_bic': np.mean(aggregate[dist]['bic']),
            'mean_w1': np.mean([x for x in aggregate[dist]['w1_distance'] if not np.isnan(x)]) if aggregate[dist]['w1_distance'] else np.nan,
            'mean_ks': np.mean([x for x in aggregate[dist]['ks_statistic'] if not np.isnan(x)]) if aggregate[dist]['ks_statistic'] else np.nan,
            'times_ranked_1st': aggregate[dist]['times_ranked_1st']
        })

ranking_df = pd.DataFrame(ranking_data)
ranking_df = ranking_df.sort_values('mean_aic')

print("✓ Computed aggregate statistics\n")

# Display ranking table
print("Step 4: Distribution Ranking")
print("="*70)
print("\nAGGREGATE RANKING (10 synthetic samples):\n")
print(ranking_df.to_string(index=False))
print()

# Save ranking table
csv_file = os.path.join(output_dir, 'aggregate_ranking.csv')
ranking_df.to_csv(csv_file, index=False)
print(f"✓ Saved ranking table to: {csv_file}")

# Save detailed results
results_file = os.path.join(output_dir, 'detailed_results.pkl')
with open(results_file, 'wb') as f:
    pickle.dump({'all_results': all_results, 'aggregate': aggregate}, f)
print(f"✓ Saved detailed results to: {results_file}\n")

# Generate summary report
print("Step 5: Summary Report")
print("="*70)

best_dist = ranking_df.iloc[0]['distribution']
best_aic = ranking_df.iloc[0]['mean_aic']
best_w1 = ranking_df.iloc[0]['mean_w1']
times_first = ranking_df.iloc[0]['times_ranked_1st']

print(f"\nRECOMMENDATION: {best_dist.upper()}")
print(f"  - Ranked #1 in {times_first}/{n_samples} samples ({100*times_first/n_samples:.1f}%)")
print(f"  - Mean AIC: {best_aic:.0f}")
print(f"  - Mean W1 distance: {best_w1:.2f} min")
print(f"  - Number of parameters: {ranking_df.iloc[0]['n_params']}")

if best_dist == 'invgauss':
    print("\n✓ THEORETICAL EXPECTATION CONFIRMED!")
    print("  Inverse Gaussian is theoretically motivated for first passage times.")
    print("  This distribution correctly identified as best fit for synthetic data")
    print("  that was generated from Inverse Gaussian distributions.")

print("\n" + "="*70)
print("DEMO COMPLETE")
print("="*70)
print(f"\nResults saved to: {output_dir}/")
print("\nTo run the full analysis on real data:")
print("  python analyze_distributions.py --mechanism sizer --n_samples 100")
print("\nNote: First run will generate training data (2-4 hours)")
print("      Subsequent runs use cached data and complete in 10-30 minutes")
print()
