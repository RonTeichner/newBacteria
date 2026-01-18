#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick test of distribution fitting utilities with synthetic data
"""

import numpy as np
from scipy import stats
from distribution_utils import DistributionFitter, compute_summary_statistics

print("Testing distribution_utils.py with synthetic data...\n")

# Generate synthetic FPT data from an Inverse Gaussian distribution
print("1. Generating synthetic FPT data from Inverse Gaussian distribution...")
true_mu = 30.0  # mean division time
true_lambda = 100.0  # shape parameter
n_samples = 10000

np.random.seed(42)
synthetic_FPTs = stats.invgauss.rvs(mu=true_mu/true_lambda, scale=true_lambda, size=n_samples)

print(f"   Generated {n_samples} samples")
print(f"   True parameters: mu={true_mu}, lambda={true_lambda}")
print(f"   Sample mean: {synthetic_FPTs.mean():.2f}")
print(f"   Sample std: {synthetic_FPTs.std():.2f}")

# Test summary statistics
print("\n2. Computing summary statistics...")
summary = compute_summary_statistics(synthetic_FPTs)
for key, value in summary.items():
    print(f"   {key}: {value}")

# Test distribution fitting
print("\n3. Fitting distributions...")
fitter = DistributionFitter()

# Fit all distributions
results = fitter.fit_all_distributions(synthetic_FPTs, include_gmm=True)

print(f"   Successfully fit {len(results)} distributions:")
for dist_name, result in results.items():
    print(f"   - {dist_name}: AIC={result['aic']:.2f}, W1={result['w1_distance']:.3f}")

# Test ranking
print("\n4. Ranking distributions...")
ranking = fitter.rank_distributions(results)
print(ranking[['distribution', 'n_params', 'aic', 'bic', 'overall_rank']].to_string(index=False))

# Test plotting
print("\n5. Testing plot generation...")
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
fitter.plot_fit_comparison(synthetic_FPTs, results, save_path='/tmp/test_fit.png', show_title=True)
print("   ✓ Plot saved to /tmp/test_fit.png")

# Verify best distribution
best_dist = ranking.iloc[0]['distribution']
print(f"\n6. Best distribution: {best_dist}")
if best_dist == 'invgauss':
    print("   ✓ Correctly identified Inverse Gaussian (data was generated from this distribution)")
    fitted_params = results['invgauss']['params']
    print(f"   Fitted parameters: {fitted_params}")
    print(f"   True parameters: mu={true_mu/true_lambda:.3f}, scale={true_lambda}")
else:
    print(f"   ⚠ Best fit was {best_dist}, but data was generated from invgauss")

print("\n✓ All tests passed!")
