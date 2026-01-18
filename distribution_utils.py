#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Distribution Fitting Utilities for FPTD Analysis

This module provides tools to fit parametric distributions to First Passage Time Distributions (FPTDs)
and compare them using various statistical metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import wasserstein_distance
import warnings
warnings.filterwarnings('ignore')


class DistributionFitter:
    """
    Fit and compare multiple parametric distributions to FPTDs
    
    Supported distributions:
    - Gamma
    - Log-Normal
    - Inverse Gaussian (Wald)
    - Weibull
    - Skew-Normal
    - Gaussian Mixture (2 components)
    """
    
    def __init__(self):
        # Define distributions to test
        self.distributions = {
            'gamma': {
                'scipy': stats.gamma,
                'n_params': 2,
                'param_names': ['shape', 'scale'],
                'bounds': None
            },
            'lognorm': {
                'scipy': stats.lognorm,
                'n_params': 2,
                'param_names': ['sigma', 'scale'],
                'bounds': None
            },
            'invgauss': {
                'scipy': stats.invgauss,
                'n_params': 2,
                'param_names': ['mu', 'scale'],
                'bounds': None
            },
            'weibull_min': {
                'scipy': stats.weibull_min,
                'n_params': 2,
                'param_names': ['shape', 'scale'],
                'bounds': None
            },
            'skewnorm': {
                'scipy': stats.skewnorm,
                'n_params': 3,
                'param_names': ['skewness', 'loc', 'scale'],
                'bounds': None
            }
        }
    
    def fit_distribution(self, FPTs, dist_name):
        """
        Fit a single distribution using Maximum Likelihood Estimation (MLE)
        
        Args:
            FPTs: numpy array of shape (N,) or (N,1) with raw first passage times
            dist_name: name of distribution from self.distributions
        
        Returns:
            params: fitted parameters (tuple)
            nll: negative log-likelihood (float)
        """
        # Flatten and clean data
        FPTs_flat = FPTs.flatten()
        FPTs_flat = FPTs_flat[FPTs_flat > 0]  # Remove invalid values
        
        if len(FPTs_flat) < 10:
            return None, np.inf
        
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info['scipy']
        
        try:
            # Fit using MLE (scipy's fit method)
            # floc=0 fixes location parameter at 0 (ensures positive support)
            params = scipy_dist.fit(FPTs_flat, floc=0)
            
            # Compute negative log-likelihood
            log_pdf = scipy_dist.logpdf(FPTs_flat, *params)
            
            # Check for invalid values
            if not np.all(np.isfinite(log_pdf)):
                return None, np.inf
            
            nll = -log_pdf.sum()
            
            # Check if fit is valid
            if not np.isfinite(nll):
                return None, np.inf
                
            return params, nll
            
        except Exception as e:
            print(f"  Warning: Failed to fit {dist_name}: {e}")
            return None, np.inf
    
    def fit_gaussian_mixture(self, FPTs, n_components=2):
        """
        Fit Gaussian Mixture Model
        
        Args:
            FPTs: numpy array with raw first passage times
            n_components: number of Gaussian components
        
        Returns:
            params: dict with 'means', 'stds', 'weights'
            nll: negative log-likelihood
        """
        try:
            from sklearn.mixture import GaussianMixture
        except ImportError:
            print("  Warning: sklearn not available, skipping Gaussian Mixture")
            return None, np.inf
        
        FPTs_flat = FPTs.flatten().reshape(-1, 1)
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
        
        if len(FPTs_flat) < 10:
            return None, np.inf
        
        try:
            gmm = GaussianMixture(n_components=n_components, random_state=42)
            gmm.fit(FPTs_flat)
            
            # Compute negative log-likelihood
            nll = -gmm.score(FPTs_flat) * len(FPTs_flat)
            
            params = {
                'means': gmm.means_.flatten(),
                'stds': np.sqrt(gmm.covariances_.flatten()),
                'weights': gmm.weights_,
                'n_components': n_components
            }
            
            return params, nll
            
        except Exception as e:
            print(f"  Warning: Failed to fit Gaussian Mixture: {e}")
            return None, np.inf
    
    def compute_wasserstein_distance(self, FPTs, params, dist_name):
        """
        Compute Wasserstein-1 (Earth Mover's) distance between empirical and fitted distribution
        
        Lower is better (0 = perfect match)
        """
        FPTs_flat = FPTs.flatten()
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
        
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info['scipy']
        
        try:
            # Sample from fitted distribution
            np.random.seed(42)
            samples_fitted = scipy_dist.rvs(*params, size=len(FPTs_flat))
            
            # Compute W1 distance
            w1 = wasserstein_distance(FPTs_flat, samples_fitted)
            return w1
        except:
            return np.nan
    
    def compute_ks_statistic(self, FPTs, params, dist_name):
        """
        Compute Kolmogorov-Smirnov test statistic
        
        Tests whether empirical CDF matches theoretical CDF
        Returns:
            ks_stat: KS statistic (lower is better)
            p_value: p-value (higher is better, >0.05 means no significant difference)
        """
        FPTs_flat = FPTs.flatten()
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
        
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info['scipy']
        
        try:
            ks_stat, p_value = stats.kstest(FPTs_flat, 
                                            lambda x: scipy_dist.cdf(x, *params))
            return ks_stat, p_value
        except:
            return np.nan, np.nan
    
    def compute_anderson_darling(self, FPTs, params, dist_name):
        """
        Compute Anderson-Darling test statistic (more sensitive in tails than KS)
        
        Note: Only available for certain distributions in scipy
        """
        FPTs_flat = FPTs.flatten()
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
        
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info['scipy']
        
        try:
            # Transform to standard form
            cdf_vals = scipy_dist.cdf(FPTs_flat, *params)
            
            # Anderson-Darling statistic
            n = len(FPTs_flat)
            cdf_sorted = np.sort(cdf_vals)
            i = np.arange(1, n + 1)
            ad_stat = -n - np.sum((2*i - 1) / n * (np.log(cdf_sorted) + np.log(1 - cdf_sorted[::-1])))
            
            return ad_stat
        except:
            return np.nan
    
    def fit_all_distributions(self, FPTs, include_gmm=True):
        """
        Fit all distributions to FPTs and return comparison metrics
        
        Args:
            FPTs: numpy array with raw first passage times
            include_gmm: whether to include Gaussian Mixture Model
        
        Returns:
            results: dict with fit statistics for each distribution
        """
        results = {}
        n_data = len(FPTs.flatten())
        
        # Fit standard distributions
        for dist_name in self.distributions.keys():
            params, nll = self.fit_distribution(FPTs, dist_name)
            
            if params is not None:
                w1 = self.compute_wasserstein_distance(FPTs, params, dist_name)
                ks_stat, p_value = self.compute_ks_statistic(FPTs, params, dist_name)
                ad_stat = self.compute_anderson_darling(FPTs, params, dist_name)
                
                n_params = self.distributions[dist_name]['n_params']
                
                results[dist_name] = {
                    'params': params,
                    'param_names': self.distributions[dist_name]['param_names'],
                    'nll': nll,
                    'w1_distance': w1,
                    'ks_statistic': ks_stat,
                    'ks_pvalue': p_value,
                    'ad_statistic': ad_stat,
                    'aic': 2 * n_params + 2 * nll,
                    'bic': n_params * np.log(n_data) + 2 * nll,
                    'n_params': n_params
                }
        
        # Fit Gaussian mixture
        if include_gmm:
            gmm_params, gmm_nll = self.fit_gaussian_mixture(FPTs, n_components=2)
            if gmm_params is not None:
                results['gaussian_mixture_2'] = {
                    'params': gmm_params,
                    'param_names': ['means', 'stds', 'weights'],
                    'nll': gmm_nll,
                    'w1_distance': np.nan,
                    'ks_statistic': np.nan,
                    'ks_pvalue': np.nan,
                    'ad_statistic': np.nan,
                    'aic': 2 * 5 + 2 * gmm_nll,
                    'bic': 5 * np.log(n_data) + 2 * gmm_nll,
                    'n_params': 5
                }
        
        return results
    
    def plot_fit_comparison(self, FPTs, results, save_path=None, show_title=True):
        """
        Visualize fitted distributions against empirical data
        
        Creates a 2-panel plot:
        - Top: PDF comparison
        - Bottom: CDF comparison
        """
        FPTs_flat = FPTs.flatten()
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # ========== Plot 1: PDFs ==========
        ax1 = axes[0]
        
        # Empirical histogram
        counts, bins, _ = ax1.hist(FPTs_flat, bins=100, density=True, 
                                     alpha=0.4, label='Empirical', color='gray', edgecolor='black')
        
        # Compute x range for plotting
        x_min = np.percentile(FPTs_flat, 1)
        x_max = np.percentile(FPTs_flat, 99)
        x_range = np.linspace(x_min, x_max, 1000)
        
        # Plot fitted distributions
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for (dist_name, result), color in zip(results.items(), colors):
            if dist_name == 'gaussian_mixture_2':
                gmm_params = result['params']
                pdf = np.zeros_like(x_range)
                for i in range(gmm_params['n_components']):
                    pdf += gmm_params['weights'][i] * stats.norm.pdf(
                        x_range, gmm_params['means'][i], gmm_params['stds'][i]
                    )
                label = f'GMM-2 (AIC={result["aic"]:.0f})'
                ax1.plot(x_range, pdf, linewidth=2.5, label=label, color=color, alpha=0.8)
            else:
                params = result['params']
                dist_info = self.distributions[dist_name]
                pdf = dist_info['scipy'].pdf(x_range, *params)
                
                label = f'{dist_name} (W1={result["w1_distance"]:.2f}, AIC={result["aic"]:.0f})'
                ax1.plot(x_range, pdf, linewidth=2.5, label=label, color=color, alpha=0.8)
        
        ax1.set_xlabel('Division Time (min)', fontsize=12)
        ax1.set_ylabel('Probability Density', fontsize=12)
        if show_title:
            ax1.set_title('Distribution Fits - PDF Comparison', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=9, loc='best')
        ax1.grid(alpha=0.3)
        ax1.set_xlim([x_min, x_max])
        
        # ========== Plot 2: CDFs ==========
        ax2 = axes[1]
        
        # Empirical CDF
        FPTs_sorted = np.sort(FPTs_flat)
        empirical_cdf = np.arange(1, len(FPTs_sorted) + 1) / len(FPTs_sorted)
        ax2.plot(FPTs_sorted, empirical_cdf, 'k-', linewidth=2.5, 
                label='Empirical CDF', alpha=0.7)
        
        # Fitted CDFs
        for (dist_name, result), color in zip(results.items(), colors):
            if dist_name == 'gaussian_mixture_2':
                gmm_params = result['params']
                cdf = np.zeros_like(FPTs_sorted)
                for i in range(gmm_params['n_components']):
                    cdf += gmm_params['weights'][i] * stats.norm.cdf(
                        FPTs_sorted, gmm_params['means'][i], gmm_params['stds'][i]
                    )
                label = f'GMM-2'
                ax2.plot(FPTs_sorted, cdf, linewidth=2, label=label, color=color, alpha=0.7)
            else:
                params = result['params']
                dist_info = self.distributions[dist_name]
                cdf = dist_info['scipy'].cdf(FPTs_sorted, *params)
                
                label = f'{dist_name} (KS={result["ks_statistic"]:.4f}, p={result["ks_pvalue"]:.3f})'
                ax2.plot(FPTs_sorted, cdf, linewidth=2, label=label, 
                        color=color, alpha=0.7)
        
        ax2.set_xlabel('Division Time (min)', fontsize=12)
        ax2.set_ylabel('Cumulative Probability', fontsize=12)
        if show_title:
            ax2.set_title('Distribution Fits - CDF Comparison (KS Test)', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=9, loc='best')
        ax2.grid(alpha=0.3)
        ax2.set_xlim([x_min, x_max])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def rank_distributions(self, results):
        """
        Rank distributions by multiple criteria
        
        Returns pandas DataFrame sorted by overall rank
        """
        import pandas as pd
        
        ranking = []
        
        for dist_name, result in results.items():
            ranking.append({
                'distribution': dist_name,
                'n_params': result['n_params'],
                'nll': result['nll'],
                'aic': result['aic'],
                'bic': result['bic'],
                'w1_distance': result.get('w1_distance', np.nan),
                'ks_statistic': result.get('ks_statistic', np.nan),
                'ks_pvalue': result.get('ks_pvalue', np.nan),
                'ad_statistic': result.get('ad_statistic', np.nan)
            })
        
        df = pd.DataFrame(ranking)
        
        # Rank by each criterion (lower is better for all except p-value)
        df['rank_aic'] = df['aic'].rank()
        df['rank_bic'] = df['bic'].rank()
        df['rank_w1'] = df['w1_distance'].rank()
        df['rank_ks'] = df['ks_statistic'].rank()
        
        # Overall rank (average of ranks, ignoring NaN)
        rank_cols = ['rank_aic', 'rank_bic', 'rank_w1', 'rank_ks']
        df['overall_rank'] = df[rank_cols].mean(axis=1, skipna=True)
        
        return df.sort_values('overall_rank')


def compute_summary_statistics(FPTs):
    """
    Compute descriptive statistics for FPT data
    
    Returns dict with mean, std, skewness, kurtosis, etc.
    """
    FPTs_flat = FPTs.flatten()
    FPTs_flat = FPTs_flat[FPTs_flat > 0]
    
    return {
        'n_samples': len(FPTs_flat),
        'mean': np.mean(FPTs_flat),
        'std': np.std(FPTs_flat),
        'median': np.median(FPTs_flat),
        'min': np.min(FPTs_flat),
        'max': np.max(FPTs_flat),
        'q25': np.percentile(FPTs_flat, 25),
        'q75': np.percentile(FPTs_flat, 75),
        'skewness': stats.skew(FPTs_flat),
        'kurtosis': stats.kurtosis(FPTs_flat),
        'cv': np.std(FPTs_flat) / np.mean(FPTs_flat)
    }