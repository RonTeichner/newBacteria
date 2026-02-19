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
import time
warnings.filterwarnings('ignore')



import multiprocessing as mp
from scipy.optimize import minimize

def _bounded_minimize_optimizer(func, x0, args=(), disp=0):
    """
    Optimizer adapter for scipy.stats.rv_continuous.fit(optimizer=...).
    Limits function evaluations to prevent runaway optimization.  [1](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.geninvgauss.html)
    """
    res = minimize(
        func,
        x0,
        args=args,
        method="Nelder-Mead",
        options={
            "maxfev": 2500,     # cap evaluations
            "xatol": 1e-6,
            "fatol": 1e-6,
            "disp": False
        }
    )
    # rv_continuous.fit expects optimizer to return the parameter vector
    return res.x

def _fit_worker(dist, data, shape_guess, fit_kwargs, scale_guess, out_q):
    """
    Worker that runs dist.fit and returns params_full and nll.
    """
    try:
        # shapes are positional start values; scale as keyword
        params_full = dist.fit(
            data,
            *shape_guess,
            scale=scale_guess,
            optimizer=_bounded_minimize_optimizer,
            **fit_kwargs
        )
        logpdf = dist.logpdf(data, *params_full)
        if not np.all(np.isfinite(logpdf)):
            out_q.put((None, np.inf))
            return
        nll = -float(np.sum(logpdf))
        out_q.put((params_full, nll))
    except Exception:
        out_q.put((None, np.inf))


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
    
    def __init__(self, onlyGenGamma):
        # Define distributions to test
        if onlyGenGamma:
            self.distributions = {
                "gengamma": {
                    "scipy": stats.gengamma,
                    "n_free_params": 3,
                    "free_param_names": ["a", "c", "scale"],
                    "full_param_names": ["a", "c", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                }
            }
        else:
            self.distributions = {
                # ----------------
                # 2 free params: (shape(s), scale)  with loc fixed at 0
                # full tuple returned/used by SciPy: (shape(s), loc, scale)
                # ----------------
                "gamma": {
                    "scipy": stats.gamma,
                    "n_free_params": 2,
                    "free_param_names": ["shape", "scale"],
                    "full_param_names": ["shape", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
                "lognorm": {
                    "scipy": stats.lognorm,
                    "n_free_params": 2,
                    "free_param_names": ["sigma", "scale"],
                    "full_param_names": ["sigma", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
                "invgauss": {
                    "scipy": stats.invgauss,
                    "n_free_params": 2,
                    "free_param_names": ["mu", "scale"],
                    "full_param_names": ["mu", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
                "weibull_min": {
                    "scipy": stats.weibull_min,
                    "n_free_params": 2,
                    "free_param_names": ["shape", "scale"],
                    "full_param_names": ["shape", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
            
                # Added: log-logistic (Fisk)
                "fisk": {
                    "scipy": stats.fisk,
                    "n_free_params": 2,
                    "free_param_names": ["shape", "scale"],
                    "full_param_names": ["shape", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
            
                # Added: Birnbaum–Saunders (fatigue life)
                "fatiguelife": {
                    "scipy": stats.fatiguelife,
                    "n_free_params": 2,
                    "free_param_names": ["shape", "scale"],
                    "full_param_names": ["shape", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
            
                # ----------------
                # 3 free params: (two shapes, scale) with loc fixed at 0
                # full tuple: (shape1, shape2, loc, scale)
                # ----------------
                "gengamma": {
                    "scipy": stats.gengamma,
                    "n_free_params": 3,
                    "free_param_names": ["a", "c", "scale"],
                    "full_param_names": ["a", "c", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
                "burr12": {
                    "scipy": stats.burr12,
                    "n_free_params": 3,
                    "free_param_names": ["c", "d", "scale"],
                    "full_param_names": ["c", "d", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                },
                "geninvgauss": {
                    "scipy": stats.geninvgauss,
                    "n_free_params": 3,
                    "free_param_names": ["p", "b", "scale"],
                    "full_param_names": ["p", "b", "loc", "scale"],
                    "fit_kwargs": {"floc": 0},
                    "bounds": None
                }
            }


        
    # Which families get the robust pipeline
    PROBLEMATIC = {"gengamma", "burr12", "geninvgauss"}


    def _fit_with_timeout(self, scipy_dist, data, shape_guess, fit_kwargs, scale_guess, timeout_s=2.0):
        """
        Run a single dist.fit in a separate process with a hard timeout.
        Returns (params_full, nll) or (None, inf) if timeout/failure.
        """
        ctx = mp.get_context("spawn")  # safer across platforms
        q = ctx.Queue(maxsize=1)
        p = ctx.Process(
            target=_fit_worker,
            args=(scipy_dist, data, shape_guess, fit_kwargs, scale_guess, q)
        )
        p.start()
        p.join(timeout_s)
    
        if p.is_alive():
            p.terminate()
            p.join()
            return None, np.inf
    
        try:
            params_full, nll = q.get_nowait()
        except Exception:
            return None, np.inf
    
        return params_full, nll

    
    def _clean_positive_data(self, FPTs):
        x = np.asarray(FPTs).flatten()
        x = x[np.isfinite(x)]
        x = x[x > 0]
        return x

    def _nll_from_params(self, scipy_dist, data, params_full):
        """Compute negative log-likelihood for fitted full params tuple."""
        log_pdf = scipy_dist.logpdf(data, *params_full)
        if not np.all(np.isfinite(log_pdf)):
            return np.inf
        nll = -np.sum(log_pdf)
        return nll if np.isfinite(nll) else np.inf

    def _fit_quick(self, scipy_dist, data, fit_kwargs):
        """Single-shot SciPy .fit, returning (params_full, nll)."""
        try:
            params_full = scipy_dist.fit(data, **fit_kwargs)
            nll = self._nll_from_params(scipy_dist, data, params_full)
            if np.isfinite(nll):
                return params_full, nll
        except Exception:
            pass
        return None, np.inf

    def _extract_free_params(self, scipy_dist, params_full, fit_kwargs):
        """
        Convert full tuple (*shapes, loc, scale) into free tuple (*shapes, scale)
        when floc is fixed. SciPy fit returns shapes, loc, scale. [1](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_geninvgauss.html)
        """
        if params_full is None:
            return None
        if "floc" in fit_kwargs:
            n_shapes = scipy_dist.numargs
            shapes = params_full[:n_shapes]
            scale = params_full[n_shapes + 1]
            return (*shapes, scale)
        return params_full

    # ---------------------------
    # Initial guess generation
    # ---------------------------
    def _base_seed_fits(self, data):
        """
        Lightweight 'seed' fits to produce reasonable starting points.
        Uses fast 2-parameter families (with floc=0) as anchors.
        """
        seeds = {}
        # These may fail on rare samples; just ignore failures.
        try:
            seeds["gamma"] = stats.gamma.fit(data, floc=0)
        except Exception:
            seeds["gamma"] = None
        try:
            seeds["fisk"] = stats.fisk.fit(data, floc=0)
        except Exception:
            seeds["fisk"] = None
        try:
            seeds["invgauss"] = stats.invgauss.fit(data, floc=0)
        except Exception:
            seeds["invgauss"] = None
        return seeds

    def _generate_initial_guesses(self, dist_name, data, n_extra_jitter=6):
        """
        Generate a list of initial guess tuples for multi-start.
        Each tuple is (shape1, shape2, ..., scale_guess) i.e. no loc (loc is fixed to 0).
        For rv_continuous.fit, shapes are positional start values, scale is passed via keyword. [1](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_geninvgauss.html)
        """
        eps = 1e-8
        mean = float(np.mean(data))
        med = float(np.median(data))
        std = float(np.std(data))
        cv = std / max(mean, eps)
        x_max = float(np.max(data))

        seeds = self._base_seed_fits(data)

        guesses = []

        # Helper to add unique-ish guesses
        def add_guess(t):
            t = tuple(float(max(eps, v)) if i == len(t)-1 else float(v) for i, v in enumerate(t))
            guesses.append(t)

        if dist_name == "gengamma":
            # gengamma shapes: (a, c), scale
            # Use gamma as a natural seed: gengamma reduces to gamma when c=1. [3](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.exponnorm.html)
            gamma_seed = seeds.get("gamma")
            if gamma_seed is not None:
                a0, _, s0 = gamma_seed  # (a, loc, scale)
            else:
                # fallback: rough guess using CV; keep simple and stable
                a0 = max(0.3, 1.0 / max(cv**2, 1e-3))
                s0 = max(eps, mean / max(a0, eps))

            a_grid = [a0, 0.5, 1.0, 2.0, 5.0, 10.0]
            c_grid = [1.0, 0.5, 2.0, 0.2, 5.0]   # c != 0 in SciPy doc; keep positive here [4](https://jiffyclub.github.io/scipy/tutorial/stats/continuous_fisk.html)
            scale_grid = [s0, mean, med, max(eps, 0.5*mean), max(eps, 2.0*mean)]

            for a in a_grid:
                for c in c_grid:
                    for sc in scale_grid[:3]:   # limit combinatorics
                        add_guess((a, c, sc))

        elif dist_name == "burr12":
            # burr12 shapes: (c, d), scale
            # Use fisk seed: fisk is log-logistic and closely related; good tail/shape anchor. [5](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_burr12.html)[6](https://www.tensorflow.org/probability/api_docs/python/tfp/distributions/InverseGaussian)
            fisk_seed = seeds.get("fisk")
            if fisk_seed is not None:
                c0, _, s0 = fisk_seed  # (shape c, loc, scale)
            else:
                c0, s0 = 2.0, mean

            c_grid = [c0, 0.8, 1.2, 2.0, 5.0, 10.0]
            d_grid = [1.0, 0.5, 2.0, 5.0, 10.0]
            scale_grid = [s0, mean, med, max(eps, 0.5*mean), max(eps, 2.0*mean)]

            for c in c_grid:
                for d in d_grid:
                    for sc in scale_grid[:3]:
                        add_guess((c, d, sc))

        elif dist_name == "geninvgauss":
            # geninvgauss shapes: (p, b), scale
            # invgauss is a special case of geninvgauss. [7](https://docs.scipy.org/doc/scipy/reference/stats.html)[8](https://stackoverflow.com/questions/49801071/how-can-i-use-skewnorm-to-produce-a-distribution-with-the-specified-skew)
            ig_seed = seeds.get("invgauss")
            if ig_seed is not None:
                mu0, _, scale0 = ig_seed  # invgauss returns (mu, loc, scale)
            else:
                mu0, scale0 = max(eps, mean / max(std, eps)), mean

            # From SciPy doc: invgauss is a special case with p=-1/2. [7](https://docs.scipy.org/doc/scipy/reference/stats.html)
            p_grid = [-0.5, 0.0, 0.5, -1.0, 1.0, -2.0, 2.0]
            # b > 0; make a few scales around 1/mu0 and around 1
            b0 = max(eps, 1.0 / max(mu0, eps))
            b_grid = [b0, 0.2, 0.5, 1.0, 2.0, 5.0]
            scale_grid = [mean, med, scale0, max(eps, 0.5*mean), max(eps, 2.0*mean)]

            for p in p_grid:
                for b in b_grid:
                    for sc in scale_grid[:3]:
                        guesses.append((p, b, max(eps, sc)))

        else:
            return []  # not used

        # Add a few jittered guesses around the first few grid points (log-space scale jitter)
        rng = np.random.default_rng(123)
        base = guesses[:min(5, len(guesses))]
        for ( *shapes, sc ) in base:
            for _ in range(n_extra_jitter):
                sc_j = sc * float(np.exp(rng.normal(0, 0.4)))  # ~x / e^0.4 .. x*e^0.4
                shapes_j = []
                for s in shapes:
                    # small multiplicative jitter for positive shapes, additive for p (can be negative)
                    if dist_name == "geninvgauss" and s in shapes[:1]:  # p is first
                        shapes_j.append(float(s + rng.normal(0, 0.5)))
                    else:
                        shapes_j.append(float(max(eps, s * np.exp(rng.normal(0, 0.3)))))
                guesses.append(tuple(shapes_j + [max(eps, sc_j)]))

        return guesses

    # ---------------------------
    # Bounds for scipy.stats.fit
    # ---------------------------
    def _build_bounds_for_stats_fit(self, dist_name, data):
        """
        Build bounds dict for scipy.stats.fit. This can constrain loc and scale;
        by default, loc and scale are fixed to 0 and 1 unless bounded. [2](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fit.html)
        We'll explicitly fix loc=0 and bound scale to a data-driven range.
        """
        eps = 1e-8
        mean = float(np.mean(data))
        x_max = float(np.max(data))
        scale_low = eps
        scale_high = max(10.0 * mean, 3.0 * x_max, 1.0)

        bounds = {"loc": (0.0, 0.0), "scale": (scale_low, scale_high)}

        if dist_name == "gengamma":
            # a > 0, c != 0; we restrict to positive c for stability in this use-case. [4](https://jiffyclub.github.io/scipy/tutorial/stats/continuous_fisk.html)
            bounds.update({
                "a": (0.05, 50.0),
                "c": (0.05, 10.0)
            })
        elif dist_name == "burr12":
            # c, d > 0 [6](https://www.tensorflow.org/probability/api_docs/python/tfp/distributions/InverseGaussian)
            bounds.update({
                "c": (0.05, 30.0),
                "d": (0.05, 30.0)
            })
        elif dist_name == "geninvgauss":
            # b > 0, p real [7](https://docs.scipy.org/doc/scipy/reference/stats.html)
            bounds.update({
                "p": (-10.0, 10.0),
                "b": (0.01, 50.0)
            })
        else:
            raise ValueError(f"Unsupported bounds for {dist_name}")

        return bounds

    def _stats_fit_bounded(self, scipy_dist, data, bounds, guess_seq=None, seed=123):
        """
        Run scipy.stats.fit with bounds. By default, it uses a stochastic global optimizer
        (differential_evolution); we can seed it for reproducibility. [2](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fit.html)
        """
        if not hasattr(stats, "fit"):
            return None, np.inf  # SciPy too old; fallback will rely on multi-start only

        # Optional: provide a reproducible optimizer wrapper
        from scipy.optimize import differential_evolution

        rng = np.random.default_rng(seed)

        def optimizer(fun, bounds_list, *, integrality, x0=None):
            # Use SciPy's recommended signature for custom optimizer in stats.fit. [2](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fit.html)
            kwargs = dict(strategy="best2bin", rng=rng, integrality=integrality)
            if x0 is not None:
                kwargs["x0"] = x0
            return differential_evolution(fun, bounds_list, **kwargs)

        try:
            res = stats.fit(
                scipy_dist,
                data,
                bounds=bounds,
                guess=guess_seq,
                method="mle",
                optimizer=optimizer
            )
            params_full = tuple(res.params)
            nll = float(res.nllf())
            if np.isfinite(nll):
                return params_full, nll
        except Exception:
            pass

        return None, np.inf
    def _filter_guesses(self, dist_name, data, guesses):
        """
        Remove obviously dangerous guesses (extreme scales/shapes) that commonly hang.
        """
        eps = 1e-8
        mean = float(np.mean(data))
        xmax = float(np.max(data))
    
        # Reasonable scale range based on data
        s_lo = max(eps, mean * 1e-3)
        s_hi = max(mean * 1e2, xmax * 10.0)
    
        filtered = []
        for g in guesses:
            *shapes, sc = g
            if not (np.isfinite(sc) and s_lo <= sc <= s_hi):
                continue
    
            # Generic constraints for “problematic” families:
            if dist_name in {"gengamma", "burr12"}:
                # require positive shapes
                if any((not np.isfinite(v) or v <= 0) for v in shapes):
                    continue
    
            if dist_name == "geninvgauss":
                # p can be negative, b must be > 0
                p, b = shapes[0], shapes[1]
                if not np.isfinite(p):
                    continue
                if (not np.isfinite(b)) or b <= 0:
                    continue
                # clip p to a moderate range; extreme p often causes slow special-function evals
                if abs(p) > 8:
                    continue
                if b > 50:
                    continue
    
            filtered.append(g)
    
        # keep it from exploding combinatorially
        return filtered[:80]
    # ---------------------------
    # Robust fit for problematic families
    # ---------------------------
    def _fit_problematic_robust(self, dist_name, data, fit_kwargs):
        """
        Robust pipeline:
          1) quick .fit
          2) multi-start .fit with generated guesses
          3) bounded stats.fit fallback
        """
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info["scipy"]

        best_params, best_nll = self._fit_quick(scipy_dist, data, fit_kwargs)

        # Multi-start: try multiple starting guesses, keep best NLL
        guesses = self._generate_initial_guesses(dist_name, data)
        
        
        

        guesses = self._filter_guesses(dist_name, data, guesses)
        for g in guesses:
            print(f'starting guess at time {time.time()}')
            try:
                *shape_guess, scale_guess = g
                # shapes are positional start values; scale start value via keyword. [1](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_geninvgauss.html)
                
                params_full, nll = self._fit_with_timeout(
                        scipy_dist,
                        data,
                        shape_guess=shape_guess,
                        fit_kwargs=fit_kwargs,
                        scale_guess=scale_guess,
                        timeout_s=2.0  # tune: 1–3 seconds usually good
                    )

                if nll < best_nll:
                    best_params, best_nll = params_full, nll
            except Exception:
                continue

        # If still bad, try bounded global search with scipy.stats.fit
        if not np.isfinite(best_nll) or best_nll == np.inf:
            bounds = self._build_bounds_for_stats_fit(dist_name, data)

            # Build a guess sequence that matches the bounds keys.
            # stats.fit accepts a dict guess or sequence; we use dict for clarity. [2](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fit.html)
            guess_dict = None
            if len(guesses) > 0:
                g0 = guesses[0]
                if dist_name == "gengamma":
                    guess_dict = {"a": g0[0], "c": g0[1], "loc": 0.0, "scale": g0[2]}
                elif dist_name == "burr12":
                    guess_dict = {"c": g0[0], "d": g0[1], "loc": 0.0, "scale": g0[2]}
                elif dist_name == "geninvgauss":
                    guess_dict = {"p": g0[0], "b": g0[1], "loc": 0.0, "scale": g0[2]}

            params_full2, nll2 = self._stats_fit_bounded(scipy_dist, data, bounds, guess_seq=guess_dict)
            if nll2 < best_nll:
                best_params, best_nll = params_full2, nll2

        return best_params, best_nll
    
    def fit_distribution(self, FPTs, dist_name):
        """
        Fit a single distribution (MLE).
        Uses robust fitting for problematic families.
        SciPy fit uses MLE by minimizing NLL and supports fixing params via floc. [1](https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_geninvgauss.html)
        """
        data = self._clean_positive_data(FPTs)
        if len(data) < 10:
            return None, None, np.inf

        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info["scipy"]
        fit_kwargs = dist_info.get("fit_kwargs", {})

        if False:#dist_name in self.PROBLEMATIC:
            params_full, nll = self._fit_problematic_robust(dist_name, data, fit_kwargs)
        else:
            params_full, nll = self._fit_quick(scipy_dist, data, fit_kwargs)

        if params_full is None or not np.isfinite(nll):
            return None, None, np.inf

        params_free = self._extract_free_params(scipy_dist, params_full, fit_kwargs)
        return params_full, params_free, nll
    

    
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
        
        FPTs_flat = FPTs.flatten()
        FPTs_flat = FPTs_flat[np.isfinite(FPTs_flat)]
        FPTs_flat = FPTs_flat[FPTs_flat > 0].reshape(-1, 1)
        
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
        FPTs_flat = FPTs_flat[np.isfinite(FPTs_flat)]
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
        
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info['scipy']
        
        try:
            # Sample from fitted distribution
            
            rng = np.random.default_rng(42)
            samples_fitted = scipy_dist.rvs(*params, size=len(FPTs_flat), random_state=rng)

            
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
        FPTs_flat = FPTs_flat[np.isfinite(FPTs_flat)]
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
        
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info['scipy']
        
        try:
            ks_stat, p_value = stats.kstest(FPTs_flat, lambda x: scipy_dist.cdf(x, *params))
            return ks_stat, p_value
        except:
            return np.nan, np.nan
    
    
    def compute_anderson_darling(self, FPTs, params, dist_name):
        FPTs_flat = FPTs.flatten()
        FPTs_flat = FPTs_flat[np.isfinite(FPTs_flat)]
        FPTs_flat = FPTs_flat[FPTs_flat > 0]
    
        dist_info = self.distributions[dist_name]
        scipy_dist = dist_info["scipy"]
    
        try:
            cdf_vals = scipy_dist.cdf(FPTs_flat, *params)
    
            # avoid log(0) / log(1-1)
            eps = 1e-12
            cdf_vals = np.clip(cdf_vals, eps, 1 - eps)
    
            n = len(FPTs_flat)
            cdf_sorted = np.sort(cdf_vals)
            i = np.arange(1, n + 1)
            ad_stat = -n - np.sum((2*i - 1) / n * (np.log(cdf_sorted) + np.log(1 - cdf_sorted[::-1])))
    
            return ad_stat
        except:
            return np.nan

    

    def fit_all_distributions(self, FPTs, include_gmm=True):
        results = {}
        n_data = len(FPTs.flatten())
    
        for dist_name in self.distributions.keys():
            params_full, params_free, nll = self.fit_distribution(FPTs, dist_name)
    
            if params_full is None:
                continue
    
            # Use params_full for SciPy-based metrics
            
            w1 = self.compute_wasserstein_distance(FPTs, params_full, dist_name)

            # Disable (slow) goodness-of-fit tests:
            ks_stat, p_value = self.compute_ks_statistic(FPTs, params_full, dist_name)
            ad_stat = self.compute_anderson_darling(FPTs, params_full, dist_name)
            
            #ks_stat, p_value = np.nan, np.nan
            #ad_stat = np.nan
            n_free = self.distributions[dist_name]["n_free_params"]
    
            results[dist_name] = {
                "params_full": params_full,
                "params_free": params_free,
                "free_param_names": self.distributions[dist_name]["free_param_names"],
                "full_param_names": self.distributions[dist_name]["full_param_names"],
                "nll": nll,
                "w1_distance": w1,
                "ks_statistic": ks_stat,
                "ks_pvalue": p_value,
                "ad_statistic": ad_stat,
                "aic": 2 * n_free + 2 * nll,
                "bic": n_free * np.log(n_data) + 2 * nll,
                "n_params": n_free
            }
    
        # GMM block unchanged (but note: this is inherently non-convex)
        if include_gmm:
            gmm_params, gmm_nll = self.fit_gaussian_mixture(FPTs, n_components=2)
            if gmm_params is not None:
                results["gaussian_mixture_2"] = {
                    "params_full": gmm_params,
                    "param_names": ["means", "stds", "weights"],
                    "nll": gmm_nll,
                    "w1_distance": np.nan,
                    "ks_statistic": np.nan,
                    "ks_pvalue": np.nan,
                    "ad_statistic": np.nan,
                    "aic": 2 * 5 + 2 * gmm_nll,
                    "bic": 5 * np.log(n_data) + 2 * gmm_nll,
                    "n_params": 5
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
        FPTs_flat = FPTs_flat[FPTs_flat > 1e-6]
        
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
                gmm_params = result['params_full']
                pdf = np.zeros_like(x_range)
                for i in range(gmm_params['n_components']):
                    pdf += gmm_params['weights'][i] * stats.norm.pdf(
                        x_range, gmm_params['means'][i], gmm_params['stds'][i]
                    )
                label = f'GMM-2 (AIC={result["aic"]:.0f})'
                ax1.plot(x_range, pdf, linewidth=2.5, label=label, color=color, alpha=0.8)
            else:
                params = result['params_full']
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
                gmm_params = result['params_full']
                cdf = np.zeros_like(FPTs_sorted)
                for i in range(gmm_params['n_components']):
                    cdf += gmm_params['weights'][i] * stats.norm.cdf(
                        FPTs_sorted, gmm_params['means'][i], gmm_params['stds'][i]
                    )
                label = f'GMM-2'
                ax2.plot(FPTs_sorted, cdf, linewidth=2, label=label, color=color, alpha=0.7)
            else:
                params = result['params_full']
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
    FPTs_flat = FPTs_flat[np.isfinite(FPTs_flat)]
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