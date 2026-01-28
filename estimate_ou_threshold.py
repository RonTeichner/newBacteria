#!/usr/bin/env python3
"""Estimate OU threshold parameters (mu_u, tau_u, sigma_u) per lineage under
sizer vs adder hypotheses from lineage-cycle CSV files.

Input CSV format (per row = one cycle)
-------------------------------------
Required columns:
  - time : cycle index k (used for sorting within lineage)
  - Id   : lineage index l
  - l0.0D: birth size x_b
  - l1.0D: division size x_d
  - D    : cycle duration T
Optional columns (ignored here): f (division fraction eta), alpha, etc.

Method (per lineage, per hypothesis)
-----------------------------------
For each lineage we form observations of the OU threshold at division times.
Under the model, the (latent) threshold u(t) is continuous and not reset at
division; at division it equals the indicator-dependent barrier.
Therefore we can reconstruct samples y_k = u(t_d^k) directly from measured
sizes:
  - sizer hypothesis: y_k = x_d^k
  - adder hypothesis: y_k = x_d^k - x_b^k

Let dt_k = t_d^{k+1} - t_d^k. In the cell-cycle construction used in your
manuscript, dt_k equals the duration of the (k+1)-th cycle, i.e. dt_k = T^{k+1}.

The OU transition density is Gaussian (exact, for irregular dt):
  y_{k+1} | y_k ~ N(mu + a_k (y_k - mu), sigma^2 (1-a_k^2)),
  a_k = exp(-dt_k / tau).

We estimate tau by 1D profile likelihood over a log-spaced grid. For each tau,
(mu, sigma) are estimated in closed form (weighted least squares / MLE). Bounds
are computed via a profile-likelihood interval for tau (Wilks):
  2*(LL_max - LL(tau)) <= chi2_{1,0.95} = 3.84,
and mu/sigma bounds are taken at the tau interval endpoints.

Optionally, you can bootstrap transitions within each lineage to get empirical
(5%,95%) percentile bounds.

Output
------
A single CSV with one row per (dataset_name, lineage_id, hypothesis) containing
point estimates and bounds.

Example
-------
python estimate_ou_threshold.py \
  --paths data1.csv data2.csv \
  --names LabA LabB \
  --out ou_theta_u_estimates.csv \
  --grid 250 --bootstrap 0
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Tuple
import re
import numpy as np
import pandas as pd


import os
import pickle
from pathlib import Path



# --- Optional SciPy for Gamma MLE (fallback to MoM if unavailable) ---
try:
    from scipy.special import digamma, polygamma  # digamma ψ, trigamma ψ1
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


def gamma_mom(alpha: np.ndarray) -> tuple[float, float]:
    """
    Method-of-moments estimate for Gamma(shape=k, scale=theta).
    k = mean^2/var, theta = var/mean
    """
    alpha = np.asarray(alpha, dtype=float)
    m = float(np.mean(alpha))
    v = float(np.var(alpha, ddof=1)) if len(alpha) > 1 else float(np.var(alpha))
    v = max(v, 1e-12)
    m = max(m, 1e-12)
    k = (m * m) / v
    theta = v / m
    return float(k), float(theta)


def gamma_mle(alpha: np.ndarray,
              max_iter: int = 100,
              tol: float = 1e-10) -> tuple[float, float]:
    """
    MLE for Gamma(shape=k, scale=theta) using Newton iterations on:
        log(k) - ψ(k) = log(mean) - mean(log(alpha))
    Then theta = mean / k.

    Requires SciPy for digamma/polygamma. If not available, use gamma_mom.
    """
    alpha = np.asarray(alpha, dtype=float)
    alpha = alpha[np.isfinite(alpha) & (alpha > 0)]
    if len(alpha) < 2 or not _HAVE_SCIPY:
        return gamma_mom(alpha)

    m = float(np.mean(alpha))
    s = float(np.log(m) - np.mean(np.log(alpha)))  # RHS

    # Initial guess (common approximation)
    # k0 ≈ (3 - s + sqrt((s-3)^2 + 24s)) / (12s)
    if s <= 0:
        k = max(1e-3, (m * m) / max(np.var(alpha, ddof=1), 1e-12))
    else:
        k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
        k = max(k, 1e-3)

    for _ in range(max_iter):
        f = math.log(k) - float(digamma(k)) - s
        fp = (1.0 / k) - float(polygamma(1, k))  # derivative wrt k
        step = f / fp
        k_new = k - step
        # keep positivity
        if k_new <= 0:
            k_new = k / 2.0
        if abs(k_new - k) / max(k, 1e-12) < tol:
            k = k_new
            break
        k = k_new

    theta = m / max(k, 1e-12)
    return float(k), float(theta)


def gamma_asymptotic_ci(k_hat: float,
                        theta_hat: float,
                        n: int,
                        z: float = 1.96) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Approximate CI using observed Fisher information (Wald) and log-parameterization.
    For Gamma(k, theta), observed information at MLE:
        I = [[n*ψ1(k), n/theta],
             [n/theta, n*k/theta^2]]
    Use cov = I^{-1}. Then log-CI via delta method:
        se(log k) = se(k)/k, se(log theta) = se(theta)/theta
    """
    k_hat = float(max(k_hat, 1e-12))
    theta_hat = float(max(theta_hat, 1e-12))
    n = int(max(n, 1))

    if not _HAVE_SCIPY or n < 3:
        # fallback: very rough bounds (no SciPy or too few points)
        return (k_hat, k_hat), (theta_hat, theta_hat)

    psi1 = float(polygamma(1, k_hat))  # trigamma ψ1(k)

    # Observed information matrix
    I11 = n * psi1
    I12 = n / theta_hat
    I22 = n * k_hat / (theta_hat ** 2)

    det = I11 * I22 - I12 * I12
    det = max(det, 1e-18)

    cov11 = I22 / det
    cov22 = I11 / det

    se_k = math.sqrt(max(cov11, 0.0))
    se_theta = math.sqrt(max(cov22, 0.0))

    # log-scale CI to keep positivity
    se_log_k = se_k / k_hat
    se_log_theta = se_theta / theta_hat

    k_lo = math.exp(math.log(k_hat) - z * se_log_k)
    k_hi = math.exp(math.log(k_hat) + z * se_log_k)
    th_lo = math.exp(math.log(theta_hat) - z * se_log_theta)
    th_hi = math.exp(math.log(theta_hat) + z * se_log_theta)

    return (float(k_lo), float(k_hi)), (float(th_lo), float(th_hi))


def gamma_bootstrap_ci(alpha: np.ndarray,
                       n_boot: int,
                       rng: np.random.Generator,
                       q: tuple[float, float] = (0.05, 0.95)) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Bootstrap CI (percentiles) for Gamma(k, theta) estimated from alpha.
    Uses gamma_mle if SciPy is available, else gamma_mom.
    """
    alpha = np.asarray(alpha, dtype=float)
    alpha = alpha[np.isfinite(alpha) & (alpha > 0)]
    n = len(alpha)
    if n < 3 or n_boot <= 0:
        k_hat, th_hat = gamma_mle(alpha)
        return (k_hat, k_hat), (th_hat, th_hat)

    ks = np.empty(n_boot)
    ths = np.empty(n_boot)
    for b in range(n_boot):
        samp = alpha[rng.integers(0, n, size=n)]
        k_b, th_b = gamma_mle(samp)
        ks[b] = k_b
        ths[b] = th_b

    k_lo, k_hi = np.quantile(ks, q)
    th_lo, th_hi = np.quantile(ths, q)
    return (float(k_lo), float(k_hi)), (float(th_lo), float(th_hi))


def get_alpha_samples(df: pd.DataFrame) -> np.ndarray:
    """
    Return alpha samples for a lineage.
    Prefer column 'alpha' if exists, else compute alpha ≈ log(xd/xb)/T.
    """
    if False:#"alpha" in df.columns:
        a = pd.to_numeric(df["alpha"], errors="coerce").to_numpy(dtype=float)
    else:
        xb = pd.to_numeric(df["l0.0D"], errors="coerce").to_numpy(dtype=float)
        xd = pd.to_numeric(df["l1.0D"], errors="coerce").to_numpy(dtype=float)
        T = pd.to_numeric(df["D"], errors="coerce").to_numpy(dtype=float)
        # alpha = ln(xd/xb) / T
        a = np.log(np.maximum(xd, 1e-12) / np.maximum(xb, 1e-12)) / np.maximum(T, 1e-12)

    a = a[np.isfinite(a) & (a > 0)]
    return a


CHI2_1_95 = 3.84  # 95% quantile for chi-square with 1 dof


def _safe_exp(x: np.ndarray) -> np.ndarray:
    """Stable exp for large-magnitude inputs."""
    return np.exp(np.clip(x, -700, 700))


def fit_ou_profile_from_pairs(
    y0: np.ndarray,
    y1: np.ndarray,
    dt: np.ndarray,
    grid_size: int = 250,
    tau_min: Optional[float] = None,
    tau_max: Optional[float] = None,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Profile-likelihood OU fit using transition pairs (y0 -> y1) and gaps dt.

    Parameters
    ----------
    y0, y1 : arrays of shape (M,)
        Successive observations (pairs).
    dt : array of shape (M,)
        Time gaps for each pair.
    grid_size : int
        Number of tau grid points (log-spaced).
    tau_min, tau_max : float or None
        If None, inferred from dt via tau_min=0.1*min(dt), tau_max=10*max(dt).

    Returns
    -------
    est : dict
        Point estimates and profile-likelihood bounds.
    dbg : dict
        Diagnostic grids: tau_grid, ll_grid, mu_grid, sigma_grid.
    """
    y0 = np.asarray(y0, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    dt = np.asarray(dt, dtype=float)

    if len(dt) < 2:
        raise ValueError("Need at least 2 transitions to fit OU.")

    dt_pos = dt[dt > 0]
    if len(dt_pos) == 0:
        raise ValueError("All dt are non-positive.")

    dt_min = float(np.min(dt_pos))
    dt_max = float(np.max(dt_pos))

    if tau_min is None:
        tau_min = 0.1 * dt_min
    if tau_max is None:
        tau_max = 10.0 * dt_max

    tau_min = max(float(tau_min), 1e-9)
    tau_max = max(float(tau_max), tau_min * 1.01)

    tau_grid = np.exp(np.linspace(np.log(tau_min), np.log(tau_max), grid_size))

    ll_grid = np.empty_like(tau_grid)
    mu_grid = np.empty_like(tau_grid)
    sigma_grid = np.empty_like(tau_grid)

    for j, tau in enumerate(tau_grid):
        a = _safe_exp(-dt / tau)
        v = np.maximum(1.0 - a**2, 1e-12)

        r = y1 - a * y0
        # weights: (1-a)^2/(1-a^2) = (1-a)/(1+a)
        w = np.maximum((1.0 - a) / (1.0 + a), 1e-12)

        mu_hat = np.sum(w * (r / (1.0 - a))) / np.sum(w)
        e = y1 - a * y0 - (1.0 - a) * mu_hat
        sigma2_hat = max(float(np.mean((e**2) / v)), 1e-12)
        sigma_hat = math.sqrt(sigma2_hat)

        ll = -0.5 * np.sum(np.log(sigma2_hat * v) + (e**2) / (sigma2_hat * v))

        ll_grid[j] = ll
        mu_grid[j] = mu_hat
        sigma_grid[j] = sigma_hat

    j_star = int(np.argmax(ll_grid))
    ll_max = float(ll_grid[j_star])
    tau_hat = float(tau_grid[j_star])
    mu_hat = float(mu_grid[j_star])
    sigma_hat = float(sigma_grid[j_star])

    # Profile-likelihood CI for tau
    inside = 2.0 * (ll_max - ll_grid) <= CHI2_1_95
    if np.any(inside):
        tau_lo = float(tau_grid[np.where(inside)[0][0]])
        tau_hi = float(tau_grid[np.where(inside)[0][-1]])
    else:
        tau_lo = tau_hi = tau_hat

    # mu/sigma bounds at tau endpoints (conservative)
    j_lo = int(np.argmin(np.abs(tau_grid - tau_lo)))
    j_hi = int(np.argmin(np.abs(tau_grid - tau_hi)))
    mu_lo, mu_hi = float(mu_grid[j_lo]), float(mu_grid[j_hi])
    sig_lo, sig_hi = float(sigma_grid[j_lo]), float(sigma_grid[j_hi])

    est = {
        "mu_hat": mu_hat,
        "tau_hat": tau_hat,
        "sigma_hat": sigma_hat,
        "ll_max": ll_max,
        "tau_ci_low": min(tau_lo, tau_hi),
        "tau_ci_high": max(tau_lo, tau_hi),
        "mu_ci_low": min(mu_lo, mu_hi),
        "mu_ci_high": max(mu_lo, mu_hi),
        "sigma_ci_low": min(sig_lo, sig_hi),
        "sigma_ci_high": max(sig_lo, sig_hi),
    }

    dbg = {
        "tau_grid": tau_grid,
        "ll_grid": ll_grid,
        "mu_grid": mu_grid,
        "sigma_grid": sigma_grid,
    }

    return est, dbg


def bootstrap_bounds_from_pairs(
    y0: np.ndarray,
    y1: np.ndarray,
    dt: np.ndarray,
    grid_size: int,
    n_boot: int,
    rng: np.random.Generator,
    tau_min: float,
    tau_max: float,
    ci: Tuple[float, float] = (0.05, 0.95),
) -> Dict[str, float]:
    """Bootstrap transitions within a lineage to get empirical percentile bounds."""

    y0 = np.asarray(y0, dtype=float)
    y1 = np.asarray(y1, dtype=float)
    dt = np.asarray(dt, dtype=float)

    M = len(dt)
    mu_s = np.empty(n_boot)
    tau_s = np.empty(n_boot)
    sig_s = np.empty(n_boot)

    tau_grid = np.exp(np.linspace(np.log(max(tau_min, 1e-9)), np.log(max(tau_max, tau_min * 1.01)), grid_size))

    for b in range(n_boot):
        idx = rng.integers(0, M, size=M)
        y0b, y1b, dtb = y0[idx], y1[idx], dt[idx]

        ll_grid = np.empty_like(tau_grid)
        mu_grid = np.empty_like(tau_grid)
        sigma_grid = np.empty_like(tau_grid)

        for j, tau in enumerate(tau_grid):
            a = _safe_exp(-dtb / tau)
            v = np.maximum(1.0 - a**2, 1e-12)
            r = y1b - a * y0b
            w = np.maximum((1.0 - a) / (1.0 + a), 1e-12)
            mu_hat = np.sum(w * (r / (1.0 - a))) / np.sum(w)
            e = y1b - a * y0b - (1.0 - a) * mu_hat
            sigma2_hat = max(float(np.mean((e**2) / v)), 1e-12)
            ll = -0.5 * np.sum(np.log(sigma2_hat * v) + (e**2) / (sigma2_hat * v))
            ll_grid[j] = ll
            mu_grid[j] = mu_hat
            sigma_grid[j] = math.sqrt(sigma2_hat)

        j_star = int(np.argmax(ll_grid))
        mu_s[b] = mu_grid[j_star]
        tau_s[b] = tau_grid[j_star]
        sig_s[b] = sigma_grid[j_star]

    lo_q, hi_q = ci
    return {
        "mu_boot_low": float(np.quantile(mu_s, lo_q)),
        "mu_boot_high": float(np.quantile(mu_s, hi_q)),
        "tau_boot_low": float(np.quantile(tau_s, lo_q)),
        "tau_boot_high": float(np.quantile(tau_s, hi_q)),
        "sigma_boot_low": float(np.quantile(sig_s, lo_q)),
        "sigma_boot_high": float(np.quantile(sig_s, hi_q)),
    }


def fit_lineage(df_lin: pd.DataFrame,
                grid_size: int,
                tau_min_factor: float,
                tau_max_factor: float,
                bootstrap: int,
                rng: np.random.Generator) -> List[Dict[str, object]]:
    """Fit both hypotheses for a single lineage."""

    lineage_id = int(df_lin["Id"].iloc[0])
    df = df_lin.sort_values("time").reset_index(drop=True)
    
    
    # ---- Gamma fit for growth rates (per lineage, independent of hypothesis) ----
    alpha = get_alpha_samples(df)

    if len(alpha) >= 3:
        gamma_shape_hat, gamma_scale_hat = gamma_mle(alpha)

        # Asymptotic CI (fast). If SciPy missing, returns degenerate bounds.
        (gamma_shape_ci_low, gamma_shape_ci_high), (gamma_scale_ci_low, gamma_scale_ci_high) = \
            gamma_asymptotic_ci(gamma_shape_hat, gamma_scale_hat, n=len(alpha))

        # Optional bootstrap CI (if you already set --bootstrap > 0)
        if bootstrap and bootstrap > 0:
            (gamma_shape_boot_low, gamma_shape_boot_high), (gamma_scale_boot_low, gamma_scale_boot_high) = \
                gamma_bootstrap_ci(alpha, n_boot=int(bootstrap), rng=rng)

        else:
            gamma_shape_boot_low = gamma_shape_boot_high = np.nan
            gamma_scale_boot_low = gamma_scale_boot_high = np.nan
    else:
        gamma_shape_hat = gamma_scale_hat = np.nan
        gamma_shape_ci_low = gamma_shape_ci_high = np.nan
        gamma_scale_ci_low = gamma_scale_ci_high = np.nan
        gamma_shape_boot_low = gamma_shape_boot_high = np.nan
        gamma_scale_boot_low = gamma_scale_boot_high = np.nan


    xb = df["l0.0D"].to_numpy(dtype=float)
    xd = df["l1.0D"].to_numpy(dtype=float)
    T = df["D"].to_numpy(dtype=float)

    out_rows: List[Dict[str, object]] = []

    for hyp in ("sizer", "adder"):
        y = xd if hyp == "sizer" else (xd - xb)

        # transitions k -> k+1, with dt = T[k+1] = T[1:]
        y0 = y[:-1]
        y1 = y[1:]
        dt = T[1:]

        mask = np.isfinite(y0) & np.isfinite(y1) & np.isfinite(dt) & (dt > 0)
        y0, y1, dt = y0[mask], y1[mask], dt[mask]

        row: Dict[str, object] = {
            "lineage_id": lineage_id,
            "hypothesis": hyp,
            "n_cycles": int(len(df)),
            "n_transitions": int(len(dt)),
        }
        
        
        # Attach Gamma(alpha) estimates to every row (same for both hypotheses)
        row.update({
            "gamma_shape_hat": gamma_shape_hat,
            "gamma_scale_hat": gamma_scale_hat,
            "gamma_shape_ci_low": gamma_shape_ci_low,
            "gamma_shape_ci_high": gamma_shape_ci_high,
            "gamma_scale_ci_low": gamma_scale_ci_low,
            "gamma_scale_ci_high": gamma_scale_ci_high,
            "gamma_shape_boot_low": gamma_shape_boot_low,
            "gamma_shape_boot_high": gamma_shape_boot_high,
            "gamma_scale_boot_low": gamma_scale_boot_low,
            "gamma_scale_boot_high": gamma_scale_boot_high,
            "n_alpha_samples": int(len(alpha)),
            "gamma_method": "mle" if _HAVE_SCIPY else "mom",
            "gamma_ci_method": "asymptotic" if _HAVE_SCIPY else "none",
        })


        if len(dt) < 2:
            row.update({
                "mu_hat": np.nan,
                "tau_hat": np.nan,
                "sigma_hat": np.nan,
                "tau_ci_low": np.nan,
                "tau_ci_high": np.nan,
                "mu_ci_low": np.nan,
                "mu_ci_high": np.nan,
                "sigma_ci_low": np.nan,
                "sigma_ci_high": np.nan,
                "ll_max": np.nan,
                "bounds_method": "insufficient_data",
            })
            out_rows.append(row)
            continue

        dt_min = float(np.min(dt))
        dt_max = float(np.max(dt))
        tau_min = max(1e-9, tau_min_factor * dt_min)
        tau_max = max(tau_min * 1.01, tau_max_factor * dt_max)

        est, _ = fit_ou_profile_from_pairs(
            y0=y0, y1=y1, dt=dt,
            grid_size=grid_size,
            tau_min=tau_min,
            tau_max=tau_max,
        )
        row.update(est)
        row["bounds_method"] = "profile_likelihood"

        if bootstrap and bootstrap > 0:
            boot = bootstrap_bounds_from_pairs(
                y0=y0, y1=y1, dt=dt,
                grid_size=grid_size,
                n_boot=int(bootstrap),
                rng=rng,
                tau_min=tau_min,
                tau_max=tau_max,
                ci=(0.05, 0.95),
            )
            row.update(boot)
            row["bounds_method"] = "profile_likelihood+bootstrap"

        out_rows.append(row)

    return out_rows


def load_lineage_dataset(path: str) -> pd.DataFrame:
    """
    Load either:
      - CSV file with columns: time, Id, l0.0D, l1.0D, D, (optional f, alpha, ...)
      - Pickled .pt/.pkl containing dict with key 'observations' shaped
        (batch_size, nGenerations, 4) = [f, xb, xd, T], plus optional 'u', 'ts'.

    Returns a pandas DataFrame in the CSV-like long format used by the estimator:
      columns: time, Id, l0.0D, l1.0D, D, f
    """
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".csv":
        df = pd.read_csv(path)
        return df

    if ext in {".pt", ".pkl", ".pickle"}:
        # Your code uses: pickle.dump({'observations': ..., 'u': ..., 'ts': ...}, open(filename,'wb'))
        # We'll first try pickle.load, then optionally torch.load if pickle fails.
        obj = None
        with open(path, "rb") as f:
            try:
                obj = pickle.load(f)
            except Exception as e_pickle:
                # Optional fallback: if someone saved using torch.save(...)
                try:
                    import torch
                    obj = torch.load(f, map_location="cpu")
                except Exception as e_torch:
                    raise ValueError(
                        f"Failed to load {path} as pickle and as torch. "
                        f"pickle error: {e_pickle}; torch error: {e_torch}"
                    )

        if not isinstance(obj, dict) or "observations" not in obj:
            raise ValueError(f"{path} does not contain a dict with key 'observations'.")

        obs = obj["observations"]
        obs = np.asarray(obs)

        if obs.ndim != 3 or obs.shape[2] != 4:
            raise ValueError(
                f"'observations' in {path} must have shape (batch_size, nGenerations, 4). "
                f"Got {obs.shape}."
            )

        batch_size, n_gen, _ = obs.shape

        # Build long DataFrame rows
        # obs[l,g] = [f, xb, xd, T]
        f_arr  = obs[:, :, 0]
        xb_arr = obs[:, :, 1]
        xd_arr = obs[:, :, 2]
        T_arr  = obs[:, :, 3]

        # Flatten into vectors
        Id = np.repeat(np.arange(batch_size), n_gen)
        time = np.tile(np.arange(1, n_gen + 1), batch_size)  # cycle index 1..n_gen

        df = pd.DataFrame({
            "Id": Id,
            "time": time,
            "l0.0D": xb_arr.reshape(-1),
            "l1.0D": xd_arr.reshape(-1),
            "D": T_arr.reshape(-1),
            "f": f_arr.reshape(-1),
        })

        return df

    raise ValueError(f"Unsupported file type: {path} (ext={ext}). Use .csv or .pt/.pkl/.pickle.")


def process_files(paths: List[str],
                  names: List[str],
                  out_path: str,
                  grid_size: int,
                  tau_min_factor: float,
                  tau_max_factor: float,
                  bootstrap: int,
                  seed: int) -> None:
    """Main processing loop across datasets."""

    if len(paths) != len(names):
        raise ValueError("--paths and --names must have the same length")

    rng = np.random.default_rng(seed)

    required_cols = {"time", "Id", "l0.0D", "l1.0D", "D"}
    all_rows: List[Dict[str, object]] = []

    for path, ds_name in zip(paths, names):
        df = load_lineage_dataset(path)
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")

        # Coerce numerics
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=list(required_cols)).copy()

        for lineage_id, df_lin in df.groupby("Id", sort=True):
            if len(df_lin) < 3:
                # Write placeholder rows for both hypotheses
                for hyp in ("sizer", "adder"):
                    all_rows.append({
                        "dataset": ds_name,
                        "lineage_id": int(lineage_id),
                        "hypothesis": hyp,
                        "n_cycles": int(len(df_lin)),
                        "n_transitions": max(int(len(df_lin) - 1), 0),
                        "mu_hat": np.nan,
                        "tau_hat": np.nan,
                        "sigma_hat": np.nan,
                        "tau_ci_low": np.nan,
                        "tau_ci_high": np.nan,
                        "mu_ci_low": np.nan,
                        "mu_ci_high": np.nan,
                        "sigma_ci_low": np.nan,
                        "sigma_ci_high": np.nan,
                        "ll_max": np.nan,
                        "bounds_method": "insufficient_data",
                    })
                continue

            rows = fit_lineage(
                df_lin=df_lin,
                grid_size=grid_size,
                tau_min_factor=tau_min_factor,
                tau_max_factor=tau_max_factor,
                bootstrap=bootstrap,
                rng=rng,
            )

            for r in rows:
                r["dataset"] = ds_name
                all_rows.append(r)

    out_df = pd.DataFrame(all_rows)

    # Column order
    
    base_cols = [
        "dataset", "lineage_id", "hypothesis", "n_cycles", "n_transitions",
    
        # OU(theta_u)
        "mu_hat", "tau_hat", "sigma_hat",
        "tau_ci_low", "tau_ci_high",
        "mu_ci_low", "mu_ci_high",
        "sigma_ci_low", "sigma_ci_high",
        "ll_max", "bounds_method",
    
        # Gamma(alpha)
        "gamma_shape_hat", "gamma_scale_hat",
        "gamma_shape_ci_low", "gamma_shape_ci_high",
        "gamma_scale_ci_low", "gamma_scale_ci_high",
        "n_alpha_samples", "gamma_method", "gamma_ci_method",
    ]
    
    boot_cols = [
        # OU bootstrap (already supported if you used it)
        "mu_boot_low", "mu_boot_high",
        "tau_boot_low", "tau_boot_high",
        "sigma_boot_low", "sigma_boot_high",
    
        # Gamma bootstrap (we piggyback on --bootstrap)
        "gamma_shape_boot_low", "gamma_shape_boot_high",
        "gamma_scale_boot_low", "gamma_scale_boot_high",
    ]


    cols = [c for c in base_cols if c in out_df.columns] + [c for c in boot_cols if c in out_df.columns]
    rest = [c for c in out_df.columns if c not in set(cols)]
    out_df = out_df[cols + rest]

    


    parent = os.path.dirname(out_path)
    if parent:  # parent is '' if out_path is just a filename like 'results.csv'
        os.makedirs(parent, exist_ok=True)


    out_df.to_csv(out_path, index=False)


def visualize_results_from_output_csv(
    out_csv_path: str,
    save_dir: str = "results_plots",
    datasets: list[str] | None = None,
    show: bool = False,
    log_tau: bool = True,
    quantiles: tuple[float, float] = (0.05, 0.95),
    max_lineages_for_scatter: int = 400,
) -> None:
    """
    Load the output CSV produced by this script (ap.out) and create graphical summaries per dataset.

    Produces (per dataset) a multi-panel figure:
      - OU: mu_hat, tau_hat, sigma_hat distributions split by hypothesis
      - OU: CI widths for tau and sigma (optional quick uncertainty view)
      - Gamma: gamma_shape_hat and gamma_scale_hat distributions (deduplicated across hypotheses)
      - Optional: quick scatter mu_hat vs tau_hat (subsampled if many points)

    Parameters
    ----------
    out_csv_path : str
        Path to the output CSV generated by process_files().
    save_dir : str
        Folder where PNG figures will be saved.
    datasets : list[str] or None
        If provided, only plot those dataset names.
    show : bool
        If True, calls plt.show() after saving each dataset plot.
    log_tau : bool
        If True, plot tau on log scale and use log10(tau) histogram.
    quantiles : (float, float)
        Quantiles used to print summary intervals (e.g. 0.05,0.95).
    max_lineages_for_scatter : int
        Subsample points for scatter plots to avoid massive overplotting.

    Notes
    -----
    - The output CSV has one row per (dataset, lineage_id, hypothesis).
    - Gamma estimates are duplicated across hypotheses (same lineage), so we deduplicate by
      taking one hypothesis per (dataset, lineage_id).
    """

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)

    df = pd.read_csv(out_csv_path)

    # Basic sanity
    required = {"dataset", "lineage_id", "hypothesis", "mu_hat", "tau_hat", "sigma_hat"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Output CSV missing required columns: {sorted(missing)}")

    # Filter datasets if requested
    if datasets is not None:
        df = df[df["dataset"].astype(str).isin(datasets)].copy()

    # Ensure numeric
    num_cols = [
        "mu_hat", "tau_hat", "sigma_hat",
        "tau_ci_low", "tau_ci_high",
        "sigma_ci_low", "sigma_ci_high",
        "gamma_shape_hat", "gamma_scale_hat",
        "gamma_shape_ci_low", "gamma_shape_ci_high",
        "gamma_scale_ci_low", "gamma_scale_ci_high",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Helper: robust quantile summary
    def qsummary(x: np.ndarray, qlo: float, qhi: float) -> tuple[float, float, float]:
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return (np.nan, np.nan, np.nan)
        return (float(np.median(x)), float(np.quantile(x, qlo)), float(np.quantile(x, qhi)))

    # Group by dataset
    for ds_name, ds in df.groupby("dataset", sort=True):
        # Skip empty
        if len(ds) == 0:
            continue

        # Split hypotheses
        ds_sizer = ds[ds["hypothesis"].astype(str).str.lower() == "sizer"].copy()
        ds_adder = ds[ds["hypothesis"].astype(str).str.lower() == "adder"].copy()

        # Deduplicate gamma per lineage: take first row per lineage (any hypothesis)
        # (Because gamma estimates should be identical for the same lineage in both hypotheses)
        gamma_cols = ["gamma_shape_hat", "gamma_scale_hat"]
        gamma_available = all(c in ds.columns for c in gamma_cols)
        if gamma_available:
            ds_gamma = ds.sort_values(["lineage_id", "hypothesis"]).drop_duplicates(
                subset=["lineage_id"], keep="first"
            )
        else:
            ds_gamma = None

        # Prepare figure
        fig = plt.figure(figsize=(14, 10))
        fig.suptitle(f"Estimation Summary — Dataset: {ds_name}", fontsize=14)

        # Layout: 3 rows x 3 cols
        # Row1: mu, tau, sigma hist (by hyp)
        ax_mu = fig.add_subplot(3, 3, 1)
        ax_tau = fig.add_subplot(3, 3, 2)
        ax_sig = fig.add_subplot(3, 3, 3)

        # Row2: tau CI width, sigma CI width, scatter mu vs tau
        ax_tau_ci = fig.add_subplot(3, 3, 4)
        ax_sig_ci = fig.add_subplot(3, 3, 5)
        ax_scatter = fig.add_subplot(3, 3, 6)

        # Row3: gamma shape, gamma scale, notes box
        ax_gshape = fig.add_subplot(3, 3, 7)
        ax_gscale = fig.add_subplot(3, 3, 8)
        ax_note = fig.add_subplot(3, 3, 9)
        ax_note.axis("off")

        # ---------- Hist helpers ----------
        def plot_two_hists(ax, x1, x2, label1="sizer", label2="adder", title="", log=False):
            x1 = np.asarray(x1, dtype=float)
            x2 = np.asarray(x2, dtype=float)
            x1 = x1[np.isfinite(x1)]
            x2 = x2[np.isfinite(x2)]

            if log:
                x1p = np.log10(x1[x1 > 0])
                x2p = np.log10(x2[x2 > 0])
                ax.hist(x1p, bins=30, alpha=0.55, label=label1, density=True)
                ax.hist(x2p, bins=30, alpha=0.55, label=label2, density=True)
                ax.set_xlabel("log10(value)")
            else:
                ax.hist(x1, bins=30, alpha=0.55, label=label1, density=True)
                ax.hist(x2, bins=30, alpha=0.55, label=label2, density=True)

            ax.set_title(title)
            ax.legend(frameon=False)

        # ---------- OU distributions ----------
        plot_two_hists(
            ax_mu,
            ds_sizer["mu_hat"].to_numpy(),
            ds_adder["mu_hat"].to_numpy(),
            title=r"OU $\hat{\mu}_u$ (by hypothesis)",
            log=False,
        )

        plot_two_hists(
            ax_tau,
            ds_sizer["tau_hat"].to_numpy(),
            ds_adder["tau_hat"].to_numpy(),
            title=r"OU $\hat{\tau}_u$ (by hypothesis)",
            log=log_tau,
        )

        plot_two_hists(
            ax_sig,
            ds_sizer["sigma_hat"].to_numpy(),
            ds_adder["sigma_hat"].to_numpy(),
            title=r"OU $\hat{\sigma}_u$ (by hypothesis)",
            log=False,
        )

        # ---------- CI width plots ----------
        def ci_width(ds_sub, low_col, high_col):
            if low_col not in ds_sub.columns or high_col not in ds_sub.columns:
                return np.array([])
            lo = ds_sub[low_col].to_numpy(dtype=float)
            hi = ds_sub[high_col].to_numpy(dtype=float)
            w = hi - lo
            w = w[np.isfinite(w)]
            return w

        tau_w_sizer = ci_width(ds_sizer, "tau_ci_low", "tau_ci_high")
        tau_w_adder = ci_width(ds_adder, "tau_ci_low", "tau_ci_high")
        sig_w_sizer = ci_width(ds_sizer, "sigma_ci_low", "sigma_ci_high")
        sig_w_adder = ci_width(ds_adder, "sigma_ci_low", "sigma_ci_high")

        if len(tau_w_sizer) or len(tau_w_adder):
            plot_two_hists(
                ax_tau_ci,
                tau_w_sizer,
                tau_w_adder,
                title=r"CI width: $\tau_u$ (high-low)",
                log=False,
            )
        else:
            ax_tau_ci.text(0.5, 0.5, "No tau CI columns in CSV", ha="center", va="center")
            ax_tau_ci.set_axis_off()

        if len(sig_w_sizer) or len(sig_w_adder):
            plot_two_hists(
                ax_sig_ci,
                sig_w_sizer,
                sig_w_adder,
                title=r"CI width: $\sigma_u$ (high-low)",
                log=False,
            )
        else:
            ax_sig_ci.text(0.5, 0.5, "No sigma CI columns in CSV", ha="center", va="center")
            ax_sig_ci.set_axis_off()

        # ---------- Scatter: mu vs tau ----------
        # Subsample for readability
        def subsample(df_sub):
            if len(df_sub) <= max_lineages_for_scatter:
                return df_sub
            return df_sub.sample(n=max_lineages_for_scatter, random_state=0)

        ss_sizer = subsample(ds_sizer)
        ss_adder = subsample(ds_adder)

        x1 = ss_sizer["mu_hat"].to_numpy()
        y1 = ss_sizer["tau_hat"].to_numpy()
        x2 = ss_adder["mu_hat"].to_numpy()
        y2 = ss_adder["tau_hat"].to_numpy()

        ax_scatter.scatter(x1, y1, s=14, alpha=0.6, label="sizer", edgecolors="none")
        ax_scatter.scatter(x2, y2, s=14, alpha=0.6, label="adder", edgecolors="none")
        ax_scatter.set_xlabel(r"$\hat{\mu}_u$")
        ax_scatter.set_ylabel(r"$\hat{\tau}_u$")
        if log_tau:
            ax_scatter.set_yscale("log")
        ax_scatter.set_title(r"Scatter: $(\hat{\mu}_u,\hat{\tau}_u)$")
        ax_scatter.legend(frameon=False)

        # ---------- Gamma distributions ----------
        if ds_gamma is not None and len(ds_gamma) > 0:
            gshape = ds_gamma["gamma_shape_hat"].to_numpy(dtype=float)
            gscale = ds_gamma["gamma_scale_hat"].to_numpy(dtype=float)

            gshape = gshape[np.isfinite(gshape)]
            gscale = gscale[np.isfinite(gscale)]

            ax_gshape.hist(gshape, bins=30, density=True, alpha=0.75, color="#6A5ACD")
            ax_gshape.set_title(r"Gamma $\hat{\gamma}_{shape}$ (deduped)")
            ax_gshape.set_xlabel("shape")

            ax_gscale.hist(gscale, bins=30, density=True, alpha=0.75, color="#2E8B57")
            ax_gscale.set_title(r"Gamma $\hat{\gamma}_{scale}$ (deduped)")
            ax_gscale.set_xlabel("scale")
        else:
            ax_gshape.text(0.5, 0.5, "No gamma columns found", ha="center", va="center")
            ax_gscale.text(0.5, 0.5, "No gamma columns found", ha="center", va="center")
            ax_gshape.set_axis_off()
            ax_gscale.set_axis_off()

        # ---------- Notes panel: show numeric summaries ----------
        qlo, qhi = quantiles

        # OU summaries per hypothesis
        mu_s = qsummary(ds_sizer["mu_hat"].to_numpy(), qlo, qhi)
        mu_a = qsummary(ds_adder["mu_hat"].to_numpy(), qlo, qhi)
        tau_s = qsummary(ds_sizer["tau_hat"].to_numpy(), qlo, qhi)
        tau_a = qsummary(ds_adder["tau_hat"].to_numpy(), qlo, qhi)
        sig_s = qsummary(ds_sizer["sigma_hat"].to_numpy(), qlo, qhi)
        sig_a = qsummary(ds_adder["sigma_hat"].to_numpy(), qlo, qhi)

        lines = []
        lines.append("OU summaries (median [qlo, qhi]):")
        lines.append(f"  sizer: mu={mu_s[0]:.4g} [{mu_s[1]:.4g},{mu_s[2]:.4g}]  "
                     f"tau={tau_s[0]:.4g} [{tau_s[1]:.4g},{tau_s[2]:.4g}]  "
                     f"sigma={sig_s[0]:.4g} [{sig_s[1]:.4g},{sig_s[2]:.4g}]")
        lines.append(f"  adder: mu={mu_a[0]:.4g} [{mu_a[1]:.4g},{mu_a[2]:.4g}]  "
                     f"tau={tau_a[0]:.4g} [{tau_a[1]:.4g},{tau_a[2]:.4g}]  "
                     f"sigma={sig_a[0]:.4g} [{sig_a[1]:.4g},{sig_a[2]:.4g}]")

        # Gamma summary (deduped)
        if ds_gamma is not None and len(ds_gamma) > 0 and "gamma_shape_hat" in ds_gamma.columns:
            gshape = ds_gamma["gamma_shape_hat"].to_numpy(dtype=float)
            gscale = ds_gamma["gamma_scale_hat"].to_numpy(dtype=float)
            gshape = gshape[np.isfinite(gshape)]
            gscale = gscale[np.isfinite(gscale)]
            gs = qsummary(gshape, qlo, qhi)
            gc = qsummary(gscale, qlo, qhi)
            lines.append("")
            lines.append("Gamma(alpha) summaries (median [qlo,qhi]):")
            lines.append(f"  shape={gs[0]:.4g} [{gs[1]:.4g},{gs[2]:.4g}]")
            lines.append(f"  scale={gc[0]:.4g} [{gc[1]:.4g},{gc[2]:.4g}]")

        # Write notes
        ax_note.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace")

        fig.tight_layout(rect=[0, 0.02, 1, 0.95])

        # Save
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(ds_name))
        out_file = os.path.join(save_dir, f"{safe_name}_summary.png")
        fig.savefig(out_file, dpi=160)
        plt.close(fig)

        if show:
            # If user wants interactive display, re-open by loading file or keep fig open earlier.
            # Simpler: print path and let user open, or comment out plt.close above.
            print(f"Saved plot: {out_file}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Estimate OU theta_u per lineage under sizer/adder hypotheses.")
    
    
    ap.add_argument(
        "--paths",
        nargs="+",
        default=["/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Sassi/Sassi_poor_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Sassi/Sassi_rich_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Salman_PNAS_2018/Salman_lambda_LB_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Salman_PNAS_2018/Salman_MG1655_time_series.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Tanouchi/Tanouchi 25/Tanouchi_ts_25.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Tanouchi/Tanouchi 27/Tanouchi_ts_27.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Tanouchi/Tanouchi 37/Tanouchi_ts_37.csv_with_f_orig.csv",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_tau_200_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_tau_40_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_adder_tau_2_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_tau_200_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_tau_40_lineages.pt",
                 "/Users/ron.teichner/Projects/newBacteria/largeDB_sizer_tau_2_lineages.pt"],
        help="Paths to input .csv or pickled .pt/.pkl files (default: %(default)s)"
    )
    
    ap.add_argument(
        "--names",
        nargs="+",
        default=["Sassi poor", "Sassi rich", "Salman lambda LB", "Salman MG1655", "Tanouchi 25", "Tanouchi 27", "Tanouchi 37", "s_adder_t200", "s_adder_t40", "s_adder_t2", "s_sizer_t200", "s_sizer_t40", "s_sizer_t2"],
        help="Dataset names aligned with --paths (default: %(default)s)"
    )
    
    ap.add_argument(
        "--out",
        default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates.csv",
        help="Output CSV path (default: %(default)s)"
    )

    
    ap.add_argument("--grid", type=int, default=250, help="Number of tau grid points (log-spaced)")
    ap.add_argument("--tau-min-factor", type=float, default=0.1, help="tau_min = factor * min(dt)")
    ap.add_argument("--tau-max-factor", type=float, default=10.0, help="tau_max = factor * max(dt)")
    ap.add_argument("--bootstrap", type=int, default=0, help="Bootstrap replicates per lineage (0 disables)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for bootstrap")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    process_files(
        paths=args.paths,
        names=args.names,
        out_path=args.out,
        grid_size=args.grid,
        tau_min_factor=args.tau_min_factor,
        tau_max_factor=args.tau_max_factor,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    
    visualize_results_from_output_csv(args.out, save_dir="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/results_plots", show=False)


if __name__ == "__main__":
    main()
