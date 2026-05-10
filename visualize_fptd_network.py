#!/usr/bin/env python3
"""visualize_fptd_network.py

Visualize how the generalized-gamma network (fptd_real_model.pt) behaves as a
function of its 5 effective basic inputs: f, xb_norm, alpha, xb_prev_norm, and T_prev.

For each of the 3 network outputs (log_a, log_c, log_scale):
  - Produces 3 figures, one per quantile level of xb_prev_norm (10%, 50%, 90%).
  - Each figure contains a 3x3 grid of subplots:
      rows    = quantile level of f (10%, 50%, 90%)
      columns = quantile level of T_prev (10%, 50%, 90%)
  - Each subplot is a 2D color map with xb_norm on x-axis and alpha on y-axis.

18 figures for the raw outputs are saved as PNGs:
  - 9 heatmap figures (pcolormesh with contour overlay), one per output × xb_prev_norm quantile.
  - 9 contour-only figures (contourf + contour overlay), saved with a ``_contour`` filename suffix.

In addition to the raw (log_a, log_c, log_scale) outputs, the script also computes and plots
the interpretable (mu_log, mean_T, sigma2, p, cv2, cv) parameterization of the generalized-gamma distribution:
  - 18 heatmap figures for (mu_log, mean_T, sigma2, p, cv2, cv), one per output × xb_prev_norm quantile.
  - 18 contour-only figures for (mu_log, mean_T, sigma2, p, cv2, cv), saved with a ``_contour`` filename suffix.

66 figures total are saved as PNGs (18 raw + 36 interpretable + 12 log-scale).

Additionally, 12 log-scale colorbar figures are saved for the cv2 and cv outputs
(6 heatmap + 6 contour, one per cv/cv2 × xb_prev_norm quantile), with filenames ending in
``_logcbar.png`` / ``_logcbar_contour.png``.

A third set of figures for the T-domain statistics (E[T], Var[T], CV^2(T), CV(T))
is also produced using the same 3x3 grid layout:
  - 12 heatmap figures (one per output × xb_prev_norm quantile).
  - 12 contour-only figures, saved with a ``_contour`` filename suffix.
  - 12 additional log-scale colorbar figures for CV^2(T) and CV(T).

A fourth set of figures for additional T-domain statistics (E[T], Var[T], E[T]²/Var[T])
is also produced using the same 3x3 grid layout, with filenames containing ``_extra_``:
  - 9 heatmap figures (3 outputs × 3 xb_prev_norm quantiles).
  - 9 contour-only figures, saved with a ``_contour`` filename suffix.
  Total of 18 additional figures.

A fifth set of figures for the mode of T (mode_T = s * max(a - 1/c, 0)^(1/c))
is also produced using the same 3x3 grid layout:
  - 3 heatmap figures (1 output × 3 xb_prev_norm quantiles).
  - 3 contour-only figures, saved with a ``_contour`` filename suffix.
  Total of 6 additional figures.

For every figure described above, an **additional duplicate** is produced with log-transformed
axes: ``log(xb_norm)`` on the x-axis and ``log(alpha)`` on the y-axis.  The Z data (colormap
values), colorbar, suptitle, contour levels, and all other settings are identical to the
original figure.  These log-axis figures are saved with ``_logaxes`` appended to the filename
before the ``.png`` extension (e.g. ``fptd_network_cv2_xbprev_q2_50pct_logcbar_contour.png``
→ ``fptd_network_cv2_xbprev_q2_50pct_logcbar_contour_logaxes.png``).

The log-axis duplicates exactly double the number of saved figures: every figure listed above
has a corresponding ``_logaxes`` counterpart.

Usage
-----
python visualize_fptd_network.py \\
    --data path/to/dataset1.csv path/to/dataset2.pt \\
    --outdir results/fptd_net \\
    --alpha_cap 50.0 \\
    --trim_keep_frac 0.85 \\
    --grid_resolution 100 \\
    --seed 42
"""

import argparse
import os
import sys

import pandas as pd

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from scipy.special import digamma, gammaln, polygamma

# ---------------------------------------------------------------------------
# Import shared utilities from train_fptd_real_data.py
# ---------------------------------------------------------------------------
from train_fptd_real_data import (
    MLP,
    load_observations_and_gt,
    lognormal_logpdf,
    normalize_dataset,
    extract_cells,
)

OUTPUT_NAMES = ["log_a", "log_c", "log_scale"]

# 14-feature column indices for the basic inputs
COL_F           = 0
COL_XB_NORM     = 1
COL_ALPHA       = 2
COL_XB_PREV     = 6
COL_T_PREV      = 12

QUANTILE_LEVELS = [0.10, 0.50, 0.90]
QUANTILE_LABELS = ["10%", "50%", "90%"]

N_CONTOUR_LEVELS = 8
LOG_SCALE_MIN_VALUE = 1e-10  # Minimum strictly-positive value for log-scale colorbars


def build_14_features(
    f_val: float,
    xb_norm_grid: np.ndarray,  # shape (M,)
    alpha_grid: np.ndarray,    # shape (M,)
    xb_prev_val: float,
    T_prev_val: float,
    alpha_cap: float,
) -> np.ndarray:
    """Construct the full 14-feature vectors for a batch of (xb_norm, alpha) grid points.

    Parameters
    ----------
    f_val : float
        Fixed value of f.
    xb_norm_grid : (M,) ndarray
        xb_norm values at each grid point.
    alpha_grid : (M,) ndarray
        alpha values at each grid point.
    xb_prev_val : float
        Fixed value of xb_prev_norm.
    T_prev_val : float
        Fixed value of T_prev.
    alpha_cap : float
        Upper clip bound for alpha_prev.

    Returns
    -------
    X_feat : (M, 14) float32 ndarray
        14-feature matrix for the given grid points.
    """
    M = xb_norm_grid.shape[0]

    f_arr         = np.full(M, f_val,       dtype=np.float64)
    xb_norm       = xb_norm_grid.astype(np.float64)
    alpha         = alpha_grid.astype(np.float64)
    xb_prev       = np.full(M, xb_prev_val, dtype=np.float64)
    T_prev        = np.full(M, T_prev_val,  dtype=np.float64)

    # Derived features
    log_f           = np.log(np.maximum(f_arr,    1e-8))
    log_xb_norm     = np.log(np.maximum(xb_norm,  1e-8))
    log_alpha       = np.log(np.maximum(alpha,     1e-8))
    log_xb_prev     = np.log(np.maximum(xb_prev,  1e-8))

    # xd_prev_norm = xb_norm / f
    xd_prev_norm    = xb_norm / np.maximum(f_arr, 1e-8)
    log_xd_prev_norm = np.log(np.maximum(xd_prev_norm, 1e-8))

    # alpha_prev = ln(xb_norm / (f * xb_prev)) / T_prev
    alpha_prev_raw  = np.log(np.maximum(xb_norm / (np.maximum(f_arr, 1e-8) * np.maximum(xb_prev, 1e-8)), 1e-8)) / np.maximum(T_prev, 1e-8)
    alpha_prev      = np.clip(alpha_prev_raw, 1e-8, alpha_cap)
    log_alpha_prev  = np.log(np.maximum(alpha_prev, 1e-8))

    log_T_prev      = np.log(np.maximum(T_prev, 1e-8))

    X_feat = np.stack([
        f_arr, xb_norm, alpha,
        log_f, log_xb_norm, log_alpha,
        xb_prev, log_xb_prev,
        xd_prev_norm, log_xd_prev_norm,
        alpha_prev, log_alpha_prev,
        T_prev, log_T_prev,
    ], axis=1).astype(np.float32)

    return X_feat


def run_network(
    model: "MLP",
    X_feat: np.ndarray,
    x_mean: np.ndarray,
    x_scale: np.ndarray,
    y_mean: np.ndarray,
    y_scale: np.ndarray,
    device: "torch.device",
) -> np.ndarray:
    """Run the generalized-gamma network on a batch of 14-feature vectors.

    Parameters
    ----------
    model : MLP
        Trained generalized-gamma network.
    X_feat : (N, 14) float32 ndarray
        Input feature matrix.
    x_mean, x_scale : (14,) float32 ndarray
        Input standardization parameters.
    y_mean, y_scale : (3,) float32 ndarray
        Output de-standardization parameters.
    device : torch.device

    Returns
    -------
    log_params : (N, 3) float32 ndarray
        Predicted [log_a, log_c, log_scale] for each input.
    """
    x_mean_t  = torch.tensor(x_mean,  dtype=torch.float32, device=device)
    x_scale_t = torch.tensor(x_scale, dtype=torch.float32, device=device)
    y_mean_t  = torch.tensor(y_mean,  dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale, dtype=torch.float32, device=device)

    X_t = torch.tensor(X_feat, dtype=torch.float32, device=device)

    with torch.no_grad():
        X_scaled = (X_t - x_mean_t) / x_scale_t
        yhat     = model(X_scaled)
        log_params = yhat * y_scale_t + y_mean_t
        log_params = torch.clamp(log_params, min=-10.0, max=10.0)

    return log_params.cpu().numpy()


def compute_trim_mask(
    X: np.ndarray,
    T_obs: np.ndarray,
    model_ln: "MLP",
    x_mean_ln: np.ndarray,
    x_scale_ln: np.ndarray,
    y_mean_ln: np.ndarray,
    y_scale_ln: np.ndarray,
    trim_keep_frac: float,
    device: "torch.device",
) -> np.ndarray:
    """Compute a boolean mask keeping the top trim_keep_frac cells by log-normal LL.

    Mirrors the trimming logic used in the train / permutation_sensitivity functions
    in train_fptd_real_data.py.

    Parameters
    ----------
    X : (N, 14) float32 ndarray
        Feature matrix for all cells.
    T_obs : (N,) float32 ndarray
        Observed inter-division times.
    model_ln : MLP
        Trained log-normal network.
    x_mean_ln, x_scale_ln : (14,) float32 ndarray
    y_mean_ln, y_scale_ln : (2,) float32 ndarray
    trim_keep_frac : float
        Fraction of cells to retain (0 < trim_keep_frac <= 1.0).
    device : torch.device

    Returns
    -------
    mask : (N,) bool ndarray
        True for cells that are kept.
    """
    x_mean_t  = torch.tensor(x_mean_ln,  dtype=torch.float32, device=device)
    x_scale_t = torch.tensor(x_scale_ln, dtype=torch.float32, device=device)
    y_mean_t  = torch.tensor(y_mean_ln,  dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale_ln, dtype=torch.float32, device=device)

    X_t  = torch.tensor(X,     dtype=torch.float32, device=device)
    T_t  = torch.tensor(T_obs, dtype=torch.float32, device=device)

    with torch.no_grad():
        X_scaled    = (X_t - x_mean_t) / x_scale_t
        yhat        = model_ln(X_scaled)
        log_params  = yhat * y_scale_t + y_mean_t
        log_params  = torch.clamp(log_params, min=-10.0, max=10.0)
        mu_ln       = log_params[:, 0]
        sigma_ln    = torch.exp(log_params[:, 1])
        ll_per_cell = lognormal_logpdf(T_t, mu_ln, sigma_ln)

    ll_np = ll_per_cell.cpu().numpy()
    N = len(ll_np)
    k_keep = max(1, int(N * trim_keep_frac))

    # Rank by descending LL; keep top k_keep
    sorted_idx = np.argsort(ll_np)[::-1]  # descending
    keep_idx   = sorted_idx[:k_keep]
    mask       = np.zeros(N, dtype=bool)
    mask[keep_idx] = True
    return mask


def acs_to_interpretable(log_a, log_c, log_scale):
    """Convert network log-outputs to the interpretable parameterization.

    mu_log  = log(s) + digamma(a) / c       [mean of log(T); can be negative]
    mean_T  = s * Gamma(a + 1/c) / Gamma(a) [true mean of T; always > 0]
    sigma2  = trigamma(a) / c^2              [variance of log(T)]
    p       = 1 / sqrt(c)
    cv2     = sigma2 / mu_log**2             [CV^2 of log(T)]
    cv      = sqrt(sigma2) / |mu_log|        [CV of log(T)]
    var_T   = E[T^2] - E[T]^2               [variance of T]
    cv2_T   = var_T / E[T]^2                [CV^2 of T]
    cv_T    = sqrt(var_T) / E[T]             [CV of T]
    mode_T  = s * max(a - 1/c, 0)^(1/c)     [mode (most likely value) of T]
    """
    a = np.exp(np.clip(log_a, -10.0, 10.0))
    c = np.maximum(np.exp(np.clip(log_c, -10.0, 10.0)), 1e-6)
    s = np.exp(np.clip(log_scale, -10.0, 10.0))
    mu_log  = np.log(np.maximum(s, 1e-30)) + digamma(a) / c
    mean_T  = np.exp(gammaln(a + 1.0 / c) - gammaln(a)) * s
    sigma2  = polygamma(1, a) / (c ** 2)
    p       = 1.0 / np.sqrt(c)
    cv2     = sigma2 / np.maximum(mu_log ** 2, 1e-30)
    cv      = np.sqrt(np.maximum(sigma2, 0.0)) / np.maximum(np.abs(mu_log), 1e-30)
    # T-domain moments
    # E[T^2] = s^2 * Gamma(a + 2/c) / Gamma(a)
    mean_T2 = np.exp(gammaln(a + 2.0 / c) - gammaln(a)) * s**2
    var_T   = np.maximum(mean_T2 - mean_T**2, 0.0)
    cv2_T   = var_T / np.maximum(mean_T**2, 1e-30)
    cv_T    = np.sqrt(cv2_T)
    # Mode of T: s * max(a - 1/c, 0)^(1/c)
    inner  = np.maximum(a - 1.0 / c, 0.0)
    mode_T = s * inner ** (1.0 / c)
    return mu_log, mean_T, sigma2, p, cv2, cv, var_T, cv2_T, cv_T, mode_T


def visualize(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data, normalize, extract cells
    # ------------------------------------------------------------------
    X_parts = []
    T_parts = []
    for path in args.datasets:
        obs, _gt, _ids = load_observations_and_gt(path)
        obs_n, _U0, _T0 = normalize_dataset(obs)
        X_i, T_i = extract_cells(obs_n, alpha_cap=args.alpha_cap)
        if X_i.shape[0] == 0:
            print(f"[WARN] No valid cells found in {path}, skipping.")
            continue
        X_parts.append(X_i)
        T_parts.append(T_i)
        print(f"  {path}: {X_i.shape[0]} valid cells")

    if not X_parts:
        raise RuntimeError("No valid cells found in any dataset.")

    X     = np.concatenate(X_parts, axis=0)    # (N, 14)
    T_obs = np.concatenate(T_parts, axis=0)    # (N,)
    print(f"Total cells: {X.shape[0]}")

    # ------------------------------------------------------------------
    # 2. Load log-normal network (for trimming) — optional
    # ------------------------------------------------------------------
    ln_model_path  = os.path.join(args.outdir, "model_lognormal_full_14features.pt")
    ln_scaler_path = os.path.join(args.outdir, "scalers_lognormal_full_14features.npz")

    # Also accept the gengamma model under its production filename as a fallback
    fallback_model_path  = os.path.join(args.outdir, "fptd_real_model.pt")
    fallback_scaler_path = os.path.join(args.outdir, "fptd_real_scalers.npz")

    # ------------------------------------------------------------------
    # 3. Apply trim mechanism
    # ------------------------------------------------------------------
    if os.path.exists(ln_model_path) and os.path.exists(ln_scaler_path):
        ckpt_ln = torch.load(ln_model_path, map_location=device, weights_only=False)
        model_ln = MLP(
            in_dim=ckpt_ln.get("in_dim", 14),
            hidden_sizes=ckpt_ln.get("hidden_sizes", (64, 64)),
            head_hidden=ckpt_ln.get("head_hidden", 32),
            dropout=ckpt_ln.get("dropout", 0.0),
            out_dim=ckpt_ln.get("out_dim", 2),
        ).to(device)
        model_ln.load_state_dict(ckpt_ln["state_dict"])
        model_ln.eval()

        scalers_ln = np.load(ln_scaler_path)
        x_mean_ln  = scalers_ln["x_mean"].astype(np.float32)
        x_scale_ln = scalers_ln["x_scale"].astype(np.float32)
        y_mean_ln  = scalers_ln["y_mean"].astype(np.float32)
        y_scale_ln = scalers_ln["y_scale"].astype(np.float32)

        mask = compute_trim_mask(
            X, T_obs,
            model_ln, x_mean_ln, x_scale_ln, y_mean_ln, y_scale_ln,
            args.trim_keep_frac, device,
        )
        print(f"After trimming ({args.trim_keep_frac:.0%} keep): {mask.sum()} cells")
    else:
        # Log-normal model not available — fall back to a simple percentile trim on T
        print(
            f"[INFO] Log-normal model not found; falling back to T-percentile trim "
            f"(keep central {args.trim_keep_frac:.0%})."
        )
        lo_pct = 100.0 * (1.0 - args.trim_keep_frac) / 2.0
        hi_pct = 100.0 - lo_pct
        T_lo, T_hi = np.percentile(T_obs, [lo_pct, hi_pct])
        mask = (T_obs >= T_lo) & (T_obs <= T_hi)
        print(f"After T-percentile trim ({args.trim_keep_frac:.0%} keep): {mask.sum()} cells")

    X_trim = X[mask]
    print(f"After trimming ({args.trim_keep_frac:.0%} keep): {X_trim.shape[0]} cells")

    # Input data distribution figure (scatter + 2D histogram)
    xb_prev_norm = X_trim[:, COL_XB_PREV]
    xb_norm      = X_trim[:, COL_XB_NORM]
    xb_prev_lo, xb_prev_hi = np.percentile(X_trim[:, COL_XB_PREV], [10, 90])
    xb_norm_lo, xb_norm_hi = np.percentile(X_trim[:, COL_XB_NORM], [10, 90])
    fig, (ax_sc, ax_h2) = plt.subplots(1, 2, figsize=(10, 4))
    ax_sc.scatter(xb_prev_norm, xb_norm, s=1, alpha=0.3)
    ax_sc.set_xlabel("xb_prev_norm")
    ax_sc.set_ylabel("xb_norm")
    ax_sc.set_title("Scatter plot")
    ax_sc.set_xlim(xb_prev_lo, xb_prev_hi)
    ax_sc.set_ylim(xb_norm_lo, xb_norm_hi)
    _, _, _, img = ax_h2.hist2d(xb_prev_norm, xb_norm, bins=50)
    fig.colorbar(img, ax=ax_h2, label="counts")
    ax_h2.set_xlabel("xb_prev_norm")
    ax_h2.set_ylabel("xb_norm")
    ax_h2.set_title("2D histogram")
    ax_h2.set_xlim(xb_prev_lo, xb_prev_hi)
    ax_h2.set_ylim(xb_norm_lo, xb_norm_hi)
    fig.suptitle("Input data distribution (trimmed cells)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fptd_network_input_scatter_hist2d.png"), dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Compute quantiles of fixed inputs from trimmed data
    # ------------------------------------------------------------------
    f_quantiles       = np.percentile(X_trim[:, COL_F],       [10, 50, 90])
    xb_prev_quantiles = np.percentile(X_trim[:, COL_XB_PREV], [10, 50, 90])
    T_prev_quantiles  = np.percentile(X_trim[:, COL_T_PREV],  [10, 50, 90])

    # Grid range: 10th to 90th percentile of xb_norm and 1st to 99th percentile of alpha in trimmed data
    xb_norm_min, xb_norm_max = np.percentile(X_trim[:, COL_XB_NORM], [10, 90])
    alpha_min,   alpha_max   = np.percentile(X_trim[:, 2],            [1, 99])

    xb_norm_vals = np.linspace(xb_norm_min, xb_norm_max, args.grid_resolution)
    alpha_vals   = np.linspace(alpha_min,   alpha_max,   args.grid_resolution)

    log_xb_norm_vals = np.log(np.maximum(xb_norm_vals, 1e-30))
    log_alpha_vals   = np.log(np.maximum(alpha_vals,   1e-30))

    # 2D meshgrid
    xb_norm_2d, alpha_2d = np.meshgrid(xb_norm_vals, alpha_vals)  # each (R, R)
    R = args.grid_resolution
    xb_flat   = xb_norm_2d.ravel()   # (R*R,)
    alpha_flat = alpha_2d.ravel()     # (R*R,)

    # ------------------------------------------------------------------
    # 5. Load generalized-gamma network
    # ------------------------------------------------------------------
    gg_model_path  = os.path.join(args.outdir, "fptd_real_model.pt")
    gg_scaler_path = os.path.join(args.outdir, "fptd_real_scalers.npz")
    if not os.path.exists(gg_model_path) or not os.path.exists(gg_scaler_path):
        raise FileNotFoundError(
            f"Generalized-gamma model not found at {gg_model_path} / {gg_scaler_path}. "
            "Run train_fptd_real_data.py first."
        )

    ckpt_gg = torch.load(gg_model_path, map_location=device, weights_only=False)
    model_gg = MLP(
        in_dim=ckpt_gg.get("in_dim", 14),
        hidden_sizes=ckpt_gg.get("hidden_sizes", (64, 64)),
        head_hidden=ckpt_gg.get("head_hidden", 32),
        dropout=ckpt_gg.get("dropout", 0.0),
        out_dim=ckpt_gg.get("out_dim", 3),
    ).to(device)
    model_gg.load_state_dict(ckpt_gg["state_dict"])
    model_gg.eval()

    scalers_gg = np.load(gg_scaler_path)
    x_mean_gg  = scalers_gg["x_mean"].astype(np.float32)
    x_scale_gg = scalers_gg["x_scale"].astype(np.float32)
    y_mean_gg  = scalers_gg["y_mean"].astype(np.float32)
    y_scale_gg = scalers_gg["y_scale"].astype(np.float32)

    # ------------------------------------------------------------------
    # 5b. Export (X_bio, mu) dataset for trimmed cells
    # ------------------------------------------------------------------
    X_bio = X_trim[:, [COL_F, COL_XB_NORM, COL_ALPHA, COL_XB_PREV, COL_T_PREV]]
    # shape: (N_trim, 5), columns: [f, xb_norm, alpha, xb_prev_norm, T_prev]

    log_params_trim = run_network(
        model_gg, X_trim,
        x_mean_gg, x_scale_gg, y_mean_gg, y_scale_gg,
        device,
    )  # shape: (N_trim, 3) -> [log_a, log_c, log_scale]

    _, mean_T_trim, _, _, _, _, _, _, _, mode_T_trim = acs_to_interpretable(
        log_params_trim[:, 0],
        log_params_trim[:, 1],
        log_params_trim[:, 2],
    )

    df = pd.DataFrame(
        np.concatenate([X_bio, mean_T_trim[:, np.newaxis], mode_T_trim[:, np.newaxis]], axis=1),
        columns=["f", "xb_norm", "alpha", "xb_prev_norm", "T_prev", "mean_T", "mode_T"],
    )
    csv_path = os.path.join(args.outdir, "fptd_cells_mu_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved mu dataset: {csv_path}  ({len(df)} rows)")

    # ------------------------------------------------------------------
    # 6. Evaluate network on the grid for all combinations of fixed inputs
    # ------------------------------------------------------------------
    # output_maps[out_idx][i_xbprev][i_f][i_Tprev] = (R, R) array
    n_q = len(QUANTILE_LEVELS)  # 3
    output_maps = [
        [[[None] * n_q for _ in range(n_q)] for _ in range(n_q)]
        for _ in range(len(OUTPUT_NAMES))
    ]

    for i_xbprev, xb_prev_val in enumerate(xb_prev_quantiles):
        for i_f, f_val in enumerate(f_quantiles):
            for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                X_feat = build_14_features(
                    f_val, xb_flat, alpha_flat, xb_prev_val, T_prev_val,
                    args.alpha_cap,
                )
                log_params = run_network(
                    model_gg, X_feat,
                    x_mean_gg, x_scale_gg, y_mean_gg, y_scale_gg,
                    device,
                )  # (R*R, 3)
                for out_idx in range(len(OUTPUT_NAMES)):
                    output_maps[out_idx][i_xbprev][i_f][i_Tp] = (
                        log_params[:, out_idx].reshape(R, R)
                    )

    # ------------------------------------------------------------------
    # 6b. Transform to interpretable (mu, sigma2, p) parameterization
    # ------------------------------------------------------------------
    INTERP_NAMES = [
        r"$\mathrm{E}[\log T]$",                         # mu_log
        r"$\mathrm{E}[T]$",                              # mean_T
        r"$\mathrm{Var}[\log T]$",                       # sigma2
        r"$p = 1/\sqrt{c}$",                             # p
        r"$\mathrm{CV}^2[\log T] = \mathrm{Var}[\log T] / \mathrm{E}[\log T]^2$",   # cv2
        r"$\mathrm{CV}[\log T] = \sqrt{\mathrm{Var}[\log T]} / |\mathrm{E}[\log T]|$",  # cv
    ]
    INTERP_SLUGS = ["mu_log", "mean_T", "sigma2", "p", "cv2", "cv"]
    interp_maps = [
        [[[None] * n_q for _ in range(n_q)] for _ in range(n_q)]
        for _ in range(6)
    ]
    for i_xbprev in range(n_q):
        for i_f in range(n_q):
            for i_Tp in range(n_q):
                log_a_grid = output_maps[0][i_xbprev][i_f][i_Tp]
                log_c_grid = output_maps[1][i_xbprev][i_f][i_Tp]
                log_s_grid = output_maps[2][i_xbprev][i_f][i_Tp]
                mu_log, mean_T, sigma2, p, cv2, cv, var_T, cv2_T, cv_T, mode_T = acs_to_interpretable(log_a_grid, log_c_grid, log_s_grid)
                interp_maps[0][i_xbprev][i_f][i_Tp] = mu_log
                interp_maps[1][i_xbprev][i_f][i_Tp] = mean_T
                interp_maps[2][i_xbprev][i_f][i_Tp] = sigma2
                interp_maps[3][i_xbprev][i_f][i_Tp] = p
                interp_maps[4][i_xbprev][i_f][i_Tp] = cv2
                interp_maps[5][i_xbprev][i_f][i_Tp] = cv

    # ------------------------------------------------------------------
    # 6c. T-domain interpretable maps: E[T], Var[T], CV^2(T), CV(T)
    # ------------------------------------------------------------------
    T_INTERP_NAMES = [
        r"$\mathrm{E}[T]$",
        r"$\mathrm{Var}[T]$",
        r"$\mathrm{CV}^2[T] = \mathrm{Var}[T] / \mathrm{E}[T]^2$",
        r"$\mathrm{CV}[T] = \sqrt{\mathrm{Var}[T]} / \mathrm{E}[T]$",
    ]
    T_INTERP_SLUGS = ["mean_T", "var_T", "cv2_T", "cv_T"]
    t_interp_maps = [
        [[[None] * n_q for _ in range(n_q)] for _ in range(n_q)]
        for _ in range(4)
    ]
    for i_xbprev in range(n_q):
        for i_f in range(n_q):
            for i_Tp in range(n_q):
                log_a_grid = output_maps[0][i_xbprev][i_f][i_Tp]
                log_c_grid = output_maps[1][i_xbprev][i_f][i_Tp]
                log_s_grid = output_maps[2][i_xbprev][i_f][i_Tp]
                _, mean_T, _, _, _, _, var_T, cv2_T, cv_T, _ = acs_to_interpretable(
                    log_a_grid, log_c_grid, log_s_grid
                )
                t_interp_maps[0][i_xbprev][i_f][i_Tp] = mean_T
                t_interp_maps[1][i_xbprev][i_f][i_Tp] = var_T
                t_interp_maps[2][i_xbprev][i_f][i_Tp] = cv2_T
                t_interp_maps[3][i_xbprev][i_f][i_Tp] = cv_T

    # ------------------------------------------------------------------
    # 6d. Additional T-domain maps: E[T], Var[T], E[T]^2/Var[T]
    # ------------------------------------------------------------------
    T_EXTRA_NAMES = [
        r"$\mathrm{E}[T]$",
        r"$\mathrm{Var}[T]$",
        r"$\mathrm{E}[T]^2 / \mathrm{Var}[T]$",
    ]
    T_EXTRA_SLUGS = ["mean_T", "var_T", "mean2_over_var_T"]
    t_extra_maps = [
        [[[None] * n_q for _ in range(n_q)] for _ in range(n_q)]
        for _ in range(3)
    ]
    for i_xbprev in range(n_q):
        for i_f in range(n_q):
            for i_Tp in range(n_q):
                log_a_grid = output_maps[0][i_xbprev][i_f][i_Tp]
                log_c_grid = output_maps[1][i_xbprev][i_f][i_Tp]
                log_s_grid = output_maps[2][i_xbprev][i_f][i_Tp]
                _, mean_T, _, _, _, _, var_T, _, _, _ = acs_to_interpretable(
                    log_a_grid, log_c_grid, log_s_grid
                )
                mean2_over_var = mean_T**2 / np.maximum(var_T, 1e-30)
                t_extra_maps[0][i_xbprev][i_f][i_Tp] = mean_T
                t_extra_maps[1][i_xbprev][i_f][i_Tp] = var_T
                t_extra_maps[2][i_xbprev][i_f][i_Tp] = mean2_over_var

    # ------------------------------------------------------------------
    # 6e. Mode of T map: mode_T = s * max(a - 1/c, 0)^(1/c)
    # ------------------------------------------------------------------
    T_MODE_NAMES = [r"$\mathrm{mode}(T)$"]
    T_MODE_SLUGS = ["mode_T"]
    t_mode_maps = [
        [[[None] * n_q for _ in range(n_q)] for _ in range(n_q)]
        for _ in range(1)
    ]
    for i_xbprev in range(n_q):
        for i_f in range(n_q):
            for i_Tp in range(n_q):
                log_a_grid = output_maps[0][i_xbprev][i_f][i_Tp]
                log_c_grid = output_maps[1][i_xbprev][i_f][i_Tp]
                log_s_grid = output_maps[2][i_xbprev][i_f][i_Tp]
                *_, mode_T = acs_to_interpretable(
                    log_a_grid, log_c_grid, log_s_grid
                )
                t_mode_maps[0][i_xbprev][i_f][i_Tp] = mode_T

    # ------------------------------------------------------------------
    # 7. Compute shared color range per output (across all 27 subplots)
    # ------------------------------------------------------------------
    vmin_per_out = []
    vmax_per_out = []
    for out_idx in range(len(OUTPUT_NAMES)):
        all_vals = []
        for i_xbprev in range(n_q):
            for i_f in range(n_q):
                for i_Tp in range(n_q):
                    all_vals.append(output_maps[out_idx][i_xbprev][i_f][i_Tp])
        combined = np.concatenate([v.ravel() for v in all_vals])
        vmin_per_out.append(float(np.nanmin(combined)))
        vmax_per_out.append(float(np.nanmax(combined)))

    # ------------------------------------------------------------------
    # 7b. Compute shared color range for interpretable outputs
    # ------------------------------------------------------------------
    vmin_interp = []
    vmax_interp = []
    CV2_IDX = INTERP_SLUGS.index("cv2")
    CV_IDX  = INTERP_SLUGS.index("cv")
    for out_idx in range(6):
        all_vals = []
        for i_xbprev in range(n_q):
            for i_f in range(n_q):
                for i_Tp in range(n_q):
                    all_vals.append(interp_maps[out_idx][i_xbprev][i_f][i_Tp])
        combined = np.concatenate([v.ravel() for v in all_vals])
        finite_vals = combined[np.isfinite(combined)]
        if out_idx in (CV2_IDX, CV_IDX) and finite_vals.size > 0:
            vmin_interp.append(float(np.percentile(finite_vals, args.cv2_vmin_pct)))
            vmax_interp.append(float(np.percentile(finite_vals, args.cv2_vmax_pct)))
        else:
            vmin_interp.append(float(np.nanmin(combined)))
            vmax_interp.append(float(np.nanmax(combined)))

    # Compute log-safe color limits for cv2 and cv
    vmin_log_interp = [None] * 6
    vmax_log_interp = [None] * 6
    for out_idx in (CV2_IDX, CV_IDX):
        all_vals = []
        for i_xbprev in range(n_q):
            for i_f in range(n_q):
                for i_Tp in range(n_q):
                    all_vals.append(interp_maps[out_idx][i_xbprev][i_f][i_Tp])
        combined = np.concatenate([v.ravel() for v in all_vals])
        pos_vals = combined[np.isfinite(combined) & (combined > 0)]
        if pos_vals.size > 0:
            vmin_log_interp[out_idx] = float(np.percentile(pos_vals, args.cv2_vmin_pct))
            vmax_log_interp[out_idx] = float(np.percentile(pos_vals, args.cv2_vmax_pct))
        else:
            vmin_log_interp[out_idx] = 1e-4  # fallback
            vmax_log_interp[out_idx] = 1.0
    # Ensure strictly positive lower bound
    for out_idx in (CV2_IDX, CV_IDX):
        if vmin_log_interp[out_idx] is not None and vmin_log_interp[out_idx] <= 0:
            vmin_log_interp[out_idx] = LOG_SCALE_MIN_VALUE

    # ------------------------------------------------------------------
    # 7c. Compute shared color range for T-domain interpretable outputs
    # ------------------------------------------------------------------
    vmin_t_interp = []
    vmax_t_interp = []
    T_CV2_IDX = T_INTERP_SLUGS.index("cv2_T")
    T_CV_IDX  = T_INTERP_SLUGS.index("cv_T")
    for out_idx in range(4):
        all_vals = []
        for i_xbprev in range(n_q):
            for i_f in range(n_q):
                for i_Tp in range(n_q):
                    all_vals.append(t_interp_maps[out_idx][i_xbprev][i_f][i_Tp])
        combined = np.concatenate([v.ravel() for v in all_vals])
        finite_vals = combined[np.isfinite(combined)]
        if out_idx in (T_CV2_IDX, T_CV_IDX) and finite_vals.size > 0:
            vmin_t_interp.append(float(np.percentile(finite_vals, args.cv2_vmin_pct)))
            vmax_t_interp.append(float(np.percentile(finite_vals, args.cv2_vmax_pct)))
        else:
            vmin_t_interp.append(float(np.nanmin(combined)))
            vmax_t_interp.append(float(np.nanmax(combined)))

    # Compute log-safe color limits for cv2_T and cv_T
    vmin_log_t_interp = [None] * 4
    vmax_log_t_interp = [None] * 4
    for out_idx in (T_CV2_IDX, T_CV_IDX):
        all_vals = []
        for i_xbprev in range(n_q):
            for i_f in range(n_q):
                for i_Tp in range(n_q):
                    all_vals.append(t_interp_maps[out_idx][i_xbprev][i_f][i_Tp])
        combined = np.concatenate([v.ravel() for v in all_vals])
        pos_vals = combined[np.isfinite(combined) & (combined > 0)]
        if pos_vals.size > 0:
            vmin_log_t_interp[out_idx] = float(np.percentile(pos_vals, args.cv2_vmin_pct))
            vmax_log_t_interp[out_idx] = float(np.percentile(pos_vals, args.cv2_vmax_pct))
        else:
            vmin_log_t_interp[out_idx] = 1e-4
            vmax_log_t_interp[out_idx] = 1.0
    for out_idx in (T_CV2_IDX, T_CV_IDX):
        if vmin_log_t_interp[out_idx] is not None and vmin_log_t_interp[out_idx] <= 0:
            vmin_log_t_interp[out_idx] = LOG_SCALE_MIN_VALUE

    # ------------------------------------------------------------------
    # 7d. Compute shared color range for extra T-domain outputs
    # ------------------------------------------------------------------
    vmin_t_extra = []
    vmax_t_extra = []
    for out_idx in range(3):
        all_vals = []
        for i_xbprev in range(n_q):
            for i_f in range(n_q):
                for i_Tp in range(n_q):
                    all_vals.append(t_extra_maps[out_idx][i_xbprev][i_f][i_Tp])
        combined = np.concatenate([v.ravel() for v in all_vals])
        finite_vals = combined[np.isfinite(combined)]
        vmin_t_extra.append(float(np.nanmin(combined)))
        vmax_t_extra.append(float(np.nanmax(combined)))

    # ------------------------------------------------------------------
    # 7e. Compute shared color range for mode_T
    # ------------------------------------------------------------------
    vmin_t_mode = []
    vmax_t_mode = []
    for out_idx in range(1):
        all_vals = []
        for i_xbprev in range(n_q):
            for i_f in range(n_q):
                for i_Tp in range(n_q):
                    all_vals.append(t_mode_maps[out_idx][i_xbprev][i_f][i_Tp])
        combined = np.concatenate([v.ravel() for v in all_vals])
        vmin_t_mode.append(float(np.nanmin(combined)))
        vmax_t_mode.append(float(np.nanmax(combined)))

    # ------------------------------------------------------------------
    # 8. Plot and save figures
    # ------------------------------------------------------------------
    for out_idx, out_name in enumerate(OUTPUT_NAMES):
        vmin = vmin_per_out[out_idx]
        vmax = vmax_per_out[out_idx]

        for i_xbprev, xb_prev_val in enumerate(xb_prev_quantiles):
            # ----------------------------------------------------------
            # 8a. Heatmap figure with contour overlay
            # ----------------------------------------------------------
            fig, axes = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes[i_f, i_Tp]
                    Z = output_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        xb_norm_vals, alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            # Single shared colorbar
            fig.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax = fig.add_axes([0.91, 0.1, 0.02, 0.8])
            fig.colorbar(pcm, cax=cbar_ax, label=out_name)

            fname = (
                f"fptd_network_{out_name}_xbprev_q{i_xbprev+1}"
                f"_{QUANTILE_LABELS[i_xbprev].replace('%','pct')}.png"
            )
            fpath = os.path.join(args.outdir, fname)
            fig.savefig(fpath, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {fpath}")

            # ----------------------------------------------------------
            # Log-axis version of heatmap figure above
            # ----------------------------------------------------------
            fig_la, axes_la = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_la[i_f, i_Tp]
                    Z = output_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig_la.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_la = fig_la.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_la.colorbar(pcm, cax=cbar_ax_la, label=out_name)

            fpath_la = fpath.replace(".png", "_logaxes.png")
            fig_la.savefig(fpath_la, dpi=120, bbox_inches="tight")
            plt.close(fig_la)
            print(f"Saved: {fpath_la}")

            # ----------------------------------------------------------
            # 8b. Contour-only figure (contourf + contour overlay)
            # ----------------------------------------------------------
            fig_c, axes_c = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_c[i_f, i_Tp]
                    Z = output_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last = cf

            fig_c.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            # Single shared colorbar
            fig_c.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_c = fig_c.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_c.colorbar(cf_last, cax=cbar_ax_c, label=out_name)

            label = QUANTILE_LABELS[i_xbprev].replace('%', 'pct')
            fname_c = (
                f"fptd_network_{out_name}_xbprev_q{i_xbprev+1}"
                f"_{label}_contour.png"
            )
            fpath_c = os.path.join(args.outdir, fname_c)
            fig_c.savefig(fpath_c, dpi=120, bbox_inches="tight")
            plt.close(fig_c)
            print(f"Saved: {fpath_c}")

            # ----------------------------------------------------------
            # Log-axis version of contour-only figure above
            # ----------------------------------------------------------
            fig_lac, axes_lac = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last_lac = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_lac[i_f, i_Tp]
                    Z = output_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last_lac = cf

            fig_lac.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_lac.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_lac = fig_lac.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_lac.colorbar(cf_last_lac, cax=cbar_ax_lac, label=out_name)

            fpath_lac = fpath_c.replace(".png", "_logaxes.png")
            fig_lac.savefig(fpath_lac, dpi=120, bbox_inches="tight")
            plt.close(fig_lac)
            print(f"Saved: {fpath_lac}")

    # ------------------------------------------------------------------
    # 8b. Plot and save figures for interpretable (mu, sigma2, p) outputs
    # ------------------------------------------------------------------
    for out_idx, out_name in enumerate(INTERP_NAMES):
        out_slug = INTERP_SLUGS[out_idx]
        vmin = vmin_interp[out_idx]
        vmax = vmax_interp[out_idx]

        for i_xbprev, xb_prev_val in enumerate(xb_prev_quantiles):
            # ----------------------------------------------------------
            # 8b-i. Heatmap figure with contour overlay
            # ----------------------------------------------------------
            fig, axes = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes[i_f, i_Tp]
                    Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        xb_norm_vals, alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            # Single shared colorbar
            fig.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax = fig.add_axes([0.91, 0.1, 0.02, 0.8])
            fig.colorbar(pcm, cax=cbar_ax, label=out_name)

            fname = (
                f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                f"_{QUANTILE_LABELS[i_xbprev].replace('%','pct')}.png"
            )
            fpath = os.path.join(args.outdir, fname)
            fig.savefig(fpath, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {fpath}")

            # ----------------------------------------------------------
            # Log-axis version of heatmap figure above
            # ----------------------------------------------------------
            fig_la, axes_la = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_la[i_f, i_Tp]
                    Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig_la.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_la = fig_la.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_la.colorbar(pcm, cax=cbar_ax_la, label=out_name)

            fpath_la = fpath.replace(".png", "_logaxes.png")
            fig_la.savefig(fpath_la, dpi=120, bbox_inches="tight")
            plt.close(fig_la)
            print(f"Saved: {fpath_la}")

            # ----------------------------------------------------------
            # 8b-ii. Contour-only figure (contourf + contour overlay)
            # ----------------------------------------------------------
            fig_c, axes_c = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_c[i_f, i_Tp]
                    Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last = cf

            fig_c.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            # Single shared colorbar
            fig_c.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_c = fig_c.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_c.colorbar(cf_last, cax=cbar_ax_c, label=out_name)

            label = QUANTILE_LABELS[i_xbprev].replace('%', 'pct')
            fname_c = (
                f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                f"_{label}_contour.png"
            )
            fpath_c = os.path.join(args.outdir, fname_c)
            fig_c.savefig(fpath_c, dpi=120, bbox_inches="tight")
            plt.close(fig_c)
            print(f"Saved: {fpath_c}")

            # ----------------------------------------------------------
            # Log-axis version of contour-only figure above
            # ----------------------------------------------------------
            fig_lac, axes_lac = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last_lac = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_lac[i_f, i_Tp]
                    Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last_lac = cf

            fig_lac.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_lac.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_lac = fig_lac.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_lac.colorbar(cf_last_lac, cax=cbar_ax_lac, label=out_name)

            fpath_lac = fpath_c.replace(".png", "_logaxes.png")
            fig_lac.savefig(fpath_lac, dpi=120, bbox_inches="tight")
            plt.close(fig_lac)
            print(f"Saved: {fpath_lac}")

            # ----------------------------------------------------------
            # 8b-iii. Log-scale heatmap figure (only for cv2 and cv)
            # ----------------------------------------------------------
            if out_idx in (CV2_IDX, CV_IDX):
                vmin_log = vmin_log_interp[out_idx]
                vmax_log = vmax_log_interp[out_idx]
                log_norm = LogNorm(vmin=vmin_log, vmax=vmax_log)
                log_levels = np.logspace(
                    np.log10(vmin_log), np.log10(vmax_log), N_CONTOUR_LEVELS
                )

                fig_log, axes_log = plt.subplots(n_q, n_q, figsize=(14, 12))
                pcm_log_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_log[i_f, i_Tp]
                        Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        pcm_log = ax.pcolormesh(
                            xb_norm_vals, alpha_vals, Z_pos,
                            norm=log_norm,
                            cmap="viridis", shading="auto",
                        )
                        cs_log = ax.contour(
                            xb_norm_vals, alpha_vals, Z_pos,
                            levels=log_levels,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("xb_norm")
                        ax.set_ylabel("alpha")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        pcm_log_last = pcm_log

                fig_log.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_log.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_log = fig_log.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_log.colorbar(pcm_log_last, cax=cbar_ax_log, label=out_name)

                fname_log = (
                    f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                    f"_{label}_logcbar.png"
                )
                fpath_log = os.path.join(args.outdir, fname_log)
                fig_log.savefig(fpath_log, dpi=120, bbox_inches="tight")
                plt.close(fig_log)
                print(f"Saved: {fpath_log}")

                # ----------------------------------------------------------
                # Log-axis version of log-scale heatmap figure above
                # ----------------------------------------------------------
                fig_log_la, axes_log_la = plt.subplots(n_q, n_q, figsize=(14, 12))
                pcm_log_la_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_log_la[i_f, i_Tp]
                        Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        pcm_log_la = ax.pcolormesh(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            norm=log_norm,
                            cmap="viridis", shading="auto",
                        )
                        cs_log = ax.contour(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            levels=log_levels,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("log(xb_norm)")
                        ax.set_ylabel("log(alpha)")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        pcm_log_la_last = pcm_log_la

                fig_log_la.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_log_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_log_la = fig_log_la.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_log_la.colorbar(pcm_log_la_last, cax=cbar_ax_log_la, label=out_name)

                fpath_log_la = fpath_log.replace(".png", "_logaxes.png")
                fig_log_la.savefig(fpath_log_la, dpi=120, bbox_inches="tight")
                plt.close(fig_log_la)
                print(f"Saved: {fpath_log_la}")

                # ----------------------------------------------------------
                # 8b-iv. Log-scale contour-only figure (only for cv2 and cv)
                # ----------------------------------------------------------
                levels_edges_log = np.logspace(
                    np.log10(vmin_log), np.log10(vmax_log), N_CONTOUR_LEVELS + 1
                )

                fig_lc, axes_lc = plt.subplots(n_q, n_q, figsize=(14, 12))
                cf_log_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_lc[i_f, i_Tp]
                        Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        cf_log = ax.contourf(
                            xb_norm_vals, alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            norm=log_norm,
                            cmap="viridis",
                        )
                        cs_log = ax.contour(
                            xb_norm_vals, alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("xb_norm")
                        ax.set_ylabel("alpha")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        cf_log_last = cf_log

                fig_lc.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_lc.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_lc = fig_lc.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_lc.colorbar(cf_log_last, cax=cbar_ax_lc, label=out_name)

                fname_lc = (
                    f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                    f"_{label}_logcbar_contour.png"
                )
                fpath_lc = os.path.join(args.outdir, fname_lc)
                fig_lc.savefig(fpath_lc, dpi=120, bbox_inches="tight")
                plt.close(fig_lc)
                print(f"Saved: {fpath_lc}")

                # ----------------------------------------------------------
                # Log-axis version of log-scale contour-only figure above
                # ----------------------------------------------------------
                fig_lc_la, axes_lc_la = plt.subplots(n_q, n_q, figsize=(14, 12))
                cf_log_la_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_lc_la[i_f, i_Tp]
                        Z = interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        cf_log_la = ax.contourf(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            norm=log_norm,
                            cmap="viridis",
                        )
                        cs_log = ax.contour(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("log(xb_norm)")
                        ax.set_ylabel("log(alpha)")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        cf_log_la_last = cf_log_la

                fig_lc_la.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_lc_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_lc_la = fig_lc_la.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_lc_la.colorbar(cf_log_la_last, cax=cbar_ax_lc_la, label=out_name)

                fpath_lc_la = fpath_lc.replace(".png", "_logaxes.png")
                fig_lc_la.savefig(fpath_lc_la, dpi=120, bbox_inches="tight")
                plt.close(fig_lc_la)
                print(f"Saved: {fpath_lc_la}")

    # ------------------------------------------------------------------
    # 8c. Plot and save figures for T-domain interpretable outputs
    #     (E[T], Var[T], CV^2(T), CV(T))
    # ------------------------------------------------------------------
    for out_idx, out_name in enumerate(T_INTERP_NAMES):
        out_slug = T_INTERP_SLUGS[out_idx]
        vmin = vmin_t_interp[out_idx]
        vmax = vmax_t_interp[out_idx]

        for i_xbprev, xb_prev_val in enumerate(xb_prev_quantiles):
            # ----------------------------------------------------------
            # 8c-i. Heatmap figure with contour overlay
            # ----------------------------------------------------------
            fig, axes = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes[i_f, i_Tp]
                    Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        xb_norm_vals, alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax = fig.add_axes([0.91, 0.1, 0.02, 0.8])
            fig.colorbar(pcm, cax=cbar_ax, label=out_name)

            fname = (
                f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                f"_{QUANTILE_LABELS[i_xbprev].replace('%','pct')}.png"
            )
            fpath = os.path.join(args.outdir, fname)
            fig.savefig(fpath, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {fpath}")

            # ----------------------------------------------------------
            # Log-axis version of heatmap figure above
            # ----------------------------------------------------------
            fig_la, axes_la = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_la[i_f, i_Tp]
                    Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig_la.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_la = fig_la.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_la.colorbar(pcm, cax=cbar_ax_la, label=out_name)

            fpath_la = fpath.replace(".png", "_logaxes.png")
            fig_la.savefig(fpath_la, dpi=120, bbox_inches="tight")
            plt.close(fig_la)
            print(f"Saved: {fpath_la}")

            # ----------------------------------------------------------
            # 8c-ii. Contour-only figure
            # ----------------------------------------------------------
            fig_c, axes_c = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_c[i_f, i_Tp]
                    Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last = cf

            fig_c.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_c.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_c = fig_c.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_c.colorbar(cf_last, cax=cbar_ax_c, label=out_name)

            label = QUANTILE_LABELS[i_xbprev].replace('%', 'pct')
            fname_c = (
                f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                f"_{label}_contour.png"
            )
            fpath_c = os.path.join(args.outdir, fname_c)
            fig_c.savefig(fpath_c, dpi=120, bbox_inches="tight")
            plt.close(fig_c)
            print(f"Saved: {fpath_c}")

            # ----------------------------------------------------------
            # Log-axis version of contour-only figure above
            # ----------------------------------------------------------
            fig_lac, axes_lac = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last_lac = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_lac[i_f, i_Tp]
                    Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last_lac = cf

            fig_lac.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_lac.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_lac = fig_lac.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_lac.colorbar(cf_last_lac, cax=cbar_ax_lac, label=out_name)

            fpath_lac = fpath_c.replace(".png", "_logaxes.png")
            fig_lac.savefig(fpath_lac, dpi=120, bbox_inches="tight")
            plt.close(fig_lac)
            print(f"Saved: {fpath_lac}")

            # ----------------------------------------------------------
            # 8c-iii. Log-scale heatmap figure (only for cv2_T and cv_T)
            # ----------------------------------------------------------
            if out_idx in (T_CV2_IDX, T_CV_IDX):
                vmin_log = vmin_log_t_interp[out_idx]
                vmax_log = vmax_log_t_interp[out_idx]
                log_norm = LogNorm(vmin=vmin_log, vmax=vmax_log)
                log_levels = np.logspace(
                    np.log10(vmin_log), np.log10(vmax_log), N_CONTOUR_LEVELS
                )

                fig_log, axes_log = plt.subplots(n_q, n_q, figsize=(14, 12))
                pcm_log_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_log[i_f, i_Tp]
                        Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        pcm_log = ax.pcolormesh(
                            xb_norm_vals, alpha_vals, Z_pos,
                            norm=log_norm,
                            cmap="viridis", shading="auto",
                        )
                        cs_log = ax.contour(
                            xb_norm_vals, alpha_vals, Z_pos,
                            levels=log_levels,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("xb_norm")
                        ax.set_ylabel("alpha")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        pcm_log_last = pcm_log

                fig_log.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_log.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_log = fig_log.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_log.colorbar(pcm_log_last, cax=cbar_ax_log, label=out_name)

                fname_log = (
                    f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                    f"_{label}_logcbar.png"
                )
                fpath_log = os.path.join(args.outdir, fname_log)
                fig_log.savefig(fpath_log, dpi=120, bbox_inches="tight")
                plt.close(fig_log)
                print(f"Saved: {fpath_log}")

                # ----------------------------------------------------------
                # Log-axis version of log-scale heatmap figure above
                # ----------------------------------------------------------
                fig_log_la, axes_log_la = plt.subplots(n_q, n_q, figsize=(14, 12))
                pcm_log_la_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_log_la[i_f, i_Tp]
                        Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        pcm_log_la = ax.pcolormesh(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            norm=log_norm,
                            cmap="viridis", shading="auto",
                        )
                        cs_log = ax.contour(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            levels=log_levels,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("log(xb_norm)")
                        ax.set_ylabel("log(alpha)")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        pcm_log_la_last = pcm_log_la

                fig_log_la.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_log_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_log_la = fig_log_la.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_log_la.colorbar(pcm_log_la_last, cax=cbar_ax_log_la, label=out_name)

                fpath_log_la = fpath_log.replace(".png", "_logaxes.png")
                fig_log_la.savefig(fpath_log_la, dpi=120, bbox_inches="tight")
                plt.close(fig_log_la)
                print(f"Saved: {fpath_log_la}")

                # ----------------------------------------------------------
                # 8c-iv. Log-scale contour-only figure (only for cv2_T and cv_T)
                # ----------------------------------------------------------
                levels_edges_log = np.logspace(
                    np.log10(vmin_log), np.log10(vmax_log), N_CONTOUR_LEVELS + 1
                )

                fig_lc, axes_lc = plt.subplots(n_q, n_q, figsize=(14, 12))
                cf_log_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_lc[i_f, i_Tp]
                        Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        cf_log = ax.contourf(
                            xb_norm_vals, alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            norm=log_norm,
                            cmap="viridis",
                        )
                        cs_log = ax.contour(
                            xb_norm_vals, alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("xb_norm")
                        ax.set_ylabel("alpha")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        cf_log_last = cf_log

                fig_lc.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_lc.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_lc = fig_lc.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_lc.colorbar(cf_log_last, cax=cbar_ax_lc, label=out_name)

                fname_lc = (
                    f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                    f"_{label}_logcbar_contour.png"
                )
                fpath_lc = os.path.join(args.outdir, fname_lc)
                fig_lc.savefig(fpath_lc, dpi=120, bbox_inches="tight")
                plt.close(fig_lc)
                print(f"Saved: {fpath_lc}")

                # ----------------------------------------------------------
                # Log-axis version of log-scale contour-only figure above
                # ----------------------------------------------------------
                fig_lc_la, axes_lc_la = plt.subplots(n_q, n_q, figsize=(14, 12))
                cf_log_la_last = None
                for i_f, f_val in enumerate(f_quantiles):
                    for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                        ax = axes_lc_la[i_f, i_Tp]
                        Z = t_interp_maps[out_idx][i_xbprev][i_f][i_Tp]
                        Z_pos = np.clip(Z, max(vmin_log, LOG_SCALE_MIN_VALUE), vmax_log)
                        cf_log_la = ax.contourf(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            norm=log_norm,
                            cmap="viridis",
                        )
                        cs_log = ax.contour(
                            log_xb_norm_vals, log_alpha_vals, Z_pos,
                            levels=levels_edges_log,
                            colors="white", linewidths=0.8,
                        )
                        ax.clabel(cs_log, inline=True, fontsize=6, fmt="%.2g")
                        ax.set_xlabel("log(xb_norm)")
                        ax.set_ylabel("log(alpha)")
                        ax.set_title(
                            f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                            f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                        )
                        cf_log_la_last = cf_log_la

                fig_lc_la.suptitle(
                    f"Network output: {out_name}  |  "
                    f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)"
                    f"  [log colorbar]",
                    fontsize=13,
                )

                fig_lc_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
                cbar_ax_lc_la = fig_lc_la.add_axes([0.91, 0.1, 0.02, 0.8])
                fig_lc_la.colorbar(cf_log_la_last, cax=cbar_ax_lc_la, label=out_name)

                fpath_lc_la = fpath_lc.replace(".png", "_logaxes.png")
                fig_lc_la.savefig(fpath_lc_la, dpi=120, bbox_inches="tight")
                plt.close(fig_lc_la)
                print(f"Saved: {fpath_lc_la}")

    # ------------------------------------------------------------------
    # 8d. Plot and save figures for extra T-domain outputs
    #     (E[T], Var[T], E[T]^2/Var[T])
    # ------------------------------------------------------------------
    for out_idx, out_name in enumerate(T_EXTRA_NAMES):
        out_slug = T_EXTRA_SLUGS[out_idx]
        vmin = vmin_t_extra[out_idx]
        vmax = vmax_t_extra[out_idx]

        for i_xbprev, xb_prev_val in enumerate(xb_prev_quantiles):
            label = QUANTILE_LABELS[i_xbprev].replace('%', 'pct')

            # ----------------------------------------------------------
            # 8d-i. Heatmap figure with contour overlay
            # ----------------------------------------------------------
            fig, axes = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes[i_f, i_Tp]
                    Z = t_extra_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        xb_norm_vals, alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax = fig.add_axes([0.91, 0.1, 0.02, 0.8])
            fig.colorbar(pcm, cax=cbar_ax, label=out_name)

            fname = (
                f"fptd_network_{out_slug}_extra_xbprev_q{i_xbprev+1}"
                f"_{label}.png"
            )
            fpath = os.path.join(args.outdir, fname)
            fig.savefig(fpath, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {fpath}")

            # ----------------------------------------------------------
            # Log-axis version of heatmap figure above
            # ----------------------------------------------------------
            fig_la, axes_la = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_la[i_f, i_Tp]
                    Z = t_extra_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig_la.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_la = fig_la.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_la.colorbar(pcm, cax=cbar_ax_la, label=out_name)

            fpath_la = fpath.replace(".png", "_logaxes.png")
            fig_la.savefig(fpath_la, dpi=120, bbox_inches="tight")
            plt.close(fig_la)
            print(f"Saved: {fpath_la}")

            # ----------------------------------------------------------
            # 8d-ii. Contour-only figure
            # ----------------------------------------------------------
            fig_c, axes_c = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_c[i_f, i_Tp]
                    Z = t_extra_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last = cf

            fig_c.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_c.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_c = fig_c.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_c.colorbar(cf_last, cax=cbar_ax_c, label=out_name)

            fname_c = (
                f"fptd_network_{out_slug}_extra_xbprev_q{i_xbprev+1}"
                f"_{label}_contour.png"
            )
            fpath_c = os.path.join(args.outdir, fname_c)
            fig_c.savefig(fpath_c, dpi=120, bbox_inches="tight")
            plt.close(fig_c)
            print(f"Saved: {fpath_c}")

            # ----------------------------------------------------------
            # Log-axis version of contour-only figure above
            # ----------------------------------------------------------
            fig_lac, axes_lac = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last_lac = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_lac[i_f, i_Tp]
                    Z = t_extra_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last_lac = cf

            fig_lac.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_lac.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_lac = fig_lac.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_lac.colorbar(cf_last_lac, cax=cbar_ax_lac, label=out_name)

            fpath_lac = fpath_c.replace(".png", "_logaxes.png")
            fig_lac.savefig(fpath_lac, dpi=120, bbox_inches="tight")
            plt.close(fig_lac)
            print(f"Saved: {fpath_lac}")

    # ------------------------------------------------------------------
    # 8e. Plot and save figures for mode of T
    #     (mode_T = s * max(a - 1/c, 0)^(1/c))
    # ------------------------------------------------------------------
    for out_idx, out_name in enumerate(T_MODE_NAMES):
        out_slug = T_MODE_SLUGS[out_idx]
        vmin = vmin_t_mode[out_idx]
        vmax = vmax_t_mode[out_idx]

        for i_xbprev, xb_prev_val in enumerate(xb_prev_quantiles):
            label = QUANTILE_LABELS[i_xbprev].replace('%', 'pct')

            # ----------------------------------------------------------
            # 8e-i. Heatmap figure with contour overlay
            # ----------------------------------------------------------
            fig, axes = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes[i_f, i_Tp]
                    Z = t_mode_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        xb_norm_vals, alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax = fig.add_axes([0.91, 0.1, 0.02, 0.8])
            fig.colorbar(pcm, cax=cbar_ax, label=out_name)

            fname = (
                f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                f"_{label}.png"
            )
            fpath = os.path.join(args.outdir, fname)
            fig.savefig(fpath, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {fpath}")

            # ----------------------------------------------------------
            # Log-axis version of heatmap figure above
            # ----------------------------------------------------------
            fig_la, axes_la = plt.subplots(n_q, n_q, figsize=(14, 12))

            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_la[i_f, i_Tp]
                    Z = t_mode_maps[out_idx][i_xbprev][i_f][i_Tp]
                    pcm = ax.pcolormesh(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis", shading="auto",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=N_CONTOUR_LEVELS,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )

            fig_la.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_la.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_la = fig_la.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_la.colorbar(pcm, cax=cbar_ax_la, label=out_name)

            fpath_la = fpath.replace(".png", "_logaxes.png")
            fig_la.savefig(fpath_la, dpi=120, bbox_inches="tight")
            plt.close(fig_la)
            print(f"Saved: {fpath_la}")

            # ----------------------------------------------------------
            # 8e-ii. Contour-only figure
            # ----------------------------------------------------------
            fig_c, axes_c = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_c[i_f, i_Tp]
                    Z = t_mode_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        xb_norm_vals, alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("xb_norm")
                    ax.set_ylabel("alpha")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last = cf

            fig_c.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_c.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_c = fig_c.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_c.colorbar(cf_last, cax=cbar_ax_c, label=out_name)

            fname_c = (
                f"fptd_network_{out_slug}_xbprev_q{i_xbprev+1}"
                f"_{label}_contour.png"
            )
            fpath_c = os.path.join(args.outdir, fname_c)
            fig_c.savefig(fpath_c, dpi=120, bbox_inches="tight")
            plt.close(fig_c)
            print(f"Saved: {fpath_c}")

            # ----------------------------------------------------------
            # Log-axis version of contour-only figure above
            # ----------------------------------------------------------
            fig_lac, axes_lac = plt.subplots(n_q, n_q, figsize=(14, 12))

            cf_last_lac = None
            for i_f, f_val in enumerate(f_quantiles):
                for i_Tp, T_prev_val in enumerate(T_prev_quantiles):
                    ax = axes_lac[i_f, i_Tp]
                    Z = t_mode_maps[out_idx][i_xbprev][i_f][i_Tp]
                    levels_edges = np.linspace(vmin, vmax, N_CONTOUR_LEVELS + 1)
                    cf = ax.contourf(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        vmin=vmin, vmax=vmax,
                        cmap="viridis",
                    )
                    cs = ax.contour(
                        log_xb_norm_vals, log_alpha_vals, Z,
                        levels=levels_edges,
                        colors="white", linewidths=0.8,
                    )
                    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
                    ax.set_xlabel("log(xb_norm)")
                    ax.set_ylabel("log(alpha)")
                    ax.set_title(
                        f"f={f_val:.3g}, T_prev={T_prev_val:.3g}\n"
                        f"(f:{QUANTILE_LABELS[i_f]}, T_prev:{QUANTILE_LABELS[i_Tp]})"
                    )
                    cf_last_lac = cf

            fig_lac.suptitle(
                f"Network output: {out_name}  |  "
                f"xb_prev_norm={xb_prev_val:.3g} ({QUANTILE_LABELS[i_xbprev]} quantile)",
                fontsize=13,
            )

            fig_lac.subplots_adjust(right=0.88, hspace=0.45, wspace=0.35)
            cbar_ax_lac = fig_lac.add_axes([0.91, 0.1, 0.02, 0.8])
            fig_lac.colorbar(cf_last_lac, cax=cbar_ax_lac, label=out_name)

            fpath_lac = fpath_c.replace(".png", "_logaxes.png")
            fig_lac.savefig(fpath_lac, dpi=120, bbox_inches="tight")
            plt.close(fig_lac)
            print(f"Saved: {fpath_lac}")

    print("All figures saved.")


def main():
    parser = argparse.ArgumentParser(description="Visualize the generalized-gamma FPTD network as a function of its basic inputs.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Paths to dataset files (same format as train_fptd_real_data.py).")
    parser.add_argument("--outdir", default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net", required=False, help="Directory containing trained model checkpoints and where figures are saved.")
    parser.add_argument("--alpha_cap", type=float, default=50.0, help="Upper bound for clipping alpha_prev (default: 50.0).")
    parser.add_argument("--trim_keep_frac", type=float, default=0.85, help="Fraction of cells to retain after trimming by log-normal LL (default: 0.85).")
    parser.add_argument("--grid_resolution", type=int, default=100, help="Number of grid points along each axis of the 2D (xb_norm × alpha) grid (default: 100).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--cv2_vmin_pct",
        type=float,
        default=5.0,
        help="Lower percentile for clipping the cv2 colorbar range (default: 5.0).",
    )
    parser.add_argument(
        "--cv2_vmax_pct",
        type=float,
        default=95.0,
        help="Upper percentile for clipping the cv2 colorbar range (default: 95.0).",
    )
    args = parser.parse_args()
    if not (0.0 <= args.cv2_vmin_pct < args.cv2_vmax_pct <= 100.0):
        parser.error("--cv2_vmin_pct must be in [0, 100) and strictly less than --cv2_vmax_pct which must be in (0, 100].")
    visualize(args)


if __name__ == "__main__":
    main()
