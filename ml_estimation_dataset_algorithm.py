#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ml_estimation_dataset_algorithm.py

Algorithmic and computational functions for dataset-level MLE of division mechanisms.
Extracted from ml_estimation_dataset.py.
"""

import itertools
import json
import math
import os
import pickle
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn

# Use float64 for numerical robustness
torch.set_default_dtype(torch.float64)


# ----------------------------------------
# Module-level helpers
# ----------------------------------------
def _safe_name(s: str) -> str:
    """Return a filesystem-safe version of s (replace non-alphanumeric chars with _)."""
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))
def per_cell_contribs_for_lineage(
    hyp: str,
    lin: dict,
    surrogate: "SurrogateGengamma",
    mu: float,
    tau: float,
    sigma: float,
    include_initial: bool = True,
) -> np.ndarray:
    """
    Per-cycle LL contributions for a SINGLE lineage under a given hypothesis hyp,
    using dataset-level (mu,tau,sigma).

    contrib[0]  = initial Normal logpdf term (if include_initial=True)
    contrib[1:] = per-cycle FPT generalized-gamma logpdf terms for k=1..end

    Mirrors the decomposition used in ml_estimation.py's per-cell routines. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    """
    xb = lin["xb"]; xd = lin["xd"]; T = lin["T"]; alpha = lin["alpha"]; delta = lin["delta"]
    dtype = torch.get_default_dtype()
    device = xb.device

    mu_t  = torch.tensor(mu, device=device, dtype=dtype)
    tau_t = torch.tensor(tau, device=device, dtype=dtype)
    sig_t = torch.tensor(sigma, device=device, dtype=dtype)

    # initial term
    y0  = xd[0] if hyp == "sizer" else delta[0]
    ll0 = normal_logpdf(y0, mu_t, sig_t)

    # FPT terms for cycles 1..end
    u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
    xb_k    = xb[1:]
    alpha_k = alpha[1:]
    Tk      = T[1:]

    if Tk.numel() == 0:
        contrib = ll0.view(1) if include_initial else torch.empty((0,), device=device, dtype=dtype)
        return contrib.detach().cpu().numpy()

    eps = 1e-12
    feats = torch.stack(
        [
            u0_prev,
            xb_k,
            alpha_k,
            mu_t.expand_as(u0_prev),
            sig_t.expand_as(u0_prev),
            tau_t.expand_as(u0_prev),
            torch.log(torch.clamp(u0_prev, min=eps)),
            torch.log(torch.clamp(xb_k, min=eps)),
            torch.log(torch.clamp(alpha_k, min=eps)),
            torch.log(torch.clamp(mu_t.expand_as(u0_prev), min=eps)),
            torch.log(torch.clamp(sig_t.expand_as(u0_prev), min=eps)),
            torch.log(torch.clamp(tau_t.expand_as(u0_prev), min=eps)),
        ],
        dim=1,
    )

    with torch.no_grad():
        Xs = (feats - surrogate.x_mean) / surrogate.x_scale
        Yhat_s = surrogate.model(Xs)
        Yhat = Yhat_s * surrogate.y_scale + surrogate.y_mean

        log_a = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_c = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        log_scale = torch.clamp(Yhat[:, 2], -12.0, 12.0)

        a = torch.exp(log_a)
        c = torch.exp(log_c)
        scale = torch.exp(log_scale)

        ll_fpt = gengamma_logpdf(Tk, a, c, scale)

        if include_initial:
            contrib = torch.cat([ll0.view(1), ll_fpt], dim=0)
        else:
            contrib = ll_fpt

        contrib = torch.where(
            torch.isfinite(contrib),
            contrib,
            torch.tensor(-1e30, device=contrib.device, dtype=contrib.dtype),
        )

    return contrib.detach().cpu().numpy()


def compute_per_cell_arrays_for_dataset(
    ds_path: str,
    theta_sizer: tuple[float, float, float],
    theta_adder: tuple[float, float, float],
    sur_sizer: "SurrogateGengamma",
    sur_adder: "SurrogateGengamma",
    device: str = "cpu",
    alpha_cap: float = 50.0,
    include_initial_sizer_adder: bool = False,
    include_initial_ratio: bool = True,
    max_cells: int | None = None,
    rng: np.random.Generator | None = None,
    normalize_per_lineage: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns flattened arrays over ALL lineages in the dataset:
      - per_cell_sizer: per-cycle LL contributions under sizer with theta_sizer
      - per_cell_adder: per-cycle LL contributions under adder with theta_adder
      - per_cell_ratio: per-cycle ratio = sizer(theta_sizer) - adder(theta_adder) (aligned within lineage)

    This implements plot families (5)-(8) at dataset-level by reusing the
    per-cell decomposition logic from the lineage script but with shared theta. [1](https://technionmail-my.sharepoint.com/personal/ron_teichner_technion_ac_il/Documents/Microsoft%20Copilot%20Chat%20Files/ml_estimation.py)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    dev = torch.device(device)

    obs, _gt, _ids = load_observations_and_gt(ds_path)
    if not normalize_per_lineage:
        obs_n, _U0, _T0 = normalize_dataset(obs)

    mu_s, tau_s, sig_s = theta_sizer
    mu_a, tau_a, sig_a = theta_adder

    sizer_parts = []
    adder_parts = []
    ratio_parts = []

    n_lineages = obs.shape[0] if normalize_per_lineage else obs_n.shape[0]
    for i in range(n_lineages):
        if normalize_per_lineage:
            try:
                obs_n_lin, _U0_lin, _T0_lin = normalize_dataset(obs[i : i + 1])
            except ValueError:
                continue
            lin = lineage_tensors(obs_n_lin[0], device=dev, alpha_cap=float(alpha_cap))
        else:
            lin = lineage_tensors(obs_n[i], device=dev, alpha_cap=float(alpha_cap))
        if not lin:
            continue

        cs = per_cell_contribs_for_lineage(
            "sizer", lin, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial_sizer_adder
        )
        ca = per_cell_contribs_for_lineage(
            "adder", lin, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial_sizer_adder
        )

        # For ratio, recompute (possibly with include_initial_ratio=True)
        rs = per_cell_contribs_for_lineage(
            "sizer", lin, sur_sizer, mu_s, tau_s, sig_s, include_initial=include_initial_ratio
        )
        ra = per_cell_contribs_for_lineage(
            "adder", lin, sur_adder, mu_a, tau_a, sig_a, include_initial=include_initial_ratio
        )
        m = min(len(rs), len(ra))
        if m > 0:
            ratio_parts.append(rs[:m] - ra[:m])

        if cs.size:
            sizer_parts.append(cs)
        if ca.size:
            adder_parts.append(ca)

    per_cell_sizer = np.concatenate(sizer_parts) if len(sizer_parts) else np.array([], dtype=float)
    per_cell_adder = np.concatenate(adder_parts) if len(adder_parts) else np.array([], dtype=float)
    per_cell_ratio = np.concatenate(ratio_parts) if len(ratio_parts) else np.array([], dtype=float)

    # Optional subsampling for very large datasets (for plotting speed & stable histograms)
    def _cap(arr: np.ndarray):
        if max_cells is None or max_cells <= 0:
            return arr
        if arr.size <= max_cells:
            return arr
        idx = rng.choice(arr.size, size=max_cells, replace=False)
        return arr[idx]

    return _cap(per_cell_sizer), _cap(per_cell_adder), _cap(per_cell_ratio)
    return save_dir

# -----------------------------
# I/O: load .pt/.pkl datasets
# -----------------------------
def load_observations_and_gt(path: str):
    """
    Returns:
      obs: np.ndarray shape (L, Gmax, 4) = [f, xb, xd, T]
      gt_theta_u_list: list[dict] length L, or None (real data)
      lineage_ids: list of original lineage Ids (for CSV) or [0..L-1] (synthetic)
    """
    p = Path(path)
    ext = p.suffix.lower()

    # CSV (real datasets)
    if ext == ".csv":
        df = pd.read_csv(path)
        required = {"time", "Id", "l0.0D", "l1.0D", "D"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")

        for c in ["time", "Id", "l0.0D", "l1.0D", "D"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["time", "Id", "l0.0D", "l1.0D", "D"]).copy()
        df = df.sort_values(["Id", "time"])

        lineage_ids = sorted(df["Id"].unique().tolist())
        seqs = []
        has_f = "f" in df.columns
        if has_f:
            df["f"] = pd.to_numeric(df["f"], errors="coerce")

        for lid in lineage_ids:
            sub = df[df["Id"] == lid].sort_values("time")
            xb = sub["l0.0D"].to_numpy(dtype=float)
            xd = sub["l1.0D"].to_numpy(dtype=float)
            T = sub["D"].to_numpy(dtype=float)
            if has_f:
                f = sub["f"].to_numpy(dtype=float)
            else:
                f = np.full_like(xb, np.nan, dtype=float)
            arr = np.stack([f, xb, xd, T], axis=1)  # (Gi, 4)
            seqs.append(arr)

        if len(seqs) == 0:
            raise ValueError(f"{path}: no valid lineages after cleaning.")
        Gmax = max(a.shape[0] for a in seqs)
        obs = np.full((len(seqs), Gmax, 4), np.nan, dtype=float)
        for i, a in enumerate(seqs):
            obs[i, :a.shape[0], :] = a
        return obs, None, lineage_ids

    # PT/PKL (synthetic datasets)
    if ext not in {".pt", ".pkl", ".pickle"}:
        raise ValueError(f"Unsupported file extension: {ext}")

    with open(path, "rb") as f:
        try:
            obj = pickle.load(f)
        except Exception:
            f.seek(0)
            obj = torch.load(f, map_location="cpu")

    if not isinstance(obj, dict) or "observations" not in obj:
        raise ValueError(f"{path} does not contain a dict with key 'observations'.")

    obs = np.asarray(obj["observations"], dtype=float)
    if obs.ndim != 3 or obs.shape[2] != 4:
        raise ValueError(f"'observations' must have shape (L, G, 4), got {obs.shape}")

    gt = obj.get("gt_theta_u_list", None)
    lineage_ids = list(range(obs.shape[0]))
    if gt is not None and len(gt) != obs.shape[0]:
        raise ValueError(f"gt_theta_u_list length {len(gt)} != n_lineages {obs.shape[0]}")
    return obs, gt, lineage_ids


# -----------------------------
# Dimensionless normalization
# -----------------------------
def normalize_dataset(obs: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Normalize xb, xd by U0=median(xd), and T by T0=median(T) over full dataset."""
    xd = obs[..., 2].reshape(-1)
    T = obs[..., 3].reshape(-1)
    xd_pos = xd[np.isfinite(xd) & (xd > 0)]
    T_pos = T[np.isfinite(T) & (T > 0)]
    if xd_pos.size == 0 or T_pos.size == 0:
        raise ValueError("Cannot compute normalization constants (no positive xd or T).")
    U0 = float(np.median(xd_pos))
    T0 = float(np.median(T_pos))
    out = obs.copy().astype(float)
    out[..., 1] = out[..., 1] / U0
    out[..., 2] = out[..., 2] / U0
    out[..., 3] = out[..., 3] / T0
    return out, U0, T0


# -----------------------------
# Neural surrogate (MLP) loader
# -----------------------------
class _MLPLegacy(nn.Module):
    """Legacy MLP with named heads (head_a, head_c, head_s). Used to load old checkpoints."""

    def __init__(self, in_dim: int, hidden_sizes=(64, 64), head_hidden: int = 32, dropout: float = 0.0, out_dim: int = 3):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_sizes:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_sizes: tuple = (64, 64),
        head_hidden: int = 32,
        dropout: float = 0.0,
        out_dim: int = 3,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_sizes:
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

        self.heads = nn.ModuleList([head() for _ in range(out_dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([h(z) for h in self.heads], dim=-1)


class _MLPNamedFlatHead(nn.Module):
    """MLP with named heads (head_a, head_c, head_s) and 2-layer head structure.
    Matches MLP3HeadDeep in distribution_algorithms.py (current sizer/adder checkpoints):
    head = Linear → LeakyReLU → Linear  (indices 0, 1, 2)."""

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: tuple = (64, 64),
        head_hidden: int = 32,
        dropout: float = 0.0,
        out_dim: int = 3,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_sizes:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([self.head_a(z), self.head_c(z), self.head_s(z)], dim=-1)


class _MLPFlatHead(nn.Module):
    """MLP with ModuleList heads and 2-layer head structure.
    Matches the MLP in train_fptd_real_data.py (current fptd checkpoint):
    head = Linear → LeakyReLU → Linear  (indices 0, 1, 2)."""

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: tuple = (64, 64),
        head_hidden: int = 32,
        dropout: float = 0.0,
        out_dim: int = 3,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden_sizes:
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

        self.heads = nn.ModuleList([head() for _ in range(out_dim)])
        self.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([h(z) for h in self.heads], dim=-1)


class SurrogateGengamma:
    """Wrap a trained MLP predicting (log a, log c, log scale) for gengamma(a,c,scale)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")

        in_dim = int(ckpt.get("in_dim", 12))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))

        sd_keys = list(ckpt["state_dict"].keys())
        has_named_heads  = any(k.startswith("head_a.") for k in sd_keys)
        has_3layer_named = any("head_a.3." in k for k in sd_keys)
        has_3layer_list  = any("heads.0.3." in k for k in sd_keys)

        if has_named_heads and has_3layer_named:
            # Very old: named heads, 3-layer (head_a.0/3/5)
            self.model = _MLPLegacy(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
        elif has_named_heads:
            # Current sizer/adder (MLP3HeadDeep): named heads, 2-layer (head_a.0/2)
            self.model = _MLPNamedFlatHead(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
        elif has_3layer_list:
            # ModuleList heads, 3-layer (heads.N.0/3/5)
            self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
        else:
            # Current fptd: ModuleList heads, 2-layer (heads.N.0/2)
            self.model = _MLPFlatHead(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=3)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean = torch.tensor(sc["x_mean"], dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(sc["y_mean"], dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateGamma:
    """Wrap a trained MLP predicting (log_k, log_theta) for Gamma(k, theta)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")

        in_dim = int(ckpt.get("in_dim", 8))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))

        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=2)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean = torch.tensor(sc["x_mean"], dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(sc["y_mean"], dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateGaussian:
    """Wrap a trained MLP predicting (mu, log_sigma) for Normal(mu, sigma)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")

        in_dim = int(ckpt.get("in_dim", 8))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))

        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=2)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean = torch.tensor(sc["x_mean"], dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(sc["y_mean"], dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateLogNormal:
    """Wrap a trained MLP predicting (mu_ln, log_sigma_ln) for LogNormal(mu_ln, sigma_ln)."""

    def __init__(self, model_path: str, scaler_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Bad model checkpoint: {model_path}")
        in_dim = int(ckpt.get("in_dim", 14))
        hidden = tuple(ckpt.get("hidden_sizes", (64, 64)))
        dropout = float(ckpt.get("dropout", 0.0))
        head_hidden = int(ckpt.get("head_hidden", 32))
        self.model = MLP(in_dim=in_dim, hidden_sizes=hidden, head_hidden=head_hidden, dropout=dropout, out_dim=2)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        sc = np.load(scaler_path, allow_pickle=True)
        self.x_mean  = torch.tensor(sc["x_mean"],  dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(sc["x_scale"], dtype=torch.float32, device=self.device)
        self.y_mean  = torch.tensor(sc["y_mean"],  dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(sc["y_scale"], dtype=torch.float32, device=self.device)


class SurrogateLassoLogNormal:
    """Wrap a linear OLS/Lasso surrogate for (mu_ln, log_sigma_ln).

    Supports two JSON formats:
    - ``lognormal_ols_surrogate.json`` (produced by ``fit_ols_surrogate``): contains a
      top-level ``"best_combo"`` key with ``coef_mu``, ``intercept_mu``, ``coef_sigma``,
      ``intercept_sigma``, and ``feature_selection``; standardisation scalers are stored
      at the top level as ``"x_mean"`` / ``"x_scale"``.
    - Legacy ``lognormal_lasso_best_eval.json`` format: contains a top-level
      ``"combination_C"`` key with ``lasso_mu_coef`` / ``lasso_mu_intercept`` etc.
    """

    # Ordered list of all 14 feature names in the input vector
    _ALL_FEATURES = [
        "f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
        "xb_prev_norm", "log_xb_prev_norm",
        "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
        "T_prev", "log_T_prev",
    ]

    def __init__(self, json_path: str):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"SurrogateLassoLogNormal: JSON not found: {json_path}")
        with open(json_path, "r") as _f:
            _data = json.load(_f)

        if "best_combo" in _data:
            # lognormal_ols_surrogate.json format (produced by fit_ols_surrogate)
            _bc = _data["best_combo"]
            if "coef_mu" not in _bc or "intercept_mu" not in _bc or "coef_sigma" not in _bc or "intercept_sigma" not in _bc:
                raise ValueError(
                    f"SurrogateLassoLogNormal: 'best_combo' in {json_path} is missing required fields "
                    "(coef_mu, intercept_mu, coef_sigma, intercept_sigma)."
                )
            self.mu_coef = np.array(_bc["coef_mu"], dtype=float)
            self.mu_intercept = float(_bc["intercept_mu"])
            self.sigma_coef = np.array(_bc["coef_sigma"], dtype=float)
            self.sigma_intercept = float(_bc["intercept_sigma"])

            _feat_sel = _bc["feature_selection"]
            self.feature_names_full = list(_data.get("feature_names_full", self._ALL_FEATURES))
            self.col_indices = [self.feature_names_full.index(fn) for fn in _feat_sel]

            if "x_mean" not in _data or "x_scale" not in _data:
                raise ValueError(
                    f"SurrogateLassoLogNormal: 'x_mean' / 'x_scale' not found in {json_path}."
                )
            self.x_mean = np.array(_data["x_mean"], dtype=float)
            self.x_scale = np.array(_data["x_scale"], dtype=float)

        elif "combination_C" in _data:
            # Legacy lognormal_lasso_best_eval.json format
            _cC = _data["combination_C"]
            self.mu_coef = np.array(_cC["lasso_mu_coef"], dtype=float)
            self.mu_intercept = float(_cC["lasso_mu_intercept"])
            self.sigma_coef = np.array(_cC["lasso_sigma_coef"], dtype=float)
            self.sigma_intercept = float(_cC["lasso_sigma_intercept"])

            _feat_sel = _data["feature_selection"]
            self.feature_names_full = list(self._ALL_FEATURES)
            self.col_indices = [self._ALL_FEATURES.index(fn) for fn in _feat_sel]

            # x_mean / x_scale: try this JSON first, then lognormal_ols_surrogate.json in same dir
            if "x_mean" in _data and "x_scale" in _data:
                self.x_mean = np.array(_data["x_mean"], dtype=float)
                self.x_scale = np.array(_data["x_scale"], dtype=float)
            else:
                _ols_path = os.path.join(os.path.dirname(os.path.abspath(json_path)), "lognormal_ols_surrogate.json")
                if os.path.exists(_ols_path):
                    with open(_ols_path, "r") as _f2:
                        _ols = json.load(_f2)
                    self.x_mean = np.array(_ols["x_mean"], dtype=float)
                    self.x_scale = np.array(_ols["x_scale"], dtype=float)
                else:
                    print("[SurrogateLassoLogNormal] Warning: x_mean/x_scale not found in JSON or OLS fallback; "
                          "using identity standardization (zeros/ones). Predictions may be incorrect.")
                    self.x_mean = np.zeros(len(self._ALL_FEATURES), dtype=float)
                    self.x_scale = np.ones(len(self._ALL_FEATURES), dtype=float)

        else:
            raise ValueError(
                f"SurrogateLassoLogNormal: unrecognised JSON format in {json_path}. "
                "Expected a top-level 'best_combo' key (lognormal_ols_surrogate.json) or "
                "'combination_C' key (lognormal_lasso_best_eval.json)."
            )
        # Guard against zero scale values to avoid division by zero in predict()
        self.x_scale = np.where(np.abs(self.x_scale) < 1e-12, 1.0, self.x_scale)

    def predict(self, X_full: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised prediction for N cells.

        Parameters
        ----------
        X_full : (N, 14) float array — raw unstandardized feature matrix

        Returns
        -------
        mu_ln_pred   : (N,) predicted log-normal mean parameter
        sigma_ln_pred: (N,) predicted log-normal sigma parameter (> 0)
        """
        X_std = (X_full - self.x_mean) / self.x_scale
        X_sub = X_std[:, self.col_indices]
        mu_ln_pred = X_sub @ self.mu_coef + self.mu_intercept
        log_sigma_pred = X_sub @ self.sigma_coef + self.sigma_intercept
        sigma_ln_pred = np.exp(log_sigma_pred)
        return mu_ln_pred, sigma_ln_pred

    def compute_ll_cell(self, x_feat_raw: np.ndarray, T_val: float) -> float:
        """
        x_feat_raw: (14,) float array — raw unstandardized 14-feature vector
        T_val: float — dimensionless cell division time
        Returns: log-normal log-likelihood float (or np.nan on failure)
        """
        try:
            _x_scaled = (x_feat_raw - self.x_mean) / self.x_scale
            _x7 = _x_scaled[self.col_indices]
            _mu_ln = float(np.dot(_x7, self.mu_coef) + self.mu_intercept)
            _log_sigma_ln = float(np.dot(_x7, self.sigma_coef) + self.sigma_intercept)
            _sigma_ln = math.exp(_log_sigma_ln)
            return _lognormal_logpdf_np(T_val, _mu_ln, _sigma_ln)
        except Exception:
            return float("nan")


class SurrogateGengammaOLS:
    """Wrap a linear OLS surrogate for gengamma (a, c, scale) from gengamma_ols_surrogate.json.

    The JSON produced by ``fit_ols_surrogate`` in ``train_fptd_real_data.py`` contains:
    - ``feature_names_full`` : 14 feature names
    - ``var_pairs``           : pairs of (raw_name, log_name) for 7 variable pairs
    - ``x_mean``, ``x_scale``: standardisation for the 7 input features (len 7 each)
    - ``y_mean``, ``y_scale``: standardisation for the 3 output targets (len 3 each)
    - ``best_combo``          : ``feature_selection`` (7 names) + OLS coef/intercept for log_a, log_c, log_scale
    """

    _ALL_FEATURES = [
        "f", "xb_norm", "alpha", "log_f", "log_xb_norm", "log_alpha",
        "xb_prev_norm", "log_xb_prev_norm",
        "xd_prev_norm", "log_xd_prev_norm", "alpha_prev", "log_alpha_prev",
        "T_prev", "log_T_prev",
    ]

    def __init__(self, json_path: str):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"SurrogateGengammaOLS: JSON not found: {json_path}")
        with open(json_path, "r") as _f:
            _data = json.load(_f)

        _bc = _data.get("best_combo", {})
        for _key in ("coef_log_a", "intercept_log_a", "coef_log_c", "intercept_log_c",
                     "coef_log_scale", "intercept_log_scale", "feature_selection"):
            if _key not in _bc:
                raise ValueError(
                    f"SurrogateGengammaOLS: 'best_combo' in {json_path} is missing key '{_key}'."
                )

        self.coef_log_a     = np.array(_bc["coef_log_a"],     dtype=float)
        self.intercept_log_a = float(_bc["intercept_log_a"])
        self.coef_log_c     = np.array(_bc["coef_log_c"],     dtype=float)
        self.intercept_log_c = float(_bc["intercept_log_c"])
        self.coef_log_scale  = np.array(_bc["coef_log_scale"], dtype=float)
        self.intercept_log_scale = float(_bc["intercept_log_scale"])

        _feat_sel = _bc["feature_selection"]
        self.feature_names_full = list(_data.get("feature_names_full", self._ALL_FEATURES))
        self.col_indices = [self.feature_names_full.index(fn) for fn in _feat_sel]

        if "x_mean" not in _data or "x_scale" not in _data:
            raise ValueError(
                f"SurrogateGengammaOLS: 'x_mean' / 'x_scale' not found in {json_path}."
            )
        self.x_mean  = np.array(_data["x_mean"],  dtype=float)
        self.x_scale = np.array(_data["x_scale"], dtype=float)
        self.x_scale = np.where(np.abs(self.x_scale) < 1e-12, 1.0, self.x_scale)

        if "y_mean" not in _data or "y_scale" not in _data:
            raise ValueError(
                f"SurrogateGengammaOLS: 'y_mean' / 'y_scale' not found in {json_path}."
            )
        self.y_mean  = np.array(_data["y_mean"],  dtype=float)
        self.y_scale = np.array(_data["y_scale"], dtype=float)
        self.y_scale = np.where(np.abs(self.y_scale) < 1e-12, 1.0, self.y_scale)

    def predict_params(self, X_full: np.ndarray) -> tuple:
        """Predict (a, c, scale) for N cells.

        Parameters
        ----------
        X_full : (N, 14) float array — raw unstandardized 14-feature matrix

        Returns
        -------
        a, c, scale : each (N,) numpy arrays, clamped to be > 0
        """
        X_std = (X_full - self.x_mean) / self.x_scale
        X_sub = X_std[:, self.col_indices]

        log_a_s     = X_sub @ self.coef_log_a     + self.intercept_log_a
        log_c_s     = X_sub @ self.coef_log_c     + self.intercept_log_c
        log_scale_s = X_sub @ self.coef_log_scale + self.intercept_log_scale

        log_a     = log_a_s     * self.y_scale[0] + self.y_mean[0]
        log_c     = log_c_s     * self.y_scale[1] + self.y_mean[1]
        log_scale = log_scale_s * self.y_scale[2] + self.y_mean[2]

        log_a     = np.clip(log_a,     -12.0, 12.0)
        log_c     = np.clip(log_c,     -12.0, 12.0)
        log_scale = np.clip(log_scale, -12.0, 12.0)

        a     = np.exp(log_a)
        c     = np.exp(log_c)
        scale = np.exp(log_scale)
        return a, c, scale


# -----------------------------
# Generalized-gamma log-pdf
# -----------------------------
def gengamma_logpdf(T: torch.Tensor, a: torch.Tensor, c: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    SciPy-style generalized-gamma log-density for x>0, a>0, c>0, scale>0.

    f(x) = c / (scale * Gamma(a)) * (x/scale)^(a*c - 1) * exp(-(x/scale)^c)
    """
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    a = torch.clamp(a, min=eps)
    c = torch.clamp(c, min=eps)
    scale = torch.clamp(scale, min=eps)

    x_over_s = torch.clamp(T / scale, min=eps, max=1e12)
    log_x_over_s = torch.log(x_over_s)
    pow_term = torch.pow(x_over_s, c)
    pow_term = torch.clamp(pow_term, max=1e12)

    logpdf = torch.log(c) - torch.log(scale) - torch.lgamma(a)
    logpdf = logpdf + (a * c - 1.0) * log_x_over_s - pow_term
    return logpdf


def gamma_logpdf(T: torch.Tensor, k: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Log-PDF of Gamma(k, theta) where theta is the scale parameter.
    log p(T) = (k-1)*log(T) - T/theta - k*log(theta) - lgamma(k)
    """
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    k = torch.clamp(k, min=eps)
    theta = torch.clamp(theta, min=eps)
    return (k - 1.0) * torch.log(T) - T / theta - k * torch.log(theta) - torch.lgamma(k)


def gaussian_logpdf(T: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Log-PDF of Normal(mu, sigma).
    log p(T) = -0.5*log(2*pi) - log(sigma) - 0.5*((T - mu)/sigma)^2
    """
    eps = 1e-12
    sigma = torch.clamp(sigma, min=eps)
    z = (T - mu) / sigma
    return -0.5 * (np.log(2.0 * np.pi) + 2.0 * torch.log(sigma) + z * z)


def lognormal_logpdf(T: torch.Tensor, mu_ln: torch.Tensor, sigma_ln: torch.Tensor) -> torch.Tensor:
    """Log-PDF of LogNormal(mu_ln, sigma_ln) for T > 0.
    log p(T) = -log(T) - 0.5*log(2*pi) - log(sigma_ln) - 0.5*((log(T) - mu_ln)/sigma_ln)^2
    """
    eps = 1e-12
    T = torch.clamp(T, min=eps)
    sigma_ln = torch.clamp(sigma_ln, min=eps)
    log_T = torch.log(T)
    return (
        -log_T
        - 0.5 * np.log(2.0 * np.pi)
        - torch.log(sigma_ln)
        - 0.5 * ((log_T - mu_ln) / sigma_ln) ** 2
    )


def _lognormal_logpdf_np(T: float, mu_ln: float, sigma_ln: float) -> float:
    """Pure-numpy log-PDF of LogNormal(mu_ln, sigma_ln) for scalar T > 0."""
    eps = 1e-12
    T = max(float(T), eps)
    sigma_ln = max(float(sigma_ln), eps)
    log_T = math.log(T)
    return -log_T - 0.5 * math.log(2 * math.pi) - math.log(sigma_ln) - 0.5 * ((log_T - mu_ln) / sigma_ln) ** 2


def normal_logpdf(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    sigma = torch.clamp(sigma, min=eps)
    z = (x - mu) / sigma
    return -0.5 * (np.log(2.0 * np.pi) + 2.0 * torch.log(sigma) + z * z)


# -----------------------------
# Bounds from CSV (same logic)
# -----------------------------
def _choose_bounds(row: pd.Series, base: str, prefer_bootstrap: bool = True, pos_only: bool = True) -> Tuple[float, float]:
    if prefer_bootstrap:
        lo_k, hi_k = f"{base}_boot_low", f"{base}_boot_high"
        if lo_k in row.index and hi_k in row.index:
            lo, hi = float(row[lo_k]), float(row[hi_k])
            ok = np.isfinite(lo) and np.isfinite(hi) and (hi > lo)
            if pos_only:
                ok = ok and lo > 0 and hi > 0
            if ok:
                return lo, hi

    lo_k, hi_k = f"{base}_ci_low", f"{base}_ci_high"
    if lo_k in row.index and hi_k in row.index:
        lo, hi = float(row[lo_k]), float(row[hi_k])
        ok = np.isfinite(lo) and np.isfinite(hi) and (hi > lo)
        if pos_only:
            ok = ok and lo > 0 and hi > 0
        if ok:
            return lo, hi

    hat = float(row.get(f"{base}_hat", np.nan))
    if pos_only and not (np.isfinite(hat) and hat > 0):
        hat = abs(hat) if np.isfinite(hat) else 1.0
    return hat, hat


def deduce_theta_bounds(csv_sizer: str, prefer_bootstrap: bool = True, dataset_filter: Optional[str] = None):
    """
    Deduce bounds for theta_u from a CSV. Tau policy: for adder, use the same tau envelope as sizer.
    """
    df = pd.read_csv(csv_sizer)
    if dataset_filter:
        mask = df["dataset"].astype(str).str.contains(str(dataset_filter), case=False, regex=False)
        if mask.any():
            df = df[mask].copy()

    s_rows = df[df["hypothesis"].astype(str).str.lower() == "sizer"].copy()
    a_rows = df[df["hypothesis"].astype(str).str.lower() == "adder"].copy()

    def env(rows: pd.DataFrame, base: str, pos_only: bool) -> Tuple[float, float]:
        spans = []
        for _, r in rows.iterrows():
            lo, hi = _choose_bounds(r, base, prefer_bootstrap=prefer_bootstrap, pos_only=pos_only)
            if np.isfinite(lo) and np.isfinite(hi):
                spans.append((lo, hi))
        if not spans:
            return (np.nan, np.nan)
        lows = [x[0] for x in spans]
        highs = [x[1] for x in spans]
        return float(np.min(lows)), float(np.max(highs))

    mu_s = env(s_rows, "mu", pos_only=False)
    tau_s = env(s_rows, "tau", pos_only=True)
    sig_s = env(s_rows, "sigma", pos_only=True)

    mu_a = env(a_rows, "mu", pos_only=False)
    sig_a = env(a_rows, "sigma", pos_only=True)

    def floor_pos(lo, hi, floor=1e-6):
        lo = max(lo, floor)
        hi = max(hi, lo * 1.01)
        return lo, hi

    tau_s = floor_pos(*tau_s)
    sig_s = floor_pos(*sig_s)
    sig_a = floor_pos(*sig_a)

    return {
        "sizer": {"mu": mu_s, "tau": tau_s, "sigma": sig_s},
        "adder": {"mu": mu_a, "tau": tau_s, "sigma": sig_a},
    }


# -----------------------------
# Likelihood: per lineage tensors
# -----------------------------
def lineage_tensors(obs_lin: np.ndarray, device: torch.device, alpha_cap: float = 50.0) -> Dict[str, torch.Tensor]:
    """Extract xb, xd, T and derived alpha, delta for a lineage.

    Also extracts f (birth fraction) from obs_lin[:, 0].
    f is a dimensionless ratio in (0, 1] representing the fraction of the mother cell
    assigned to this daughter at birth. When the input f column contains NaN values
    (e.g., datasets without an f column), f is preserved as NaN in the output and
    the FPTD model will be skipped for those cells.
    """
    f_raw = obs_lin[:, 0].astype(float)
    xb = obs_lin[:, 1].astype(float)
    xd = obs_lin[:, 2].astype(float)
    T = obs_lin[:, 3].astype(float)

    m = np.isfinite(xb) & np.isfinite(xd) & np.isfinite(T) & (xd > 0) & (T > 0) & (xb >= 0)
    f_raw, xb, xd, T = f_raw[m], xb[m], xd[m], T[m]
    if xb.size < 3:
        return {}

    xb_safe = np.maximum(xb, 1e-8)
    alpha = np.log(np.maximum(xd, 1e-12) / xb_safe) / np.maximum(T, 1e-12)
    alpha = np.clip(alpha, 1e-8, alpha_cap)
    delta = np.maximum(xd - xb, 1e-8)

    # f is a dimensionless birth fraction in (0, 1]; NaN when not available in the data
    f = np.clip(f_raw, 1e-8, 1.0 - 1e-8)
    # Preserve NaN entries (when f column was absent in the CSV, f_raw is NaN)
    f = np.where(np.isfinite(f_raw), f, np.nan)

    dtype = torch.get_default_dtype()
    return {
        "xb": torch.tensor(xb, dtype=dtype, device=device),
        "xd": torch.tensor(xd, dtype=dtype, device=device),
        "T": torch.tensor(T, dtype=dtype, device=device),
        "alpha": torch.tensor(alpha, dtype=dtype, device=device),
        "delta": torch.tensor(delta, dtype=dtype, device=device),
        "f": torch.tensor(f, dtype=dtype, device=device),
    }


# -----------------------------
# Dataset log-likelihood (shared theta_u)
# -----------------------------
def loglik_dataset(
    theta_u: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    hyp: str,
    lineages: List[Dict[str, torch.Tensor]],
    surrogate: SurrogateGengamma,
    batch_size: int = 200000,
    percentile: float = 85.0,
    val_cells: Optional[dict] = None,
) -> torch.Tensor:
    """
    Dataset log-likelihood under hypothesis hyp with surrogate FPTD, shared theta_u.

    Returns the arithmetic mean of per-cell log-likelihood contributions that are strictly
    above the P-th percentile threshold (trimmed mean above the P-th percentile, default 85%),
    where each cell contributes either an initial Normal logpdf or a per-cycle FPT logpdf.

    For speed, we concatenate per-cycle features across all lineages and do
    the surrogate forward pass in chunks (batch_size).

    val_cells : dict[lin_idx -> set[cell_idx]] or None
        When provided, only contributions from cells in this set are included in the
        trimmed mean.  Features are still computed from all cells (predecessors are
        always needed), but contributions from excluded cells are discarded after the
        forward pass.  Cell indices are 0-based within each lineage (cell 0 = initial
        term, cell k = FPT term for cycle k, k >= 1).
    """
    mu_u, tau_u, sig_u = theta_u
    device = mu_u.device
    dtype = torch.get_default_dtype()

    # Initial terms across lineages
    y0_list = []
    y0_mask = []  # True = include in trimmed mean (val cell filter)
    # Per-cycle concatenation buffers
    Tk_all = []
    u0_all = []
    xb_all = []
    alpha_all = []
    fpt_mask_all = []  # True = include in trimmed mean

    for lin_idx, lin in enumerate(lineages):
        xb = lin["xb"]
        xd = lin["xd"]
        T = lin["T"]
        alpha = lin["alpha"]
        delta = lin["delta"]

        y0 = xd[0] if hyp == "sizer" else delta[0]
        y0_list.append(y0)
        if val_cells is not None:
            allowed = val_cells.get(lin_idx, set())
            y0_mask.append(0 in allowed)
        else:
            y0_mask.append(True)

        # cycles 1..end contribute FPT terms (consistent with your lineage code)
        if xb.numel() >= 2:
            u0_prev = xd[:-1] if hyp == "sizer" else delta[:-1]
            xb_k = xb[1:]
            alpha_k = alpha[1:]
            Tk = T[1:]
            n_fpt = Tk.numel()

            Tk_all.append(Tk)
            u0_all.append(u0_prev)
            xb_all.append(xb_k)
            alpha_all.append(alpha_k)

            if val_cells is not None:
                allowed = val_cells.get(lin_idx, set())
                fpt_mask_all.append(np.array([k in allowed for k in range(1, n_fpt + 1)], dtype=bool))
            else:
                fpt_mask_all.append(np.ones(n_fpt, dtype=bool))

    if len(y0_list) == 0:
        return torch.tensor(-1e30, device=device, dtype=dtype)

    y0s = torch.stack(y0_list)
    ll0_parts = normal_logpdf(y0s, mu_u, sig_u)  # per-lineage initial terms, shape (L,)
    y0_mask_np = np.array(y0_mask, dtype=bool)

    # If no FPT terms exist (degenerate), return trimmed mean above percentile of initial terms
    if len(Tk_all) == 0:
        contribs_np = ll0_parts.detach().cpu().numpy()
        contribs_np = contribs_np[y0_mask_np & np.isfinite(contribs_np)]
        if len(contribs_np) == 0:
            return torch.tensor(-1e30, device=device, dtype=dtype)
        min_ll = np.percentile(contribs_np, percentile)
        above = contribs_np[contribs_np > min_ll]
        if len(above) == 0:
            return torch.tensor(-1e30, device=device, dtype=dtype)
        return torch.tensor(float(np.mean(above)), device=device, dtype=dtype)

    Tk = torch.cat(Tk_all, dim=0)
    u0_prev = torch.cat(u0_all, dim=0)
    xb_k = torch.cat(xb_all, dim=0)
    alpha_k = torch.cat(alpha_all, dim=0)
    fpt_mask_np = np.concatenate(fpt_mask_all) if fpt_mask_all else np.ones(0, dtype=bool)

    eps = 1e-12
    # Feature matrix (M, 12)
    feats = torch.stack(
        [
            u0_prev,
            xb_k,
            alpha_k,
            mu_u.expand_as(u0_prev),
            sig_u.expand_as(u0_prev),
            tau_u.expand_as(u0_prev),
            torch.log(torch.clamp(u0_prev, min=eps)),
            torch.log(torch.clamp(xb_k, min=eps)),
            torch.log(torch.clamp(alpha_k, min=eps)),
            torch.log(torch.clamp(mu_u.expand_as(u0_prev), min=eps)),
            torch.log(torch.clamp(sig_u.expand_as(u0_prev), min=eps)),
            torch.log(torch.clamp(tau_u.expand_as(u0_prev), min=eps)),
        ],
        dim=1,
    )

    # Forward in chunks to collect per-cell FPT contributions
    ll_fpt_parts = []
    M = feats.shape[0]

    for start in range(0, M, batch_size):
        end = min(M, start + batch_size)
        feats_b = feats[start:end]
        Tk_b = Tk[start:end]

        Xs = (feats_b - surrogate.x_mean) / surrogate.x_scale
        Yhat_s = surrogate.model(Xs)
        Yhat = Yhat_s * surrogate.y_scale + surrogate.y_mean

        log_a = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_c = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        log_scale = torch.clamp(Yhat[:, 2], -12.0, 12.0)

        a = torch.exp(log_a)
        c = torch.exp(log_c)
        scale = torch.exp(log_scale)

        ll_fpt = gengamma_logpdf(Tk_b, a, c, scale)
        ll_fpt_parts.append(ll_fpt)

    ll_fpt_all = torch.cat(ll_fpt_parts, dim=0)  # shape (M,)

    # Apply val_cells masks and collect contributions
    ll0_np = ll0_parts.detach().cpu().numpy()
    ll_fpt_np = ll_fpt_all.detach().cpu().numpy()

    ll0_masked = ll0_np[y0_mask_np]
    ll_fpt_masked = ll_fpt_np[fpt_mask_np]

    contribs_np = np.concatenate([ll0_masked, ll_fpt_masked])
    contribs_np = contribs_np[np.isfinite(contribs_np)]
    if len(contribs_np) == 0:
        return torch.tensor(-1e30, device=device, dtype=dtype)
    min_ll = np.percentile(contribs_np, percentile)
    above = contribs_np[contribs_np > min_ll]
    if len(above) == 0:
        return torch.tensor(-1e30, device=device, dtype=dtype)
    return torch.tensor(float(np.mean(above)), device=device, dtype=dtype)


# -----------------------------
# Bounded parameterization + optimization
# -----------------------------
class ThetaParam(nn.Module):
    """Unconstrained -> bounded (mu, tau, sigma) parameterization."""

    def __init__(self, bounds: Dict[str, Tuple[float, float]], device: torch.device, force_mu_positive: bool = True):
        super().__init__()
        mu_lo, mu_hi = bounds["mu"]
        tau_lo, tau_hi = bounds["tau"]
        sig_lo, sig_hi = bounds["sigma"]

        # IMPORTANT: log(mu) is used as a feature in the surrogate pipeline.
        # If bounds allow mu <= 0, log(mu) is ill-defined; we clamp, but better to ensure positivity.
        if force_mu_positive:
            mu_lo = max(float(mu_lo), 1e-6)
            mu_hi = max(float(mu_hi), mu_lo * 1.01)

        self.mu_lo = float(mu_lo)
        self.mu_hi = float(mu_hi)
        self.log_tau_lo = float(np.log(max(float(tau_lo), 1e-12)))
        self.log_tau_hi = float(np.log(max(float(tau_hi), max(float(tau_lo), 1e-12) * 1.01)))
        self.log_sig_lo = float(np.log(max(float(sig_lo), 1e-12)))
        self.log_sig_hi = float(np.log(max(float(sig_hi), max(float(sig_lo), 1e-12) * 1.01)))

        dtype = torch.get_default_dtype()
        self.p_mu = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.p_tau = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.p_sig = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_mu = torch.sigmoid(self.p_mu)
        s_tau = torch.sigmoid(self.p_tau)
        s_sig = torch.sigmoid(self.p_sig)

        mu = self.mu_lo + s_mu * (self.mu_hi - self.mu_lo)
        log_tau = self.log_tau_lo + s_tau * (self.log_tau_hi - self.log_tau_lo)
        log_sig = self.log_sig_lo + s_sig * (self.log_sig_hi - self.log_sig_lo)

        return mu, torch.exp(log_tau), torch.exp(log_sig)


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))


def _init_theta_from_values(theta: ThetaParam, bounds: Dict[str, Tuple[float, float]], mu0: float, tau0: float, sig0: float):
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    # Ensure positive for log mapping
    mu0 = max(mu0, 1e-6)
    tau0 = max(tau0, 1e-12)
    sig0 = max(sig0, 1e-12)

    mu_lo = max(mu_lo, 1e-6)
    mu_hi = max(mu_hi, mu_lo * 1.01)

    s_mu = (mu0 - mu_lo) / max(mu_hi - mu_lo, 1e-12)
    s_tau = (np.log(tau0) - np.log(tau_lo)) / max(np.log(tau_hi) - np.log(tau_lo), 1e-12)
    s_sig = (np.log(sig0) - np.log(sig_lo)) / max(np.log(sig_hi) - np.log(sig_lo), 1e-12)

    with torch.no_grad():
        theta.p_mu.copy_(torch.tensor(_logit(s_mu), device=theta.p_mu.device, dtype=theta.p_mu.dtype))
        theta.p_tau.copy_(torch.tensor(_logit(s_tau), device=theta.p_tau.device, dtype=theta.p_tau.dtype))
        theta.p_sig.copy_(torch.tensor(_logit(s_sig), device=theta.p_sig.device, dtype=theta.p_sig.dtype))


def presample_seeds_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    hyp: str,
    surrogate: SurrogateGengamma,
    bounds: Dict[str, Tuple[float, float]],
    rng: np.random.Generator,
    n_samples: int = 300,
    topk: int = 10,
    batch_size: int = 200000,
    percentile: float = 85.0,
    fix_mu: Optional[float] = None,
    val_cells: Optional[dict] = None,
) -> List[Tuple[float, float, float]]:
    """
    Sample theta candidates on a deterministic two-stage coarse-to-fine grid and return top-k
    feasible seeds by dataset loglik.  Uses no_grad for speed (seed screening only).

    When fix_mu is None (default):
    Stage 1: coarse 25³ = 15,625 grid points over the full parameter bounds.
    Stage 2: fine 25³ = 15,625 grid points in a ±1-coarse-step neighbourhood around the
             Stage-1 peak, clipped to the original bounds.
    Total: 31,250 evaluations (vs. the previous 1,000,000).

    When fix_mu is not None:
    mu is fixed to the given value and the search is 2D (tau × sigma only).
    Stage 1: coarse 25² = 625 grid points.
    Stage 2: fine 25² = 625 grid points around the Stage-1 peak.
    Total: 1,250 evaluations.

    n_samples and rng are retained for backward compatibility but are not used.
    """
    mu_lo, mu_hi = bounds["mu"]
    tau_lo, tau_hi = bounds["tau"]
    sig_lo, sig_hi = bounds["sigma"]

    # enforce positivity due to log(mu) feature
    mu_lo = max(mu_lo, 1e-6)
    mu_hi = max(mu_hi, mu_lo * 1.01)
    sig_lo = max(sig_lo, 1e-6)
    sig_hi = max(sig_hi, sig_lo * 1.01)

    device = lineages[0]["xb"].device
    dtype = torch.get_default_dtype()
    cands = []

    if fix_mu is not None:
        mu_fixed = fix_mu

        # ---- Stage 1: coarse 25² grid (mu fixed) -------------------------
        print(f"  [{hyp}] Stage 1: coarse grid 25² = 625 points (mu fixed to {mu_fixed})...")
        tau_grid = np.logspace(np.log10(tau_lo), np.log10(tau_hi), 25)
        sig_grid = np.logspace(np.log10(sig_lo), np.log10(sig_hi), 25)

        for tau, sig in itertools.product(tau_grid, sig_grid):
            mu_t = torch.tensor(mu_fixed, device=device, dtype=dtype)
            tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
            sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

            with torch.no_grad():
                ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile, val_cells=val_cells)
                llv = float(ll.detach().cpu())
            if np.isfinite(llv) and llv > -1e20:
                cands.append((llv, mu_fixed, tau, sig))

        if cands:
            best_ll, mu_star, tau_star, sig_star = max(cands, key=lambda t: t[0])
        else:
            mu_star = mu_fixed
            tau_star = float(np.sqrt(tau_lo * tau_hi))
            sig_star = float(np.sqrt(sig_lo * sig_hi))
            best_ll = float("-inf")
        print(f"  [{hyp}] Stage 1 best: mu={mu_star:.4g} (fixed), tau={tau_star:.4g}, sig={sig_star:.4g}, ll={best_ll:.4f}")

        # ---- Stage 2: fine 25² grid around the coarse peak (mu fixed) ----
        print(f"  [{hyp}] Stage 2: fine grid 25² = 625 points around coarse peak (mu fixed to {mu_fixed})...")
        d_log_tau = (np.log10(tau_hi) - np.log10(tau_lo)) / (25 - 1)
        d_log_sig = (np.log10(sig_hi) - np.log10(sig_lo)) / (25 - 1)

        tau_fine_lo = max(tau_star * 10 ** (-d_log_tau), tau_lo)
        tau_fine_hi = min(tau_star * 10 ** d_log_tau, tau_hi)
        tau_fine_hi = max(tau_fine_hi, tau_fine_lo * (1 + 1e-10))
        tau_fine = np.logspace(np.log10(tau_fine_lo), np.log10(tau_fine_hi), 25)

        sig_fine_lo = max(sig_star * 10 ** (-d_log_sig), sig_lo)
        sig_fine_hi = min(sig_star * 10 ** d_log_sig, sig_hi)
        sig_fine_hi = max(sig_fine_hi, sig_fine_lo * (1 + 1e-10))
        sig_fine = np.logspace(np.log10(sig_fine_lo), np.log10(sig_fine_hi), 25)

        for tau, sig in itertools.product(tau_fine, sig_fine):
            mu_t = torch.tensor(mu_fixed, device=device, dtype=dtype)
            tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
            sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

            with torch.no_grad():
                ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile, val_cells=val_cells)
                llv = float(ll.detach().cpu())
            if np.isfinite(llv) and llv > -1e20:
                cands.append((llv, mu_fixed, tau, sig))

        if not cands:
            tau0 = float(np.sqrt(tau_lo * tau_hi))
            sig0 = float(np.sqrt(sig_lo * sig_hi))
            return [(mu_fixed, tau0, sig0)]

        cands.sort(key=lambda t: t[0], reverse=True)
        final_ll, final_mu, final_tau, final_sig = cands[0]
        print(f"  [{hyp}] Stage 2 best: mu={final_mu:.4g} (fixed), tau={final_tau:.4g}, sig={final_sig:.4g}, ll={final_ll:.4f}")
        seeds = [(mu, tau, sig) for _, mu, tau, sig in cands[:max(1, int(topk))]]
        return seeds

    # ---- Stage 1: coarse 25³ grid ------------------------------------------------
    print(f"  [{hyp}] Stage 1: coarse grid 25³ = 15,625 points...")
    mu_grid = np.linspace(mu_lo, mu_hi, 25)
    tau_grid = np.logspace(np.log10(tau_lo), np.log10(tau_hi), 25)
    sig_grid = np.logspace(np.log10(sig_lo), np.log10(sig_hi), 25)

    for mu, tau, sig in itertools.product(mu_grid, tau_grid, sig_grid):
        mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

        with torch.no_grad():
            ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile, val_cells=val_cells)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if cands:
        best_ll, mu_star, tau_star, sig_star = max(cands, key=lambda t: t[0])
    else:
        mu_star = 0.5 * (mu_lo + mu_hi)
        tau_star = float(np.sqrt(tau_lo * tau_hi))
        sig_star = float(np.sqrt(sig_lo * sig_hi))
        best_ll = float("-inf")
    print(f"  [{hyp}] Stage 1 best: mu={mu_star:.4g}, tau={tau_star:.4g}, sig={sig_star:.4g}, ll={best_ll:.4f}")

    # ---- Stage 2: fine 25³ grid around the coarse peak ---------------------------
    print(f"  [{hyp}] Stage 2: fine grid 25³ = 15,625 points around coarse peak...")
    d_mu = (mu_hi - mu_lo) / (25 - 1)
    d_log_tau = (np.log10(tau_hi) - np.log10(tau_lo)) / (25 - 1)
    d_log_sig = (np.log10(sig_hi) - np.log10(sig_lo)) / (25 - 1)

    mu_fine_lo = max(mu_star - d_mu, mu_lo)
    mu_fine_hi = min(mu_star + d_mu, mu_hi)
    mu_fine = np.linspace(mu_fine_lo, mu_fine_hi, 25)

    tau_fine_lo = max(tau_star * 10 ** (-d_log_tau), tau_lo)
    tau_fine_hi = min(tau_star * 10 ** d_log_tau, tau_hi)
    tau_fine_hi = max(tau_fine_hi, tau_fine_lo * (1 + 1e-10))
    tau_fine = np.logspace(np.log10(tau_fine_lo), np.log10(tau_fine_hi), 25)

    sig_fine_lo = max(sig_star * 10 ** (-d_log_sig), sig_lo)
    sig_fine_hi = min(sig_star * 10 ** d_log_sig, sig_hi)
    sig_fine_hi = max(sig_fine_hi, sig_fine_lo * (1 + 1e-10))
    sig_fine = np.logspace(np.log10(sig_fine_lo), np.log10(sig_fine_hi), 25)

    for mu, tau, sig in itertools.product(mu_fine, tau_fine, sig_fine):
        mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
        tau_t = torch.tensor(float(tau), device=device, dtype=dtype)
        sig_t = torch.tensor(float(sig), device=device, dtype=dtype)

        with torch.no_grad():
            ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile, val_cells=val_cells)
            llv = float(ll.detach().cpu())
        if np.isfinite(llv) and llv > -1e20:
            cands.append((llv, mu, tau, sig))

    if not cands:
        mu0 = 0.5 * (mu_lo + mu_hi)
        tau0 = float(np.sqrt(tau_lo * tau_hi))
        sig0 = float(np.sqrt(sig_lo * sig_hi))
        return [(mu0, tau0, sig0)]

    cands.sort(key=lambda t: t[0], reverse=True)
    final_ll, final_mu, final_tau, final_sig = cands[0]
    print(f"  [{hyp}] Stage 2 best: mu={final_mu:.4g}, tau={final_tau:.4g}, sig={final_sig:.4g}, ll={final_ll:.4f}")
    seeds = [(mu, tau, sig) for _, mu, tau, sig in cands[:max(1, int(topk))]]
    return seeds


def fit_theta_mle_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    hyp: str,
    surrogate: SurrogateGengamma,
    bounds: Dict[str, Tuple[float, float]],
    steps: int = 600,
    lr: float = 5e-3,
    lbfgs_steps: int = 150,
    restarts: int = 10,
    presample: int = 300,
    presample_topk: int = 10,
    rng: Optional[np.random.Generator] = None,
    verbose: bool = False,
    batch_size: int = 200000,
    percentile: float = 85.0,
    fix_mu: Optional[float] = None,
    val_cells: Optional[dict] = None,
) -> Tuple[float, Optional[Tuple[float, float, float]]]:
    """
    Maximize dataset log-likelihood for one dataset and hypothesis.
    The MLE is the best point found by the two-stage 25³ + 25³ deterministic grid search
    (coarse sweep over the full bounds followed by a fine sweep around the coarse peak).
    When fix_mu is not None, the grid search is 2D (tau × sigma) with mu fixed to the given value.
    steps, lr, lbfgs_steps, and restarts are retained for backward compatibility but are not used.

    val_cells : dict[lin_idx -> set[cell_idx]] or None
        When provided, the grid search and final evaluation use only val-cell contributions.
    """
    rng = rng if rng is not None else np.random.default_rng()
    device = lineages[0]["xb"].device
    dtype = torch.get_default_dtype()

    # enforce positivity for mu due to log(mu) feature
    mu_lo, mu_hi = bounds["mu"]
    bounds = dict(bounds)
    bounds["mu"] = (max(mu_lo, 1e-6), max(mu_hi, max(mu_lo, 1e-6) * 1.01))

    seeds = presample_seeds_dataset(
        lineages, hyp, surrogate, bounds, rng=rng,
        n_samples=presample, topk=presample_topk, batch_size=batch_size, percentile=percentile,
        fix_mu=fix_mu, val_cells=val_cells,
    )

    mu0, tau0, sig0 = seeds[0]
    mu_t = torch.tensor(float(mu0), device=device, dtype=dtype)
    tau_t = torch.tensor(float(tau0), device=device, dtype=dtype)
    sig_t = torch.tensor(float(sig0), device=device, dtype=dtype)

    with torch.no_grad():
        ll = loglik_dataset((mu_t, tau_t, sig_t), hyp, lineages, surrogate, batch_size=batch_size, percentile=percentile, val_cells=val_cells)
        llv = float(ll.detach().cpu())

    if np.isfinite(llv) and llv > -1e20:
        return llv, (mu0, tau0, sig0)
    return -1e30, None


# -----------------------------
# LFC hypothesis
# -----------------------------
def lfc_loglik_per_cell(
    phi: np.ndarray,
    xb: np.ndarray,
    beta: float,
    sigma2: float,
    alpha: np.ndarray,
) -> np.ndarray:
    """
    Per-cell LFC log-likelihood contributions (density over T^k).

    Model: T^k ~ N(mu_T^k, (sigma_T^k)^2)
    where mu_T^k = (log(2) - beta * log(2 * xb^k)) / alpha^k
    and (sigma_T^k)^2 = sigma2 / (alpha^k)^2.

    Equivalently, phi^k = alpha^k * T^k satisfies
      phi^k ~ N(log(2) - beta * log(2 * xb^k), sigma2).
    The Jacobian term log(alpha^k) converts the density from phi^k to T^k.

    Parameters
    ----------
    phi    : 1-D array, pre-computed alpha*T per cell
    xb     : 1-D array, birth sizes per cell
    beta   : LFC slope parameter
    sigma2 : LFC variance (> 0)
    alpha  : 1-D array, per-cell growth rates (alpha^k = phi^k / T^k)

    Returns
    -------
    ll : 1-D numpy array of per-cell log-likelihoods (NaN for invalid cells)
    """
    phi = np.asarray(phi, dtype=float)
    xb  = np.asarray(xb,  dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    valid = np.isfinite(phi) & np.isfinite(xb) & (xb > 0) & (alpha > 0)
    ll = np.full_like(phi, np.nan)
    if not np.any(valid):
        return ll
    sigma2 = max(float(sigma2), 1e-12)
    log_2xb = np.log(np.maximum(2.0 * xb[valid], 1e-12))
    mean    = np.log(2.0) - float(beta) * log_2xb
    res     = (phi[valid] - mean) / np.sqrt(sigma2)
    ll[valid] = np.log(alpha[valid]) - 0.5 * np.log(2.0 * np.pi * sigma2) - 0.5 * res ** 2
    return ll


def _lfc_per_cell_contribs(
    lineages: List[Dict[str, torch.Tensor]],
    beta: float,
    sigma2_zeta: float,
    val_cells: Optional[dict] = None,
) -> np.ndarray:
    """Per-cell Gaussian log-pdf contributions for the LFC hypothesis.

    T^k ~ N((log(2) - beta * log(2 * x_b^k)) / alpha^k, sigma2_zeta / (alpha^k)^2)

    Returns a 1-D numpy array of per-cell log-pdf values.

    val_cells : dict[lin_idx -> set[cell_idx]] or None
        When provided, only cells whose index is in the corresponding set are included.
    """
    phi_list = []
    xb_list = []
    alpha_list = []
    for lin_idx, lin in enumerate(lineages):
        alpha = lin["alpha"].cpu().numpy()
        T = lin["T"].cpu().numpy()
        xb = lin["xb"].cpu().numpy()
        if val_cells is not None:
            allowed = val_cells.get(lin_idx, set())
            keep = np.array([k in allowed for k in range(len(T))], dtype=bool)
            alpha = alpha[keep]
            T = T[keep]
            xb = xb[keep]
        phi_list.append(alpha * T)
        xb_list.append(xb)
        alpha_list.append(alpha)

    if len(phi_list) == 0:
        return np.array([], dtype=float)

    phi_all = np.concatenate(phi_list)
    xb_all = np.concatenate(xb_list)
    alpha_all = np.concatenate(alpha_list)

    valid = np.isfinite(phi_all) & np.isfinite(xb_all) & (xb_all > 0) & (alpha_all > 0)
    phi_all = phi_all[valid]
    xb_all = xb_all[valid]
    alpha_all = alpha_all[valid]

    if len(phi_all) == 0:
        return np.array([], dtype=float)

    return lfc_loglik_per_cell(phi_all, xb_all, beta, sigma2_zeta, alpha_all)


def _build_lfc_data(lineages: List[Dict[str, torch.Tensor]]) -> Optional[dict]:
    """Precompute phi = alpha*T, log(xb), and alpha arrays for LFC contour evaluation.

    Returns dict with 'phi', 'log_xb', and 'alpha' arrays, or None if no valid data.
    """
    phi_parts = []
    xb_parts = []
    alpha_parts = []
    for lin in lineages:
        alpha_np = lin["alpha"].cpu().numpy()
        T_np = lin["T"].cpu().numpy()
        xb_np = lin["xb"].cpu().numpy()
        phi_parts.append(alpha_np * T_np)
        xb_parts.append(xb_np)
        alpha_parts.append(alpha_np)
    if not phi_parts:
        return None
    phi_all = np.concatenate(phi_parts)
    xb_all = np.concatenate(xb_parts)
    alpha_all = np.concatenate(alpha_parts)
    valid = np.isfinite(phi_all) & np.isfinite(xb_all) & (xb_all > 0) & (alpha_all > 0)
    if not valid.any():
        return None
    return {
        "phi": phi_all[valid],
        "log_xb": np.log(np.maximum(2.0 * xb_all[valid], 1e-12)),
        "alpha": alpha_all[valid],
    }


def _lfc_loglik_eval(
    beta: float,
    sigma2_zeta: float,
    lfc_data: dict,
    percentile: float = 85.0,
) -> float:
    """Evaluate trimmed-mean LFC log-likelihood at (beta, sigma2_zeta).

    Parameters
    ----------
    beta : LFC slope parameter
    sigma2_zeta : LFC variance parameter
    lfc_data : dict with 'phi', 'log_xb', and 'alpha' arrays (from _build_lfc_data)
    percentile : trimmed-mean threshold percentile
    """
    phi = lfc_data["phi"]
    xb = np.exp(lfc_data["log_xb"]) / 2.0
    alpha = lfc_data["alpha"]
    contribs = lfc_loglik_per_cell(phi, xb, beta, sigma2_zeta, alpha)
    fin = contribs[np.isfinite(contribs)]
    if len(fin) == 0:
        return -1e30
    threshold = np.percentile(fin, percentile)
    above = fin[fin > threshold]
    return float(np.mean(above)) if len(above) > 0 else -1e30


# -----------------------------
# FPTD surrogate log-likelihood (parameter-free)
# -----------------------------

def fptd_loglik_per_cell(
    sur_fptd: "SurrogateGengamma",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell FPTD log-likelihood contributions for a single lineage.

    Uses the FPTD surrogate model to predict gengamma parameters (a, c, scale) from
    per-cell features (f, xb_norm, alpha, xb_prev_norm) and evaluates
    gengamma_logpdf(T_norm, a, c, scale).

    Parameters
    ----------
    sur_fptd : SurrogateGengamma instance loaded with the FPTD checkpoint (in_dim=14)
    lin      : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    # previous birth size: shift xb by one generation; gen-0 has no predecessor
    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=torch.float32, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_fptd.x_mean.float()) / sur_fptd.x_scale.float()
        Yhat_s = sur_fptd.model(Xs)
        Yhat = Yhat_s * sur_fptd.y_scale.float() + sur_fptd.y_mean.float()

        log_a = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_c = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        log_scale = torch.clamp(Yhat[:, 2], -12.0, 12.0)

        a = torch.exp(log_a)
        c = torch.exp(log_c)
        scale = torch.exp(log_scale)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = gengamma_logpdf(T_t_v, a, c, scale)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def gengamma_ols_loglik_per_cell(
    sur_gengamma_ols: "SurrogateGengammaOLS",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell gengamma OLS log-likelihood contributions for a single lineage.

    Uses the gengamma OLS surrogate to predict (a, c, scale) via linear regression
    on 7 selected features from a 14-feature vector, then evaluates
    gengamma_logpdf(T_norm, a, c, scale) using scipy.special.gammaln.

    Parameters
    ----------
    sur_gengamma_ols : SurrogateGengammaOLS instance loaded from gengamma_ols_surrogate.json
    lin              : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    from scipy.special import gammaln as _gammaln

    f_t     = lin["f"]
    xb_t    = lin["xb"]
    T_t     = lin["T"]
    alpha_t = lin["alpha"]

    n  = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np     = f_t.cpu().numpy()
    xb_np    = xb_t.cpu().numpy()
    T_np     = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np    = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np    = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np    = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np)        & (f_np        > 0)
        & np.isfinite(xb_np)     & (xb_np       > 0)
        & np.isfinite(alpha_np)  & (alpha_np     > 0)
        & np.isfinite(T_np)      & (T_np         > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np  > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np  > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np   > 0)
    )
    if not np.any(valid):
        return ll

    eps          = 1e-12
    f_v          = f_np[valid]
    xb_v         = xb_np[valid]
    alpha_v      = alpha_np[valid]
    T_v          = T_np[valid]
    xb_prev_v    = xb_prev_np[valid]
    xd_prev_v    = xd_prev_np[valid]
    T_prev_v     = T_prev_np[valid]

    log_f        = np.log(np.maximum(f_v,         eps))
    log_xb       = np.log(np.maximum(xb_v,        eps))
    log_alpha    = np.log(np.maximum(alpha_v,      eps))
    log_xb_prev  = np.log(np.maximum(xb_prev_v,   eps))

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14)

    a_v, c_v, scale_v = sur_gengamma_ols.predict_params(feats_np)

    a_v     = np.clip(a_v,     eps, 1e8)
    c_v     = np.clip(c_v,     eps, 1e8)
    scale_v = np.clip(scale_v, eps, 1e8)
    T_v_cl  = np.clip(T_v,     eps, 1e12)

    x_over_s     = np.clip(T_v_cl / scale_v, eps, 1e12)
    log_x_over_s = np.log(x_over_s)
    pow_term     = np.clip(x_over_s ** c_v, 0.0, 1e12)

    ll_v = (
        np.log(c_v)
        - np.log(scale_v)
        - _gammaln(a_v)
        + (a_v * c_v - 1.0) * log_x_over_s
        - pow_term
    )

    ll[valid] = ll_v
    return ll


def gamma_loglik_per_cell(
    sur_gamma: "SurrogateGamma",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Gamma log-likelihood contributions for a single lineage.

    Uses the Gamma surrogate model to predict (log_k, log_theta) from
    per-cell features and evaluates gamma_logpdf(T_norm, k, theta).

    Parameters
    ----------
    sur_gamma : SurrogateGamma instance loaded with Gamma checkpoint (in_dim=14)
    lin       : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_gamma.x_mean) / sur_gamma.x_scale
        Yhat_s = sur_gamma.model(Xs)
        Yhat = Yhat_s * sur_gamma.y_scale + sur_gamma.y_mean

        log_k = torch.clamp(Yhat[:, 0], -12.0, 12.0)
        log_theta = torch.clamp(Yhat[:, 1], -12.0, 12.0)

        k = torch.exp(log_k)
        theta = torch.exp(log_theta)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = gamma_logpdf(T_t_v, k, theta)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def gaussian_loglik_per_cell(
    sur_gaussian: "SurrogateGaussian",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Gaussian log-likelihood contributions for a single lineage.

    Uses the Gaussian surrogate model to predict (mu, log_sigma) from
    per-cell features and evaluates gaussian_logpdf(T_norm, mu, sigma).

    Parameters
    ----------
    sur_gaussian : SurrogateGaussian instance loaded with Gaussian checkpoint (in_dim=14)
    lin          : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_gaussian.x_mean) / sur_gaussian.x_scale
        Yhat_s = sur_gaussian.model(Xs)
        Yhat = Yhat_s * sur_gaussian.y_scale + sur_gaussian.y_mean

        mu = Yhat[:, 0]
        log_sigma = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        sigma = torch.exp(log_sigma)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = gaussian_logpdf(T_t_v, mu, sigma)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def lognormal_loglik_per_cell(
    sur_lognormal: "SurrogateLogNormal",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Log-normal log-likelihood contributions for a single lineage.

    Uses the LogNormal surrogate model to predict (mu_ln, log_sigma_ln) from
    per-cell features and evaluates lognormal_logpdf(T_norm, mu_ln, sigma_ln).

    Parameters
    ----------
    sur_lognormal : SurrogateLogNormal instance loaded with LogNormal checkpoint (in_dim=14)
    lin           : lineage dict from lineage_tensors (must contain 'f', 'xb', 'T', 'alpha')

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    f_t = lin["f"]
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    f_np = f_t.cpu().numpy()
    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    # Use xd from lin if available, otherwise reconstruct
    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0]  = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0]  = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(f_np) & (f_np > 0)
        & np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np)  & (T_prev_np  > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    f_v = f_np[valid]
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    xd_prev_v = xd_prev_np[valid]
    T_prev_v  = T_prev_np[valid]

    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, 50.0)

    log_xd_prev    = np.log(np.maximum(xd_prev_v,    eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev     = np.log(np.maximum(T_prev_v,     eps))

    feats_np = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    )  # (M, 14) where M = number of valid cells
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_lognormal.x_mean) / sur_lognormal.x_scale
        Yhat_s = sur_lognormal.model(Xs)
        Yhat = Yhat_s * sur_lognormal.y_scale + sur_lognormal.y_mean

        mu_ln     = Yhat[:, 0]
        log_sigma_ln = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        sigma_ln  = torch.exp(log_sigma_ln)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = lognormal_logpdf(T_t_v, mu_ln, sigma_ln)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def lognormal_lasso_C_loglik_per_cell(
    sur_lasso: "SurrogateLassoLogNormal",
    lin: Dict[str, torch.Tensor],
    alpha_cap: float = 50.0,
) -> np.ndarray:
    """Per-cell LogNormal-Lasso-C log-likelihood contributions for a single lineage.

    Generation-0 cells (no previous cell) receive NaN.

    ``xb`` is used as a proxy for ``f`` (birth fraction) in the feature vector,
    consistent with how the OLS surrogate was trained in ``train_fptd_real_data.py``.
    """
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    if n < 2:
        return ll

    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    if "xd" in lin:
        xd_np = lin["xd"].cpu().numpy()
    else:
        xd_np = xb_np * np.exp(alpha_np * T_np)

    xd_prev_np = np.empty_like(xd_np)
    xd_prev_np[0] = np.nan
    xd_prev_np[1:] = xd_np[:-1]

    T_prev_np = np.empty_like(T_np)
    T_prev_np[0] = np.nan
    T_prev_np[1:] = T_np[:-1]

    valid = (
        np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
        & np.isfinite(xd_prev_np) & (xd_prev_np > 0)
        & np.isfinite(T_prev_np) & (T_prev_np > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]
    xd_prev_v = xd_prev_np[valid]
    T_prev_v = T_prev_np[valid]

    # Use xb as proxy for f (birth fraction) — consistent with OLS surrogate training
    f_v = xb_v
    log_f = np.log(np.maximum(f_v, eps))
    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    # Previous cell's growth rate: alpha_prev = clip(log(xd_prev/xb_prev) / T_prev, eps, alpha_cap)
    alpha_prev_v = np.log(np.maximum(xd_prev_v, eps) / np.maximum(xb_prev_v, eps)) / np.maximum(T_prev_v, eps)
    alpha_prev_v = np.clip(alpha_prev_v, eps, alpha_cap)

    log_xd_prev = np.log(np.maximum(xd_prev_v, eps))
    log_alpha_prev = np.log(np.maximum(alpha_prev_v, eps))
    log_T_prev = np.log(np.maximum(T_prev_v, eps))

    # Build (M, 14) feature matrix and predict with vectorised surrogate
    X_full = np.stack(
        [f_v, xb_v, alpha_v, log_f, log_xb, log_alpha,
         xb_prev_v, log_xb_prev,
         xd_prev_v, log_xd_prev, alpha_prev_v, log_alpha_prev,
         T_prev_v, log_T_prev],
        axis=1,
    ).astype(float)

    mu_ln, sigma_ln = sur_lasso.predict(X_full)
    sigma_ln = np.maximum(sigma_ln, eps)

    log_T_v = np.log(np.maximum(T_v, eps))
    ll_v = (-log_T_v
            - 0.5 * np.log(2.0 * np.pi)
            - np.log(sigma_ln)
            - 0.5 * ((log_T_v - mu_ln) / sigma_ln) ** 2)

    ll[valid] = ll_v
    return ll


def fptd_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_fptd: "SurrogateGengamma",
    percentile: float = 0.0,
    val_cells: dict | None = None,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the FPTD model.

    Unlike sizer/adder/LFC, no optimization is needed — the FPTD model takes
    per-cell features directly and outputs gengamma parameters.

    Parameters
    ----------
    lineages   : list of lineage dicts (from lineage_tensors, must have 'f' key)
    sur_fptd   : SurrogateGengamma loaded with FPTD checkpoint (in_dim=14)
    percentile : bottom percentile of per-cell LL contributions to discard
                 before computing the mean (default 0.0 = no trimming).
                 Should match the --ll-percentile argument used for sizer/adder/LFC
                 to ensure comparable log-likelihood values.

    Returns
    -------
    float : trimmed mean per-cell log-likelihood across all valid cells, or np.nan if none
    """
    all_ll = []
    for lin_idx, lin in enumerate(lineages):
        if "f" not in lin:
            continue
        ll = fptd_loglik_per_cell(sur_fptd, lin)
        if val_cells is not None:
            allowed = val_cells.get(lin_idx, set())
            mask = np.array([i in allowed for i in range(len(ll))], dtype=bool)
            ll = ll[mask]
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def gamma_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_gamma: "SurrogateGamma",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Gamma model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = gamma_loglik_per_cell(sur_gamma, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def gaussian_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_gaussian: "SurrogateGaussian",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Gaussian model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = gaussian_loglik_per_cell(sur_gaussian, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def lognormal_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_lognormal: "SurrogateLogNormal",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Log-normal model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = lognormal_loglik_per_cell(sur_lognormal, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def gengamma_ols_ll_dataset(
    lineages: list,
    sur: "SurrogateGengammaOLS",
    percentile: float = 20.0,
) -> float:
    """Dataset-level percentile-mean LL for the gengamma OLS surrogate."""
    parts = []
    for lin in lineages:
        try:
            _ll = gengamma_ols_loglik_per_cell(sur, lin)
            _fin = _ll[np.isfinite(_ll)]
            if _fin.size > 0:
                parts.append(_fin)
        except Exception:
            pass
    if not parts:
        return float("nan")
    all_ll = np.concatenate(parts)
    if all_ll.size == 0:
        return float("nan")
    _pct = float(np.percentile(all_ll, percentile))
    _above = all_ll[all_ll > _pct]
    return float(np.mean(_above)) if len(_above) > 0 else float("nan")


def fit_baseline_gengamma(
    lineages: List[Dict[str, torch.Tensor]],
    val_cells: Optional[dict] = None,
) -> Optional[Tuple[float, float, float]]:
    """Fit a generalized gamma distribution (loc=0) to all finite positive T values
    across the given lineages.

    Parameters
    ----------
    lineages  : list of lineage dicts (from lineage_tensors), each must have a 'T' key.
    val_cells : dict[lin_idx -> set[cell_idx]] or None
                When provided, only T values from val cells are used for fitting.

    Returns
    -------
    (a, c, scale) scipy gengamma parameters, or None if fitting fails.
    """
    from scipy.stats import gengamma as _scipy_gengamma
    T_all = []
    for lin_idx, lin in enumerate(lineages):
        T_np = lin["T"].cpu().numpy()
        if val_cells is not None:
            allowed = val_cells.get(lin_idx, set())
            mask = np.array([k in allowed for k in range(len(T_np))], dtype=bool)
            T_np = T_np[mask]
        fin = T_np[np.isfinite(T_np) & (T_np > 0)]
        if fin.size > 0:
            T_all.append(fin)
    if not T_all:
        return None
    T_pool = np.concatenate(T_all)
    if T_pool.size < 5:
        return None
    try:
        a, c, loc, scale = _scipy_gengamma.fit(T_pool, floc=0)
        if not (np.isfinite(a) and np.isfinite(c) and np.isfinite(scale) and a > 0 and c > 0 and scale > 0):
            return None
        return (float(a), float(c), float(scale))
    except Exception:
        return None


def baseline_loglik_per_cell(
    lin: Dict[str, torch.Tensor],
    baseline_params: Tuple[float, float, float],
) -> np.ndarray:
    """Per-cell baseline log-likelihood: log q_bench(T^k) for all cells in a lineage.

    Parameters
    ----------
    lin             : lineage dict from lineage_tensors (must have 'T')
    baseline_params : (a, c, scale) from fit_baseline_gengamma

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
    """
    from scipy.special import gammaln as _gammaln
    T_np = lin["T"].cpu().numpy()
    n = len(T_np)
    ll = np.full(n, np.nan, dtype=float)

    a, c, scale = baseline_params
    eps = 1e-12
    valid = np.isfinite(T_np) & (T_np > 0)
    if not np.any(valid):
        return ll

    T_v = T_np[valid]
    T_v = np.clip(T_v, eps, None)
    scale_c = max(scale, eps)
    a_c = max(a, eps)
    c_c = max(c, eps)

    x_over_s = np.clip(T_v / scale_c, eps, 1e12)
    log_x_over_s = np.log(x_over_s)
    pow_term = np.clip(x_over_s ** c_c, 0.0, 1e12)

    ll_v = (
        np.log(c_c)
        - np.log(scale_c)
        - _gammaln(a_c)
        + (a_c * c_c - 1.0) * log_x_over_s
        - pow_term
    )
    ll[valid] = ll_v
    return ll


def baseline_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    baseline_params: Tuple[float, float, float],
    percentile: float = 5.0,
    val_cells: Optional[dict] = None,
) -> float:
    """Dataset-level trimmed-mean per-cell log-likelihood under the baseline model.

    Parameters
    ----------
    lineages        : list of lineage dicts
    baseline_params : (a, c, scale) from fit_baseline_gengamma
    percentile      : bottom percentile to discard before computing mean
    val_cells       : dict[lin_idx -> set[cell_idx]] or None
                      When provided, only cells in the set contribute to the mean.

    Returns
    -------
    float : trimmed mean per-cell log-likelihood, or np.nan if none valid
    """
    all_ll = []
    for lin_idx, lin in enumerate(lineages):
        ll = baseline_loglik_per_cell(lin, baseline_params)
        if val_cells is not None:
            allowed = val_cells.get(lin_idx, set())
            mask = np.array([k in allowed for k in range(len(ll))], dtype=bool)
            ll = ll[mask]
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)
    if not all_ll:
        return np.nan
    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan
    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))
    return float(np.mean(all_fin))


def lognormal_lasso_C_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_lasso: "SurrogateLassoLogNormal",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the Lasso LogNormal-C model."""
    all_ll = []
    for lin in lineages:
        if "f" not in lin:
            continue
        ll = lognormal_lasso_C_loglik_per_cell(sur_lasso, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


# Indices of the 6 reduced features within the 14-feature vector, for reference.
# 14-feature order: f(0), xb_norm(1), alpha(2), log_f(3), log_xb_norm(4),
#   log_alpha(5), xb_prev_norm(6), log_xb_prev_norm(7), xd_prev_norm(8),
#   log_xd_prev_norm(9), alpha_prev(10), log_alpha_prev(11), T_prev(12), log_T_prev(13)
# Reduced 6 features: xb_norm(1), alpha(2), xb_prev_norm(6), log_xb_norm(4),
#   log_alpha(5), log_xb_prev_norm(7)


def lognormal_reduced_loglik_per_cell(
    sur_lognormal_red: "SurrogateLogNormal",
    lin: Dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-cell Log-normal log-likelihood for the reduced 6-feature network.

    Uses only xb_norm, alpha, xb_prev_norm, log_xb_norm, log_alpha,
    log_xb_prev_norm (no birth-fraction ``f`` required).

    Parameters
    ----------
    sur_lognormal_red : SurrogateLogNormal instance loaded with the
        6-feature checkpoint (in_dim=6).
    lin : lineage dict from lineage_tensors (must contain 'xb', 'T', 'alpha').

    Returns
    -------
    ll : 1-D numpy array of per-cell log-pdf values (NaN for invalid cells).
         The first cell in each lineage (no predecessor) receives NaN.
    """
    xb_t = lin["xb"]
    T_t = lin["T"]
    alpha_t = lin["alpha"]

    device = xb_t.device
    dtype = torch.get_default_dtype()
    n = xb_t.shape[0]
    ll = np.full(n, np.nan, dtype=float)

    if n < 2:
        return ll

    xb_np = xb_t.cpu().numpy()
    T_np = T_t.cpu().numpy()
    alpha_np = alpha_t.cpu().numpy()

    xb_prev_np = np.empty_like(xb_np)
    xb_prev_np[0] = np.nan
    xb_prev_np[1:] = xb_np[:-1]

    valid = (
        np.isfinite(xb_np) & (xb_np > 0)
        & np.isfinite(alpha_np) & (alpha_np > 0)
        & np.isfinite(T_np) & (T_np > 0)
        & np.isfinite(xb_prev_np) & (xb_prev_np > 0)
    )
    if not np.any(valid):
        return ll

    eps = 1e-12
    xb_v = xb_np[valid]
    alpha_v = alpha_np[valid]
    T_v = T_np[valid]
    xb_prev_v = xb_prev_np[valid]

    log_xb = np.log(np.maximum(xb_v, eps))
    log_alpha = np.log(np.maximum(alpha_v, eps))
    log_xb_prev = np.log(np.maximum(xb_prev_v, eps))

    # Build (M, 6) feature matrix in the order expected by the reduced network:
    # [xb_norm, alpha, xb_prev_norm, log_xb_norm, log_alpha, log_xb_prev_norm]
    feats_np = np.stack(
        [xb_v, alpha_v, xb_prev_v, log_xb, log_alpha, log_xb_prev],
        axis=1,
    )  # (M, 6)
    feats_t = torch.tensor(feats_np, dtype=dtype, device=device)

    with torch.no_grad():
        Xs = (feats_t - sur_lognormal_red.x_mean) / sur_lognormal_red.x_scale
        Yhat_s = sur_lognormal_red.model(Xs)
        Yhat = Yhat_s * sur_lognormal_red.y_scale + sur_lognormal_red.y_mean

        mu_ln = Yhat[:, 0]
        log_sigma_ln = torch.clamp(Yhat[:, 1], -12.0, 12.0)
        sigma_ln = torch.exp(log_sigma_ln)

        T_t_v = torch.tensor(T_v, dtype=dtype, device=device)
        ll_v = lognormal_logpdf(T_t_v, mu_ln, sigma_ln)

    ll[valid] = ll_v.cpu().numpy()
    return ll


def lognormal_reduced_ll_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    sur_lognormal_red: "SurrogateLogNormal",
    percentile: float = 0.0,
) -> float:
    """Dataset-level mean per-cell log-likelihood under the reduced 6-feature Log-normal model."""
    all_ll = []
    for lin in lineages:
        ll = lognormal_reduced_loglik_per_cell(sur_lognormal_red, lin)
        fin = ll[np.isfinite(ll)]
        if fin.size > 0:
            all_ll.append(fin)

    if not all_ll:
        return np.nan

    all_fin = np.concatenate(all_ll)
    if all_fin.size == 0:
        return np.nan

    if percentile > 0.0:
        min_ll = np.percentile(all_fin, percentile)
        above = all_fin[all_fin > min_ll]
        if above.size == 0:
            return np.nan
        return float(np.mean(above))

    return float(np.mean(all_fin))


def fit_lfc_mle_dataset(
    lineages: List[Dict[str, torch.Tensor]],
    bounds_lfc: Dict[str, Tuple[float, float]],
    percentile: float = 85.0,
    val_cells: Optional[dict] = None,
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """MLE for the LFC hypothesis using a two-stage 100x100 coarse-to-fine grid search.

    T^k ~ N((log(2) - beta * log(2 * x_b^k)) / alpha^k, sigma2_zeta / (alpha^k)^2)

    Parameters
    ----------
    lineages : list of lineage dicts (from lineage_tensors)
    bounds_lfc : dict with keys "beta" and "sigma2_zeta", each a (lo, hi) tuple
    percentile : trimmed-mean percentile threshold (same as sizer/adder)
    val_cells  : dict[lin_idx -> set[cell_idx]] or None
                 When provided, the grid search uses only val-cell contributions.

    Returns
    -------
    (ll_lfc, (beta_hat, sigma2_zeta_hat))  or  (-1e30, None) on failure
    """
    # Search bounds
    beta_lo, beta_hi = bounds_lfc["beta"]
    sigma2_lo, sigma2_hi = bounds_lfc["sigma2_zeta"]

    # Stage 1: 100 x 100 coarse grid
    beta_coarse = np.linspace(beta_lo, beta_hi, 100)
    # 100 log-spaced values in (sigma2_lo, sigma2_hi]; _s2_lo_safe avoids log(0),
    # and the max(...) ensures a valid range if sigma2_hi is very close to sigma2_lo.
    _s2_lo_safe = max(sigma2_lo, 1e-12)  # avoid log(0)
    sigma2_coarse = np.logspace(np.log10(_s2_lo_safe), np.log10(max(sigma2_hi, _s2_lo_safe * 1.01)), 100)

    def _eval(b, s2):
        contribs = _lfc_per_cell_contribs(lineages, b, s2, val_cells=val_cells)
        fin = contribs[np.isfinite(contribs)]
        if len(fin) == 0:
            return -1e30
        threshold = np.percentile(fin, percentile)
        above = fin[fin > threshold]
        return float(np.mean(above)) if len(above) > 0 else -1e30

    best_ll = -1e30
    best_beta = beta_coarse[0]
    best_sigma2 = sigma2_coarse[0]

    for b in beta_coarse:
        for s2 in sigma2_coarse:
            ll = _eval(b, s2)
            if ll > best_ll:
                best_ll = ll
                best_beta = b
                best_sigma2 = s2

    # Stage 2: 100 x 100 fine grid centered on Stage-1 peak (±1 coarse step, clipped)
    coarse_beta_step = (beta_hi - beta_lo) / 99.0
    coarse_log_sigma2_step = (np.log10(max(sigma2_hi, _s2_lo_safe * 1.01)) - np.log10(_s2_lo_safe)) / 99.0

    b_lo2 = max(beta_lo, best_beta - coarse_beta_step)
    b_hi2 = min(beta_hi, best_beta + coarse_beta_step)

    # Fine grid for sigma2: ±1 coarse step in log-space, clipped to bounds
    s_lo2 = max(_s2_lo_safe, best_sigma2 * 10**(-coarse_log_sigma2_step))
    s_hi2 = min(sigma2_hi, best_sigma2 * 10**(coarse_log_sigma2_step))
    s_hi2 = max(s_hi2, s_lo2 * (1 + 1e-10))  # ensure s_hi2 > s_lo2 for logspace

    beta_fine = np.linspace(b_lo2, b_hi2, 100)
    sigma2_fine = np.logspace(np.log10(s_lo2), np.log10(s_hi2), 100)

    for b in beta_fine:
        for s2 in sigma2_fine:
            ll = _eval(b, s2)
            if ll > best_ll:
                best_ll = ll
                best_beta = b
                best_sigma2 = s2

    if np.isfinite(best_ll) and best_ll > -1e20:
        return best_ll, (float(best_beta), float(best_sigma2))
    return -1e30, None


# -----------------------------
# Misc
# -----------------------------
def infer_truth_from_name(path: str) -> str:
    name = Path(path).name.lower()
    if "adder" in name:
        return "adder"
    if "sizer" in name:
        return "sizer"
    if "lfc" in name:
        return "lfc"
    return "unknown"


def _try_dataset_gt(gt_theta_u_list, U0, T0):
    """
    Attempt to extract a dataset-level GT theta_u if the synthetic dataset provides it.
    Many synthetic generators store the same GT theta per lineage. If so, return it.
    Otherwise return NaNs.
    """
    if gt_theta_u_list is None or len(gt_theta_u_list) == 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    mus, taus, sigs = [], [], []
    for entry in gt_theta_u_list:
        if isinstance(entry, dict):
            mus.append(float(entry.get("mu_u", np.nan)))
            taus.append(float(entry.get("tau_u", np.nan)))
            sigs.append(float(entry.get("sigma_u", np.nan)))

    mus = np.asarray(mus, dtype=float)
    taus = np.asarray(taus, dtype=float)
    sigs = np.asarray(sigs, dtype=float)

    if np.all(~np.isfinite(mus)) or np.all(~np.isfinite(taus)) or np.all(~np.isfinite(sigs)):
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    # Use medians (robust) as a dataset-level GT summary
    gt_mu = float(np.nanmedian(mus))
    gt_tau = float(np.nanmedian(taus))
    gt_sig = float(np.nanmedian(sigs))

    gt_mu_dim = gt_mu / U0 if np.isfinite(gt_mu) else np.nan
    gt_sig_dim = gt_sig / U0 if np.isfinite(gt_sig) else np.nan
    gt_tau_dim = gt_tau / T0 if np.isfinite(gt_tau) else np.nan

    return (gt_mu, gt_tau, gt_sig, gt_mu_dim, gt_tau_dim, gt_sig_dim)


# -----------------------------
# Main driver
# -----------------------------
ALL_MECHANISMS = ["sizer", "adder", "lfc", "fptd", "gamma", "gaussian", "lognormal", "lognormal_lasso_C", "lognormal_ols_C", "lognormal_reduced", "gengamma_ols", "baseline"]
