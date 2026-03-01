#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 22 19:26:02 2025

@author: ron.teichner
"""

import torch
import math
from torch import nn
import numpy as np
import sys
#import copy
import matplotlib.pyplot as plt
import torchsde
#from scipy import interpolate
from scipy.optimize import minimize
import os.path
import pickle
import pandas as pd
from torch.utils.data import Dataset#, DataLoader
from ot.lp import wasserstein_1d
from typing import Tuple, Dict, Any, Optional

class FPTDTestDataset(Dataset):
    def __init__(self, mechanismType):
        self.mechanismType = mechanismType
        self.batch_size = 100000
        
        self.datasetSize = 1024
        
        if mechanismType == 'sizer':
            self.csv_path = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_sizer.csv'
        elif mechanismType == 'adder':
            self.csv_path = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_adder.csv'
        

    def __len__(self):
        return self.datasetSize

    def __getitem__(self, idx):
        
        params, hist, FTPs = rand_FTPD_wrapper(self.csv_path, self.batch_size, self.mechanismType)
        
        return params, torch.tensor(hist, dtype=torch.float)



def ou_exact_step(u, mu, sigma, tau, dt, *, generator=None):
    """
    Exact OU update for:
        du = (mu - u)/tau dt + sqrt(2*sigma^2/tau) dW
    Produces exact samples at grid points. (OU Gaussian transition)
    """
    # Make sure everything is a tensor on the same device/dtype as u
    mu    = torch.as_tensor(mu,    device=u.device, dtype=u.dtype)
    sigma = torch.as_tensor(sigma, device=u.device, dtype=u.dtype)
    tau   = torch.as_tensor(tau,   device=u.device, dtype=u.dtype)
    dt    = torch.as_tensor(dt,    device=u.device, dtype=u.dtype)

    phi = torch.exp(-dt / tau)
    s = sigma * torch.sqrt(1.0 - phi * phi)

    if generator is None:
        z = torch.randn_like(u)
    else:
        # randn_like(generator=...) not supported in some torch versions
        z = torch.randn(u.shape, device=u.device, dtype=u.dtype, generator=generator)

    return mu + (u - mu) * phi + s * z


def simulate_fpt_ou_exact(
    *,
    u0, xb, alpha, mu_u, sigma_u, tau_u,
    batch_size: int,
    t_step: float,
    n_steps: int,
    mechanismType: str,
    device=None,
    generator=None,
    return_u: bool = False,
    track_indices=None,   # list/np array/torch tensor of indices to store
):
    device = device or "cpu"
    dtype = torch.float32

    # Scalars -> tensors
    u = torch.full((batch_size,), float(u0), device=device, dtype=dtype)
    mu  = torch.tensor(float(mu_u), device=device, dtype=dtype)
    sig = torch.tensor(float(sigma_u), device=device, dtype=dtype)
    tau = torch.tensor(float(tau_u), device=device, dtype=dtype)
    xb_t = torch.tensor(float(xb), device=device, dtype=dtype)
    a    = torch.tensor(float(alpha), device=device, dtype=dtype)
    dt   = torch.tensor(float(t_step), device=device, dtype=dtype)

    crossed = torch.zeros((batch_size,), device=device, dtype=torch.bool)
    t_cross = torch.full((batch_size,), float("nan"), device=device, dtype=dtype)
    xd_cross = torch.full((batch_size,), float("nan"), device=device, dtype=dtype)

    # ---- optional u storage for plotting ----
    u_store = None
    if return_u:
        if track_indices is None:
            # WARNING: storing all batch trajectories is huge; do this only for small batch_size.
            track_indices = torch.arange(batch_size, device=device)
        else:
            track_indices = torch.as_tensor(track_indices, device=device)

        n_track = track_indices.numel()
        u_store = torch.empty((n_steps, n_track, 1), device=device, dtype=dtype)
        u_store[0, :, 0] = u[track_indices]  # t=0

    # ---- time stepping ----
    for k in range(1, n_steps):
        t = dt * k  # tensor time

        # exact OU step
        u = ou_exact_step(u, mu, sig, tau, dt, generator=generator)

        # store subset trajectory
        if return_u:
            u_store[k, :, 0] = u[track_indices]

        # barrier and crossing condition
        if mechanismType == "sizer":
            barrier_val = xb_t * torch.exp(a * t)     # scalar
            cond = barrier_val > u
            xd_val = barrier_val                      # scalar xd
        elif mechanismType == "adder":
            delta = xb_t * torch.exp(a * t) - xb_t    # scalar
            cond = delta > u
            xd_val = delta + xb_t                     # scalar xd
        else:
            raise ValueError(f"Unknown mechanismType: {mechanismType}")

        newly = cond & (~crossed)
        if newly.any():
            t_cross[newly] = t
            xd_cross[newly] = xd_val  # scalar broadcast OK
            crossed[newly] = True

        if crossed.all():
            break

    return t_cross, xd_cross, u_store

# --- add this helper near draw_param_set_from_csv ---
def _valid_sample(sp: dict, mechanism: str) -> bool:
    # Must-have keys
    for k in ["u0", "xb", "alpha", "theta_u"]:
        if k not in sp:
            return False
    mu, tau, sigma = sp["theta_u"]
    # finite checks
    vals = [sp["u0"], sp["xb"], sp["alpha"], mu, tau, sigma]
    if not all(np.isfinite(v) for v in vals):
        return False
    # positivity where needed
    if not (sp["u0"] > 0 and sp["xb"] > 0 and sigma > 0 and tau > 0 and sp["alpha"] > 0):
        return False
    # (mu can be any real)
    # Optional: enforce upper/lower ranges if you wish
    return True

def compute_dynamic_maxT_from_csv(
    csv_path: str,
    mechanism: str,
    *,
    sizer_xb_frac=(0.3, 0.7),
    adder_xb_lim=(0.2, 2.0),
    m_sigma: float = 2.5,         # how conservative the OU target u* = mu + m*sigma
    relax_mult: float = 6.0,      # relaxation buffer: T_relax = relax_mult * tau
    quantile: float = 0.98,       # dataset-level quantile for final maxT
    alpha_fallback: float = 1.0,  # used if gamma params are missing/invalid (in CSV units)
    eps: float = 1e-9
) -> float:
    """
    Compute a dataset-driven simulation horizon (maxT) from the CSV.
    Works for both physical- and dimensionless-CSV outputs; values are in the CSV's time units.

    Strategy:
      For each (dataset, mechanism) row:
        - alpha_typ = shape*scale if available (>0), else alpha_fallback
        - u* = mu + m_sigma*sigma
        - x_b_typ = f_min*mu (sizer)  OR  x_b_min (adder)
        - T_cross = (1/alpha_typ)*log(u*/x_b_typ)  [sizer]
                  = (1/alpha_typ)*log(1 + u*/x_b_typ)  [adder]
        - T_relax = relax_mult * tau
        - T_row   = max(T_cross, T_relax)
      Return quantile over rows.
    """
    mech = str(mechanism).lower()
    if mech not in ("sizer", "adder"):
        raise ValueError("mechanism must be 'sizer' or 'adder'")

    df = pd.read_csv(csv_path)
    req = {"hypothesis", "mu_hat", "tau_hat", "sigma_hat"}
    miss = list(req - set(df.columns))
    if miss:
        raise ValueError(f"CSV missing required columns: {miss}")

    sub = df[df["hypothesis"].astype(str).str.lower() == mech].copy()
    if len(sub) == 0:
        raise ValueError(f"No rows with hypothesis='{mech}' in {csv_path}")

    # Extract arrays
    mu    = pd.to_numeric(sub["mu_hat"], errors="coerce").to_numpy(float)
    tau   = pd.to_numeric(sub["tau_hat"], errors="coerce").to_numpy(float)
    sigma = pd.to_numeric(sub["sigma_hat"], errors="coerce").to_numpy(float)

    # Typical alpha (Gamma mean) if present and valid; else fallback
    if {"gamma_shape_hat", "gamma_scale_hat"} <= set(sub.columns):
        k  = pd.to_numeric(sub["gamma_shape_hat"], errors="coerce").to_numpy(float)
        th = pd.to_numeric(sub["gamma_scale_hat"], errors="coerce").to_numpy(float)
        alpha_typ = np.where((np.isfinite(k) & np.isfinite(th) & (k > 0) & (th > 0)),
                             k * th, alpha_fallback)
    else:
        alpha_typ = np.full_like(mu, alpha_fallback)

    # Conservative target threshold u* = mu + m_sigma * sigma
    u_star = mu + m_sigma * sigma
    u_star = np.maximum(u_star, eps)

    if mech == "sizer":
        f_min = float(min(sizer_xb_frac))
        # Use a typical xb at the low end (longest crossing): xb ≈ f_min * mu
        xb_typ = np.maximum(f_min * mu, eps)
        # T_cross
        ratio = np.maximum(u_star / xb_typ, eps)
        T_cross = np.log(ratio) / np.maximum(alpha_typ, eps)
    else:
        # adder
        xb_min = float(adder_xb_lim[0])
        xb_typ = np.maximum(xb_min, eps)
        T_cross = np.log(1.0 + u_star / xb_typ) / np.maximum(alpha_typ, eps)

    # Relaxation buffer
    T_relax = relax_mult * tau

    # Row-wise horizon and final quantile
    T_row = np.maximum(T_cross, T_relax)
    # Remove any non-finite values safely
    T_row = T_row[np.isfinite(T_row)]
    if len(T_row) == 0:
        # last-resort fallback
        return float(relax_mult * np.nanmax(tau))

    return float(np.quantile(T_row, quantile))

class FPTDDataset(Dataset):
    def __init__(self, mechanismType, datasetType):
        self.mechanismType = mechanismType
        self.batch_size = 100000
        self.sdeRes = "exact_ou"   # informational only now
        

        if datasetType == "validation":
            self.cache_filename = f"{mechanismType}_validationData.pkl"
            self.datasetSize = 20000
        elif datasetType == "train":
            self.cache_filename = f"{mechanismType}_trainData.pkl"
            self.datasetSize = 20000
        else:
            raise ValueError("datasetType must be 'train' or 'validation'")

        self.csv_path_sizer = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_sizer.csv'
        self.csv_path_adder = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_adder.csv'
        
        if mechanismType == 'sizer':
            self.csv_path = self.csv_path_sizer
        elif mechanismType == 'adder':
            self.csv_path = self.csv_path_adder
     
        self.maxT_sizer = compute_dynamic_maxT_from_csv(
            self.csv_path_sizer,
            'sizer',
            sizer_xb_frac=(0.3, 0.7),    # matches your sampler in draw_param_set_from_csv
            adder_xb_lim=(0.2, 2.0),     # matches your sampler in draw_param_set_from_csv
            m_sigma=2.5,                 # 2.5σ target
            relax_mult=6.0,              # 6τ buffer
            quantile=0.98,               # 98th percentile across datasets
            alpha_fallback=1.0           # safe default if gamma params missing
        )
        
        self.maxT_adder = compute_dynamic_maxT_from_csv(
            self.csv_path_adder,
            'adder',
            sizer_xb_frac=(0.3, 0.7),    # matches your sampler in draw_param_set_from_csv
            adder_xb_lim=(0.2, 2.0),     # matches your sampler in draw_param_set_from_csv
            m_sigma=2.5,                 # 2.5σ target
            relax_mult=6.0,              # 6τ buffer
            quantile=0.98,               # 98th percentile across datasets
            alpha_fallback=1.0           # safe default if gamma params missing
        )
        
        # NEW:
        self.maxT = np.max([self.maxT_sizer, self.maxT_adder])
        self.minT = 0.2

        chunk_size = 1024#64  # checkpoint every 64 samples

        if not os.path.isfile(self.cache_filename):
            params_list, hist_list, FTPs_list = [], [], []
            start_i = 0
        else:
            with open(self.cache_filename, "rb") as f:
                existing = pickle.load(f)
            params_list = existing["params_list"]
            hist_list = existing["hist_list"]
            FTPs_list = existing["FTPs_list"]
            if len(params_list) < self.datasetSize:
                print(f"{datasetType}: resuming — loaded {len(params_list)}/{self.datasetSize}, generating {self.datasetSize - len(params_list)} more...")
                start_i = len(params_list)
            else:
                start_i = self.datasetSize

        if start_i < self.datasetSize:
            for i in range(start_i, self.datasetSize):
                if i % 25 == 0:
                    print(f"{datasetType}: generating {i}/{self.datasetSize}")

                params, hist, FTPs = rand_FTPD_wrapper(
                    self.csv_path,
                    self.batch_size, self.mechanismType,
                    sdeRes="exact_ou", maxT=self.maxT, minT=self.minT
                )
                params_list.append(params)
                hist_list.append(torch.tensor(hist, dtype=torch.float))
                FTPs_list.append(FTPs)

                # checkpoint safely (count new samples only)
                new_count = i - start_i + 1
                if new_count % chunk_size == 0 or new_count == (self.datasetSize - start_i):
                    tmp = self.cache_filename + ".tmp"
                    with open(tmp, "wb") as f:
                        pickle.dump({"params_list": params_list, "hist_list": hist_list, 'FTPs_list': FTPs_list}, f)
                    os.replace(tmp, self.cache_filename)

        with open(self.cache_filename, "rb") as f:
            data = pickle.load(f)
        self.params_list = data["params_list"]
        self.hist_list = data["hist_list"]
        self.FTPs_list = data["FTPs_list"]
        self.datasetSize = len(self.params_list)  # consistent even if partial

    def __len__(self):
        return self.datasetSize

    def __getitem__(self, idx):
        paramsDict = self.params_list[idx]
        x = torch.cat((
            paramsDict['u0'],
            paramsDict['barrier']['xb'],
            paramsDict['barrier']['alpha'],
            paramsDict['theta_u']['mu_u'],
            paramsDict['theta_u']['sigma_u'],
            paramsDict['theta_u']['tau_u'],
        ))
        return x, self.hist_list[idx]


class FPTDDataset_torchsde(Dataset):
    def __init__(self, mechanismType, datasetType):
        self.mechanismType = mechanismType
        self.batch_size = 100000
        if datasetType == 'validation':
            self.val_filename = self.mechanismType + '_validationData.pt'
            self.datasetSize = 1000
        elif datasetType == 'train':
            self.val_filename = self.mechanismType + '_trainData.pt'
            self.datasetSize = 1000
        
        self.sdeRes = 'adaptive'
        self.u0_lim = torch.asarray([0.2, 1.6])
        self.xb_lim = torch.asarray([0.2, 1.0])
        self.alpha_lim = torch.asarray([0.01, 0.04])
        self.mu_u_lim = torch.asarray([0.1, 2.5])
        self.sigma_u_lim = torch.asarray([0.01, 0.25])
        self.tau_u_lim = torch.asarray([1, 450])
        self.maxT = 160 # min
        
        if not(os.path.isfile(self.val_filename)):
            params_list, hist_list, FTPs_list = list(), list(), list()
            for i in range(self.datasetSize):
                print(datasetType + f': staring {i} out of {self.datasetSize}')
                
                params, hist, FTPs = rand_FTPD_wrapper(self.csv_path, self.batch_size, self.mechanismType, sdeRes=self.sdeRes, maxT=self.maxT)
                
                params_list.append(params)
                hist_list.append(torch.tensor(hist, dtype=torch.float))
                FTPs_list.append(FTPs)
            pickle.dump({'params_list': params_list, 'hist_list': hist_list, 'FTPs_list': FTPs_list}, open(self.val_filename, 'wb'))
        dataDict = pickle.load(open(self.val_filename, 'rb'))
        self.params_list, self.hist_list, self.FTPs_list = dataDict['params_list'], dataDict['hist_list'], dataDict['FTPs_list']

    def __len__(self):
        return self.datasetSize

    def __getitem__(self, idx):
        paramsDict = self.params_list[idx]
        x = torch.cat((paramsDict['u0'], paramsDict['barrier']['xb'], paramsDict['barrier']['alpha'], paramsDict['theta_u']['mu_u'], paramsDict['theta_u']['sigma_u'], paramsDict['theta_u']['tau_u']))
        return x, self.hist_list[idx]




def w1_pot_loss(esthists: torch.Tensor,
                target: torch.Tensor,
                bin_pos: torch.Tensor | None = None,
                eps: float = 1e-12) -> torch.Tensor:
    """
    Differentiable W1 between 1D histograms on a (possibly uniform) grid.
    esthists, target: (B, n_bins) densities such that sum(density*dx)=1.
    Returns: scalar mean W1 across the batch (in 'minutes' units).
    """
    # Use provided grid (bin edges) if available; otherwise assume unit spacing.
    # Since this function lives in main_func.py, we can fetch your global bins:
    bin_edges_np = get_FTPD_bins()  # numpy array of length n_bins+1
    device = esthists.device
    dtype = esthists.dtype

    bin_edges = torch.tensor(bin_edges_np, device=device, dtype=dtype)      # (n+1,)
    dx = torch.diff(bin_edges)                                              # (n,)

    # Convert densities -> masses
    p = esthists * dx[None, :]  # (B, n)
    q = target   * dx[None, :]  # (B, n)

    # CDF difference (in mass units)
    cdf_diff = torch.cumsum(p - q, dim=-1)                                  # (B, n)

    # Integral of |F_p - F_q| over x ≈ sum_i |cdf_diff_i| * dx_i
    w1 = (cdf_diff.abs() * dx[None, :]).sum(dim=-1)                         # (B,)
    return w1.mean()


class Wasserstein1DLoss(nn.Module):
    def __init__(self, reduction: str = "mean", normalize: bool = True, eps: float = 1e-12):
        """
        Computes W1 between batched 1D histograms on a uniform grid.

        Args:
            reduction: "none" | "mean" | "sum"
            normalize: if True, renormalizes each histogram to sum to 1
            eps: small constant to avoid div-by-zero during normalization
        """
        super().__init__()
        assert reduction in ("none", "mean", "sum")
        self.reduction = reduction
        self.normalize = normalize
        self.eps = eps

    def forward(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """
        p, q: tensors of shape (B, n_bins)
        Returns: scalar if reduction != "none", else (B,)
        """
        if self.normalize:
            p = p.clamp_min(0)
            q = q.clamp_min(0)
            p = p / (p.sum(dim=-1, keepdim=True) + self.eps)
            q = q / (q.sum(dim=-1, keepdim=True) + self.eps)

        # CDF difference
        cdf_diff = torch.cumsum(p - q, dim=-1)            # (B, n_bins)
        w1 = cdf_diff.abs().sum(dim=-1)                   # uniform bin width = 1

        if self.reduction == "mean":
            return w1.mean()
        elif self.reduction == "sum":
            return w1.sum()
        else:
            return w1  # per-sample

def w1_torch_cdf(esthists: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    esthists, target: (B, n_bins) DENSITIES s.t. sum(density*dx)=1
    Returns mean W1 across batch in 'minutes'.
    """
    device, dtype = esthists.device, esthists.dtype
    bin_edges = torch.tensor(get_FTPD_bins(), device=device, dtype=dtype)
    dx = torch.diff(bin_edges)  # (n,)

    # densities -> masses
    p = esthists * dx[None, :]
    q = target   * dx[None, :]

    cdf_diff = torch.cumsum(p - q, dim=-1)          # (B, n)
    w1 = (cdf_diff.abs() * dx[None, :]).sum(-1)     # (B,)
    return w1.mean()


class ResBlock(torch.nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.layer1 = torch.nn.Linear(input_size,output_size)
        self.layer2 = torch.nn.Linear(input_size, output_size)
        self.shortcut = torch.nn.Sequential()

    def forward(self, input):
        shortcut = self.shortcut(input)
        input = torch.nn.ReLU()(self.layer1(input))
        input = torch.nn.ReLU()(self.layer2(input))
        input = input + shortcut
        return torch.nn.ReLU()(input)
    
class PyTorchMLP(torch.nn.Module):
    def __init__(self, num_features, num_outputs, means, stds, softMax=False):
        super().__init__()
        self.means = means
        self.stds = stds
        self.softmax = softMax
        
        self.bin_edges = torch.tensor(get_FTPD_bins(), dtype=torch.float)
        self.bin_width = torch.diff(self.bin_edges)[0]
        self.resBlock = ResBlock
        self.intermediateWidth = int(num_outputs)
        
        self.t = torch.arange(0,60,5) # min
        #np.diff(bin_edges)*hist).sum()
        
        if self.softmax:
            self.all_layers = torch.nn.Sequential(
                # 1st hidden layer
                torch.nn.Linear(num_features + 3*len(self.t), self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                
                
                # output layer
                #torch.nn.Linear(self.intermediateWidth, 512),
                #torch.nn.ReLU(),
                #torch.nn.Linear(512, num_outputs),
                torch.nn.Linear(self.intermediateWidth, num_outputs),
                
                torch.nn.Softmax(dim=-1)
                #torch.nn.ReLU()
            )
        else:
            self.all_layers = torch.nn.Sequential(
                # 1st hidden layer
                torch.nn.Linear(num_features + 3*len(self.t), self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                self.resBlock(self.intermediateWidth, self.intermediateWidth),
                
                
                # output layer
                #torch.nn.Linear(self.intermediateWidth, 512),
                #torch.nn.ReLU(),
                #torch.nn.Linear(512, num_outputs),
                torch.nn.Linear(self.intermediateWidth, num_outputs)#,
                
                #torch.nn.Softmax(dim=-1)
                #torch.nn.ReLU()
            )

    def forward(self, x):
        
        # x = torch.cat((paramsDict['u0'], paramsDict['barrier']['xb'], paramsDict['barrier']['alpha'], paramsDict['theta_u']['mu_u'], paramsDict['theta_u']['sigma_u'], paramsDict['theta_u']['tau_u']))
        batchSize = x.shape[0]
        u0, xb, alpha, mu_u, sigma_u, tau_u = x[:,0:1].expand(-1, len(self.t)), x[:,1:2].expand(-1, len(self.t)), x[:,2:3].expand(-1, len(self.t)), x[:,3:4].expand(-1, len(self.t)), x[:,4:5].expand(-1, len(self.t)), x[:,5:6].expand(-1, len(self.t))
        cellSize = xb * torch.exp(alpha*self.t.unsqueeze(0).expand(batchSize,-1))
        #logCellSize = torch.log(cellSize)
        addedSize = xb * torch.exp(alpha*self.t.unsqueeze(0).expand(batchSize,-1)) - xb
        
        noiselessThreshold = mu_u + (u0 - mu_u)*torch.exp(- self.t.unsqueeze(0).expand(batchSize,-1)/tau_u)
        
        x = (x - self.means[None].expand(x.shape[0],-1))/self.stds[None].expand(x.shape[0],-1)
        
        if self.softmax:
            hists = self.all_layers(torch.cat((x, (cellSize-self.means[1])/self.stds[1], (addedSize-self.means[1])/self.stds[1], (noiselessThreshold-self.means[3])/self.stds[3]), dim=1)) / self.bin_width
        else:
            # In PyTorchMLP.forward (replace last line):
            logits = self.all_layers(torch.cat(
                (x,
                 (cellSize - self.means[1]) / self.stds[1],
                 (addedSize - self.means[1]) / self.stds[1],
                 (noiselessThreshold - self.means[3]) / self.stds[3]),
                dim=1
            ))
            
            # Positive values with softer saturation than Softmax:
            dens_pos = torch.nn.functional.softplus(logits) + 1e-12  # (B, n_bins)
            
            dx = self.bin_width  # constant 0.5
            mass = dens_pos * dx                      # mass per bin
            mass = mass / (mass.sum(dim=-1, keepdim=True) + 1e-12)   # sum(mass)=1
            hists = mass / dx                         # back to density so that sum(hists*dx)=1
        
        return hists
    


class SDE_1D(nn.Module):

    def __init__(self, mu_c, sigma_c, tau_c):
        super().__init__()
        self.mu_c = nn.Parameter(torch.tensor(mu_c), requires_grad=False)
        self.sigma_c = nn.Parameter(torch.tensor(sigma_c), requires_grad=False)
        self.tau_c = nn.Parameter(torch.tensor(tau_c), requires_grad=False)
        self.WienerGain = nn.Parameter(torch.sqrt(2*torch.pow(self.sigma_c, 2)/self.tau_c), requires_grad=False)
        self.noise_type = "diagonal"
        self.sde_type = "ito"

    def f(self, t, c):
        return (self.mu_c - c)/self.tau_c

    def g(self, t, c):
        return self.WienerGain*torch.ones_like(c)


def plot_cs_and_lineage(ts, samples, observations, xlabel, ylabel, title='', mechanismType='sizer', FPTs=None, paramStr='', xlim=None, ylim=None, filename=None, hist=None, bin_edges=None, plotOnlyInputHist=False, likelihoodDict=None):
    samples = np.transpose(samples[:,:,0])
    colors = ['brown', 'magenta', 'purple']
    axx,ab = 16/3, 9/3
    assert FPTs is None or likelihoodDict is None
    if not(likelihoodDict is None):
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(axx*1,ab*2))
    else:
        plt.figure()#figsize=(20/1.5,5/1.5))
    if not(FPTs is None):
        plt.suptitle(paramStr + ' ' + mechanismType)
        plt.subplot(1,2,1)
    for i, sample in enumerate(samples):
        singleLineageObservations = observations[i]# : [f, xb, xd, T])
        t_xb = np.concatenate((np.zeros((1,)), singleLineageObservations[:,3].cumsum()))[:-1]# - singleLineageObservations[0,3]
        t_xd = singleLineageObservations[:,3].cumsum()# - singleLineageObservations[0,3]
        xb = singleLineageObservations[:,1]
        xd = singleLineageObservations[:,2]
        tIndices = t_xb < ts[-1]
        t_xb, t_xd, xb, xd = t_xb[tIndices], t_xd[tIndices], xb[tIndices], xd[tIndices]
        if not(likelihoodDict is None):
            axs[0].plot(t_xb, xb, 'og', markersize=10, linewidth=6, label=r'$x_b$')
            axs[0].plot(t_xd, xd, 'or', markersize=10, linewidth=6, label=r'$x_d$')
        else:
            plt.plot(t_xb, xb, 'og', markersize=10, linewidth=6)
            plt.plot(t_xd, xd, 'or', markersize=10, linewidth=6)
        for t_xb_idx in range(len(t_xb)):
            T = t_xd[t_xb_idx] - t_xb[t_xb_idx]
            alpha = 1/T*np.log(xd[t_xb_idx]/xb[t_xb_idx])
            tVec = np.linspace(t_xb[t_xb_idx], t_xd[t_xb_idx], 10)
            xVals = xb[t_xb_idx]*np.exp(alpha*(tVec-tVec[0]))
            if not(likelihoodDict is None):
                if t_xb_idx == 0:
                    axs[0].plot(tVec, xVals, '--k', label=r'$x(t)$')
                    axs[0].plot(tVec, xVals-xb[t_xb_idx], '--g', label=r'$\Delta(t)$')
                else:
                    axs[0].plot(tVec, xVals, '--k')
                    axs[0].plot(tVec, xVals-xb[t_xb_idx], '--g')
            else:
                plt.plot(tVec, xVals, '--k')
                
                plt.plot(tVec, xVals-xb[t_xb_idx], '--g', label=r'$\Delta(t)$')
        if samples.shape[0] > 1:
            if not(likelihoodDict is None):
                axs[0].plot(ts, sample[:len(ts)], color=colors[i], linewidth = 0.5, label=r'$u(t)$')
                
            else:
                plt.plot(ts, sample[:len(ts)], color=colors[i], linewidth = 0.5, label=f'u {i}')
        else:
            if not(likelihoodDict is None):
                axs[0].plot(ts, sample[:len(ts)], color=colors[i], linewidth = 0.5, label=r'$u(t)$')
                
            else:
                plt.plot(ts, sample[:len(ts)], color=colors[i], linewidth = 0.5, label=f'u')
    if not(likelihoodDict is None):
        axs[0].set_title(title, fontsize=16)
        axs[0].set_xlabel(xlabel, fontsize=12)
        axs[0].set_ylabel(ylabel, fontsize=12)
        #axs[0].set_xlim([0, 500])
        #axs[0].set_ylim([0, 1.4])
        #axs[0].legend(loc='lower left', fontsize=16, bbox_to_anchor=(1.05, 1))
        #if len(t_xb) > 1:
        #    axs[0].set_xlim([t_xb[0], t_xb[-1]])
    else:
        plt.title(title, fontsize=16)
        #plt.xlim([0, 500])
        #plt.ylim([0, 1.4])
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        #if len(t_xb) > 1:
        #    plt.xlim([t_xb[0], t_xb[-1]])
        #    plt.xlim([0, 500])
    #plt.legend()
    if not(likelihoodDict is None):
        enableLikelihood = False
        if not enableLikelihood:
            axs[1].plot(t_xb[1:], np.asarray(likelihoodDict['sizer_likelihoods'])[1:len(t_xb)], label=likelihoodDict['sizerEstStr'])
            axs[1].plot(t_xb[1:], np.asarray(likelihoodDict['adder_likelihoods'])[1:len(t_xb)], label=likelihoodDict['adderEstStr'])
            #axs[1].plot(t_xb[1:], np.asarray(likelihoodDict['sizer_likelihoods'])[1:len(t_xb)]-np.asarray(likelihoodDict['adder_likelihoods'])[1:len(t_xb)], label='ll(sizer) - ll(adder);' + f'mean = {str(round((np.asarray(likelihoodDict["sizer_likelihoods"])-np.asarray(likelihoodDict["adder_likelihoods"])).mean(),3))}, median = {str(round((np.median(np.asarray(likelihoodDict["sizer_likelihoods"])-np.asarray(likelihoodDict["adder_likelihoods"]))),3))}')
            #axs[1].axhline(y=0, color='k', linestyle='--')
            #axs[1].legend()
            axs[1].set_xlabel(xlabel, fontsize=12)
            axs[1].set_ylabel('loglikelihood', fontsize=12)
            #axs[1].set_xlim([0, 500])
        else:
            #axs[1].plot(t_xb, np.exp(np.asarray(likelihoodDict['sizer_likelihoods'])[:len(t_xb)]), label=likelihoodDict['sizerEstStr'])
            #axs[1].plot(t_xb, np.exp(np.asarray(likelihoodDict['adder_likelihoods'])[:len(t_xb)]), label=likelihoodDict['adderEstStr'])
            axs[1].plot(t_xb, np.exp(np.asarray(likelihoodDict['sizer_likelihoods'])[:len(t_xb)]-np.asarray(likelihoodDict['adder_likelihoods'])[:len(t_xb)]), label='l(sizer) / l(adder);' + f'mean = {str(round((np.exp(np.asarray(likelihoodDict["sizer_likelihoods"])-np.asarray(likelihoodDict["adder_likelihoods"]))).mean(),3))}')
            #axs[1].axhline(y=0, color='k', linestyle='--')
            #axs[1].legend()
            axs[1].set_xlabel(xlabel, fontsize=16)
            #axs[1].set_ylabel('likelihood', fontsize=16)
        #axs[1].legend(fontsize=16, loc='lower left')#, bbox_to_anchor=(1.05, 1))
        #axs[1].legend({'sizer','adder'}, loc='lower left', fontsize=16, bbox_to_anchor=(1.05, 1))
        
    if not(FPTs is None):
        plt.subplot(1,2,2)
        if not plotOnlyInputHist:
            plt.hist(x=FPTs, bins=np.min([50,int(len(FPTs)/10)]),  density=True, histtype='step', linewidth=1, label=paramStr)
        #plt.legend()
        plt.grid()
        plt.xlabel('min')
        if not(xlim is None):
            plt.xlim=xlim
        if not(ylim is None):
            plt.ylim=ylim
            
        if not(hist is None):
            plt.plot(bin_edges[:-1] + np.diff(bin_edges)/2, hist)
    
    plt.tight_layout()
    if filename is None:
        plt.show()
    else:
        plt.savefig(filename, dpi=150)
        plt.close()
    
def get_divisionTime(xb, t_xb, cs, ts, gamma_shape, gamma_scale, mechanismType, alpha=None, LFC_beta=None, LFC_sigma2_zeta=None):

  #alpha = 0.0235 + (0.0235*0.005)*np.random.randn()
  if alpha is None:
      alpha = np.random.gamma(gamma_shape, gamma_scale)

  x = xb*np.exp(alpha*(ts - t_xb))
  if mechanismType == 'sizer':
    xd_plus_idx = np.where(x >= cs)[0][0]
  elif mechanismType == 'adder':
    xd_plus_idx = np.where(x-xb >= cs)[0][0]
  
      
  
  if mechanismType in ['sizer', 'adder']:
      xd_plus, xd_minus = x[xd_plus_idx], x[xd_plus_idx-1]
      cs_plus, cs_minus = cs[xd_plus_idx], cs[xd_plus_idx-1]
      ts_plus, ts_minus = ts[xd_plus_idx], ts[xd_plus_idx-1]
      ts_highRes = np.arange(ts_minus, ts_plus, 1e-3)
      x_highRes = xd_minus*np.exp(alpha*(ts_highRes-ts_minus))
      cs_highRes = (cs_plus-cs_minus)/(ts_plus-ts_minus)*(ts_highRes-ts_minus) + cs_minus
      t_xd = ts_highRes[np.argmin(np.abs(cs_highRes-x_highRes))]
  else:
      t_xd = (np.log(2) - LFC_beta*np.log(2*xb) + np.sqrt(LFC_sigma2_zeta)*np.random.randn())/alpha + t_xb
  
  xd = xb*np.exp(alpha*(t_xd - t_xb))
    
  return t_xd, xd




def draw_param_set_from_csv(
    csv_path: str,
    mechanism_input: str,
    rng: Optional[np.random.Generator] = None,
    # x_b draw settings
    sizer_xb_frac: Tuple[float, float] = (0.3, 0.7),
    adder_xb_lim: Tuple[float, float] = (0.2, 2.0),
    # parameter sampling policy
    prefer_bootstrap_bounds: bool = True,
) -> Dict[str, Any]:
    """
    Draw a single parameter set (u0, xb, alpha, theta_u) from a dataset-level CSV
    (e.g., datasets_theta_u_estimates_dimensionless_sizer.csv).

    Mechanics
    ---------
    1) Filter to rows with hypothesis == mechanism ('sizer'|'adder').
    2) Uniformly pick one dataset row (you have one row per dataset per mechanism).
    3) Sample (mu, tau, sigma) using, in order of preference:
         - bootstrap bounds (mu_boot_*, tau_boot_*, sigma_boot_*) if present,
         - else profile-likelihood CI (mu_ci_*, tau_ci_*, sigma_ci_*),
         - else the point estimate (*_hat).
       We sample mu ~ Uniform, tau ~ LogUniform, sigma ~ LogUniform.
    4) Sample u0 ~ Normal(mu, sigma^2) (retry to keep u0>0).
    5) Sample alpha ~ Gamma(gamma_shape_hat, gamma_scale_hat) if available.
    6) Sample xb by the mechanism-specific uniform rule you specified.

    Parameters
    ----------
    csv_path : str
        Path to dataset-level estimates CSV.
    mechanism : {'sizer','adder'}
        Mechanism to condition on.
    rng : np.random.Generator or None
        Random generator (np.random.default_rng() used if None).
    sizer_xb_frac : (float, float)
        For 'sizer': draw xb ~ Uniform(f_lo*u0, f_hi*u0).
    adder_xb_lim : (float, float)
        For 'adder': interpret u0 as previous added size; set
          prev_xd_min = xb_lim[0] + u0, prev_xd_max = xb_lim[1] + u0,
          and draw xb ~ Uniform(prev_xd_min, prev_xd_max).
    prefer_bootstrap_bounds : bool
        If True, use *_boot_low/high when present; otherwise use *_ci_low/high.

    Returns
    -------
    out : dict with keys
      - 'dataset', 'mechanism'
      - 'theta_u' = (mu, tau, sigma)
      - 'u0', 'xb', 'alpha'
      - optional passthrough: 'U0','T0','units'
      - provenance: 'mu_source','tau_source','sigma_source' in {'boot','ci','hat'}.
    """
    mechanism = 'sizer'#str(mechanism).lower()
    if mechanism_input not in ("sizer", "adder"):
        raise ValueError("mechanism must be 'sizer' or 'adder'")

    rng = rng if rng is not None else np.random.default_rng()

    # ---------- load and filter ----------
    df = pd.read_csv(csv_path)
    required_cols = ["dataset", "hypothesis", "mu_hat", "tau_hat", "sigma_hat"]
    miss = [c for c in required_cols if c not in df.columns]
    if miss:
        raise ValueError(f"CSV missing required columns: {miss}")

    sub = df[df["hypothesis"].astype(str).str.lower() == mechanism].copy()
    if len(sub) == 0:
        raise ValueError(f"No rows with hypothesis='{mechanism}' in {csv_path}")

    # Uniformly pick a dataset row (you have one row per dataset per mechanism)
    row = sub.sample(n=1, random_state=None).iloc[0]
    
    # after selecting `row` from the mechanism subset:
    row_for_tau = row
    
    if mechanism == "adder":
        # try to use the matching dataset's sizer row for tau
        sizer_candidates = df[
            (df["hypothesis"].astype(str).str.lower() == "sizer") &
            (df["dataset"].astype(str) == str(row["dataset"]))
        ]
        if len(sizer_candidates) > 0:
            row_for_tau = sizer_candidates.iloc[0]   # same dataset, sizer hypothesis

    # ---------- helpers for sampling from bounds ----------
    def _finite_pos(x):  # finite & > 0
        return np.isfinite(x) and (x > 0)


    def _choose_bounds_from_row(r, name: str, pos_only: bool) -> tuple[float, float, str]:
        # prefer bootstrap bounds
        if prefer_bootstrap_bounds:
            lo_key, hi_key = f"{name}_boot_low", f"{name}_boot_high"
            if lo_key in r and hi_key in r:
                lo, hi = float(r[lo_key]), float(r[hi_key])
                ok = np.isfinite(lo) and np.isfinite(hi) and (hi > lo)
                if pos_only:
                    ok = ok and (lo > 0) and (hi > 0)
                if ok:
                    return lo, hi, "boot"
    
        # then CI bounds
        lo_key, hi_key = f"{name}_ci_low", f"{name}_ci_high"
        if lo_key in r and hi_key in r:
            lo, hi = float(r[lo_key]), float(r[hi_key])
            ok = np.isfinite(lo) and np.isfinite(hi) and (hi > lo)
            if pos_only:
                ok = ok and (lo > 0) and (hi > 0)
            if ok:
                return lo, hi, "ci"
    
        # fallback to hat
        hat = float(r[f"{name}_hat"])
        if pos_only and not (np.isfinite(hat) and hat > 0):
            hat = abs(hat) if np.isfinite(hat) else 1.0
        return hat, hat, "hat"


    # Compute (mu_lo, mu_hi, mu_src) for every row in `sub`
    mu_bounds = sub.apply(
        lambda r: _choose_bounds_from_row(r, "mu", pos_only=False),
        axis=1,
        result_type="expand"
    )
    mu_bounds.columns = ["mu_lo", "mu_hi", "mu_src"]
    
    # Attach bounds back to sub if you want to inspect later
    sub = sub.join(mu_bounds)
    
    # Global min/max across all rows
    mu_lo_global = 0.9#sub["mu_lo"].min()
    mu_hi_global = 1.1#sub["mu_hi"].max()
    
    mu_diff = np.max([np.abs(1-mu_lo_global), np.abs(1-mu_hi_global)])
    mu_lo_global, mu_hi_global = 1-mu_diff, 1+mu_diff

    # mu from original mechanism row
    #mu_lo, mu_hi, mu_src = _choose_bounds_from_row(row, "mu", pos_only=False)
    mu = mu_lo_global if mu_lo_global == mu_hi_global else float(rng.uniform(mu_lo_global, mu_hi_global))
    
    # tau from row_for_tau (sizer row if mechanism==adder)
    tau_bounds = sub.apply(
        lambda r: _choose_bounds_from_row(r, "tau", pos_only=True),
        axis=1,
        result_type="expand"
    )
    tau_bounds.columns = ["tau_lo", "tau_hi", "tau_src"]
    
    # Attach bounds back to sub if you want to inspect later
    sub = sub.join(tau_bounds)
    
    # Global min/max across all rows
    tau_lo_global = 0.1#sub["tau_lo"].min()
    tau_hi_global = 8.0#sub["tau_hi"].max()
    tau = tau_lo_global if tau_lo_global == tau_hi_global else float(rng.uniform(tau_lo_global, tau_hi_global))
    
    # sigma from original mechanism row (or also from sizer if you want)
    sigma_bounds = sub.apply(
        lambda r: _choose_bounds_from_row(r, "sigma", pos_only=True),
        axis=1,
        result_type="expand"
    )
    sigma_bounds.columns = ["sigma_lo", "sigma_hi", "sigma_src"]
    
    # Attach bounds back to sub if you want to inspect later
    sub = sub.join(sigma_bounds)
    
    # Global min/max across all rows
    sigma_lo_global = 0.075#sub["sigma_lo"].min()
    sigma_hi_global = 0.3#sub["sigma_hi"].max()
    sigma = sigma_lo_global if sigma_lo_global == sigma_hi_global else float(rng.uniform(sigma_lo_global, sigma_hi_global))

    theta_u = (mu, tau, sigma)

    # ---------- sample u0 ~ N(mu, sigma^2) with positivity retries ----------
    u0 = float(rng.normal(loc=mu, scale=max(sigma, 1e-12)))
    tries = 0
    if mechanism == "sizer":
        u0_min_thr = 0.4
    else:
        u0_min_thr = 0.2
    while u0 <= u0_min_thr and tries < 1000:
        u0 = float(rng.normal(loc=mu, scale=max(sigma, 1e-12)))
        tries += 1
    if u0 <= 0:
        u0 = abs(u0) if u0 != 0 else abs(mu) if mu != 0 else abs(sigma)

    # ---------- sample alpha ~ Gamma(shape, scale) if available ----------
    if {"gamma_shape_hat", "gamma_scale_hat"} <= set(sub.columns):
        k_hat = float(row["gamma_shape_hat"])
        th_hat = float(row["gamma_scale_hat"])
        if np.isfinite(k_hat) and np.isfinite(th_hat) and k_hat > 0 and th_hat > 0:
            alpha = float(rng.gamma(shape=k_hat, scale=th_hat))
        else:
            alpha = float("nan")
    else:
        alpha = float("nan")

    # ---------- sample x_b by mechanism ----------
    if mechanism == "sizer":
        f_lo, f_hi = sizer_xb_frac
        lo, hi = min(f_lo, f_hi) * u0, max(f_lo, f_hi) * u0
        xb = float(rng.uniform(lo, hi))
    else:
        tries = 0
        xb = 0.5*u0_min_thr - 1e-9
        while xb < 0.5*u0_min_thr and tries < 100:
            tries += 1
            f_lo, f_hi = sizer_xb_frac
            lo, hi = min(f_lo, f_hi) * 1.9*u0, max(f_lo, f_hi) * 2.1*u0
            xb = 0.5*float(rng.uniform(lo, hi))
            if tries > 95:
                print(f'tries = {tries}: mu = {mu}, tau = {tau}, sigma = {sigma}, alpha = {alpha}, u0 = {u0}, xb = {xb}')
            if tries == 100:
                xb = u0
                print('adder mechanism: setting xb = u0')
        
    if mechanism_input == 'adder':
        #print(f'mu = {mu}, sigma = {sigma}, u0 = {u0}, mu_src = {mu_src}, sig_src = {sig_src}')
        mu = 0.5*mu
        sigma = 0.5*sigma
        u0 = 0.5*u0
        #mu_src = 0.5*mu_src
        #sig_src = 0.5*sig_src

    out = {
        "dataset": str(row["dataset"]),
        "mechanism": mechanism,
        "theta_u": (mu, tau, sigma),
        "u0": u0,
        "xb": xb,
        "alpha": alpha,
        "gamma_shape": k_hat,
        "gamma_scale": th_hat
    }
    for k in ("U0", "T0", "units"):
        if k in row.index:
            out[k] = row[k]
    return out

def calc_FTPD_wrapper(u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size, query_T=None, mechanismType=None, sdeRes='adaptive', generator=None, return_u=False, track_indices=None):
    
    
    outputList = calc_FTPD(u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size, query_T=query_T, mechanismType=mechanismType, sdeRes=sdeRes, generator=generator, return_u=return_u, track_indices=track_indices)
    
    while len(outputList) == 1:
        currentGenTime = outputList[0]
        outputList = calc_FTPD(u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size, query_T=query_T, mechanismType=mechanismType, sdeRes=sdeRes, nMinPerGeneration=currentGenTime*1.5, noRecursion=True, generator=generator, return_u=return_u, track_indices=track_indices)
        if len(outputList) > 1:
            break
        
    
    observations_sizer, observations_adder, ts, t_step, u, hist_sizer, bin_edges_sizer, hist_adder, bin_edges_adder, f_T_sizer, f_T_adder = outputList
    
    return observations_sizer, observations_adder, ts, t_step, u, hist_sizer, bin_edges_sizer, hist_adder, bin_edges_adder, f_T_sizer, f_T_adder
    

def calc_FTPD_torchsde(u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size, query_T=None, mechanismType=None, sdeRes='adaptive', nMinPerGeneration=360, noRecursion=False):
    
    if not noRecursion:
        r_observations_sizer, r_observations_adder, _, _, _, _, _, _, _, _, _ = calc_FTPD(u0, xb, alpha, mu_u, sigma_u, tau_u, 250, query_T=query_T, mechanismType=mechanismType, sdeRes=sdeRes, nMinPerGeneration=360, noRecursion=True)
        if mechanismType == 'sizer':
            T_max = r_observations_sizer[:,0,3].max()
        elif mechanismType == 'adder':
            T_max = r_observations_adder[:,0,3].max()
        nMinPerGeneration = T_max*1.5
    
    nGenerations = 1
    t_step, sim_duration = 1.0/60*1, nMinPerGeneration*nGenerations # [min]

    sde = SDE_1D(mu_u, sigma_u, tau_u)
    ts = np.arange(0, sim_duration, t_step) # [min]
    t_xb = 0

    sys.setrecursionlimit(5000)
    
    if sdeRes == 'adaptive':
        adaptiveType = True
    elif sdeRes == 'constant':
        adaptiveType = False

    with torch.no_grad():
        u = torchsde.sdeint(sde, u0*torch.ones(batch_size, 1), torch.from_numpy(ts), adaptive=adaptiveType, dt=t_step)#.cpu().numpy()
    
    if mechanismType is None or mechanismType=='sizer':
        observations_sizer = np.zeros((batch_size, int(nGenerations), 4)) # eta, xb, xd, T
        observations_sizer[:,0,0] = np.nan
        observations_sizer[:,0,1] = xb
        
        x = torch.tensor(xb*np.exp(alpha*(ts - t_xb)))    
        indices_sizer = torch.argmax((x.unsqueeze(-1).unsqueeze(-1).expand(-1,u.shape[1],-1) > u).to(torch.long), dim=0)[:,0]
        
        if not (x.unsqueeze(-1).unsqueeze(-1).expand(-1,u.shape[1],-1) > u)[:,:,0].any(axis=0).all():
            return [nMinPerGeneration]
        
        observations_sizer[:,0,2] = x[indices_sizer]
        observations_sizer[:,0,3] = ts[indices_sizer]
    else:
        observations_sizer = None
    
    if mechanismType is None or mechanismType=='adder':
        observations_adder = np.zeros((batch_size, int(nGenerations), 4))
        observations_adder[:,0,0] = np.nan
        observations_adder[:,0,1] = xb
        
        Delta = torch.tensor(xb*np.exp(alpha*(ts - t_xb)) - xb)
        indices_adder = torch.argmax((Delta.unsqueeze(-1).unsqueeze(-1).expand(-1,u.shape[1],-1) > u).to(torch.long), dim=0)[:,0]
        
        if not (Delta.unsqueeze(-1).unsqueeze(-1).expand(-1,u.shape[1],-1) > u)[:,:,0].any(axis=0).all():
            return [nMinPerGeneration]
        
        observations_adder[:,0,2] = Delta[indices_adder] + xb
        observations_adder[:,0,3] = ts[indices_adder]
    else:
        observations_adder = None
    
    
    if False:
        titleStr = ''
        paramStr = r'$\mu_u=$'+f'{str(round(mu_u,2))}'+r'$\mathrm{\mu m}, $'+r'$\sigma_u=$'+f'{str(round(sigma_u,2))}'+r'$\mathrm{\mu m}, $'+r'$\tau_u=$'+f'{str(round(tau_u))}'+r'$\mathrm{min}$'
        l = 0
        plot_cs_and_lineage(ts[:int((observations_sizer[:,0,3].max()+5)/t_step)], u[:,l:l+4], observations_sizer[l:l+4], xlabel='min', ylabel='$\mathrm{[\mu m]}$', title=titleStr, mechanismType='sizer', FPTs=observations_sizer[:,:,3].flatten(), paramStr=paramStr)
    
    
    if mechanismType is None or mechanismType=='sizer':
        FPTs = observations_sizer[:,:,3].flatten()        
        hist_sizer, bin_edges_sizer = np.histogram(FPTs, bins=get_FTPD_bins(), density=True)
        binStarts, binStops = bin_edges_sizer[:-1], bin_edges_sizer[1:] 
        
        if not(query_T is None):
            indices = np.logical_and(query_T >= binStarts, query_T < binStops)
            if indices.any():
                f_T_sizer = hist_sizer[indices][0]
            else:
                f_T_sizer = 0
        else:
            f_T_sizer = None
    else:
        f_T_sizer = None
        hist_sizer, bin_edges_sizer = None, None
    
    if mechanismType is None or mechanismType=='adder':
        FPTs = observations_adder[:,:,3].flatten()
        #dt = 0.5 # min        
        #((FPTs > query_T).sum()/len(FPTs) - (FPTs > (query_T+dt)).sum()/len(FPTs))/dt
        hist_adder, bin_edges_adder = np.histogram(FPTs, bins=get_FTPD_bins(), density=True)
        binStarts, binStops = bin_edges_adder[:-1], bin_edges_adder[1:] 
        if not(query_T is None):
            indices = np.logical_and(query_T >= binStarts, query_T < binStops)
            if indices.any():
                f_T_adder = hist_adder[indices][0]
            else:
                f_T_adder = 0
        else:
            f_T_adder = None
    else:
        f_T_adder = None
        hist_adder, bin_edges_adder = None, None
    
    return [observations_sizer, observations_adder, ts, t_step, u, hist_sizer, bin_edges_sizer, hist_adder, bin_edges_adder, f_T_sizer, f_T_adder]


def calc_FTPD(
    u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size,
    query_T=None, mechanismType=None, sdeRes='adaptive',
    nMinPerGeneration=360, noRecursion=False, generator=None, return_u=False, track_indices=None
):
    # Keep your recursion logic (to extend the horizon if some paths don't cross)
    if not noRecursion:
        r_obs_sizer, r_obs_adder, *_ = calc_FTPD(
            u0, xb, alpha, mu_u, sigma_u, tau_u, 250,
            query_T=query_T, mechanismType=mechanismType,
            sdeRes=sdeRes, nMinPerGeneration=360, noRecursion=True, generator=None, return_u=False, track_indices=None
        )
        if mechanismType == 'sizer':
            T_max = r_obs_sizer[:, 0, 3].max()
        elif mechanismType == 'adder':
            T_max = r_obs_adder[:, 0, 3].max()
        else:
            # if mechanismType is None you can decide a policy; keep as before or pick max of both
            T_max = np.nanmax([r_obs_sizer[:,0,3].max(), r_obs_adder[:,0,3].max()])
        nMinPerGeneration = float(T_max) * 1.5

    nGenerations = 1
    t_step = 1.0/60.0 * 1.0  # minutes
    sim_duration = nMinPerGeneration * nGenerations
    ts = np.arange(0, sim_duration, t_step)

    n_steps = len(ts)

    # --- NEW: exact OU first passage simulation (no torchsde, no full paths) ---
    # Choose device: CPU by default; you can pass 'cuda' if desired.
    device = "cpu"
    t_cross, xd_cross, u_store = simulate_fpt_ou_exact(
        u0=u0, xb=xb, alpha=alpha, mu_u=mu_u, sigma_u=sigma_u, tau_u=tau_u,
        batch_size=batch_size, t_step=t_step, n_steps=n_steps,
        mechanismType=mechanismType, device=device, generator=generator, return_u=return_u, track_indices=track_indices)
    t_cross_np = t_cross.detach().cpu().numpy()
    xd_cross_np = xd_cross.detach().cpu().numpy()

    # If any paths didn't cross within horizon, match your old behavior: request longer sim
    if np.isnan(t_cross_np).any():
        return [nMinPerGeneration]

    # Build observations arrays matching your previous format: (batch, 1, 4)
    if mechanismType is None or mechanismType == "sizer":
        observations_sizer = np.zeros((batch_size, 1, 4))
        observations_sizer[:, 0, 0] = np.nan
        observations_sizer[:, 0, 1] = xb
        # xd at crossing is xd_cross for sizer
        if mechanismType == "sizer":
            observations_sizer[:, 0, 2] = xd_cross_np
            observations_sizer[:, 0, 3] = t_cross_np
        else:
            observations_sizer = None
    else:
        observations_sizer = None

    if mechanismType is None or mechanismType == "adder":
        observations_adder = np.zeros((batch_size, 1, 4))
        observations_adder[:, 0, 0] = np.nan
        observations_adder[:, 0, 1] = xb
        if mechanismType == "adder":
            observations_adder[:, 0, 2] = xd_cross_np
            observations_adder[:, 0, 3] = t_cross_np
        else:
            observations_adder = None
    else:
        observations_adder = None

    
    u = u_store

    # Histogram part — unchanged logic
    if mechanismType is None or mechanismType == 'sizer':
        if mechanismType == 'sizer':
            FPTs = observations_sizer[:, :, 3].flatten()
            hist_sizer, bin_edges_sizer = np.histogram(FPTs, bins=get_FTPD_bins(), density=True)
            binStarts, binStops = bin_edges_sizer[:-1], bin_edges_sizer[1:]
            if query_T is not None:
                idx = np.logical_and(query_T >= binStarts, query_T < binStops)
                f_T_sizer = hist_sizer[idx][0] if idx.any() else 0
            else:
                f_T_sizer = None
        else:
            hist_sizer, bin_edges_sizer, f_T_sizer = None, None, None
    else:
        hist_sizer, bin_edges_sizer, f_T_sizer = None, None, None

    if mechanismType is None or mechanismType == 'adder':
        if mechanismType == 'adder':
            FPTs = observations_adder[:, :, 3].flatten()
            hist_adder, bin_edges_adder = np.histogram(FPTs, bins=get_FTPD_bins(), density=True)
            binStarts, binStops = bin_edges_adder[:-1], bin_edges_adder[1:]
            if query_T is not None:
                idx = np.logical_and(query_T >= binStarts, query_T < binStops)
                f_T_adder = hist_adder[idx][0] if idx.any() else 0
            else:
                f_T_adder = None
        else:
            hist_adder, bin_edges_adder, f_T_adder = None, None, None
    else:
        hist_adder, bin_edges_adder, f_T_adder = None, None, None

    return [observations_sizer, observations_adder, ts, t_step, u,
            hist_sizer, bin_edges_sizer, hist_adder, bin_edges_adder, f_T_sizer, f_T_adder]

def get_FTPD_bins():
    #return np.arange(0, 360 + 0.5, 0.5)
    return np.linspace(0, 2.5, 250)

def rand_FTPD_wrapper(csv_path, batch_size, mechanismType, sdeRes='adaptive', maxT=np.inf, minT=0):
    obtained_minT = maxT
    while np.logical_or(obtained_minT >= maxT, obtained_minT <= minT):
        params, hist, obtained_minT, FTPs = rand_FTPD(csv_path, batch_size, mechanismType, sdeRes)
    
    return params, hist, FTPs

def rand_FTPD(csv_path, batch_size, mechanismType, sdeRes):
    
    sampled_params = draw_param_set_from_csv(csv_path, mechanismType)
    
    
    # 1) Build a params dict (if you need it elsewhere)
    params = {
        'u0': sampled_params["u0"],
        'barrier': {
            'xb': sampled_params["xb"],
            'alpha': sampled_params["alpha"],
            'mechanismType': mechanismType
        },
        'theta_u': {
            'mu_u': sampled_params["theta_u"][0],  # mu
            'sigma_u': sampled_params["theta_u"][2],  # sigma (index 2)
            'tau_u': sampled_params["theta_u"][1]    # tau   (index 1)
        }
    }
    
    # 2) Reorder tuple elements explicitly and remove .item()
    mu_u   = float(sampled_params["theta_u"][0])  # mu
    tau_u  = float(sampled_params["theta_u"][1])  # tau
    sigma_u= float(sampled_params["theta_u"][2])  # sigma
    
    u0     = float(sampled_params["u0"])
    xb     = float(sampled_params["xb"])
    alpha  = float(sampled_params["alpha"])
    
    # 3) Call the simulator
    observations_sizer, observations_adder, ts, t_step, u, \
    hist_sizer, bin_edges_sizer, hist_adder, bin_edges_adder, \
    f_T_sizer, f_T_adder = calc_FTPD_wrapper(
        u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size,
        mechanismType=mechanismType, sdeRes=sdeRes
    )
    
    if mechanismType == 'sizer':
        hist = hist_sizer
        bin_edges = bin_edges_sizer
        minT = observations_sizer[:,:,3].min()
        FTPs = observations_sizer[:,:,3]
    elif mechanismType == 'adder':
        hist = hist_adder
        bin_edges = bin_edges_adder
        minT = observations_adder[:,:,3].min()
        FTPs = observations_adder[:,:,3]
        
    #assert np.abs((np.diff(bin_edges)*hist).sum() - 1) < 1e-3, f'hist.sum()-1 = {(np.diff(bin_edges)*hist).sum()-1}'
    hist_integral = (np.diff(bin_edges) * hist).sum()
    if not np.isfinite(hist_integral) or np.abs(hist_integral - 1) >= 1e-3:
        # Return a sentinel: obtained_minT = np.inf so the wrapper will retry
        print(f"[WARN] rand_FTPD: invalid histogram (integral={hist_integral}), signaling retry")
        return params, hist, np.inf, FTPs
    
    return params, hist, minT, FTPs
    
    

def ou_generate_paths_on_grid(
    u0: torch.Tensor,  # shape (batch,)
    mu: float,
    sigma: float,
    tau: float,
    ts: np.ndarray,    # 1D increasing array
    device=None,
    generator=None
) -> torch.Tensor:
    """
    Generate OU paths exactly on a fixed time grid ts using the OU exact transition.
    Returns tensor of shape (len(ts), batch).
    """
    device = device or u0.device
    dtype = torch.float32

    mu_t = torch.tensor(float(mu), device=device, dtype=dtype)
    sigma_t = torch.tensor(float(sigma), device=device, dtype=dtype)
    tau_t = torch.tensor(float(tau), device=device, dtype=dtype)

    ts_t = torch.tensor(ts, device=device, dtype=dtype)
    # assumes uniform spacing (as in your code); if not uniform we can use per-step dt
    dt = ts_t[1] - ts_t[0]

    n_steps = ts_t.numel()
    batch = u0.numel()

    u = torch.empty((n_steps, batch), device=device, dtype=dtype)
    u[0] = u0.to(device=device, dtype=dtype)

    for k in range(1, n_steps):
        u[k] = ou_exact_step(u[k-1], mu_t, sigma_t, tau_t, dt, generator=generator)

    return u



def createLineages(
    mu_eta, sigma_eta, gamma_shape, gamma_scale,
    mu_u, sigma_u, tau_u,
    nGenerations, batch_size, mechanismType, LFC_beta=None, LFC_sigma2_zeta=None,
    noiseLess=False, sdeRes='adaptive', dimensionless=False  # kept for compatibility; unused now
):
    if not dimensionless:
        nMinPerGeneration = 60.0
        t_step = 1.0/60.0 * 1.0  # minutes (1 second)
    else:
        nMinPerGeneration = 1*5
        t_step = 0.001
        
    sim_duration = nMinPerGeneration * nGenerations
    ts = np.arange(0, sim_duration, t_step)

    device = "cpu"  # or "cuda" if you want; just keep get_divisionTime in mind.

    if mechanismType in ['sizer', 'adder']:
        # --- Sample initial u0 like your original code (normal with rejection for u0>0) ---
        u0 = mu_u + sigma_u * torch.randn(batch_size, device=device)
        while (u0 <= 0).any():
            bad = (u0 <= 0)
            u0[bad] = mu_u + sigma_u * torch.randn(int(bad.sum().item()), device=device)
    
        # --- Generate OU paths exactly on ts ---
        # Note: This generates u of shape (len(ts), batch_size).
        u = ou_generate_paths_on_grid(u0=u0, mu=mu_u, sigma=sigma_u, tau=tau_u, ts=ts, device=device)

        # Optional: your original code rejects *entire simulations* if any u<=0 anywhere.
        # That is expensive and biases the process. If you want to preserve it, uncomment below.
        # while (u <= 0).any():
        #     u0 = mu_u + sigma_u * torch.randn(batch_size, device=device)
        #     while (u0 <= 0).any():
        #         bad = (u0 <= 0)
        #         u0[bad] = mu_u + sigma_u * torch.randn(int(bad.sum().item()), device=device)
        #     u = ou_generate_paths_on_grid(u0=u0, mu=mu_u, sigma=sigma_u, tau=tau_u, ts=ts, device=device)
    
        # Convert to numpy for downstream code (get_divisionTime uses numpy operations)
        u_np = u.detach().cpu().numpy()
    else:
        u_np = None

    observations = np.zeros((batch_size, int(nGenerations), 4))  # [f, xb, xd, T]

    for l in range(batch_size):
        if mechanismType in ['sizer', 'adder']:
            #print(f'lineage {l}')
            single_cs_series = u_np[:, l]  # length len(ts)
            u0_lineage = single_cs_series[0]
        elif mechanismType in ['LFC']:
            mu_u, sigma_u = 1.0, 0.1 #
            u0_lineage = mu_u + sigma_u*np.random.randn()
            single_cs_series = None

        for g in range(int(nGenerations)):
            if g == 0:
                f = mu_eta
                if mechanismType in ['sizer', 'LFC']:
                    xd = u0_lineage
                    xb = 0.5 * u0_lineage
                elif mechanismType == 'adder':
                    xd = 2 * u0_lineage
                    xb = u0_lineage
                else:
                    raise ValueError(f"Unknown mechanismType: {mechanismType}")

                t_xd = 0.0
                T = np.log(xd / xb) / (gamma_shape * gamma_scale)
                t_xb = t_xd - T
                initBacteria_t_xb = t_xb
            else:
                f_above_1 = True
                while f_above_1:
                    if noiseLess:
                        f = mu_eta
                    else:
                        f = mu_eta + sigma_eta * np.random.randn()
                    f_above_1 = (f >= 1) or (f <= 0)

                xb = observations[l, g-1, 2] * f  # um
                t_xb = initBacteria_t_xb + observations[l, :g, 3].sum()

                if noiseLess:
                    t_xd, xd = get_divisionTime(xb, t_xb, single_cs_series, ts, gamma_shape, gamma_scale, mechanismType, alpha=gamma_shape * gamma_scale)
                else:
                    t_xd, xd = get_divisionTime(xb, t_xb, single_cs_series, ts, gamma_shape, gamma_scale, mechanismType, LFC_beta=LFC_beta, LFC_sigma2_zeta=LFC_sigma2_zeta)

            observations[l, g] = np.array([f, xb, xd, t_xd - t_xb])

    return observations, u_np, ts

def plot_complete_lineage_from_createLineages(ts, u, observations, lineage_idx=0,
                                              mechanismType="sizer",
                                              titleStr="", xlabel="min",
                                              ylabel=r"$\mathrm{[\mu m]}$",
                                              extra_minutes=5):
    """
    Plot the 'complete lineage' in the SAME time origin as createLineages:
    time starts at 0, which corresponds to the birth of generation 1.
    Therefore we drop generation 0 (which started at negative time).
    """
    # Ensure u is (T, B, 1)
    if isinstance(u, torch.Tensor):
        u_np = u.detach().cpu().numpy()
    else:
        u_np = u

    if u_np.ndim == 2:
        u_np = u_np[:, :, None]  # (T,B,1)

    # Drop generation 0 so that first birth is at t=0
    obs_plot = observations[lineage_idx:lineage_idx+1, 1:, :]  # (1, nGen-1, 4)

    # Determine how long to plot: sum of T's + extra
    t_step = ts[1] - ts[0]
    t_end = obs_plot[0, :, 3].sum() + extra_minutes
    t_end_idx = min(len(ts), int(t_end / t_step))

    plot_cs_and_lineage(
        ts=ts[:t_end_idx],
        samples=u_np[:t_end_idx, lineage_idx:lineage_idx+1, :],   # (T,1,1)
        observations=obs_plot,                                     # (1,nGen-1,4)
        xlabel=xlabel,
        ylabel=ylabel,
        title=titleStr,
        mechanismType=mechanismType
    )

def createLineages_torchsde(mu_eta, sigma_eta, gamma_shape, gamma_scale, mu_u, sigma_u, tau_u, nGenerations, batch_size, mechanismType, noiseLess=False, sdeRes='adaptive'):
        nMinPerGeneration = 60.0
        t_step, sim_duration = 1.0/60*1, nMinPerGeneration*nGenerations # [min]

        sde = SDE_1D(mu_u, sigma_u, tau_u)
        ts = np.arange(0, sim_duration, t_step) # [min]
        
        u0 = mu_u + sigma_u*torch.randn(batch_size, 1)
        while (u0 <= 0).any():
            u0 = mu_u + sigma_u*torch.randn(batch_size, 1)
            

        sys.setrecursionlimit(5000)
        
        if sdeRes == 'adaptive':
            adaptiveType = True
        elif sdeRes == 'constant':
            adaptiveType = False

        with torch.no_grad():
            u = torchsde.sdeint(sde, u0*torch.ones(batch_size, 1), torch.from_numpy(ts), adaptive=adaptiveType, dt=t_step).cpu().numpy()
            while (u <= 0).any():
                u = torchsde.sdeint(sde, u0*torch.ones(batch_size, 1), torch.from_numpy(ts), adaptive=adaptiveType, dt=t_step).cpu().numpy()
        
        observations = np.zeros((batch_size, int(nGenerations), 4)) # eta, xb, xd, T
        for l in range(batch_size):
            print(f'lineage {l}')
            single_cs_series = u[:,l,0]
            u0 = single_cs_series[0]
            for g in range(int(nGenerations)):
                if g == 0:
                    f = mu_eta
                    
                    if mechanismType == 'sizer':
                        xd = u0
                        xb = 0.5*u0
                    elif mechanismType == 'adder':
                        xd = 2*u0
                        xb = u0
                    
                    t_xd = 0.0
                    T = np.log(xd/xb)/(gamma_shape*gamma_scale)
                    t_xb = t_xd - T
                    initBacteria_t_xb = t_xb
                else:
                    f_above_1 = True
                    while f_above_1:
                        if noiseLess:
                            f = mu_eta
                        else:
                            f = mu_eta + sigma_eta*np.random.randn()
                        f_above_1 = f >= 1 or f <= 0
                    xb = observations[l, g-1, 2]*f # \mu m
                    t_xb = initBacteria_t_xb + observations[l, :g, 3].sum() # min
                    if noiseLess:
                        t_xd, xd = get_divisionTime(xb, t_xb, single_cs_series, ts, gamma_shape, gamma_scale, mechanismType, alpha=gamma_shape*gamma_scale)
                    else:
                        t_xd, xd = get_divisionTime(xb, t_xb, single_cs_series, ts, gamma_shape, gamma_scale, mechanismType)
                observations[l, g] = np.array([f, xb, xd, t_xd - t_xb])
        return observations, u, ts
    
def get_CR_str(observations):
  xb, xd = observations[:,:,1], observations[:,:,2]
  Delta = observations[:,:,2] - observations[:,:,1]
  T = observations[:,:,3]

  observations_alpha = observations.copy()
  observations_alpha[:,:,2] = 1/T*np.log(xd/xb)


  shuffledObservations_alpha = observations_alpha[:,:,1:].copy()
  for p in range(shuffledObservations_alpha.shape[0]):
    for t in range(shuffledObservations_alpha.shape[1]):
      for f in range(shuffledObservations_alpha.shape[2]):
        shuffledObservations_alpha[p,t,f] = shuffledObservations_alpha[np.random.randint(shuffledObservations_alpha.shape[0]), np.random.randint(shuffledObservations_alpha.shape[1]), f]

  xb_shuffled, alpha_shuffled, T_shuffled = shuffledObservations_alpha[:,:,0], shuffledObservations_alpha[:,:,1], shuffledObservations_alpha[:,:,2]
  xd_shuffled = xb_shuffled*np.exp(alpha_shuffled*T_shuffled)
  Delta_shuffled = xd_shuffled - xb_shuffled

  CR_xd = xd.std()/xd_shuffled.std()
  CR_Delta = Delta.std()/Delta_shuffled.std()

  CR_str = r'; $CR(x_d)=$' + f'{str(round(CR_xd, 3))}' + r', $CR(\Delta)=$' + f'{str(round(CR_Delta, 3))}; '
  return CR_str

def ml_optimization(lineage, mechanismType, bounds):
    
    N = int(2**5)
    best_nll = np.inf
    mu_us = np.arange(bounds[0][0], bounds[0][1], 0.1)
    
    df = pd.DataFrame(columns=['mu_u', 'sigma_u', 'tau_u', 'nll'])

    for i,mu_u in enumerate(mu_us):
        print(f'{i}/{len(mu_us)}', end=" ", flush=True)
        for sigma_u in np.arange(bounds[1][0], bounds[1][1], 0.01):
            #print(f'sigma_u = {sigma_u}', end=" ")
            for tau_u in np.arange(bounds[2][0], bounds[2][1], 5):
                nll = calc_logLikelihood(np.array([mu_u, sigma_u, tau_u]), lineage, mechanismType)
                df.loc[len(df)] = [mu_u, sigma_u, tau_u, nll]
                if nll < best_nll:
                    best_nll = nll
                    initialGuess = np.array([mu_u, sigma_u, tau_u])
                    #print(f'mu_u = {str(round(mu_u, 4))}, sigma_u = {str(round(sigma_u, 4))}, tau_u = {str(round(tau_u, 4))}. nll = {str(round(nll,3))}')
                
    res = minimize(calc_logLikelihood, initialGuess, bounds=bounds, args=(lineage, mechanismType), options={'disp': False})            

    
    mu_u_est, sigma_u_est, tau_u_est = res.x
    nll = res.fun
    
    
    return mu_u_est, sigma_u_est, tau_u_est, nll, df

def calc_logLikelihood(x, lineage, mechanismType, batchProcessing=True, returnLikelihoods=False):
    
    # lineage: [f, xb, xd, T])
    mu_u, sigma_u, tau_u = x
    
    
    trainStatisticsDict = pickle.load(open('trainStatistics_' + mechanismType + '_.pt', 'rb'))
    trainingDataMeans, trainingDataStds = trainStatisticsDict['trainingDataMeans'], trainStatisticsDict['trainingDataStds']
    
    model = PyTorchMLP(num_features=6, num_outputs=len(get_FTPD_bins())-1, means=trainingDataMeans, stds=trainingDataStds)
    model.load_state_dict(torch.load('./model_' + mechanismType + '_.pt', weights_only=True))
    model.eval()
    
    f, xb, xd, T = lineage[:,0], lineage[:,1], lineage[:,2], lineage[:,3]
    
    if mechanismType == 'sizer':
        logNormalInitialCond = -np.log(sigma_u * np.sqrt(2*np.pi)) - 0.5*np.power((xd[0] - mu_u)/sigma_u, 2)
    else:
        logNormalInitialCond = -np.log(sigma_u * np.sqrt(2*np.pi)) - 0.5*np.power(((xd[0]-xb[0]) - mu_u)/sigma_u, 2)
    
    paramsDict = dict()
    paramsDict['theta_u'] = dict()
    paramsDict['barrier'] = dict()
    paramsDict['theta_u']['mu_u'] = torch.tensor(mu_u, dtype=torch.float)[None][None]
    paramsDict['theta_u']['sigma_u'] = torch.tensor(sigma_u, dtype=torch.float)[None][None]
    paramsDict['theta_u']['tau_u'] = torch.tensor(tau_u, dtype=torch.float)[None][None]
    
    bin_edges = get_FTPD_bins()
    binStarts, binStops = bin_edges[:-1], bin_edges[1:] 
    likelihoodList = list()
    if not batchProcessing:
        
        
        logLikelihood = logNormalInitialCond
        likelihoodList.append(logNormalInitialCond)
        for k in range(1, lineage.shape[0]):
            
            if mechanismType == 'sizer':
                paramsDict['u0'] = torch.tensor(xd[k-1], dtype=torch.float)[None][None]
            else:
                paramsDict['u0'] = torch.tensor(xd[k-1] - xb[k-1], dtype=torch.float)[None][None]
            
            paramsDict['barrier']['xb'] = torch.tensor(xb[k], dtype=torch.float)[None][None]
            paramsDict['barrier']['alpha'] = torch.tensor(1/T[k]*np.log(xd[k]/xb[k]), dtype=torch.float)[None][None]
            
            x = torch.cat((paramsDict['u0'], paramsDict['barrier']['xb'], paramsDict['barrier']['alpha'], paramsDict['theta_u']['mu_u'], paramsDict['theta_u']['sigma_u'], paramsDict['theta_u']['tau_u']), dim=1)
            hists = model(x)[0].detach().cpu().numpy()
            
            query_T = T[k]
            indices = np.logical_and(query_T >= binStarts, query_T < binStops)
            if indices.any():
                f_T = hists[indices][0]
                if f_T > 0:
                    log_f_T = np.log(f_T)
                else:
                    likelihoodList.append(np.inf)
                    if returnLikelihoods:
                        return np.inf, likelihoodList
                    else:
                        return np.inf
            else:
                likelihoodList.append(np.inf)
                if returnLikelihoods:
                    return np.inf, likelihoodList
                else:
                    return np.inf
            logLikelihood += log_f_T
            likelihoodList.append(log_f_T)
    else:
            
    
        # Prepare the tensors for batch processing
        u0 = torch.tensor([xd[k-1] if mechanismType == 'sizer' else xd[k-1] - xb[k-1] for k in range(1, lineage.shape[0])], dtype=torch.float).unsqueeze(1)
        xb_batch = torch.tensor(xb[1:], dtype=torch.float).unsqueeze(1)
        alpha_batch = torch.tensor([1/T[k]*np.log(xd[k]/xb[k]) for k in range(1, lineage.shape[0])], dtype=torch.float).unsqueeze(1)
        
        # Concatenate the tensors
        x_batch = torch.cat((u0, xb_batch, alpha_batch, paramsDict['theta_u']['mu_u'].expand(u0.size(0), -1), paramsDict['theta_u']['sigma_u'].expand(u0.size(0), -1), paramsDict['theta_u']['tau_u'].expand(u0.size(0), -1)), dim=1)
        
        # Process the batch through the model
        hists_batch = model(x_batch).detach().cpu().numpy()
        
        # Compute the log likelihood for each element in the batch
        logLikelihood = logNormalInitialCond
        likelihoodList.append(logNormalInitialCond)
        for k in range(1, lineage.shape[0]):
            query_T = T[k]
            indices = np.logical_and(query_T >= binStarts, query_T < binStops)
            if indices.any():
                f_T = hists_batch[k-1][indices][0]
                if f_T > 0:
                    log_f_T = np.log(f_T)
                else:
                    likelihoodList.append(np.inf)
                    if returnLikelihoods:
                        return np.inf, likelihoodList
                    else:
                        return np.inf
            else:
                likelihoodList.append(np.inf)
                if returnLikelihoods:
                    return np.inf, likelihoodList
                else:
                    return np.inf
            logLikelihood += log_f_T
            likelihoodList.append(log_f_T)
    
    
    nll = -logLikelihood    
    #print(f'mu_u = {str(round(mu_u, 4))}, sigma_u = {str(round(sigma_u, 4))}, tau_u = {str(round(tau_u, 4))}. nll = {str(round(nll,3))}')
    if returnLikelihoods:
        return nll, likelihoodList
    else:
        return nll

    
def plot(ts, samples, xlabel, ylabel, title=''):
    samples = np.transpose(samples[:,:,0])
    plt.figure(figsize=(20/1.5,5/1.5))
    for i, sample in enumerate(samples):
        plt.plot(ts, sample[:len(ts)], linewidth = 0.5, label=f'c {i}')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.show()
