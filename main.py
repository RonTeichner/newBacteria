#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 22 19:24:45 2025

@author: ron.teichner
"""

import torch
from torch import nn
import numpy as np
import sys
import matplotlib.pyplot as plt
import torchsde
from scipy import interpolate
from main_func import SDE_1D, plot, get_divisionTime, plot_cs_and_lineage, get_CR_str, calc_FTPD_wrapper, createLineages
from IPython import display
import pickle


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


plt.close('all')


mechanismType = 'adder' #'adder'

if mechanismType == "sizer":
    mu_u, sigma_u = 1.0, 0.1 # [mu m]
elif mechanismType == "adder":
    mu_u, sigma_u = 0.5, 0.05 # [mu m]
    
tau_u = 40#[2, 40, 200] # [min]

xb_0_mu, xb_0_sigma = 0.5, np.sqrt(0.0025)
mu_eta = 0.5
sigma_eta = 0.05**2
gamma_shape, gamma_scale = 25, 9.4e-4



batch_size, state_size = 100000, 1
u0 = (mu_u + sigma_u*torch.randn(batch_size, state_size))[0]
xb = mu_u/2
alpha = gamma_shape*gamma_scale
#tau_u = 40
query_T = 25


seed = 123

# --- Pass 1: get observations only (no u stored) ---
gen1 = torch.Generator(device="cpu").manual_seed(seed)
obs_sizer, obs_adder, ts, t_step, u_unused, hist_sizer, bin_edges_sizer, *_ = calc_FTPD_wrapper(
    u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size,
    query_T=query_T, mechanismType=mechanismType,
    generator=gen1,
    return_u=False
)

observations = obs_sizer if mechanismType == "sizer" else obs_adder
FPTs = observations[:, :, 3].flatten()

idx1 = int(np.argmin(np.abs(observations[:, :, 3] - np.quantile(FPTs, 0.15))))
idx2 = int(np.argmin(np.abs(observations[:, :, 3] - np.quantile(FPTs, 0.50))))
idx3 = int(np.argmin(np.abs(observations[:, :, 3] - np.quantile(FPTs, 0.85))))

# --- Pass 2: re-run with same seed, store only the 3 requested trajectories ---
gen2 = torch.Generator(device="cpu").manual_seed(seed)
obs_sizer2, obs_adder2, ts, t_step, u_store, hist_sizer2, bin_edges_sizer2, *_ = calc_FTPD_wrapper(
    u0, xb, alpha, mu_u, sigma_u, tau_u, batch_size,
    query_T=query_T, mechanismType=mechanismType,
    generator=gen2,
    return_u=True,
    track_indices=[idx1, idx2, idx3]
)

observations2 = obs_sizer2 if mechanismType == "sizer" else obs_adder2

# Build a 3-lineage observations array for plotting (no in-place overwrite of the big array)
obs_plot = observations2[[idx1, idx2, idx3], :, :]

titleStr = ""
paramStr = (
    r'$\mu_u=$' + f'{round(mu_u,2)}' + r'$\mathrm{\mu m}, $'
    r'$\sigma_u=$' + f'{round(sigma_u,2)}' + r'$\mathrm{\mu m}, $'
    r'$\tau_u=$' + f'{round(tau_u)}' + r'$\mathrm{min}$'
)

# u_store should already be (len(ts), 3, 1) if your simulate_fpt_ou_exact stores that way.
# If your u_store is (len(ts), 3) then use u_store[:, :, None] to add the last dim.
if u_store.ndim == 2:
    u_store = u_store[:, :, None]

# Plot up to just after the max division time among the 3 selected lineages
t_end_idx = int((obs_plot[:, 0, 3].max() + 5) / t_step)


plot_cs_and_lineage(
    ts[:t_end_idx],
    u_store[:t_end_idx, :, :],        # (T, 3, 1)
    obs_plot,                         # (3, 1, 4)
    xlabel='min',
    ylabel=r'$\mathrm{[\mu m]}$',
    title=titleStr,
    mechanismType=mechanismType,
    FPTs=observations2[:, :, 3].flatten(),
    paramStr=paramStr,
    hist=hist_sizer2,
    bin_edges=bin_edges_sizer2,
    plotOnlyInputHist=True
)


nGenerations = 25
nLineagesToSim = 1

observations, u, ts = createLineages(
    mu_eta, sigma_eta, gamma_shape, gamma_scale,
    mu_u, sigma_u, tau_u,
    nGenerations=nGenerations,
    batch_size=nLineagesToSim,
    mechanismType=mechanismType
)

plot_complete_lineage_from_createLineages(
    ts=ts,
    u=u,
    observations=observations,
    lineage_idx=0,
    mechanismType=mechanismType,
    titleStr=f"Complete lineage (gens 1..{nGenerations-1})"
)


