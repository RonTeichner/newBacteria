#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Feb 15 18:53:09 2025

@author: ron.teichner
"""

from main_func import draw_param_set_from_csv, createLineages, calc_FTPD_wrapper, plot_complete_lineage_from_createLineages
import torch
import numpy as np
import pickle
import os.path
import matplotlib.pyplot as plt
from time import sleep


mu_eta = 0.5
sigma_eta = 0.05

outputDir = '/Users/ron.teichner/Library/CloudStorage/OneDrive-Technion/Dropbox/KuheliBacteria/datasets for paper/Synthetic_data/'

nGenerations_all = [25]
nLineages = 50
repeatTimes = 100

enable_sample_params = True
enable_singeSetPerDataset = True


for nGenerations in nGenerations_all:
    for r in range(repeatTimes):
        if enable_sample_params:
            
            csv_path_sizer = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_sizer.csv'
            csv_path_adder = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_adder.csv'
            
            for mechanismType in ['sizer', 'adder']:
                if mechanismType == 'sizer':
                    csv_path = csv_path_sizer
                elif mechanismType == 'adder':
                    csv_path = csv_path_adder
                
                for b in range(nLineages):
                    if not(enable_singeSetPerDataset) or r==0:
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
                        gamma_shape = float(sampled_params["gamma_shape"])
                        gamma_scale = float(sampled_params["gamma_scale"])
                    
                    rng = np.random.default_rng()
                    u0 = float(rng.normal(loc=mu_u, scale=max(sigma_u, 1e-12)))
                    tries = 0
                    if mechanismType == "sizer":
                        u0_min_thr = 0.4
                    else:
                        u0_min_thr = 0.2
                    while u0 <= u0_min_thr and tries < 1000:
                        u0 = float(rng.normal(loc=mu_u, scale=max(sigma_u, 1e-12)))
                        tries += 1
                    if u0 <= 0:
                        u0 = abs(u0) if u0 != 0 else abs(mu_u) if mu_u != 0 else abs(sigma_u)
                    
                        
                    
                    
                    observations, u, ts = createLineages(
                        mu_eta, sigma_eta, gamma_shape, gamma_scale,
                        mu_u, sigma_u, tau_u,
                        nGenerations=nGenerations,
                        batch_size=1,
                        mechanismType=mechanismType,
                        dimensionless=True)
                    
                    if b == 0:
                        observations_all = np.zeros((nLineages, nGenerations, observations.shape[2]))
                        u_all = np.zeros((u.shape[0], nLineages))
                        gt_theta_u_list = list()
                    
                    observations_all[b] = observations[0]
                    u_all[:,b] = u[:,0]
                    gt_theta_u_list.append({'mu_u': mu_u, 'sigma_u': sigma_u, 'tau_u': tau_u})
                    
                    if False:
                        plot_complete_lineage_from_createLineages(
                            ts=ts,
                            u=u,
                            observations=observations,
                            lineage_idx=0,
                            mechanismType=mechanismType,
                            titleStr=f"Complete lineage (gens 1..{nGenerations-1})" + ' ' + mechanismType
                        )
                    
                filename = outputDir + 'largeDB_' + mechanismType + '_' + str(nGenerations) + '_generations' + str(nLineages) + '_lineages_repeat_' + str(r) + '.pt'
                pickle.dump({'observations': observations_all, 'u': u_all, 'ts': ts, 'gt_theta_u_list': gt_theta_u_list}, open(filename, 'wb'))
                    
            
        else:
            noiseLess = False
            gamma_shape, gamma_scale = 25, 9.4e-4
            for mechanismType in ['sizer', 'adder']:
                if mechanismType == 'sizer':
                    mu_u, sigma_u = 1.0, 0.1 # [mu m]
                elif mechanismType == 'adder':
                    mu_u, sigma_u = 0.5*1.0, 0.5*0.1 # [mu m]
                    
                for tau_u in [2,40,200]:
            
                    filename = 'largeDB_' + mechanismType + '_tau_' + str(tau_u) + '_lineages.pt'
                    print('starting ' + filename)
                    sleep(1)
                    if True:#not(os.path.isfile(filename)):
                        observations, u, ts = createLineages(mu_eta, sigma_eta, gamma_shape, gamma_scale, mu_u, sigma_u, tau_u, nGenerations, nLineages, mechanismType, noiseLess=noiseLess, sdeRes='constant')
                        # observations: [f, xb, xd, T])
                        pickle.dump({'observations': observations, 'u': u, 'ts': ts}, open(filename, 'wb'))
