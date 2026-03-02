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
repeatTimes = 50

enable_sample_params = True
enable_singeSetPerDataset = True
enable_createLineages = True
enable_constantThr = False


if enable_constantThr:
    thrStr = 'constantThr'
else:
    thrStr = ''


for nGenerations in nGenerations_all:
    if enable_sample_params:
        
        csv_path_sizer = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_sizer.csv'
        csv_path_adder = '/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/datasets_analysis/datasets_theta_u_estimates_dimensionless_adder.csv'
        
        for mechanismType in ['sizer', 'adder', 'LFC']:
            if mechanismType in ['sizer','LFC']:
                csv_path = csv_path_sizer
            elif mechanismType == 'adder':
                csv_path = csv_path_adder
            
            for r in range(repeatTimes):
                
                if enable_singeSetPerDataset:
                    
                    sampled_params = draw_param_set_from_csv(csv_path, 'sizer' if mechanismType=='LFC' else mechanismType)
                    
                    
                    
                    # 2) Reorder tuple elements explicitly and remove .item()
                    mu_u   = float(sampled_params["theta_u"][0])  # mu
                    tau_u  = float(sampled_params["theta_u"][1])  # tau
                    sigma_u= float(sampled_params["theta_u"][2])  # sigma
                    
                    #u0     = float(sampled_params["u0"])
                    xb     = float(sampled_params["xb"])
                    alpha  = float(sampled_params["alpha"])
                    gamma_shape = float(sampled_params["gamma_shape"])
                    gamma_scale = float(sampled_params["gamma_scale"])
                    
                    if enable_constantThr:
                        sigma_u = 1e-1
                        tau_u = 1e-1
                    print(f'mechanismType={mechanismType}, r={r}, mu_u={mu_u}, sigma_u={sigma_u}, tau_u={tau_u}')
                        
                    if mechanismType in ['LFC']:
                        beta = np.random.rand()
                        sigma2_zeta = 0.02*np.random.rand()
                    
                    
                
                for b in range(nLineages):
                    
                    if not enable_singeSetPerDataset:
                        
                        sampled_params = draw_param_set_from_csv(csv_path, 'sizer' if mechanismType=='LFC' else mechanismType)
                        
                        
                        
                        # 2) Reorder tuple elements explicitly and remove .item()
                        mu_u   = float(sampled_params["theta_u"][0])  # mu
                        tau_u  = float(sampled_params["theta_u"][1])  # tau
                        sigma_u= float(sampled_params["theta_u"][2])  # sigma
                        
                        #u0     = float(sampled_params["u0"])
                        xb     = float(sampled_params["xb"])
                        alpha  = float(sampled_params["alpha"])
                        gamma_shape = float(sampled_params["gamma_shape"])
                        gamma_scale = float(sampled_params["gamma_scale"])
                        
                        if enable_constantThr:
                            sigma_u = 1e-3
                            tau_u = 12
                        
                        print(f'mechanismType={mechanismType}, r={r}, lineage={b}, mu_u={mu_u}, sigma_u={sigma_u}, tau_u={tau_u}')
                        
                        if mechanismType in ['LFC']:
                            beta = np.random.rand()
                            sigma2_zeta = 0.02*np.random.rand()
                    
                    
                    
                    if enable_createLineages:
                        observations, u, ts = createLineages(
                            mu_eta, sigma_eta, gamma_shape, gamma_scale,
                            mu_u, sigma_u, tau_u,
                            nGenerations=nGenerations,
                            batch_size=1,
                            mechanismType=mechanismType,
                            LFC_beta=beta, LFC_sigma2_zeta=sigma2_zeta,
                            dimensionless=True)
                    
                        if b == 0:
                            observations_all = np.zeros((nLineages, nGenerations, observations.shape[2]))
                            if mechanismType in ['sizer', 'adder']:
                                u_all = np.zeros((u.shape[0], nLineages))
                            gt_theta_u_list = list()
                        
                        observations_all[b] = observations[0]
                        if mechanismType in ['sizer', 'adder']:
                            u_all[:,b] = u[:,0]
                        else:
                            u_all = None
                        
                        if mechanismType in ['LFC']:
                            gt_theta_u_list.append({'mu_u': mu_u, 'sigma_u': sigma_u, 'tau_u': tau_u, 'beta': beta, 'sigma2_zeta': sigma2_zeta})
                        else:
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
                    
                filename = outputDir + 'largeDB_' + thrStr +  mechanismType + '_' + str(nGenerations) + '_generations' + str(nLineages) + '_lineages_repeat_' + str(r) + '.pt'
                if enable_createLineages:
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
