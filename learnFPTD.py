#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 18:49:34 2025

@author: ron.teichner
"""
import torch
import numpy as np
import pickle
import os.path
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from main_func import SDE_1D, plot, get_divisionTime, plot_cs_and_lineage, get_CR_str, calc_FTPD_wrapper, createLineages, get_FTPD_bins, rand_FTPD, PyTorchMLP, FPTDDataset, ResBlock, w1_pot_loss

enablePlots = True
enableTrain = True

enable_mseLoss = False
enable_Both = False

for mechanismType in ['adder']:#,'sizer']:


    binDiff = torch.tensor(get_FTPD_bins(), dtype=torch.float).diff()[0]
    
    training_data = FPTDDataset(mechanismType, 'train')
    validation_data = FPTDDataset(mechanismType, 'validation')
    
    trainingData = torch.zeros((0,6))
    j=0
    bin_edges = get_FTPD_bins()
    binCenters = (bin_edges[:-1] + np.diff(bin_edges)/2)
    maxT_list = list()
    for paramsDict, hist in zip(training_data.params_list, training_data.hist_list):
        maxT_list.append(binCenters[np.argmax(hist > 0)])
        trainingData = torch.cat((trainingData, torch.cat((paramsDict['u0'], paramsDict['barrier']['xb'], paramsDict['barrier']['alpha'], paramsDict['theta_u']['mu_u'], paramsDict['theta_u']['sigma_u'], paramsDict['theta_u']['tau_u']))[None]), dim=0)
        if hist[0]*binDiff == 1:
            j+=1
    print(f'{str(round(j/len(training_data)*100,1))}% FPTDs with p(T<5min)=1 in training set')
    if enablePlots:
        plt.figure(), plt.hist(x=maxT_list, bins=int(len(maxT_list)/10),  density=True, histtype='step', cumulative=True, linewidth=1, label='maxT'), plt.legend(), plt.xlabel('min'), plt.grid(), plt.show()
    
    
    validationData = torch.zeros((0,6))
    j=0
    for paramsDict, hist in zip(validation_data.params_list, validation_data.hist_list):
        validationData = torch.cat((validationData, torch.cat((paramsDict['u0'], paramsDict['barrier']['xb'], paramsDict['barrier']['alpha'], paramsDict['theta_u']['mu_u'], paramsDict['theta_u']['sigma_u'], paramsDict['theta_u']['tau_u']))[None]), dim=0)
        if hist[0]*binDiff == 1:
            j+=1
    print(f'{str(round(j/len(validation_data)*100,1))}% FPTDs with p(T<5min)=1 in validation set')
    
    trainingDataMeans = trainingData.mean(dim=0)
    trainingDataStds = trainingData.std(dim=0)
    
    pickle.dump({'trainingDataMeans': trainingDataMeans, 'trainingDataStds': trainingDataStds}, open('trainStatistics_' + mechanismType + '_.pt', 'wb'))
    
    trainLoader = DataLoader(training_data, batch_size=16, shuffle=True)
    validationLoader = DataLoader(validation_data, batch_size=len(validation_data), shuffle=True)
    
    model = PyTorchMLP(num_features=6, num_outputs=len(get_FTPD_bins())-1, means=trainingDataMeans, stds=trainingDataStds, softMax=False)
    dx = torch.diff(model.bin_edges)
    
    binCenters = (model.bin_edges[:-1] + torch.diff(model.bin_edges)/2).detach().cpu().numpy()
        
    
    if enableTrain:
    
        if enable_mseLoss:
            lr = 1e-3
        else:
            lr = 1e-4
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=25)
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',         # you're minimizing validation W1
            factor=0.5,         # reduce LR by 2x
            patience=8,         # try 5–10
            threshold=1e-3,     # 0.1% relative improvement
            threshold_mode='rel',
            cooldown=2,         # small cooldown after a reduction
            min_lr=1e-7
        )

        
        criterion = w1_pot_loss
        MSELoss = torch.nn.MSELoss(reduction='sum')
        
        # --- History containers for W1 (per epoch) ---
        train_w1_history = []
        val_w1_history = []
        
        # (Optional) keep if you want to track W1 vs RAW targets when using label smoothing
        # train_w1_raw_history = []
    
        epoch = -1
        bestValLoss = np.inf  # we will compare against val_w1_epoch
        while True:
            epoch += 1
            
            model = model.train()
    
            # --- Per-epoch accumulators for TRAIN ---
            epoch_train_w1_sum = 0.0
            epoch_train_batches = 0
    
            # Keep last batch for the training subplot / asserts
            esthists_last_train = None
            hist_last_train = None
    
            for batch_idx, (x, hist) in enumerate(trainLoader):
                optimizer.zero_grad()
                
                esthists = model(x)
                if enable_mseLoss:
                    train_loss = MSELoss(esthists * dx, hist * dx) / esthists.size(0)
                elif enable_Both:
                    train_loss = MSELoss(esthists * dx, hist * dx) / esthists.size(0) + criterion(esthists, hist)
                else:
                    train_loss = criterion(esthists, hist)  # W1 (minutes)
                
                train_loss.backward()
                
                if batch_idx == 0:
                    # --- Print mean gradient ---
                    total_grad = 0.0
                    param_count = 0
                    for param in model.parameters():
                        if param.grad is not None:
                            total_grad += param.grad.abs().mean().item()
                            param_count += 1
                    if param_count > 0:
                        mean_grad = total_grad / param_count
                        #print(f"Mean gradient magnitude: {mean_grad:.6f}")
                        print(f"Mean gradient magnitude: {mean_grad:.3e}")
                    else:
                        print("No gradients found.")

                
                if not enable_mseLoss or enable_Both:
                    # --- Gradient clipping (before optimizer.step) ---
                    # (returns pre-clip total norm; useful for debug if you want to log it)
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                
                optimizer.step()
                
                
    
                # --- Accumulate TRAIN W1 ---
                if enable_mseLoss or enable_Both:
                    epoch_train_w1_sum += float(criterion(esthists, hist).item())
                else:
                    epoch_train_w1_sum += float(train_loss.item())
                epoch_train_batches += 1
    
                # Save last batch for plotting/asserts after the loop
                esthists_last_train = esthists.detach()
                hist_last_train = hist.detach()
            
            # --- End-of-epoch TRAIN metrics ---
            train_w1_epoch = epoch_train_w1_sum / max(1, epoch_train_batches)
            train_w1_history.append(train_w1_epoch)
    
            # Your existing "normalized" train loss (computed on the last train batch)
            
            trainNormalizedLoss = 0.5 * (dx[None].expand(hist_last_train.shape[0], -1) *
                                         torch.abs(esthists_last_train - hist_last_train)
                                        ).sum(dim=1).mean().item()
            W_train = train_w1_epoch  # epoch-mean W1 for printing
            
            # --- Asserts on the last train batch ---
            assert torch.abs((dx * esthists_last_train[0]).sum() - 1) < 1e-3, \
                f'train model sum to {(dx * esthists_last_train[0]).sum()}'
            assert torch.abs((dx * hist_last_train[0]).sum() - 1) < 1e-3, \
                f'train gt sum to 1 {(dx * hist_last_train[0]).sum()}'
            
            # --- Train subplot (uses last train batch, as before) ---
            if enablePlots: 
                plt.figure()
                plt.subplot(1,2,1)
                plt.plot(binCenters, esthists_last_train[0].detach().cpu().numpy(), label='model')
                plt.plot(binCenters, hist_last_train[0].detach().cpu().numpy(), linestyle='dashed', label='gt') 
                
                if (np.cumsum((dx * hist_last_train[0]).numpy()) == 0).any():
                    start = binCenters[np.max([0, np.where(np.cumsum((dx * hist_last_train[0]).numpy()) == 0)[0][-1] - 1])]
                else:
                    start = binCenters[np.argmin(np.cumsum((dx * hist_last_train[0]).numpy()))]
                stop = binCenters[np.min([np.where(np.cumsum((dx * hist_last_train[0]).numpy()) >= 0.999)[0][0] + 3, len(binCenters) - 1])]
            
                plt.xlim([start, stop])
                #plt.xlim([0, 80])
                plt.xlabel('min')
                plt.legend(loc='upper left')
                plt.grid()
                plt.title(f'FPTD train epoch {epoch}')
            
            # --- VALIDATION (once per epoch) ---
            model.eval()
            val_w1_sum = 0.0
            val_batches = 0
    
            # Keep last batch for the validation subplot / asserts
            esthists_last_val = None
            hist_last_val = None
    
            with torch.no_grad():
                for batch_idx, (x, hist) in enumerate(validationLoader):
                    esthists = model(x)
                    if enable_mseLoss:                        
                        val_loss = MSELoss(esthists * dx, hist * dx) / esthists.size(0)
                    elif enable_Both:
                        val_loss = MSELoss(esthists * dx, hist * dx) / esthists.size(0) + criterion(esthists, hist)
                    else:
                        val_loss = criterion(esthists, hist)  # W1 on validation batch
                    
                    if enable_mseLoss or enable_Both:
                        val_w1_sum += float(criterion(esthists, hist).item())
                    else:
                        val_w1_sum += float(val_loss.item())
                    val_batches += 1
    
                    esthists_last_val = esthists
                    hist_last_val = hist
            
            val_w1_epoch = val_w1_sum / max(1, val_batches)
            val_w1_history.append(val_w1_epoch)
    
            # Step scheduler on validation W1
            scheduler.step(val_w1_epoch)
            
            # Your existing "normalized" val loss (computed on the last val batch)
            valNormalizedLoss = 0.5 * (dx[None].expand(hist_last_val.shape[0], -1) *
                                       torch.abs(esthists_last_val - hist_last_val)
                                      ).sum(dim=1).mean().item()
            
            # Save best model by validation W1
            if val_w1_epoch < bestValLoss:
                bestValLoss = val_w1_epoch
                #torch.save(model.state_dict(), f'./model_epoch_{str(epoch).zfill(6)}.pt')
                torch.save(model.state_dict(), './model_' + mechanismType + '_.pt')
    
            # --- Asserts on the last val batch ---
            assert torch.abs((dx * esthists_last_val[0]).sum() - 1) < 1e-3, \
                f'validation model sum to {(dx * esthists_last_val[0]).sum()}'
            assert torch.abs((dx * hist_last_val[0]).sum() - 1) < 1e-3, \
                f'validation gt sum to 1 {(dx * hist_last_val[0]).sum()}'
            
            # --- Validation subplot (uses last val batch, as before) ---
            if enablePlots: 
                plt.subplot(1,2,2)
                plt.plot(binCenters, esthists_last_val[0].detach().cpu().numpy(), label='model')
                plt.plot(binCenters, hist_last_val[0].detach().cpu().numpy(), linestyle='dashed', label='gt') 
                
                if (np.cumsum((dx * hist_last_val[0]).numpy()) == 0).any(): 
                    start = binCenters[np.max([0, np.where(np.cumsum((dx * hist_last_val[0]).numpy()) == 0)[0][-1] - 1])] 
                else: 
                    start = binCenters[np.argmin(np.cumsum((dx * hist_last_val[0]).numpy()))] 
                stop = binCenters[np.min([np.where(np.cumsum((dx * hist_last_val[0]).numpy()) >= 0.999)[0][0] + 3, len(binCenters) - 1])] 
                
                plt.xlim([start, stop])
                plt.xlabel('min')
                plt.legend(loc='upper left')
                plt.grid()
                plt.title('FPTD validation')
                plt.tight_layout()
                plt.show()
    
            # --- Epoch summary print ---
            print(
                mechanismType
                + f' epoch {epoch}: lr = {optimizer.param_groups[0]["lr"]}; '
                + f'trainNormalizedLoss = {trainNormalizedLoss*100:.2f}%, '
                + f'trainW1 = {train_w1_epoch:.6f}, '
                + f'valNormalizedLoss = {valNormalizedLoss*100:.2f}%, '
                + f'valW1 = {val_w1_epoch:.6f}; '
                + f'best valW1 so far = {bestValLoss:.6f}'
            )
            
            # --- End condition: save W1 histories + figure, then break ---
            if optimizer.param_groups[0]["lr"] < 1e-6:
                # Save the history lists
                hist_save = {
                    'train_w1': train_w1_history,
                    'val_w1'  : val_w1_history,
                }
                if enable_mseLoss:
                    pickle.dump(hist_save, open(f'mseLoss_w1_history_{mechanismType}.pkl', 'wb'))
                elif enable_Both:
                    pickle.dump(hist_save, open(f'both_w1_history_{mechanismType}.pkl', 'wb'))
                else:
                    pickle.dump(hist_save, open(f'w1_history_{mechanismType}.pkl', 'wb'))
    
                # Also save as .npy if you like (uncomment):
                # np.save(f'train_w1_{mechanismType}.npy', np.array(train_w1_history))
                # np.save(f'val_w1_{mechanismType}.npy', np.array(val_w1_history))
    
                # Plot and save W1 vs epoch
                plt.figure(figsize=(6.5, 4.0))
                plt.plot(train_w1_history, label='Train W1', lw=2)
                plt.plot(val_w1_history,   label='Validation W1', lw=2)
                plt.xlabel('Epoch')
                plt.ylabel('W1 distance (minutes)')
                plt.title(f'W1 vs Epoch — {mechanismType}')
                plt.yscale('log')
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()
                if enable_mseLoss:
                    plt.savefig(f'mseLoss_w1_vs_epoch_{mechanismType}.png', dpi=150)
                elif enable_Both:
                    plt.savefig(f'both_w1_vs_epoch_{mechanismType}.png', dpi=150)
                else:
                    plt.savefig(f'w1_vs_epoch_{mechanismType}.png', dpi=150)
                plt.close()
    
                break

    else:
        model.load_state_dict(torch.load('./model_' + mechanismType + '_.pt', weights_only=True))
        model.eval()
        
        for batch_idx, (x, hist) in enumerate(validationLoader):
            
            esthists = model(x)
        x = x.detach().cpu().numpy()
        
        valNormalizedLoss = list()
        for i in range(esthists.shape[0]): 
            valNormalizedLoss.append(0.5*(torch.diff(model.bin_edges)[None].expand(hist[i:i+1].shape[0],-1)*torch.abs(esthists[i:i+1]-hist[i:i+1])).sum(dim=1).mean().item())
        
        plt.figure(), plt.hist(x=100*np.asarray(valNormalizedLoss), bins=int(len(valNormalizedLoss)/10),  density=True, histtype='step', cumulative=True, linewidth=1, label=''), plt.legend(), plt.xlabel('normalized error model '+mechanismType + ' [%]'), plt.grid(), plt.show()
        
        
    # paramsDict['u0'], paramsDict['barrier']['xb'], paramsDict['barrier']['alpha'], paramsDict['theta_u']['mu_u'], paramsDict['theta_u']['sigma_u'], paramsDict['theta_u']['tau_u']))[None]), dim=0)    
        for i in range(esthists.shape[0]): 
            if enablePlots: 
                plt.figure()
                plt.plot(binCenters, esthists[i].detach().cpu().numpy(), label='model')
                plt.plot(binCenters, hist[i].detach().cpu().numpy(), linestyle='dashed', label='gt') 
                if (np.cumsum((torch.diff(model.bin_edges)*hist[i]).numpy())==0).any(): 
                    start = binCenters[np.max([0, np.where(np.cumsum((torch.diff(model.bin_edges)*hist[i]).numpy())==0)[0][-1] -1])] 
                else: 
                    start = binCenters[np.argmin(np.cumsum((torch.diff(model.bin_edges)*hist[i]).numpy()))] 
                stop = binCenters[np.min([np.where(np.cumsum((torch.diff(model.bin_edges)*hist[i]).numpy())>=0.999)[0][0] + 3, len(binCenters)-1])]
            
                plt.xlim([start, stop])
            
                plt.xlabel('min')
                plt.legend(loc='upper left')
                plt.grid()
                plt.title('FPTD validation. ' + r'$u_0=$'+f'{str(round(x[i,0],2))}'+r'$\mu m, x_b=$'+f'{str(round(x[i,1],2))}'+r'$\mu m, \alpha=$'+f'{str(round(x[i,2],5))}'+r'$\mathrm{min}^{-1}, \mu_u=$'+f'{str(round(x[i,3],1))}'+r'$\mu m, \sigma_u=$'+f'{str(round(x[i,4],5))}'+r'$\mu m, \tau_u=$'+f'{str(round(x[i,5],1))}'+r'$\mathrm{min}$')
                plt.tight_layout()
                plt.show()
            
            
