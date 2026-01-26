# Likelihood-Based Identification of Cell Division Mechanisms

This repository contains the code and data for the paper "Likelihood-Based Identification of Cell Division Mechanisms", which develops a framework for identifying bacterial cell division control mechanisms using a hybrid analytical-machine learning approach.

## Overview

We present a likelihood-based framework to distinguish between two fundamental cell division mechanisms:
- **Sizer mechanism**: Division occurs when a cell reaches a critical size
- **Adder mechanism**: Division occurs after adding a fixed size increment

The framework accounts for fluctuating thresholds modeled as an Ornstein-Uhlenbeck process and uses neural networks to approximate first-passage-time distributions.

## Key Results

### Cell Growth and Division Dynamics
![Cell lineages](Bacteria-lineagesOnly.png)

*Two simulated lineages showing sizer (bottom) and adder (top) mechanisms. The fluctuating threshold u(t) (red) interacts differently with cell size x(t) (black) and added size Δ(t) (green) depending on the mechanism.*

### Correlation Analysis
![Correlation plots](corrplot2.png)

*Birth size vs added size correlation plots showing how threshold autocorrelation (τ_u) influences division patterns. Traditional correlation-based analysis only works reliably when τ_u is small.*

### First-Passage Time Analysis
![FPTD Analysis](Bacteria-FPTD.png)

*First-passage-time distributions. (a) Sample trajectories showing threshold-crossing events. (b) Empirical distributions for different correlation times.*

### Model Performance
![Training Results](train.png)

*Wasserstein-1 distance during neural network training for both sizer and adder mechanisms.*

### Likelihood Contours
![Contour Analysis](contour_comparison.png)

*Negative log-likelihood contours showing parameter relationships and model discrimination capabilities.*

## Repository Structure

```
├── main.py                 # Main script for running simulations
├── main_func.py           # Core functions for SDE modeling
├── nll_contours.py        # Negative log-likelihood contour generation
├── correlationPlots.py    # Correlation analysis tools
├── ml_estimation.py       # Maximum likelihood estimation
├── createLineagesDump.py  # Generate bacterial lineage data
├── learnFPTD.py          # First passage time distribution learning
└── pt2csv.py             # Data conversion utilities
```

## Requirements

- Python 3.x
- PyTorch
- NumPy
- Matplotlib
- SciPy
- Pandas

## Usage

1. Generate and analyze lineage data using the provided notebook [BacteriaDataVisualization.ipynb](BacteriaDataVisualization.ipynb)

2. Train FPTD neural networks:
```bash
python learnFPTD.py
```
The train script generates a dataset. Another option is to download our generated dataset [here]([https://technionmail-my.sharepoint.com/:f:/g/personal/ron_teichner_technion_ac_il/EjTFMT3BKhVIgQ3JIqp5bkIB0iLAXSd-z8o6CwXgZzD1Xg?e=AXbF4Y](https://technionmail-my.sharepoint.com/:f:/g/personal/ron_teichner_technion_ac_il/IgA0xTE9wSoVSIENySKqeW5CAdIiwF0nfs_KOgsF4Gcw9V4?e=F6i1tD)), and place the files in the directory of the project. Then the script will only train the neural network.

3. Run likelihood analysis:
```bash
python ml_estimation.py
```
The analysis runs on lineasges that are generated using [createLineagesDump.py](createLineagesDump.py). Rather then creating the lineages, another option is to download our generated lineages [here]([https://technionmail-my.sharepoint.com/:f:/g/personal/ron_teichner_technion_ac_il/EpSU20Kq-XRIkYpCI0kFoj0BbFhTkU7PpYA1Tb_2jASmZw?e=riPWWD](https://technionmail-my.sharepoint.com/:f:/g/personal/ron_teichner_technion_ac_il/IgCUlNtCqvl0SJGKQiNJBaI9AWxYU5FOz6WANU2_9owEpmc?e=uEu5FX)).

4. Generate likelihood visualizations:
```bash
python nll_contours.py
```

## Parameters

Key model parameters include:
- μ_u: Mean threshold
- σ_u: Threshold standard deviation
- τ_u: Correlation time
- α: Growth rate parameters
- η: Division ratio parameters

## Citation

If you use this code in your research, please cite our paper:
```
@article{teichner2025likelihood,
  title={Likelihood-Based Identification of Cell Division Mechanisms},
  author={Teichner, Ron and Meir, Ron and Brenner, Naama},
  year={2025}
}
```

## Contributors

- Ron Teichner
- Ron Meir
- Naama Brenner

## Contact

For questions about the code, please contact ron.teichner@ef.technion.ac.il
