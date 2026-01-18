# Distribution Analysis for FPTD Parametric Modeling

## Overview

This package provides comprehensive tools to analyze and fit parametric distributions to First Passage Time Distributions (FPTDs). The goal is to replace the current 721-dimensional histogram approach with a more efficient 2-4 parameter parametric model.

### Why Parametric Modeling?

**Current Approach:**
- Neural network predicts 721-dimensional histogram (one value per bin)
- High dimensional output requiring many parameters
- Difficulty in interpretation and extrapolation

**Parametric Approach:**
- Neural network predicts 2-4 distribution parameters
- Dramatically reduced model complexity
- Interpretable parameters with physical meaning
- Better generalization to unseen parameter combinations

## Quick Start

### Installation

Ensure all dependencies are installed:
```bash
pip install -r requirements.txt
```

This will install:
- `scikit-learn` for Gaussian Mixture Models
- `tqdm` for progress bars
- Standard scientific stack (numpy, scipy, pandas, matplotlib)

### Running the Analysis

**Analyze sizer mechanism (100 samples):**
```bash
python analyze_distributions.py --mechanism sizer --n_samples 100
```

**Analyze adder mechanism (100 samples):**
```bash
python analyze_distributions.py --mechanism adder --n_samples 100
```

**Analyze both mechanisms:**
```bash
python analyze_distributions.py --mechanism both --n_samples 100
```

**Quick test with fewer samples:**
```bash
python analyze_distributions.py --mechanism sizer --n_samples 5
```

### Expected Runtime

- **5 samples**: ~30 seconds
- **100 samples**: 10-30 minutes (depending on hardware)
- **All 16,384 samples**: Several hours (not recommended for initial exploration)

### Note on First Run

On the first run, if the cached training data doesn't exist, the script will generate it. This involves:
1. Simulating 100,000 cell division trajectories per sample
2. Solving stochastic differential equations (SDEs)
3. Computing first passage times

**For sizer mechanism:** ~2-4 hours to generate 16,384 training samples
**For adder mechanism:** ~2-4 hours to generate 16,384 training samples

After generation, data is cached in `{mechanism}_trainData.pt` files for fast future access.

## Understanding the Results

### Output Structure

```
distribution_analysis_results/
├── sizer/
│   ├── sample_plots/
│   │   ├── sample_0_fit.png       # PDF and CDF plots for first 10 samples
│   │   ├── sample_1_fit.png
│   │   └── ...
│   ├── aggregate_ranking.csv       # Summary table (Excel-compatible)
│   ├── detailed_results.pkl        # Raw results for further analysis
│   └── summary_report.txt          # Human-readable comprehensive report
└── adder/
    └── (same structure)
```

### Distributions Tested

The analysis fits 6 candidate distributions:

| Distribution | Parameters | Theoretical Motivation |
|-------------|------------|------------------------|
| **Inverse Gaussian (invgauss)** | 2: μ (mean), λ (scale) | **Theoretically motivated for first passage times** |
| Gamma | 2: α (shape), β (scale) | General skewed distribution |
| Log-Normal | 2: σ (shape), s (scale) | Common for positive-valued data |
| Weibull | 2: k (shape), λ (scale) | Used for time-to-event data |
| Skew-Normal | 3: α (skewness), μ (location), σ (scale) | Flexible asymmetric distribution |
| Gaussian Mixture (2 comp) | 5: means, stds, weights | Multimodal distributions |

### Statistical Metrics

Each distribution is evaluated using multiple criteria:

#### 1. **Akaike Information Criterion (AIC)**
- Formula: `AIC = 2k + 2·NLL`
- Where `k` = number of parameters, `NLL` = negative log-likelihood
- **Lower is better**
- Balances goodness-of-fit with model complexity
- Preferred for model selection

#### 2. **Bayesian Information Criterion (BIC)**
- Formula: `BIC = k·ln(n) + 2·NLL`
- Where `n` = number of data points
- **Lower is better**
- Penalizes complexity more strongly than AIC
- Better for large datasets

#### 3. **Wasserstein-1 Distance (W1)**
- Also called Earth Mover's Distance
- Measures "cost" to transform one distribution into another
- **Lower is better** (0 = perfect match)
- Unit: same as data (minutes for FPTs)
- Intuitive physical interpretation

#### 4. **Kolmogorov-Smirnov Test (KS)**
- Tests whether empirical CDF matches theoretical CDF
- Returns:
  - **KS statistic**: maximum CDF difference (lower is better)
  - **p-value**: probability that distributions match (higher is better)
- Threshold: p > 0.05 means no significant difference

#### 5. **Anderson-Darling Test (AD)**
- Similar to KS but more sensitive in distribution tails
- **Lower is better**
- Important for capturing extreme division times

### Interpreting the Ranking Table

Example output:
```
               distribution  n_params  mean_aic  mean_bic  mean_w1  mean_ks  times_ranked_1st  overall_rank
0               invgauss         2    45231     45250     1.23     0.0234         67              1.2
1                  gamma         2    45389     45408     1.45     0.0267         22              2.1
2                lognorm         2    45567     45586     1.67     0.0289          8              3.3
3            weibull_min         2    45923     45942     1.89     0.0312          3              4.0
4               skewnorm         3    45654     45682     1.78     0.0298          0              4.5
5     gaussian_mixture_2         5    45234     45271      nan       nan           0              5.2
```

**Key Insights:**
- **invgauss** has the best overall rank (1.2)
- Ranked #1 in 67% of samples
- Lowest AIC and W1 distance
- Only 2 parameters (efficient!)

### Sample Plots

Each plot shows:
- **Top panel**: PDF comparison
  - Gray histogram: empirical data
  - Colored lines: fitted distributions
  - Legend shows W1 distance and AIC
  
- **Bottom panel**: CDF comparison
  - Black line: empirical CDF
  - Colored lines: theoretical CDFs
  - Legend shows KS statistic and p-value

## Theoretical Context

### Why Inverse Gaussian Distribution?

The Inverse Gaussian (also called Wald distribution) is **theoretically motivated** for modeling first passage times:

#### Physical Model
Cell growth follows an **Ornstein-Uhlenbeck stochastic differential equation**:

```
du(t) = [μ - u(t)]/τ dt + σ dW(t)
```

Where:
- `u(t)` = threshold (fluctuating)
- `μ` = mean threshold
- `τ` = correlation time
- `σ` = noise magnitude
- `W(t)` = Wiener process (Brownian motion)

#### Division Mechanism
- **Sizer**: Division occurs when cell size `x(t)` crosses threshold `u(t)`
- **Adder**: Division occurs when added size `Δ(t)` crosses threshold `u(t)`

#### First Passage Time Theory
For a **Brownian motion with drift** crossing a threshold:
- The first passage time follows an **Inverse Gaussian distribution**
- This is a classical result from stochastic process theory

**Mathematical Foundation:**
```
If X(t) = x₀ + μt + σW(t) (Brownian motion with drift)
Then T = inf{t : X(t) ≥ a} (first passage time to level a)
Follows: T ~ InverseGaussian(μ=a/μ, λ=a²/σ²)
```

#### Why It Should Fit Well
1. **Growth dynamics** approximate Brownian motion over short timescales
2. **Threshold crossing** is exactly a first passage time problem
3. **Drift** comes from mean growth rate
4. **Diffusion** comes from stochastic fluctuations

### Alternative Distributions

Other distributions may fit well but lack theoretical motivation:

- **Gamma**: Flexible but no direct physical interpretation
- **Log-Normal**: Common for multiplicative processes, not passage times
- **Weibull**: Used for reliability/failure, less relevant here
- **Skew-Normal**: Adds flexibility but 3 parameters vs 2
- **Gaussian Mixture**: Very flexible but 5 parameters (overfitting risk)

## Expected Outcomes

Based on theory, we expect:

1. **Inverse Gaussian to rank highly**
   - Should achieve lowest AIC/BIC across most samples
   - Should rank #1 in majority of samples
   - Good balance: theoretically motivated + only 2 parameters

2. **Gamma as close competitor**
   - Also 2 parameters
   - Flexible shape allows good fits
   - But lacks theoretical justification

3. **Log-Normal may fit reasonably**
   - Also 2 parameters
   - Natural for positive-valued data
   - But theory doesn't predict log-normal for FPTs

4. **Mixture models may overfit**
   - 5 parameters is many for this problem
   - May fit individual samples well
   - But won't generalize as well to unseen parameters

## Results Interpretation Guide

### If Inverse Gaussian Wins
✅ **Perfect outcome!**
- Theory confirmed by data
- Use Inverse Gaussian for neural network output
- Network should predict: `(μ, λ)` parameters
- Loss function: negative log-likelihood of Inverse Gaussian

### If Gamma Wins
✅ **Good outcome!**
- Still only 2 parameters
- Use Gamma for neural network output
- Network should predict: `(α, β)` parameters
- Loss function: negative log-likelihood of Gamma

### If 3+ Parameter Distribution Wins
⚠️ **Acceptable but suboptimal**
- More complex but still better than 721-dimensional histogram
- Consider if improvement over 2-parameter models justifies complexity

### If Results are Inconclusive
🤔 **Need more investigation**
- Try analyzing more samples
- Check for systematic differences between sizer/adder
- May indicate need for mechanism-specific modeling

## Next Steps

After identifying the best distribution:

### 1. Modify Neural Network Architecture

**Current output layer:**
```python
self.fc_out = nn.Linear(hidden_dim, 721)  # Histogram bins
output = F.softmax(self.fc_out(hidden), dim=-1)  # Probability vector
```

**New output layer (example for Inverse Gaussian):**
```python
self.fc_out = nn.Linear(hidden_dim, 2)  # Two parameters: μ, λ
mu = F.softplus(output[:, 0]) + eps  # Ensure positive
lambda_ = F.softplus(output[:, 1]) + eps  # Ensure positive
```

### 2. Implement Distribution-Based Loss

**Current loss (W1 on histograms):**
```python
loss = wasserstein_1d(predicted_hist, target_hist, bin_positions)
```

**New loss (negative log-likelihood):**
```python
def invgauss_nll_loss(params, FPTs):
    mu, lambda_ = params[:, 0], params[:, 1]
    # Inverse Gaussian PDF
    log_pdf = 0.5 * torch.log(lambda_ / (2 * np.pi * FPTs**3))
    log_pdf -= (lambda_ * (FPTs - mu)**2) / (2 * mu**2 * FPTs)
    return -log_pdf.mean()  # Negative log-likelihood
```

### 3. Training Strategy

```python
# Pseudo-code for training loop
for batch_params, batch_FPTs in dataloader:
    # Forward pass
    predicted_dist_params = model(batch_params)
    
    # Compute NLL loss
    loss = invgauss_nll_loss(predicted_dist_params, batch_FPTs)
    
    # Backward pass
    loss.backward()
    optimizer.step()
```

### 4. Validation Metrics

Compare parametric model vs histogram model:
- **W1 distance**: Should be comparable or better
- **Model size**: Dramatic reduction (721 → 2 parameters)
- **Inference speed**: Faster forward pass
- **Interpretability**: Parameters have physical meaning

### 5. Ablation Studies

- Test if best distribution is consistent across parameter ranges
- Verify performance on held-out test set
- Compare computational cost of training
- Measure improvement in downstream tasks (mechanism identification)

## Advanced Usage

### Analyzing Specific Samples

```python
from main_func import FPTDDataset
from distribution_utils import DistributionFitter

# Load data
data = FPTDDataset('sizer', 'train')

# Analyze specific sample
fitter = DistributionFitter()
FPTs = data.FTPs_list[42]  # Sample 42
results = fitter.fit_all_distributions(FPTs)

# Plot
fitter.plot_fit_comparison(FPTs, results, save_path='sample_42.png')

# Get ranking
ranking = fitter.rank_distributions(results)
print(ranking)
```

### Custom Distribution Analysis

```python
# Add your own distribution to distribution_utils.py
from scipy import stats

# In DistributionFitter.__init__():
self.distributions['my_dist'] = {
    'scipy': stats.my_distribution,
    'n_params': 3,
    'param_names': ['param1', 'param2', 'param3'],
    'bounds': None
}
```

### Parameter Value Analysis

```python
import pickle

# Load detailed results
with open('distribution_analysis_results/sizer/detailed_results.pkl', 'rb') as f:
    data = pickle.load(f)

# Extract fitted parameters for best distribution
best_dist = 'invgauss'
params_list = []

for sample in data['all_results']:
    if best_dist in sample['results']:
        params_list.append(sample['results'][best_dist]['params'])

# Analyze parameter distributions
import numpy as np
params_array = np.array(params_list)
print(f"μ range: [{params_array[:, 0].min():.2f}, {params_array[:, 0].max():.2f}]")
print(f"λ range: [{params_array[:, 1].min():.2f}, {params_array[:, 1].max():.2f}]")
```

## Troubleshooting

### "ModuleNotFoundError: No module named 'sklearn'"
```bash
pip install scikit-learn
```

### "File not found: sizer_trainData.pt"
First run generates training data (2-4 hours). Alternatively, download pre-generated data from the project repository.

### "Fitting failed for all distributions"
Check that FPTs contain valid positive values. The script automatically filters out zeros and negative values, but if dataset is completely invalid, fits will fail.

### Very long runtime
Reduce `--n_samples` for initial exploration:
```bash
python analyze_distributions.py --mechanism sizer --n_samples 10
```

### Out of memory errors
If analyzing all 16,384 samples causes memory issues:
1. Process in batches
2. Reduce number of samples
3. Disable plot generation: `--max_plots 0`

## References

### Theoretical Background
1. Chhikara, R. S., & Folks, J. L. (1989). *The Inverse Gaussian Distribution: Theory, Methodology, and Applications*. Marcel Dekker.

2. Seshadri, V. (1999). *The Inverse Gaussian Distribution: Statistical Theory and Applications*. Springer.

3. Feller, W. (1968). *An Introduction to Probability Theory and Its Applications, Vol. 1*. Wiley. (Chapter on first passage times)

### Parametric vs Non-parametric Approaches
4. Akaike, H. (1974). "A new look at the statistical model identification." *IEEE Transactions on Automatic Control*, 19(6), 716-723.

5. Schwarz, G. (1978). "Estimating the dimension of a model." *The Annals of Statistics*, 6(2), 461-464.

### Distribution Fitting
6. Vaillant, C., & Junier, I. (2015). "Algorithms for the computation of the Wasserstein distance." arXiv:1511.05021.

## Contact

For questions or issues:
- Open an issue on GitHub
- Email: ron.teichner@technion.ac.il

## Citation

If you use this distribution analysis framework in your research, please cite:

```bibtex
@article{teichner2025likelihood,
  title={Likelihood-Based Identification of Cell Division Mechanisms},
  author={Teichner, Ron and Meir, Ron and Brenner, Naama},
  year={2025}
}
```
