# Mathematical Framework Documentation

## Overview

This directory contains comprehensive mathematical documentation for the FPTD analysis pipeline.

## Files

### `mathematical_framework.tex`

A complete LaTeX document providing rigorous mathematical explanations for the entire First Passage Time Distribution (FPTD) analysis pipeline.

**Document Structure:**

1. **Introduction and Problem Formulation** (Section 1)
   - Biological context of bacterial cell division
   - Ornstein-Uhlenbeck SDE model for threshold dynamics
   - Sizer and Adder division mechanisms
   - FPTD definition

2. **Current Approach: Histogram-Based Neural Network** (Section 2)
   - 721-bin discretization strategy
   - Neural network architecture
   - Wasserstein-1 distance loss function

3. **Proposed Approach: Parametric Distribution Modeling** (Section 3)
   - Motivation for parametric modeling
   - Dimensionality reduction (721 → 2-5 parameters)

4. **Candidate Parametric Distributions** (Section 4)
   - Gamma distribution (2 parameters)
   - Log-Normal distribution (2 parameters)
   - **Inverse Gaussian distribution (2 parameters)** ⭐ Theoretically motivated
   - Weibull distribution (2 parameters)
   - Skew-Normal distribution (3 parameters)
   - Gaussian Mixture Model (5 parameters)

5. **Maximum Likelihood Estimation** (Section 5)
   - MLE theory and properties
   - Consistency, efficiency, asymptotic normality

6. **Model Selection Criteria** (Section 6)
   - Akaike Information Criterion (AIC)
   - Bayesian Information Criterion (BIC)

7. **Goodness-of-Fit Tests** (Section 7)
   - Kolmogorov-Smirnov test
   - Anderson-Darling test
   - Wasserstein-1 distance

8. **Ranking and Selection Strategy** (Section 8)
   - Multi-criteria ranking methodology
   - Aggregate analysis across samples

9. **Implementation: Neural Network Training** (Section 9)
   - Network architecture with softplus constraints
   - NLL loss function
   - Adam optimization with learning rate scheduling

10. **Expected Results and Theoretical Predictions** (Section 10)
    - Hypothesis: Inverse Gaussian should rank best
    - Parameter interpretability

11. **Summary and Future Directions** (Section 11)
    - Comparison table: Histogram vs. Parametric
    - Implementation roadmap

**Appendices:**

- **Appendix A:** Derivation of OU Process Solution
- **Appendix B:** Fisher Information for Parametric Distributions
- **Appendix C:** Computational Complexity Analysis

**Bibliography:** 9 references including seminal works on:
- Inverse Gaussian distribution (Chhikara & Folks 1989, Seshadri 1999)
- First passage times (Feller 1968)
- Information criteria (Akaike 1974, Schwarz 1978)
- Goodness-of-fit tests (Kolmogorov 1933, Anderson & Darling 1952)

## Compiling the Document

### Requirements

- LaTeX distribution (TeX Live, MiKTeX, or MacTeX)
- Required packages:
  - `amsmath`, `amssymb`, `amsthm`
  - `mathtools`
  - `algorithm`, `algorithmic`
  - `graphicx`
  - `booktabs`
  - `hyperref`
  - `cleveref`
  - `geometry`

### Compilation

```bash
cd docs
pdflatex mathematical_framework.tex
pdflatex mathematical_framework.tex  # Run twice for cross-references
```

Or use your preferred LaTeX editor (TeXShop, TeXstudio, Overleaf, etc.).

### Output

The compilation produces `mathematical_framework.pdf`, a professional academic document suitable for:
- Technical documentation
- Research paper appendix
- Grant proposals
- Student reference material

## Key Theoretical Results

### Theorem: First Passage Time for Brownian Motion with Drift

For Brownian motion with drift X(t) = x₀ + νt + σW(t), the first passage time to level a > x₀ follows an Inverse Gaussian distribution:

```
T ~ IG(μ = (a - x₀)/ν, λ = (a - x₀)²/σ²)
```

**Implication:** Since the OU process can be approximated by Brownian motion with drift over relevant timescales, the Inverse Gaussian distribution has strong theoretical motivation for modeling FPTDs.

## Document Statistics

- **Total pages:** ~40 pages (estimated)
- **Sections:** 11 main sections + 3 appendices
- **Equations:** ~150 numbered equations
- **Theorems/Definitions:** 20+ formal mathematical statements
- **References:** 9 scholarly citations
- **Lines of LaTeX:** 1102

## Use Cases

1. **Understanding the mathematical foundation** of the FPTD analysis pipeline
2. **Theoretical justification** for parametric distribution modeling
3. **Reference for implementing** neural network architectures for FPTD prediction
4. **Comparison of statistical methods** (AIC, BIC, KS, AD, W1)
5. **Educational resource** for students and collaborators

## Connection to Code

The mathematical formulations in this document directly correspond to implementations in:

- `learnFPTD.py` - Histogram-based neural network training
- `distribution_utils.py` - Parametric distribution fitting
- `analyze_distributions.py` - Model comparison and ranking
- `main_func.py` - SDE simulation and FPTD computation

## Future Enhancements

Potential additions to this document:
- Proofs of MLE asymptotic properties
- Detailed derivation of Fisher information for each distribution
- Numerical algorithms for distribution parameter estimation
- Error analysis and uncertainty quantification
- Connection to experimental data

## Contact

For questions about the mathematical framework:
- Review the document carefully
- Check corresponding code implementations
- Consult cited references for deeper theory

## Citation

If you use this mathematical framework in your research, please cite:

```bibtex
@techreport{teichner2025mathematical,
  title={Mathematical Framework for Parametric Modeling of First Passage Time 
         Distributions in Bacterial Cell Division},
  author={Teichner, Ron and Meir, Ron and Brenner, Naama},
  institution={Technion - Israel Institute of Technology},
  year={2025}
}
```
