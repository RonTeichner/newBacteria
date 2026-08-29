# Mechanism-Informed Neural Likelihood Surrogates for Intractable Stochastic Model Selection

This repository accompanies work on **Mechanism-Informed Neural Likelihood Surrogates for Intractable Stochastic Model Selection**, with a specific demonstration on bacterial division control. Using likelihood inference, we show that simple mechanistic models of cell division exhibit limited identifiability — highlighting fundamental challenges in distinguishing between competing hypotheses from data alone.

## Notebooks

- **[BacteriaDataVisualization.ipynb](BacteriaDataVisualization.ipynb)** — Explores and visualizes the bacterial lineage data, including cell size dynamics, division events, and summary statistics that motivate the modelling choices.

- **[surrogate_likelihood_notebook.ipynb](surrogate_likelihood_notebook.ipynb)** — Constructs and trains the neural likelihood surrogate, which approximates the intractable first-passage-time likelihood for both the sizer and adder division mechanisms.

- **[inference_notebook.ipynb](inference_notebook.ipynb)** — Performs likelihood-based inference and model selection, demonstrating the limited identifiability of simple division control models when applied to realistic lineage data.

## Contributors

- Ron Teichner
- Ron Meir
- Naama Brenner

## Contact

For questions about the code, please contact ron.teichner@ef.technion.ac.il
