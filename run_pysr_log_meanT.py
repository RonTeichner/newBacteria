#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar  8 11:09:00 2026

@author: ron.teichner
"""

#!/usr/bin/env python3
"""
Symbolic regression with PySR:
Learn log(mean_T) = g(f, xb_norm, alpha, xb_prev_norm, T_prev)
using operators {+,-,*,/,exp,log,sqrt,abs} and moderate parsimony.

Usage:
  python run_pysr_log_meanT.py --csv fptd_cells_mu_dataset.csv

Notes:
- PySR uses a Julia backend. Ensure Julia is installed and available in PATH.
- Consider running with fewer iterations first, then increasing.
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# PySR
from pysr import PySRRegressor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/fptd_cells_mu_dataset.csv",
                        help="Path to CSV file.")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Fraction for test split.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed.")
    parser.add_argument("--niterations", type=int, default=300,
                        help="Number of PySR iterations (increase for better search).")
    parser.add_argument("--populations", type=int, default=20,
                        help="Number of populations.")
    parser.add_argument("--population_size", type=int, default=1000,
                        help="Population size per population.")
    parser.add_argument("--maxsize", type=int, default=30,
                        help="Max expression size (controls complexity).")
    parser.add_argument("--parsimony", type=float, default=1e-4,
                        help="Complexity penalty (moderate default).")
    parser.add_argument("--outdir", type=str, default="/Users/ron.teichner/Projects/newBacteria/distribution_analysis_results/fptd_net/pysr_out",
                        help="Output directory for equations/logs.")
    args = parser.parse_args()

    # ---------- Load data ----------
    df = pd.read_csv(args.csv)

    required_cols = ["f", "xb_norm", "alpha", "xb_prev_norm", "T_prev", "mean_T"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nFound: {list(df.columns)}")

    feature_names = ["f", "xb_norm", "alpha", "xb_prev_norm", "T_prev"]
    X = df[feature_names].to_numpy(dtype=float)
    y = df["mean_T"].to_numpy(dtype=float)

    # ---------- Target transform: log(mean_T) ----------
    # Ensure positivity for log; add small epsilon if needed
    eps = 1e-12
    if np.any(y <= 0):
        raise ValueError("mean_T contains non-positive values; cannot take log safely.")
    y_log = df["mu_log"].to_numpy(dtype=float)#np.log(y + eps)

    # ---------- Split ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=args.test_size, random_state=args.seed
    )

    # ---------- Standardize inputs ----------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print("\n=== Input feature standardization ===")
    for name, mean, std in zip(feature_names, scaler.mean_, scaler.scale_):
        print(f"  {name}: mean={mean:.6g}, std={std:.6g}")
    print("  (Equation inputs are z-scored: z = (x - mean) / std)\n")

    scaler_params_df = pd.DataFrame({
        "feature": feature_names,
        "mean": scaler.mean_,
        "std": scaler.scale_,
    })

    # ---------- Fit PySR ----------
    os.makedirs(args.outdir, exist_ok=True)
    scaler_params_df.to_csv(os.path.join(args.outdir, "scaler_params.csv"), index=False)

    model = PySRRegressor(
        niterations=args.niterations,
        populations=args.populations,
        population_size=args.population_size,
        maxsize=args.maxsize,
        # Operators requested:
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["exp", "log", "sqrt", "abs"],
        # Moderate constraints to reduce pathological expressions:
        # - Limits how often these ops can appear in one expression.
        constraints={
            "exp": 4,
            "log": 4,
            "sqrt": 4,
            "abs": 6,
        },
        # Optional: limit nesting depth to keep expressions readable.
        maxdepth=10,

        # Moderate parsimony pressure (increase to simplify more, decrease to fit harder).
        parsimony=args.parsimony,

        # Loss in log-space:
        elementwise_loss="loss(x, y) = (x - y)^2",

        # Reproducibility:
        random_state=args.seed,

        # Logging / outputs:
        #equation_file=os.path.join(args.outdir, "equations.csv"),
        temp_equation_file=True,
        progress=True,
        verbosity=1,
    )

    model.fit(X_train_scaled, y_train)

    # ---------- Evaluate in log-space ----------
    pred_log = model.predict(X_test_scaled)

    rmse_log = np.sqrt(mean_squared_error(y_test, pred_log))
    mae_log = mean_absolute_error(y_test, pred_log)
    r2_log = r2_score(y_test, pred_log)
    nrmse_log = rmse_log / np.std(np.array(y_test))

    # ---------- Evaluate back on mean_T scale ----------
    # mean_T_hat = exp(pred_log)
    y_test_T = np.exp(y_test)
    pred_T = np.exp(pred_log)

    rmse_T = np.sqrt(mean_squared_error(y_test_T, pred_T))
    mae_T = mean_absolute_error(y_test_T, pred_T)
    r2_T = r2_score(y_test_T, pred_T)
    nrmse_T = rmse_T / np.std(np.array(y_test_T))

    # ---------- Show best equations ----------
    # Print Pareto front FIRST so PySR output is fully done before our metrics appear
    # PySR stores a Pareto front of equations (accuracy vs complexity).
    print("\n=== Discovered equations (Pareto front) ===")
    try:
        eqs = model.equations_
        # Sort by loss (lower is better)
        eqs_sorted = eqs.sort_values("loss")
        print(eqs_sorted[["complexity", "loss", "equation"]].head(20).to_string(index=False))
        # Save a nicely sorted copy
        eqs_sorted.to_csv(os.path.join(args.outdir, "equations_sorted_by_loss.csv"), index=False)
    except Exception as e:
        print(f"Could not print equations_ nicely: {e}")
        print("Model object:", model)

    # ---------- Print metrics LAST so they are always visible ----------
    print("\n=== Test metrics (log-space) ===")
    print(f"RMSE(log(mean_T)):  {rmse_log:.6f}")
    print(f"MAE (log(mean_T)):  {mae_log:.6f}")
    print(f"R^2 (log(mean_T)):  {r2_log:.6f}")
    print(f"NRMSE(log(mean_T)): {nrmse_log:.6f}  [= sqrt(MSE / var(y_test))]")

    print("\n=== Test metrics (original mean_T scale) ===")
    print(f"RMSE(mean_T):  {rmse_T:.6f}")
    print(f"MAE (mean_T):  {mae_T:.6f}")
    print(f"R^2 (mean_T):  {r2_T:.6f}")
    print(f"NRMSE(mean_T): {nrmse_T:.6f}  [= sqrt(MSE / var(y_test_T))]")

    print(f"\nSaved outputs to: {args.outdir}")
    print("Done.")


if __name__ == "__main__":
    main()