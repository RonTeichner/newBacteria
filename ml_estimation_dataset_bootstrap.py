"""
ml_estimation_dataset_bootstrap.py

Bootstrap wrapper around ml_estimation_dataset.py.

For each bootstrap run (default 20) it:
1. Loads each original dataset via load_observations_and_gt.
2. Randomly selects --crop-fraction of lineages (default 80%) without replacement.
3. Saves the crop as a .pkl file in --outdirName/bootstrap_crops/run_{i:04d}/.
4. Calls ml_estimation_dataset.py as a subprocess on the cropped datasets.
5. Collects the per-run ml_per_dataset_results.csv files and aggregates LL values.
6. Saves a summary CSV and a grouped bar figure.
"""

import argparse
import os
import pickle
import shutil
import subprocess
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# Color map for mechanisms (mirrors ml_estimation_dataset_plotting.py palette)
# ──────────────────────────────────────────────────────────────────────────────
MECH_COLORS = {
    "sizer":                "tab:blue",
    "adder":                "tab:orange",
    "lfc":                  "tab:green",
    "fptd":                 "tab:red",
    "gamma":                "tab:purple",
    "gaussian":             "tab:brown",
    "lognormal":            "tab:pink",
    "lognormal_lasso_C":    "tab:cyan",
    "lognormal_ols_C":      "olive",
    "lognormal_reduced":    "teal",
    "gengamma_ols":         "tab:gray",
    "baseline":             "black",
}

# Ordered list of all supported mechanisms (used for consistent ordering)
ALL_MECHANISMS = [
    "sizer", "adder", "lfc", "fptd", "gamma", "gaussian", "lognormal",
    "lognormal_lasso_C", "lognormal_ols_C", "lognormal_reduced",
    "gengamma_ols", "baseline",
]

# Core mechanisms used for the secondary summary figure
CORE_MECHANISMS = ["sizer", "adder", "lfc", "fptd", "baseline"]

# Core mechanisms without fptd (for a third summary figure)
CORE_NO_FPTD_MECHANISMS = ["sizer", "adder", "lfc", "baseline"]

# Flags that are bootstrap-only and must NOT be forwarded to the subprocess
_BOOTSTRAP_ONLY_FLAGS = {
    "--n-bootstrap", "--crop-fraction", "--bootstrap-seed",
    "--bootstrap-out-csv", "--bootstrap-figure", "--keep-crops",
}

# Flags that are generated per-run and must NOT be forwarded
_PER_RUN_FLAGS = {
    "--out", "--summary", "--ll-stats-json",
    "--out-cell-ll-sizer", "--out-cell-ll-adder", "--out-cell-ll-lfc",
    "--out-cell-ll-dataset", "--out-cell-ll-fptd", "--out-cell-ll-baseline",
    "--precomputed_csv", "--perLineage",
}

# The per-dataset results file produced by ml_estimation_dataset.py
_RESULTS_CSV = "ml_per_dataset_results.csv"


# ──────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bootstrap wrapper for ml_estimation_dataset.py",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=True,
    )

    # ── Bootstrap-specific flags ──────────────────────────────────────────────
    p.add_argument("--n-bootstrap", type=int, default=20,
                   help="Number of bootstrap runs")
    p.add_argument("--crop-fraction", type=float, default=0.8,
                   help="Fraction of lineages to keep per run")
    p.add_argument("--bootstrap-seed", type=int, default=42,
                   help="Master RNG seed for reproducibility")
    p.add_argument("--bootstrap-out-csv", default="bootstrap_ll_summary.csv",
                   help="Filename (inside --outdirName) for the aggregated results CSV")
    p.add_argument("--bootstrap-figure", default="bootstrap_ll_grouped_bar.png",
                   help="Filename (inside --outdirName) for the summary figure")
    p.add_argument("--keep-crops", action="store_true",
                   help="If set, do NOT delete the crop files after the run")

    # ── Forwarded flags (ml_estimation_dataset.py) ───────────────────────────
    p.add_argument("--datasets", nargs="+", required=True,
                   help="Paths to .pt/.pkl/.csv datasets")
    p.add_argument("--names", nargs="+", default=None,
                   help="Display names aligned with --datasets")
    p.add_argument("--ll-percentile", type=float, default=5.0)
    p.add_argument("--mechanisms", nargs="+", default=None,
                   choices=ALL_MECHANISMS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--lbfgs-steps", type=int, default=150)
    p.add_argument("--restarts", type=int, default=10)
    p.add_argument("--presample", type=int, default=300)
    p.add_argument("--presample-topk", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha-cap", type=float, default=50.0)
    p.add_argument("--max-lineages", type=int, default=1000000)
    p.add_argument("--outdirName", default="summary_plots_dataset_level")
    p.add_argument("--batch-size", type=int, default=200000)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--normalize-per-lineage", action="store_true")
    p.add_argument("--fix-mu-sizer", type=float, default=None)
    p.add_argument("--fix-mu-adder", type=float, default=None)

    # CSV / model paths (forwarded verbatim)
    p.add_argument("--csv-sizer", default=None)
    p.add_argument("--csv-adder", default=None)
    p.add_argument("--bounds-dataset", default=None)
    p.add_argument("--model-sizer", default=None)
    p.add_argument("--scaler-sizer", default=None)
    p.add_argument("--model-adder", default=None)
    p.add_argument("--scaler-adder", default=None)
    p.add_argument("--model-fptd", default=None)
    p.add_argument("--scaler-fptd", default=None)
    p.add_argument("--model-gamma", default=None)
    p.add_argument("--scaler-gamma", default=None)
    p.add_argument("--model-gaussian", default=None)
    p.add_argument("--scaler-gaussian", default=None)
    p.add_argument("--model-lognormal", default=None)
    p.add_argument("--scaler-lognormal", default=None)
    p.add_argument("--model-lognormal-reduced", default=None)
    p.add_argument("--scaler-lognormal-reduced", default=None)
    p.add_argument("--lasso-lognormal-json", default=None)
    p.add_argument("--ols-surrogate", default=None)
    p.add_argument("--gengamma-ols-json", default=None)

    return p


def _args_to_forward_list(args: argparse.Namespace) -> list:
    """
    Convert parsed args back to a flat list of CLI tokens, skipping:
      - bootstrap-only flags
      - per-run output flags
      - --datasets / --names / --outdirName (handled separately per run)
      - flags whose value is None / False (store_true defaults)
    """
    skip_dest = {
        # bootstrap-only
        "n_bootstrap", "crop_fraction", "bootstrap_seed",
        "bootstrap_out_csv", "bootstrap_figure", "keep_crops",
        # per-run outputs
        "out", "summary", "ll_stats_json",
        "out_cell_ll_sizer", "out_cell_ll_adder", "out_cell_ll_lfc",
        "out_cell_ll_dataset", "out_cell_ll_fptd", "out_cell_ll_baseline",
        "precomputed_csv", "perLineage",
        # handled per-run
        "datasets", "names", "outdirName",
    }

    flag_map = {
        "ll_percentile": "--ll-percentile",
        "mechanisms": "--mechanisms",
        "device": "--device",
        "steps": "--steps",
        "lr": "--lr",
        "lbfgs_steps": "--lbfgs-steps",
        "restarts": "--restarts",
        "presample": "--presample",
        "presample_topk": "--presample-topk",
        "seed": "--seed",
        "alpha_cap": "--alpha-cap",
        "max_lineages": "--max-lineages",
        "batch_size": "--batch-size",
        "verbose": "--verbose",
        "normalize_per_lineage": "--normalize-per-lineage",
        "fix_mu_sizer": "--fix-mu-sizer",
        "fix_mu_adder": "--fix-mu-adder",
        "csv_sizer": "--csv-sizer",
        "csv_adder": "--csv-adder",
        "bounds_dataset": "--bounds-dataset",
        "model_sizer": "--model-sizer",
        "scaler_sizer": "--scaler-sizer",
        "model_adder": "--model-adder",
        "scaler_adder": "--scaler-adder",
        "model_fptd": "--model-fptd",
        "scaler_fptd": "--scaler-fptd",
        "model_gamma": "--model-gamma",
        "scaler_gamma": "--scaler-gamma",
        "model_gaussian": "--model-gaussian",
        "scaler_gaussian": "--scaler-gaussian",
        "model_lognormal": "--model-lognormal",
        "scaler_lognormal": "--scaler-lognormal",
        "model_lognormal_reduced": "--model-lognormal-reduced",
        "scaler_lognormal_reduced": "--scaler-lognormal-reduced",
        "lasso_lognormal_json": "--lasso-lognormal-json",
        "ols_surrogate": "--ols-surrogate",
        "gengamma_ols_json": "--gengamma-ols-json",
    }

    tokens = []
    for dest, flag in flag_map.items():
        if dest in skip_dest:
            continue
        val = getattr(args, dest, None)
        if val is None or val is False:
            continue
        if val is True:
            tokens.append(flag)
        elif isinstance(val, list):
            tokens.append(flag)
            tokens.extend(str(v) for v in val)
        else:
            tokens.extend([flag, str(val)])
    return tokens


# ──────────────────────────────────────────────────────────────────────────────
# Core bootstrap logic
# ──────────────────────────────────────────────────────────────────────────────

def _load_obs_and_gt(path: str):
    """Thin wrapper so we only import the algorithm module once."""
    # Import lazily to avoid top-level dependency issues
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ml_estimation_dataset_algorithm import load_observations_and_gt  # noqa: PLC0415
    return load_observations_and_gt(path)


def _save_crop(obs_crop: np.ndarray, gt_crop, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump({"observations": obs_crop, "gt_theta_u_list": gt_crop}, fh)


def run_bootstrap(args: argparse.Namespace) -> None:
    n_bootstrap: int = args.n_bootstrap
    crop_fraction: float = args.crop_fraction
    master_seed: int = args.bootstrap_seed
    outdir: str = args.outdirName
    names = args.names if args.names else [os.path.splitext(os.path.basename(d))[0]
                                            for d in args.datasets]

    os.makedirs(outdir, exist_ok=True)

    # ── Early exit: summary CSV already exists ────────────────────────────────
    csv_out = os.path.join(outdir, args.bootstrap_out_csv)
    if os.path.isfile(csv_out):
        print(f"[bootstrap] Summary CSV already exists: {csv_out}")
        print("[bootstrap] Skipping bootstrap runs. Loading existing summary to generate figure(s).")
        summary_df = pd.read_csv(csv_out)
        _print_summary(summary_df)
        fig_out = os.path.join(outdir, args.bootstrap_figure)
        _save_figure(summary_df, names, fig_out)
        print(f"[bootstrap] Summary figure saved to: {fig_out}")
        fig_base, fig_ext = os.path.splitext(args.bootstrap_figure)
        fig_core_out = os.path.join(outdir, f"{fig_base}_core{fig_ext}")
        _save_figure(summary_df, names, fig_core_out, mechanism_filter=CORE_MECHANISMS)
        print(f"[bootstrap] Core-mechanisms figure saved to: {fig_core_out}")
        fig_core_no_fptd_out = os.path.join(outdir, f"{fig_base}_core_no_fptd{fig_ext}")
        _save_figure(summary_df, names, fig_core_no_fptd_out, mechanism_filter=CORE_NO_FPTD_MECHANISMS)
        print(f"[bootstrap] Core-no-fptd figure saved to: {fig_core_no_fptd_out}")
        return

    # ── 1. Load all original datasets ────────────────────────────────────────
    print("[bootstrap] Loading original datasets …")
    datasets_obs = []
    datasets_gt = []
    for path in args.datasets:
        obs, gt, _lineage_ids = _load_obs_and_gt(path)  # lineage_ids not needed here
        datasets_obs.append(obs)
        datasets_gt.append(gt)
        print(f"  {path}: {obs.shape[0]} lineages")

    # ── 2. Run bootstrap loop ─────────────────────────────────────────────────
    rng = np.random.default_rng(master_seed)

    ml_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "ml_estimation_dataset.py")

    forwarded_flags = _args_to_forward_list(args)

    run_results: list[pd.DataFrame | None] = []

    for i in range(n_bootstrap):
        print(f"[bootstrap] Run {i + 1}/{n_bootstrap} …")

        crop_dir = os.path.join(outdir, "bootstrap_crops", f"run_{i:04d}")
        run_outdir = os.path.join(outdir, "bootstrap_runs", f"run_{i:04d}")
        os.makedirs(crop_dir, exist_ok=True)
        os.makedirs(run_outdir, exist_ok=True)

        # Save cropped datasets
        crop_paths = []
        crop_names = []
        for j, (obs, gt, name) in enumerate(zip(datasets_obs, datasets_gt, names)):
            n_lineages = obs.shape[0]
            n_crop = max(1, int(np.floor(n_lineages * crop_fraction)))
            if n_crop == n_lineages and crop_fraction < 1.0:
                warnings.warn(
                    f"[bootstrap] Dataset '{name}' has only {n_lineages} lineage(s); "
                    f"cannot subsample to {crop_fraction:.0%} — using all lineages."
                )
            idx = rng.choice(n_lineages, size=n_crop, replace=False)
            idx.sort()

            obs_crop = obs[idx]
            gt_crop = [gt[k] for k in idx] if gt is not None else None

            crop_path = os.path.join(crop_dir, f"ds_{j:04d}_{name}.pkl")
            _save_crop(obs_crop, gt_crop, crop_path)
            crop_paths.append(crop_path)
            crop_names.append(name)

        # Build subprocess command
        cmd = [
            sys.executable, ml_script,
            "--datasets", *crop_paths,
            "--names", *crop_names,
            "--outdirName", run_outdir,
        ] + forwarded_flags

        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            warnings.warn(f"[bootstrap] Run {i + 1} failed with exit code "
                          f"{exc.returncode}. Skipping.")
            run_results.append(None)
            continue

        # Read per-run results CSV
        csv_path = os.path.join(run_outdir, _RESULTS_CSV)
        if not os.path.isfile(csv_path):
            warnings.warn(f"[bootstrap] Results CSV not found for run {i + 1}: "
                          f"{csv_path}. Skipping.")
            run_results.append(None)
            continue

        run_results.append(pd.read_csv(csv_path))

    # ── 3. Cleanup crop files ─────────────────────────────────────────────────
    if not args.keep_crops:
        crops_root = os.path.join(outdir, "bootstrap_crops")
        if os.path.isdir(crops_root):
            shutil.rmtree(crops_root)
            print(f"[bootstrap] Removed crop directory: {crops_root}")

    # ── 4. Aggregate results ──────────────────────────────────────────────────
    summary_df = _aggregate_results(run_results, names, n_bootstrap)

    # Save summary CSV
    csv_out = os.path.join(outdir, args.bootstrap_out_csv)
    summary_df.to_csv(csv_out, index=False)
    print(f"[bootstrap] Summary CSV saved to: {csv_out}")

    # ── 5. Print summary table ────────────────────────────────────────────────
    _print_summary(summary_df)

    # ── 6. Save figure ────────────────────────────────────────────────────────
    fig_out = os.path.join(outdir, args.bootstrap_figure)
    _save_figure(summary_df, names, fig_out)
    print(f"[bootstrap] Summary figure saved to: {fig_out}")
    fig_base, fig_ext = os.path.splitext(args.bootstrap_figure)
    fig_core_out = os.path.join(outdir, f"{fig_base}_core{fig_ext}")
    _save_figure(summary_df, names, fig_core_out, mechanism_filter=CORE_MECHANISMS)
    print(f"[bootstrap] Core-mechanisms figure saved to: {fig_core_out}")
    fig_core_no_fptd_out = os.path.join(outdir, f"{fig_base}_core_no_fptd{fig_ext}")
    _save_figure(summary_df, names, fig_core_no_fptd_out, mechanism_filter=CORE_NO_FPTD_MECHANISMS)
    print(f"[bootstrap] Core-no-fptd figure saved to: {fig_core_no_fptd_out}")


def _aggregate_results(
    run_results: list,
    names: list[str],
    n_bootstrap: int,
) -> pd.DataFrame:
    """
    Collect ll_* columns from each run's results CSV and build a summary
    DataFrame with one row per (dataset, mechanism).
    """
    ll_prefix = "ll_"

    # Determine which mechanisms appear (preserve ALL_MECHANISMS order)
    present_mechs = []
    for mech in ALL_MECHANISMS:
        col = ll_prefix + mech
        for df in run_results:
            if df is not None and col in df.columns:
                finite_vals = df[col].replace([np.inf, -np.inf], np.nan).dropna()
                if len(finite_vals) > 0:
                    if mech not in present_mechs:
                        present_mechs.append(mech)
                    break

    rows = []
    for ds_name in names:
        for mech in present_mechs:
            col = ll_prefix + mech
            run_values = []
            for df in run_results:
                if df is None:
                    run_values.append(np.nan)
                    continue
                # Find row for this dataset name
                subset = df[df["dataset"] == ds_name] if "dataset" in df.columns else df
                if len(subset) == 0 or col not in subset.columns:
                    run_values.append(np.nan)
                    continue
                val = subset[col].values[0]
                run_values.append(float(val) if np.isfinite(float(val)) else np.nan)

            run_arr = np.array(run_values, dtype=float)
            finite_mask = np.isfinite(run_arr)
            n_finite = int(finite_mask.sum())
            mean_ll = float(np.nanmean(run_arr)) if n_finite > 0 else np.nan
            if n_finite >= 2:
                std_ll = float(np.nanstd(run_arr, ddof=1))
            elif n_finite == 1:
                std_ll = 0.0
            else:
                std_ll = np.nan

            row = {"dataset": ds_name, "mechanism": mech}
            for run_i, v in enumerate(run_values):
                row[f"run_{run_i}"] = v
            row["mean_ll"] = mean_ll
            row["std_ll"] = std_ll
            row["n_finite"] = n_finite
            rows.append(row)

    return pd.DataFrame(rows)


def _print_summary(summary_df: pd.DataFrame) -> None:
    print("\n[bootstrap] ── Summary (mean ± std) ──────────────────────────────")
    for ds_name in summary_df["dataset"].unique():
        print(f"  Dataset: {ds_name}")
        sub = summary_df[summary_df["dataset"] == ds_name]
        for _, row in sub.iterrows():
            if row["n_finite"] == 0:
                continue
            print(f"    {row['mechanism']:30s}  {row['mean_ll']:+.4f} ± {row['std_ll']:.4f}"
                  f"  (n={int(row['n_finite'])})")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Figure generation
# ──────────────────────────────────────────────────────────────────────────────

def _save_figure(summary_df: pd.DataFrame, names: list[str], out_path: str,
                 mechanism_filter: list[str] | None = None) -> None:
    datasets = [n for n in names if n in summary_df["dataset"].values]
    mechanisms = list(summary_df["mechanism"].unique())
    # Preserve ALL_MECHANISMS order where possible
    mechanisms = [m for m in ALL_MECHANISMS if m in mechanisms] + \
                 [m for m in mechanisms if m not in ALL_MECHANISMS]
    if mechanism_filter is not None:
        mechanisms = [m for m in mechanisms if m in mechanism_filter]

    n_datasets = len(datasets)
    n_mechs = len(mechanisms)

    fig_width = max(8, 2 * n_datasets + 1)
    fig, ax = plt.subplots(figsize=(fig_width, 6))

    # Assign colors; fall back to tab10 for unknown mechanisms
    tab10 = plt.get_cmap("tab10").colors  # type: ignore[attr-defined]
    _extra_idx = 0

    def get_color(mech: str) -> str:
        nonlocal _extra_idx
        if mech in MECH_COLORS:
            return MECH_COLORS[mech]
        color = tab10[_extra_idx % len(tab10)]
        _extra_idx += 1
        return color

    x = np.arange(n_datasets)
    bar_width = 0.8 / max(n_mechs, 1)

    handles = []
    labels_used = []

    for k, mech in enumerate(mechanisms):
        col_offset = (k - n_mechs / 2.0 + 0.5) * bar_width
        color = get_color(mech)

        means = []
        stds = []
        positions = []

        for j, ds_name in enumerate(datasets):
            sub = summary_df[
                (summary_df["dataset"] == ds_name) &
                (summary_df["mechanism"] == mech)
            ]
            if len(sub) == 0 or sub["n_finite"].values[0] == 0:
                continue
            means.append(float(sub["mean_ll"].values[0]))
            stds.append(float(sub["std_ll"].values[0]))
            positions.append(x[j] + col_offset)

        if not means:
            continue

        _DISPLAY_NAMES = {"fptd": "data-driven"}
        bar = ax.bar(
            positions, means,
            width=bar_width * 0.9,
            color=color,
            yerr=stds,
            capsize=4,
            error_kw={"elinewidth": 1.5},
            label=_DISPLAY_NAMES.get(mech, mech),
            alpha=0.85,
        )
        handles.append(bar)
        labels_used.append(_DISPLAY_NAMES.get(mech, mech))

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right", fontsize=22)
    ax.set_xlabel("Dataset", fontsize=22)
    ax.set_ylabel("Mean log-likelihood (±1 std)", fontsize=22)
    ax.set_title("Bootstrap LL summary", fontsize=22)
    ax.tick_params(axis="y", labelsize=22)
    if labels_used:
        ax.legend(handles, labels_used, loc="upper left", fontsize=16)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_bootstrap(args)


if __name__ == "__main__":
    main()
