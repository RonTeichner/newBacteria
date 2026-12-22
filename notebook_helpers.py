"""
notebook_helpers.py
-------------------
Thin wrappers that let Jupyter cells call CLI entry-points directly
(in-process) without spawning a subprocess.  Each helper:
  1. Saves the current sys.argv.
  2. Injects the desired argument list so argparse sees it.
  3. Calls the target main() function.
  4. Restores sys.argv even if an exception is raised.
"""

import io
import os
import re
import sys
import html
import pickle
import shutil
import warnings
from contextlib import contextmanager, redirect_stdout, redirect_stderr

import numpy as np
import pandas as pd


@contextmanager
def _argv(arg_list: list[str]):
    """Context manager that temporarily replaces sys.argv."""
    original = sys.argv
    sys.argv = arg_list
    try:
        yield
    finally:
        sys.argv = original


def _show_collapsible(text: str, summary: str, max_height_px: int = 400) -> None:
    """Render captured text inside a collapsible <details> block in Jupyter."""
    from IPython.display import display, HTML
    escaped = html.escape(text)
    display(HTML(
        f'<details style="border:1px solid #ccc; border-radius:4px; padding:4px 8px;">'
        f'<summary style="cursor:pointer; font-weight:bold;">{summary}</summary>'
        f'<pre style="max-height:{max_height_px}px; overflow:auto; '
        f'background:#f8f8f8; padding:8px; margin:4px 0; font-size:12px;">'
        f'{escaped}</pre>'
        f'</details>'
    ))


# Patterns whose matching lines are echoed to the real notebook output
# even when the rest of stdout/stderr is captured into the collapsible log.
_PROGRESS_PATTERNS = [
    re.compile(r"=== Dataset:"),      # per-dataset header
    re.compile(r"\[sizer\] Stage 1"), # grid-search start (sizer)
    re.compile(r"\[adder\] Stage 1"), # grid-search start (adder)
    re.compile(r"\[lfc\]"),           # LFC fit
    re.compile(r"Dataset prediction"),# per-dataset result line
]


class _ProgressBuffer(io.StringIO):
    """
    StringIO that also echoes selected lines to sys.__stdout__ (the real
    terminal / Jupyter output) so the user can track progress in real time,
    even while the bulk of the output is captured for the collapsible log.
    """

    def __init__(self, total: int):
        super().__init__()
        self._total = total
        self._ds_index = 0
        self._real_out = sys.__stdout__

    def write(self, s: str) -> int:
        n = super().write(s)
        if any(pat.search(s) for pat in _PROGRESS_PATTERNS):
            # Strip trailing newline so we don't double-space in Jupyter
            line = s.rstrip("\n")
            if "=== Dataset:" in line:
                self._ds_index += 1
                line = f"  [{self._ds_index}/{self._total}] {line.strip()}"
            try:
                self._real_out.write(line + "\n")
                self._real_out.flush()
            except Exception:
                pass
        return n

    def flush(self):
        super().flush()
        try:
            self._real_out.flush()
        except Exception:
            pass


def run_ml_estimation_dataset(
    datasets: list[str],
    names: list[str],
    out: str,
    summary: str,
    outdir_name: str,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    model_fptd: str,
    scaler_fptd: str,
    mechanisms: list[str] | None = None,
    ll_percentile: float = 15.0,
    precomputed_csv: str | None = None,
    device: str = "cpu",
    seed: int = 0,
    restarts: int = 10,
    steps: int = 600,
    lr: float = 5e-3,
    lbfgs_steps: int = 150,
    presample: int = 300,
    presample_topk: int = 10,
    batch_size: int = 200_000,
    alpha_cap: float = 50.0,
    verbose: bool = False,
    skip_heavy_plots: bool = True,
    collapse_output: bool = True,
    collapse_label: str = "Run log (click to expand)",
    collapse_max_height_px: int = 400,
    fptd_cell_split: str | None = None,
) -> None:
    """
    Call ml_estimation_dataset.main() in-process with the given arguments.

    Parameters mirror the CLI flags of ml_estimation_dataset.py.
    Only the arguments relevant to the notebook runs are exposed; all
    others retain their script defaults.

    precomputed_csv : str or None
        Path to a previously saved results CSV.  When provided, the script
        reads MLE parameters from that file instead of re-running the
        optimisation (``--precomputed_csv`` flag).
    skip_heavy_plots : bool
        When True (default), passes --skip-heavy-plots to the script,
        skipping expensive per-dataset/per-lineage figure generation
        (per-dataset overviews, LL-distribution plots, LL-contour plots,
        per-lineage overlays).  The POOLED figures that matter for the
        notebook are still produced.
    collapse_output : bool
        When True (default), stdout and stderr are captured and displayed
        inside a collapsible <details> dropdown rather than flooding the cell.
        Selected progress lines (current dataset, grid-search stage, result)
        are always echoed to the real notebook output regardless of this flag.
    collapse_label : str
        Summary text shown on the collapsed dropdown.
    collapse_max_height_px : int
        Maximum height of the expanded log area in pixels (scroll beyond).
    """
    import ml_estimation_dataset  # imported here so module-level code
                                   # (e.g. ALL_MECHANISMS) is already loaded

    if mechanisms is None:
        mechanisms = ["sizer", "adder", "lfc", "fptd", "baseline"]

    argv = [
        "ml_estimation_dataset.py",
        "--datasets",       *datasets,
        "--names",          *names,
        "--out",            out,
        "--summary",        summary,
        "--outdirName",     outdir_name,
        "--model-sizer",    model_sizer,
        "--scaler-sizer",   scaler_sizer,
        "--model-adder",    model_adder,
        "--scaler-adder",   scaler_adder,
        "--model-fptd",     model_fptd,
        "--scaler-fptd",    scaler_fptd,
        "--mechanisms",     *mechanisms,
        "--ll-percentile",  str(ll_percentile),
        "--device",         device,
        "--seed",           str(seed),
        "--restarts",       str(restarts),
        "--steps",          str(steps),
        "--lr",             str(lr),
        "--lbfgs-steps",    str(lbfgs_steps),
        "--presample",      str(presample),
        "--presample-topk", str(presample_topk),
        "--batch-size",     str(batch_size),
        "--alpha-cap",      str(alpha_cap),
    ]
    if precomputed_csv is not None:
        argv.extend(["--precomputed_csv", precomputed_csv])
    if fptd_cell_split is not None:
        argv.extend(["--fptd-cell-split", fptd_cell_split])
    if verbose:
        argv.append("--verbose")
    if skip_heavy_plots:
        argv.append("--skip-heavy-plots")

    if collapse_output:
        buf = _ProgressBuffer(total=len(datasets))
        with _argv(argv), redirect_stdout(buf), redirect_stderr(buf):
            ml_estimation_dataset.main()
        _show_collapsible(buf.getvalue(), collapse_label, collapse_max_height_px)
    else:
        with _argv(argv):
            ml_estimation_dataset.main()


# ── Bootstrap progress patterns (augment base set with run-level markers) ──
_BOOTSTRAP_PROGRESS_PATTERNS = _PROGRESS_PATTERNS + [
    re.compile(r"\[bootstrap\]"),
]


class _BootstrapProgressBuffer(_ProgressBuffer):
    """Like _ProgressBuffer but also echoes [bootstrap] lines."""

    def write(self, s: str) -> int:
        n = io.StringIO.write(self, s)
        if any(pat.search(s) for pat in _BOOTSTRAP_PROGRESS_PATTERNS):
            line = s.rstrip("\n")
            if "=== Dataset:" in line:
                self._ds_index += 1
                line = f"  [{self._ds_index}/{self._total}] {line.strip()}"
            try:
                self._real_out.write(line + "\n")
                self._real_out.flush()
            except Exception:
                pass
        return n


def run_ml_estimation_bootstrap(
    datasets: list[str],
    names: list[str],
    outdir_name: str,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    model_fptd: str,
    scaler_fptd: str,
    mechanisms: list[str] | None = None,
    ll_percentile: float = 15.0,
    n_bootstrap: int = 20,
    crop_fraction: float = 0.8,
    bootstrap_seed: int = 42,
    bootstrap_out_csv: str = "bootstrap_ll_summary.csv",
    bootstrap_figure: str = "bootstrap_ll_grouped_bar.png",
    keep_crops: bool = False,
    device: str = "cpu",
    seed: int = 0,
    restarts: int = 10,
    steps: int = 600,
    lr: float = 5e-3,
    lbfgs_steps: int = 150,
    presample: int = 300,
    presample_topk: int = 10,
    batch_size: int = 200_000,
    alpha_cap: float = 50.0,
    verbose: bool = False,
    skip_heavy_plots: bool = True,
    collapse_output: bool = True,
    collapse_max_height_px: int = 400,
    fptd_cell_split: str | None = None,
) -> None:
    """
    In-process bootstrap wrapper around ml_estimation_dataset.main().

    Replicates the behaviour of ml_estimation_dataset_bootstrap.py but calls
    ml_estimation_dataset.main() directly (no subprocess) so that stdout/stderr
    can be captured and displayed as collapsible per-run logs in the notebook.

    Parameters
    ----------
    datasets, names
        Paths and display names for the real datasets (one entry per dataset).
    outdir_name
        Root output directory; bootstrap_crops/ and bootstrap_runs/ are created
        inside it, along with the final summary CSV and figures.
    model_*/scaler_*
        Paths to the trained surrogate models and scalers.
    n_bootstrap
        Number of bootstrap resampling runs (default 20).
    crop_fraction
        Fraction of lineages to keep per dataset per run (default 0.8 = 80 %).
    bootstrap_seed
        Master RNG seed for reproducibility (default 42).
    bootstrap_out_csv
        Filename (inside outdir_name) for the aggregated results CSV.
    bootstrap_figure
        Filename (inside outdir_name) for the summary bar figure.
    keep_crops
        When True, the per-run crop .pkl files are NOT deleted after the run.
    skip_heavy_plots
        When True (default), passes --skip-heavy-plots to each inner run,
        skipping expensive per-dataset figure generation.
    collapse_output
        When True (default), per-run stdout/stderr is shown in a collapsible
        dropdown; selected progress lines are always echoed live.
    """
    import ml_estimation_dataset
    import ml_estimation_dataset_bootstrap as bs
    from ml_estimation_dataset_algorithm import load_observations_and_gt

    if mechanisms is None:
        mechanisms = ["sizer", "adder", "lfc", "fptd", "baseline"]

    os.makedirs(outdir_name, exist_ok=True)

    # ── Early exit: summary CSV already exists ────────────────────────────
    csv_out = os.path.join(outdir_name, bootstrap_out_csv)
    if os.path.isfile(csv_out):
        print(f"[bootstrap] Summary CSV already exists: {csv_out}")
        print("[bootstrap] Skipping runs — loading existing summary to regenerate figures.")
        summary_df = pd.read_csv(csv_out)
        bs._print_summary(summary_df)
        fig_base, fig_ext = os.path.splitext(bootstrap_figure)
        for suffix, filt in [
            ("",             None),
            ("_core",        bs.CORE_MECHANISMS),
            ("_core_no_fptd", bs.CORE_NO_FPTD_MECHANISMS),
        ]:
            fig_out = os.path.join(outdir_name, f"{fig_base}{suffix}{fig_ext}")
            bs._save_figure(summary_df, names, fig_out, mechanism_filter=filt)
            print(f"[bootstrap] Figure saved: {fig_out}")
        return

    # ── Load all original datasets once ───────────────────────────────────
    print("[bootstrap] Loading original datasets …")
    datasets_obs, datasets_gt = [], []
    for path in datasets:
        obs, gt, _ = load_observations_and_gt(path)
        datasets_obs.append(obs)
        datasets_gt.append(gt)
        print(f"  {os.path.basename(path)}: {obs.shape[0]} lineages")

    rng = np.random.default_rng(bootstrap_seed)
    run_results: list[pd.DataFrame | None] = []

    # Shared argv suffix forwarded to every inner ml_estimation_dataset call
    base_argv = [
        "--model-sizer",    model_sizer,
        "--scaler-sizer",   scaler_sizer,
        "--model-adder",    model_adder,
        "--scaler-adder",   scaler_adder,
        "--model-fptd",     model_fptd,
        "--scaler-fptd",    scaler_fptd,
        "--mechanisms",     *mechanisms,
        "--ll-percentile",  str(ll_percentile),
        "--device",         device,
        "--seed",           str(seed),
        "--restarts",       str(restarts),
        "--steps",          str(steps),
        "--lr",             str(lr),
        "--lbfgs-steps",    str(lbfgs_steps),
        "--presample",      str(presample),
        "--presample-topk", str(presample_topk),
        "--batch-size",     str(batch_size),
        "--alpha-cap",      str(alpha_cap),
    ]
    if verbose:
        base_argv.append("--verbose")
    if skip_heavy_plots:
        base_argv.append("--skip-heavy-plots")
    # The split is keyed by (dataset name found in the file path, lineage position in
    # the file). Each crop is a new file holding a subset of lineages, so the split is
    # remapped per run: rows of dropped lineages are removed, kept lineages are
    # renumbered to their position in the crop, and the dataset key becomes the crop
    # file name. Without this the val cells would not match (FPTD scored on all cells,
    # training cells included) or would point at the wrong lineages.
    split_df = pd.read_csv(fptd_cell_split) if fptd_cell_split is not None else None

    # ── Bootstrap loop ────────────────────────────────────────────────────
    for i in range(n_bootstrap):
        print(f"\n[bootstrap] ── Run {i+1}/{n_bootstrap} " + "─" * 40)

        crop_dir   = os.path.join(outdir_name, "bootstrap_crops", f"run_{i:04d}")
        run_outdir = os.path.join(outdir_name, "bootstrap_runs",  f"run_{i:04d}")
        os.makedirs(crop_dir,   exist_ok=True)
        os.makedirs(run_outdir, exist_ok=True)

        # Create per-run lineage crops
        crop_paths = []
        crop_splits = []
        for j, (obs, gt, name) in enumerate(zip(datasets_obs, datasets_gt, names)):
            n_lin  = obs.shape[0]
            n_crop = max(1, int(np.floor(n_lin * crop_fraction)))
            if n_crop == n_lin and crop_fraction < 1.0:
                warnings.warn(
                    f"[bootstrap] Dataset '{name}' has only {n_lin} lineage(s); "
                    f"cannot subsample to {crop_fraction:.0%} — using all."
                )
            idx = rng.choice(n_lin, size=n_crop, replace=False)
            idx.sort()
            obs_crop = obs[idx]
            gt_crop  = [gt[k] for k in idx] if gt is not None else None
            crop_path = os.path.join(crop_dir, f"ds_{j:04d}_{name}.pkl")
            with open(crop_path, "wb") as fh:
                pickle.dump({"observations": obs_crop, "gt_theta_u_list": gt_crop}, fh)
            crop_paths.append(crop_path)
            if split_df is not None:
                keys = [k for k in split_df["dataset"].astype(str).unique() if k in datasets[j]]
                if keys:
                    new_pos = {int(old): new for new, old in enumerate(idx)}
                    rows = split_df[(split_df["dataset"].astype(str) == keys[0])
                                    & split_df["lineage_idx"].isin(new_pos)].copy()
                    rows["lineage_idx"] = rows["lineage_idx"].map(new_pos)
                    rows["dataset"] = os.path.splitext(os.path.basename(crop_path))[0]
                    crop_splits.append(rows)

        # Build argv for this run and call ml_estimation_dataset in-process
        argv = [
            "ml_estimation_dataset.py",
            "--datasets",   *crop_paths,
            "--names",      *names,
            "--out",        bs._RESULTS_CSV,
            "--outdirName", run_outdir,
        ] + base_argv
        if crop_splits:
            run_split = os.path.join(crop_dir, "fptd_cell_split.csv")
            pd.concat(crop_splits, ignore_index=True).to_csv(run_split, index=False)
            argv.extend(["--fptd-cell-split", run_split])

        try:
            if collapse_output:
                buf = _BootstrapProgressBuffer(total=len(datasets))
                with _argv(argv), redirect_stdout(buf), redirect_stderr(buf):
                    ml_estimation_dataset.main()
                _show_collapsible(
                    buf.getvalue(),
                    f"Run {i+1}/{n_bootstrap} log (click to expand)",
                    collapse_max_height_px,
                )
            else:
                with _argv(argv):
                    ml_estimation_dataset.main()
        except Exception as exc:
            warnings.warn(f"[bootstrap] Run {i+1} failed: {exc}. Skipping.")
            run_results.append(None)
            continue

        # Read per-run results CSV
        csv_path = os.path.join(run_outdir, bs._RESULTS_CSV)
        if not os.path.isfile(csv_path):
            warnings.warn(f"[bootstrap] Results CSV missing for run {i+1}: {csv_path}. Skipping.")
            run_results.append(None)
            continue
        run_results.append(pd.read_csv(csv_path))

    # ── Cleanup crop files ────────────────────────────────────────────────
    if not keep_crops:
        crops_root = os.path.join(outdir_name, "bootstrap_crops")
        if os.path.isdir(crops_root):
            shutil.rmtree(crops_root)
            print(f"\n[bootstrap] Removed crop directory: {crops_root}")

    # ── Aggregate, save CSV, print, and save figures ──────────────────────
    summary_df = bs._aggregate_results(run_results, names, n_bootstrap)
    summary_df.to_csv(csv_out, index=False)
    print(f"[bootstrap] Summary CSV saved: {csv_out}")

    bs._print_summary(summary_df)

    fig_base, fig_ext = os.path.splitext(bootstrap_figure)
    for suffix, filt in [
        ("",              None),
        ("_core",         bs.CORE_MECHANISMS),
        ("_core_no_fptd", bs.CORE_NO_FPTD_MECHANISMS),
    ]:
        fig_out = os.path.join(outdir_name, f"{fig_base}{suffix}{fig_ext}")
        bs._save_figure(summary_df, names, fig_out, mechanism_filter=filt)
        print(f"[bootstrap] Figure saved: {fig_out}")


def regenerate_bootstrap_overlay_figures(
    outdir_name: str,
    datasets: list[str],
    names: list[str],
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    model_fptd: str | None = None,
    scaler_fptd: str | None = None,
    device: str = "cpu",
    alpha_cap: float = 50.0,
) -> None:
    """
    Regenerate per_cell_ll_pdf_cdf_overlay_core4_POOLED.png for every
    existing bootstrap run directory without re-running inference.

    Scans <outdir_name>/bootstrap_runs/run_XXXX/ directories, finds the
    saved results CSV, and calls plot_per_cell_ll_overlay_dataset_level
    directly to redraw the figure with current plotting code.

    Parameters
    ----------
    outdir_name
        Root bootstrap output directory (same value passed to
        run_ml_estimation_bootstrap).
    datasets, names
        Original dataset paths and display names (same as passed to
        run_ml_estimation_bootstrap).
    model_*/scaler_*
        Paths to the trained surrogate models and scalers.
    """
    import glob, importlib
    import ml_estimation_dataset_bootstrap as bs
    import ml_estimation_dataset_plotting as _plt_mod
    importlib.reload(_plt_mod)
    plot_per_cell_ll_overlay_dataset_level = _plt_mod.plot_per_cell_ll_overlay_dataset_level

    runs_root = os.path.join(outdir_name, "bootstrap_runs")
    if not os.path.isdir(runs_root):
        print(f"[regen] No bootstrap_runs directory found at: {runs_root}")
        return

    run_dirs = sorted(glob.glob(os.path.join(runs_root, "run_*")))
    if not run_dirs:
        print(f"[regen] No run directories found in: {runs_root}")
        return

    print(f"[regen] Found {len(run_dirs)} run(s) — regenerating overlay figures …\n")

    for run_dir in run_dirs:
        csv_path = os.path.join(run_dir, bs._RESULTS_CSV)
        if not os.path.isfile(csv_path):
            print(f"  [skip] No results CSV in {run_dir}")
            continue

        # Locate the crop dataset files saved during the bootstrap run.
        # Fall back to the original datasets if crops are absent (already cleaned up).
        run_idx  = os.path.basename(run_dir)   # e.g. "run_0000"
        crop_dir = os.path.join(outdir_name, "bootstrap_crops", run_idx)
        if os.path.isdir(crop_dir):
            import glob as _glob
            crop_files = sorted(_glob.glob(os.path.join(crop_dir, "*.pkl")))
            ds_paths = crop_files if crop_files else datasets
        else:
            ds_paths = datasets

        try:
            plot_per_cell_ll_overlay_dataset_level(
                results_csv_path = csv_path,
                datasets         = ds_paths,
                names            = names,
                model_sizer      = model_sizer,
                scaler_sizer     = scaler_sizer,
                model_adder      = model_adder,
                scaler_adder     = scaler_adder,
                model_fptd       = model_fptd,
                scaler_fptd      = scaler_fptd,
                device           = device,
                alpha_cap        = alpha_cap,
                save_dir         = run_dir,
            )
            print(f"  [ok] {run_idx}")
        except Exception as exc:
            print(f"  [error] {run_idx}: {exc}")


def regenerate_core4_overlay_single(
    results_csv_path: str,
    outdir_name: str,
    datasets: list[str],
    names: list[str],
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    model_fptd: str,
    scaler_fptd: str,
    device: str = "cpu",
    alpha_cap: float = 50.0,
) -> None:
    """
    Regenerate per_cell_ll_pdf_cdf_overlay_core4_POOLED.png for a single
    (non-bootstrap) run without re-running the optimisation.

    Reads MLE results from *results_csv_path* and calls
    plot_per_cell_ll_overlay_dataset_level directly, saving the figure to
    <outdir_name>/POOLED/ (same location as the original run).

    Parameters
    ----------
    results_csv_path
        Path to the per-dataset results CSV produced by run_ml_estimation_dataset
        (the ``out`` argument, e.g. ``ml_per_dataset_results_level_synthAdder.csv``).
    outdir_name
        Output directory used in the original run_ml_estimation_dataset call
        (the ``outdir_name`` argument).  The regenerated figure is saved there.
    datasets, names
        Same dataset paths and display names passed to run_ml_estimation_dataset.
    model_*/scaler_*
        Paths to the trained surrogate models and scalers.
    """
    from ml_estimation_dataset_plotting import plot_per_cell_ll_overlay_dataset_level

    print(f"[regen] Regenerating core-4 overlay from {results_csv_path} …")
    try:
        plot_per_cell_ll_overlay_dataset_level(
            results_csv_path = results_csv_path,
            datasets         = datasets,
            names            = names,
            model_sizer      = model_sizer,
            scaler_sizer     = scaler_sizer,
            model_adder      = model_adder,
            scaler_adder     = scaler_adder,
            model_fptd       = model_fptd,
            scaler_fptd      = scaler_fptd,
            device           = device,
            alpha_cap        = alpha_cap,
            save_dir         = outdir_name,
        )
        print(f"[regen] Done — figure saved to {outdir_name}/POOLED/")
    except Exception as exc:
        print(f"[regen] Error: {exc}")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Validation-cell LL evaluation
# ─────────────────────────────────────────────────────────────────────────────

def compute_val_cell_ll(
    datasets: list[str],
    names: list[str],
    cell_split_csv: str,
    model_sizer: str,
    scaler_sizer: str,
    model_adder: str,
    scaler_adder: str,
    model_fptd: str,
    scaler_fptd: str,
    mechanisms: list[str] | None = None,
    ll_percentile: float = 15.0,
    device: str = "cpu",
    alpha_cap: float = 50.0,
    batch_size: int = 200_000,
    presample: int = 300,
    presample_topk: int = 10,
    cache_path: str | None = None,
) -> dict:
    """Run a single MLE per mechanism on the concatenated validation-cell dataset.

    All lineages from all datasets are pooled into one combined list.  A single
    val_cells dict (re-indexed to the combined list) is built from *cell_split_csv*.
    For each mechanism, one MLE is run on the combined lineage pool using only
    val-cell contributions — the grid search itself only ever evaluates the
    val-cell trimmed-mean objective.  This gives a single (theta, LL) per mechanism
    on the held-out data.

    Returns a dict mapping mechanism name -> float trimmed-mean LL (or np.nan).
    Also returns the fitted parameters under the key ``"theta"``:
      result["theta"]["sizer"] = (mu, tau, sigma) or None
      result["theta"]["adder"] = (mu, tau, sigma) or None
      result["theta"]["lfc"]   = (beta, sigma2_zeta) or None

    cache_path : str or None
        If provided, the result dict is saved to this path as a JSON file after
        the first run.  On subsequent calls with the same path, the saved result
        is loaded and returned immediately without rerunning the MLE.
        Pass cache_path=None (default) to always recompute.
    """
    import json as _json

    if cache_path is not None and os.path.exists(cache_path):
        print(f"[val_ll] Loading cached results from {cache_path}")
        with open(cache_path) as _f:
            return _json.load(_f)

    import torch
    from ml_estimation_dataset_algorithm import (
        SurrogateGengamma,
        normalize_dataset,
        lineage_tensors,
        load_observations_and_gt,
        fit_theta_mle_dataset,
        fit_lfc_mle_dataset,
        fptd_ll_dataset,
        fptd_loglik_per_cell,
        fit_baseline_gengamma,
        baseline_ll_dataset,
        baseline_loglik_per_cell,
    )

    if mechanisms is None:
        mechanisms = ["sizer", "adder", "lfc", "fptd", "baseline"]

    # ── Parameter bounds (same as ml_estimation_dataset.py defaults) ──────────
    bounds_sizer = {"mu": (0.3, 2.0), "tau": (1.0, 500.0), "sigma": (0.01, 1.0)}
    bounds_adder = {"mu": (0.1, 1.5), "tau": (1.0, 500.0), "sigma": (0.01, 1.0)}
    bounds_lfc   = {"beta": (-2.0, 2.0), "sigma2_zeta": (1e-4, 5.0)}

    # ── Load cell split ───────────────────────────────────────────────────────
    split_df = pd.read_csv(cell_split_csv)
    val_cells_by_ds: dict[str, dict[int, set]] = {}
    for _, row in split_df.iterrows():
        if str(row.get("split", "")).strip().lower() != "val":
            continue
        ds_key   = str(row["dataset"]).strip()
        lin_idx  = int(row["lineage_idx"])
        cell_idx = int(row["cell_idx"])
        val_cells_by_ds.setdefault(ds_key, {}).setdefault(lin_idx, set()).add(cell_idx)

    # ── Load surrogates ───────────────────────────────────────────────────────
    sur_sizer = SurrogateGengamma(model_sizer, scaler_sizer, device=device)
    sur_adder = SurrogateGengamma(model_adder, scaler_adder, device=device)
    sur_fptd  = SurrogateGengamma(model_fptd,  scaler_fptd,  device=device) if "fptd" in mechanisms else None

    # ── Build combined lineage pool and re-indexed val_cells ──────────────────
    all_lineages = []
    combined_val_cells: dict[int, set] = {}
    lin_offset = 0

    for ds_path, ds_name in zip(datasets, names):
        # Resolve cell_split key for this dataset.
        # Normalize to lowercase+underscores for comparison so that e.g.
        # csv_key="Tanouchi_37" matches ds_name="Tanouchi 37" or
        # ds_path="./datasets/Tanouchi_ts_37.csv_with_f_orig.csv".
        def _norm(s: str) -> str:
            return s.lower().replace(" ", "_")

        val_cells_ds: dict[int, set] | None = None
        for csv_key, lin_dict in val_cells_by_ds.items():
            if _norm(csv_key) in _norm(ds_path) or _norm(csv_key) == _norm(str(ds_name).strip()):
                val_cells_ds = lin_dict
                break
        if val_cells_ds is None:
            print(f"[val_ll] WARNING: no val cells found for '{ds_name}' — skipping dataset")
            continue

        obs, _, _ = load_observations_and_gt(ds_path)
        obs_n, U0, T0 = normalize_dataset(obs)
        L = obs_n.shape[0]

        ds_lineages = []
        for lid in range(L):
            lin = lineage_tensors(obs_n[lid], device=device, alpha_cap=float(alpha_cap))
            if lin:
                ds_lineages.append((lid, lin))

        n_val = sum(len(s) for s in val_cells_ds.values())
        print(f"[val_ll] {ds_name}: {len(ds_lineages)} lineages, {n_val} val cells in split")

        for orig_lid, lin in ds_lineages:
            global_lin_idx = lin_offset + len(all_lineages) - lin_offset
            # simpler: track insertion order
            new_idx = len(all_lineages)
            all_lineages.append(lin)
            if orig_lid in val_cells_ds:
                combined_val_cells[new_idx] = val_cells_ds[orig_lid]

        lin_offset = len(all_lineages)

    if not all_lineages:
        print("[val_ll] No lineages loaded — returning all NaN")
        return {m: np.nan for m in mechanisms}

    total_val = sum(len(s) for s in combined_val_cells.values())
    print(f"\n[val_ll] Combined pool: {len(all_lineages)} lineages, {total_val} val cells total")

    rng = np.random.default_rng(0)
    result: dict = {m: np.nan for m in mechanisms}
    result["theta"] = {}

    # ── sizer MLE on val cells ────────────────────────────────────────────────
    if "sizer" in mechanisms:
        print("\n[val_ll] Fitting sizer on val cells …")
        ll_s, th_s = fit_theta_mle_dataset(
            all_lineages, "sizer", sur_sizer, bounds_sizer,
            presample=presample, presample_topk=presample_topk,
            rng=rng, batch_size=batch_size, percentile=ll_percentile,
            val_cells=combined_val_cells,
        )
        result["sizer"] = ll_s if (np.isfinite(ll_s) and ll_s > -1e20) else np.nan
        result["theta"]["sizer"] = th_s
        print(f"[val_ll] sizer: ll={result['sizer']:.4f}, theta={th_s}")

    # ── adder MLE on val cells ────────────────────────────────────────────────
    if "adder" in mechanisms:
        print("\n[val_ll] Fitting adder on val cells …")
        ll_a, th_a = fit_theta_mle_dataset(
            all_lineages, "adder", sur_adder, bounds_adder,
            presample=presample, presample_topk=presample_topk,
            rng=rng, batch_size=batch_size, percentile=ll_percentile,
            val_cells=combined_val_cells,
        )
        result["adder"] = ll_a if (np.isfinite(ll_a) and ll_a > -1e20) else np.nan
        result["theta"]["adder"] = th_a
        print(f"[val_ll] adder: ll={result['adder']:.4f}, theta={th_a}")

    # ── lfc MLE on val cells ──────────────────────────────────────────────────
    if "lfc" in mechanisms:
        print("\n[val_ll] Fitting lfc on val cells …")
        ll_lfc, th_lfc = fit_lfc_mle_dataset(
            all_lineages, bounds_lfc=bounds_lfc, percentile=ll_percentile,
            val_cells=combined_val_cells,
        )
        result["lfc"] = ll_lfc if (np.isfinite(ll_lfc) and ll_lfc > -1e20) else np.nan
        result["theta"]["lfc"] = th_lfc
        print(f"[val_ll] lfc: ll={result['lfc']:.4f}, theta={th_lfc}")

    # ── fptd — no MLE, evaluate on val cells ─────────────────────────────────
    if "fptd" in mechanisms and sur_fptd is not None:
        print("\n[val_ll] Evaluating fptd on val cells …")
        ll_fptd = fptd_ll_dataset(
            all_lineages, sur_fptd, percentile=ll_percentile,
            val_cells=combined_val_cells,
        )
        result["fptd"] = ll_fptd if np.isfinite(ll_fptd) else np.nan
        print(f"[val_ll] fptd: ll={result['fptd']:.4f}")

    # ── baseline — fit to val-cell T distribution, evaluate on val cells ──────
    if "baseline" in mechanisms:
        print("\n[val_ll] Fitting baseline on val cells …")
        bl_params = fit_baseline_gengamma(all_lineages, val_cells=combined_val_cells)
        if bl_params is not None:
            ll_bl = baseline_ll_dataset(
                all_lineages, bl_params, percentile=ll_percentile,
                val_cells=combined_val_cells,
            )
            result["baseline"] = ll_bl if np.isfinite(ll_bl) else np.nan
            result["theta"]["baseline"] = bl_params
        print(f"[val_ll] baseline: ll={result['baseline']:.4f}")

    print("\n[val_ll] Done.")

    if cache_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        # Convert any non-serialisable values (nan, tuples) for JSON
        def _to_json(obj):
            if isinstance(obj, float) and np.isnan(obj):
                return None
            if isinstance(obj, tuple):
                return list(obj)
            if isinstance(obj, dict):
                return {k: _to_json(v) for k, v in obj.items()}
            return obj
        with open(cache_path, "w") as _f:
            _json.dump(_to_json(result), _f, indent=2)
        print(f"[val_ll] Results saved to {cache_path}")

    return result
