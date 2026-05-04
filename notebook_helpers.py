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
import re
import sys
import html
from contextlib import contextmanager, redirect_stdout, redirect_stderr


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
) -> None:
    """
    Call ml_estimation_dataset.main() in-process with the given arguments.

    Parameters mirror the CLI flags of ml_estimation_dataset.py.
    Only the arguments relevant to the notebook runs are exposed; all
    others retain their script defaults.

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
