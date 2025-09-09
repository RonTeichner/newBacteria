# make_delta1_contours_v4.py
# ------------------------------------------------------------
# ΔNLL=1-spaced contour lines; labels are ABSOLUTE NLL numbers
# placed INLINE on the contour (the line is cut beneath text).
# We compute manual label positions from CS.allsegs so labels are
# embedded "within" the lines and repeated across long contours.
# Line width is 1.0 as requested.
# ------------------------------------------------------------
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
# nll_contours.py

import pickle


# ---------- Configuration ----------
sizer_mechanism = False
if sizer_mechanism:
    # Load pickle files and save to CSV
    data = pickle.load(open('sizer_Mechanism_sizerEst_detailedResSingleLineage100_.pt.pt', 'rb'))
    nll_df = data['df']
    nll_df.to_csv('sizer_Mechanism_nll_df_full_sizer.csv')
    
    data = pickle.load(open('sizer_Mechanism_adderEst_detailedResSingleLineage100_.pt.pt', 'rb'))
    nll_df = data['df']
    nll_df.to_csv('sizer_Mechanism_nll_df_full_adder.csv')
    
    CSV_PATH_sizer = Path("sizer_Mechanism_nll_df_full_sizer.csv")
    CSV_PATH_adder = Path("sizer_Mechanism_nll_df_full_adder.csv")
else:
    # Load pickle files and save to CSV
    data = pickle.load(open('adder_Mechanism_sizerEst_detailedResSingleLineage100_.pt', 'rb'))
    nll_df = data['df']
    nll_df.to_csv('adder_Mechanism_nll_df_full_sizer.csv')
    
    data = pickle.load(open('adder_Mechanism_adderEst_detailedResSingleLineage100_.pt', 'rb'))
    nll_df = data['df']
    nll_df.to_csv('adder_Mechanism_nll_df_full_adder.csv')
    
    CSV_PATH_sizer = Path("adder_Mechanism_nll_df_full_sizer.csv")
    CSV_PATH_adder = Path("adder_Mechanism_nll_df_full_adder.csv")

OUT_DIR = Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Rest of your existing nll_contours.py code...

# ---------- Configuration ----------
sizer_mechanism = False
if sizer_mechanism:
    CSV_PATH_sizer = Path("sizer_Mechanism_nll_df_full_sizer.csv")
    CSV_PATH_adder = Path("sizer_Mechanism_nll_df_full_adder.csv")
else:
    CSV_PATH_sizer = Path("adder_Mechanism_nll_df_full_sizer.csv")
    CSV_PATH_adder = Path("adder_Mechanism_nll_df_full_adder.csv")
OUT_DIR  = Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# y-axis scaling for tau plots (use "log" if tau grid spans decades)
TAU_YSCALE = "linear"  # or "log"

# Maximum ΔNLL to draw (outermost contour). None -> auto to surface max.
MAX_DELTA: Optional[float] = 10.0

# How many inline labels per level (target average).
LABELS_PER_LEVEL = 2

# Spacing of ΔNLL levels (1 => Δ=1,2,3,...)
DELTA_STEP = 2.0

LINEWIDTH = 0.8
CMAP_NAME = "plasma"#"tab20"
FIGSIZE   = (5.8, 4.4)
FONTSIZE  = 6
INLINE_SPACING = 0  # pixels to trim line around label
# ----------------------------------


def load_grid(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    required = {"mu_u", "sigma_u", "tau_u", "nll"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    return df


def get_global_mle(df: pd.DataFrame) -> dict:
    i_min = df["nll"].idxmin()
    return df.loc[i_min, ["mu_u", "sigma_u", "tau_u", "nll"]].to_dict()


def sample_label_positions_from_allsegs(CS,
                                        per_level: int = 6,
                                        min_seg_len: int = 20) -> List[Tuple[float, float]]:
    """
    Build a list of (x,y) positions along contour segments for inline labeling.

    We use CS.allsegs (list per level; each level has a list of segments, each Nx2).
    For each segment, we pick ~per_level/num_segments positions (evenly spaced by index).
    Labels are placed by Matplotlib exactly on the nearest contour (inline=True cuts the line).

    Parameters
    ----------
    CS : QuadContourSet (returned by ax.contour)
    per_level : approximate total number of labels per level
    min_seg_len : skip very short segments (by vertex count)

    Returns
    -------
    positions : list of (x, y) tuples
    """
    positions: List[Tuple[float, float]] = []
    if not hasattr(CS, "allsegs") or not CS.allsegs:
        return positions  # fallback will let clabel auto-place

    for seglist in CS.allsegs:
        # how many segments contribute labels at this level
        segs = [seg for seg in seglist if seg is not None and len(seg) >= min_seg_len]
        if not segs:
            continue
        # distribute labels across segments
        labels_this_level = max(1, per_level)
        per_seg = max(1, labels_this_level // len(segs))

        for seg in segs:
            n = len(seg)
            # choose evenly spaced indices along this polyline
            idxs = np.linspace(int(0.1*n), int(0.9*n), num=per_seg, dtype=int)
            for i in idxs:
                positions.append((float(seg[i, 0]), float(seg[i, 1])))

    return positions


def make_contour_delta1(df: pd.DataFrame,
                        xcol: str, ycol: str,
                        nll_star: float, mle: dict,
                        fname_base: str,
                        xscale: str = "linear",
                        yscale: str = "linear",
                        delta_step: float = DELTA_STEP,
                        max_delta: Optional[float] = MAX_DELTA,
                        n_levels: Optional[int] = None,
                        linewidth: float = LINEWIDTH,
                        cmap_name: str = CMAP_NAME,
                        labels_per_level: int = LABELS_PER_LEVEL,
                        extTitle = ''):
    """
    Build a ΔNLL surface (profiled over the third parameter) and plot contour lines
    spaced by 'delta_step' in ΔNLL. Labels are ABSOLUTE NLL numbers placed INLINE on the lines.
    """
    # Profile over the third parameter: min NLL at each (x,y)
    piv = df.pivot_table(index=ycol, columns=xcol, values="nll", aggfunc="min")
    X = np.asarray(piv.columns, dtype=float)  # x grid
    Y = np.asarray(piv.index,   dtype=float)  # y grid
    Z = piv.values                             # absolute NLL(x,y)
    dZ = np.ma.masked_invalid(Z - nll_star)    # ΔNLL surface

    # ΔNLL levels: 1, 2, 3, ..., up to max (or cap)
    max_dZ = float(dZ.max()) if np.ma.is_masked(dZ) else float(np.nanmax(dZ))
    if max_delta is not None:
        max_dZ = min(max_dZ, float(max_delta))
    if n_levels is not None:
        levels = delta_step * np.arange(1, n_levels + 1, dtype=float)
        levels = levels[levels <= max_dZ + 1e-12]
    else:
        top = np.floor(max_dZ)
        if top < 1:
            top = 1.0
        levels = delta_step * np.arange(1, int(top) + 1, dtype=float)
    if levels.size == 0:
        print(f"[{fname_base}] No positive ΔNLL levels to plot.")
        return

    # Distinct colors for each level
    base_cmap = plt.cm.get_cmap(cmap_name)
    cmap = ListedColormap(base_cmap(np.linspace(0, 1, len(levels))))

    # Plot ΔNLL contours
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    import matplotlib as mpl

    # After you compute levels_delta (Δ values)
    vals_abs = nll_star + levels
    cmap = plt.get_cmap(cmap_name)
    if 'adder_mechanism_' in fname_base:
        norm = mpl.colors.Normalize(vmin=38, vmax=63)
    else:
        norm = mpl.colors.Normalize(vmin=51, vmax=70)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    rgba_per_level = [sm.to_rgba(v) for v in vals_abs]
    
    CS = ax.contour(X, Y, dZ, levels=levels,
                    colors=rgba_per_level,  # overrides cmap
                    linewidths=linewidth)
    
    
    
    #CS = ax.contour(X, Y, dZ, levels=levels, cmap=cmap, linewidths=linewidth)

    # Build numeric-only absolute NLL labels
    fmt_abs = {lev: f"{nll_star + lev:.2f}" for lev in levels}

    # Compute manual inline positions from the geometry
    manual_positions = sample_label_positions_from_allsegs(CS, per_level=labels_per_level)

    if manual_positions:
        # Labels inline at our chosen positions (line is cut underneath)
        ax.clabel(CS, CS.levels, inline=True, inline_spacing=INLINE_SPACING,
                  manual=manual_positions, fmt=fmt_abs, fontsize=FONTSIZE, rightside_up=True)
    else:
        # Fallback: let Matplotlib auto-place inline labels
        ax.clabel(CS, CS.levels, inline=True, inline_spacing=INLINE_SPACING,
                  fmt=fmt_abs, fontsize=FONTSIZE, rightside_up=True)

    # Mark the (projected) MLE in this plane
    ax.plot(mle.get(xcol, np.nan), mle.get(ycol, np.nan),
            marker="*", ms=12, color="crimson", mec="black", mew=0.6, label=f"MLE = {str(round(nll_star,2))}")
    
    axesFontSize = 16
    # Axes & cosmetics
    #ax.set_xlabel(xcol.replace("_", r"\_"))
    #ax.set_ylabel(ycol.replace("_", r"\_"))
    if xcol == 'mu_u':
        ax.set_xlabel(r"$\mu_u$", fontsize=axesFontSize)
    elif xcol == 'sigma_u':
        ax.set_xlabel(r"$\sigma_u$", fontsize=axesFontSize)
    elif xcol == 'tau_u':
        ax.set_xlabel(r"$\tau_u$", fontsize=axesFontSize)
    
    if ycol == 'mu_u':
        ax.set_ylabel(r"$\mu_u$", fontsize=axesFontSize)
    elif ycol == 'sigma_u':
        ax.set_ylabel(r"$\sigma_u$", fontsize=axesFontSize)
    elif ycol == 'tau_u':
        ax.set_ylabel(r"$\tau_u$", fontsize=axesFontSize)
        
    if xscale != "linear": ax.set_xscale(xscale)
    if yscale != "linear": ax.set_yscale(yscale)
    #ax.set_title(f"NLL contours " + extTitle)
    ax.set_title(extTitle, fontsize=axesFontSize)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.25)
    
    ##########
    ##########
    # Automatically compute xlim and ylim from contour segments (robust way)
    all_x = []
    all_y = []
    for level_segs in CS.allsegs:           # list per level
        for seg in level_segs:              # seg is an (N, 2) array of vertices
            if seg.size:                    # guard against empty segments
                all_x.extend(seg[:, 0])
                all_y.extend(seg[:, 1])
    
    if all_x and all_y:
        ax.set_xlim(min(all_x), max(all_x))
        ax.set_ylim(min(all_y), max(all_y))
#############
    #############
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{fname_base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def filter_df(df, col, target):
    # Find the nearest existing mu_u value to your target
    nearest_mu = df.loc[(df[col] - target).abs().idxmin(), col]
    
    # Select all rows at that nearest value (exact equality now safe)
    df_sel = df[df[col] == nearest_mu]
    return df_sel

def main():
    df_sizer = load_grid(CSV_PATH_sizer)
    mle_sizer = get_global_mle(df_sizer)
    
    df_adder = load_grid(CSV_PATH_adder)
    mle_adder = get_global_mle(df_adder)
    
    if mle_sizer['nll'] < mle_adder['nll']:
        mle = mle_sizer
    else:
        mle = mle_adder
            
    
    nll_star = float(mle["nll"])
    nll_star_sizer = float(mle_sizer["nll"])
    nll_star_adder = float(mle_adder["nll"])

    print("Global MLE (from grid):")
    print(f"  mu_u   = {mle['mu_u']:.6g}")
    print(f"  sigma_u= {mle['sigma_u']:.6g}")
    print(f"  tau_u  = {mle['tau_u']:.6g}")
    print(f"  NLL*   = {nll_star:.6g}")

    if sizer_mechanism:
        fname_base_pre = ''
    else:
        fname_base_pre = 'adder_mechanism_'
    # 1) tau_u vs sigma_u
    make_contour_delta1(
        filter_df(df_sizer, 'mu_u', mle_sizer['mu_u']), xcol="sigma_u", ycol="tau_u",
        nll_star=nll_star_sizer, mle=mle_sizer,
        fname_base=fname_base_pre+"sizer_contour_tau_vs_sigma_delta1_inline",
        xscale="linear", yscale=TAU_YSCALE, extTitle = r"$\mu_u=$"+f"{str(round(mle_sizer['mu_u'],3))}"
    )

    # 2) tau_u vs mu_u
    make_contour_delta1(
        filter_df(df_sizer, 'sigma_u', mle_sizer['sigma_u']), xcol="mu_u", ycol="tau_u",
        nll_star=nll_star_sizer, mle=mle_sizer,
        fname_base=fname_base_pre+"sizer_contour_tau_vs_mu_delta1_inline",
        xscale="linear", yscale=TAU_YSCALE, extTitle = r"$\sigma_u=$"+f"{str(round(mle_sizer['sigma_u'],3))}"
    )

    # 3) sigma_u vs mu_u
    make_contour_delta1(
        filter_df(df_sizer, 'tau_u', mle_sizer['tau_u']), xcol="mu_u", ycol="sigma_u",
        nll_star=nll_star_sizer, mle=mle_sizer,
        fname_base=fname_base_pre+"sizer_contour_sigma_vs_mu_delta1_inline",
        xscale="linear", yscale="linear", extTitle = r"$\tau_u=$"+f"{str(round(mle_sizer['tau_u'],3))}"
    )
    
    # 1) tau_u vs sigma_u
    make_contour_delta1(
        filter_df(df_adder, 'mu_u', mle_adder['mu_u']), xcol="sigma_u", ycol="tau_u",
        nll_star=nll_star_adder, mle=mle_adder,
        fname_base=fname_base_pre+"adder_contour_tau_vs_sigma_delta1_inline",
        xscale="linear", yscale=TAU_YSCALE, extTitle = r"$\mu_u=$"+f"{str(round(mle_adder['mu_u'],3))}"
    )

    # 2) tau_u vs mu_u
    make_contour_delta1(
        filter_df(df_adder, 'sigma_u', mle_adder['sigma_u']), xcol="mu_u", ycol="tau_u",
        nll_star=nll_star_adder, mle=mle_adder,
        fname_base=fname_base_pre+"adder_contour_tau_vs_mu_delta1_inline",
        xscale="linear", yscale=TAU_YSCALE, extTitle = r"$\sigma_u=$"+f"{str(round(mle_adder['sigma_u'],3))}"
    )

    # 3) sigma_u vs mu_u
    make_contour_delta1(
        filter_df(df_adder, 'tau_u', mle_adder['tau_u']), xcol="mu_u", ycol="sigma_u",
        nll_star=nll_star_adder, mle=mle_adder,
        fname_base=fname_base_pre+"adder_contour_sigma_vs_mu_delta1_inline",
        xscale="linear", yscale="linear", extTitle = r"$\tau_u=$"+f"{str(round(mle_adder['tau_u'],3))}"
    )

    print("Saved: contour_*_delta1_inline.[pdf|png]")


if __name__ == "__main__":
    main()
