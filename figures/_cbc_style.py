"""Elsevier Computational Biology and Chemistry (CBC) publication style for DonorSupport.

Modern computational biology publication grammar (Nature Methods / Genome Biology aesthetic
adapted to Elsevier CBC 190.0 mm double-column artwork spec and Tavotto preflight rules):
  - Pure Arial typography (TrueType pdf.fonttype=42) with matching Arial mathtext.
  - Strict 4-tier global typography scale across ALL figures (HARD FLOOR = 8.0 pt):
      FS_TAG   = 10.5 pt (bold panel letters a, b, c, ...)
      FS_TITLE =  9.0 pt (bold panel titles)
      FS_LABEL =  8.5 pt (axis and colorbar labels)
      FS_TICK  =  8.0 pt (tick labels, frameless legends, minimal tags)
  - Strict 2+1 Global Semantic Color Lock (NEVER shifts meaning across figures):
      C_FAIL       (#C04A2B, Terracotta)      : Single-donor / Cell-level failure / Low support (D_eff < 2)
      C_PASS       (#1E568A, Deep Steel Blue) : Multi-donor / Nested LODO / Supported (D_eff >= 2)
      C_NOVEL      (#1F8A70, Muted Teal)      : True unseen novel signal / QC-filtered contrast
      C_GRAY_DARK  (#4A5568, Charcoal Gray)   : Primary secondary baseline (VoteConf, Split-Cell, Harmony)
      C_GRAY_MID   (#8C96A3, Cool Slate)      : Secondary baseline (CorrDelta, muted reference)
      C_GRAY_LIGHT (#D8DEE6, Soft Cool Gray)  : Reference cell cloud, background bars
  - Pure black ink (#000000) for all text and axes; open top/right spines; frameless legends;
    zero callout boxes, zero arrows to data, zero pastel highlight bands.
"""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIG_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
MANUSCRIPT_FIG_DIR = REPO_ROOT / "manuscript" / "elsevier_cbc" / "figures"

# Official Elsevier full double-column artwork width = 190.0 mm
CBC_FULL_MM = 190.0
CBC_FULL_IN = CBC_FULL_MM / 25.4  # 7.4803 in

# ---- Unified Global Typography Scale (HARD FLOOR = 8.0 pt) ----
FS_TAG = 10.5
FS_TITLE = 9.0
FS_LABEL = 8.5
FS_TICK = 8.0

# ---- Strict 2+1 Global Semantic Color Lock (Low-Saturation Publication Palette) ----
C_FAIL = "#C04A2B"        # Terracotta: single-donor / Cell LOO / low support (<2)
C_FAIL_SOFT = "#E4A088"   # Soft terracotta: low-N single-donor / 2nd-donor share
C_PASS = "#1E568A"        # Deep steel blue: multi-donor / Nested LODO / supported (>=2)
C_PASS_SOFT = "#7AAAD0"   # Soft steel blue: AUROC companion / nuclei source
C_PASS_MIST = "#DCE6F0"   # Pale steel mist: other donors / light fill
C_NOVEL = "#1F8A70"       # Muted teal: unseen novel cells / QC-filtered signal
C_AMBER = "#C98A2B"       # Muted ochre: categorical donor/patient ID only (never semantic metric)

C_GRAY_DARK = "#5A6577"   # Charcoal slate: VoteConf / Split-Cell 80/20
C_GRAY_MID = "#9AA5B4"    # Cool mid-gray: secondary baseline
C_GRAY_LIGHT = "#D5DCE4"  # Soft light gray: CorrDelta / reference cell background

# Backward-compatible aliases pointing to the unified semantic lock
OI_BLUE = C_PASS
OI_VERMILION = C_FAIL
OI_TEAL = C_NOVEL
OI_SKY = C_PASS_SOFT
OI_AMBER = C_AMBER
OI_PURPLE = C_GRAY_DARK
OI_SLATE = C_GRAY_DARK

INK = "#000000"           # Pure black for ALL text and axes
GRID_COLOR = "#ECEFF3"    # Subtle neutral grid
QUIET_GRAY = C_GRAY_LIGHT # Crisp quiet cell background

# Unified low-saturation diverging ramp anchored on C_FAIL <-> White <-> C_PASS
CMAP_DEFF = LinearSegmentedColormap.from_list(
    "cbc_deff_div",
    ["#7A2210", "#C04A2B", "#E6A893", "#F7F8FA", "#9DC0DC", "#3A72A5", "#12385C"],
    N=256,
)

CMAP_FPR = LinearSegmentedColormap.from_list(
    "cbc_fpr_div",
    ["#12385C", "#3A72A5", "#C7DDF0", "#F7F8FA", "#EAB5A0", "#C04A2B", "#7A2210"],
    N=256,
)

CMAP_HEX = LinearSegmentedColormap.from_list(
    "cbc_hex_steel",
    ["#EFF4F9", "#A8C6DF", "#5386B5", "#1E568A", "#0E2D4C"],
    N=256,
)

# Calm, muted categorical palette for UMAP cell-type identity ONLY
CAT_PALETTE = [
    "#1E568A", "#C04A2B", "#1F8A70", "#C98A2B", "#7B6699", "#6B9EC4",
    "#5A6577", "#A45D6D", "#4F9B8E", "#B69D5E", "#8A6D9B", "#88B5D3",
]


def apply_cbc_style() -> None:
    """Apply strict Elsevier CBC publication typography: pure black Arial >= 8.0 pt, vector PDF."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.default": "regular",
        "font.size": FS_TICK,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "bold",
        "axes.titlepad": 6.0,
        "axes.labelsize": FS_LABEL,
        "axes.labelweight": "normal",
        "axes.labelpad": 4.0,
        "legend.fontsize": FS_TICK,
        "legend.frameon": False,
        "legend.handlelength": 1.35,
        "legend.handletextpad": 0.40,
        "legend.columnspacing": 1.00,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "axes.linewidth": 0.75,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_open_axes(ax, grid_axis: str | None = "y") -> None:
    """Open top/right spines with crisp 0.75 pt black left and bottom axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_edgecolor(INK)
        ax.spines[side].set_linewidth(0.75)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="-", linewidth=0.50, color=GRID_COLOR, zorder=0)
        ax.set_axisbelow(True)


def style_umap_frameless(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    show_axes_L: bool = False,
    pad_frac: float = 0.07,
    x_label: str = "UMAP 1",
    y_label: str = "UMAP 2",
) -> None:
    """Frameless Nature/Scanpy UMAP with optional crisp black bottom-left L-arrows."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    rx = max(float(np.ptp(x)), 1e-4)
    ry = max(float(np.ptp(y)), 1e-4)
    extra = 0.14 if show_axes_L else 0.04
    ax.set_xlim(float(np.min(x)) - (pad_frac + extra) * rx, float(np.max(x)) + pad_frac * rx)
    ax.set_ylim(float(np.min(y)) - (pad_frac + extra) * ry, float(np.max(y)) + pad_frac * ry)
    if show_axes_L:
        x0, y0, arm = 0.04, 0.06, 0.22
        ax.annotate(
            "", xy=(x0 + arm, y0), xytext=(x0, y0), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75, mutation_scale=5.5, shrinkA=0, shrinkB=0),
            clip_on=False,
        )
        ax.annotate(
            "", xy=(x0, y0 + arm), xytext=(x0, y0), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.75, mutation_scale=5.5, shrinkA=0, shrinkB=0),
            clip_on=False,
        )
        ax.text(x0 + arm * 0.50, y0 - 0.025, x_label, transform=ax.transAxes,
                ha="center", va="top", fontsize=FS_TICK, color=INK, clip_on=False)
        ax.text(x0 - 0.028, y0 + arm * 0.50, y_label, transform=ax.transAxes,
                ha="right", va="center", rotation=90, fontsize=FS_TICK, color=INK, clip_on=False)


def panel_tag(ax, letter: str, dx: float = -0.10, dy: float = 1.04, fontsize: float = FS_TAG) -> None:
    """Crisp bold lowercase black panel letter outside top-left of axes."""
    ax.text(
        dx, dy, letter, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=fontsize, fontweight="bold", color=INK, clip_on=False,
    )


def style_colorbar(cb, label: str, ticks: list[float] | None = None, labelpad: float = 4.0) -> None:
    """Crisp pure-black publication colorbar with unified 8.0 / 8.5 pt typography."""
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.60)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=FS_TICK, length=2.5, width=0.65, color=INK, labelcolor=INK)
    cb.set_label(label, fontsize=FS_LABEL, color=INK, labelpad=labelpad)


def sync_manuscript_copy(fig, local_pdf: Path, manuscript_name: str) -> None:
    """Copy already-saved local vector PDF to manuscript figures/ and write 300 dpi PNG preview."""
    if not local_pdf.exists():
        fig.savefig(local_pdf)
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_pdf, MANUSCRIPT_FIG_DIR / f"{manuscript_name}.pdf")
    fig.savefig(MANUSCRIPT_FIG_DIR / f"{manuscript_name}.png", dpi=300)
