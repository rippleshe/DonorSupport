"""Elsevier Computational Biology and Chemistry (CBC) publication style for DonorSupport.

Aligned with Elsevier CBC double-column artwork standard (190.0 mm = 7.48 in) and Tavotto publication rules:
  - Pure Arial typography (TrueType pdf.fonttype=42) with matching Arial mathtext.
  - Strict 4-tier global typography scale across ALL figures (ZERO micro-text below 8.0 pt):
      FS_TAG   = 10.5 pt (bold panel letters a, b, c, ...)
      FS_TITLE =  9.0 pt (bold panel titles)
      FS_LABEL =  8.5 pt (axis and colorbar labels)
      FS_TICK  =  8.0 pt (tick labels, legends, and minimal corner tags)
  - Pure black ink (#000000) for all text and axes; frameless legends; zero decorative callout boxes,
    zero background highlight shading, zero arrows pointing to lines/bars.
  - Colorblind-safe Okabe-Ito discrete palette & perceptually uniform diverging ramps.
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

# ---- Colorblind-Safe Okabe-Ito Palette ----
OI_BLUE = "#0072B2"       # Multi-donor / LODO / Supported
OI_VERMILION = "#D55E00"  # Single-donor paradox / Low-support / Cell-Level
OI_TEAL = "#009E73"       # Novel lineage / QC-filtered / Kang
OI_SKY = "#56B4E9"        # Intermediate / Nuclei
OI_AMBER = "#E69F00"      # Split-Cell / CorrDelta / 2nd donor
OI_PURPLE = "#CC79A7"     # VoteConf
OI_SLATE = "#6C757D"      # Harmony-Joint / Neutral

INK = "#000000"           # Pure black for ALL text and axes
GRID_COLOR = "#EAECEF"    # Subtle neutral grid
QUIET_GRAY = "#D9DEE5"    # Crisp quiet cell background

CMAP_DEFF = LinearSegmentedColormap.from_list(
    "cbc_deff_div",
    ["#8B1A1A", "#D55E00", "#F4B89A", "#F7F8FA", "#9ECAE1", "#2171B5", "#08306B"],
    N=256,
)

CAT_PALETTE = [
    OI_BLUE, OI_VERMILION, OI_TEAL, OI_AMBER, OI_PURPLE, OI_SKY,
    "#332288", "#882255", "#44AA99", "#DDCC77", "#AA4499", "#88CCEE",
    "#661100", "#6699CC",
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
        "legend.handlelength": 1.4,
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
