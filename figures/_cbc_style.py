"""Elsevier Computational Biology and Chemistry (CBC) publication style for DonorSupport.

Calibrated to Elsevier double-column standard (190.0 mm = 7.48 in):
  - Pure Arial typography (TrueType pdf.fonttype=42) with matching Arial mathtext (rm/it/bf).
  - Pure high-contrast black ink (#000000) for ALL titles, axis labels, ticks, legends, and text.
  - ZERO AI-PPT callout boxes, ZERO rounded pills, ZERO colored text annotations, ZERO heavy borders.
  - Colorblind-safe Okabe-Ito discrete palette & perceptually uniform sequential/diverging ramps.
"""

from __future__ import annotations

from pathlib import Path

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

# ---- Colorblind-Safe Okabe-Ito Palette ----
OI_BLUE = "#0072B2"       # Multi-donor / LODO / Healthy / Supported
OI_VERMILION = "#D55E00"  # Single-donor paradox / Monopoly / Cell-Level failure
OI_TEAL = "#009E73"       # Two-Axis / Donor-supported novel / Baron
OI_SKY = "#56B4E9"        # Intermediate D / Harmony
OI_AMBER = "#E69F00"      # Symphony / Secondary lineage
OI_PURPLE = "#CC79A7"     # VoteConf / Query uncertainty
OI_SLATE = "#6C757D"      # N_Kish / Neutral baseline

INK = "#000000"           # Pure black for ALL text and axes
GRID_COLOR = "#EAECEF"    # Subtle neutral grid
QUIET_GRAY = "#D9DEE5"    # Crisp quiet cell background

# Sequential crimson-to-steel diverging ramp for D_eff(x) centered at threshold 2.0:
# D_eff ~ 1.0 (monopoly) = deep vermilion-crimson; D_eff = 2.0 (threshold) = clean off-white; D_eff >= 3.0 = deep ocean blue.
CMAP_DEFF = LinearSegmentedColormap.from_list(
    "cbc_deff_div",
    ["#8B1A1A", "#D55E00", "#F4B89A", "#F7F8FA", "#9ECAE1", "#2171B5", "#08306B"],
    N=256,
)

# Clean Okabe-Ito extended 12-color categorical palette for multi-lineage / multi-donor UMAPs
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
        "font.size": 8.8,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.5,
        "axes.labelsize": 8.8,
        "axes.labelweight": "normal",
        "axes.labelpad": 4.0,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.40,
        "legend.columnspacing": 0.90,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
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
                ha="center", va="top", fontsize=7.5, color=INK, clip_on=False)
        ax.text(x0 - 0.028, y0 + arm * 0.50, y_label, transform=ax.transAxes,
                ha="right", va="center", rotation=90, fontsize=7.5, color=INK, clip_on=False)


def panel_tag(ax, letter: str, dx: float = -0.10, dy: float = 1.04, fontsize: float = 11.0) -> None:
    """Crisp bold lowercase black panel letter outside top-left of axes."""
    ax.text(
        dx, dy, letter, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=fontsize, fontweight="bold", color=INK, clip_on=False,
    )


def style_colorbar(cb, label: str, ticks: list[float] | None = None, labelpad: float = 4.5) -> None:
    """Crisp pure-black publication colorbar."""
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.60)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=8.0, length=2.5, width=0.65, color=INK, labelcolor=INK)
    cb.set_label(label, fontsize=8.4, color=INK, labelpad=labelpad)


def sync_manuscript_copy(fig, local_pdf: Path, manuscript_name: str) -> None:
    """Save both local vector PDF and manuscript PDF + 300 dpi PNG preview."""
    fig.savefig(local_pdf)
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(MANUSCRIPT_FIG_DIR / f"{manuscript_name}.pdf")
    fig.savefig(MANUSCRIPT_FIG_DIR / f"{manuscript_name}.png", dpi=300)
