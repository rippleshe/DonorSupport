"""Supplementary Figure S2: Cross-Detector Invariance, Calibration Matrices, and Sister-Lineage Stress Tests.

Homogeneous 3-row Elsevier CBC layout (unified 8.0-10.5 pt pure-black Arial, global terracotta /
steel-blue semantic color lock, frameless legends, zero bar-top number clutter):
  Row 1 (a-b): Grouped bars — Cross-detector scaling invariance in Baron pancreas (a) and HCA heart (b).
  Row 2 (c-d): Paired heatmaps sharing ONE FPR / alpha colorbar — Multi-alpha (c) and multi-k (d) stability.
  Row 3 (e):   Wide grouped bar chart — Primary and overlapping sister-lineage stress tests (6 held-out lineages).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CBC_FULL_IN,
    CMAP_FPR,
    C_FAIL,
    C_FAIL_SOFT,
    C_PASS,
    C_PASS_SOFT,
    FS_LABEL,
    FS_TICK,
    FS_TITLE,
    INK,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_colorbar,
    style_open_axes,
    sync_manuscript_copy,
)


def main() -> None:
    apply_cbc_style()

    df_scale = pd.read_csv(RESULTS_DIR / "paradox_scaling_and_detectors.csv")
    df_int = pd.read_csv(RESULTS_DIR / "integration_tradeoff_summary.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 8.20))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[0.95, 1.42, 0.90],
        hspace=0.44,
        left=0.145, right=0.895, top=0.955, bottom=0.072,
    )
    gs_r1 = outer[0].subgridspec(1, 2, wspace=0.28)
    gs_r2 = outer[1].subgridspec(1, 2, width_ratios=[1.12, 0.88], wspace=0.84)

    det_order = [
        ("euclidean_knn", "Euclidean\n$k$-NN"),
        ("cosine_knn", "Cosine\n$k$-NN"),
        ("diag_mahalanobis", "Diag.\nMahal."),
    ]
    x = np.arange(len(det_order))
    w = 0.24

    def _plot_3det(ax, cohort: str, d_hi: int, n_lo: int, n_hi: int, title: str, tag: str):
        style_open_axes(ax, grid_axis="y")
        ax.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1)
        sub = df_scale[df_scale["cohort"] == cohort]
        per_d = sub.groupby(["detector", "D_ref", "N_ref", "test_donor"], as_index=False)["fpr_known_to_novel_pct"].mean()

        specs = [
            (1, n_lo, C_FAIL_SOFT, f"$D=1, N={n_lo}$"),
            (1, n_hi, C_FAIL, f"$D=1, N={n_hi}$"),
            (d_hi, n_hi, C_PASS, f"$D={d_hi}, N={n_hi}$"),
        ]
        for s_i, (d_v, n_v, col, lbl) in enumerate(specs):
            means, ses = [], []
            for dname, _ in det_order:
                vals = per_d[(per_d["detector"] == dname) & (per_d["D_ref"] == d_v) & (per_d["N_ref"] == n_v)]["fpr_known_to_novel_pct"]
                means.append(float(vals.mean()))
                ses.append(float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
            off = (s_i - 1) * w
            ax.bar(
                x + off, means, width=w, yerr=ses,
                color=col, edgecolor=INK, linewidth=0.50,
                error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
                label=lbl, zorder=3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in det_order], fontsize=FS_TICK)
        ax.set_ylim(0, 78 if cohort == "Baron_Pancreas" else 74)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_ylabel("FPR (%)", fontsize=FS_LABEL)
        ax.set_title(title, fontsize=FS_TITLE, pad=6.0)
        ax.legend(loc="upper right" if cohort == "Baron_Pancreas" else "upper left", fontsize=FS_TICK, frameon=False, borderaxespad=0.15)
        panel_tag(ax, tag, dx=-0.24, dy=1.06)

    _plot_3det(fig.add_subplot(gs_r1[0, 0]), "Baron_Pancreas", 3, 200, 1000, "Baron: detector invariance", "a")
    _plot_3det(fig.add_subplot(gs_r1[0, 1]), "HCA_Heart", 12, 150, 450, "HCA heart: detector invariance", "b")

    # ==================================================================
    # Row 2 (c-d): Paired Calibration Matrices with Unit-Matched Colorbars
    # ==================================================================
    norm_r = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=2.25)
    norm_k = TwoSlopeNorm(vmin=0.0, vcenter=10.0, vmax=22.5)

    ax_c = fig.add_subplot(gs_r2[0, 0])
    alphas = [5, 10, 15, 20]
    row_specs_a = [
        ("Baron_Pancreas", "cell_fpr_pct", "Baron (Cell)"),
        ("Baron_Pancreas", "lodo_fpr_pct", "Baron (LODO)"),
        ("HCA_Heart_Nuclei", "cell_fpr_pct", "HCA (Cell)"),
        ("HCA_Heart_Nuclei", "lodo_fpr_pct", "HCA (LODO)"),
        ("Lee2020_Healthy_PBMC", "cell_fpr_pct", "Hlth. (Cell)"),
        ("Lee2020_Healthy_PBMC", "lodo_fpr_pct", "Hlth. (LODO)"),
        ("Lee2020_Mild_PBMC", "cell_fpr_pct", "Mild (Cell)"),
        ("Lee2020_Mild_PBMC", "lodo_fpr_pct", "Mild (LODO)"),
        ("Kang_PBMC", "cell_fpr_pct", "Kang (Cell)"),
        ("Kang_PBMC", "lodo_fpr_pct", "Kang (LODO)"),
    ]
    mat_val = np.zeros((len(row_specs_a), len(alphas)), dtype=float)
    mat_rat = np.zeros_like(mat_val)
    cal_grp = df_cal.groupby(["cohort", "alpha_pct"], as_index=False)[["cell_fpr_pct", "lodo_fpr_pct"]].mean()
    for r_i, (cname, col, _) in enumerate(row_specs_a):
        for c_i, a_val in enumerate(alphas):
            v = float(cal_grp[(cal_grp["cohort"] == cname) & (cal_grp["alpha_pct"] == a_val)][col].iloc[0])
            mat_val[r_i, c_i] = v
            mat_rat[r_i, c_i] = v / float(a_val)

    im_c = ax_c.imshow(mat_rat, cmap=CMAP_FPR, norm=norm_r, aspect="auto")
    for r_i in range(len(row_specs_a)):
        for c_i in range(len(alphas)):
            val = mat_val[r_i, c_i]
            rat = mat_rat[r_i, c_i]
            txt_col = "white" if (rat >= 1.75 or rat <= 0.28) else INK
            ax_c.text(
                c_i, r_i, f"{val:.1f}",
                ha="center", va="center", fontsize=FS_TICK,
                fontweight="bold" if (r_i % 2 == 1) else "normal",
                color=txt_col,
            )
    ax_c.set_xticks(np.arange(len(alphas)))
    ax_c.set_xticklabels([f"{a}%" for a in alphas], fontsize=FS_TICK)
    ax_c.set_yticks(np.arange(len(row_specs_a)))
    ax_c.set_yticklabels([lbl for _, _, lbl in row_specs_a], fontsize=FS_TICK)
    ax_c.set_xticks(np.arange(-0.5, len(alphas), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(row_specs_a), 1), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax_c.tick_params(which="minor", length=0)
    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_c.axhline(sep, color="#7A8694", lw=0.75)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.70)
    ax_c.set_xlabel("Nominal $\\alpha$", fontsize=FS_LABEL)
    ax_c.set_title("Multi-$\\alpha$ FPR / proxy FPR (%)", fontsize=FS_TITLE, pad=6.0)
    panel_tag(ax_c, "c", dx=-0.42, dy=1.05)

    # Panel d: Neighborhood size k in {15, 30, 50}
    ax_d = fig.add_subplot(gs_r2[0, 1])
    pca_df = df_int[df_int["embedding"] == "Unintegrated_PCA"]
    ks = [15, 30, 50]
    row_specs_k = [
        ("Baron_Pancreas", "ductal", "cell_fpr_pct", "Baron (Cell)"),
        ("Baron_Pancreas", "ductal", "lodo_fpr_pct", "Baron (LODO)"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "cell_fpr_pct", "HCA (Cell)"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "lodo_fpr_pct", "HCA (LODO)"),
        ("Kang_PBMC", "B", "cell_fpr_pct", "Kang (Cell)"),
        ("Kang_PBMC", "B", "lodo_fpr_pct", "Kang (LODO)"),
    ]
    mat_k = np.zeros((len(row_specs_k), len(ks)), dtype=float)
    for r_i, (cname, nct, col, _) in enumerate(row_specs_k):
        sub = pca_df[(pca_df["cohort"] == cname) & (pca_df["novel_ct"] == nct)]
        for c_i, kv in enumerate(ks):
            mat_k[r_i, c_i] = float(sub[sub["k"] == kv][col].mean())

    im_d = ax_d.imshow(mat_k, cmap=CMAP_FPR, norm=norm_k, aspect="auto")
    for r_i in range(len(row_specs_k)):
        for c_i in range(len(ks)):
            v = mat_k[r_i, c_i]
            rat = v / 10.0
            txt_col = "white" if (rat >= 1.75 or rat <= 0.28) else INK
            ax_d.text(
                c_i, r_i, f"{v:.1f}",
                ha="center", va="center", fontsize=FS_TICK,
                fontweight="bold" if r_i % 2 == 1 else "normal",
                color=txt_col,
            )
    ax_d.set_xticks(np.arange(len(ks)))
    ax_d.set_xticklabels([f"$k={k}$" for k in ks], fontsize=FS_TICK)
    ax_d.set_yticks(np.arange(len(row_specs_k)))
    ax_d.set_yticklabels([lbl for _, _, _, lbl in row_specs_k], fontsize=FS_TICK)
    ax_d.set_xticks(np.arange(-0.5, len(ks), 1), minor=True)
    ax_d.set_yticks(np.arange(-0.5, len(row_specs_k), 1), minor=True)
    ax_d.grid(which="minor", color="white", linestyle="-", linewidth=1.05)
    ax_d.tick_params(which="minor", length=0)
    for sep in (1.5, 3.5):
        ax_d.axhline(sep, color="#7A8694", lw=0.75)
    for sp in ax_d.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.70)
    ax_d.set_xlabel("Neighborhood size $k$ ($\\alpha = 10\\%$)", fontsize=FS_LABEL)
    ax_d.set_title("Stability across $k \\in \\{15, 30, 50\\}$", fontsize=FS_TITLE, pad=6.0)
    panel_tag(ax_d, "d", dx=-0.46, dy=1.05)

    p_c = ax_c.get_position()
    cax_c = fig.add_axes([p_c.x1 + 0.015, p_c.y0, 0.016, p_c.height])
    cb_c = fig.colorbar(im_c, cax=cax_c, extend="max")
    style_colorbar(cb_c, "FPR / $\\alpha$", ticks=[0.0, 1.0, 2.0], labelpad=2.5)
    cb_c.ax.axhline(1.0, color=INK, lw=1.05, zorder=10)

    p_d = ax_d.get_position()
    cax_d = fig.add_axes([p_d.x1 + 0.015, p_d.y0, 0.016, p_d.height])
    cb_d = fig.colorbar(im_d, cax=cax_d, extend="max")
    style_colorbar(cb_d, "FPR (%)", ticks=[0, 10, 20], labelpad=2.5)
    cb_d.ax.axhline(10.0, color=INK, lw=1.05, zorder=10)

    # ==================================================================
    # Row 3 (e): Wide Grouped Bar Chart — Primary & Sister-Lineage Stress Tests
    # ==================================================================
    ax_e = fig.add_subplot(outer[2, 0])
    style_open_axes(ax_e, grid_axis="y")
    p15 = pca_df[pca_df["k"] == 15]
    lineages = [
        ("Baron_Pancreas", "ductal", "Baron\nductal"),
        ("HCA_Heart_Nuclei", "Myeloid", "HCA\nMyeloid"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA\nAtrial CM"),
        ("Kang_PBMC", "B", "Kang\nB cells"),
        ("Kang_PBMC", "NK", "Kang\nNK (sister)"),
        ("Kang_PBMC", "CD14+Mono", "Kang\nCD14+Mono"),
    ]
    xl = np.arange(len(lineages))
    wl = 0.34
    aurocs, lodo_fprs = [], []
    for cname, nct, _ in lineages:
        sub = p15[(p15["cohort"] == cname) & (p15["novel_ct"] == nct)]
        aurocs.append(float(sub["auroc_pct"].mean()))
        lodo_fprs.append(float(sub["lodo_fpr_pct"].mean()))

    ax_e.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1)
    ax_e.bar(xl - wl / 2, aurocs, width=wl, color=C_PASS_SOFT, edgecolor=INK, linewidth=0.50, label="Novelty AUROC (%)", zorder=3)
    ax_e.bar(xl + wl / 2, lodo_fprs, width=wl, color=C_PASS, edgecolor=INK, linewidth=0.50, label="Nested LODO FPR (%)", zorder=3)

    ax_e.set_xticks(xl)
    ax_e.set_xticklabels([lbl for _, _, lbl in lineages], fontsize=FS_TICK)
    ax_e.set_ylim(0, 118)
    ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_ylabel("Rate (%)", fontsize=FS_LABEL)
    ax_e.set_title("Primary and sister-lineage stress tests ($k = 15$)", fontsize=FS_TITLE, pad=6.0)
    ax_e.legend(loc="upper right", ncol=2, fontsize=FS_TICK, frameon=False, borderaxespad=0.15)
    panel_tag(ax_e, "e", dx=-0.12, dy=1.06)

    fig.savefig(FIG_DIR / "FigS2_detectors_sensitivity.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "FigS2_detectors_sensitivity.pdf", "FigS2_detectors_sensitivity")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'FigS2_detectors_sensitivity.pdf'}")


if __name__ == "__main__":
    main()
