"""Supplementary Figure S2: Cross-Detector Invariance, Multi-alpha & Multi-k Calibration Matrices, and Sister-Lineage Stress Tests.

Homogeneous 3-row visual layout (each row uses ONE chart type):
  Row 1 (a-b): Grouped bars — Cross-detector scaling invariance (Euclidean k-NN, Cosine k-NN, Diag. Mahalanobis)
               in Baron pancreas (a) and HCA heart (b).
  Row 2 (c-d): Paired heatmaps — Multi-alpha empirical FPR matrix across all 5 cohorts (c) and
               neighborhood size k in {15, 30, 50} stability matrix (d).
  Row 3 (e):   Wide grouped bar chart — Primary and overlapping sister-lineage stress tests (6 held-out lineages).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CBC_FULL_IN,
    INK,
    OI_AMBER,
    OI_BLUE,
    OI_SKY,
    OI_VERMILION,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_colorbar,
    style_open_axes,
    sync_manuscript_copy,
)

CMAP_DIV = LinearSegmentedColormap.from_list(
    "cbc_fpr_supp",
    ["#084594", "#4292C6", "#DCEAF5", "#F8F9FA", "#FDD49E", "#E6550D", "#8B1A1A"],
    N=256,
)


def main() -> None:
    apply_cbc_style()

    df_scale = pd.read_csv(RESULTS_DIR / "paradox_scaling_and_detectors.csv")
    df_int = pd.read_csv(RESULTS_DIR / "integration_tradeoff_summary.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 7.80))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.00, 1.18, 0.88],
        hspace=0.40,
        left=0.135, right=0.975, top=0.955, bottom=0.072,
    )
    gs_r1 = outer[0].subgridspec(1, 2, wspace=0.28)
    gs_r2 = outer[1].subgridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.38)

    det_order = [
        ("euclidean_knn", "Euclidean\n$k$-NN"),
        ("cosine_knn", "Cosine\n$k$-NN"),
        ("diag_mahalanobis", "Diag.\nMahalanobis"),
    ]
    x = np.arange(len(det_order))
    w = 0.24

    def _plot_3det(ax, cohort: str, d_hi: int, n_lo: int, n_hi: int, title: str, tag: str):
        style_open_axes(ax, grid_axis="y")
        ax.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1)
        sub = df_scale[df_scale["cohort"] == cohort]
        per_d = sub.groupby(["detector", "D_ref", "N_ref", "test_donor"], as_index=False)["fpr_known_to_novel_pct"].mean()

        specs = [
            (1, n_lo, OI_AMBER, f"$D = 1, N = {n_lo}$"),
            (1, n_hi, OI_VERMILION, f"$D = 1, N = {n_hi}$"),
            (d_hi, n_hi, OI_BLUE, f"$D = {d_hi}, N = {n_hi}$"),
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
                error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8),
                label=lbl, zorder=3,
            )
            for xi, mv, sv in zip(x + off, means, ses):
                ty = mv + sv + 1.4
                if 7.5 <= ty <= 11.2:
                    ty = 11.3
                ax.text(
                    xi, ty, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.4, color=INK,
                    bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.92), zorder=5,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in det_order], fontsize=7.6)
        ax.set_ylim(0, 76 if cohort == "Baron_Pancreas" else 64)
        ax.set_ylabel("False-positive novelty rate (%)")
        ax.set_title(title, fontsize=8.6)
        ax.legend(loc="upper right" if cohort == "Baron_Pancreas" else "upper left", fontsize=6.6, borderaxespad=0.15)
        panel_tag(ax, tag, dx=-0.18, dy=1.06)

    _plot_3det(fig.add_subplot(gs_r1[0, 0]), "Baron_Pancreas", 3, 200, 1000, "Baron pancreas: detector invariance", "a")
    _plot_3det(fig.add_subplot(gs_r1[0, 1]), "HCA_Heart", 12, 150, 450, "HCA heart: detector invariance", "b")

    # ==================================================================
    # Row 2 (c-d): Paired Calibration Sensitivity Heatmaps
    # ==================================================================
    gs_c = gs_r2[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.08], wspace=0.08)
    ax_c = fig.add_subplot(gs_c[0, 0])
    alphas = [5, 10, 15, 20]
    row_specs_a = [
        ("Baron_Pancreas", "cell_fpr_pct", "Baron (Cell)"),
        ("Baron_Pancreas", "lodo_fpr_pct", "Baron (LODO)"),
        ("HCA_Heart_Nuclei", "cell_fpr_pct", "HCA (Cell)"),
        ("HCA_Heart_Nuclei", "lodo_fpr_pct", "HCA (LODO)"),
        ("Lee2020_Healthy_PBMC", "cell_fpr_pct", "Lee Hlth (Cell)"),
        ("Lee2020_Healthy_PBMC", "lodo_fpr_pct", "Lee Hlth (LODO)"),
        ("Lee2020_Mild_PBMC", "cell_fpr_pct", "Lee Mild (Cell)"),
        ("Lee2020_Mild_PBMC", "lodo_fpr_pct", "Lee Mild (LODO)"),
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

    norm_r = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=2.25)
    im_c = ax_c.imshow(mat_rat, cmap=CMAP_DIV, norm=norm_r, aspect="auto")
    for r_i in range(len(row_specs_a)):
        for c_i in range(len(alphas)):
            val = mat_val[r_i, c_i]
            rat = mat_rat[r_i, c_i]
            txt_col = "white" if (rat >= 1.75 or rat <= 0.28) else INK
            ax_c.text(
                c_i, r_i, f"{val:.1f}",
                ha="center", va="center", fontsize=6.4,
                fontweight="bold" if (r_i % 2 == 1) else "normal",
                color=txt_col,
            )
    ax_c.set_xticks(np.arange(len(alphas)))
    ax_c.set_xticklabels([f"{a}%" for a in alphas], fontsize=7.4)
    ax_c.set_yticks(np.arange(len(row_specs_a)))
    ax_c.set_yticklabels([lbl for _, _, lbl in row_specs_a], fontsize=6.6)
    ax_c.set_xticks(np.arange(-0.5, len(alphas), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(row_specs_a), 1), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=0.95)
    ax_c.tick_params(which="minor", length=0)
    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_c.axhline(sep, color="#7A8694", lw=0.75)
    for sp in ax_c.spines.values():
        sp.set_edgecolor("#BCC5D0")
        sp.set_linewidth(0.65)
    ax_c.set_xlabel("Nominal $\\alpha$", fontsize=7.8)
    ax_c.set_title("Multi-$\\alpha$ empirical FPR (%)", fontsize=8.6, pad=5.0)
    panel_tag(ax_c, "c", dx=-0.34, dy=1.06)

    cax_c = fig.add_subplot(gs_c[0, 1])
    cb_c = fig.colorbar(im_c, cax=cax_c)
    style_colorbar(cb_c, "FPR / $\\alpha$", ticks=[0.0, 1.0, 2.0], labelpad=2.0)
    cb_c.ax.yaxis.label.set_fontsize(7.2)

    # Panel d: Neighborhood size k in {15, 30, 50} Annotated FPR Heatmap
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

    norm_k = TwoSlopeNorm(vmin=0.0, vcenter=10.0, vmax=24.0)
    ax_d.imshow(mat_k, cmap=CMAP_DIV, norm=norm_k, aspect="auto")
    for r_i in range(len(row_specs_k)):
        for c_i in range(len(ks)):
            v = mat_k[r_i, c_i]
            txt_col = "white" if (v >= 17.0 or v <= 2.5) else INK
            ax_d.text(c_i, r_i, f"{v:.1f}%", ha="center", va="center", fontsize=7.0, fontweight="bold" if r_i % 2 == 1 else "normal", color=txt_col)
    ax_d.set_xticks(np.arange(len(ks)))
    ax_d.set_xticklabels([f"$k = {k}$" for k in ks], fontsize=7.4)
    ax_d.set_yticks(np.arange(len(row_specs_k)))
    ax_d.set_yticklabels([lbl for _, _, _, lbl in row_specs_k], fontsize=7.0)
    ax_d.set_xticks(np.arange(-0.5, len(ks), 1), minor=True)
    ax_d.set_yticks(np.arange(-0.5, len(row_specs_k), 1), minor=True)
    ax_d.grid(which="minor", color="white", linestyle="-", linewidth=1.05)
    ax_d.tick_params(which="minor", length=0)
    for sep in (1.5, 3.5):
        ax_d.axhline(sep, color="#7A8694", lw=0.80)
    for sp in ax_d.spines.values():
        sp.set_edgecolor("#BCC5D0")
        sp.set_linewidth(0.65)
    ax_d.set_xlabel("Neighborhood size $k$ (blue $\\leq 10\\%$, red $> 10\\%$)", fontsize=7.6)
    ax_d.set_title("Stability across $k \\in \\{15, 30, 50\\}$", fontsize=8.6, pad=5.0)
    panel_tag(ax_d, "d", dx=-0.30, dy=1.06)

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
        ("Kang_PBMC", "CD14+Mono", "Kang\nCD14+Mono (sister)"),
    ]
    xl = np.arange(len(lineages))
    wl = 0.34
    aurocs, lodo_fprs = [], []
    for cname, nct, _ in lineages:
        sub = p15[(p15["cohort"] == cname) & (p15["novel_ct"] == nct)]
        aurocs.append(float(sub["auroc_pct"].mean()))
        lodo_fprs.append(float(sub["lodo_fpr_pct"].mean()))

    ax_e.axhline(10.0, color=INK, ls="--", lw=0.80, zorder=1)
    ax_e.bar(xl - wl / 2, aurocs, width=wl, color=OI_SKY, edgecolor=INK, linewidth=0.50, label="Novelty AUROC (%)", zorder=3)
    ax_e.bar(xl + wl / 2, lodo_fprs, width=wl, color=OI_BLUE, edgecolor=INK, linewidth=0.50, label="Nested LODO FPR (%)", zorder=3)
    for xi, av, fv in zip(xl, aurocs, lodo_fprs):
        ax_e.text(xi - wl / 2, av + 1.8, f"{av:.0f}%", ha="center", va="bottom", fontsize=6.8, color=INK)
        ty_f = max(fv + 1.8, 11.8) if fv >= 4.5 else fv + 1.8
        ax_e.text(
            xi + wl / 2, ty_f, f"{fv:.1f}%", ha="center", va="bottom", fontsize=6.6, color=INK,
            bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.92), zorder=5,
        )

    ax_e.set_xticks(xl)
    ax_e.set_xticklabels([lbl for _, _, lbl in lineages], fontsize=7.4)
    ax_e.set_ylim(0, 114)
    ax_e.set_yticks([0, 20, 40, 60, 80, 100])
    ax_e.set_ylabel("Percentage (%)")
    ax_e.set_title("Primary and overlapping sister-lineage stress tests ($k = 15$)", fontsize=8.6)
    ax_e.legend(loc="upper right", ncol=2, fontsize=7.0, borderaxespad=0.18)
    panel_tag(ax_e, "e", dx=-0.09, dy=1.06)

    out_pdf = FIG_DIR / "FigS2_detectors_sensitivity.pdf"
    sync_manuscript_copy(fig, out_pdf, "FigS2_detectors_sensitivity")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
