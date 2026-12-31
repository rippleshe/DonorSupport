"""Supplementary Figure S2: Cross-Detector Invariance, k Sensitivity Matrix, and Sister-Lineage Stress Tests.

Design (ZERO line charts; standardized FPR terminology; y-ticks capped strictly at 100%):
  a: Baron pancreas (4 donors) 3-detector invariance grouped bars (with exact closed-form LOO Mahalanobis).
  b: HCA heart (14 donors) 3-detector invariance grouped bars.
  c: Neighborhood size k in {15, 30, 50} annotated FPR heatmap (Cell-Level vs Nested LODO across 3 organs).
  d: Primary & overlapping sister-lineage stress test grouped bars (6 held-out lineages).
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
    style_open_axes,
    sync_manuscript_copy,
)

CMAP_FPR = LinearSegmentedColormap.from_list(
    "cbc_fpr_supp",
    ["#084594", "#4292C6", "#DCEAF5", "#F8F9FA", "#FDD49E", "#E6550D", "#8B1A1A"],
    N=256,
)


def main() -> None:
    apply_cbc_style()

    df_scale = pd.read_csv(RESULTS_DIR / "paradox_scaling_and_detectors.csv")
    df_int = pd.read_csv(RESULTS_DIR / "integration_tradeoff_summary.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.40))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        wspace=0.30, hspace=0.44,
        left=0.132, right=0.985, top=0.935, bottom=0.105,
    )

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
        ax.set_title(title)
        ax.legend(loc="upper right" if cohort == "Baron_Pancreas" else "upper left", fontsize=6.8, borderaxespad=0.15)
        panel_tag(ax, tag, dx=-0.17, dy=1.06)

    ax_a = fig.add_subplot(gs[0, 0])
    _plot_3det(ax_a, "Baron_Pancreas", 3, 200, 1000, "Baron pancreas: detector invariance", "a")

    ax_b = fig.add_subplot(gs[0, 1])
    _plot_3det(ax_b, "HCA_Heart", 12, 150, 450, "HCA heart: detector invariance", "b")

    # Panel c: Neighborhood size k in {15, 30, 50} Annotated FPR Heatmap
    ax_c = fig.add_subplot(gs[1, 0])
    pca_df = df_int[df_int["embedding"] == "Unintegrated_PCA"]
    ks = [15, 30, 50]
    row_specs = [
        ("Baron_Pancreas", "ductal", "cell_fpr_pct", "Baron (Cell)"),
        ("Baron_Pancreas", "ductal", "lodo_fpr_pct", "Baron (LODO)"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "cell_fpr_pct", "HCA (Cell)"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "lodo_fpr_pct", "HCA (LODO)"),
        ("Kang_PBMC", "B", "cell_fpr_pct", "Kang (Cell)"),
        ("Kang_PBMC", "B", "lodo_fpr_pct", "Kang (LODO)"),
    ]
    mat = np.zeros((len(row_specs), len(ks)), dtype=float)
    for r_i, (cname, nct, col, _) in enumerate(row_specs):
        sub = pca_df[(pca_df["cohort"] == cname) & (pca_df["novel_ct"] == nct)]
        for c_i, kv in enumerate(ks):
            mat[r_i, c_i] = float(sub[sub["k"] == kv][col].mean())

    norm_k = TwoSlopeNorm(vmin=0.0, vcenter=10.0, vmax=24.0)
    ax_c.imshow(mat, cmap=CMAP_FPR, norm=norm_k, aspect="auto")
    for r_i in range(len(row_specs)):
        for c_i in range(len(ks)):
            v = mat[r_i, c_i]
            txt_col = "white" if (v >= 17.0 or v <= 2.5) else INK
            ax_c.text(c_i, r_i, f"{v:.1f}%", ha="center", va="center", fontsize=7.2, fontweight="bold" if r_i % 2 == 1 else "normal", color=txt_col)
    ax_c.set_xticks(np.arange(len(ks)))
    ax_c.set_xticklabels([f"$k = {k}$" for k in ks], fontsize=7.6)
    ax_c.set_yticks(np.arange(len(row_specs)))
    ax_c.set_yticklabels([lbl for _, _, _, lbl in row_specs], fontsize=7.3)
    ax_c.set_xticks(np.arange(-0.5, len(ks), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(row_specs), 1), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
    ax_c.tick_params(which="minor", length=0)
    for sep in (1.5, 3.5):
        ax_c.axhline(sep, color=INK, lw=0.85)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.70)
    ax_c.set_xlabel("Neighborhood size $k$ (blue $\\leq 10\\%$, red $> 10\\%$)")
    ax_c.set_title("Stability across $k \\in \\{15, 30, 50\\}$", fontsize=8.8)
    panel_tag(ax_c, "c", dx=-0.30, dy=1.06)

    # Panel d: Primary & sister-lineage stress test (y-ticks capped strictly at 100%!)
    ax_d = fig.add_subplot(gs[1, 1])
    style_open_axes(ax_d, grid_axis="y")
    p15 = pca_df[pca_df["k"] == 15]
    lineages = [
        ("Baron_Pancreas", "ductal", "Baron\nductal"),
        ("HCA_Heart_Nuclei", "Myeloid", "HCA\nMyeloid"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA\nAtrial CM"),
        ("Kang_PBMC", "B", "Kang\nB"),
        ("Kang_PBMC", "NK", "Kang\nNK"),
        ("Kang_PBMC", "CD14+Mono", "Kang\nCD14+Mono"),
    ]
    xl = np.arange(len(lineages))
    wl = 0.36
    aurocs, lodo_fprs = [], []
    for cname, nct, _ in lineages:
        sub = p15[(p15["cohort"] == cname) & (p15["novel_ct"] == nct)]
        aurocs.append(float(sub["auroc_pct"].mean()))
        lodo_fprs.append(float(sub["lodo_fpr_pct"].mean()))

    ax_d.axhline(10.0, color=INK, ls="--", lw=0.80, zorder=1)
    ax_d.bar(xl - wl / 2, aurocs, width=wl, color=OI_SKY, edgecolor=INK, linewidth=0.50, label="Novelty AUROC (%)", zorder=3)
    ax_d.bar(xl + wl / 2, lodo_fprs, width=wl, color=OI_BLUE, edgecolor=INK, linewidth=0.50, label="Nested LODO FPR (%)", zorder=3)
    for xi, av, fv in zip(xl, aurocs, lodo_fprs):
        ax_d.text(xi - wl / 2, av + 1.5, f"{av:.0f}", ha="center", va="bottom", fontsize=6.4, color=INK)
        ty_f = max(fv + 1.4, 11.4) if fv >= 4.5 else fv + 1.4
        ax_d.text(
            xi + wl / 2 + 0.04, ty_f, f"{fv:.1f}", ha="center", va="bottom", fontsize=5.9, color=INK,
            bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.92), zorder=5,
        )

    ax_d.set_xticks(xl)
    ax_d.set_xticklabels([lbl for _, _, lbl in lineages], fontsize=6.5)
    ax_d.set_ylim(0, 114)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_ylabel("Percentage (%)")
    ax_d.set_title("Primary & sister-lineage stress test ($k = 15$)", fontsize=8.8)
    ax_d.legend(loc="upper right", fontsize=6.6, borderaxespad=0.15)
    panel_tag(ax_d, "d", dx=-0.17, dy=1.06)

    out_pdf = FIG_DIR / "FigS2_detectors_sensitivity.pdf"
    sync_manuscript_copy(fig, out_pdf, "FigS2_detectors_sensitivity")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
