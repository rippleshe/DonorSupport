"""Supplementary Figure S3: Per-Donor Dispersion, Severe COVID-19 Biology, Integration Gaps, and Donor Margin.

Clean 2x2 Elsevier CBC layout (unified 8.0-10.5 pt pure-black Arial, global terracotta / steel-blue /
teal semantic color lock, frameless legends, zero callout boxes):
  a: Full 34-donor paired per-donor FPR dispersion (Cell LOO -> Nested LODO, median & IQR + >15% donor IDs).
  b: Patient-aggregated Severe COVID-19 biological validation (n=4 paired patients: All PBMC inflammation
     and within-CD3D+ T-cell Type-I IFN/ISG scores).
  c: Structural vs. shift-driven low-support gaps before (Unintegrated PCA) vs. after Symphony-LODO alignment.
  d: Empirical donor-count operating margin for D_eff(x) >= 2 across D = 1..10 (HCA heart & Kang PBMC).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CBC_FULL_IN,
    C_AMBER,
    C_FAIL,
    C_GRAY_DARK,
    C_NOVEL,
    C_PASS,
    FS_LABEL,
    FS_TICK,
    FS_TITLE,
    INK,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)


def main() -> None:
    apply_cbc_style()

    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    df_cov = pd.read_csv(RESULTS_DIR / "covid_biological_validation.csv")
    df_mono = pd.read_csv(RESULTS_DIR / "monopoly_summary_all_cohorts.csv")
    df_sel = pd.read_csv(RESULTS_DIR / "monopoly_selective_transfer.csv").set_index("cohort")
    df_bnd = pd.read_csv(RESULTS_DIR / "donor_count_deff_boundary.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.90))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.05, 1.00],
        width_ratios=[1.02, 1.02],
        hspace=0.48, wspace=0.40,
        left=0.145, right=0.975, top=0.875, bottom=0.078,
    )

    # ==================================================================
    # Panel a: Full 34-Donor Per-Donor FPR Dispersion (Cell LOO vs. LODO)
    # ==================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    style_open_axes(ax_a, grid_axis="x")
    ax_a.axvline(10.0, color=INK, ls="--", lw=0.90, zorder=1)

    c10 = df_cal[df_cal["alpha_pct"] == 10]
    cohort_rows = [
        ("Baron_Pancreas", "Baron (4)"),
        ("HCA_Heart_Nuclei", "HCA (14)"),
        ("Lee2020_Healthy_PBMC", "Hlth. (4)"),
        ("Lee2020_Mild_PBMC", "Mild (4)"),
        ("Kang_PBMC", "Kang (8)"),
    ]
    y_pos = np.arange(len(cohort_rows))[::-1]

    for yi, (cname, _) in zip(y_pos, cohort_rows):
        sub = c10[c10["cohort"] == cname].sort_values("lodo_fpr_pct")
        v_cell = sub["cell_fpr_pct"].to_numpy(dtype=float)
        v_lodo = sub["lodo_fpr_pct"].to_numpy(dtype=float)
        d_ids = sub["test_donor"].to_numpy(dtype=str)
        n_d = len(v_lodo)
        offs = np.linspace(-0.22, 0.22, n_d) if n_d > 1 else np.array([0.0])

        for j in range(n_d):
            ax_a.plot([v_cell[j], v_lodo[j]], [yi + offs[j], yi + offs[j]], color="#CBD2D9", lw=0.75, zorder=2)

        ax_a.scatter(
            v_cell, yi + offs, s=20, facecolors="white", edgecolors=C_FAIL,
            linewidths=0.90, zorder=3,
        )
        ax_a.scatter(
            v_lodo, yi + offs, s=22, c=C_PASS, edgecolors=INK,
            linewidths=0.45, zorder=4,
        )

        q25, med, q75 = np.percentile(v_lodo, [25, 50, 75])
        ax_a.plot([q25, q75], [yi - 0.34, yi - 0.34], color=INK, lw=1.6, zorder=4.5)
        ax_a.scatter([med], [yi - 0.34], s=20, marker="|", color=INK, linewidths=1.6, zorder=5)

        for j in range(n_d):
            if v_lodo[j] > 15.0:
                if abs(v_cell[j] - v_lodo[j]) < 8.5 and v_cell[j] > v_lodo[j]:
                    ax_a.text(v_lodo[j] - 1.1, yi + offs[j], d_ids[j], va="center", ha="right", fontsize=FS_TICK, color=INK, zorder=6)
                else:
                    ax_a.text(v_lodo[j] + 1.1, yi + offs[j], d_ids[j], va="center", ha="left", fontsize=FS_TICK, color=INK, zorder=6)

    for sep in (0.5, 1.5, 2.5, 3.5):
        ax_a.axhline(sep, color="#E6EAF0", lw=0.60, zorder=0)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([lbl for _, lbl in cohort_rows], fontsize=FS_TICK)
    ax_a.set_xlim(-0.5, 42.0)
    ax_a.set_ylim(-0.62, 4.55)
    ax_a.set_xticks([0, 10, 20, 30, 40])
    ax_a.set_xlabel("Per-donor FPR / proxy FPR (%) at $\\alpha = 10\\%$", fontsize=FS_LABEL)
    ax_a.set_title("Per-donor FPR across 34 donors", fontsize=FS_TITLE, pad=36.0)
    h_cell = plt.Line2D([], [], color="none", marker="o", ms=4.8, markerfacecolor="white", markeredgecolor=C_FAIL, markeredgewidth=0.95)
    h_lodo = plt.Line2D([], [], color="none", marker="o", ms=4.8, markerfacecolor=C_PASS, markeredgecolor=INK, markeredgewidth=0.45)
    h_iqr = plt.Line2D([], [], color=INK, lw=1.6, marker="|", ms=5.5, markeredgewidth=1.5)
    ax_a.legend(
        handles=[h_cell, h_lodo, h_iqr],
        labels=["Cell LOO", "LODO", "Median & IQR"],
        loc="lower center", bbox_to_anchor=(0.50, 1.03),
        ncol=3, fontsize=FS_TICK, frameon=False,
        handlelength=1.1, handletextpad=0.25, columnspacing=0.60, borderaxespad=0.0,
    )
    panel_tag(ax_a, "a", dx=-0.34, dy=1.22)

    # ==================================================================
    # Panel b: Patient-Aggregated Severe COVID-19 Bio Validation (n = 4)
    # ==================================================================
    gs_b = outer[0, 1].subgridspec(1, 2, wspace=0.46)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    hlth_infl = float(df_cov[(df_cov["cohort"] == "Lee2020_Healthy_Ref") & (df_cov["stratum"] == "All_PBMC")]["infl_mean"].mean())
    hlth_t_isg = float(df_cov[(df_cov["cohort"] == "Lee2020_Healthy_Ref") & (df_cov["stratum"] == "T_cell")]["isg_mean"].mean())

    patients = ["SW103", "SW117", "SW118", "SW119"]
    p_markers = ["o", "s", "^", "D"]
    p_cols = [C_PASS, C_NOVEL, C_AMBER, C_FAIL]

    def _plot_paired_bio(ax, stratum: str, col: str, hlth_ref: float, ylabel: str, title: str) -> None:
        style_open_axes(ax, grid_axis="y")
        ax.axhline(hlth_ref, color=C_GRAY_DARK, ls="--", lw=0.95, zorder=1)
        sub_s = df_cov[(df_cov["cohort"] == "Lee2020_Severe_COVID19") & (df_cov["stratum"] == stratum)]
        u_vals, f_vals = [], []
        for pat, mk, col_p in zip(patients, p_markers, p_cols):
            vu = float(sub_s[(sub_s["patient"] == pat) & (sub_s["group"] == "Unflagged_Q1_Q3")][col].iloc[0])
            vf = float(sub_s[(sub_s["patient"] == pat) & (sub_s["group"] == "Flagged_Q2_Q4")][col].iloc[0])
            u_vals.append(vu)
            f_vals.append(vf)
            ax.plot([0, 1], [vu, vf], color=col_p, lw=1.40, alpha=0.90, zorder=2.5)
            ax.scatter([0], [vu], s=28, marker=mk, facecolors="white", edgecolors=col_p, linewidths=1.0, zorder=3.5)
            ax.scatter([1], [vf], s=30, marker=mk, c=col_p, edgecolors=INK, linewidths=0.45, zorder=4)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Unflagged", "Flagged"], fontsize=FS_TICK)
        ax.set_xlim(-0.28, 1.28)
        ax.set_ylabel(ylabel, fontsize=FS_LABEL)
        ax.set_title(title, fontsize=FS_TITLE, pad=36.0)
        y_top = max(max(f_vals), max(u_vals)) * 1.18
        ax.set_ylim(0, y_top)

    _plot_paired_bio(ax_b1, "All_PBMC", "infl_mean", hlth_infl, "Inflammation score", "All PBMC (unfiltered)")
    _plot_paired_bio(ax_b2, "T_cell", "isg_mean", hlth_t_isg, "IFN / ISG score", "$\\mathit{CD3D}^+$ T cells")

    h_pats = [
        plt.Line2D([], [], color=c, marker=m, ms=4.8, lw=1.2, markerfacecolor=c, markeredgecolor=INK, markeredgewidth=0.4, label=p)
        for p, m, c in zip(patients, p_markers, p_cols)
    ]
    h_ref = plt.Line2D([], [], color=C_GRAY_DARK, ls="--", lw=1.0, label="Healthy")
    p_b1 = ax_b1.get_position()
    p_b2 = ax_b2.get_position()
    fig.legend(
        handles=h_pats + [h_ref],
        loc="lower center", bbox_to_anchor=((p_b1.x0 + p_b2.x1) / 2.0, p_b1.y1 + 0.004),
        ncol=3, fontsize=FS_TICK, frameon=False,
        handlelength=1.15, handletextpad=0.25, columnspacing=0.65,
    )
    panel_tag(ax_b1, "b", dx=-0.56, dy=1.22)

    # ==================================================================
    # Panel c: Low Donor Support Before vs. After Symphony-LODO Alignment
    # ==================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    style_open_axes(ax_c, grid_axis="x")

    nuc_pca = float(df_sel.loc["HCA_Heart_Nuclei", "pct_unsupported_pca"])
    nuc_sym = float(df_sel.loc["HCA_Heart_Nuclei", "pct_unsupported_symphony"])

    bar_specs = [
        ("Baron: Acinar", float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "acinar")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "acinar")]["symphony_pct_below_deff2"].iloc[0])),
        ("Baron: Endothelial", float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "endothelial")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "endothelial")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA: Endothelial", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Endothelial")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Endothelial")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA: Lymphoid", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Lymphoid")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Lymphoid")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA: Vent. CM", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Ventricular_Cardiomyocyte")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Ventricular_Cardiomyocyte")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA nuclei (all)", nuc_pca, nuc_sym),
    ]

    yc = np.arange(len(bar_specs))[::-1].astype(float)
    hc = 0.34
    for i, (yi, (_, v_pca, v_sym)) in enumerate(zip(yc, bar_specs)):
        ax_c.barh(yi + hc / 2, v_pca, height=hc, color=C_FAIL, edgecolor=INK, linewidth=0.55, label="Unintegrated PCA" if i == 0 else None, zorder=3)
        ax_c.barh(yi - hc / 2, v_sym, height=hc, color=C_PASS, edgecolor=INK, linewidth=0.55, label="Symphony-LODO" if i == 0 else None, zorder=3)

    ax_c.axhline(1.5, color=INK, ls="--", lw=0.75, zorder=1.5)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([b[0] for b in bar_specs], fontsize=FS_TICK)
    ax_c.set_xlim(0, 105)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Cells with $D_{\\mathrm{eff}}(x) < 2$ (%)", fontsize=FS_LABEL)
    ax_c.set_title("Low donor support: PCA vs. Symphony", fontsize=FS_TITLE, pad=7.0)
    ax_c.legend(loc="lower right", fontsize=FS_TICK, frameon=False, borderaxespad=0.20, handlelength=1.25)
    panel_tag(ax_c, "c", dx=-0.34, dy=1.06)

    # ==================================================================
    # Panel d: Empirical Donor Margin for D_eff(x) >= 2 (D = 1..10)
    # ==================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    style_open_axes(ax_d, grid_axis="y")

    d_cats = [1, 2, 3, 4, 6, 10]
    xd = np.arange(len(d_cats))
    wd = 0.36

    hca_m, kang_m = [], []
    for dv in d_cats:
        sh = df_bnd[(df_bnd["cohort"] == "HCA_Heart_Nuclei") & (df_bnd["D_ref"] == dv)].groupby("test_donor")["pct_pass_deff2"].mean()
        sk = df_bnd[(df_bnd["cohort"] == "Kang_PBMC") & (df_bnd["D_ref"] == dv)].groupby("test_donor")["pct_pass_deff2"].mean()
        hca_m.append(float(sh.mean()) if len(sh) > 0 else np.nan)
        kang_m.append(float(sk.mean()) if len(sk) > 0 else np.nan)

    for i, (hv, kv) in enumerate(zip(hca_m, kang_m)):
        if not np.isnan(hv):
            ax_d.bar(i - wd / 2, hv, width=wd, color=C_PASS, edgecolor=INK, linewidth=0.55, label="HCA heart" if i == 2 else None, zorder=3)
        if not np.isnan(kv):
            ax_d.bar(i + wd / 2, kv, width=wd, color=C_NOVEL, edgecolor=INK, linewidth=0.55, label="Kang PBMC" if i == 2 else None, zorder=3)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([str(d) for d in d_cats], fontsize=FS_TICK)
    ax_d.set_xlim(-0.55, 5.55)
    ax_d.set_ylim(0, 118)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Reference donors $D$", fontsize=FS_LABEL)
    ax_d.set_ylabel("Cells $D_{\\mathrm{eff}}(x) \\geq 2$ (%)", fontsize=FS_LABEL)
    ax_d.set_title("Empirical donor margin for $D_{\\mathrm{eff}} \\geq 2$", fontsize=FS_TITLE, pad=7.0)
    ax_d.legend(loc="upper left", fontsize=FS_TICK, frameon=False, handlelength=1.25, handletextpad=0.35, labelspacing=0.25)
    panel_tag(ax_d, "d", dx=-0.24, dy=1.06)

    fig.savefig(FIG_DIR / "FigS3_deployment_diagnostics.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "FigS3_deployment_diagnostics.pdf", "FigS3_deployment_diagnostics")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'FigS3_deployment_diagnostics.pdf'}")


if __name__ == "__main__":
    main()
