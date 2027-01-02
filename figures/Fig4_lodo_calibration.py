"""Figure 4: Nested LODO Calibration Across 34 Donors, Severe COVID-19 Shift, and 7-8x Scaling Stability.

100% homogeneous two-row FPR% calibration architecture (zero mixed chart types, identical cohort
ordering across both rows, strict global semantic color lock: Terracotta = Cell LOO, Cool Gray =
Split-Cell 80/20, Deep Steel Blue = Nested LODO, Muted Teal = LODO QC-filtered):
  Top Row (a):    34-donor FPR at alpha = 10% across all five cohorts (mean +/- SE + per-donor dots)
                  paired on the right with Severe COVID-19 shift (unfiltered vs. QC-filtered LODO).
  Bottom Row (b): Full-width three-way refit-PCA 7-8x scaling stability across the exact same five
                  cohorts (bars = 7-8x grown FPR; open circles = 1x starting FPR).
  (Baron human4 four-quadrant plane appears in Graphical Abstract and Supplementary Fig. S1d;
   empirical donor margin D = 1..10 appears in Supplementary Fig. S3d.)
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
    C_FAIL,
    C_GRAY_MID,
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
    df_dec = pd.read_csv(RESULTS_DIR / "deconfounding_stratified_checks.csv")
    df_stab = pd.read_csv(RESULTS_DIR / "scaling_stability_cell_vs_lodo.csv")
    df_plt = pd.read_csv(RESULTS_DIR / "covid_platelet_qc_audit.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.20))
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.05, 1.00],
        hspace=0.46,
        left=0.088, right=0.985, top=0.865, bottom=0.100,
    )
    gs_top = outer[0].subgridspec(1, 2, width_ratios=[3.85, 2.05], wspace=0.25)

    # ==================================================================
    # Top Row (a): 34-Donor Paired FPR + Paired Patient COVID-19 QC Shift
    # ==================================================================
    ax_a1 = fig.add_subplot(gs_top[0, 0])
    ax_a2 = fig.add_subplot(gs_top[0, 1])
    style_open_axes(ax_a1, grid_axis="y")
    style_open_axes(ax_a2, grid_axis="y")

    cal10 = df_cal[df_cal["alpha_pct"] == 10]
    sev_df = df_dec[df_dec["check_name"] == "Lee2020_Healthy_to_Severe"].set_index("donor")
    plt_def = df_plt[df_plt["analysis"] == "PlateletFiltered_Default_PCA"]
    plt_hlth_vals = plt_def[plt_def["group"].str.startswith("Healthy_LODO_")]["flag_rate_pct"].to_numpy(dtype=float)

    cohorts_a = [
        ("Baron_Pancreas", "Baron\n($D_{\\mathrm{tot}} = 4$)"),
        ("HCA_Heart_Nuclei", "HCA heart\n($D_{\\mathrm{tot}} = 14$)"),
        ("Lee2020_Healthy_PBMC", "Lee Healthy\n($D_{\\mathrm{tot}} = 4$)"),
        ("Lee2020_Mild_PBMC", "Lee Mild\n($D_{\\mathrm{tot}} = 4$)"),
        ("Kang_PBMC", "Kang PBMC\n($D_{\\mathrm{tot}} = 8$)"),
    ]
    x1 = np.arange(len(cohorts_a))
    w1 = 0.34
    l_nom = ax_a1.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1)

    cell_means, cell_ses, lodo_means, lodo_ses = [], [], [], []
    for c_i, (cname, _) in enumerate(cohorts_a):
        sub_c = cal10[cal10["cohort"] == cname].sort_values("lodo_fpr_pct")
        vc = sub_c["cell_fpr_pct"].to_numpy(dtype=float)
        vl = sub_c["lodo_fpr_pct"].to_numpy(dtype=float)
        cell_means.append(float(np.mean(vc)))
        cell_ses.append(float(np.std(vc, ddof=1) / np.sqrt(vc.size)) if vc.size > 1 else 0.0)
        lodo_means.append(float(np.mean(vl)))
        lodo_ses.append(float(np.std(vl, ddof=1) / np.sqrt(vl.size)) if vl.size > 1 else 0.0)

        offs = np.linspace(-0.075, 0.075, vc.size) if vc.size > 1 else np.array([0.0])
        xc = c_i - 0.5 * w1 + offs
        xl = c_i + 0.5 * w1 + offs
        for x0, y0, x1p, y1p in zip(xc, vc, xl, vl):
            ax_a1.plot([x0, x1p], [y0, y1p], color="#9AA5B4", lw=0.60, alpha=0.72, zorder=3.6)
        ax_a1.scatter(xc, vc, s=12.5, c="white", edgecolors=INK, linewidths=0.55, alpha=0.94, zorder=4.2)
        ax_a1.scatter(xl, vl, s=12.5, c="white", edgecolors=INK, linewidths=0.55, alpha=0.94, zorder=4.2)

    bar_cell = ax_a1.bar(
        x1 - 0.5 * w1, cell_means, width=w1, yerr=cell_ses,
        color=C_FAIL, edgecolor=INK, linewidth=0.55, alpha=0.88,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
        label="Cell LOO", zorder=3,
    )
    bar_lodo = ax_a1.bar(
        x1 + 0.5 * w1, lodo_means, width=w1, yerr=lodo_ses,
        color=C_PASS, edgecolor=INK, linewidth=0.55, alpha=0.88,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
        label="Nested LODO", zorder=3,
    )

    ax_a1.set_xticks(x1)
    ax_a1.set_xticklabels([lbl for _, lbl in cohorts_a], fontsize=FS_TICK)
    ax_a1.set_xlim(-0.52, 4.52)
    ax_a1.set_ylim(0, 36.0)
    ax_a1.set_yticks([0, 10, 20, 30])
    ax_a1.set_ylabel("Known-cell / proxy FPR (%)", fontsize=FS_LABEL)
    ax_a1.set_title("Cross-donor calibration across all 34 donors ($\\alpha = 10\\%$)", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_a1, "a", dx=-0.13, dy=1.08)

    # Panel a right: Paired per-patient COVID-19 shift before/after QC filtering + QC-filtered Healthy LODO
    ax_a2.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1.5)
    sev_pats = ["SW103", "SW117", "SW118", "SW119"]
    sev_raw = np.array([float(sev_df.loc[p, "lodo_flag_pct"]) for p in sev_pats], dtype=float)
    sev_qc = np.array([
        float(plt_def[plt_def["group"] == f"Severe_Clean_{p}"]["flag_rate_pct"].iloc[0])
        for p in sev_pats
    ], dtype=float)

    # Healthy (QC-filtered LODO, n=4) at x=0
    h_offs = np.linspace(-0.08, 0.08, plt_hlth_vals.size)
    h_ord = np.argsort(plt_hlth_vals)
    ax_a2.scatter(
        0.0 + h_offs, plt_hlth_vals[h_ord], s=26, c=C_NOVEL,
        edgecolors=INK, linewidths=0.55, zorder=4.2,
    )
    med_h = float(np.median(plt_hlth_vals))
    ax_a2.plot([-0.20, 0.20], [med_h, med_h], color=INK, lw=1.7, zorder=4.5)

    # Severe (Raw LODO -> QC-filtered LODO, n=4 paired patients) at x=1 -> x=2
    for pat, y_r, y_q in zip(sev_pats, sev_raw, sev_qc):
        ax_a2.plot([1.0, 2.0], [y_r, y_q], color="#5A6577", lw=1.05, alpha=0.85, zorder=3.2)
    ax_a2.scatter(
        np.full(len(sev_pats), 1.0), sev_raw, s=26, c=C_PASS,
        edgecolors=INK, linewidths=0.55, zorder=4.2,
    )
    h_qc = ax_a2.scatter(
        np.full(len(sev_pats), 2.0), sev_qc, s=28, c=C_NOVEL,
        edgecolors=INK, linewidths=0.55, zorder=4.4,
    )
    med_r = float(np.median(sev_raw))
    med_q = float(np.median(sev_qc))
    ax_a2.plot([0.82, 1.18], [med_r, med_r], color=INK, lw=1.7, zorder=4.5)
    ax_a2.plot([1.82, 2.18], [med_q, med_q], color=INK, lw=1.7, zorder=4.5)
    ax_a2.text(2.07, float(sev_qc[sev_pats.index("SW119")]) + 1.5, "SW119", ha="left", va="center", fontsize=FS_TICK, color=INK)

    ax_a2.set_xticks([0.0, 1.0, 2.0])
    ax_a2.set_xticklabels(["Healthy\n(QC)", "Severe\n(Raw)", "Severe\n(QC)"], fontsize=FS_TICK)
    ax_a2.set_xlim(-0.42, 2.56)
    ax_a2.set_ylim(0, 102.0)
    ax_a2.set_yticks([0, 25, 50, 75, 100])
    ax_a2.set_ylabel("Flagged (%)", fontsize=FS_LABEL, labelpad=2.5)
    ax_a2.set_title("Per-patient COVID-19 shift", fontsize=FS_TITLE, pad=7.0)

    # Single unified frameless legend across top of figure for Row a
    h_med = plt.Line2D([], [], color=INK, lw=1.7)
    fig.legend(
        handles=[bar_cell, bar_lodo, h_qc, h_med, l_nom],
        labels=["Cell LOO", "Nested LODO", "LODO (QC-filtered)", "Median", "10% nominal"],
        loc="upper center", bbox_to_anchor=(0.535, 0.980),
        ncol=5, fontsize=FS_TICK, frameon=False,
        columnspacing=0.95, handlelength=1.20, handletextpad=0.30,
    )

    # ==================================================================
    # Bottom Row (b): Full-Width Refit-PCA 7-8x Scaling Stability
    # ==================================================================
    ax_b = fig.add_subplot(outer[1, 0])
    style_open_axes(ax_b, grid_axis="y")
    ax_b.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1.5)

    stab_cohorts = [
        ("Baron_Pancreas", "Baron\n($D_{\\mathrm{ref}} = 3$)"),
        ("HCA_Heart_Nuclei", "HCA heart\n($D_{\\mathrm{ref}} = 10$)"),
        ("Lee2020_Healthy_PBMC", "Lee Healthy\n($D_{\\mathrm{ref}} = 3$)"),
        ("Lee2020_Mild_PBMC", "Lee Mild\n($D_{\\mathrm{ref}} = 3$)"),
        ("Kang_PBMC", "Kang PBMC\n($D_{\\mathrm{ref}} = 6$)"),
    ]
    method_specs = [
        ("cell_fpr_pct", C_FAIL, "Cell LOO (7–8$\\times$)"),
        ("split_cell_fpr_pct", C_GRAY_MID, "Split-Cell 80/20 (7–8$\\times$)"),
        ("lodo_fpr_pct", C_PASS, "Nested LODO (7–8$\\times$)"),
    ]
    xb = np.arange(len(stab_cohorts), dtype=float)
    wb = 0.24

    for m_i, (col, col_c, lbl) in enumerate(method_specs):
        v_los, v_his = [], []
        for cname, _ in stab_cohorts:
            sub = df_stab[df_stab["cohort"] == cname]
            per_d = sub.groupby(["N_ref", "test_donor"], as_index=False)[col].mean()
            agg = per_d.groupby("N_ref", as_index=False)[col].mean().sort_values("N_ref")
            v_los.append(float(agg.iloc[0][col]))
            v_his.append(float(agg.iloc[-1][col]))

        xpos = xb + (m_i - 1) * wb
        ax_b.bar(xpos, v_his, width=wb, color=col_c, edgecolor=INK, linewidth=0.55, alpha=0.90, label=lbl, zorder=3)
        for xi, vlo, vhi in zip(xpos, v_los, v_his):
            if abs(vhi - vlo) > 0.5:
                ax_b.plot([xi, xi], [vlo, vhi], color=INK, lw=0.75, alpha=0.75, zorder=4)
            ax_b.scatter(xi, vlo, s=28, facecolors="white", edgecolors=INK, linewidths=0.85, zorder=5)

    h_b, l_b = ax_b.get_legend_handles_labels()
    h_b.append(plt.Line2D([], [], color="none", marker="o", ms=5.2, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.90))
    l_b.append("Open circle = $1\\times$ $N_{\\mathrm{ref}}$")

    ax_b.legend(
        handles=h_b, labels=l_b,
        loc="upper right", ncol=2, fontsize=FS_TICK, frameon=False,
        columnspacing=1.10, handlelength=1.25, handletextpad=0.32, labelspacing=0.28,
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in stab_cohorts], fontsize=FS_TICK)
    ax_b.set_xlim(-0.52, 4.55)
    ax_b.set_ylim(0, 26.5)
    ax_b.set_yticks([0, 5, 10, 15, 20, 25])
    ax_b.set_ylabel("Known-cell / proxy FPR (%)", fontsize=FS_LABEL)
    ax_b.set_title("Refit-PCA 7–8$\\times$ reference scaling stability at fixed $D_{\\mathrm{ref}}$ ($\\alpha = 10\\%$)", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_b, "b", dx=-0.085, dy=1.08)

    fig.savefig(FIG_DIR / "Fig4_lodo_calibration.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "Fig4_lodo_calibration.pdf", "Fig4_lodo_calibration")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'Fig4_lodo_calibration.pdf'}")


if __name__ == "__main__":
    main()
