"""Figure 4: Four-Quadrant Triage, 34-Donor Calibration + COVID-19 Shift, Scaling Stability, and Donor Margin.

Clean 2x2 publication architecture (strict 8.0-10.5 pt unified typography, zero arrows, zero callout boxes,
zero pastel background fills, zero bar-top number clutter, crisp frameless legends):
  a: Four-quadrant triage plane on Baron human4 (pure white background, crisp Q1-Q4 corner tags, unified legend).
  b: Dual-scale calibration summary at alpha = 10% (left: 34-donor FPR; right: Severe COVID-19 shift with
     dedicated third bar for platelet/low-UMI-filtered LODO).
  c: Three-way refit-PCA 7-8x scaling stability across the exact same 5 cohorts (bars = 7-8x, open circles = 1x).
  d: Donor-count operating margin for D_eff(x) >= 2 across D = 1, 2, 3, 4, 6, 10 (pure white background, clean bars).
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
    FS_LABEL,
    FS_TICK,
    FS_TITLE,
    INK,
    OI_AMBER,
    OI_BLUE,
    OI_TEAL,
    OI_VERMILION,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)


def main() -> None:
    apply_cbc_style()

    df_plane = pd.read_csv(RESULTS_DIR / "viz_two_axis_decision_plane.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    df_dec = pd.read_csv(RESULTS_DIR / "deconfounding_stratified_checks.csv")
    df_stab = pd.read_csv(RESULTS_DIR / "scaling_stability_cell_vs_lodo.csv")
    df_bnd = pd.read_csv(RESULTS_DIR / "donor_count_deff_boundary.csv")
    df_plt = pd.read_csv(RESULTS_DIR / "covid_platelet_qc_audit.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 7.00))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.96, 1.32], wspace=0.25,
        left=0.088, right=0.985, top=0.848, bottom=0.550,
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.34, 0.92], wspace=0.28,
        left=0.088, right=0.985, top=0.412, bottom=0.092,
    )

    # ==================================================================
    # Panel a: Four-Quadrant Decision Plane (Pure White, Unified Legend, Q1-Q4 Only)
    # ==================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    style_open_axes(ax_a, grid_axis=None)

    sub_p = df_plane[
        (df_plane["cohort"] == "Baron_Pancreas")
        & (df_plane["embedding"] == "Unintegrated_PCA")
        & (df_plane["test_donor"] == "human4")
    ]
    q_cell = float(sub_p["q_cell"].iloc[0])
    q_lodo = float(sub_p["q_lodo"].iloc[0])
    known = sub_p[sub_p["is_novel"] == 0]
    novel = sub_p[sub_p["is_novel"] == 1]

    sc_kn = ax_a.scatter(
        known["d_eff"], known["anomaly_score"],
        s=9, c="#8BA7C2", alpha=0.52, linewidths=0, rasterized=True,
        label="Held-out known", zorder=2,
    )
    sc_nv = ax_a.scatter(
        novel["d_eff"], novel["anomaly_score"],
        s=15, marker="^", c=OI_TEAL, edgecolors=INK, linewidths=0.30, alpha=0.86, rasterized=True,
        label="Unseen ductal", zorder=3,
    )

    l_sup = ax_a.axvline(2.0, color=INK, ls="--", lw=1.00, label="$D_{\\mathrm{eff}} = 2$", zorder=4)
    l_cel = ax_a.axhline(q_cell, color=OI_VERMILION, ls=":", lw=1.35, label="Cell $q_{90}$", zorder=4)
    l_lod = ax_a.axhline(q_lodo, color=OI_BLUE, ls="-", lw=1.45, label="LODO $q_{90}$", zorder=4)

    # Minimal clean 2-character quadrant identifiers tucked into corners
    q_bg = dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.85)
    ax_a.text(1.03, 24.4, "Q4", ha="left", va="top", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)
    ax_a.text(2.97, 24.4, "Q2", ha="right", va="top", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)
    ax_a.text(1.03, 7.45, "Q3", ha="left", va="bottom", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)
    ax_a.text(2.97, 7.45, "Q1", ha="right", va="bottom", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)

    ax_a.set_xlim(0.95, 3.05)
    ax_a.set_ylim(7.0, 25.0)
    ax_a.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_a.set_yticks([10, 15, 20, 25])
    ax_a.set_xlabel("Local effective donor support $D_{\\mathrm{eff}}(x)$", fontsize=FS_LABEL)
    ax_a.set_ylabel("30D $k$-NN anomaly score $s(x)$", fontsize=FS_LABEL)
    ax_a.set_title("Four-quadrant triage (Baron human4)", fontsize=FS_TITLE, pad=36.0)
    ax_a.legend(
        handles=[sc_kn, sc_nv, l_lod, l_cel, l_sup],
        loc="lower center", bbox_to_anchor=(0.48, 1.015),
        ncol=3, fontsize=FS_TICK, frameon=False,
        columnspacing=0.65, handlelength=1.15, handletextpad=0.28, labelspacing=0.22,
    )
    panel_tag(ax_a, "a", dx=-0.20, dy=1.24)

    # ==================================================================
    # Panel b: Dual-Scale 34-Donor FPR (Left) + Severe COVID-19 Shift (Right)
    # ==================================================================
    gs_b = gs_top[0, 1].subgridspec(1, 2, width_ratios=[4.3, 1.65], wspace=0.34)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    style_open_axes(ax_b1, grid_axis="y")
    style_open_axes(ax_b2, grid_axis="y")

    cal10 = df_cal[df_cal["alpha_pct"] == 10]
    sev_df = df_dec[df_dec["check_name"] == "Lee2020_Healthy_to_Severe"]
    plt_clean_df = df_plt[(df_plt["analysis"] == "PlateletFiltered_Default_PCA") & (df_plt["group"].str.startswith("Severe_Clean_"))]
    plt_clean_vals = plt_clean_df["flag_rate_pct"].to_numpy(dtype=float)

    cohorts_b = [
        ("Baron_Pancreas", "Baron"),
        ("HCA_Heart_Nuclei", "HCA"),
        ("Lee2020_Healthy_PBMC", "Hlth."),
        ("Lee2020_Mild_PBMC", "Mild"),
        ("Kang_PBMC", "Kang"),
    ]
    x1 = np.arange(len(cohorts_b))
    w1 = 0.36
    l_nom = ax_b1.axhline(10.0, color=INK, ls="--", lw=0.85, label="Nominal / Healthy", zorder=1)

    b_handles = []
    for m_i, (col_cal, color, lbl) in enumerate([
        ("cell_fpr_pct", OI_VERMILION, "Cell LOO"),
        ("lodo_fpr_pct", OI_BLUE, "Nested LODO"),
    ]):
        means, ses = [], []
        for c_i, (cname, _) in enumerate(cohorts_b):
            sub_c = cal10[cal10["cohort"] == cname]
            vals = sub_c[col_cal].to_numpy(dtype=float)
            means.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0)
            xpos = c_i + (m_i - 0.5) * w1
            offsets = np.linspace(-0.08, 0.08, vals.size) if vals.size > 1 else np.array([0.0])
            x_pts = np.empty_like(vals)
            x_pts[np.argsort(vals)] = xpos + offsets
            ax_b1.scatter(
                x_pts, vals, s=11.0, c="white", edgecolors=INK,
                linewidths=0.55, alpha=0.92, zorder=4.2,
            )

        bar_h = ax_b1.bar(
            x1 + (m_i - 0.5) * w1, means, width=w1, yerr=ses,
            color=color, edgecolor=INK, linewidth=0.55, alpha=0.88,
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8),
            label=lbl, zorder=3,
        )
        b_handles.append(bar_h)

    ax_b1.set_xticks(x1)
    ax_b1.set_xticklabels([lbl for _, lbl in cohorts_b], fontsize=FS_TICK)
    ax_b1.set_xlim(-0.52, 4.52)
    ax_b1.set_ylim(0, 36.0)
    ax_b1.set_yticks([0, 10, 20, 30])
    ax_b1.set_ylabel("Known-cell / proxy FPR (%)", fontsize=FS_LABEL)
    ax_b1.set_title("34-donor FPR ($\\alpha = 10\\%$)", fontsize=FS_TITLE, pad=36.0)
    panel_tag(ax_b1, "b", dx=-0.22, dy=1.24)

    # Right sub-panel: Severe COVID-19 shift with 3 clean bars (Cell LOO, LODO, LODO QC-filtered)
    hlth_lodo = float(cal10[cal10["cohort"] == "Lee2020_Healthy_PBMC"]["lodo_fpr_pct"].mean())
    ax_b2.axhline(hlth_lodo, color=INK, ls="--", lw=0.85, zorder=1.5)
    w2 = 0.28
    sev_series = [
        (sev_df["cell_flag_pct"].to_numpy(dtype=float), OI_VERMILION, None),
        (sev_df["lodo_flag_pct"].to_numpy(dtype=float), OI_BLUE, None),
        (plt_clean_vals, OI_TEAL, "LODO (QC-filtered)"),
    ]
    b_filt = None
    for s_i, (vals, color, lbl) in enumerate(sev_series):
        mv = float(np.mean(vals))
        sv = float(np.std(vals, ddof=1) / np.sqrt(vals.size))
        xpos = (s_i - 1) * w2
        bh = ax_b2.bar(
            [xpos], [mv], width=w2, yerr=[sv],
            color=color, edgecolor=INK, linewidth=0.55, alpha=0.88,
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.6), zorder=3,
        )
        if lbl is not None:
            b_filt = bh
        offs = np.linspace(-0.055, 0.055, vals.size)
        x_pts = np.empty_like(vals)
        x_pts[np.argsort(vals)] = xpos + offs
        ax_b2.scatter(x_pts, vals, s=11.0, c="white", edgecolors=INK, linewidths=0.55, zorder=4.2)

    ax_b2.set_xticks([0.0])
    ax_b2.set_xticklabels(["Severe\nCOVID"], fontsize=FS_TICK)
    ax_b2.set_xlim(-0.52, 0.52)
    ax_b2.set_ylim(0, 102.0)
    ax_b2.set_yticks([0, 25, 50, 75, 100])
    ax_b2.set_ylabel("Flagged (%)", fontsize=FS_LABEL, labelpad=2.0)
    ax_b2.set_title("COVID-19", fontsize=FS_TITLE, pad=36.0)

    # Single shared frameless legend centered directly above both Panel b sub-axes
    fig.legend(
        handles=[b_handles[0], b_handles[1], b_filt, l_nom],
        labels=["Cell LOO", "Nested LODO", "LODO (QC-filtered)", "10% / Healthy"],
        loc="upper center", bbox_to_anchor=(0.745, 0.916),
        ncol=2, fontsize=FS_TICK, frameon=False,
        columnspacing=1.00, handlelength=1.25, handletextpad=0.35, labelspacing=0.24,
    )

    # ==================================================================
    # Panel c: Refit-PCA 7-8x Scaling Stability — Clean Grouped Vertical Bars
    # ==================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_open_axes(ax_c, grid_axis="y")
    ax_c.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1.5)

    stab_cohorts = [
        ("Baron_Pancreas", "Baron\n($D = 3$)"),
        ("HCA_Heart_Nuclei", "HCA\n($D = 10$)"),
        ("Lee2020_Healthy_PBMC", "Hlth.\n($D = 3$)"),
        ("Lee2020_Mild_PBMC", "Mild\n($D = 3$)"),
        ("Kang_PBMC", "Kang\n($D = 6$)"),
    ]
    method_specs = [
        ("cell_fpr_pct", OI_VERMILION, "Cell LOO (7–8$\\times$)"),
        ("split_cell_fpr_pct", OI_AMBER, "Split-Cell 80/20 (7–8$\\times$)"),
        ("lodo_fpr_pct", OI_BLUE, "Nested LODO (7–8$\\times$)"),
    ]
    xc = np.arange(len(stab_cohorts), dtype=float)
    wc = 0.25

    for m_i, (col, col_c, lbl) in enumerate(method_specs):
        v_los, v_his = [], []
        for cname, _ in stab_cohorts:
            sub = df_stab[df_stab["cohort"] == cname]
            per_d = sub.groupby(["N_ref", "test_donor"], as_index=False)[col].mean()
            agg = per_d.groupby("N_ref", as_index=False)[col].mean().sort_values("N_ref")
            v_los.append(float(agg.iloc[0][col]))
            v_his.append(float(agg.iloc[-1][col]))

        xpos = xc + (m_i - 1) * wc
        ax_c.bar(xpos, v_his, width=wc, color=col_c, edgecolor=INK, linewidth=0.55, alpha=0.88, label=lbl, zorder=3)
        for xi, vlo, vhi in zip(xpos, v_los, v_his):
            if abs(vhi - vlo) > 0.6:
                ax_c.plot([xi, xi], [vlo, vhi], color=INK, lw=0.70, alpha=0.72, zorder=4)
            ax_c.scatter(xi, vlo, s=24, facecolors="white", edgecolors=INK, linewidths=0.85, zorder=5)

    h_c, l_c = ax_c.get_legend_handles_labels()
    h_c.append(plt.Line2D([], [], color="none", marker="o", ms=5.0, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.90))
    l_c.append("Open circle = $1\\times$ $N_{\\mathrm{ref}}$")

    ax_c.legend(
        handles=h_c, labels=l_c,
        loc="upper right", ncol=2, fontsize=FS_TICK, frameon=False,
        columnspacing=0.85, handlelength=1.15, handletextpad=0.30, labelspacing=0.25,
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in stab_cohorts], fontsize=FS_TICK)
    ax_c.set_xlim(-0.52, 4.55)
    ax_c.set_ylim(0, 26.5)
    ax_c.set_yticks([0, 5, 10, 15, 20, 25])
    ax_c.set_ylabel("Known-cell / proxy FPR (%)", fontsize=FS_LABEL)
    ax_c.set_title("Refit-PCA 7–8$\\times$ scaling stability", fontsize=FS_TITLE, pad=6.0)
    panel_tag(ax_c, "c", dx=-0.14, dy=1.06)

    # ==================================================================
    # Panel d: Donor Margin for D_eff(x) >= 2 (Pure White, Clean Bars)
    # ==================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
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
            ax_d.bar(i - wd / 2, hv, width=wd, color=OI_BLUE, edgecolor=INK, linewidth=0.55, label="HCA heart" if i == 2 else None, zorder=3)
        if not np.isnan(kv):
            ax_d.bar(i + wd / 2, kv, width=wd, color=OI_TEAL, edgecolor=INK, linewidth=0.55, label="Kang PBMC" if i == 2 else None, zorder=3)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([str(d) for d in d_cats], fontsize=FS_TICK)
    ax_d.set_xlim(-0.55, 5.55)
    ax_d.set_ylim(0, 118)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Reference donors $D$", fontsize=FS_LABEL)
    ax_d.set_ylabel("Cells $D_{\\mathrm{eff}}(x) \\geq 2$ (%)", fontsize=FS_LABEL)
    ax_d.set_title("Donor margin for $D_{\\mathrm{eff}} \\geq 2$", fontsize=FS_TITLE, pad=6.0)
    ax_d.legend(loc="upper left", fontsize=FS_TICK, frameon=False, handlelength=1.25, handletextpad=0.35, labelspacing=0.25)
    panel_tag(ax_d, "d", dx=-0.22, dy=1.06)

    fig.savefig(FIG_DIR / "Fig4_lodo_calibration.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "Fig4_lodo_calibration.pdf", "Fig4_lodo_calibration")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'Fig4_lodo_calibration.pdf'}")


if __name__ == "__main__":
    main()
