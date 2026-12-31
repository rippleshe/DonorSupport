"""Figure 4: Four-Quadrant Triage, 34-Donor Calibration + COVID-19 Shift, Scaling Stability, and Donor Margin.

Clean 2x2 architecture (1 quadrant scatter map + 3 unified grouped bar charts; zero mixed-type bottom clash):
  Top Row (a-b):
    a: Four-quadrant triage plane on held-out Baron human4 (Nested 30D PCA LODO).
    b: Dual-scale calibration summary at alpha = 10%: 34-donor FPR (dots = donors) + Severe COVID-19 shift (Plt-clean bar).
  Bottom Row (c-d) — Unified Grouped Bar Grammar:
    c: Three-way refit-PCA 7-8x scaling stability across the exact same 5 cohorts as Panel b:
       bars show 7-8x grown FPR (Cell LOO, Split-Cell 80/20, Nested LODO) with crisp open circles marking 1x low-N start.
    d: Donor-count operating margin for D_eff(x) >= 2 across D = 1, 2, 3, 4, 6, 10 (HCA heart vs. Kang PBMC).

(Multi-alpha calibration matrix moves cleanly to Supplementary Fig. S2c alongside k-sensitivity Fig. S2d.)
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

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.45))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.95, 1.30], wspace=0.23,
        left=0.072, right=0.985, top=0.942, bottom=0.555,
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.36, 0.90], wspace=0.26,
        left=0.072, right=0.985, top=0.440, bottom=0.095,
    )

    # ==================================================================
    # Panel a: Four-Quadrant Decision Plane (Baron human4, Nested LODO)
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
    fpr_c = float(np.mean(known["anomaly_score"] > q_cell) * 100.0)
    fpr_l = float(np.mean(known["anomaly_score"] > q_lodo) * 100.0)
    rec_q2 = float(np.mean(novel["decision"] == "supported-candidate-anomaly") * 100.0)
    rec_q4 = float(np.mean(novel["decision"] == "low-support-candidate-anomaly") * 100.0)

    x_split = (2.0 - 0.95) / (3.05 - 0.95)
    ax_a.axhspan(7.0, q_lodo, xmin=0.0, xmax=x_split, color="#F3EFEA", alpha=0.72, zorder=0)
    ax_a.axhspan(q_lodo, 25.8, xmin=0.0, xmax=x_split, color="#FBF0D9", alpha=0.68, zorder=0)
    ax_a.axhspan(q_lodo, 25.8, xmin=x_split, xmax=1.0, color="#E4F4EE", alpha=0.58, zorder=0)

    ax_a.scatter(
        known["d_eff"], known["anomaly_score"],
        s=9, c="#8BA7C2", alpha=0.48, linewidths=0, rasterized=True,
        label=f"Held-out known ($n={len(known):,}$)", zorder=2,
    )
    ax_a.scatter(
        novel["d_eff"], novel["anomaly_score"],
        s=15, marker="^", c=OI_TEAL, edgecolors=INK, linewidths=0.30, alpha=0.84, rasterized=True,
        label=f"Unseen ductal ($n={len(novel)}$)", zorder=3,
    )

    ax_a.axvline(2.0, color=INK, ls="--", lw=1.05, zorder=4)
    ax_a.axhline(q_cell, color=OI_VERMILION, ls=":", lw=1.30, zorder=4)
    ax_a.axhline(q_lodo, color=OI_BLUE, ls="-", lw=1.45, zorder=4)

    wb = dict(boxstyle="square,pad=0.07", facecolor="white", edgecolor="none", alpha=0.90)
    ax_a.text(1.47, 25.3, f"Q4: Low-support\nanomaly (review, {rec_q4:.1f}%)", ha="center", va="top", fontsize=5.8, fontweight="bold", color=INK)
    ax_a.text(2.53, 25.3, f"Q2: High-diversity\nanomaly ({rec_q2:.1f}% rec.)", ha="center", va="top", fontsize=5.8, fontweight="bold", color=INK)
    ax_a.text(1.47, 7.25, "Q3: Low-support\nputative known (abstain)", ha="center", va="bottom", fontsize=5.5, color=INK, bbox=wb, zorder=5)
    ax_a.text(2.53, 7.25, "Q1: Supported\nputative known", ha="center", va="bottom", fontsize=5.7, color=INK, bbox=wb, zorder=5)
    ax_a.annotate(
        f"LODO $q_{{90}}={q_lodo:.1f}$\n({fpr_l:.1f}% FPR)",
        xy=(1.22, q_lodo), xytext=(1.01, 17.5),
        ha="left", va="center", fontsize=5.7, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor=OI_BLUE, linewidth=0.65, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=OI_BLUE, lw=0.85, shrinkA=0, shrinkB=2),
        zorder=6,
    )
    ax_a.text(3.01, q_cell - 0.32, f"Cell $q_{{90}}={q_cell:.1f}$ ({fpr_c:.1f}%)", ha="right", va="top", fontsize=5.6, color=INK, bbox=wb, zorder=5)

    ax_a.set_xlim(0.95, 3.05)
    ax_a.set_ylim(7.0, 25.8)
    ax_a.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_a.set_xlabel("Local effective donor support $D_{\\mathrm{eff}}(x)$")
    ax_a.set_ylabel("30D $k$-NN anomaly score $s(x)$")
    ax_a.set_title("4-quadrant plane (Baron human4 example)", fontsize=8.3)
    leg_a = ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=5.5, frameon=True, facecolor="white", edgecolor="#B8C0CC", framealpha=0.95, borderaxespad=0.15, handletextpad=0.18)
    leg_a.get_frame().set_linewidth(0.50)
    panel_tag(ax_a, "a", dx=-0.16, dy=1.06)

    # ==================================================================
    # Panel b: Dual-scale split — Left: 34-donor FPR (0-38%) | Right: Severe COVID shift (0-105%)
    # ==================================================================
    gs_b = gs_top[0, 1].subgridspec(1, 2, width_ratios=[4.7, 1.35], wspace=0.28)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    style_open_axes(ax_b1, grid_axis="y")
    style_open_axes(ax_b2, grid_axis="y")

    cal10 = df_cal[df_cal["alpha_pct"] == 10]
    sev_df = df_dec[df_dec["check_name"] == "Lee2020_Healthy_to_Severe"]
    plt_clean_sev = float(
        df_plt[(df_plt["analysis"] == "PlateletFiltered_Default_PCA") & (df_plt["group"].str.startswith("Severe_Clean_"))]["flag_rate_pct"].mean()
    )

    cohorts_b = [
        ("Baron_Pancreas", "Baron\n(4 sep.)"),
        ("HCA_Heart_Nuclei", "HCA\n(14 sep.)"),
        ("Lee2020_Healthy_PBMC", "Lee Hlth.\n(4 sep.)"),
        ("Lee2020_Mild_PBMC", "Lee Mild\n(4 sep.)"),
        ("Kang_PBMC", "Kang\n(1 lane)"),
    ]
    x1 = np.arange(len(cohorts_b))
    w1 = 0.36
    ax_b1.axhline(10.0, color=INK, ls="--", lw=0.85, label="Nominal $\\alpha = 10\\%$", zorder=1)

    for m_i, (col_cal, color, lbl) in enumerate([
        ("cell_fpr_pct", OI_VERMILION, "Cell-level LOO"),
        ("lodo_fpr_pct", OI_BLUE, "Nested LODO"),
    ]):
        means, ses = [], []
        for c_i, (cname, _) in enumerate(cohorts_b):
            sub_c = cal10[cal10["cohort"] == cname]
            vals = sub_c[col_cal].to_numpy(dtype=float)
            d_ids = sub_c["test_donor"].to_numpy(dtype=str)
            means.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0)
            xpos = c_i + (m_i - 0.5) * w1
            offsets = np.linspace(-0.085, 0.085, vals.size) if vals.size > 1 else np.array([0.0])
            order_v = np.argsort(vals)
            x_pts = np.empty_like(vals)
            x_pts[order_v] = xpos + offsets
            ax_b1.scatter(
                x_pts, vals, s=11.0, c="white", edgecolors=INK,
                linewidths=0.52, alpha=0.92, zorder=4.2,
            )
            if m_i == 1 and cname == "HCA_Heart_Nuclei":
                j_max = int(np.argmax(vals))
                ax_b1.annotate(
                    f"{d_ids[j_max]} ({vals[j_max]:.1f}%)",
                    xy=(x_pts[j_max], vals[j_max]), xytext=(x_pts[j_max] + 0.16, 33.8),
                    ha="left", va="center", fontsize=5.3, color=INK,
                    bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.90),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.55, shrinkA=1, shrinkB=2),
                    zorder=6,
                )
            if m_i == 1 and cname == "Lee2020_Healthy_PBMC":
                j_max = int(np.argmax(vals))
                ax_b1.annotate(
                    f"{d_ids[j_max]} ({vals[j_max]:.1f}%)",
                    xy=(x_pts[j_max], vals[j_max]), xytext=(x_pts[j_max] + 0.14, 26.8),
                    ha="left", va="center", fontsize=5.3, color=INK,
                    bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.90),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.55, shrinkA=1, shrinkB=2),
                    zorder=6,
                )

        ax_b1.bar(
            x1 + (m_i - 0.5) * w1, means, width=w1, yerr=ses,
            color=color, edgecolor=INK, linewidth=0.52, alpha=0.86,
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8),
            label=lbl, zorder=3,
        )
        for c_i, (mv, sv) in enumerate(zip(means, ses)):
            xpos = c_i + (m_i - 0.5) * w1
            ty = mv + sv + 1.0
            if c_i == 0 and m_i == 0:
                ty = 30.8
            elif c_i == 1 and m_i == 0:
                ty = 15.8
            elif c_i == 1 and m_i == 1:
                ty = 15.6
            elif c_i == 2 and m_i == 0:
                ty = 23.8
            elif c_i == 3 and m_i == 0:
                ty = 19.3
            elif c_i == 3 and m_i == 1:
                ty = 15.8
            elif c_i == 4 and m_i == 1:
                ty = 13.2
            ax_b1.text(
                xpos, ty, f"{mv:.1f}",
                ha="center", va="bottom", fontsize=5.5, fontweight="bold" if m_i == 1 else "normal", color=INK,
                bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.92),
                zorder=7,
            )

    ax_b1.set_xticks(x1)
    ax_b1.set_xticklabels([lbl for _, lbl in cohorts_b], fontsize=6.2)
    ax_b1.set_xlim(-0.52, 4.52)
    ax_b1.set_ylim(0, 38.0)
    ax_b1.set_yticks([0, 10, 20, 30])
    ax_b1.set_ylabel("Known-cell / proxy FPR (%)")
    ax_b1.set_title("34-donor FPR (dots = donors)", fontsize=8.2)
    ax_b1.legend(loc="upper right", fontsize=5.5, borderaxespad=0.15, handlelength=1.1, labelspacing=0.22)
    panel_tag(ax_b1, "b", dx=-0.16, dy=1.06)

    ax_b2.axvspan(-0.55, 0.55, color="#EAF6F0", alpha=0.75, zorder=0)
    ax_b2.axhline(float(cal10[cal10["cohort"] == "Lee2020_Healthy_PBMC"]["lodo_fpr_pct"].mean()), color=INK, ls="--", lw=0.80, zorder=1.5)
    w2 = 0.34
    for m_i, (col_sev, color) in enumerate([("cell_flag_pct", OI_VERMILION), ("lodo_flag_pct", OI_BLUE)]):
        vals = sev_df[col_sev].to_numpy(dtype=float)
        mv = float(np.mean(vals))
        sv = float(np.std(vals, ddof=1) / np.sqrt(vals.size))
        xpos = (m_i - 0.5) * w2
        ax_b2.bar(
            [xpos], [mv], width=w2, yerr=[sv],
            color=color, edgecolor=INK, linewidth=0.52, alpha=0.86, hatch="///",
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8), zorder=3,
        )
        offs = np.linspace(-0.07, 0.07, vals.size)
        x_pts = np.empty_like(vals)
        x_pts[np.argsort(vals)] = xpos + offs
        ax_b2.scatter(x_pts, vals, s=11.0, c="white", edgecolors=INK, linewidths=0.52, zorder=4.2)
        ax_b2.text(
            xpos, mv + sv + 2.5 if m_i == 1 else 93.0, f"{mv:.1f}",
            ha="center", va="bottom", fontsize=5.6, fontweight="bold" if m_i == 1 else "normal", color=INK,
            bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.92), zorder=7,
        )
    ax_b2.hlines(plt_clean_sev, -0.02, 0.36, colors=INK, linestyles="-", lw=1.40, zorder=5)
    ax_b2.text(
        0.17, plt_clean_sev - 2.6, f"Plt-clean\n{plt_clean_sev:.1f}%",
        ha="center", va="top", fontsize=4.9, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="#9AA3AF", linewidth=0.45, alpha=0.96),
        zorder=7,
    )
    ax_b2.text(
        0.0, 11.0, "Hlth. 8.9%", ha="center", va="bottom", fontsize=4.9, style="italic", color=INK,
        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.94), zorder=6,
    )
    ax_b2.set_xticks([0.0])
    ax_b2.set_xticklabels(["Hlth$\\rightarrow$Sev\nCOVID (n=4)"], fontsize=6.0)
    ax_b2.set_xlim(-0.52, 0.52)
    ax_b2.set_ylim(0, 105.0)
    ax_b2.set_yticks([0, 25, 50, 75, 100])
    ax_b2.set_ylabel("Flagged (%)", fontsize=7.2, labelpad=1.5)
    ax_b2.set_title("COVID shift", fontsize=8.1)

    # ==================================================================
    # Panel c: Refit-PCA 7-8x Scaling Stability — Unified Grouped Vertical Bars
    # (Bars = 7-8x grown N_ref; open white circles = 1x starting N_ref)
    # ==================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_open_axes(ax_c, grid_axis="y")
    ax_c.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1.5)

    stab_cohorts = [
        ("Baron_Pancreas", "Baron\n($D=3$)"),
        ("HCA_Heart_Nuclei", "HCA\n($D=10$)"),
        ("Lee2020_Healthy_PBMC", "Lee Hlth.\n($D=3$)"),
        ("Lee2020_Mild_PBMC", "Lee Mild\n($D=3$)"),
        ("Kang_PBMC", "Kang\n($D=6$)"),
    ]
    method_specs = [
        ("cell_fpr_pct", OI_VERMILION, "Cell LOO (7–8$\\times$ $N$)"),
        ("split_cell_fpr_pct", OI_AMBER, "Split-Cell 80/20 (7–8$\\times$ $N$)"),
        ("lodo_fpr_pct", OI_BLUE, "Nested LODO (7–8$\\times$ $N$)"),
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
        ax_c.bar(xpos, v_his, width=wc, color=col_c, edgecolor=INK, linewidth=0.52, alpha=0.88, label=lbl, zorder=3)
        for xi, vlo, vhi in zip(xpos, v_los, v_his):
            # Subtle vertical stem from 1x start to 7-8x end when distinct
            if abs(vhi - vlo) > 0.6:
                ax_c.plot([xi, xi], [vlo, vhi], color=INK, lw=0.65, alpha=0.70, zorder=4)
            ax_c.scatter(xi, vlo, s=22, facecolors="white", edgecolors=INK, linewidths=0.85, zorder=5)
            top_y = max(vhi, vlo) + 0.65
            if 8.8 <= top_y <= 10.6:
                top_y = 10.8
            ax_c.text(
                xi, top_y, f"{vhi:.1f}",
                ha="center", va="bottom", fontsize=5.8,
                fontweight="bold" if col == "lodo_fpr_pct" else "normal",
                color=INK,
                bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=6,
            )

    h_c, l_c = ax_c.get_legend_handles_labels()
    h_c.append(plt.Line2D([], [], color="none", marker="o", ms=4.8, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.90))
    l_c.append("Open circle = $1\\times$ $N_{\\mathrm{ref}}$ start")

    ax_c.legend(
        handles=h_c, labels=l_c,
        loc="upper right", ncol=2, fontsize=5.8, frameon=True,
        facecolor="white", edgecolor="#D0D7DE", framealpha=0.95,
        columnspacing=0.80, handlelength=1.15, handletextpad=0.30, labelspacing=0.22,
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in stab_cohorts], fontsize=7.0)
    ax_c.set_xlim(-0.52, 4.55)
    ax_c.set_ylim(0, 26.5)
    ax_c.set_yticks([0, 5, 10, 15, 20, 25])
    ax_c.set_ylabel("Known-cell / proxy FPR (%)")
    ax_c.set_title("Refit-PCA 7–8$\\times$ scaling stability (fixed $D$, $\\alpha = 10\\%$)", fontsize=8.3, pad=5.5)
    panel_tag(ax_c, "c", dx=-0.12, dy=1.06)

    # ==================================================================
    # Panel d: Donor Margin for D_eff(x) >= 2 (Unified Grouped Vertical Bars)
    # ==================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_d, grid_axis="y")

    d_cats = [1, 2, 3, 4, 6, 10]
    xd = np.arange(len(d_cats))
    wd = 0.36

    ax_d.axvspan(-0.55, 1.50, color="#F4ECE8", alpha=0.80, zorder=0)
    ax_d.axvline(1.50, color=INK, ls="--", lw=0.90, zorder=2)

    hca_m, kang_m = [], []
    for dv in d_cats:
        sh = df_bnd[(df_bnd["cohort"] == "HCA_Heart_Nuclei") & (df_bnd["D_ref"] == dv)].groupby("test_donor")["pct_pass_deff2"].mean()
        sk = df_bnd[(df_bnd["cohort"] == "Kang_PBMC") & (df_bnd["D_ref"] == dv)].groupby("test_donor")["pct_pass_deff2"].mean()
        hca_m.append(float(sh.mean()) if len(sh) > 0 else np.nan)
        kang_m.append(float(sk.mean()) if len(sk) > 0 else np.nan)

    for i, (hv, kv) in enumerate(zip(hca_m, kang_m)):
        if not np.isnan(hv):
            ax_d.bar(i - wd / 2, hv, width=wd, color=OI_BLUE, edgecolor=INK, linewidth=0.52, label="HCA heart" if i == 2 else None, zorder=3)
        if not np.isnan(kv):
            ax_d.bar(i + wd / 2, kv, width=wd, color=OI_TEAL, edgecolor=INK, linewidth=0.52, label="Kang PBMC" if i == 2 else None, zorder=3)

    ax_d.text(0.48, 28.0, "$D \\leq 2$:\n0% pass\n($D_{\\mathrm{eff}} \\leq 2$)", ha="center", va="center", fontsize=6.3, fontweight="bold", color=INK)
    ax_d.text(1.85, hca_m[2] + 2.5, f"{hca_m[2]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=INK, bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.92), zorder=6)
    ax_d.text(2.18, kang_m[2] + 2.0, f"{kang_m[2]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=INK)
    ax_d.text(2.82, hca_m[3] + 2.0, f"{hca_m[3]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=INK)
    ax_d.text(3.78, hca_m[4] + 2.4, f"{hca_m[4]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=INK, bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.92), zorder=6)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([str(d) for d in d_cats], fontsize=7.6)
    ax_d.set_xlim(-0.55, 5.55)
    ax_d.set_ylim(0, 124)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Reference donors $D$")
    ax_d.set_ylabel("Cells $D_{\\mathrm{eff}}(x) \\geq 2$ (%)")
    ax_d.set_title("Donor margin for $D_{\\mathrm{eff}} \\geq 2$", fontsize=8.3, pad=5.5)
    leg_d = ax_d.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=6.4, frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.95, columnspacing=0.80, handlelength=1.15, handletextpad=0.30, borderaxespad=0.18)
    leg_d.get_frame().set_linewidth(0.45)
    panel_tag(ax_d, "d", dx=-0.20, dy=1.06)

    out_pdf = FIG_DIR / "Fig4_lodo_calibration.pdf"
    sync_manuscript_copy(fig, out_pdf, "Fig4_lodo_calibration")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
