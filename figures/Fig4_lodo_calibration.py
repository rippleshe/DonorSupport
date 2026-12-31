"""Figure 4: Symmetric 4-Quadrant Resolution, 34-Donor Calibration + Disease-Shift Control,
True Nested Scaling Stability, and Finite-Donor Operating Margin.

Design (ZERO spaghetti line charts! Full-circle narrative closure back to Baron human4 from Fig. 1a-c):
  Top Row (a-b):
    a: Symmetric 4-Quadrant Real-Cell Decision Plane on held-out Baron human4 (Nested Refit-PCA LODO):
       Q1 Putative known | Q2 High-diversity candidate anomaly | Q3 Low-support putative known (abstain) | Q4 Low-support anomaly (review).
    b: Cross-Donor Calibration across ALL 34 cleanly stratified donors (5 cohorts) + Positive Clinical Control
       (Lee2020 Healthy 4D ref -> Severe COVID-19 4 severe patients: 60.5% LODO pathology flag vs 8.9% Healthy FPR!).
  Bottom Row (c-e):
    c: Multi-alpha Calibration Matrix Heatmap (5 clean cohorts x alpha in {5,10,15,20}%) with FPR/alpha colorbar.
    d: TRUE Nested Refit-PCA 7-8x Scaling Stability Dumbbells across all 5 clean cohorts.
    e: Donor Margin for D_eff(x) >= 2 (discrete grouped bars at D=1,2,3,4,6,10, algebraic D<=2 boundary).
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
    OI_TEAL,
    OI_VERMILION,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_colorbar,
    style_open_axes,
    sync_manuscript_copy,
)

CMAP_RATIO = LinearSegmentedColormap.from_list(
    "cbc_ratio_div",
    ["#084594", "#4292C6", "#DCEAF5", "#F8F9FA", "#FDD49E", "#E6550D", "#8B1A1A"],
    N=256,
)


def main() -> None:
    apply_cbc_style()

    df_plane = pd.read_csv(RESULTS_DIR / "viz_two_axis_decision_plane.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    df_dec = pd.read_csv(RESULTS_DIR / "deconfounding_stratified_checks.csv")
    df_stab = pd.read_csv(RESULTS_DIR / "scaling_stability_cell_vs_lodo.csv")
    df_bnd = pd.read_csv(RESULTS_DIR / "donor_count_deff_boundary.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.70))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.95, 1.30], wspace=0.23,
        left=0.072, right=0.985, top=0.942, bottom=0.562,
    )
    gs_bot = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.05, 1.32, 0.88], wspace=0.62,
        left=0.095, right=0.985, top=0.448, bottom=0.085,
    )

    # ==================================================================
    # Panel a: Symmetric 4-Quadrant Decision Plane (Baron human4, Nested LODO)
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
    # Soft distinct fills for all 4 quadrants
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
    # Place LODO callout cleanly in empty left Q4 whitespace (x=1.0..1.7, y=15..19.5)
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
    ax_a.set_title("4-quadrant plane (Baron human4 example)", fontsize=8.2)
    leg_a = ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=5.5, frameon=True, facecolor="white", edgecolor="#B8C0CC", framealpha=0.95, borderaxespad=0.15, handletextpad=0.18)
    leg_a.get_frame().set_linewidth(0.50)
    panel_tag(ax_a, "a", dx=-0.16, dy=1.06)

    # ==================================================================
    # Panel b: Dual-scale split — Left: 34-donor FPR (0–38%) | Right: Severe COVID shift (0–102%)
    # ==================================================================
    gs_b = gs_top[0, 1].subgridspec(1, 2, width_ratios=[4.7, 1.35], wspace=0.28)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    style_open_axes(ax_b1, grid_axis="y")
    style_open_axes(ax_b2, grid_axis="y")

    cal10 = df_cal[df_cal["alpha_pct"] == 10]
    sev_df = df_dec[df_dec["check_name"] == "Lee2020_Healthy_to_Severe"]
    df_plt = pd.read_csv(RESULTS_DIR / "covid_platelet_qc_audit.csv")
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
    ax_b1.set_title("34-donor FPR (dots = donors)", fontsize=8.1)
    ax_b1.legend(loc="upper right", fontsize=5.5, borderaxespad=0.15, handlelength=1.1, labelspacing=0.22)
    panel_tag(ax_b1, "b", dx=-0.16, dy=1.06)

    # Right sub-axis: Severe COVID-19 shift (dedicated 0-105% scale)
    ax_b2.axvspan(-0.55, 0.55, color="#EAF6F0", alpha=0.75, zorder=0)
    ax_b2.axhline(float(cal10[cal10["cohort"] == "Lee2020_Healthy_PBMC"]["lodo_fpr_pct"].mean()), color=INK, ls="--", lw=0.80, zorder=1.5)
    w2 = 0.34
    for m_i, (col_sev, color) in enumerate([("cell_flag_pct", OI_VERMILION), ("lodo_flag_pct", OI_BLUE)]):
        vals = sev_df[col_sev].to_numpy(dtype=float)
        mv = float(np.mean(vals))
        sv = float(np.std(vals, ddof=1) / np.sqrt(vals.size))
        xpos = (m_i - 0.5) * w2
        b_s = ax_b2.bar(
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
    # Mark platelet/low-UMI-cleaned LODO mean directly on Severe bar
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
    ax_b2.set_title("COVID shift", fontsize=8.0)

    # ==================================================================
    # Panel c: Multi-alpha Calibration Matrix Heatmap (5 clean cohorts)
    # ==================================================================
    gs_c = gs_bot[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.085], wspace=0.08)
    ax_c = fig.add_subplot(gs_c[0, 0])
    alphas = [5, 10, 15, 20]
    row_specs = [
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
    mat_val = np.zeros((len(row_specs), len(alphas)), dtype=float)
    mat_rat = np.zeros_like(mat_val)
    cal_grp = df_cal.groupby(["cohort", "alpha_pct"], as_index=False)[["cell_fpr_pct", "lodo_fpr_pct"]].mean()
    for r_i, (cname, col, _) in enumerate(row_specs):
        for c_i, a_val in enumerate(alphas):
            v = float(cal_grp[(cal_grp["cohort"] == cname) & (cal_grp["alpha_pct"] == a_val)][col].iloc[0])
            mat_val[r_i, c_i] = v
            mat_rat[r_i, c_i] = v / float(a_val)

    norm_r = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=2.25)
    im_c = ax_c.imshow(mat_rat, cmap=CMAP_RATIO, norm=norm_r, aspect="auto")
    for r_i in range(len(row_specs)):
        for c_i in range(len(alphas)):
            val = mat_val[r_i, c_i]
            rat = mat_rat[r_i, c_i]
            txt_col = "white" if (rat >= 1.75 or rat <= 0.28) else INK
            ax_c.text(
                c_i, r_i, f"{val:.1f}",
                ha="center", va="center", fontsize=6.0,
                fontweight="bold" if (r_i % 2 == 1) else "normal",
                color=txt_col,
            )
    ax_c.set_xticks(np.arange(len(alphas)))
    ax_c.set_xticklabels([f"{a}%" for a in alphas], fontsize=7.0)
    ax_c.set_yticks(np.arange(len(row_specs)))
    ax_c.set_yticklabels([lbl for _, _, lbl in row_specs], fontsize=6.0)
    ax_c.set_xticks(np.arange(-0.5, len(alphas), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(row_specs), 1), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=0.85)
    ax_c.tick_params(which="minor", length=0)
    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_c.axhline(sep, color=INK, lw=0.75)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.70)
    ax_c.set_xlabel("Nominal $\\alpha$", fontsize=7.4)
    ax_c.set_title("Multi-$\\alpha$ empirical FPR (%)", fontsize=8.1, pad=5.0)
    panel_tag(ax_c, "c", dx=-0.48, dy=1.08)

    cax_c = fig.add_subplot(gs_c[0, 1])
    cb_c = fig.colorbar(im_c, cax=cax_c)
    style_colorbar(cb_c, "FPR / $\\alpha$", ticks=[0.0, 1.0, 2.0], labelpad=1.5)
    cb_c.ax.yaxis.label.set_fontsize(6.6)

    # ==================================================================
    # Panel d: Refit-PCA 7-8x Scaling Stability (Cell LOO vs Split-Cell vs Nested LODO)
    # ==================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_d, grid_axis="x")
    ax_d.axvline(10.0, color=INK, ls="--", lw=0.85, zorder=1)

    stab_cohorts = [
        ("Baron_Pancreas", "Baron\n(D=3)"),
        ("HCA_Heart_Nuclei", "HCA\n(D=10)"),
        ("Lee2020_Healthy_PBMC", "Hlth\n(D=3)"),
        ("Lee2020_Mild_PBMC", "Mild\n(D=3)"),
        ("Kang_PBMC", "Kang\n(D=6)"),
    ]
    method_specs = [
        ("cell_fpr_pct", OI_VERMILION, +0.26, "Cell LOO"),
        ("split_cell_fpr_pct", OI_AMBER, 0.0, "Split-Cell 80/20"),
        ("lodo_fpr_pct", OI_BLUE, -0.26, "Nested LODO"),
    ]
    y_centers = np.arange(len(stab_cohorts))[::-1].astype(float)
    for c_i, (cname, _) in enumerate(stab_cohorts):
        sub = df_stab[df_stab["cohort"] == cname]
        yc = y_centers[c_i]
        for col, col_c, dy, _ in method_specs:
            per_d = sub.groupby(["N_ref", "test_donor"], as_index=False)[col].mean()
            agg = per_d.groupby("N_ref", as_index=False)[col].mean().sort_values("N_ref")
            v_lo = float(agg.iloc[0][col])
            v_hi = float(agg.iloc[-1][col])
            yi = yc + dy
            if abs(v_hi - v_lo) > 0.55:
                ax_d.annotate(
                    "", xy=(v_hi, yi), xytext=(v_lo, yi),
                    arrowprops=dict(arrowstyle="-|>", color=col_c, lw=1.20, mutation_scale=6.4, shrinkA=2.6, shrinkB=2.6),
                    zorder=3,
                )
            else:
                ax_d.plot([v_lo, v_hi], [yi, yi], color=col_c, lw=1.20, zorder=3)
            ax_d.scatter(v_lo, yi, s=15, facecolors="white", edgecolors=col_c, linewidths=0.85, zorder=4)
            ax_d.scatter(v_hi, yi, s=17, c=col_c, edgecolors=INK, linewidths=0.40, zorder=5)
            hi_x = max(v_lo, v_hi)
            tx = (hi_x + 1.0) if hi_x < 3.5 else max(hi_x + 0.9, 10.9)
            ax_d.text(
                tx, yi, f"{v_lo:.1f}$\\rightarrow${v_hi:.1f}",
                va="center", ha="left", fontsize=5.0,
                fontweight="bold" if col == "lodo_fpr_pct" else "normal",
                color=INK,
                bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.94),
                zorder=6,
            )

    for sep in (0.5, 1.5, 2.5, 3.5):
        ax_d.axhline(sep, color="#D5DBE2", ls="-", lw=0.60, zorder=0)

    leg_handles = [
        plt.Line2D([], [], color=OI_VERMILION, lw=1.4, marker="o", ms=3.8, markerfacecolor=OI_VERMILION, markeredgecolor=INK, markeredgewidth=0.4),
        plt.Line2D([], [], color=OI_AMBER, lw=1.4, marker="o", ms=3.8, markerfacecolor=OI_AMBER, markeredgecolor=INK, markeredgewidth=0.4),
        plt.Line2D([], [], color=OI_BLUE, lw=1.4, marker="o", ms=3.8, markerfacecolor=OI_BLUE, markeredgecolor=INK, markeredgewidth=0.4),
        plt.Line2D([], [], color="none", marker="o", ms=3.8, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.85),
    ]
    ax_d.legend(
        handles=leg_handles,
        labels=["Cell LOO", "Split-Cell", "Nested LODO", "Open = 1× $N$"],
        loc="lower right", bbox_to_anchor=(1.01, 0.01), fontsize=5.1,
        frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.95,
        borderaxespad=0.12, handlelength=1.1, handletextpad=0.22, labelspacing=0.18,
    )

    ax_d.set_yticks(y_centers)
    ax_d.set_yticklabels([lbl for _, lbl in stab_cohorts], fontsize=6.1)
    ax_d.set_xlim(-0.8, 30.8)
    ax_d.set_ylim(-0.55, 4.55)
    ax_d.set_xticks([0, 5, 10, 15, 20, 25])
    ax_d.set_xlabel("Known-cell / proxy FPR (%)")
    ax_d.set_title("Refit-PCA 7–8× scaling stability", fontsize=8.0, pad=5.0)
    panel_tag(ax_d, "d", dx=-0.26, dy=1.08)

    # ==================================================================
    # Panel e: Donor Margin for D_eff(x) >= 2 (algebraic D <= 2 boundary)
    # ==================================================================
    ax_e = fig.add_subplot(gs_bot[0, 2])
    style_open_axes(ax_e, grid_axis="y")

    d_cats = [1, 2, 3, 4, 6, 10]
    xe = np.arange(len(d_cats))
    we = 0.36

    ax_e.axvspan(-0.55, 1.50, color="#F4ECE8", alpha=0.80, zorder=0)
    ax_e.axvline(1.50, color=INK, ls="--", lw=0.90, zorder=2)

    hca_m, kang_m = [], []
    for dv in d_cats:
        sh = df_bnd[(df_bnd["cohort"] == "HCA_Heart_Nuclei") & (df_bnd["D_ref"] == dv)].groupby("test_donor")["pct_pass_deff2"].mean()
        sk = df_bnd[(df_bnd["cohort"] == "Kang_PBMC") & (df_bnd["D_ref"] == dv)].groupby("test_donor")["pct_pass_deff2"].mean()
        hca_m.append(float(sh.mean()) if len(sh) > 0 else np.nan)
        kang_m.append(float(sk.mean()) if len(sk) > 0 else np.nan)

    for i, (hv, kv) in enumerate(zip(hca_m, kang_m)):
        if not np.isnan(hv):
            ax_e.bar(i - we / 2, hv, width=we, color=OI_BLUE, edgecolor=INK, linewidth=0.50, label="HCA heart" if i == 2 else None, zorder=3)
        if not np.isnan(kv):
            ax_e.bar(i + we / 2, kv, width=we, color=OI_TEAL, edgecolor=INK, linewidth=0.50, label="Kang PBMC" if i == 2 else None, zorder=3)

    ax_e.text(0.48, 23.0, "$D \\leq 2$:\n0% pass\n(empirical;\n$=2$ rare)", ha="center", va="center", fontsize=5.6, fontweight="bold", color=INK)
    ax_e.text(1.80, hca_m[2] + 2.5, f"{hca_m[2]:.0f}%", ha="center", va="bottom", fontsize=5.7, color=INK, bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.92), zorder=6)
    ax_e.text(2.22, kang_m[2] + 2.0, f"{kang_m[2]:.0f}%", ha="center", va="bottom", fontsize=5.7, color=INK)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([str(d) for d in d_cats], fontsize=7.4)
    ax_e.set_xlim(-0.55, 5.55)
    ax_e.set_ylim(0, 126)
    ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_xlabel("Reference donors $D$")
    ax_e.set_ylabel("Cells $D_{\\mathrm{eff}}(x) \\geq 2$ (%)")
    ax_e.set_title("Donor margin for $D_{\\mathrm{eff}} \\geq 2$", fontsize=8.1, pad=5.0)
    leg_e = ax_e.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=5.7, frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.95, columnspacing=0.65, handlelength=1.0, handletextpad=0.25, borderaxespad=0.15)
    leg_e.get_frame().set_linewidth(0.45)
    panel_tag(ax_e, "e", dx=-0.28, dy=1.08)

    out_pdf = FIG_DIR / "Fig4_lodo_calibration.pdf"
    sync_manuscript_copy(fig, out_pdf, "Fig4_lodo_calibration")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
