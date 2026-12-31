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

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.45))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.96, 1.24], wspace=0.25,
        left=0.075, right=0.985, top=0.942, bottom=0.550,
    )
    gs_bot = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.10, 1.18, 0.90], wspace=0.66,
        left=0.098, right=0.985, top=0.435, bottom=0.090,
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
    ax_a.axhspan(7.2, q_lodo, xmin=0.0, xmax=x_split, color="#F3EFEA", alpha=0.72, zorder=0)       # Q3 Unsupported known
    ax_a.axhspan(q_lodo, 24.5, xmin=0.0, xmax=x_split, color="#FBF0D9", alpha=0.68, zorder=0)      # Q4 Unsupported anomalous (review)
    ax_a.axhspan(q_lodo, 24.5, xmin=x_split, xmax=1.0, color="#E4F4EE", alpha=0.58, zorder=0)      # Q2 Donor-supported novel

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

    wb = dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88)
    ax_a.text(1.48, 23.6, f"Q4: Low-support\nanomaly (review, {rec_q4:.1f}%)", ha="center", va="top", fontsize=6.0, fontweight="bold", color=INK)
    ax_a.text(2.53, 23.6, f"Q2: High-diversity\nanomaly ({rec_q2:.1f}% rec.)", ha="center", va="top", fontsize=6.0, fontweight="bold", color=INK)
    ax_a.text(1.48, 7.6, "Q3: Low-support\nputative known (abstain)", ha="center", va="bottom", fontsize=5.7, color=INK, bbox=wb, zorder=5)
    ax_a.text(2.53, 7.6, "Q1: Supported\nputative known", ha="center", va="bottom", fontsize=5.9, color=INK, bbox=wb, zorder=5)
    ax_a.annotate(
        f"LODO $q_{{90}}={q_lodo:.1f}$\n({fpr_l:.1f}% FPR)",
        xy=(2.95, q_lodo), xytext=(3.01, 18.8),
        ha="right", va="center", fontsize=5.9, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.13", facecolor="white", edgecolor=OI_BLUE, linewidth=0.65, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=OI_BLUE, lw=0.85, shrinkA=0, shrinkB=2),
        zorder=6,
    )
    ax_a.text(3.01, q_cell - 0.38, f"Cell $q_{{90}}={q_cell:.1f}$ ({fpr_c:.1f}%)", ha="right", va="top", fontsize=5.8, color=INK, bbox=wb, zorder=5)

    ax_a.set_xlim(0.95, 3.05)
    ax_a.set_ylim(7.2, 24.4)
    ax_a.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_a.set_xlabel("Local effective donor support $D_{\\mathrm{eff}}(x)$")
    ax_a.set_ylabel("30D $k$-NN anomaly score $s(x)$")
    ax_a.set_title("4-quadrant decision plane (Baron human4)", fontsize=8.4)
    leg_a = ax_a.legend(loc="center left", bbox_to_anchor=(0.01, 0.31), fontsize=5.8, frameon=True, facecolor="white", edgecolor="#B8C0CC", framealpha=0.94, borderaxespad=0.18, handletextpad=0.20)
    leg_a.get_frame().set_linewidth(0.55)
    panel_tag(ax_a, "a", dx=-0.16, dy=1.06)

    # ==================================================================
    # Panel b: 34-Donor FPR Control (5 Clean Cohorts) + Healthy->Severe COVID Control
    # ==================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_open_axes(ax_b, grid_axis="y")

    cal10 = df_cal[df_cal["alpha_pct"] == 10]
    sev_df = df_dec[df_dec["check_name"] == "Lee2020_Healthy_to_Severe"]

    cohorts_b = [
        ("Baron_Pancreas", "Baron\n(4 sep.)", False),
        ("HCA_Heart_Nuclei", "HCA\n(14 sep.)", False),
        ("Lee2020_Healthy_PBMC", "Lee Hlth.\n(4 sep.)", False),
        ("Lee2020_Mild_PBMC", "Lee Mild\n(4 sep.)", False),
        ("Kang_PBMC", "Kang\n(1 lane)", False),
        ("Severe_Query", "Hlth$\\rightarrow$Sev\nCOVID (pos.)", True),
    ]
    x = np.arange(len(cohorts_b))
    w = 0.34
    rng = np.random.default_rng(12)

    # Shaded positive clinical control zone on the right
    ax_b.axvspan(4.52, 5.55, color="#EAF6F0", alpha=0.80, zorder=0)
    ax_b.axvline(4.52, color=INK, ls="--", lw=0.85, zorder=1.5)
    ax_b.axhline(10.0, color=INK, ls="--", lw=0.85, label="Nominal $\\alpha = 10\\%$", zorder=1)

    for m_i, (col_cal, col_sev, color, lbl) in enumerate([
        ("cell_fpr_pct", "cell_flag_pct", OI_VERMILION, "Cell-level LOO"),
        ("lodo_fpr_pct", "lodo_flag_pct", OI_BLUE, "Nested LODO"),
    ]):
        means, ses = [], []
        for c_i, (cname, _, is_pos) in enumerate(cohorts_b):
            if not is_pos:
                sub_c = cal10[cal10["cohort"] == cname]
                vals = sub_c[col_cal].to_numpy(dtype=float)
                d_ids = sub_c["test_donor"].to_numpy(dtype=str)
            else:
                vals = sev_df[col_sev].to_numpy(dtype=float)
                d_ids = sev_df["donor"].to_numpy(dtype=str)
            means.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0)
            xpos = c_i + (m_i - 0.5) * w
            # Deterministic spaced jitter so every individual donor is clearly legible
            offsets = np.linspace(-0.085, 0.085, vals.size) if vals.size > 1 else np.array([0.0])
            order_v = np.argsort(vals)
            x_pts = np.empty_like(vals)
            x_pts[order_v] = xpos + offsets
            ax_b.scatter(
                x_pts, vals, s=11.5, c="white", edgecolors=INK,
                linewidths=0.55, alpha=0.90, zorder=4.2,
            )
            # Annotate worst-case LODO outlier donors directly to show marginal-vs-donor dispersion
            if m_i == 1 and cname == "HCA_Heart_Nuclei":
                j_max = int(np.argmax(vals))
                ax_b.annotate(
                    f"{d_ids[j_max]} ({vals[j_max]:.1f}%)",
                    xy=(x_pts[j_max], vals[j_max]), xytext=(x_pts[j_max] + 0.14, 48.0),
                    ha="left", va="center", fontsize=5.5, color=INK,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.90),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.60, shrinkA=1, shrinkB=2),
                    zorder=6,
                )
            if m_i == 1 and cname == "Lee2020_Healthy_PBMC":
                j_max = int(np.argmax(vals))
                ax_b.annotate(
                    f"{d_ids[j_max]} ({vals[j_max]:.1f}%)",
                    xy=(x_pts[j_max], vals[j_max]), xytext=(x_pts[j_max] + 0.14, 41.0),
                    ha="left", va="center", fontsize=5.5, color=INK,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.90),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.60, shrinkA=1, shrinkB=2),
                    zorder=6,
                )

        bars = ax_b.bar(
            x + (m_i - 0.5) * w, means, width=w, yerr=ses,
            color=color, edgecolor=INK, linewidth=0.52, alpha=0.86,
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8),
            label=lbl, zorder=3,
        )
        # Hatch the positive severe COVID shift bar to distinguish shift detection from known-cell FPR
        bars[-1].set_hatch("///")
        bars[-1].set_edgecolor(INK)

        for c_i, (mv, sv) in enumerate(zip(means, ses)):
            xpos = c_i + (m_i - 0.5) * w
            ty = mv + sv + 2.2
            if c_i == 0 and m_i == 0:
                ty = 31.8   # cleanly above human3 dot (29.5%)
            elif c_i == 0 and m_i == 1:
                ty = 11.8
            elif c_i == 1 and m_i == 0:
                ty = 23.0   # cleanly above HCA Cell dots
            elif c_i == 1 and m_i == 1:
                ty = 15.8
            elif c_i == 2 and m_i == 0:
                ty = 23.8
            elif c_i == 2 and m_i == 1:
                ty = 13.8
            elif c_i == 3 and m_i == 0:
                ty = 19.6   # cleanly above Lee Mild Cell dots
            elif c_i == 3 and m_i == 1:
                ty = 17.0   # cleanly above SW114 dot (14.6%)
            elif c_i == 4 and m_i == 0:
                ty = 11.8   # cleanly above 10% dashed line and Kang Cell dots
            elif c_i == 4 and m_i == 1:
                ty = 14.5   # cleanly above Kang LODO dots (max 12.1%)
            elif c_i == 5 and m_i == 0:
                ty = 80.5
            elif c_i == 5 and m_i == 1:
                ty = 69.5
            ax_b.text(
                xpos, ty, f"{mv:.1f}",
                ha="center", va="bottom", fontsize=5.7, fontweight="bold" if m_i == 1 else "normal", color=INK,
                bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.94),
                zorder=7,
            )

    ax_b.text(2.0, 102.5, "Known-cell / proxy FPR (%) across 34 donors (dots = donors)", ha="center", va="top", fontsize=6.2, fontweight="bold", color=INK)
    ax_b.text(5.03, 103.5, "Severe\nCOVID (%)", ha="center", va="top", fontsize=5.9, fontweight="bold", color=INK)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl, _ in cohorts_b], fontsize=6.5)
    ax_b.set_xlim(-0.55, 5.55)
    ax_b.set_ylim(0, 106.5)
    ax_b.set_yticks([0, 10, 25, 50, 75, 100])
    ax_b.set_ylabel("Flagged cells (%)")
    ax_b.set_title("34-donor FPR & severe COVID shift", fontsize=8.4)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), fontsize=6.0, borderaxespad=0.15)
    panel_tag(ax_b, "b", dx=-0.14, dy=1.06)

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
    # Panel d: TRUE Nested Refit-PCA 7-8x Scaling Stability Dumbbells (5 cohorts)
    # ==================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_d, grid_axis="x")
    ax_d.axvline(10.0, color=INK, ls="--", lw=0.85, zorder=1)

    stab_rows = [
        ("Baron_Pancreas", "cell_fpr_pct", "Baron (Cell)", OI_VERMILION),
        ("Baron_Pancreas", "lodo_fpr_pct", "Baron (LODO)", OI_BLUE),
        ("HCA_Heart_Nuclei", "cell_fpr_pct", "HCA (Cell)", OI_VERMILION),
        ("HCA_Heart_Nuclei", "lodo_fpr_pct", "HCA (LODO)", OI_BLUE),
        ("Lee2020_Healthy_PBMC", "cell_fpr_pct", "Hlth (Cell)", OI_VERMILION),
        ("Lee2020_Healthy_PBMC", "lodo_fpr_pct", "Hlth (LODO)", OI_BLUE),
        ("Lee2020_Mild_PBMC", "cell_fpr_pct", "Mild (Cell)", OI_VERMILION),
        ("Lee2020_Mild_PBMC", "lodo_fpr_pct", "Mild (LODO)", OI_BLUE),
        ("Kang_PBMC", "cell_fpr_pct", "Kang (Cell)", OI_VERMILION),
        ("Kang_PBMC", "lodo_fpr_pct", "Kang (LODO)", OI_BLUE),
    ]
    y_d = np.arange(len(stab_rows))[::-1]
    for yi, (cname, col, lbl, col_c) in zip(y_d, stab_rows):
        sub = df_stab[df_stab["cohort"] == cname]
        per_d = sub.groupby(["N_ref", "test_donor"], as_index=False)[col].mean()
        agg = per_d.groupby("N_ref", as_index=False)[col].mean().sort_values("N_ref")
        v_lo = float(agg.iloc[0][col])
        v_hi = float(agg.iloc[-1][col])
        if abs(v_hi - v_lo) > 0.45:
            ax_d.annotate(
                "", xy=(v_hi, yi), xytext=(v_lo, yi),
                arrowprops=dict(arrowstyle="-|>", color=col_c, lw=1.25, mutation_scale=7.0, shrinkA=3, shrinkB=3),
                zorder=3,
            )
        else:
            ax_d.plot([v_lo, v_hi], [yi, yi], color=col_c, lw=1.25, zorder=3)
        ax_d.scatter(v_lo, yi, s=20, facecolors="white", edgecolors=col_c, linewidths=0.95, zorder=4)
        ax_d.scatter(v_hi, yi, s=22, c=col_c, edgecolors=INK, linewidths=0.45, zorder=5)
        hi_x = max(v_lo, v_hi)
        tx = max(hi_x + 1.25, 11.15)
        ax_d.text(
            tx, yi, f"{v_lo:.1f}$\\rightarrow${v_hi:.1f}",
            va="center", ha="left", fontsize=5.6, color=INK,
            bbox=dict(boxstyle="square,pad=0.03", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=6,
        )

    for sep in (1.5, 3.5, 5.5, 7.5):
        ax_d.axhline(sep, color="#D5DBE2", ls="-", lw=0.55, zorder=0)
    h_lo = plt.Line2D([], [], color="none", marker="o", ms=4.2, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.90)
    h_hi = plt.Line2D([], [], color="none", marker="o", ms=4.2, markerfacecolor=INK, markeredgecolor=INK)
    ax_d.legend(
        handles=[h_lo, h_hi], labels=["Low $N$ (1×)", "High $N$ (7–8×)"],
        loc="upper right", bbox_to_anchor=(1.01, 0.99), fontsize=5.5,
        frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.95,
        borderaxespad=0.12, handletextpad=0.18,
    )

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([lbl for _, _, lbl, _ in stab_rows], fontsize=5.9)
    ax_d.set_xlim(-0.8, 29.5)
    ax_d.set_xticks([0, 5, 10, 15, 20, 25])
    ax_d.set_xlabel("False-positive novelty rate (%)")
    ax_d.set_title("True nested refit-PCA 7–8× drift", fontsize=8.0, pad=5.0)
    panel_tag(ax_d, "d", dx=-0.36, dy=1.08)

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
