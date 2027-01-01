"""Supplementary Figure S1: Targeted Verification Audits.

Clean 2 x 2 Elsevier CBC vector layout (unified 8.0-10.5 pt pure-black Arial, frameless legends,
zero callout boxes):
  a: Controlled low-D manifold-shift phase heatmap (Theorem 1: m=3 in R^30, Delta_donor/sigma_perp x N_ref).
  b: DonorSupport closed-form adaptive-median D_eff(x) vs official harmonypy donor-iLISI (perp=30) concordance.
  c: Full 34-donor paired per-donor FPR dispersion (Cell LOO vs Nested LODO, median + IQR + outlier donor IDs).
  d: Patient-aggregated Severe COVID-19 biological validation (n=4 paired patients: All-PBMC inflammation
     and within-CD3D+ T-cell Type-I IFN/ISG activity, unflagged Q1+Q3 vs flagged Q2+Q4).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
    OI_SLATE,
    OI_TEAL,
    OI_VERMILION,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_colorbar,
    style_open_axes,
    sync_manuscript_copy,
)

CMAP_FPR = LinearSegmentedColormap.from_list(
    "cbc_fpr_div",
    ["#084594", "#4292C6", "#DCEAF5", "#F8F9FA", "#FDD49E", "#E6550D", "#8B1A1A"],
    N=256,
)

CMAP_HEX = LinearSegmentedColormap.from_list(
    "cbc_hex_blue",
    ["#EEF4FA", "#9ECAE1", "#4292C6", "#1D5E96", "#08306B"],
    N=256,
)


def main() -> None:
    apply_cbc_style()

    df_sim = pd.read_csv(RESULTS_DIR / "manifold_shift_simulation.csv")
    df_scat = pd.read_csv(RESULTS_DIR / "viz_lisi_vs_deff_scatter.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    df_cov = pd.read_csv(RESULTS_DIR / "covid_biological_validation.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 7.00))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 1.06],
        width_ratios=[1.00, 1.05],
        hspace=0.56, wspace=0.38,
        left=0.105, right=0.925, top=0.935, bottom=0.072,
    )

    # ==================================================================
    # Panel a: Controlled Low-D Manifold-Shift Phase Heatmap (Theorem 1)
    # ==================================================================
    gs_a = outer[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.06)
    ax_a = fig.add_subplot(gs_a[0, 0])
    piv = df_sim.pivot_table(index="shift_ratio", columns="N_ref", values="fpr_pct", aggfunc="mean")
    ratios = piv.index.to_numpy(dtype=float)
    n_vals = piv.columns.to_numpy(dtype=int)
    mat_sim = piv.to_numpy(dtype=float)

    norm_fpr = TwoSlopeNorm(vmin=0.0, vcenter=10.0, vmax=100.0)
    im_a = ax_a.imshow(mat_sim, cmap=CMAP_FPR, norm=norm_fpr, aspect="auto")

    for r_i in range(mat_sim.shape[0]):
        for c_i in range(mat_sim.shape[1]):
            v = mat_sim[r_i, c_i]
            txt_c = "white" if v >= 58.0 else INK
            ax_a.text(
                c_i, r_i, f"{v:.0f}" if v >= 99.5 else f"{v:.1f}",
                ha="center", va="center", fontsize=FS_TICK,
                fontweight="bold" if (r_i == 0 or v >= 50.0) else "normal",
                color=txt_c,
            )

    ax_a.axhline(0.5, color=INK, ls="--", lw=0.95)
    ax_a.set_xticks(np.arange(len(n_vals)))
    ax_a.set_xticklabels([f"{n // 1000}k" if n >= 1000 else str(n) for n in n_vals], fontsize=FS_TICK)
    ax_a.set_yticks(np.arange(len(ratios)))
    ax_a.set_yticklabels([f"{r:.0f}$\\sigma_\\perp$" if r > 0 else "0 (null)" for r in ratios], fontsize=FS_TICK)
    ax_a.set_xticks(np.arange(-0.5, len(n_vals), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(ratios), 1), minor=True)
    ax_a.grid(which="minor", color="white", ls="-", lw=0.95)
    ax_a.tick_params(which="minor", length=0)
    for sp in ax_a.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.75)

    ax_a.set_xlabel("Single-donor $N_{\\mathrm{ref}}$", fontsize=FS_LABEL)
    ax_a.set_ylabel("Transverse shift $\\Delta_{\\mathrm{donor}}$", fontsize=FS_LABEL)
    ax_a.set_title("Controlled manifold shift ($m = 3$)", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_a, "a", dx=-0.30, dy=1.06)

    cax_a = fig.add_subplot(gs_a[0, 1])
    cb_a = fig.colorbar(im_a, cax=cax_a)
    style_colorbar(cb_a, "FPR (%)", ticks=[0, 10, 50, 100], labelpad=2.5)

    # ==================================================================
    # Panel b: Adaptive-Median D_eff(x) vs Official harmonypy donor-iLISI
    # ==================================================================
    gs_b = outer[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.06)
    ax_b = fig.add_subplot(gs_b[0, 0])
    style_open_axes(ax_b, grid_axis=None)

    x_lisi = df_scat["lisi30"].to_numpy(dtype=float)
    y_deff = df_scat["d_eff"].to_numpy(dtype=float)
    hb = ax_b.hexbin(
        x_lisi, y_deff, gridsize=34, cmap=CMAP_HEX,
        norm=LogNorm(vmin=1, vmax=350), mincnt=1, linewidths=0.15, edgecolors="none", zorder=2,
    )
    lim_hi = max(float(np.percentile(y_deff, 99.5)), float(np.percentile(x_lisi, 99.5))) + 0.35
    lim_hi = min(max(lim_hi, 6.2), 7.8)
    ax_b.plot([0.9, lim_hi], [0.9, lim_hi], color=INK, ls="--", lw=0.90, zorder=3)
    ax_b.axvline(2.0, color=OI_VERMILION, ls=":", lw=0.95, zorder=3)
    ax_b.axhline(2.0, color=OI_VERMILION, ls=":", lw=0.95, zorder=3)

    rho_pool = float(spearmanr(x_lisi, y_deff).statistic)
    agree_pool = float(np.mean((x_lisi < 2.0) == (y_deff < 2.0)) * 100.0)
    ax_b.text(
        0.97, 0.018,
        f"$\\rho = {rho_pool:.2f}$, $<2$ agree: {agree_pool:.1f}%",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=FS_TICK, color=INK, zorder=5,
    )

    ax_b.set_xlim(0.85, lim_hi)
    ax_b.set_ylim(0.85, lim_hi)
    ax_b.set_xticks([1, 2, 3, 4, 5, 6])
    ax_b.set_yticks([1, 2, 3, 4, 5, 6])
    ax_b.set_xlabel("Official donor-iLISI (perp = 30)", fontsize=FS_LABEL)
    ax_b.set_ylabel("DonorSupport $D_{\\mathrm{eff}}(x)$", fontsize=FS_LABEL)
    ax_b.set_title("Concordance with donor-iLISI", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_b, "b", dx=-0.26, dy=1.06)

    cax_b = fig.add_subplot(gs_b[0, 1])
    cb_b = fig.colorbar(hb, cax=cax_b)
    style_colorbar(cb_b, "Cells", ticks=[1, 10, 100], labelpad=4.0)
    cb_b.ax.set_yticklabels(["1", "10", "100"])

    # ==================================================================
    # Panel c: Full 34-Donor Per-Donor FPR Dispersion (Cell LOO vs LODO)
    # ==================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    style_open_axes(ax_c, grid_axis="x")
    ax_c.axvline(10.0, color=INK, ls="--", lw=0.90, zorder=1)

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
            ax_c.plot([v_cell[j], v_lodo[j]], [yi + offs[j], yi + offs[j]], color="#CBD2D9", lw=0.75, zorder=2)

        ax_c.scatter(
            v_cell, yi + offs, s=20, facecolors="white", edgecolors=OI_VERMILION,
            linewidths=0.90, zorder=3,
        )
        ax_c.scatter(
            v_lodo, yi + offs, s=22, c=OI_BLUE, edgecolors=INK,
            linewidths=0.45, zorder=4,
        )

        q25, med, q75 = np.percentile(v_lodo, [25, 50, 75])
        ax_c.plot([q25, q75], [yi - 0.34, yi - 0.34], color=INK, lw=1.6, zorder=4.5)
        ax_c.scatter([med], [yi - 0.34], s=20, marker="|", color=INK, linewidths=1.6, zorder=5)

        for j in range(n_d):
            if v_lodo[j] > 15.0:
                if abs(v_cell[j] - v_lodo[j]) < 8.5 and v_cell[j] > v_lodo[j]:
                    ax_c.text(
                        v_lodo[j] - 1.1, yi + offs[j], d_ids[j],
                        va="center", ha="right", fontsize=FS_TICK, color=INK, zorder=6,
                    )
                else:
                    ax_c.text(
                        v_lodo[j] + 1.1, yi + offs[j], d_ids[j],
                        va="center", ha="left", fontsize=FS_TICK, color=INK, zorder=6,
                    )

    for sep in (0.5, 1.5, 2.5, 3.5):
        ax_c.axhline(sep, color="#E6EAF0", lw=0.60, zorder=0)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([lbl for _, lbl in cohort_rows], fontsize=FS_TICK)
    ax_c.set_xlim(-0.5, 42.0)
    ax_c.set_ylim(-0.62, 4.55)
    ax_c.set_xticks([0, 10, 20, 30, 40])
    ax_c.set_xlabel("Per-donor FPR (%) at $\\alpha = 10\\%$", fontsize=FS_LABEL)
    ax_c.set_title("Per-donor FPR across 34 donors", fontsize=FS_TITLE, pad=36.0)
    h_cell = plt.Line2D([], [], color="none", marker="o", ms=4.8, markerfacecolor="white", markeredgecolor=OI_VERMILION, markeredgewidth=0.95)
    h_lodo = plt.Line2D([], [], color="none", marker="o", ms=4.8, markerfacecolor=OI_BLUE, markeredgecolor=INK, markeredgewidth=0.45)
    h_iqr = plt.Line2D([], [], color=INK, lw=1.6, marker="|", ms=5.5, markeredgewidth=1.5)
    ax_c.legend(
        handles=[h_cell, h_lodo, h_iqr],
        labels=["Cell LOO", "LODO", "Median & IQR"],
        loc="lower center", bbox_to_anchor=(0.50, 1.03),
        ncol=3, fontsize=FS_TICK, frameon=False,
        handlelength=1.1, handletextpad=0.25, columnspacing=0.60, borderaxespad=0.0,
    )
    panel_tag(ax_c, "c", dx=-0.27, dy=1.22)

    # ==================================================================
    # Panel d: Patient-Aggregated Severe COVID-19 Bio Validation (n = 4)
    # ==================================================================
    gs_d = outer[1, 1].subgridspec(1, 2, wspace=0.44)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    hlth_infl = float(df_cov[(df_cov["cohort"] == "Lee2020_Healthy_Ref") & (df_cov["stratum"] == "All_PBMC")]["infl_mean"].mean())
    hlth_t_isg = float(df_cov[(df_cov["cohort"] == "Lee2020_Healthy_Ref") & (df_cov["stratum"] == "T_cell")]["isg_mean"].mean())

    patients = ["SW103", "SW117", "SW118", "SW119"]
    p_markers = ["o", "s", "^", "D"]
    p_cols = [OI_BLUE, OI_TEAL, OI_AMBER, OI_VERMILION]

    def _plot_paired_bio(ax, stratum: str, col: str, hlth_ref: float, ylabel: str, title: str) -> None:
        style_open_axes(ax, grid_axis="y")
        ax.axhline(hlth_ref, color=OI_SLATE, ls="--", lw=0.95, zorder=1)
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

    _plot_paired_bio(
        ax_d1, "All_PBMC", "infl_mean", hlth_infl,
        "Inflammation score", "All PBMC",
    )
    _plot_paired_bio(
        ax_d2, "T_cell", "isg_mean", hlth_t_isg,
        "IFN / ISG score", "$\\mathit{CD3D}^+$ T cells",
    )

    h_pats = [
        plt.Line2D([], [], color=c, marker=m, ms=4.8, lw=1.2, markerfacecolor=c, markeredgecolor=INK, markeredgewidth=0.4, label=p)
        for p, m, c in zip(patients, p_markers, p_cols)
    ]
    h_ref = plt.Line2D([], [], color=OI_SLATE, ls="--", lw=1.0, label="Healthy")
    p_d1 = ax_d1.get_position()
    p_d2 = ax_d2.get_position()
    fig.legend(
        handles=h_pats + [h_ref],
        loc="lower center", bbox_to_anchor=((p_d1.x0 + p_d2.x1) / 2.0, p_d1.y1 + 0.004),
        ncol=3, fontsize=FS_TICK, frameon=False,
        handlelength=1.15, handletextpad=0.25, columnspacing=0.65,
    )
    panel_tag(ax_d1, "d", dx=-0.52, dy=1.22)

    fig.savefig(FIG_DIR / "FigS1_targeted_verification.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "FigS1_targeted_verification.pdf", "FigS1_targeted_verification")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'FigS1_targeted_verification.pdf'}")


if __name__ == "__main__":
    main()
