"""Supplementary Figure S1: Targeted Verification Audits (ZERO spaghetti line charts!).

2 x 2 Elsevier CBC pure-black Arial vector layout:
  a: Controlled low-D manifold-shift phase heatmap (Theorem 1: m=3 in R^30, Delta_donor/sigma_perp x N_ref).
  b: DonorSupport closed-form adaptive-median D_eff(x) vs official harmonypy donor-iLISI (perp=30) concordance.
  c: Full 34-donor paired per-donor FPR dispersion (Cell LOO vs Nested LODO, median + IQR + outlier labels).
  d: Patient-aggregated Severe COVID-19 biological validation (n=4 paired patients: All-PBMC myeloid inflammation
     and depth-matched within-CD3D+ T-cell Type-I IFN/ISG activity, unflagged Q1+Q3 vs flagged Q2+Q4).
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
    df_lisi = pd.read_csv(RESULTS_DIR / "lisi_concordance_summary.csv")
    df_scat = pd.read_csv(RESULTS_DIR / "viz_lisi_vs_deff_scatter.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    df_cov = pd.read_csv(RESULTS_DIR / "covid_biological_validation.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.25))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 1.06],
        width_ratios=[1.02, 1.05],
        hspace=0.40, wspace=0.34,
        left=0.085, right=0.915, top=0.940, bottom=0.082,
    )

    # ==================================================================
    # Panel a: Controlled Low-D Manifold-Shift Phase Heatmap (Theorem 1)
    # ==================================================================
    gs_a = outer[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.06)
    ax_a = fig.add_subplot(gs_a[0, 0])
    piv = df_sim.pivot_table(index="shift_ratio", columns="N_ref", values="fpr_pct", aggfunc="mean")
    ratios = piv.index.to_numpy(dtype=float)
    n_vals = piv.columns.to_numpy(dtype=int)
    mat_sim = piv.to_numpy(dtype=float)

    q_sim = df_sim.groupby("N_ref")["q90_noiseless"].mean()
    slope_emp = float(np.polyfit(np.log(q_sim.index.to_numpy(dtype=float)), np.log(q_sim.to_numpy(dtype=float)), 1)[0])

    norm_fpr = TwoSlopeNorm(vmin=0.0, vcenter=10.0, vmax=100.0)
    im_a = ax_a.imshow(mat_sim, cmap=CMAP_FPR, norm=norm_fpr, aspect="auto")

    for r_i in range(mat_sim.shape[0]):
        for c_i in range(mat_sim.shape[1]):
            v = mat_sim[r_i, c_i]
            txt_c = "white" if v >= 58.0 else INK
            ax_a.text(
                c_i, r_i, f"{v:.0f}" if v >= 99.5 else f"{v:.1f}",
                ha="center", va="center", fontsize=6.4,
                fontweight="bold" if (r_i == 0 or v >= 50.0) else "normal",
                color=txt_c,
            )

    # Highlight the zero-shift row (Delta = 0)
    ax_a.axhline(0.5, color=INK, ls="--", lw=0.95)
    ax_a.set_xticks(np.arange(len(n_vals)))
    ax_a.set_xticklabels([f"{n:,}" if n >= 1000 else str(n) for n in n_vals], fontsize=6.8)
    ax_a.set_yticks(np.arange(len(ratios)))
    ax_a.set_yticklabels([f"{r:.0f}$\\sigma_\\perp$" if r > 0 else "0 (null)" for r in ratios], fontsize=7.0)
    ax_a.set_xticks(np.arange(-0.5, len(n_vals), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(ratios), 1), minor=True)
    ax_a.grid(which="minor", color="white", ls="-", lw=0.85)
    ax_a.tick_params(which="minor", length=0)
    for sp in ax_a.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.70)

    ax_a.set_xlabel("Single-donor reference size $N_{\\mathrm{ref}}$")
    ax_a.set_ylabel("Transverse shift $\\Delta_{\\mathrm{donor}}$")
    ax_a.set_title(f"Controlled manifold shift ($m=3$ in $\\mathbb{{R}}^{{30}}$; slope {slope_emp:.2f})", fontsize=8.0, pad=5.5)
    panel_tag(ax_a, "a", dx=-0.22, dy=1.08)

    cax_a = fig.add_subplot(gs_a[0, 1])
    cb_a = fig.colorbar(im_a, cax=cax_a)
    style_colorbar(cb_a, "FPR (%)", ticks=[0, 10, 50, 100], labelpad=2.0)

    # ==================================================================
    # Panel b: Adaptive-Median D_eff(x) vs Official harmonypy donor-iLISI
    # ==================================================================
    gs_b = outer[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.06)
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
    df_mgt = pd.read_csv(RESULTS_DIR / "lisi_matched_graph_timing.csv")
    mgt_g = df_mgt[df_mgt["k_graph"] == 50].groupby("cohort")[["vec_kernel_speedup", "kernel_speedup"]].mean()
    v_lo, v_hi = float(mgt_g["vec_kernel_speedup"].min()), float(mgt_g["vec_kernel_speedup"].max())
    h_lo, h_hi = float(mgt_g["kernel_speedup"].min()), float(mgt_g["kernel_speedup"].max())
    ax_b.text(
        0.97, 0.06,
        f"Pooled Spearman $\\rho = {rho_pool:.2f}$\n"
        f"$<2$ agreement $= {agree_pool:.1f}\\%$\n"
        f"Matched-graph ($k=50$):\n"
        f"  {v_lo:.1f}–{v_hi:.1f}$\\times$ vs vec. LISI\n"
        f"  {h_lo:.0f}–{h_hi:.0f}$\\times$ vs harmonypy",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.8, color=INK,
        bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor="#B8C0CC", linewidth=0.55, alpha=0.95),
        zorder=5,
    )

    ax_b.set_xlim(0.85, lim_hi)
    ax_b.set_ylim(0.85, lim_hi)
    ax_b.set_xticks([1, 2, 3, 4, 5, 6])
    ax_b.set_yticks([1, 2, 3, 4, 5, 6])
    ax_b.set_xlabel("Official harmonypy donor-iLISI (perp = 30)")
    ax_b.set_ylabel("DonorSupport $D_{\\mathrm{eff}}(x)$ ($k_{\\mathrm{bw}}=50$)")
    ax_b.set_title("Concordance with official donor-iLISI", fontsize=8.1, pad=5.5)
    panel_tag(ax_b, "b", dx=-0.20, dy=1.08)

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
    ax_c.axvline(15.0, color="#B8C0CC", ls=":", lw=0.80, zorder=1)

    c10 = df_cal[df_cal["alpha_pct"] == 10]
    cohort_rows = [
        ("Baron_Pancreas", "Baron (4)"),
        ("HCA_Heart_Nuclei", "HCA (14)"),
        ("Lee2020_Healthy_PBMC", "Lee Hlth (4)"),
        ("Lee2020_Mild_PBMC", "Lee Mild (4)"),
        ("Kang_PBMC", "Kang (8)"),
    ]
    y_pos = np.arange(len(cohort_rows))[::-1]
    rng = np.random.default_rng(42)

    for yi, (cname, _) in zip(y_pos, cohort_rows):
        sub = c10[c10["cohort"] == cname].sort_values("lodo_fpr_pct")
        v_cell = sub["cell_fpr_pct"].to_numpy(dtype=float)
        v_lodo = sub["lodo_fpr_pct"].to_numpy(dtype=float)
        d_ids = sub["test_donor"].to_numpy(dtype=str)
        n_d = len(v_lodo)
        offs = np.linspace(-0.22, 0.22, n_d) if n_d > 1 else np.array([0.0])

        # Thin donor pairing segments
        for j in range(n_d):
            ax_c.plot([v_cell[j], v_lodo[j]], [yi + offs[j], yi + offs[j]], color="#CBD2D9", lw=0.75, zorder=2)

        ax_c.scatter(
            v_cell, yi + offs, s=18, facecolors="white", edgecolors=OI_VERMILION,
            linewidths=0.90, label="Cell-level LOO" if yi == y_pos[0] else None, zorder=3,
        )
        ax_c.scatter(
            v_lodo, yi + offs, s=20, c=OI_BLUE, edgecolors=INK,
            linewidths=0.45, label="Nested LODO" if yi == y_pos[0] else None, zorder=4,
        )

        # Cohort LODO IQR bar + bold median tick just below strip
        q25, med, q75 = np.percentile(v_lodo, [25, 50, 75])
        ax_c.plot([q25, q75], [yi - 0.34, yi - 0.34], color=INK, lw=1.6, zorder=4.5)
        ax_c.scatter([med], [yi - 0.34], s=18, marker="|", color=INK, linewidths=1.6, zorder=5)

        # Label extreme LODO donors (> 15%)
        for j in range(n_d):
            if v_lodo[j] > 15.0:
                ax_c.text(
                    v_lodo[j] + 0.75, yi + offs[j], d_ids[j],
                    va="center", ha="left", fontsize=5.8, fontweight="bold", color=INK, zorder=6,
                )

    for sep in (0.5, 1.5, 2.5, 3.5):
        ax_c.axhline(sep, color="#E6EAF0", lw=0.60, zorder=0)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([lbl for _, lbl in cohort_rows], fontsize=7.0)
    ax_c.set_xlim(-0.5, 39.0)
    ax_c.set_ylim(-0.62, 4.55)
    ax_c.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
    ax_c.set_xlabel("Per-donor known-cell FPR (%) at $\\alpha = 10\\%$")
    ax_c.set_title("Per-donor FPR dispersion across all 34 donors", fontsize=8.1, pad=5.5)
    h_cell = plt.Line2D([], [], color="none", marker="o", ms=4.5, markerfacecolor="white", markeredgecolor=OI_VERMILION, markeredgewidth=0.95)
    h_lodo = plt.Line2D([], [], color="none", marker="o", ms=4.6, markerfacecolor=OI_BLUE, markeredgecolor=INK, markeredgewidth=0.45)
    h_iqr = plt.Line2D([], [], color=INK, lw=1.6, marker="|", ms=5.5, markeredgewidth=1.5)
    leg_c = ax_c.legend(
        handles=[h_cell, h_lodo, h_iqr],
        labels=["Cell-level LOO", "Nested LODO", "LODO median & IQR"],
        loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.95, handletextpad=0.30,
    )
    leg_c.get_frame().set_linewidth(0.50)
    panel_tag(ax_c, "c", dx=-0.22, dy=1.08)

    # ==================================================================
    # Panel d: Patient-Aggregated Severe COVID-19 Bio Validation (n = 4)
    # ==================================================================
    gs_d = outer[1, 1].subgridspec(1, 2, wspace=0.46)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    hlth_infl = float(df_cov[(df_cov["cohort"] == "Lee2020_Healthy_Ref") & (df_cov["stratum"] == "All_PBMC")]["infl_mean"].mean())
    hlth_t_isg = float(df_cov[(df_cov["cohort"] == "Lee2020_Healthy_Ref") & (df_cov["stratum"] == "T_cell")]["isg_mean"].mean())

    patients = ["SW103", "SW117", "SW118", "SW119"]
    p_markers = ["o", "s", "^", "D"]
    p_cols = [OI_BLUE, OI_TEAL, OI_AMBER, OI_VERMILION]

    def _plot_paired_bio(ax, stratum: str, col: str, hlth_ref: float, ylabel: str, title: str, show_leg: bool, hlth_left: bool = False, hlth_lbl: str = "Healthy") -> None:
        style_open_axes(ax, grid_axis="y")
        ax.axhline(hlth_ref, color=OI_SLATE, ls="--", lw=0.85, zorder=1)
        sub_s = df_cov[(df_cov["cohort"] == "Lee2020_Severe_COVID19") & (df_cov["stratum"] == stratum)]
        u_vals, f_vals = [], []
        for pat, mk, col_p in zip(patients, p_markers, p_cols):
            vu = float(sub_s[(sub_s["patient"] == pat) & (sub_s["group"] == "Unflagged_Q1_Q3")][col].iloc[0])
            vf = float(sub_s[(sub_s["patient"] == pat) & (sub_s["group"] == "Flagged_Q2_Q4")][col].iloc[0])
            u_vals.append(vu)
            f_vals.append(vf)
            ax.plot([0, 1], [vu, vf], color=col_p, lw=1.35, alpha=0.88, zorder=2.5)
            ax.scatter([0], [vu], s=26, marker=mk, facecolors="white", edgecolors=col_p, linewidths=1.0, zorder=3.5)
            ax.scatter([1], [vf], s=28, marker=mk, c=col_p, edgecolors=INK, linewidths=0.45, label=pat, zorder=4)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Unflagged\n(Q1+Q3)", "Flagged\n(Q2+Q4)"], fontsize=6.4)
        ax.set_xlim(-0.28, 1.28)
        ax.set_ylabel(ylabel, fontsize=7.0)
        ax.set_title(title, fontsize=7.4, pad=5.0)
        y_top = max(max(f_vals), max(u_vals)) * 1.24
        ax.set_ylim(0, y_top)
        ax.text(
            0.03, 0.96, f"4/4 patients rise\n({np.mean(u_vals):.2f}$\\rightarrow${np.mean(f_vals):.2f})",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.7, fontweight="bold", color=INK,
            bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="#D0D7DE", linewidth=0.45, alpha=0.92),
            zorder=5,
        )
        if hlth_left:
            ax.text(-0.24, hlth_ref - y_top * 0.025, hlth_lbl, ha="left", va="top", fontsize=5.5, style="italic", color=INK)
        else:
            ax.text(1.24, hlth_ref + y_top * 0.025, hlth_lbl, ha="right", va="bottom", fontsize=5.5, style="italic", color=INK)
        if show_leg:
            leg_d = ax.legend(loc="lower right", fontsize=5.3, ncol=2, columnspacing=0.40, handletextpad=0.18, frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.94)
            leg_d.get_frame().set_linewidth(0.45)

    _plot_paired_bio(
        ax_d1, "All_PBMC", "infl_mean", hlth_infl,
        "Inflammation (5 genes)", "All PBMC (myeloid+plt.)", show_leg=True, hlth_left=False, hlth_lbl="Healthy PBMC",
    )
    _plot_paired_bio(
        ax_d2, "T_cell", "isg_mean", hlth_t_isg,
        "Type-I IFN / ISG (14 genes)", "$\\mathit{CD3D}^+$ T cells: IFN/ISG", show_leg=False, hlth_left=True, hlth_lbl="Healthy T",
    )
    panel_tag(ax_d1, "d", dx=-0.50, dy=1.08)

    out_pdf = FIG_DIR / "FigS1_targeted_verification.pdf"
    sync_manuscript_copy(fig, out_pdf, "FigS1_targeted_verification")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
