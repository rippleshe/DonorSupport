"""Figure 3: Neither Query Confidence nor Batch Integration Can Replace Donor-Support Auditing.

Design (ZERO spaghetti line charts!):
  Top Row (a-c): Exact tie-broken 2D Selective Orthogonality Phase Planes at Nested LODO threshold
                 (Known-Cell Label Risk % vs. Unconditional Novel Recall %, 100% -> 50% coverage)
                 comparing D_eff(x), N_Kish(x), VoteConf, SingleR-style CorrDelta, and RandomAbstain.
  Bottom Row (d-e):
    d: 2D Nested / Inner-Joint LODO Batch Integration Trade-Off Frontier (Novelty AUROC % vs. Calibrated Recall %)
       with fair Inner-Joint Harmony LODO (zero calibration bias).
    e: Structural vs. Shift-Driven Monopoly Persistence Dumbbell (PCA -> Symphony-LODO) in Baron and
       HCA Heart Full (3 protocols), explicitly contrasting HCA Heart Nuclei-only (9.8% -> 0.03%).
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
    OI_PURPLE,
    OI_SLATE,
    OI_TEAL,
    OI_VERMILION,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)


def _donor_mean(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    per_d = df.groupby(group_cols + ["test_donor"], as_index=False)[value_cols].mean()
    return per_d.groupby(group_cols, as_index=False)[value_cols].mean()


def main() -> None:
    apply_cbc_style()

    df_rc = pd.read_csv(RESULTS_DIR / "risk_coverage_orthogonality.csv")
    df_int = pd.read_csv(RESULTS_DIR / "integration_tradeoff_summary.csv")
    df_mono = pd.read_csv(RESULTS_DIR / "monopoly_summary_all_cohorts.csv")
    df_sel = pd.read_csv(RESULTS_DIR / "monopoly_selective_transfer.csv").set_index("cohort")

    rc15 = df_rc[(df_rc["k"] == 15) & (df_rc["embedding"] == "Unintegrated_PCA")]
    int15 = df_int[df_int["k"] == 15]

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.00))
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.05, 1.15],
        hspace=0.46,
        left=0.075, right=0.985, top=0.892, bottom=0.095,
    )
    gs_top = outer[0].subgridspec(1, 3, wspace=0.28)
    gs_bot = outer[1].subgridspec(1, 2, width_ratios=[1.14, 1.0], wspace=0.44)

    # ==================================================================
    # Top Row (a-c): Exact Tie-Broken Selective Phase Planes (Nested LODO)
    # ==================================================================
    organs = [
        ("Baron_Pancreas", "ductal", "Baron pancreas (ductal)", (0.0, 5.5), (-3.0, 84.0)),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA heart (Atrial CM)", (0.0, 4.1), (9.5, 34.0)),
        ("Kang_PBMC", "B", "Kang PBMC (B cells)", (2.0, 21.5), (-2.0, 54.0)),
    ]
    strat_styles = [
        ("D_eff", OI_BLUE, "o", "-", "$D_{\\mathrm{eff}}(x)$ (donor support)", True),
        ("N_Kish", OI_SLATE, "D", "--", "$N_{\\mathrm{Kish}}(x)$ (weight ESS)", True),
        ("VoteConf", OI_PURPLE, "^", "-", "VoteConf (query label)", True),
        ("CorrDelta", OI_AMBER, "s", ":", "CorrDelta (SingleR-style)", False),
        ("RandomAbstain", "#7F8C9B", "v", "-.", "Random abstention", False),
    ]

    top_handles, top_labels = [], []
    for col_i, (cname, nct, title, xlim, ylim) in enumerate(organs):
        ax = fig.add_subplot(gs_top[0, col_i])
        style_open_axes(ax, grid_axis="both")
        sub = rc15[(rc15["cohort"] == cname) & (rc15["novel_ct"] == nct)]
        agg = _donor_mean(sub, ["strategy", "coverage_pct"], ["sel_label_risk_pct", "uncond_novel_recall_pct"])

        x0 = y0 = None
        for st, col, mk, ls, lbl, filled in strat_styles:
            s = agg[agg["strategy"] == st].sort_values("coverage_pct", ascending=False)
            xs = s["sel_label_risk_pct"].to_numpy()
            ys = s["uncond_novel_recall_pct"].to_numpy()
            if x0 is None:
                x0, y0 = xs[0], ys[0]
            lw = 1.70 if st in ("D_eff", "VoteConf") else (1.10 if st == "RandomAbstain" else 1.30)
            z = 4.2 if st == "D_eff" else (2.5 if st == "RandomAbstain" else 3.2)
            ax.plot(xs, ys, color=col, ls=ls, lw=lw, zorder=z)
            if st != "RandomAbstain":
                ax.scatter(xs[1:-1], ys[1:-1], s=9, c=col, alpha=0.55, linewidths=0, zorder=z + 0.2)
            if filled:
                ax.scatter(xs[-1], ys[-1], s=36, marker=mk, c=col, edgecolors=INK, linewidths=0.65, zorder=5)
            else:
                ax.scatter(xs[-1], ys[-1], s=48, marker=mk, facecolors="white", edgecolors=col, linewidths=1.25, zorder=5.5)

            if st != "RandomAbstain" and np.hypot(xs[-1] - xs[-2], ys[-1] - ys[-2]) > 0.25:
                ax.annotate(
                    "", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, mutation_scale=7.5, shrinkA=0, shrinkB=4),
                    zorder=4.5,
                )
            if col_i == 0:
                h_leg = plt.Line2D(
                    [], [], color=col, ls=ls, lw=lw, marker=mk, ms=5.0,
                    markerfacecolor=col if filled else "white",
                    markeredgecolor=INK if filled else col,
                    markeredgewidth=0.55 if filled else 1.2,
                )
                top_handles.append(h_leg)
                top_labels.append(lbl)

        st_h = ax.scatter(x0, y0, s=68, marker="*", c=INK, edgecolors="white", linewidths=0.45, zorder=7)
        if col_i == 0:
            top_handles.insert(0, st_h)
            top_labels.insert(0, "100% coverage (start)")

        wb = dict(boxstyle="square,pad=0.07", facecolor="white", edgecolor="none", alpha=0.92)
        de_end = agg[(agg["strategy"] == "D_eff") & (agg["coverage_pct"] == 50)].iloc[0]
        vc_end = agg[(agg["strategy"] == "VoteConf") & (agg["coverage_pct"] == 50)].iloc[0]
        nk_end = agg[(agg["strategy"] == "N_Kish") & (agg["coverage_pct"] == 50)].iloc[0]
        if cname == "Baron_Pancreas":
            ax.text(de_end["sel_label_risk_pct"] + 0.16, de_end["uncond_novel_recall_pct"] + 2.2, f"$D_{{\\mathrm{{eff}}}}$: {de_end['uncond_novel_recall_pct']:.0f}%", ha="left", va="bottom", fontsize=6.6, fontweight="bold", color=INK, bbox=wb, zorder=7)
            ax.text(vc_end["sel_label_risk_pct"] + 0.34, vc_end["uncond_novel_recall_pct"] - 0.8, f"VoteConf: {vc_end['uncond_novel_recall_pct']:.1f}%", ha="left", va="center", fontsize=6.4, color=INK, bbox=wb, zorder=7)
        elif cname == "HCA_Heart_Nuclei":
            ax.text(nk_end["sel_label_risk_pct"] + 0.12, nk_end["uncond_novel_recall_pct"] + 0.8, f"$N_{{\\mathrm{{Kish}}}}$: {nk_end['uncond_novel_recall_pct']:.0f}%", ha="left", va="bottom", fontsize=6.2, color=INK, bbox=wb, zorder=7)
            ax.text(de_end["sel_label_risk_pct"] + 0.08, de_end["uncond_novel_recall_pct"] - 1.5, f"$D_{{\\mathrm{{eff}}}}$: {de_end['uncond_novel_recall_pct']:.0f}%", ha="left", va="top", fontsize=6.5, fontweight="bold", color=INK, bbox=wb, zorder=7)
            ax.text(vc_end["sel_label_risk_pct"] + 0.25, vc_end["uncond_novel_recall_pct"] - 0.8, f"VoteConf: {vc_end['uncond_novel_recall_pct']:.0f}%\n(sister CM)", ha="left", va="top", fontsize=5.9, linespacing=1.08, color=INK, bbox=wb, zorder=7)
        else:
            ax.text(de_end["sel_label_risk_pct"] - 0.2, de_end["uncond_novel_recall_pct"] + 3.0, f"$D_{{\\mathrm{{eff}}}}$: {de_end['uncond_novel_recall_pct']:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK, bbox=wb, zorder=7)
            ax.text(vc_end["sel_label_risk_pct"] - 0.1, vc_end["uncond_novel_recall_pct"] + 4.8, f"VoteConf: {vc_end['uncond_novel_recall_pct']:.1f}%", ha="left", va="bottom", fontsize=6.4, color=INK, bbox=wb, zorder=7)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Known-cell label risk (%)  $\\leftarrow$ better", fontsize=7.5)
        if col_i == 0:
            ax.set_ylabel("Uncond. novel recall (%)  $\\uparrow$ better", fontsize=7.7)
        ax.set_title(title, fontsize=8.4, pad=5.5)
        panel_tag(ax, ["a", "b", "c"][col_i], dx=-0.16 if col_i == 0 else -0.12, dy=1.06)

    fig.legend(
        handles=top_handles, labels=top_labels,
        loc="upper center", bbox_to_anchor=(0.525, 0.992),
        ncol=3, fontsize=7.0, frameon=False, columnspacing=1.15, handlelength=1.45, labelspacing=0.24,
    )

    # ==================================================================
    # Panel d: 2D Integration Trade-Off Frontier (Fair Nested / Inner-Joint LODO)
    # ==================================================================
    ax_d = fig.add_subplot(gs_bot[0, 0])
    style_open_axes(ax_d, grid_axis="both")

    int_m = _donor_mean(int15, ["cohort", "novel_ct", "embedding"], ["auroc_pct", "lodo_novel_rec_pct", "lodo_fpr_pct"])
    cohort_styles = [
        ("Baron_Pancreas", "ductal", "Baron", OI_VERMILION),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA heart", OI_BLUE),
        ("Kang_PBMC", "B", "Kang PBMC", OI_TEAL),
    ]
    emb_markers = {
        "Unintegrated_PCA": ("o", 52, "Unintegrated PCA"),
        "Symphony_LODO": ("s", 48, "Symphony-LODO (nested)"),
        "Harmony_Joint": ("X", 58, "Harmony-Joint (inner LODO)"),
    }

    for cname, nct, cshort, ccol in cohort_styles:
        sub = int_m[(int_m["cohort"] == cname) & (int_m["novel_ct"] == nct)].set_index("embedding")
        xp, yp = float(sub.loc["Unintegrated_PCA", "auroc_pct"]), float(sub.loc["Unintegrated_PCA", "lodo_novel_rec_pct"])
        xs, ys = float(sub.loc["Symphony_LODO", "auroc_pct"]), float(sub.loc["Symphony_LODO", "lodo_novel_rec_pct"])
        xh, yh = float(sub.loc["Harmony_Joint", "auroc_pct"]), float(sub.loc["Harmony_Joint", "lodo_novel_rec_pct"])

        ax_d.annotate("", xy=(xs, ys), xytext=(xp, yp), arrowprops=dict(arrowstyle="-|>", color=ccol, lw=1.25, alpha=0.82, shrinkA=5, shrinkB=5), zorder=2)
        ax_d.annotate("", xy=(xh, yh), xytext=(xp, yp), arrowprops=dict(arrowstyle="-|>", color=ccol, lw=1.0, ls="--", alpha=0.55, shrinkA=5, shrinkB=5), zorder=2)

        for ename, (mk, sz, _) in emb_markers.items():
            xv = float(sub.loc[ename, "auroc_pct"])
            yv = float(sub.loc[ename, "lodo_novel_rec_pct"])
            ax_d.scatter(xv, yv, s=sz, marker=mk, c=ccol, edgecolors=INK, linewidths=0.72, zorder=4)

        wb_d = dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.90)
        if cshort == "Baron":
            ax_d.text(xp - 0.8, yp + 2.8, f"Baron PCA\n({yp:.0f}%)", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK, bbox=wb_d, zorder=6)
            ax_d.annotate(
                "Baron Sym.", xy=(xs - 0.8, ys - 0.3), xytext=(xs - 4.4, ys - 1.2),
                ha="right", va="center", fontsize=6.2, color=INK, bbox=wb_d,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.55, shrinkA=1, shrinkB=2),
                zorder=6,
            )
            ax_d.text(xh + 1.3, yh - 0.6, "Baron Harm.", ha="left", va="center", fontsize=6.2, color=INK, bbox=wb_d, zorder=6)
        elif cshort == "HCA heart":
            ax_d.text(xp + 0.9, yp - 3.6, "HCA PCA", ha="left", va="top", fontsize=6.5, fontweight="bold", color=INK, bbox=wb_d, zorder=6)
            ax_d.annotate(
                "HCA Sym.", xy=(xs - 0.5, ys + 0.8), xytext=(xs - 4.0, ys + 8.5),
                ha="right", va="bottom", fontsize=6.2, color=INK, bbox=wb_d,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.55, shrinkA=1, shrinkB=2),
                zorder=6,
            )
            ax_d.annotate(
                "HCA Harm.", xy=(xh - 0.7, yh - 0.6), xytext=(xh - 4.2, yh - 6.8),
                ha="right", va="top", fontsize=6.1, color=INK, bbox=wb_d,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.55, shrinkA=1, shrinkB=2),
                zorder=6,
            )
        else:
            ax_d.text(xp + 1.3, yp + 2.5, "Kang PCA", ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=INK, bbox=wb_d, zorder=6)
            ax_d.annotate(
                "Kang Sym./Harm.", xy=(xs + 0.7, 0.5 * (ys + yh)), xytext=(xs + 4.0, 0.5 * (ys + yh) - 1.5),
                ha="left", va="center", fontsize=6.0, color=INK, bbox=wb_d,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.55, shrinkA=1, shrinkB=2),
                zorder=6,
            )

    m_handles = [
        plt.Line2D([], [], color="none", marker=mk, ms=5.8, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.90)
        for mk, _, _ in emb_markers.values()
    ]
    c_handles = [
        plt.Line2D([], [], color="none", marker="o", ms=5.8, markerfacecolor=ccol, markeredgecolor=INK, markeredgewidth=0.60)
        for _, _, _, ccol in cohort_styles
    ]
    leg1 = ax_d.legend(
        handles=m_handles, labels=[v[2] for v in emb_markers.values()],
        loc="upper left", fontsize=6.2, borderaxespad=0.2, handletextpad=0.30, labelspacing=0.24,
    )
    ax_d.add_artist(leg1)
    ax_d.legend(
        handles=c_handles, labels=[c[2] for c in cohort_styles],
        loc="lower right", fontsize=6.2, borderaxespad=0.2, handletextpad=0.30, labelspacing=0.24,
    )
    ax_d.set_xlim(59.0, 99.0)
    ax_d.set_ylim(8.0, 89.0)
    ax_d.set_xlabel("Novel-type separation AUROC (%)")
    ax_d.set_ylabel("Deployed LODO recall at $\\alpha=10\\%$ (%)")
    ax_d.set_title("Batch integration trade-off (nested LODO)", fontsize=8.3, pad=5.5)
    panel_tag(ax_d, "d", dx=-0.16, dy=1.06)

    # ==================================================================
    # Panel e: Structural vs Shift-Driven Monopolies (Explicit Full vs Nuclei)
    # ==================================================================
    ax_e = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_e, grid_axis="x")

    dumb_specs = [
        ("Baron_Pancreas", "acinar", "Baron: Acinar"),
        ("Baron_Pancreas", "endothelial", "Baron: Endothelial"),
        ("HCA_Heart_Full", "Endothelial", "HCA full: Endothelial"),
        ("HCA_Heart_Full", "Lymphoid", "HCA full: Lymphoid"),
        ("HCA_Heart_Full", "Ventricular_Cardiomyocyte", "HCA full: Vent. CM"),
        ("HCA_Heart_Full", "Atrial_Cardiomyocyte", "HCA full: Atrial CM"),
    ]
    y_e = np.arange(len(dumb_specs))[::-1]
    for yi, (cname, ct, lbl) in zip(y_e, dumb_specs):
        row = df_mono[(df_mono["cohort"] == cname) & (df_mono["cell_type"] == ct)].iloc[0]
        v_pca = float(row["pct_below_deff2"])
        v_sym = float(row["symphony_pct_below_deff2"])
        ax_e.plot([v_pca, v_sym], [yi, yi], color=INK, lw=1.25, zorder=2)
        ax_e.scatter(v_pca, yi, s=40, marker="o", c=OI_VERMILION, edgecolors=INK, linewidths=0.65, zorder=3)
        ax_e.scatter(v_sym, yi, s=40, marker="s", c=OI_BLUE, edgecolors=INK, linewidths=0.65, zorder=4)
        hi = max(v_pca, v_sym)
        ax_e.text(hi + 3.5, yi, f"{v_pca:.0f}%$\\rightarrow${v_sym:.0f}%", va="center", ha="left", fontsize=6.4, color=INK)

    ax_e.axhline(1.5, color=INK, ls="--", lw=0.70, zorder=1)
    ax_e.text(130.0, 1.66, "Structural (persists)", ha="right", va="bottom", fontsize=6.2, fontweight="bold", color=INK)
    nuc_pca = float(df_sel.loc["HCA_Heart_Nuclei", "pct_unsupported_pca"])
    nuc_sym = float(df_sel.loc["HCA_Heart_Nuclei", "pct_unsupported_symphony"])
    ax_e.text(130.0, 1.32, f"Shift-driven (Nuclei: {nuc_pca:.1f}%$\\rightarrow${nuc_sym:.2f}%)", ha="right", va="top", fontsize=6.1, color=INK)

    h_p = plt.Line2D([], [], color="none", marker="o", ms=5.5, markerfacecolor=OI_VERMILION, markeredgecolor=INK, markeredgewidth=0.65)
    h_s = plt.Line2D([], [], color="none", marker="s", ms=5.5, markerfacecolor=OI_BLUE, markeredgecolor=INK, markeredgewidth=0.65)
    ax_e.legend(handles=[h_p, h_s], labels=["Unintegrated PCA", "Symphony-LODO"], loc="lower right", fontsize=6.4, borderaxespad=0.2)

    ax_e.set_yticks(y_e)
    ax_e.set_yticklabels([lbl for _, _, lbl in dumb_specs], fontsize=7.0)
    ax_e.set_xlim(-5, 134)
    ax_e.set_xticks([0, 25, 50, 75, 100])
    ax_e.set_xlabel("Low-support cells with $D_{\\mathrm{eff}}(x) < 2$ (%)")
    ax_e.set_title("Low donor support (Baron & HCA full)", fontsize=8.2, pad=5.5)
    panel_tag(ax_e, "e", dx=-0.38, dy=1.06)

    out_pdf = FIG_DIR / "Fig3_orthogonality_integration.pdf"
    sync_manuscript_copy(fig, out_pdf, "Fig3_orthogonality_integration")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
