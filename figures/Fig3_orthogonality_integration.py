"""Figure 3: Complementarity to Query Confidence and Organ-Dependent Batch Integration Trade-Offs.

Unified 2x2 bar-chart architecture (ZERO tangled polylines, ZERO multi-legend arrow scatters):
  Top Row (a-b) — Orthogonal Division of Labor at 50% Retained Coverage (shared 3-axis legend):
    a: Novel-cell recall retained (% of 100%-coverage recall) — D_eff(x) stays high (72%-100%)
       across distinct novel lineages while VoteConf & CorrDelta collapse to 1%-24% (sister CM near 50% random).
    b: Known-cell label risk (% of 100%-coverage risk) — mirror contrast: VoteConf & CorrDelta cut
       label risk to 14%-52% while D_eff(x) leaves label risk unchanged (replication axis, not certainty).
  Bottom Row (c-d) — Organ-Dependent Batch Integration Trade-Offs (shared embedding color coding):
    c: Deployed nested-LODO novel recall (%) across Unintegrated PCA, Symphony-LODO, and Harmony-Joint
       (PCA leads Baron & Kang; Symphony-LODO improves recall & cuts worst-donor FPR 32.7% -> 19.2% on multi-center HCA).
    d: Paired horizontal bars of low-support share (D_eff < 2, %) before vs. after Symphony-LODO,
       separating persistent structural donor gaps from resolved shift-driven gaps.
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

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.20))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.0, 1.0], wspace=0.26,
        left=0.075, right=0.985, top=0.885, bottom=0.555,
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.02, 1.0], wspace=0.45,
        left=0.075, right=0.985, top=0.415, bottom=0.090,
    )

    # ==================================================================
    # Top Row (a-b): Mirror-Contrast Complementarity Bars at 50% Coverage
    # ==================================================================
    benchmarks = [
        ("Baron_Pancreas", "ductal", "Baron\nductal"),
        ("HCA_Heart_Nuclei", "Myeloid", "HCA\nMyeloid"),
        ("Kang_PBMC", "B", "Kang\nB cells"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA\nAtrial CM\n(sister)"),
    ]
    strat_bars = [
        ("D_eff", OI_BLUE, "$D_{\\mathrm{eff}}(x)$ (donor support)"),
        ("VoteConf", OI_PURPLE, "VoteConf (query label)"),
        ("CorrDelta", OI_AMBER, "CorrDelta (SingleR-style)"),
    ]

    x_top = np.arange(len(benchmarks), dtype=float)
    w_top = 0.24

    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_open_axes(ax_a, grid_axis="y")
    style_open_axes(ax_b, grid_axis="y")

    # Subtle shading behind overlapping sister-lineage benchmark
    for ax in (ax_a, ax_b):
        ax.axvspan(2.50, 3.55, color="#F3F5F7", alpha=0.85, zorder=0)
        ax.axvline(2.50, color="#B8C2CC", ls=":", lw=0.80, zorder=1)

    ax_a.axhline(50.0, color=INK, ls="--", lw=0.85, zorder=1.5)
    ax_b.axhline(100.0, color=INK, ls="--", lw=0.85, zorder=1.5)

    for s_i, (st_key, col, lbl) in enumerate(strat_bars):
        rec_rel, risk_rel = [], []
        for cname, nct, _ in benchmarks:
            sub = rc15[(rc15["cohort"] == cname) & (rc15["novel_ct"] == nct)]
            agg = _donor_mean(sub, ["strategy", "coverage_pct"], ["sel_label_risk_pct", "uncond_novel_recall_pct"])
            r100 = float(agg[(agg["strategy"] == st_key) & (agg["coverage_pct"] == 100)]["uncond_novel_recall_pct"].iloc[0])
            r50 = float(agg[(agg["strategy"] == st_key) & (agg["coverage_pct"] == 50)]["uncond_novel_recall_pct"].iloc[0])
            k100 = float(agg[(agg["strategy"] == st_key) & (agg["coverage_pct"] == 100)]["sel_label_risk_pct"].iloc[0])
            k50 = float(agg[(agg["strategy"] == st_key) & (agg["coverage_pct"] == 50)]["sel_label_risk_pct"].iloc[0])
            rec_rel.append(100.0 * r50 / r100)
            risk_rel.append(100.0 * k50 / k100)

        xpos = x_top + (s_i - 1) * w_top
        ax_a.bar(xpos, rec_rel, width=w_top, color=col, edgecolor=INK, linewidth=0.52, label=lbl, zorder=3)
        ax_b.bar(xpos, risk_rel, width=w_top, color=col, edgecolor=INK, linewidth=0.52, zorder=3)

        for xi, rv in zip(xpos, rec_rel):
            ty = rv + 2.2
            if 44.0 <= ty <= 53.5:
                ty = 53.8
            ax_a.text(
                xi, ty, f"{rv:.0f}",
                ha="center", va="bottom", fontsize=6.1,
                fontweight="bold" if s_i == 0 else "normal", color=INK,
                bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=5,
            )
        for xi, kv in zip(xpos, risk_rel):
            ty = kv + 3.0
            if 92.0 <= ty <= 105.0:
                ty = 105.5
            ax_b.text(
                xi, ty, f"{kv:.0f}",
                ha="center", va="bottom", fontsize=6.1,
                fontweight="bold" if s_i == 1 else "normal", color=INK,
                bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=5,
            )

    ax_a.text(
        1.26, 52.8, "50% random", ha="center", va="bottom", fontsize=5.7, style="italic", color=INK,
        bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.92), zorder=6,
    )
    ax_b.text(
        0.26, 103.5, "100% baseline", ha="center", va="bottom", fontsize=5.7, style="italic", color=INK,
        bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.92), zorder=6,
    )

    for ax in (ax_a, ax_b):
        ax.set_xticks(x_top)
        ax.set_xticklabels([b[2] for b in benchmarks], fontsize=7.0)
        ax.set_xlim(-0.52, 3.55)

    ax_a.set_ylim(0, 118)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Retained novel recall (% of full)", fontsize=8.0)
    ax_a.set_title("Novel recall at 50% coverage ($\\uparrow$ better)", fontsize=8.5, pad=6.0)
    panel_tag(ax_a, "a", dx=-0.16, dy=1.06)

    ax_b.set_ylim(0, 165)
    ax_b.set_yticks([0, 50, 100, 150])
    ax_b.set_ylabel("Relative label risk (% of full)", fontsize=8.0)
    ax_b.set_title("Known-cell label risk at 50% coverage ($\\downarrow$ better)", fontsize=8.5, pad=6.0)
    panel_tag(ax_b, "b", dx=-0.16, dy=1.06)

    h_top, l_top = ax_a.get_legend_handles_labels()
    fig.legend(
        handles=h_top, labels=l_top,
        loc="upper center", bbox_to_anchor=(0.53, 0.978),
        ncol=3, fontsize=7.6, frameon=False, columnspacing=1.50, handlelength=1.35,
    )

    # ==================================================================
    # Panel c: Batch Integration Trade-Off (Deployed Nested-LODO Recall Bars)
    # ==================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_open_axes(ax_c, grid_axis="y")

    int_m = _donor_mean(int15, ["cohort", "novel_ct", "embedding"], ["auroc_pct", "lodo_novel_rec_pct", "lodo_fpr_pct"])
    int_max = int15.groupby(["cohort", "novel_ct", "embedding"], as_index=False)["lodo_fpr_pct"].max()

    organs_c = [
        ("Baron_Pancreas", "ductal", "Baron\n(single-center)"),
        ("Kang_PBMC", "B", "Kang\n(single-lane)"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA heart\n(multi-center)"),
    ]
    emb_bars = [
        ("Unintegrated_PCA", OI_VERMILION, "Unintegrated PCA"),
        ("Symphony_LODO", OI_BLUE, "Symphony-LODO (nested)"),
        ("Harmony_Joint", OI_SLATE, "Harmony-Joint (inner LODO)"),
    ]
    xc = np.arange(len(organs_c), dtype=float)
    wc = 0.25

    for e_i, (ename, col, lbl) in enumerate(emb_bars):
        recs = []
        for cname, nct, _ in organs_c:
            val = float(int_m[(int_m["cohort"] == cname) & (int_m["novel_ct"] == nct) & (int_m["embedding"] == ename)]["lodo_novel_rec_pct"].iloc[0])
            recs.append(val)
        xpos = xc + (e_i - 1) * wc
        ax_c.bar(xpos, recs, width=wc, color=col, edgecolor=INK, linewidth=0.52, label=lbl, zorder=3)
        for o_i, (xi, rv) in enumerate(zip(xpos, recs)):
            is_best = (o_i < 2 and e_i == 0) or (o_i == 2 and e_i == 1)
            ax_c.text(
                xi, rv + 1.5, f"{rv:.1f}",
                ha="center", va="bottom", fontsize=6.3,
                fontweight="bold" if is_best else "normal", color=INK,
                zorder=5,
            )

    # Subtle highlight on multi-center HCA showing why Symphony wins there
    hca_pca_max = float(int_max[(int_max["cohort"] == "HCA_Heart_Nuclei") & (int_max["novel_ct"] == "Atrial_Cardiomyocyte") & (int_max["embedding"] == "Unintegrated_PCA")]["lodo_fpr_pct"].iloc[0])
    hca_sym_max = float(int_max[(int_max["cohort"] == "HCA_Heart_Nuclei") & (int_max["novel_ct"] == "Atrial_Cardiomyocyte") & (int_max["embedding"] == "Symphony_LODO")]["lodo_fpr_pct"].iloc[0])
    ax_c.text(
        2.0, 50.5, f"Worst-donor FPR:\nPCA {hca_pca_max:.1f}% $\\rightarrow$ Sym. {hca_sym_max:.1f}%",
        ha="center", va="bottom", fontsize=6.0, color=INK,
        bbox=dict(boxstyle="square,pad=0.18", facecolor="#F4F8FC", edgecolor="#B8C8D8", linewidth=0.55),
        zorder=6,
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([o[2] for o in organs_c], fontsize=7.2)
    ax_c.set_xlim(-0.52, 2.58)
    ax_c.set_ylim(0, 90)
    ax_c.set_yticks([0, 20, 40, 60, 80])
    ax_c.set_ylabel("Deployed LODO recall at $\\alpha=10\\%$ (%)", fontsize=8.0)
    ax_c.set_title("Batch integration trade-off (nested LODO)", fontsize=8.5, pad=6.0)
    ax_c.legend(loc="upper right", fontsize=6.4, borderaxespad=0.18, handlelength=1.25, labelspacing=0.22)
    panel_tag(ax_c, "c", dx=-0.16, dy=1.06)

    # ==================================================================
    # Panel d: Low Donor Support Before vs. After Symphony-LODO (Paired Horizontal Bars)
    # ==================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_d, grid_axis="x")

    nuc_pca = float(df_sel.loc["HCA_Heart_Nuclei", "pct_unsupported_pca"])
    nuc_sym = float(df_sel.loc["HCA_Heart_Nuclei", "pct_unsupported_symphony"])

    bar_specs = [
        ("Baron: Acinar", float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "acinar")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "acinar")]["symphony_pct_below_deff2"].iloc[0])),
        ("Baron: Endothelial", float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "endothelial")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "Baron_Pancreas") & (df_mono["cell_type"] == "endothelial")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA full: Endothelial", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Endothelial")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Endothelial")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA full: Lymphoid", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Lymphoid")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Lymphoid")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA full: Vent. CM", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Ventricular_Cardiomyocyte")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Ventricular_Cardiomyocyte")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA nuclei (overall)", nuc_pca, nuc_sym),
    ]

    yd = np.arange(len(bar_specs))[::-1].astype(float)
    hd = 0.34
    for yi, (_, v_pca, v_sym) in zip(yd, bar_specs):
        ax_d.barh(yi + hd / 2, v_pca, height=hd, color=OI_VERMILION, edgecolor=INK, linewidth=0.50, label="Unintegrated PCA" if yi == yd[0] else None, zorder=3)
        ax_d.barh(yi - hd / 2, v_sym, height=hd, color=OI_BLUE, edgecolor=INK, linewidth=0.50, label="Symphony-LODO" if yi == yd[0] else None, zorder=3)
        hi = max(v_pca, v_sym)
        sym_str = f"{v_sym:.2f}%" if v_sym < 0.2 and v_sym > 0 else f"{v_sym:.0f}%"
        pca_str = f"{v_pca:.1f}%" if v_pca < 12 else f"{v_pca:.0f}%"
        ax_d.text(hi + 2.5, yi, f"{pca_str} $\\rightarrow$ {sym_str}", va="center", ha="left", fontsize=6.2, color=INK)

    ax_d.axhline(1.5, color=INK, ls="--", lw=0.75, zorder=1.5)
    ax_d.text(124.0, 1.66, "Structural gaps (persist)", ha="right", va="bottom", fontsize=6.1, fontweight="bold", color=INK)
    ax_d.text(124.0, 1.32, "Shift-driven (resolved)", ha="right", va="top", fontsize=6.1, style="italic", color=INK)

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([b[0] for b in bar_specs], fontsize=7.0)
    ax_d.set_xlim(0, 128)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Low-support cells with $D_{\\mathrm{eff}}(x) < 2$ (%)", fontsize=8.0)
    ax_d.set_title("Low donor support: PCA vs. Symphony", fontsize=8.5, pad=6.0)
    ax_d.legend(loc="lower right", fontsize=6.4, borderaxespad=0.18, handlelength=1.25, labelspacing=0.22)
    panel_tag(ax_d, "d", dx=-0.38, dy=1.06)

    out_pdf = FIG_DIR / "Fig3_orthogonality_integration.pdf"
    sync_manuscript_copy(fig, out_pdf, "Fig3_orthogonality_integration")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
