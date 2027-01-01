"""Figure 3: Complementarity to Query Confidence and Organ-Dependent Batch Integration Trade-Offs.

Clean 2x2 unified bar-chart architecture (strict 8.0-10.5 pt typography, zero callout boxes, zero bar-top
number spam, two non-overlapping row legends):
  Top Row (a-b, shared top legend) — Complementarity at 50% Retained Coverage:
    a: Retained novel recall (% of full coverage; dashed line = 50% random expectation).
    b: Relative known-cell label risk (% of full coverage; dashed line = 100% baseline).
  Bottom Row (c-d, shared bottom legend) — Organ-Dependent Batch Integration Trade-Offs:
    c: Deployed nested-LODO novel recall (%) across Unintegrated PCA, Symphony-LODO, and Harmony-Joint.
    d: Low-support cell share (D_eff < 2, %) before vs. after Symphony-LODO (dashed line separates
       structural donor gaps above from shift-driven gaps below).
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

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.45))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.0, 1.0], wspace=0.26,
        left=0.088, right=0.985, top=0.892, bottom=0.585,
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.0, 1.0], wspace=0.50,
        left=0.088, right=0.985, top=0.440, bottom=0.140,
    )

    # ==================================================================
    # Top Row (a-b): Mirror-Contrast Complementarity Bars at 50% Coverage
    # ==================================================================
    benchmarks = [
        ("Baron_Pancreas", "ductal", "Baron\nductal"),
        ("HCA_Heart_Nuclei", "Myeloid", "HCA\nMyeloid"),
        ("Kang_PBMC", "B", "Kang\nB cells"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA\nAtrial CM"),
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

    for ax in (ax_a, ax_b):
        ax.axvline(2.50, color="#B8C2CC", ls=":", lw=0.85, zorder=1)

    h_ref = ax_a.axhline(50.0, color=INK, ls="--", lw=0.85, label="Reference (50% / 100%)", zorder=1.5)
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
        ax_a.bar(xpos, rec_rel, width=w_top, color=col, edgecolor=INK, linewidth=0.55, label=lbl, zorder=3)
        ax_b.bar(xpos, risk_rel, width=w_top, color=col, edgecolor=INK, linewidth=0.55, zorder=3)

    for ax in (ax_a, ax_b):
        ax.set_xticks(x_top)
        ax.set_xticklabels([b[2] for b in benchmarks], fontsize=FS_TICK)
        ax.set_xlim(-0.52, 3.55)

    ax_a.set_ylim(0, 112)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Retained novel recall (%)", fontsize=FS_LABEL)
    ax_a.set_title("Novel recall at 50% coverage", fontsize=FS_TITLE, pad=6.0)
    panel_tag(ax_a, "a", dx=-0.18, dy=1.07)

    ax_b.set_ylim(0, 155)
    ax_b.set_yticks([0, 50, 100, 150])
    ax_b.set_ylabel("Relative label risk (%)", fontsize=FS_LABEL)
    ax_b.set_title("Label risk at 50% coverage", fontsize=FS_TITLE, pad=6.0)
    panel_tag(ax_b, "b", dx=-0.18, dy=1.07)

    h_top, l_top = ax_a.get_legend_handles_labels()
    # Order bars first, reference line last
    h_top = h_top[1:] + [h_top[0]]
    l_top = l_top[1:] + [l_top[0]]
    fig.legend(
        handles=h_top, labels=l_top,
        loc="upper center", bbox_to_anchor=(0.535, 0.988),
        ncol=4, fontsize=FS_TICK, frameon=False, columnspacing=1.10, handlelength=1.25,
    )

    # ==================================================================
    # Panel c: Batch Integration Trade-Off (Deployed Nested-LODO Recall Bars)
    # ==================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    style_open_axes(ax_c, grid_axis="y")

    int_m = _donor_mean(int15, ["cohort", "novel_ct", "embedding"], ["auroc_pct", "lodo_novel_rec_pct", "lodo_fpr_pct"])
    organs_c = [
        ("Baron_Pancreas", "ductal", "Baron"),
        ("Kang_PBMC", "B", "Kang"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA heart"),
    ]
    emb_bars = [
        ("Unintegrated_PCA", OI_VERMILION, "Unintegrated PCA"),
        ("Symphony_LODO", OI_BLUE, "Symphony-LODO"),
        ("Harmony_Joint", OI_SLATE, "Harmony-Joint"),
    ]
    xc = np.arange(len(organs_c), dtype=float)
    wc = 0.25

    bot_handles, bot_labels = [], []
    for e_i, (ename, col, lbl) in enumerate(emb_bars):
        recs = []
        for cname, nct, _ in organs_c:
            val = float(int_m[(int_m["cohort"] == cname) & (int_m["novel_ct"] == nct) & (int_m["embedding"] == ename)]["lodo_novel_rec_pct"].iloc[0])
            recs.append(val)
        xpos = xc + (e_i - 1) * wc
        b_c = ax_c.bar(xpos, recs, width=wc, color=col, edgecolor=INK, linewidth=0.55, label=lbl, zorder=3)
        bot_handles.append(b_c)
        bot_labels.append(lbl)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([o[2] for o in organs_c], fontsize=FS_TICK)
    ax_c.set_xlim(-0.52, 2.55)
    ax_c.set_ylim(0, 85)
    ax_c.set_yticks([0, 20, 40, 60, 80])
    ax_c.set_ylabel("Deployed LODO recall (%)", fontsize=FS_LABEL)
    ax_c.set_title("Batch integration trade-off", fontsize=FS_TITLE, pad=6.0)
    panel_tag(ax_c, "c", dx=-0.18, dy=1.07)

    # ==================================================================
    # Panel d: Low Donor Support Before vs. After Symphony-LODO (Clean Paired Bars)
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
        ("HCA: Endothelial", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Endothelial")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Endothelial")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA: Lymphoid", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Lymphoid")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Lymphoid")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA: Vent. CM", float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Ventricular_Cardiomyocyte")]["pct_below_deff2"].iloc[0]),
         float(df_mono[(df_mono["cohort"] == "HCA_Heart_Full") & (df_mono["cell_type"] == "Ventricular_Cardiomyocyte")]["symphony_pct_below_deff2"].iloc[0])),
        ("HCA nuclei (all)", nuc_pca, nuc_sym),
    ]

    yd = np.arange(len(bar_specs))[::-1].astype(float)
    hd = 0.34
    for yi, (_, v_pca, v_sym) in zip(yd, bar_specs):
        ax_d.barh(yi + hd / 2, v_pca, height=hd, color=OI_VERMILION, edgecolor=INK, linewidth=0.55, zorder=3)
        ax_d.barh(yi - hd / 2, v_sym, height=hd, color=OI_BLUE, edgecolor=INK, linewidth=0.55, zorder=3)

    ax_d.axhline(1.5, color=INK, ls="--", lw=0.75, zorder=1.5)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([b[0] for b in bar_specs], fontsize=FS_TICK)
    ax_d.set_xlim(0, 105)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Cells with $D_{\\mathrm{eff}}(x) < 2$ (%)", fontsize=FS_LABEL)
    ax_d.set_title("Low donor support: PCA vs. Symphony", fontsize=FS_TITLE, pad=6.0)
    panel_tag(ax_d, "d", dx=-0.42, dy=1.07)

    # Single shared frameless legend for bottom row (c & d)
    fig.legend(
        handles=bot_handles, labels=bot_labels,
        loc="lower center", bbox_to_anchor=(0.535, 0.012),
        ncol=3, fontsize=FS_TICK, frameon=False, columnspacing=1.60, handlelength=1.35,
    )

    fig.savefig(FIG_DIR / "Fig3_orthogonality_integration.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "Fig3_orthogonality_integration.pdf", "Fig3_orthogonality_integration")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'Fig3_orthogonality_integration.pdf'}")


if __name__ == "__main__":
    main()
