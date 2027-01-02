"""Figure 3: Complementarity of Local Donor Support to Query Label Confidence.

Compact half-page 1x2 mirror figure (190.0 x 84.0 mm; ONE story, ONE visual grammar, ONE shared
top frameless legend; hero steel-blue D_eff vs. neutral cool-gray confidence baselines):
  a: Novel-cell recall retained at 50% coverage (% of full coverage; dashed line = 50% random).
  b: Known-cell label risk at 50% coverage (% of full coverage; dashed line = 100% no change).
  (Batch-integration trade-offs appear in Table 2 and Supplementary Fig. S3c.)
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
    C_GRAY_DARK,
    C_GRAY_LIGHT,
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


def _donor_mean(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    per_d = df.groupby(group_cols + ["test_donor"], as_index=False)[value_cols].mean()
    return per_d.groupby(group_cols, as_index=False)[value_cols].mean()


def main() -> None:
    apply_cbc_style()

    df_rc = pd.read_csv(RESULTS_DIR / "risk_coverage_orthogonality.csv")
    rc15 = df_rc[(df_rc["k"] == 15) & (df_rc["embedding"] == "Unintegrated_PCA")]

    fig = plt.figure(figsize=(CBC_FULL_IN, 3.45))
    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.0, 1.0], wspace=0.25,
        left=0.088, right=0.985, top=0.790, bottom=0.215,
    )

    benchmarks = [
        ("Baron_Pancreas", "ductal", "Baron\nductal"),
        ("HCA_Heart_Nuclei", "Myeloid", "HCA\nMyeloid"),
        ("Kang_PBMC", "B", "Kang\nB cells"),
        ("HCA_Heart_Nuclei", "Atrial_Cardiomyocyte", "HCA\nAtrial CM"),
    ]
    strat_bars = [
        ("D_eff", C_PASS, "$D_{\\mathrm{eff}}(x)$ (donor support)"),
        ("VoteConf", C_GRAY_DARK, "VoteConf (unweighted)"),
        ("CorrDelta", C_GRAY_LIGHT, "CorrDelta (SingleR-style)"),
    ]

    x_top = np.arange(len(benchmarks), dtype=float)
    w_top = 0.24

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    style_open_axes(ax_a, grid_axis="y")
    style_open_axes(ax_b, grid_axis="y")

    for ax in (ax_a, ax_b):
        ax.axvline(2.50, color="#B8C2CC", ls=":", lw=0.85, zorder=1)

    ax_a.axhline(50.0, color=INK, ls="--", lw=0.85, label="Random (50%) / Full (100%)", zorder=1.5)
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
        ax_b.bar(xpos, risk_rel, width=w_top, color=col, edgecolor=INK, linewidth=0.55, label=lbl, zorder=3)

    full_risk_labels = []
    for cname, nct, base_lbl in benchmarks:
        sub = rc15[(rc15["cohort"] == cname) & (rc15["novel_ct"] == nct)]
        agg = _donor_mean(sub, ["strategy", "coverage_pct"], ["sel_label_risk_pct"])
        k100 = float(agg[(agg["strategy"] == "D_eff") & (agg["coverage_pct"] == 100)]["sel_label_risk_pct"].iloc[0])
        full_risk_labels.append(f"{base_lbl}\n({k100:.1f}%)")

    ax_a.set_xticks(x_top)
    ax_a.set_xticklabels([b[2] for b in benchmarks], fontsize=FS_TICK)
    ax_a.set_xlim(-0.52, 3.55)

    ax_b.set_xticks(x_top)
    ax_b.set_xticklabels(full_risk_labels, fontsize=FS_TICK)
    ax_b.set_xlim(-0.52, 3.55)

    ax_a.set_ylim(0, 112)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Retained novel recall (%)", fontsize=FS_LABEL)
    ax_a.set_title("Novel recall at 50% coverage", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_a, "a", dx=-0.18, dy=1.08)

    ax_b.set_ylim(0, 155)
    ax_b.set_yticks([0, 50, 100, 150])
    ax_b.set_ylabel("Relative label risk (%)", fontsize=FS_LABEL)
    ax_b.set_title("Known-cell label risk at 50% coverage", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_b, "b", dx=-0.18, dy=1.08)

    h_top, l_top = ax_a.get_legend_handles_labels()
    h_top = h_top[1:] + [h_top[0]]
    l_top = l_top[1:] + [l_top[0]]
    fig.legend(
        handles=h_top, labels=l_top,
        loc="upper center", bbox_to_anchor=(0.530, 0.985),
        ncol=4, fontsize=FS_TICK, frameon=False, columnspacing=0.85, handlelength=1.15,
    )

    fig.savefig(FIG_DIR / "Fig3_orthogonality_integration.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "Fig3_orthogonality_integration.pdf", "Fig3_orthogonality_integration")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'Fig3_orthogonality_integration.pdf'}")


if __name__ == "__main__":
    main()
