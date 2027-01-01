"""Figure 2: Global Multi-Donor Human Atlases Conceal Local Donor-Support Gaps.

Preserves approved 3-row UMAP + composition/blind-spot bar architecture while enforcing the unified
8.0-10.5 pt Elsevier CBC typography scale, frameless legends, and zero small-text clutter.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CAT_PALETTE,
    CBC_FULL_IN,
    CMAP_DEFF,
    FS_LABEL,
    FS_TICK,
    FS_TITLE,
    INK,
    OI_AMBER,
    OI_BLUE,
    OI_SKY,
    OI_TEAL,
    OI_VERMILION,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_colorbar,
    style_open_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)


def _short_label(name: str) -> str:
    mapping = {
        "Ventricular_Cardiomyocyte": "Vent. CM",
        "Atrial_Cardiomyocyte": "Atrial CM",
        "Smooth_muscle_cells": "Smooth m.",
        "Endothelial": "Endothelial",
        "Fibroblast": "Fibroblast",
        "Pericytes": "Pericytes",
        "Myeloid": "Myeloid",
        "Lymphoid": "Lymphoid",
        "acinar": "Acinar",
        "ductal": "Ductal",
        "beta": "Beta",
        "alpha": "Alpha",
        "delta": "Delta",
        "endothelial": "Endothelial",
    }
    return mapping.get(name, name.replace("_", " "))


def _plot_categorical_umap(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    top_k: int,
    palette: list[str],
    annotate_names: list[str],
    pt_size: float = 2.0,
    show_axes_L: bool = False,
) -> None:
    vc = pd.Series(labels).value_counts()
    major = vc.index[:top_k].tolist()
    color_map = {lab: palette[i % len(palette)] for i, lab in enumerate(major)}
    colors = np.array([color_map.get(v, "#CBD2D9") for v in labels])
    ax.scatter(x, y, s=pt_size, c=colors, alpha=0.80, linewidths=0, rasterized=True)
    style_umap_frameless(ax, x, y, show_axes_L=show_axes_L)
    for lab in annotate_names:
        m = labels == lab
        if int(m.sum()) < 20:
            continue
        cx, cy = float(np.median(x[m])), float(np.median(y[m]))
        ax.text(
            cx, cy, _short_label(lab),
            ha="center", va="center", fontsize=FS_TICK, fontweight="bold", color=INK,
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.86),
            zorder=5,
        )


def main() -> None:
    apply_cbc_style()

    df_b = pd.read_csv(RESULTS_DIR / "viz_baron_monopoly_umap.csv")
    df_h = pd.read_csv(RESULTS_DIR / "viz_hca_full_monopoly_umap.csv")
    df_comp = pd.read_csv(RESULTS_DIR / "viz_lineage_donor_composition.csv")
    df_sel = pd.read_csv(RESULTS_DIR / "monopoly_selective_transfer.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 7.15))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.02, 1.02, 1.12],
        hspace=0.34,
        left=0.045, right=0.945, top=0.956, bottom=0.112,
    )
    gs_r1 = outer[0].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045], wspace=0.08)
    gs_r2 = outer[1].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045], wspace=0.08)
    gs_r3 = outer[2].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.40)

    # ==================================================================
    # Row 1 (a-c): Baron Human Pancreas (4 donors, 8,569 cells)
    # ==================================================================
    bx, by = df_b["umap1"].to_numpy(), df_b["umap2"].to_numpy()
    b_ct = df_b["cell_type"].to_numpy()
    b_dn = df_b["donor"].to_numpy()
    b_de = df_b["d_eff_pca"].to_numpy()

    ax_a = fig.add_subplot(gs_r1[0, 0])
    _plot_categorical_umap(
        ax_a, bx, by, b_ct, top_k=9, palette=CAT_PALETTE,
        annotate_names=["beta", "alpha", "ductal", "acinar", "delta", "endothelial"],
        pt_size=2.3, show_axes_L=True,
    )
    ax_a.set_title("Baron pancreas: cell types", fontsize=FS_TITLE)
    panel_tag(ax_a, "a", dx=-0.04, dy=1.02)

    ax_b = fig.add_subplot(gs_r1[0, 1])
    baron_donors = ["human1", "human2", "human3", "human4"]
    baron_d_cols = [OI_BLUE, OI_VERMILION, OI_TEAL, OI_AMBER]
    d_cmap = dict(zip(baron_donors, baron_d_cols))
    rng = np.random.default_rng(7)
    ord_b = rng.permutation(len(bx))
    ax_b.scatter(bx[ord_b], by[ord_b], s=2.3, c=[d_cmap[d] for d in b_dn[ord_b]], alpha=0.80, linewidths=0, rasterized=True)
    style_umap_frameless(ax_b, bx, by, show_axes_L=False)
    yb0, yb1 = ax_b.get_ylim()
    ax_b.set_ylim(yb0 - 0.16 * (yb1 - yb0), yb1)
    for d_lab, d_col in zip(baron_donors, baron_d_cols):
        ax_b.scatter([], [], s=20, c=d_col, label=d_lab)
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.50, -0.02), ncol=2, fontsize=FS_TICK, frameon=False,
        handletextpad=0.20, columnspacing=0.65, borderaxespad=0.05,
    )
    ax_b.set_title("Donor identity (4 donors)", fontsize=FS_TITLE)
    panel_tag(ax_b, "b", dx=-0.04, dy=1.02)

    ax_c = fig.add_subplot(gs_r1[0, 2])
    norm_b = TwoSlopeNorm(vmin=1.0, vcenter=2.0, vmax=3.0)
    ord_de_b = np.argsort(-b_de)
    sc_c = ax_c.scatter(bx[ord_de_b], by[ord_de_b], s=2.3, c=b_de[ord_de_b], cmap=CMAP_DEFF, norm=norm_b, alpha=0.88, linewidths=0, rasterized=True)
    style_umap_frameless(ax_c, bx, by, show_axes_L=False)
    pct_b_low = float(np.mean(b_de < 2.0) * 100.0)
    ax_c.set_title(f"Local $D_{{\\mathrm{{eff}}}}(x)$ ({pct_b_low:.1f}% < 2)", fontsize=FS_TITLE)
    panel_tag(ax_c, "c", dx=-0.04, dy=1.02)

    cax_b = fig.add_subplot(gs_r1[0, 3])
    cb_b = fig.colorbar(sc_c, cax=cax_b)
    style_colorbar(cb_b, "$D_{\\mathrm{eff}}(x)$", ticks=[1.0, 2.0, 3.0], labelpad=3.0)

    # ==================================================================
    # Row 2 (d-f): HCA Human Heart Full (14 donors, 18,641 cells)
    # ==================================================================
    hx, hy = df_h["umap1"].to_numpy(), df_h["umap2"].to_numpy()
    h_ct = df_h["cell_type"].to_numpy()
    h_src = df_h["source"].to_numpy()
    h_de = df_h["d_eff_pca"].to_numpy()

    ax_d = fig.add_subplot(gs_r2[0, 0])
    _plot_categorical_umap(
        ax_d, hx, hy, h_ct, top_k=10, palette=CAT_PALETTE,
        annotate_names=[
            "Ventricular_Cardiomyocyte", "Atrial_Cardiomyocyte",
            "Fibroblast", "Pericytes", "Myeloid",
        ],
        pt_size=1.5, show_axes_L=True,
    )
    wb_d = dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.86)
    m_lym = h_ct == "Lymphoid"
    ax_d.text(float(np.median(hx[m_lym])) - 1.3, float(np.median(hy[m_lym])) + 0.4, "Lymphoid", ha="center", va="center", fontsize=FS_TICK, fontweight="bold", color=INK, bbox=wb_d, zorder=5)
    m_en_nuc = (h_ct == "Endothelial") & (h_src == "Nuclei")
    m_en_cd = (h_ct == "Endothelial") & (h_src != "Nuclei")
    ax_d.text(float(np.median(hx[m_en_nuc])) + 1.1, float(np.median(hy[m_en_nuc])) - 0.1, "Endo. (Nuc.)", ha="center", va="center", fontsize=FS_TICK, fontweight="bold", color=INK, bbox=wb_d, zorder=5)
    ax_d.text(float(np.median(hx[m_en_cd])), float(np.median(hy[m_en_cd])) - 1.1, "Endo. (CD45+)", ha="center", va="center", fontsize=FS_TICK, fontweight="bold", color=INK, bbox=wb_d, zorder=5)
    ax_d.set_title("HCA heart: cell types", fontsize=FS_TITLE)
    panel_tag(ax_d, "d", dx=-0.04, dy=1.02)

    ax_e = fig.add_subplot(gs_r2[0, 1])
    src_cols = {"Nuclei": OI_SKY, "CD45+": OI_VERMILION, "Cells": OI_AMBER}
    for src_name in ["Nuclei", "CD45+", "Cells"]:
        m = h_src == src_name
        ax_e.scatter(
            hx[m], hy[m], s=1.5 if src_name == "Nuclei" else 2.0,
            c=src_cols[src_name], alpha=0.65 if src_name == "Nuclei" else 0.85,
            linewidths=0, rasterized=True,
        )
        ax_e.scatter([], [], s=20, c=src_cols[src_name], label=src_name)
    style_umap_frameless(ax_e, hx, hy, show_axes_L=False)
    ye0, ye1 = ax_e.get_ylim()
    ax_e.set_ylim(ye0 - 0.14 * (ye1 - ye0), ye1)
    ax_e.legend(loc="lower center", bbox_to_anchor=(0.50, -0.02), ncol=3, fontsize=FS_TICK, frameon=False, handletextpad=0.20, columnspacing=0.60, borderaxespad=0.05)
    ax_e.set_title("Profiling source", fontsize=FS_TITLE)
    panel_tag(ax_e, "e", dx=-0.04, dy=1.02)

    ax_f = fig.add_subplot(gs_r2[0, 2])
    norm_h = TwoSlopeNorm(vmin=1.0, vcenter=2.0, vmax=6.0)
    ord_de_h = np.argsort(-h_de)
    sc_f = ax_f.scatter(hx[ord_de_h], hy[ord_de_h], s=1.6, c=h_de[ord_de_h], cmap=CMAP_DEFF, norm=norm_h, alpha=0.88, linewidths=0, rasterized=True)
    style_umap_frameless(ax_f, hx, hy, show_axes_L=False)
    pct_h_low = float(np.mean(h_de < 2.0) * 100.0)
    ax_f.set_title(f"Local $D_{{\\mathrm{{eff}}}}(x)$ ({pct_h_low:.1f}% < 2)", fontsize=FS_TITLE)
    panel_tag(ax_f, "f", dx=-0.04, dy=1.02)

    cax_h = fig.add_subplot(gs_r2[0, 3])
    cb_h = fig.colorbar(sc_f, cax=cax_h, extend="max")
    style_colorbar(cb_h, "$D_{\\mathrm{eff}}(x)$", ticks=[1.0, 2.0, 4.0, 6.0], labelpad=3.0)

    # ==================================================================
    # Panel g: Ranked Donor Composition per Lineage (Clean Stacked Bars)
    # ==================================================================
    ax_g = fig.add_subplot(gs_r3[0, 0])
    pos_g = ax_g.get_position()
    ax_g.set_position([pos_g.x0 + 0.150, pos_g.y0, pos_g.width - 0.150, pos_g.height * 0.96])
    style_open_axes(ax_g, grid_axis="x")

    lineage_specs = [
        ("Baron_Pancreas", "acinar", "Baron: Acinar"),
        ("Baron_Pancreas", "endothelial", "Baron: Endothelial"),
        ("HCA_Heart_Full", "Endothelial", "HCA: Endothelial"),
        ("HCA_Heart_Full", "Lymphoid", "HCA: Lymphoid"),
        ("HCA_Heart_Full", "Ventricular_Cardiomyocyte", "HCA: Vent. CM"),
        ("HCA_Heart_Full", "Pericytes", "HCA: Pericytes"),
    ]
    top1_vals, top2_vals, rest_vals = [], [], []
    for cname, ct, _ in lineage_specs:
        sub = df_comp[(df_comp["cohort"] == cname) & (df_comp["cell_type"] == ct)].sort_values("share_pct", ascending=False)
        s1 = float(sub.iloc[0]["share_pct"]) if len(sub) >= 1 else 0.0
        s2 = float(sub.iloc[1]["share_pct"]) if len(sub) >= 2 else 0.0
        sr = max(0.0, 100.0 - s1 - s2)
        top1_vals.append(s1)
        top2_vals.append(s2)
        rest_vals.append(sr)

    y_g = np.arange(len(lineage_specs))[::-1]
    h_g = 0.62
    b_t1 = ax_g.barh(y_g, top1_vals, height=h_g, color=OI_VERMILION, edgecolor=INK, linewidth=0.50, label="Top-1 donor", zorder=3)
    b_t2 = ax_g.barh(y_g, top2_vals, left=top1_vals, height=h_g, color=OI_AMBER, edgecolor=INK, linewidth=0.50, label="2nd donor", zorder=3)
    b_re = ax_g.barh(y_g, rest_vals, left=np.array(top1_vals) + np.array(top2_vals), height=h_g, color="#DCEAF5", edgecolor=INK, linewidth=0.50, label="Other donors", zorder=3)
    ax_g.axhline(3.5, color=INK, ls="--", lw=0.75, zorder=4)

    ax_g.set_yticks(y_g)
    ax_g.set_yticklabels([lbl for _, _, lbl in lineage_specs], fontsize=FS_TICK)
    ax_g.set_xlim(0, 100)
    ax_g.set_xticks([0, 25, 50, 75, 100])
    ax_g.set_xlabel("Donor share of lineage cells (%)", fontsize=FS_LABEL)
    ax_g.set_title("Lineage donor composition", fontsize=FS_TITLE, pad=6.5)
    panel_tag(ax_g, "g", dx=-0.46, dy=1.06)

    # ==================================================================
    # Panel h: Classifier Accuracy vs. Low Local Donor Support
    # ==================================================================
    ax_h = fig.add_subplot(gs_r3[0, 1])
    pos_h = ax_h.get_position()
    ax_h.set_position([pos_h.x0 + 0.088, pos_h.y0, pos_h.width - 0.088, pos_h.height * 0.96])
    style_open_axes(ax_h, grid_axis="x")

    sel_idx = df_sel.set_index("cohort")
    atlas_rows = [
        ("Baron_Pancreas", "Baron"),
        ("HCA_Heart_Full", "HCA full"),
        ("HCA_Heart_Nuclei", "HCA nuclei"),
        ("Kang_PBMC", "Kang"),
    ]
    y_h = np.arange(len(atlas_rows))[::-1]
    h_b = 0.34
    mono_vals = [float(sel_idx.loc[c, "pct_unsupported_pca"]) for c, _ in atlas_rows]
    acc_vals = [float(sel_idx.loc[c, "unsup_acc_pct"]) for c, _ in atlas_rows]

    b_m = ax_h.barh(y_h + h_b / 2, mono_vals, height=h_b, color=OI_VERMILION, edgecolor=INK, linewidth=0.55, label="Low support ($D_{\\mathrm{eff}} < 2$)", zorder=3)
    b_a = ax_h.barh(y_h - h_b / 2, acc_vals, height=h_b, color=OI_BLUE, edgecolor=INK, linewidth=0.55, label="$k$-NN acc. in low support", zorder=3)

    ax_h.set_yticks(y_h)
    ax_h.set_yticklabels([lbl for _, lbl in atlas_rows], fontsize=FS_TICK)
    ax_h.set_xlim(0, 105)
    ax_h.set_xticks([0, 25, 50, 75, 100])
    ax_h.set_xlabel("Rate (%)", fontsize=FS_LABEL)
    ax_h.set_title("Accuracy inside low-support niches", fontsize=FS_TITLE, pad=6.5)
    panel_tag(ax_h, "h", dx=-0.30, dy=1.06)

    fig.legend(
        handles=[b_t1, b_t2, b_re],
        labels=["Top-1 donor", "2nd donor", "Other donors"],
        loc="lower center", bbox_to_anchor=(0.31, 0.008),
        ncol=3, fontsize=FS_TICK, frameon=False, columnspacing=1.0, handlelength=1.25,
    )
    fig.legend(
        handles=[b_m, b_a],
        labels=["Low support ($D_{\\mathrm{eff}} < 2$)", "$k$-NN acc. in low support"],
        loc="lower center", bbox_to_anchor=(0.78, 0.008),
        ncol=2, fontsize=FS_TICK, frameon=False, columnspacing=1.0, handlelength=1.25,
    )

    fig.savefig(FIG_DIR / "Fig2_atlas_monopolies.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "Fig2_atlas_monopolies.pdf", "Fig2_atlas_monopolies")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'Fig2_atlas_monopolies.pdf'}")


if __name__ == "__main__":
    main()
