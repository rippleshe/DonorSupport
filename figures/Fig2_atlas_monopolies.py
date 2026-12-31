"""Figure 2: Global Multi-Donor Human Atlases Hide Structural Single-Donor Monopolies.

Narrative hand-off:
  From Fig. 1 (global D=1 fails, D>=3 calibrates) -> asks whether globally multi-donor atlases
  actually provide local multi-donor support -> maps local D_eff(x) using the identical crimson/blue
  semantic ramp -> explains structural donor concentration (g) and why high k-NN label accuracy
  completely hides local donor-support collapse (h), setting up Fig. 3's two objections.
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
    INK,
    OI_AMBER,
    OI_BLUE,
    OI_SKY,
    OI_SLATE,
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
        "Neuronal": "Neuronal",
        "Adipocytes": "Adipocytes",
        "Mesothelial": "Mesothelial",
        "activated_stellate": "Act. stellate",
        "quiescent_stellate": "Quiesc. stellate",
        "endothelial": "Endothelial",
        "macrophage": "Macrophage",
        "acinar": "Acinar",
        "ductal": "Ductal",
        "beta": "Beta",
        "alpha": "Alpha",
        "delta": "Delta",
        "gamma": "Gamma",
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
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=INK,
            bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.90),
            zorder=5,
        )


def main() -> None:
    apply_cbc_style()

    df_b = pd.read_csv(RESULTS_DIR / "viz_baron_monopoly_umap.csv")
    df_h = pd.read_csv(RESULTS_DIR / "viz_hca_full_monopoly_umap.csv")
    df_comp = pd.read_csv(RESULTS_DIR / "viz_lineage_donor_composition.csv")
    df_sel = pd.read_csv(RESULTS_DIR / "monopoly_selective_transfer.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.95))
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.02, 1.02, 1.12],
        hspace=0.35,
        left=0.045, right=0.955, top=0.958, bottom=0.105,
    )
    gs_r1 = outer[0].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045], wspace=0.08)
    gs_r2 = outer[1].subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045], wspace=0.08)
    gs_r3 = outer[2].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.40)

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
    ax_a.set_title("Baron pancreas: cell types")
    panel_tag(ax_a, "a", dx=-0.04, dy=1.02)

    ax_b = fig.add_subplot(gs_r1[0, 1])
    baron_donors = ["human1", "human2", "human3", "human4"]
    baron_d_cols = [OI_BLUE, OI_VERMILION, OI_TEAL, OI_AMBER]
    d_cmap = dict(zip(baron_donors, baron_d_cols))
    rng = np.random.default_rng(7)
    ord_b = rng.permutation(len(bx))
    ax_b.scatter(bx[ord_b], by[ord_b], s=2.3, c=[d_cmap[d] for d in b_dn[ord_b]], alpha=0.80, linewidths=0, rasterized=True)
    style_umap_frameless(ax_b, bx, by, show_axes_L=False)
    for d_lab, d_col in zip(baron_donors, baron_d_cols):
        ax_b.scatter([], [], s=16, c=d_col, label=d_lab)
    leg_b = ax_b.legend(
        loc="lower right", ncol=2, fontsize=6.4, frameon=True, facecolor="white",
        edgecolor="#D0D7DE", framealpha=0.92, handletextpad=0.22, columnspacing=0.40, borderaxespad=0.12,
    )
    leg_b.get_frame().set_linewidth(0.45)
    ax_b.set_title("Donor identity (4 donors)")
    panel_tag(ax_b, "b", dx=-0.04, dy=1.02)

    ax_c = fig.add_subplot(gs_r1[0, 2])
    norm_b = TwoSlopeNorm(vmin=1.0, vcenter=2.0, vmax=3.0)
    ord_de_b = np.argsort(-b_de)
    sc_c = ax_c.scatter(bx[ord_de_b], by[ord_de_b], s=2.3, c=b_de[ord_de_b], cmap=CMAP_DEFF, norm=norm_b, alpha=0.88, linewidths=0, rasterized=True)
    style_umap_frameless(ax_c, bx, by, show_axes_L=False)
    pct_b_low = float(np.mean(b_de < 2.0) * 100.0)
    ax_c.set_title(f"Local $D_{{\\mathrm{{eff}}}}(x)$ ({pct_b_low:.1f}% < 2)")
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
            "Fibroblast", "Pericytes", "Myeloid", "Lymphoid",
        ],
        pt_size=1.5, show_axes_L=True,
    )
    # Explicitly label both profiling-split Endothelial lobes (Nuclei vs CD45+/Cells)
    wb_d = dict(boxstyle="square,pad=0.07", facecolor="white", edgecolor="none", alpha=0.90)
    m_en_nuc = (h_ct == "Endothelial") & (h_src == "Nuclei")
    m_en_cd = (h_ct == "Endothelial") & (h_src != "Nuclei")
    ax_d.text(float(np.median(hx[m_en_nuc])), float(np.median(hy[m_en_nuc])), "Endothelial\n(Nuclei)", ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK, bbox=wb_d, zorder=5)
    ax_d.text(float(np.median(hx[m_en_cd])), float(np.median(hy[m_en_cd])), "Endothelial\n(CD45+/Cells)", ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK, bbox=wb_d, zorder=5)
    ax_d.set_title("HCA heart: cell types")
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
        ax_e.scatter([], [], s=16, c=src_cols[src_name], label=f"{src_name} ({int(m.sum()):,})")
    style_umap_frameless(ax_e, hx, hy, show_axes_L=False)
    leg_e = ax_e.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.92, handletextpad=0.25, borderaxespad=0.15)
    leg_e.get_frame().set_linewidth(0.50)
    ax_e.set_title("Profiling source (donor-skewed)")
    panel_tag(ax_e, "e", dx=-0.04, dy=1.02)

    ax_f = fig.add_subplot(gs_r2[0, 2])
    norm_h = TwoSlopeNorm(vmin=1.0, vcenter=2.0, vmax=6.0)
    ord_de_h = np.argsort(-h_de)
    sc_f = ax_f.scatter(hx[ord_de_h], hy[ord_de_h], s=1.6, c=h_de[ord_de_h], cmap=CMAP_DEFF, norm=norm_h, alpha=0.88, linewidths=0, rasterized=True)
    style_umap_frameless(ax_f, hx, hy, show_axes_L=False)
    pct_h_low = float(np.mean(h_de < 2.0) * 100.0)
    ax_f.set_title(f"Local $D_{{\\mathrm{{eff}}}}(x)$ ({pct_h_low:.1f}% < 2)")
    panel_tag(ax_f, "f", dx=-0.04, dy=1.02)

    cax_h = fig.add_subplot(gs_r2[0, 3])
    cb_h = fig.colorbar(sc_f, cax=cax_h)
    style_colorbar(cb_h, "$D_{\\mathrm{eff}}(x)$", ticks=[1.0, 2.0, 4.0, 6.0], labelpad=3.0)

    # ==================================================================
    # Panel g: Why Monopolies Form — Ranked Donor Concentration per Lineage
    # (Top-1 donor share | 2nd donor share | Remaining donors)
    # ==================================================================
    ax_g = fig.add_subplot(gs_r3[0, 0])
    pos_g = ax_g.get_position()
    ax_g.set_position([pos_g.x0 + 0.145, pos_g.y0, pos_g.width - 0.145, pos_g.height * 0.96])
    style_open_axes(ax_g, grid_axis="x")

    lineage_specs = [
        ("Baron_Pancreas", "acinar", "Baron: Acinar"),
        ("Baron_Pancreas", "endothelial", "Baron: Endothelial"),
        ("HCA_Heart_Full", "Endothelial", "HCA: Endothelial"),
        ("HCA_Heart_Full", "Lymphoid", "HCA: Lymphoid"),
        ("HCA_Heart_Full", "Ventricular_Cardiomyocyte", "HCA: Vent. CM*"),
        ("HCA_Heart_Full", "Pericytes", "HCA: Pericytes"),
    ]
    top1_vals, top2_vals, rest_vals, top1_names = [], [], [], []
    for cname, ct, _ in lineage_specs:
        sub = df_comp[(df_comp["cohort"] == cname) & (df_comp["cell_type"] == ct)].sort_values("share_pct", ascending=False)
        s1 = float(sub.iloc[0]["share_pct"]) if len(sub) >= 1 else 0.0
        s2 = float(sub.iloc[1]["share_pct"]) if len(sub) >= 2 else 0.0
        sr = max(0.0, 100.0 - s1 - s2)
        top1_vals.append(s1)
        top2_vals.append(s2)
        rest_vals.append(sr)
        top1_names.append(str(sub.iloc[0]["donor"]))

    y_g = np.arange(len(lineage_specs))[::-1]
    h_g = 0.62
    b_t1 = ax_g.barh(y_g, top1_vals, height=h_g, color=OI_VERMILION, edgecolor=INK, linewidth=0.50, label="Top-1 donor", zorder=3)
    b_t2 = ax_g.barh(y_g, top2_vals, left=top1_vals, height=h_g, color=OI_AMBER, edgecolor=INK, linewidth=0.50, label="2nd donor", zorder=3)
    b_re = ax_g.barh(y_g, rest_vals, left=np.array(top1_vals) + np.array(top2_vals), height=h_g, color="#DCEAF5", edgecolor=INK, linewidth=0.50, label="Remaining donors", zorder=3)

    # Crisp divider between Baron and HCA lineages
    ax_g.axhline(3.5, color=INK, ls="--", lw=0.70, zorder=4)
    ax_g.text(98.5, 1.0, "*shift-driven", ha="right", va="center", fontsize=6.4, style="italic", color=INK, zorder=6)
    for yi, s1, dn in zip(y_g, top1_vals, top1_names):
        if s1 >= 29.0:
            ax_g.text(s1 / 2.0, yi, f"{dn} ({s1:.0f}%)", ha="center", va="center", fontsize=5.8, fontweight="bold", color="white", zorder=5)
        else:
            ax_g.text(s1 / 2.0, yi, f"{s1:.0f}%", ha="center", va="center", fontsize=5.8, fontweight="bold", color="white", zorder=5)

    ax_g.set_yticks(y_g)
    ax_g.set_yticklabels([lbl for _, _, lbl in lineage_specs], fontsize=7.4)
    ax_g.set_xlim(0, 102)
    ax_g.set_xlabel("Donor share of lineage cells (%)")
    ax_g.set_title("Root cause: uneven donor composition", fontsize=8.6, pad=7.0)
    panel_tag(ax_g, "g", dx=-0.42, dy=1.06)

    # ==================================================================
    # Panel h: The Classifier Blind Spot — Monopoly Share vs High Accuracy
    # ==================================================================
    ax_h = fig.add_subplot(gs_r3[0, 1])
    pos_h = ax_h.get_position()
    ax_h.set_position([pos_h.x0 + 0.085, pos_h.y0, pos_h.width - 0.090, pos_h.height * 0.96])
    style_open_axes(ax_h, grid_axis="x")

    sel_idx = df_sel.set_index("cohort")
    atlas_rows = [
        ("Baron_Pancreas", "Baron\n(4 donors)"),
        ("HCA_Heart_Full", "HCA full\n(14 donors)"),
        ("HCA_Heart_Nuclei", "HCA nuclei\n(14 donors)"),
        ("Kang_PBMC", "Kang PBMC\n(1 lane)"),
    ]
    y_h = np.arange(len(atlas_rows))[::-1]
    h_b = 0.34
    mono_vals = [float(sel_idx.loc[c, "pct_unsupported_pca"]) for c, _ in atlas_rows]
    acc_vals = [float(sel_idx.loc[c, "unsup_acc_pct"]) for c, _ in atlas_rows]

    b_m = ax_h.barh(y_h + h_b / 2, mono_vals, height=h_b, color=OI_VERMILION, edgecolor=INK, linewidth=0.55, label="Low support ($D_{\\mathrm{eff}} < 2$)", zorder=3)
    b_a = ax_h.barh(y_h - h_b / 2, acc_vals, height=h_b, color=OI_BLUE, edgecolor=INK, linewidth=0.55, label="k-NN acc. in low support", zorder=3)

    for yi, mv, av in zip(y_h, mono_vals, acc_vals):
        ax_h.text(mv + 1.5, yi + h_b / 2, f"{mv:.1f}%", va="center", ha="left", fontsize=6.9, fontweight="bold", color=INK)
        ax_h.text(av + 1.5, yi - h_b / 2, f"{av:.1f}%", va="center", ha="left", fontsize=6.9, color=INK)

    ax_h.set_yticks(y_h)
    ax_h.set_yticklabels([lbl for _, lbl in atlas_rows], fontsize=7.6)
    ax_h.set_xlim(0, 118)
    ax_h.set_xticks([0, 25, 50, 75, 100])
    ax_h.set_xlabel("Rate (%)")
    ax_h.set_title("Blind spot: accuracy hides low support", fontsize=8.6, pad=7.0)
    panel_tag(ax_h, "h", dx=-0.30, dy=1.06)

    # Clean bottom legends aligned directly beneath Panels g and h
    fig.legend(
        handles=[b_t1, b_t2, b_re],
        labels=["Top-1 donor", "2nd donor", "Other donors"],
        loc="lower center", bbox_to_anchor=(0.32, 0.008),
        ncol=3, fontsize=7.3, frameon=False, columnspacing=1.0, handlelength=1.2,
    )
    fig.legend(
        handles=[b_m, b_a],
        labels=["Low support ($D_{\\mathrm{eff}} < 2$)", "k-NN acc. in low support"],
        loc="lower center", bbox_to_anchor=(0.79, 0.008),
        ncol=2, fontsize=7.3, frameon=False, columnspacing=1.0, handlelength=1.2,
    )

    out_pdf = FIG_DIR / "Fig2_atlas_monopolies.pdf"
    sync_manuscript_copy(fig, out_pdf, "Fig2_atlas_monopolies")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
