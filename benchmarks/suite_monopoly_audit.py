"""Suite 2: Real-atlas local donor monopoly audit (Baron 4D, HCA Heart 14D, Kang 8D),
UMAP visual caches for Fig. 2, selective label-transfer lift, and finite-sample D>=3 boundary.
"""

from __future__ import annotations

import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import umap

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.audit import compute_donor_support, summarize_monopolies
from donorsupport.data import (
    MultiDonorCohort,
    iter_lodo_folds,
    load_baron_pancreas,
    load_hca_heart,
    load_kang_pbmc,
    load_lee2020_pbmc,
    sample_without_replacement_by_donor,
)
from donorsupport.detectors import compute_vote_confidence
from donorsupport.embeddings import SymphonyLODOEmbedder, UnintegratedPCAEmbedder

RESULTS_DIR = REPO_ROOT / "results"


def audit_full_atlas_lodo(
    cohort: MultiDonorCohort,
    save_umap_csv: Path | None = None,
    k_bw: int = 50,
    k_vote: int = 15,
    also_symphony: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Compute strict LODO local D_eff(x), N_Kish(x), and selective label transfer for every cell in an atlas."""
    n = cohort.X_log.shape[0]
    d_eff_all = np.full(n, np.nan, dtype=np.float64)
    n_kish_all = np.full(n, np.nan, dtype=np.float64)
    top_share_all = np.full(n, np.nan, dtype=np.float64)
    pred_all = np.empty(n, dtype=object)
    d_eff_sym = np.full(n, np.nan, dtype=np.float64)

    for test_d, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=None):
        emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        Z_tr = emb.fit_transform(cohort.X_log[tr_m])
        Z_te = emb.transform(cohort.X_log[te_m])
        sup = compute_donor_support(Z_tr, cohort.donors[tr_m], Z_te, k_bw=k_bw)
        vc = compute_vote_confidence(Z_tr, cohort.cell_types[tr_m], Z_te, k=k_vote)
        d_eff_all[te_m] = sup["d_eff"]
        n_kish_all[te_m] = sup["n_kish"]
        top_share_all[te_m] = sup["top_donor_share"]
        pred_all[te_m] = vc["pred_labels"]

        if also_symphony:
            sym = SymphonyLODOEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
            Zs_tr = sym.fit_transform(cohort.X_log[tr_m], cohort.donors[tr_m])
            Zs_te = sym.transform(cohort.X_log[te_m])
            sup_s = compute_donor_support(Zs_tr, cohort.donors[tr_m], Zs_te, k_bw=k_bw)
            d_eff_sym[te_m] = sup_s["d_eff"]

    valid = ~np.isnan(d_eff_all)
    y_true = cohort.cell_types[valid]
    y_pred = pred_all[valid].astype(str)
    de = d_eff_all[valid]
    nk = n_kish_all[valid]
    ts = top_share_all[valid]
    de_s = d_eff_sym[valid]

    summary_df = summarize_monopolies(y_true, de, ts, nk, deff_threshold=2.0)
    summary_df.insert(0, "cohort", cohort.name)
    if also_symphony:
        sym_pct = []
        sym_mean = []
        for ct in summary_df["cell_type"]:
            m = y_true == ct
            sym_pct.append(float(np.mean(de_s[m] < 2.0) * 100.0))
            sym_mean.append(float(np.mean(de_s[m])))
        summary_df["symphony_mean_d_eff"] = sym_mean
        summary_df["symphony_pct_below_deff2"] = sym_pct

    # Selective label transfer comparison: All cells vs Supported (D_eff >= 2) vs Unsupported (D_eff < 2)
    m_sup = de >= 2.0
    m_uns = ~m_sup
    # Restrict macro-F1 to classes with >= 10 cells in the overall valid pool
    vc_ct = pd.Series(y_true).value_counts()
    major_cts = sorted(vc_ct[vc_ct >= 20].index.tolist())
    sel_stats = {
        "cohort": cohort.name,
        "n_cells": int(valid.sum()),
        "n_donors": int(np.unique(cohort.donors[valid]).size),
        "pct_unsupported_pca": float(m_uns.mean() * 100.0),
        "pct_unsupported_symphony": float(np.mean(de_s < 2.0) * 100.0) if also_symphony else float("nan"),
        "all_acc_pct": float(accuracy_score(y_true, y_pred) * 100.0),
        "sup_acc_pct": float(accuracy_score(y_true[m_sup], y_pred[m_sup]) * 100.0) if m_sup.any() else float("nan"),
        "unsup_acc_pct": float(accuracy_score(y_true[m_uns], y_pred[m_uns]) * 100.0) if m_uns.any() else float("nan"),
        "all_macro_f1_pct": float(f1_score(y_true, y_pred, labels=major_cts, average="macro", zero_division=0) * 100.0),
        "sup_macro_f1_pct": float(
            f1_score(
                y_true[m_sup],
                y_pred[m_sup],
                labels=[c for c in major_cts if np.sum(y_true[m_sup] == c) >= 10],
                average="macro",
                zero_division=0,
            )
            * 100.0
        )
        if m_sup.any()
        else float("nan"),
    }

    if save_umap_csv is not None:
        # Compute clean global 2D UMAP solely for visualization of the atlas structure
        emb_viz = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        Z_viz = emb_viz.fit_transform(cohort.X_log[valid])
        reducer = umap.UMAP(n_neighbors=20, min_dist=0.35, metric="euclidean", random_state=42)
        coords = reducer.fit_transform(Z_viz)
        df_u = pd.DataFrame({
            "umap1": coords[:, 0].astype(np.float32),
            "umap2": coords[:, 1].astype(np.float32),
            "cell_type": y_true,
            "donor": cohort.donors[valid],
            "d_eff_pca": de.astype(np.float32),
            "d_eff_symphony": de_s.astype(np.float32),
            "n_kish": nk.astype(np.float32),
            "top_donor_share": ts.astype(np.float32),
        })
        if "source" in cohort.meta.columns:
            df_u["source"] = cohort.meta["source"].astype(str).to_numpy()[valid]
        df_u.to_csv(save_umap_csv, index=False)

    return summary_df, sel_stats


def run_donor_count_boundary(
    cohort: MultiDonorCohort,
    d_values: list[int],
    n_total: int = 600,
    n_repeats: int = 5,
    k_bw: int = 50,
    seed: int = 77,
) -> list[dict]:
    """Quantify finite-sample D_eff(x) ceiling across reference donor counts D (proving D >= 3 floor)."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for test_d, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=None):
        emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        Z_tr = emb.fit_transform(cohort.X_log[tr_m])
        Z_te = emb.transform(cohort.X_log[te_m])
        d_tr = cohort.donors[tr_m]
        uniq_tr = sorted(np.unique(d_tr).tolist())
        for D_ref in d_values:
            per_d = int(np.ceil(n_total / D_ref))
            elig = [d for d in uniq_tr if int(np.sum(d_tr == d)) >= per_d]
            if len(elig) < D_ref:
                continue
            for rep in range(n_repeats):
                comb = sorted(rng.choice(elig, size=D_ref, replace=False).tolist())
                sel = sample_without_replacement_by_donor(d_tr, comb, n_total, rng)
                sup = compute_donor_support(Z_tr[sel], d_tr[sel], Z_te, k_bw=k_bw)
                de = sup["d_eff"]
                rows.append({
                    "cohort": cohort.name,
                    "test_donor": test_d,
                    "D_ref": D_ref,
                    "N_ref": n_total,
                    "rep": rep,
                    "mean_d_eff": float(np.mean(de)),
                    "median_d_eff": float(np.median(de)),
                    "pct_pass_deff2": float(np.mean(de >= 2.0) * 100.0),
                    "pct_pass_deff1p5": float(np.mean(de >= 1.5) * 100.0),
                })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baron = load_baron_pancreas()
    kang = load_kang_pbmc(control_only=True)
    hca_full = load_hca_heart(nuclei_only=False)
    hca_nuc = load_hca_heart(nuclei_only=True)
    lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000)
    lee_m = load_lee2020_pbmc(condition="COVID-19", severity_contains="mild", min_cells_per_donor=1000)

    print("[suite2] Auditing real-atlas local monopolies (PCA + Symphony) & building UMAP caches...", flush=True)
    df_b, st_b = audit_full_atlas_lodo(baron, save_umap_csv=RESULTS_DIR / "viz_baron_monopoly_umap.csv")
    df_hf, st_hf = audit_full_atlas_lodo(hca_full, save_umap_csv=RESULTS_DIR / "viz_hca_full_monopoly_umap.csv")
    df_hn, st_hn = audit_full_atlas_lodo(hca_nuc, save_umap_csv=None)
    df_lh, st_lh = audit_full_atlas_lodo(lee_h, save_umap_csv=None)
    df_lm, st_lm = audit_full_atlas_lodo(lee_m, save_umap_csv=None)
    df_k, st_k = audit_full_atlas_lodo(kang, save_umap_csv=None)

    df_mono = pd.concat([df_b, df_hf, df_hn, df_lh, df_lm, df_k], ignore_index=True)
    df_mono.to_csv(RESULTS_DIR / "monopoly_summary_all_cohorts.csv", index=False)
    df_sel = pd.DataFrame([st_b, st_hf, st_hn, st_lh, st_lm, st_k])
    df_sel.to_csv(RESULTS_DIR / "monopoly_selective_transfer.csv", index=False)

    print("[suite2] Running finite-sample D >= 3 donor-count boundary audit...", flush=True)
    b_rows = []
    b_rows += run_donor_count_boundary(kang, d_values=[1, 2, 3, 4, 6], n_total=480, n_repeats=5)
    b_rows += run_donor_count_boundary(hca_nuc, d_values=[1, 2, 3, 4, 6, 10], n_total=480, n_repeats=5)
    df_bnd = pd.DataFrame(b_rows)
    df_bnd.to_csv(RESULTS_DIR / "donor_count_deff_boundary.csv", index=False)

    print("\n=== Top Monopolized Cell Types (Baron & HCA Heart Full) ===")
    for cname in ("Baron_Pancreas", "HCA_Heart_Full", "HCA_Heart_Nuclei"):
        sub = df_mono[df_mono["cohort"] == cname].head(6)
        print(f"\n-- {cname} --")
        print(sub[["cell_type", "n_cells", "mean_d_eff", "pct_below_deff2", "symphony_pct_below_deff2"]].round(2).to_string(index=False))

    print("\n=== Selective Label-Transfer Lift (D_eff >= 2 vs All) ===")
    print(df_sel[["cohort", "pct_unsupported_pca", "pct_unsupported_symphony", "all_acc_pct", "sup_acc_pct", "unsup_acc_pct", "all_macro_f1_pct", "sup_macro_f1_pct"]].round(2).to_string(index=False))

    print("\n=== Finite-Sample D >= 3 Donor-Count Boundary ===")
    print(df_bnd.groupby(["cohort", "D_ref"])[["mean_d_eff", "pct_pass_deff2"]].mean().round(2))
    print(f"\n[DONE] Suite 2 saved in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
