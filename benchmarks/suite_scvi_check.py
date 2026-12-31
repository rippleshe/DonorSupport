"""Suite 5: Nonlinear Deep Generative Encoders (Frozen scVI vs True Nested scVI LODO vs scArches
Donor-Aware Query Surgery) on Baron Pancreas + Official `symphonypy` Numerical Parity Audit.

Hardware strategy:
  - Uses all 10 physical CPU cores (`torch.set_num_threads(10)`) for scVI/scArches negative-binomial
    training (avoids Windows PyTorch 2.5.1 CUDA NVRTC lgamma JIT dependency cleanly).
  - Directly demonstrates why frozen-encoder LODO collapses recall (over-conservatism from in-sample
    variational overfitting), whereas true Nested scVI LODO and donor-aware scArches query surgery
    restore nominal cross-donor FPR with strong novel ductal recall.
"""

from __future__ import annotations

import time
from pathlib import Path
import sys
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
import torch

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.audit import compute_donor_support
from donorsupport.calibration import CellLevelCalibrator, LODODonorCalibrator, weighted_upper_quantile
from donorsupport.data import (
    _resolve_baron_dir,
    iter_lodo_folds,
    load_baron_pancreas,
    load_kang_pbmc,
    sample_without_replacement_by_donor,
)
from donorsupport.detectors import make_detector
from donorsupport.embeddings import SymphonyLODOEmbedder

RESULTS_DIR = REPO_ROOT / "results"


def _load_baron_raw_counts() -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    bdir = _resolve_baron_dir()
    mats, donors, cts = [], [], []
    genes = None
    for i in range(1, 5):
        df = pd.read_csv(bdir / f"baron_human{i}.csv.gz")
        g_cols = df.columns[3:]
        if genes is None:
            genes = np.asarray(g_cols, dtype=str)
        mats.append(sparse.csr_matrix(df[g_cols].to_numpy(dtype=np.float32)))
        donors.extend([f"human{i}"] * len(df))
        cts.extend(df.iloc[:, 2].astype(str).tolist())
    return sparse.vstack(mats, format="csr"), np.asarray(genes), np.asarray(donors), np.asarray(cts)


def _select_hvg_raw(X_tr_raw: sparse.csr_matrix, n_hvg: int = 1500) -> np.ndarray:
    libs = np.asarray(X_tr_raw.sum(axis=1)).ravel()
    X_tr_log = sparse.diags(np.where(libs > 0, 1e4 / np.maximum(libs, 1e-12), 0.0)) @ X_tr_raw
    X_tr_log = X_tr_log.tocsr()
    X_tr_log.data = np.log1p(X_tr_log.data)
    mu = np.asarray(X_tr_log.mean(axis=0)).ravel()
    X_sq = X_tr_log.copy()
    X_sq.data **= 2
    var = np.asarray(X_sq.mean(axis=0)).ravel() - mu ** 2
    return np.argsort(var)[::-1][: min(n_hvg, X_tr_raw.shape[1])]


def _zstd_pair(Z_tr: np.ndarray, Z_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = Z_tr.mean(axis=0, keepdims=True)
    sd = Z_tr.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (Z_tr - mu) / sd, (Z_te - mu) / sd


def _fit_scvi_pair(
    X_tr: sparse.csr_matrix,
    d_tr: np.ndarray,
    X_te: sparse.csr_matrix,
    d_te: np.ndarray,
    n_latent: int = 20,
    max_epochs: int = 60,
    scarches: bool = False,
    query_epochs: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    import scvi

    scvi.settings.seed = 42
    hvg_idx = _select_hvg_raw(X_tr, n_hvg=1500)
    ad_tr = ad.AnnData(X=X_tr[:, hvg_idx].copy())
    ad_tr.obs["donor"] = pd.Categorical(d_tr)
    ad_te = ad.AnnData(X=X_te[:, hvg_idx].copy())
    ad_te.obs["donor"] = pd.Categorical(d_te)

    if not scarches:
        scvi.model.SCVI.setup_anndata(ad_tr)
        model = scvi.model.SCVI(ad_tr, n_latent=n_latent, n_layers=1, n_hidden=128)
        model.train(max_epochs=max_epochs, batch_size=256, enable_progress_bar=False, logger=False, accelerator="cpu")
        return model.get_latent_representation(ad_tr), model.get_latent_representation(ad_te)

    # Official scArches donor-aware architecture (Lotfollahi et al., Nature Biotechnology 2021)
    scvi.model.SCVI.setup_anndata(ad_tr, batch_key="donor")
    model = scvi.model.SCVI(
        ad_tr,
        n_latent=n_latent,
        n_layers=1,
        n_hidden=128,
        use_layer_norm="both",
        use_batch_norm="none",
        encode_covariates=True,
        deeply_inject_covariates=False,
    )
    model.train(max_epochs=max_epochs, batch_size=256, enable_progress_bar=False, logger=False, accelerator="cpu")
    Z_tr = model.get_latent_representation(ad_tr)

    q_model = scvi.model.SCVI.load_query_data(ad_te, model, accelerator="cpu")
    q_model.train(
        max_epochs=query_epochs,
        batch_size=256,
        plan_kwargs={"weight_decay": 0.0},
        enable_progress_bar=False,
        logger=False,
        accelerator="cpu",
    )
    Z_te = q_model.get_latent_representation(ad_te)
    return Z_tr, Z_te


def run_symphonypy_parity() -> pd.DataFrame:
    """Official `symphonypy 0.2.5` numerical parity audit on real Baron (4D) and Kang (8D) LODO folds."""
    import symphonypy as sp

    rows: list[dict] = []
    for cohort, nct in [(load_baron_pancreas(), "ductal"), (load_kang_pbmc(control_only=True), "B")]:
        for td, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=nct):
            X_tr, d_tr, y_tr = cohort.X_log[tr_m], cohort.donors[tr_m], cohort.cell_types[tr_m]
            X_te, d_te, y_te = cohort.X_log[te_m], cohort.donors[te_m], cohort.cell_types[te_m]
            is_nov = y_te == nct
            is_k = ~is_nov

            # 1. DonorSupport SymphonyLODOEmbedder
            emb = SymphonyLODOEmbedder(n_hvg=1500, n_pcs=30, standardize=True, sigma=0.1, ridge_lambda=1.0, seed=42)
            Z_tr_ds = emb.fit_transform(X_tr, d_tr)
            Z_te_ds = emb.transform(X_te)

            # 2. Official symphonypy on identical standardized PCA basis
            hvg_idx = emb.pca.hvg_idx_
            n_g = X_tr.shape[1]
            ad_ref = ad.AnnData(X=X_tr.copy())
            ad_ref.obs["donor"] = d_tr
            ad_ref.var["highly_variable"] = False
            ad_ref.var.iloc[hvg_idx, ad_ref.var.columns.get_loc("highly_variable")] = True
            ad_ref.var["mean"] = np.nan
            ad_ref.var["std"] = np.nan
            ad_ref.var.iloc[hvg_idx, ad_ref.var.columns.get_loc("mean")] = emb.pca.mu_.ravel()
            ad_ref.var.iloc[hvg_idx, ad_ref.var.columns.get_loc("std")] = emb.pca.sd_.ravel()
            ad_ref.obsm["X_pca"] = emb.pca.transform(X_tr)
            pcs_full = np.zeros((n_g, emb.pca.V_.shape[1]), dtype=np.float64)
            pcs_full[hvg_idx, :] = emb.pca.V_
            ad_ref.varm["PCs"] = pcs_full
            sp.pp.harmony_integrate(ad_ref, key="donor", verbose=False, random_seed=42, max_iter_harmony=15, sigma=0.1)

            ad_q = ad.AnnData(X=X_te.copy())
            ad_q.obs["donor"] = d_te
            sp.tl.map_embedding(ad_q, ad_ref, key="donor", sigma=0.1, lamb=1.0)
            Z_tr_sp = np.asarray(ad_ref.obsm["X_pca_harmony"], dtype=np.float64)
            Z_te_sp = np.asarray(ad_q.obsm["X_pca_harmony"], dtype=np.float64)

            cc_ds = CellLevelCalibrator("euclidean_knn", k=15, alpha=0.10).fit(Z_tr_ds, y_tr)
            sc_ds, fl_ds = cc_ds.score_and_flag(Z_te_ds)
            cc_sp = CellLevelCalibrator("euclidean_knn", k=15, alpha=0.10).fit(Z_tr_sp, y_tr)
            sc_sp, fl_sp = cc_sp.score_and_flag(Z_te_sp)

            sup_ds = compute_donor_support(Z_tr_ds, d_tr, Z_te_ds, k_bw=50)
            sup_sp = compute_donor_support(Z_tr_sp, d_tr, Z_te_sp, k_bw=50)

            rows.append({
                "cohort": cohort.name,
                "test_donor": td,
                "auroc_donorsupport_pct": float(roc_auc_score(is_nov.astype(int), sc_ds) * 100.0),
                "auroc_symphonypy_pct": float(roc_auc_score(is_nov.astype(int), sc_sp) * 100.0),
                "cell_fpr_donorsupport_pct": float(np.mean(fl_ds[is_k]) * 100.0),
                "cell_fpr_symphonypy_pct": float(np.mean(fl_sp[is_k]) * 100.0),
                "mean_deff_donorsupport": float(np.mean(sup_ds["d_eff"])),
                "mean_deff_symphonypy": float(np.mean(sup_sp["d_eff"])),
                "knn_score_pearson_r": float(np.corrcoef(sc_ds, sc_sp)[0, 1]),
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(10)

    print("[suite5] 1/2 Running official `symphonypy 0.2.5` numerical parity audit on Baron & Kang...", flush=True)
    df_sp = run_symphonypy_parity()
    df_sp.to_csv(RESULTS_DIR / "symphonypy_parity.csv", index=False)
    print(df_sp.groupby("cohort").mean(numeric_only=True).round(3).to_string())

    print("\n[suite5] 2/2 Running Frozen scVI, True Nested scVI LODO, and scArches (10 CPU threads)...", flush=True)
    X_raw, _, donors, cell_types = _load_baron_raw_counts()
    novel_ct = "ductal"
    uniq_donors = sorted(np.unique(donors).tolist())

    fold_rows: list[dict] = []
    scale_rows: list[dict] = []

    for td in uniq_donors:
        t_f = time.perf_counter()
        te_m = donors == td
        tr_m = (~te_m) & (cell_types != novel_ct)
        X_tr, d_tr, y_tr = X_raw[tr_m], donors[tr_m], cell_types[tr_m]
        X_te, d_te, y_te = X_raw[te_m], donors[te_m], cell_types[te_m]
        is_nov = y_te == novel_ct
        is_k = ~is_nov
        m_ac = y_te == "acinar"
        uniq_in = sorted(np.unique(d_tr).tolist())

        # --- Protocol A: Unintegrated scVI (Frozen LODO vs True Nested LODO, strictly matched 60 epochs) ---
        Z_tr, Z_te = _fit_scvi_pair(X_tr, d_tr, X_te, d_te, n_latent=20, max_epochs=60, scarches=False)
        cc = CellLevelCalibrator("euclidean_knn", k=15, alpha=0.10).fit(Z_tr, y_tr, d_tr)
        lc_frz = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit(Z_tr, d_tr, y_tr)
        sc_te, fl_c = cc.score_and_flag(Z_te)
        _, fl_frz = lc_frz.score_and_flag(Z_te)
        sc_te_cos = make_detector("cosine_knn", k=15).fit(Z_tr).score(Z_te, exclude_self=False)
        Z_tr_z, Z_te_z = _zstd_pair(Z_tr, Z_te)
        sc_te_zstd = make_detector("euclidean_knn", k=15).fit(Z_tr_z).score(Z_te_z, exclude_self=False)
        sup = compute_donor_support(Z_tr, d_tr, Z_te, k_bw=50)
        auroc = float(roc_auc_score(is_nov.astype(int), sc_te) * 100.0)
        auroc_cos = float(roc_auc_score(is_nov.astype(int), sc_te_cos) * 100.0)
        auroc_zstd = float(roc_auc_score(is_nov.astype(int), sc_te_zstd) * 100.0)
        ac_mono = float(np.mean(sup["d_eff"][m_ac] < 2.0) * 100.0) if m_ac.any() else float("nan")

        # True Nested scVI LODO (strictly matched max_epochs=60 on D-1=2 donors per inner fold)
        s_in = np.empty(Z_tr.shape[0], dtype=np.float64)
        s_in_cos = np.empty(Z_tr.shape[0], dtype=np.float64)
        s_in_zstd = np.empty(Z_tr.shape[0], dtype=np.float64)
        w_in = np.empty(Z_tr.shape[0], dtype=np.float64)
        for d_id in uniq_in:
            mv = d_tr == d_id
            mi = ~mv
            Z_itr, Z_iv = _fit_scvi_pair(X_tr[mi], d_tr[mi], X_tr[mv], d_tr[mv], n_latent=20, max_epochs=60, scarches=False)
            s_in[mv] = make_detector("euclidean_knn", k=15).fit(Z_itr).score(Z_iv, exclude_self=False)
            s_in_cos[mv] = make_detector("cosine_knn", k=15).fit(Z_itr).score(Z_iv, exclude_self=False)
            Z_itr_z, Z_iv_z = _zstd_pair(Z_itr, Z_iv)
            s_in_zstd[mv] = make_detector("euclidean_knn", k=15).fit(Z_itr_z).score(Z_iv_z, exclude_self=False)
            w_in[mv] = 1.0 / (len(uniq_in) * int(mv.sum()))
        fl_nes = sc_te > weighted_upper_quantile(s_in, w_in, 0.90)
        fl_nes_cos = sc_te_cos > weighted_upper_quantile(s_in_cos, w_in, 0.90)
        fl_nes_zstd = sc_te_zstd > weighted_upper_quantile(s_in_zstd, w_in, 0.90)

        fold_rows.append({
            "test_donor": td,
            "protocol": "scVI_Unintegrated",
            "auroc_pct": auroc,
            "auroc_cos_pct": auroc_cos,
            "auroc_zstd_pct": auroc_zstd,
            "cell_fpr_pct": float(np.mean(fl_c[is_k]) * 100.0),
            "frozen_lodo_fpr_pct": float(np.mean(fl_frz[is_k]) * 100.0),
            "nested_lodo_fpr_pct": float(np.mean(fl_nes[is_k]) * 100.0),
            "nested_lodo_cos_fpr_pct": float(np.mean(fl_nes_cos[is_k]) * 100.0),
            "nested_lodo_zstd_fpr_pct": float(np.mean(fl_nes_zstd[is_k]) * 100.0),
            "cell_nov_rec_pct": float(np.mean(fl_c[is_nov]) * 100.0),
            "frozen_lodo_nov_rec_pct": float(np.mean(fl_frz[is_nov]) * 100.0),
            "nested_lodo_nov_rec_pct": float(np.mean(fl_nes[is_nov]) * 100.0),
            "nested_lodo_cos_nov_rec_pct": float(np.mean(fl_nes_cos[is_nov]) * 100.0),
            "nested_lodo_zstd_nov_rec_pct": float(np.mean(fl_nes_zstd[is_nov]) * 100.0),
            "pct_below_deff2": float(np.mean(sup["d_eff"] < 2.0) * 100.0),
            "acinar_pct_below_deff2": ac_mono,
        })

        # Single-donor scaling check in unintegrated scVI latent space (locked eligible donors)
        rng = np.random.default_rng(42)
        for D_ref in (1, 3):
            elig = [d for d in uniq_in if int(np.sum(d_tr == d)) >= int(np.ceil(1000 / D_ref))]
            combos = [[d] for d in elig] if D_ref == 1 else [elig]
            for N_ref in (200, 500, 1000):
                for comb in combos:
                    for rep in range(3):
                        sel = sample_without_replacement_by_donor(d_tr, comb, N_ref, rng)
                        c_s = CellLevelCalibrator("euclidean_knn", k=15, alpha=0.10).fit(Z_tr[sel])
                        _, fl_s = c_s.score_and_flag(Z_te[is_k])
                        scale_rows.append({
                            "test_donor": td, "D_ref": D_ref, "N_ref": N_ref, "rep": rep,
                            "fpr_pct": float(np.mean(fl_s) * 100.0),
                        })

        # --- Protocol B: Donor-aware scArches query surgery (strictly matched 60/30 epochs) ---
        Za_tr, Za_te = _fit_scvi_pair(X_tr, d_tr, X_te, d_te, n_latent=20, max_epochs=60, scarches=True, query_epochs=30)
        cca = CellLevelCalibrator("euclidean_knn", k=15, alpha=0.10).fit(Za_tr, y_tr, d_tr)
        lca_frz = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit(Za_tr, d_tr, y_tr)
        sca_te, fla_c = cca.score_and_flag(Za_te)
        _, fla_frz = lca_frz.score_and_flag(Za_te)
        sca_te_cos = make_detector("cosine_knn", k=15).fit(Za_tr).score(Za_te, exclude_self=False)
        Za_tr_z, Za_te_z = _zstd_pair(Za_tr, Za_te)
        sca_te_zstd = make_detector("euclidean_knn", k=15).fit(Za_tr_z).score(Za_te_z, exclude_self=False)
        sup_a = compute_donor_support(Za_tr, d_tr, Za_te, k_bw=50)
        auroc_a = float(roc_auc_score(is_nov.astype(int), sca_te) * 100.0)
        auroc_a_cos = float(roc_auc_score(is_nov.astype(int), sca_te_cos) * 100.0)
        auroc_a_zstd = float(roc_auc_score(is_nov.astype(int), sca_te_zstd) * 100.0)
        ac_mono_a = float(np.mean(sup_a["d_eff"][m_ac] < 2.0) * 100.0) if m_ac.any() else float("nan")

        # True Nested scArches LODO (strictly matched max_epochs=60, query_epochs=30)
        sa_in = np.empty(Za_tr.shape[0], dtype=np.float64)
        sa_in_cos = np.empty(Za_tr.shape[0], dtype=np.float64)
        sa_in_zstd = np.empty(Za_tr.shape[0], dtype=np.float64)
        wa_in = np.empty(Za_tr.shape[0], dtype=np.float64)
        for d_id in uniq_in:
            mv = d_tr == d_id
            mi = ~mv
            Z_itr, Z_iv = _fit_scvi_pair(
                X_tr[mi], d_tr[mi], X_tr[mv], d_tr[mv],
                n_latent=20, max_epochs=60, scarches=True, query_epochs=30,
            )
            sa_in[mv] = make_detector("euclidean_knn", k=15).fit(Z_itr).score(Z_iv, exclude_self=False)
            sa_in_cos[mv] = make_detector("cosine_knn", k=15).fit(Z_itr).score(Z_iv, exclude_self=False)
            Z_itr_z, Z_iv_z = _zstd_pair(Z_itr, Z_iv)
            sa_in_zstd[mv] = make_detector("euclidean_knn", k=15).fit(Z_itr_z).score(Z_iv_z, exclude_self=False)
            wa_in[mv] = 1.0 / (len(uniq_in) * int(mv.sum()))
        fla_nes = sca_te > weighted_upper_quantile(sa_in, wa_in, 0.90)
        fla_nes_cos = sca_te_cos > weighted_upper_quantile(sa_in_cos, wa_in, 0.90)
        fla_nes_zstd = sca_te_zstd > weighted_upper_quantile(sa_in_zstd, wa_in, 0.90)

        fold_rows.append({
            "test_donor": td,
            "protocol": "scArches_DonorAware",
            "auroc_pct": auroc_a,
            "auroc_cos_pct": auroc_a_cos,
            "auroc_zstd_pct": auroc_a_zstd,
            "cell_fpr_pct": float(np.mean(fla_c[is_k]) * 100.0),
            "frozen_lodo_fpr_pct": float(np.mean(fla_frz[is_k]) * 100.0),
            "nested_lodo_fpr_pct": float(np.mean(fla_nes[is_k]) * 100.0),
            "nested_lodo_cos_fpr_pct": float(np.mean(fla_nes_cos[is_k]) * 100.0),
            "nested_lodo_zstd_fpr_pct": float(np.mean(fla_nes_zstd[is_k]) * 100.0),
            "cell_nov_rec_pct": float(np.mean(fla_c[is_nov]) * 100.0),
            "frozen_lodo_nov_rec_pct": float(np.mean(fla_frz[is_nov]) * 100.0),
            "nested_lodo_nov_rec_pct": float(np.mean(fla_nes[is_nov]) * 100.0),
            "nested_lodo_cos_nov_rec_pct": float(np.mean(fla_nes_cos[is_nov]) * 100.0),
            "nested_lodo_zstd_nov_rec_pct": float(np.mean(fla_nes_zstd[is_nov]) * 100.0),
            "pct_below_deff2": float(np.mean(sup_a["d_eff"] < 2.0) * 100.0),
            "acinar_pct_below_deff2": ac_mono_a,
        })
        print(
            f"[suite5] {td} ({time.perf_counter()-t_f:.1f}s) | "
            f"scVI: AUC={auroc:.1f} Cell={fold_rows[-2]['cell_fpr_pct']:.1f} FrzLODO={fold_rows[-2]['frozen_lodo_fpr_pct']:.1f}(rec {fold_rows[-2]['frozen_lodo_nov_rec_pct']:.1f}) "
            f"NesLODO={fold_rows[-2]['nested_lodo_fpr_pct']:.1f}(rec {fold_rows[-2]['nested_lodo_nov_rec_pct']:.1f}) | "
            f"scArches: AUC={auroc_a:.1f} Cell={fold_rows[-1]['cell_fpr_pct']:.1f} NesLODO={fold_rows[-1]['nested_lodo_fpr_pct']:.1f}(rec {fold_rows[-1]['nested_lodo_nov_rec_pct']:.1f})",
            flush=True,
        )

    df_f = pd.DataFrame(fold_rows)
    df_s = pd.DataFrame(scale_rows)
    df_f.to_csv(RESULTS_DIR / "scvi_baron_validation.csv", index=False)
    df_s.to_csv(RESULTS_DIR / "scvi_baron_scaling.csv", index=False)

    print("\n=== Suite 5: scVI & scArches Baron Summary (4-donor mean) ===")
    print(df_f.groupby("protocol").mean(numeric_only=True).round(2).to_string())
    print("\n=== scVI Baron Scaling (D=1 vs D=3) ===")
    print(df_s.groupby(["D_ref", "N_ref", "test_donor"])["fpr_pct"].mean().groupby(["D_ref", "N_ref"]).mean().round(2))
    print(f"[DONE] Suite 5 saved in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
