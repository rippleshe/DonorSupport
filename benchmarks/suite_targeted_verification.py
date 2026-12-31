"""Suite 6: Targeted Reviewer-Driven Verification Audits (P0-P2, zero dataset bloat).

Executes five surgical verification modules across the existing 34 cleanly stratified donors
plus the 4 Severe COVID-19 clinical query patients (parallelized across physical CPU cores):
  1. Standard `donor-iLISI` (harmonypy.lisi.compute_simpson, perp=15 & perp=30) concordance
     and wall-clock comparison against DonorSupport adaptive-median D_eff(x) (k_bw=50),
     plus two-tier severe-concentration breakdown (D_eff < 1.5, top-1 share >= 80%).
  2. Controlled low-dimensional manifold-shift simulation (m = 3 in p = 30) verifying
     Theorem 1 (q_alpha ~ N_ref^{-1/m} contraction & pi_out: 0 -> 1 phase transition).
  3. Five-way LODO calibration gain decomposition across all 34 donors:
       Cell_LOO vs Split_Cell_Conformal (80/20 inductive, Lopez-De-Castro et al. 2025)
       vs Frozen_PCA_LODO vs CellWeighted_Nested_LODO vs EqualDonor_Nested_LODO,
     plus tau_D in {1.5, 1.8, 2.0, 2.5} threshold sensitivity.
  4. Full 34-donor per-donor FPR deployment dispersion summary (median, IQR, max, >10%).
  5. Patient-aggregated (n = 4 paired severe patients) biological & QC verification of
     Lee2020 Severe COVID-19 flagged vs unflagged cells: canonical Type-I IFN/ISG (14 genes),
     myeloid hyper-inflammation (S100A8/A9/A12, IL1B, CXCL8), marker-gated within-lineage
     strata (Myeloid, T, NK, B), and technical QC covariates (n_counts, n_genes, mt_frac).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.audit import compute_donor_support
from donorsupport.calibration import (
    CellLevelCalibrator,
    LODODonorCalibrator,
    conformal_upper_quantile,
    weighted_upper_quantile,
)
from donorsupport.data import (
    MultiDonorCohort,
    iter_lodo_folds,
    load_baron_pancreas,
    load_hca_heart,
    load_kang_pbmc,
    load_lee2020_pbmc,
)
from donorsupport.detectors import _fast_topk_euclidean, make_detector
from donorsupport.embeddings import UnintegratedPCAEmbedder, optimal_cpu_workers

RESULTS_DIR = REPO_ROOT / "results"


# ==============================================================================
# Check 1: Official harmonypy donor-iLISI parity + timing + two-tier breakdown
# ==============================================================================
def _compute_ref_to_query_lisi(
    Z_ref: np.ndarray,
    donors_ref: np.ndarray,
    Z_query: np.ndarray,
    perplexity: float,
) -> tuple[np.ndarray, float, float]:
    """Compute reference-to-query donor-iLISI using official harmonypy.lisi.compute_simpson."""
    from harmonypy.lisi import compute_simpson

    t0 = time.perf_counter()
    k_req = min(int(round(perplexity * 3)), Z_ref.shape[0])
    dists, idxs = _fast_topk_euclidean(
        np.ascontiguousarray(Z_query, dtype=np.float64),
        np.ascontiguousarray(Z_ref, dtype=np.float64),
        k_req,
        use_gpu=False,
    )
    t_knn_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    labels = pd.Categorical(np.asarray(donors_ref, dtype=str))
    simpson = compute_simpson(
        dists.T,
        idxs.T,
        labels,
        len(labels.categories),
        float(perplexity),
    )
    lisi = np.where(simpson > 0.0, 1.0 / simpson, 1.0)
    t_kernel_ms = (time.perf_counter() - t1) * 1000.0
    return lisi, t_knn_ms + t_kernel_ms, t_kernel_ms


def _lisi_fold_worker(args: tuple) -> tuple[dict, pd.DataFrame | None]:
    cohort_name, test_d, X_tr, d_tr, X_te, y_te, save_scatter, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
    Z_tr = np.asarray(emb.fit_transform(X_tr, d_tr), dtype=np.float64)
    Z_te = np.asarray(emb.transform(X_te), dtype=np.float64)

    # Time DonorSupport D_eff (k_bw = 50) split into kNN + closed-form kernel aggregation
    t0 = time.perf_counter()
    dists50, idxs50 = _fast_topk_euclidean(Z_te, Z_tr, min(50, Z_tr.shape[0]), use_gpu=False)
    t_knn50 = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    bw = np.median(dists50, axis=1, keepdims=True)
    bw = np.where(bw > 1e-12, bw, np.maximum(np.max(dists50, axis=1, keepdims=True), 1e-12))
    w = np.exp(-0.5 * (dists50 / bw) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-18)
    uniq_d, d_int = np.unique(np.asarray(d_tr, dtype=str), return_inverse=True)
    W_d = np.zeros((Z_te.shape[0], uniq_d.size), dtype=np.float64)
    rows_idx = np.repeat(np.arange(Z_te.shape[0]), dists50.shape[1])
    np.add.at(W_d, (rows_idx, d_int[idxs50.ravel()]), w.ravel())
    d_eff = 1.0 / np.maximum(np.sum(W_d ** 2, axis=1), 1e-18)
    top_share = np.max(W_d, axis=1)
    t_ds_kernel = (time.perf_counter() - t1) * 1000.0
    t_ds_total = t_knn50 + t_ds_kernel

    # Official harmonypy donor-iLISI at perplexity 15 (k=45, matched scale) and 30 (k=90, default)
    lisi15, t_l15_total, t_l15_kernel = _compute_ref_to_query_lisi(Z_tr, d_tr, Z_te, perplexity=15.0)
    lisi30, t_l30_total, t_l30_kernel = _compute_ref_to_query_lisi(Z_tr, d_tr, Z_te, perplexity=30.0)

    rho15 = float(spearmanr(d_eff, lisi15).statistic)
    r15 = float(pearsonr(d_eff, lisi15).statistic)
    agree15 = float(np.mean((d_eff < 2.0) == (lisi15 < 2.0)) * 100.0)

    rho30 = float(spearmanr(d_eff, lisi30).statistic)
    r30 = float(pearsonr(d_eff, lisi30).statistic)
    agree30 = float(np.mean((d_eff < 2.0) == (lisi30 < 2.0)) * 100.0)

    summary = {
        "cohort": cohort_name,
        "test_donor": test_d,
        "n_query": int(Z_te.shape[0]),
        "n_ref_donors": int(uniq_d.size),
        "mean_deff": float(np.mean(d_eff)),
        "mean_lisi15": float(np.mean(lisi15)),
        "mean_lisi30": float(np.mean(lisi30)),
        "pct_deff_lt2": float(np.mean(d_eff < 2.0) * 100.0),
        "pct_lisi15_lt2": float(np.mean(lisi15 < 2.0) * 100.0),
        "pct_lisi30_lt2": float(np.mean(lisi30 < 2.0) * 100.0),
        "pct_deff_lt1p5": float(np.mean(d_eff < 1.5) * 100.0),
        "pct_top_ge80": float(np.mean(top_share >= 0.80) * 100.0),
        "spearman_rho_p15": rho15,
        "pearson_r_p15": r15,
        "binary_agree_p15_pct": agree15,
        "spearman_rho_p30": rho30,
        "pearson_r_p30": r30,
        "binary_agree_p30_pct": agree30,
        "deff_total_ms": round(t_ds_total, 2),
        "deff_kernel_ms": round(t_ds_kernel, 2),
        "lisi15_total_ms": round(t_l15_total, 2),
        "lisi15_kernel_ms": round(t_l15_kernel, 2),
        "lisi30_total_ms": round(t_l30_total, 2),
        "lisi30_kernel_ms": round(t_l30_kernel, 2),
    }

    scat = None
    if save_scatter:
        rng = np.random.default_rng(seed)
        n_take = min(400, Z_te.shape[0])
        take = rng.choice(Z_te.shape[0], size=n_take, replace=False)
        scat = pd.DataFrame({
            "cohort": cohort_name,
            "test_donor": test_d,
            "cell_type": y_te[take],
            "d_eff": d_eff[take],
            "lisi15": lisi15[take],
            "lisi30": lisi30[take],
            "top_donor_share": top_share[take],
        })
    return summary, scat


def run_lisi_parity(cohorts: list[tuple[MultiDonorCohort, str | None]]) -> None:
    t0 = time.perf_counter()
    jobs = []
    scatter_cohorts = {"Baron_Pancreas", "HCA_Heart_Full", "Lee2020_Healthy_PBMC", "Kang_PBMC"}
    for idx_c, (coh, nct) in enumerate(cohorts):
        for idx_f, (td, tr_m, te_m) in enumerate(iter_lodo_folds(coh, novel_cell_type=nct)):
            save_sc = (coh.name in scatter_cohorts) and (idx_f < 4)
            jobs.append((
                coh.name, td,
                coh.X_log[tr_m], coh.donors[tr_m],
                coh.X_log[te_m], coh.cell_types[te_m],
                save_sc, 1000 + idx_c * 100 + idx_f,
            ))
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    rows, scats = [], []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for row, sc in pool.map(_lisi_fold_worker, jobs):
            rows.append(row)
            if sc is not None:
                scats.append(sc)
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(RESULTS_DIR / "lisi_concordance_summary.csv", index=False)
    pd.concat(scats, ignore_index=True).to_csv(RESULTS_DIR / "viz_lisi_vs_deff_scatter.csv", index=False)
    print(f"[Check 1] LISI parity done ({len(rows)} folds) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Check 2: Controlled Low-Dimensional Manifold-Shift Simulation (Theorem 1)
# ==============================================================================
def run_manifold_shift_simulation() -> None:
    """Verify Theorem 1: q_90 ~ N_ref^{-1/m} contraction & pi_out: 0 -> 1 FPR transition."""
    t0 = time.perf_counter()
    m_int = 3
    p_amb = 30
    k_nn = 15
    alpha = 0.10
    n_test = 2000
    n_refs = [100, 250, 500, 1000, 2500, 5000]
    sigma_perp = 0.04  # total L2 orthogonal noise scale (per-coord std = sigma_perp / sqrt(p - 6))
    shift_ratios = [0.0, 2.0, 4.0, 8.0, 12.0]  # Delta_donor / sigma_perp -> Delta in {0, 0.08, 0.16, 0.32, 0.48}
    n_seeds = 10

    def _embed_manifold(u: np.ndarray, Q_par: np.ndarray, Q_perp: np.ndarray, noise_norm: float, rng: np.random.Generator) -> np.ndarray:
        feats = np.column_stack([
            u[:, 0], u[:, 1], u[:, 2],
            0.35 * np.sin(u[:, 0] * u[:, 1]),
            0.35 * np.cos(u[:, 1] + u[:, 2]),
            0.35 * u[:, 0] * u[:, 2],
        ])
        Z = feats @ Q_par.T
        if noise_norm > 0.0:
            d_perp = Q_perp.shape[1]
            eps = rng.normal(0.0, noise_norm / np.sqrt(d_perp), size=(u.shape[0], d_perp))
            Z = Z + eps @ Q_perp.T
        return Z

    rows: list[dict] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(2026 + seed * 37)
        # Random orthonormal basis splitting 6D manifold embedding span vs 24D orthogonal complement
        G = rng.normal(size=(p_amb, p_amb))
        Q, _ = np.linalg.qr(G)
        Q_par = Q[:, :6]
        Q_perp = Q[:, 6:]
        e_shift = Q_perp[:, 0]  # unit transverse shift direction orthogonal to manifold

        # Base unseen-donor test coordinates (shared across shift_ratios for low-variance comparison)
        u_te = rng.uniform(-1.0, 1.0, size=(n_test, m_int))
        Z_te_base = _embed_manifold(u_te, Q_par, Q_perp, sigma_perp, rng)

        # Pure zero-noise check for exact theoretical slope -1/m = -1/3
        for n_ref in n_refs:
            u_ref = rng.uniform(-1.0, 1.0, size=(n_ref, m_int))
            Z_ref_noisy = _embed_manifold(u_ref, Q_par, Q_perp, sigma_perp, rng)
            Z_ref_clean = _embed_manifold(u_ref, Q_par, Q_perp, 0.0, rng)

            # Exact cell-level LOO threshold (inverted_cdf conformal order statistic)
            d_loo_n, _ = _fast_topk_euclidean(Z_ref_noisy, Z_ref_noisy, k_nn + 1, use_gpu=False)
            s_cal_n = np.mean(d_loo_n[:, 1:], axis=1)
            q90_n = conformal_upper_quantile(s_cal_n, alpha)
            if not np.isfinite(q90_n):
                q90_n = float(np.max(s_cal_n))

            d_loo_c, _ = _fast_topk_euclidean(Z_ref_clean, Z_ref_clean, k_nn + 1, use_gpu=False)
            s_cal_c = np.mean(d_loo_c[:, 1:], axis=1)
            q90_c = conformal_upper_quantile(s_cal_c, alpha)
            if not np.isfinite(q90_c):
                q90_c = float(np.max(s_cal_c))

            for ratio in shift_ratios:
                delta = ratio * sigma_perp
                Z_te = Z_te_base + delta * e_shift[None, :]
                d_te, _ = _fast_topk_euclidean(Z_te, Z_ref_noisy, k_nn, use_gpu=False)
                s_te = np.mean(d_te, axis=1)
                fpr = float(np.mean(s_te > q90_n) * 100.0)
                rows.append({
                    "seed": seed,
                    "m_intrinsic": m_int,
                    "p_ambient": p_amb,
                    "sigma_perp": sigma_perp,
                    "shift_ratio": ratio,
                    "delta_donor": round(delta, 4),
                    "N_ref": n_ref,
                    "q90_noisy": float(q90_n),
                    "q90_noiseless": float(q90_c),
                    "mean_test_score": float(np.mean(s_te)),
                    "fpr_pct": fpr,
                })

    df_sim = pd.DataFrame(rows)
    df_sim.to_csv(RESULTS_DIR / "manifold_shift_simulation.csv", index=False)
    print(f"[Check 2] Manifold-shift simulation done ({len(rows)} rows) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Check 3: Five-Way LODO Gain Decomposition + tau_D in {1.5, 1.8, 2.0, 2.5}
# ==============================================================================
def _decomp_fold_worker(args: tuple) -> tuple[list[dict], list[dict]]:
    cohort_name, novel_ct, test_d, X_tr, d_tr, y_tr, X_te, y_te, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"

    k_score = 15
    k_bw = 50
    alpha = 0.10
    is_nov = (y_te == novel_ct) if novel_ct is not None else np.zeros(y_te.size, dtype=bool)
    is_known = ~is_nov
    has_nov = bool(np.any(is_nov))
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

    # Full reference PCA
    emb_full = fac()
    Z_tr = np.asarray(emb_full.fit_transform(X_tr, d_tr), dtype=np.float64)
    Z_te = np.asarray(emb_full.transform(X_te), dtype=np.float64)
    det_full = make_detector("euclidean_knn", k=k_score).fit(Z_tr, y_tr)
    sc_te = det_full.score(Z_te, exclude_self=False)

    # 1. Cell_LOO
    cell_cal = CellLevelCalibrator("euclidean_knn", k=k_score, alpha=alpha).fit(Z_tr, y_tr, d_tr)
    q_cell_loo = float(cell_cal.threshold_)

    # 2. Split_Cell_Conformal (80/20 cell-level inductive conformal, Lopez-De-Castro et al. 2025 style, 3 seeds)
    sp_fprs, sp_recs, sp_qs = [], [], []
    n_tr = X_tr.shape[0]
    for s_off in range(3):
        rng = np.random.default_rng(seed + s_off * 17)
        perm = rng.permutation(n_tr)
        n_cal = max(1, int(round(0.20 * n_tr)))
        idx_cal = perm[:n_cal]
        idx_fit = perm[n_cal:]
        emb_sp = fac()
        Z_sp_fit = np.asarray(emb_sp.fit_transform(X_tr[idx_fit], d_tr[idx_fit]), dtype=np.float64)
        Z_sp_cal = np.asarray(emb_sp.transform(X_tr[idx_cal]), dtype=np.float64)
        Z_sp_te = np.asarray(emb_sp.transform(X_te), dtype=np.float64)
        det_sp = make_detector("euclidean_knn", k=k_score).fit(Z_sp_fit, y_tr[idx_fit])
        s_sp_cal = det_sp.score(Z_sp_cal, exclude_self=False)
        q_sp = conformal_upper_quantile(s_sp_cal, alpha)
        if not np.isfinite(q_sp):
            q_sp = float(np.max(s_sp_cal))
        s_sp_te = det_sp.score(Z_sp_te, exclude_self=False)
        fl_sp = s_sp_te > q_sp
        sp_qs.append(q_sp)
        sp_fprs.append(float(np.mean(fl_sp[is_known]) * 100.0))
        sp_recs.append(float(np.mean(fl_sp[is_nov]) * 100.0) if has_nov else float("nan"))

    # 3. Frozen_PCA_LODO (cross-donor holdout on Z_tr WITHOUT inner PCA refit)
    frz_cal = LODODonorCalibrator("euclidean_knn", k=k_score, alpha=alpha, donor_equal_weight=True).fit(Z_tr, d_tr, y_tr)
    q_frz_lodo = float(frz_cal.threshold_)

    # 4 & 5. Nested refit-PCA cross-donor scores -> both CellWeighted (1/N) and EqualDonor (1/(D*n_d))
    uniq_d = sorted(np.unique(d_tr).tolist())
    n_d_ref = len(uniq_d)
    s_lodo = np.empty(n_tr, dtype=np.float64)
    w_eq = np.empty(n_tr, dtype=np.float64)
    w_cell = np.full(n_tr, 1.0 / n_tr, dtype=np.float64)
    for d_id in uniq_d:
        m_val = d_tr == d_id
        m_in = ~m_val
        emb_in = fac()
        Z_in_tr = np.asarray(emb_in.fit_transform(X_tr[m_in], d_tr[m_in]), dtype=np.float64)
        Z_in_val = np.asarray(emb_in.transform(X_tr[m_val]), dtype=np.float64)
        det_in = make_detector("euclidean_knn", k=k_score).fit(Z_in_tr, y_tr[m_in])
        s_lodo[m_val] = det_in.score(Z_in_val, exclude_self=False)
        w_eq[m_val] = 1.0 / (n_d_ref * int(m_val.sum()))

    q_cw_lodo = weighted_upper_quantile(s_lodo, w_cell, 1.0 - alpha)
    q_eq_lodo = weighted_upper_quantile(s_lodo, w_eq, 1.0 - alpha)

    decomp_rows: list[dict] = []
    for mname, q_val, fpr_v, rec_v in [
        ("Cell_LOO", q_cell_loo, float(np.mean((sc_te > q_cell_loo)[is_known]) * 100.0), float(np.mean((sc_te > q_cell_loo)[is_nov]) * 100.0) if has_nov else float("nan")),
        ("Split_Cell_Conformal", float(np.mean(sp_qs)), float(np.mean(sp_fprs)), float(np.mean(sp_recs)) if has_nov else float("nan")),
        ("Frozen_PCA_LODO", q_frz_lodo, float(np.mean((sc_te > q_frz_lodo)[is_known]) * 100.0), float(np.mean((sc_te > q_frz_lodo)[is_nov]) * 100.0) if has_nov else float("nan")),
        ("CellWeighted_Nested_LODO", q_cw_lodo, float(np.mean((sc_te > q_cw_lodo)[is_known]) * 100.0), float(np.mean((sc_te > q_cw_lodo)[is_nov]) * 100.0) if has_nov else float("nan")),
        ("EqualDonor_Nested_LODO", q_eq_lodo, float(np.mean((sc_te > q_eq_lodo)[is_known]) * 100.0), float(np.mean((sc_te > q_eq_lodo)[is_nov]) * 100.0) if has_nov else float("nan")),
    ]:
        decomp_rows.append({
            "cohort": cohort_name,
            "novel_ct": novel_ct or "None",
            "test_donor": test_d,
            "n_ref_donors": n_d_ref,
            "method": mname,
            "threshold": q_val,
            "fpr_pct": fpr_v,
            "novel_rec_pct": rec_v,
        })

    # tau_D sensitivity sweep {1.5, 1.8, 2.0, 2.5} using EqualDonor_Nested_LODO flags
    sup = compute_donor_support(Z_tr, d_tr, Z_te, k_bw=k_bw, deff_threshold=2.0)
    d_eff = sup["d_eff"]
    fl_lodo = sc_te > q_eq_lodo
    tau_rows: list[dict] = []
    for tau in (1.5, 1.8, 2.0, 2.5):
        is_sup = d_eff >= tau
        sup_k = is_known & is_sup
        sup_n = is_nov & is_sup
        tau_rows.append({
            "cohort": cohort_name,
            "novel_ct": novel_ct or "None",
            "test_donor": test_d,
            "tau_d": tau,
            "unsupported_known_pct": float(np.mean(~is_sup[is_known]) * 100.0),
            "lodo_fpr_pct": float(np.mean(fl_lodo[is_known]) * 100.0),
            "sup_fpr_pct": float(np.mean(fl_lodo[sup_k]) * 100.0) if np.any(sup_k) else float("nan"),
            "q2_rec_all_pct": float(np.mean((fl_lodo & is_sup)[is_nov]) * 100.0) if has_nov else float("nan"),
            "q2_rec_sup_pct": float(np.mean(fl_lodo[sup_n]) * 100.0) if (has_nov and np.any(sup_n)) else float("nan"),
            "q2_q4_rec_pct": float(np.mean(fl_lodo[is_nov]) * 100.0) if has_nov else float("nan"),
            "q4_review_nov_pct": float(np.mean((fl_lodo & (~is_sup))[is_nov]) * 100.0) if has_nov else float("nan"),
        })

    return decomp_rows, tau_rows


def run_lodo_decomposition_and_tau(cohorts: list[tuple[MultiDonorCohort, str | None]]) -> None:
    t0 = time.perf_counter()
    jobs = []
    for idx_c, (coh, nct) in enumerate(cohorts):
        for idx_f, (td, tr_m, te_m) in enumerate(iter_lodo_folds(coh, novel_cell_type=nct)):
            jobs.append((
                coh.name, nct, td,
                coh.X_log[tr_m], coh.donors[tr_m], coh.cell_types[tr_m],
                coh.X_log[te_m], coh.cell_types[te_m],
                5000 + idx_c * 100 + idx_f,
            ))
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    d_rows, t_rows = [], []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for dr, tr in pool.map(_decomp_fold_worker, jobs):
            d_rows.extend(dr)
            t_rows.extend(tr)
    pd.DataFrame(d_rows).to_csv(RESULTS_DIR / "lodo_gain_decomposition.csv", index=False)
    pd.DataFrame(t_rows).to_csv(RESULTS_DIR / "tau_d_sensitivity.csv", index=False)
    print(f"[Check 3] LODO decomposition + tau_D sweep done ({len(jobs)} folds) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Check 4: Full 34-Donor Per-Donor FPR Deployment Dispersion Summary
# ==============================================================================
def run_per_donor_fpr_summary() -> None:
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    c10 = df_cal[df_cal["alpha_pct"] == 10].copy()

    def _agg_block(sub: pd.DataFrame, label: str) -> list[dict]:
        out = []
        for metric_name, col in [
            ("Cell_LOO", "cell_fpr_pct"),
            ("Nested_LODO", "lodo_fpr_pct"),
            ("Sup_FPR", "two_axis_fpr_sup_pct"),
        ]:
            vals = sub[col].dropna().to_numpy(dtype=float)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            out.append({
                "stratum": label,
                "metric": metric_name,
                "n_donors": int(vals.size),
                "mean_pct": float(np.mean(vals)),
                "median_pct": float(med),
                "q25_pct": float(q25),
                "q75_pct": float(q75),
                "iqr_pct": float(q75 - q25),
                "min_pct": float(np.min(vals)),
                "max_pct": float(np.max(vals)),
                "n_gt10": int(np.sum(vals > 10.0)),
                "pct_gt10": float(np.mean(vals > 10.0) * 100.0),
                "n_gt15": int(np.sum(vals > 15.0)),
            })
        return out

    rows: list[dict] = []
    for cname in [
        "Baron_Pancreas",
        "HCA_Heart_Nuclei",
        "Lee2020_Healthy_PBMC",
        "Lee2020_Mild_PBMC",
        "Kang_PBMC",
    ]:
        rows.extend(_agg_block(c10[c10["cohort"] == cname], cname))
    sep = c10[c10["cohort"] != "Kang_PBMC"]
    rows.extend(_agg_block(sep, "Pooled_26_Separate"))
    rows.extend(_agg_block(c10, "Pooled_34_All"))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "per_donor_fpr_summary.csv", index=False)
    print(f"[Check 4] Per-donor FPR dispersion summary saved ({len(rows)} rows)")


# ==============================================================================
# Check 5: Patient-Aggregated Severe COVID-19 Biological & QC Validation
# ==============================================================================
def run_covid_biological_validation(coh_h: MultiDonorCohort, coh_s: MultiDonorCohort) -> None:
    t0 = time.perf_counter()
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
    lodo = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit_from_expression(
        coh_h.X_log, coh_h.donors, coh_h.cell_types, fac
    )
    Z_s, sc_s, fl_s = lodo.score_and_flag_expression(coh_s.X_log)
    sup_s = compute_donor_support(lodo.Z_ref_, coh_h.donors, Z_s, k_bw=50, deff_threshold=2.0)
    is_sup = sup_s["d_eff"] >= 2.0

    quad = np.where(
        is_sup,
        np.where(fl_s, "Q2_Supported_Novel", "Q1_Supported_Known"),
        np.where(fl_s, "Q4_Unsupported_Anom", "Q3_Unsupported_Known"),
    )

    isg_genes = [
        "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "MX2",
        "OAS1", "OAS2", "IFITM3", "IRF7", "IFI44L", "IFI27", "SIGLEC1",
    ]
    infl_genes = ["S100A8", "S100A9", "S100A12", "IL1B", "CXCL8"]

    gene_to_idx = {g: i for i, g in enumerate(coh_s.genes)}
    isg_idx = [gene_to_idx[g] for g in isg_genes if g in gene_to_idx]
    infl_idx = [gene_to_idx[g] for g in infl_genes if g in gene_to_idx]

    def _module_mean(X_log, idxs: list[int]) -> np.ndarray:
        return np.asarray(X_log[:, idxs].mean(axis=1)).ravel()

    def _gene_vec(X_log, g: str) -> np.ndarray:
        return np.asarray(X_log[:, gene_to_idx[g]].toarray()).ravel()

    # Healthy donor baselines (4 healthy donors)
    h_isg = _module_mean(coh_h.X_log, isg_idx)
    h_infl = _module_mean(coh_h.X_log, infl_idx)

    # Severe patient cell-level module scores & QC metrics
    s_isg = _module_mean(coh_s.X_log, isg_idx)
    s_infl = _module_mean(coh_s.X_log, infl_idx)
    s_ncounts = coh_s.meta["n_counts"].to_numpy(dtype=float)
    s_ngenes = coh_s.meta["n_genes"].to_numpy(dtype=float)
    s_mt = coh_s.meta["mt_frac"].to_numpy(dtype=float) * 100.0

    # Transparent canonical marker-gated major PBMC lineage strata
    cd14 = _gene_vec(coh_s.X_log, "CD14")
    lyz = _gene_vec(coh_s.X_log, "LYZ")
    cd3d = _gene_vec(coh_s.X_log, "CD3D")
    ms4a1 = _gene_vec(coh_s.X_log, "MS4A1")
    nkg7 = _gene_vec(coh_s.X_log, "NKG7")

    is_mye = (cd14 > 0.0) | (lyz > 2.0)
    is_b = (~is_mye) & (ms4a1 > 0.0)
    is_t = (~is_mye) & (~is_b) & (cd3d > 0.0)
    is_nk = (~is_mye) & (~is_b) & (~is_t) & (nkg7 > 1.0)
    lineage = np.where(is_mye, "Myeloid", np.where(is_t, "T_cell", np.where(is_nk, "NK_cell", np.where(is_b, "B_cell", "Other"))))

    # Healthy donor lineage gating using the identical mutually exclusive marker priority
    h_cd14 = _gene_vec(coh_h.X_log, "CD14")
    h_lyz = _gene_vec(coh_h.X_log, "LYZ")
    h_cd3d = _gene_vec(coh_h.X_log, "CD3D")
    h_ms4a1 = _gene_vec(coh_h.X_log, "MS4A1")
    h_nkg7 = _gene_vec(coh_h.X_log, "NKG7")
    h_is_mye = (h_cd14 > 0.0) | (h_lyz > 2.0)
    h_is_b = (~h_is_mye) & (h_ms4a1 > 0.0)
    h_is_t = (~h_is_mye) & (~h_is_b) & (h_cd3d > 0.0)
    h_is_nk = (~h_is_mye) & (~h_is_b) & (~h_is_t) & (h_nkg7 > 1.0)
    h_lineage = np.where(h_is_mye, "Myeloid", np.where(h_is_t, "T_cell", np.where(h_is_nk, "NK_cell", np.where(h_is_b, "B_cell", "Other"))))

    rows: list[dict] = []
    # Record 4 Healthy reference donors (All_PBMC plus lineage-matched baselines)
    for hd in sorted(np.unique(coh_h.donors).tolist()):
        m = coh_h.donors == hd
        h_strata = [("All_PBMC", m)] + [(lin, m & (h_lineage == lin)) for lin in ("Myeloid", "T_cell", "NK_cell", "B_cell")]
        for strat, mh in h_strata:
            if int(mh.sum()) == 0:
                continue
            rows.append({
                "cohort": "Lee2020_Healthy_Ref",
                "patient": hd,
                "stratum": strat,
                "group": "Healthy_Reference",
                "n_cells": int(mh.sum()),
                "isg_mean": float(np.mean(h_isg[mh])),
                "infl_mean": float(np.mean(h_infl[mh])),
                "n_counts_med": float(np.median(coh_h.meta["n_counts"].to_numpy(dtype=float)[mh])),
                "n_genes_med": float(np.median(coh_h.meta["n_genes"].to_numpy(dtype=float)[mh])),
                "mt_frac_pct_mean": float(np.mean(coh_h.meta["mt_frac"].to_numpy(dtype=float)[mh]) * 100.0),
            })

    # Record 4 Severe COVID-19 patients strictly aggregated per patient
    for sd in sorted(np.unique(coh_s.donors).tolist()):
        ms = coh_s.donors == sd
        # 1. Overall flagged vs unflagged + individual quadrants Q1-Q4
        group_masks = [
            ("All_PBMC", "Flagged_Q2_Q4", ms & fl_s),
            ("All_PBMC", "Unflagged_Q1_Q3", ms & (~fl_s)),
            ("All_PBMC", "Q2_Supported_Novel", ms & (quad == "Q2_Supported_Novel")),
            ("All_PBMC", "Q1_Supported_Known", ms & (quad == "Q1_Supported_Known")),
            ("All_PBMC", "Q4_Unsupported_Anom", ms & (quad == "Q4_Unsupported_Anom")),
            ("All_PBMC", "Q3_Unsupported_Known", ms & (quad == "Q3_Unsupported_Known")),
        ]
        # 2. Within canonical marker-gated lineages (Myeloid, T_cell, NK_cell, B_cell)
        for lin in ("Myeloid", "T_cell", "NK_cell", "B_cell"):
            ml = ms & (lineage == lin)
            group_masks.append((lin, "Flagged_Q2_Q4", ml & fl_s))
            group_masks.append((lin, "Unflagged_Q1_Q3", ml & (~fl_s)))

        for strat, grp, mask in group_masks:
            n_c = int(mask.sum())
            if n_c == 0:
                continue
            rows.append({
                "cohort": "Lee2020_Severe_COVID19",
                "patient": sd,
                "stratum": strat,
                "group": grp,
                "n_cells": n_c,
                "isg_mean": float(np.mean(s_isg[mask])),
                "infl_mean": float(np.mean(s_infl[mask])),
                "n_counts_med": float(np.median(s_ncounts[mask])),
                "n_genes_med": float(np.median(s_ngenes[mask])),
                "mt_frac_pct_mean": float(np.mean(s_mt[mask])),
            })

    df_cov = pd.DataFrame(rows)
    df_cov.to_csv(RESULTS_DIR / "covid_biological_validation.csv", index=False)
    print(f"[Check 5] Severe COVID-19 patient-level bio/QC check done ({len(rows)} rows) in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--check1-only", action="store_true")
    parser.add_argument("--check5-only", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.check5_only:
        lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000)
        lee_s = load_lee2020_pbmc(condition="COVID-19", severity_contains="severe", min_cells_per_donor=1000)
        run_covid_biological_validation(lee_h, lee_s)
        print(f"\n[DONE] Suite 6 Check 5 finished in {time.perf_counter() - t_all:.1f}s")
        return
    print("=== Loading cleanly stratified cohorts ===", flush=True)
    baron = load_baron_pancreas()
    hca_nuc = load_hca_heart(nuclei_only=True)
    hca_full = load_hca_heart(nuclei_only=False)
    lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000)
    lee_m = load_lee2020_pbmc(condition="COVID-19", severity_contains="mild", min_cells_per_donor=1000)
    kang = load_kang_pbmc(control_only=True)

    # Full-atlas outer LODO (novel_cell_type=None) matches Suite 2 monopoly audit identically
    run_lisi_parity([
        (baron, None),
        (hca_nuc, None),
        (hca_full, None),
        (lee_h, None),
        (lee_m, None),
        (kang, None),
    ])
    if args.check1_only:
        print(f"\n[DONE] Suite 6 Check 1 finished in {time.perf_counter() - t_all:.1f}s")
        return

    lee_s = load_lee2020_pbmc(condition="COVID-19", severity_contains="severe", min_cells_per_donor=1000)
    run_manifold_shift_simulation()
    run_lodo_decomposition_and_tau([
        (baron, "ductal"),
        (hca_nuc, "Atrial_Cardiomyocyte"),
        (lee_h, None),
        (lee_m, None),
        (kang, "B"),
    ])
    run_per_donor_fpr_summary()
    run_covid_biological_validation(lee_h, lee_s)
    print(f"\n[DONE] Suite 6 targeted verification finished in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
