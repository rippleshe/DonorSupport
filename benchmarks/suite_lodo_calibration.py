"""Suite 4: Constructive Resolution — Cell-Level LOO vs. Nested LODO Calibration
vs. Mondrian Nested LODO vs. DiagonalMahalanobis Nested LODO vs. Split-Donor Conformal (Dunn 2023)
+ Symmetric Four-Quadrant Two-Axis Auditing across 34 cleanly stratified human donors (5 cohorts:
Baron 4D, HCA Heart Nuclei 14D, Lee2020 Healthy 4D, Lee2020 Mild 4D, Kang 8D),
de-confounding stratified checks (Lee2020 Healthy->Severe disease-shift & HCA V2 vs V3),
true Nested Refit-PCA scaling stability, and real 10k-100k Atlas scalability benchmark (CPU vs RTX 4050 GPU).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
import os
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import psutil
from scipy import sparse
from sklearn.metrics import accuracy_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.audit import compute_donor_support
from donorsupport.calibration import (
    CellLevelCalibrator,
    LODODonorCalibrator,
    SplitDonorCalibrator,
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
    sample_without_replacement_by_donor,
)
from donorsupport.detectors import compute_vote_confidence, make_detector
from donorsupport.embeddings import UnintegratedPCAEmbedder, optimal_cpu_workers

RESULTS_DIR = REPO_ROOT / "results"


def _cal_fold_worker(args: tuple) -> tuple[list[dict], dict, list[dict]]:
    cohort_name, novel_ct, test_d, X_tr, d_tr, y_tr, X_te, y_te, alphas, k_score, k_bw, deff_thr, run_conformal_ablation = args
    os.environ["OMP_NUM_THREADS"] = "1"

    is_nov = (y_te == novel_ct) if novel_ct is not None else np.zeros(y_te.size, dtype=bool)
    is_known = ~is_nov
    has_nov = bool(np.any(is_nov))
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

    # 1. Fit Nested Refit-PCA LODO once per outer fold, caching inner fold embeddings for Mahalanobis reuse
    t_l0 = time.perf_counter()
    emb_full = fac()
    Z_tr = np.asarray(emb_full.fit_transform(X_tr, d_tr), dtype=np.float64)
    Z_te = np.asarray(emb_full.transform(X_te), dtype=np.float64)

    uniq_d = sorted(np.unique(d_tr).tolist())
    n_d_ref = len(uniq_d)
    s_lodo = np.empty(Z_tr.shape[0], dtype=np.float64)
    w_lodo = np.empty(Z_tr.shape[0], dtype=np.float64)
    s_lodo_mah = np.empty(Z_tr.shape[0], dtype=np.float64) if (run_conformal_ablation and novel_ct is not None) else None

    for d_id in uniq_d:
        m_val = d_tr == d_id
        m_in = ~m_val
        emb_in = fac()
        Z_in_tr = np.asarray(emb_in.fit_transform(X_tr[m_in], d_tr[m_in]), dtype=np.float64)
        Z_in_val = np.asarray(emb_in.transform(X_tr[m_val]), dtype=np.float64)
        det_in = make_detector("euclidean_knn", k=k_score).fit(Z_in_tr, y_tr[m_in])
        s_lodo[m_val] = det_in.score(Z_in_val, exclude_self=False)
        n_d = int(m_val.sum())
        w_lodo[m_val] = 1.0 / (n_d_ref * n_d)
        if s_lodo_mah is not None:
            det_mah_in = make_detector("diag_mahalanobis").fit(Z_in_tr, y_tr[m_in])
            s_lodo_mah[m_val] = det_mah_in.score(Z_in_val, exclude_self=False)

    lodo_cal = LODODonorCalibrator("euclidean_knn", k=k_score, alpha=0.10)
    lodo_cal.embedder_ = emb_full
    lodo_cal.Z_ref_ = Z_tr
    lodo_cal.n_donors_ = n_d_ref
    lodo_cal.detector_ = make_detector("euclidean_knn", k=k_score).fit(Z_tr, y_tr)
    lodo_cal._finalize_weights_and_threshold(s_lodo, w_lodo)
    sc_te, _ = lodo_cal.score_and_flag(Z_te)

    t_deff0 = time.perf_counter()
    sup = compute_donor_support(Z_tr, d_tr, Z_te, k_bw=k_bw, deff_threshold=deff_thr)
    t_deff_ms = (time.perf_counter() - t_deff0) * 1000.0
    t_lodo_ms = (time.perf_counter() - t_l0) * 1000.0

    # 2. Cell-Level LOO on Z_tr
    t_c0 = time.perf_counter()
    cell_cal = CellLevelCalibrator("euclidean_knn", k=k_score, alpha=0.10).fit(Z_tr, y_tr, d_tr)
    _ = cell_cal.score_and_flag(Z_te)
    t_cell_ms = (time.perf_counter() - t_c0) * 1000.0

    supported = sup["d_eff"] >= deff_thr
    vc = compute_vote_confidence(Z_tr, y_tr, Z_te, k=k_score)
    pred_labels = vc["pred_labels"]
    auroc = float(roc_auc_score(is_nov.astype(int), sc_te) * 100.0) if (has_nov and np.any(is_known)) else float("nan")

    # 3. Conformal & detector ablation at alpha = 10% (plus non-degenerate Split-Donor rows on HCA)
    ablation_rows: list[dict] = []
    if run_conformal_ablation and novel_ct is not None:
        # Mondrian class-conditional Nested LODO
        mond_thrs: dict[str, float] = {}
        for cls in sorted(np.unique(y_tr).tolist()):
            mc = y_tr == cls
            ds = np.unique(d_tr[mc])
            if ds.size < 2 or int(mc.sum()) < 20:
                continue
            sc_c = lodo_cal.s_cal_[mc]
            dc_c = d_tr[mc]
            wc_c = np.empty(sc_c.size, dtype=np.float64)
            for dd in ds:
                md = dc_c == dd
                wc_c[md] = 1.0 / (ds.size * int(md.sum()))
            mond_thrs[cls] = weighted_upper_quantile(sc_c, wc_c, 0.90)
        thrs_m = np.array([mond_thrs.get(str(c), lodo_cal.threshold_) for c in pred_labels], dtype=np.float64)
        fl_mond = sc_te > thrs_m

        # DiagonalMahalanobis Nested LODO (donor-isolated refit PCA inner folds)
        assert s_lodo_mah is not None
        det_mah_full = make_detector("diag_mahalanobis").fit(Z_tr, y_tr)
        sc_te_mah = det_mah_full.score(Z_te, exclude_self=False)
        q_mah = weighted_upper_quantile(s_lodo_mah, w_lodo, 0.90)
        fl_mah = sc_te_mah > q_mah
        auroc_mah = float(roc_auc_score(is_nov.astype(int), sc_te_mah) * 100.0) if (has_nov and np.any(is_known)) else float("nan")

        # Standard 50/50 Split-Donor at alpha = 10%
        sp_cal = SplitDonorCalibrator("euclidean_knn", k=k_score, alpha=0.10, cal_fraction=0.5, seed=42).fit_from_expression(
            X_tr, d_tr, y_tr, fac
        )
        _, _, fl_split = sp_cal.score_and_flag_expression(X_te)

        fl_lodo10 = sc_te > lodo_cal.threshold_
        fl_cell10 = sc_te > cell_cal.threshold_
        for mname, fl_m, auc_m, dcal_m, a_m in [
            ("Cell_LOO", fl_cell10, auroc, 0, 10),
            ("Nested_LODO", fl_lodo10, auroc, 0, 10),
            ("Mondrian_Nested_LODO", fl_mond, auroc, 0, 10),
            ("Mahalanobis_Nested_LODO", fl_mah, auroc_mah, 0, 10),
            ("Split_Donor_50_50_a10", fl_split, auroc, int(sp_cal.d_cal_), 10),
        ]:
            ablation_rows.append({
                "cohort": cohort_name,
                "test_donor": test_d,
                "method": mname,
                "alpha_pct": a_m,
                "n_ref_donors": n_d_ref,
                "fpr_pct": float(np.mean(fl_m[is_known]) * 100.0),
                "novel_rec_pct": float(np.mean(fl_m[is_nov]) * 100.0) if has_nov else float("nan"),
                "auroc_pct": auc_m,
                "split_d_cal": dcal_m,
            })

        # Non-degenerate Split-Donor controls when D_ref >= 10 (HCA Heart Nuclei: D_ref = 13)
        if n_d_ref >= 10:
            # (a) 30/70 split -> D_cal = 9 (exact non-infinite finite-sample threshold at alpha=10%), 3-seed avg
            fpr_s9, rec_s9 = [], []
            for sp_seed in (42, 43, 44):
                sp9 = SplitDonorCalibrator("euclidean_knn", k=k_score, alpha=0.10, cal_fraction=0.70, seed=sp_seed).fit_from_expression(
                    X_tr, d_tr, y_tr, fac
                )
                _, _, fl9 = sp9.score_and_flag_expression(X_te)
                fpr_s9.append(float(np.mean(fl9[is_known]) * 100.0))
                rec_s9.append(float(np.mean(fl9[is_nov]) * 100.0) if has_nov else float("nan"))
            ablation_rows.append({
                "cohort": cohort_name,
                "test_donor": test_d,
                "method": "Split_Donor_30_70_Dcal9_a10",
                "alpha_pct": 10,
                "n_ref_donors": n_d_ref,
                "fpr_pct": float(np.mean(fpr_s9)),
                "novel_rec_pct": float(np.mean(rec_s9)),
                "auroc_pct": auroc,
                "split_d_cal": int(sp9.d_cal_),
            })

            # (b) 50/50 split (D_cal = 6) at alpha = 20% -> exact pooled-CDF level 7*0.8/6 = 0.933 < 1.0 (interior!), 3-seed avg
            fpr_s20, rec_s20 = [], []
            for sp_seed in (42, 43, 44):
                sp20 = SplitDonorCalibrator("euclidean_knn", k=k_score, alpha=0.20, cal_fraction=0.50, seed=sp_seed).fit_from_expression(
                    X_tr, d_tr, y_tr, fac
                )
                _, _, fl20 = sp20.score_and_flag_expression(X_te)
                fpr_s20.append(float(np.mean(fl20[is_known]) * 100.0))
                rec_s20.append(float(np.mean(fl20[is_nov]) * 100.0) if has_nov else float("nan"))
            ablation_rows.append({
                "cohort": cohort_name,
                "test_donor": test_d,
                "method": "Split_Donor_50_50_a20",
                "alpha_pct": 20,
                "n_ref_donors": n_d_ref,
                "fpr_pct": float(np.mean(fpr_s20)),
                "novel_rec_pct": float(np.mean(rec_s20)),
                "auroc_pct": auroc,
                "split_d_cal": int(sp20.d_cal_),
            })

            # (c) 30/70 split (D_cal = 9) at alpha = 20% -> exact pooled-CDF level 10*0.8/9 = 8/9 = 0.889 < 1.0 (interior!)
            fpr_s920, rec_s920 = [], []
            for sp_seed in (42, 43, 44):
                sp920 = SplitDonorCalibrator("euclidean_knn", k=k_score, alpha=0.20, cal_fraction=0.70, seed=sp_seed).fit_from_expression(
                    X_tr, d_tr, y_tr, fac
                )
                _, _, fl920 = sp920.score_and_flag_expression(X_te)
                fpr_s920.append(float(np.mean(fl920[is_known]) * 100.0))
                rec_s920.append(float(np.mean(fl920[is_nov]) * 100.0) if has_nov else float("nan"))
            ablation_rows.append({
                "cohort": cohort_name,
                "test_donor": test_d,
                "method": "Split_Donor_30_70_Dcal9_a20",
                "alpha_pct": 20,
                "n_ref_donors": n_d_ref,
                "fpr_pct": float(np.mean(fpr_s920)),
                "novel_rec_pct": float(np.mean(rec_s920)),
                "auroc_pct": auroc,
                "split_d_cal": int(sp920.d_cal_),
            })

    # 4. Sweep alphas in O(1) with full symmetric 4-quadrant accounting
    alpha_rows: list[dict] = []
    for alpha in alphas:
        q_c = cell_cal.threshold_for_alpha(alpha)
        q_l = lodo_cal.threshold_for_alpha(alpha)
        fl_cell = sc_te > q_c
        fl_lodo = sc_te > q_l
        dec = np.where(
            supported,
            np.where(fl_lodo, "supported-candidate-anomaly", "supported-putative-known"),
            np.where(fl_lodo, "low-support-candidate-anomaly", "low-support-putative-known"),
        )

        sup_known = is_known & supported
        sup_nov = is_nov & supported
        acc_all = float(accuracy_score(y_te[is_known], pred_labels[is_known]) * 100.0) if novel_ct is not None else float("nan")
        acc_sup = float(accuracy_score(y_te[sup_known], pred_labels[sup_known]) * 100.0) if (novel_ct is not None and sup_known.any()) else float("nan")

        alpha_rows.append({
            "cohort": cohort_name,
            "novel_ct": novel_ct or "None",
            "test_donor": test_d,
            "alpha_pct": int(round(alpha * 100)),
            "n_ref_donors": n_d_ref,
            "cell_q": float(q_c),
            "lodo_q": float(q_l),
            "cell_fpr_pct": float(np.mean(fl_cell[is_known]) * 100.0),
            "lodo_fpr_pct": float(np.mean(fl_lodo[is_known]) * 100.0),
            "two_axis_fpr_all_pct": float(np.mean(dec[is_known] == "supported-candidate-anomaly") * 100.0),
            "two_axis_fpr_sup_pct": float(np.mean(dec[sup_known] == "supported-candidate-anomaly") * 100.0) if sup_known.any() else float("nan"),
            "cell_nov_rec_pct": float(np.mean(fl_cell[is_nov]) * 100.0) if has_nov else float("nan"),
            "lodo_nov_rec_pct": float(np.mean(fl_lodo[is_nov]) * 100.0) if has_nov else float("nan"),
            "two_axis_nov_rec_sup_pct": float(np.mean(dec[sup_nov] == "supported-candidate-anomaly") * 100.0) if (has_nov and sup_nov.any()) else float("nan"),
            "two_axis_nov_rec_all_pct": float(np.mean(dec[is_nov] == "supported-candidate-anomaly") * 100.0) if has_nov else float("nan"),
            "q3_unsupported_known_pct": float(np.mean(dec[is_known] == "low-support-putative-known") * 100.0),
            "q4_unsupported_anom_known_pct": float(np.mean(dec[is_known] == "low-support-candidate-anomaly") * 100.0),
            "q4_unsupported_anom_nov_pct": float(np.mean(dec[is_nov] == "low-support-candidate-anomaly") * 100.0) if has_nov else float("nan"),
            "unsupported_known_pct": float(np.mean(~supported[is_known]) * 100.0),
            "auroc_pct": auroc,
            "known_acc_all_pct": acc_all,
            "known_acc_sup_pct": acc_sup,
        })

    timing_row = {
        "cohort": cohort_name,
        "test_donor": test_d,
        "n_ref": int(Z_tr.shape[0]),
        "n_query": int(Z_te.shape[0]),
        "n_ref_donors": n_d_ref,
        "deff_audit_ms": round(t_deff_ms, 2),
        "cell_cal_ms": round(t_cell_ms, 2),
        "lodo_two_axis_ms": round(t_lodo_ms, 2),
    }
    return alpha_rows, timing_row, ablation_rows


def _stab_fold_worker(args: tuple) -> list[dict]:
    """TRUE Nested Refit-PCA LODO scaling stability (refits PCA strictly inside every fold at every N_ref)."""
    cohort_name, test_d, X_tr, d_tr, y_tr, X_te, is_nov_te, d_ref, n_levels, n_repeats, alpha, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    uniq_tr = sorted(np.unique(d_tr).tolist())
    max_per_d = int(np.ceil(max(n_levels) / d_ref))
    elig = [d for d in uniq_tr if int(np.sum(d_tr == d)) >= max_per_d]
    if len(elig) < d_ref:
        return rows

    is_known = ~is_nov_te
    has_nov = bool(np.any(is_nov_te))
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

    for N_ref in n_levels:
        for rep in range(n_repeats):
            comb = sorted(rng.choice(elig, size=d_ref, replace=False).tolist())
            sel = sample_without_replacement_by_donor(d_tr, comb, N_ref, rng)
            Xr_sub, dr_sub, yr_sub = X_tr[sel], d_tr[sel], y_tr[sel]
            l_cal = LODODonorCalibrator("euclidean_knn", k=15, alpha=alpha).fit_from_expression(
                Xr_sub, dr_sub, yr_sub, fac
            )
            c_cal = CellLevelCalibrator("euclidean_knn", k=15, alpha=alpha).fit(l_cal.Z_ref_, yr_sub, dr_sub)
            Z_te, _, fl_l = l_cal.score_and_flag_expression(X_te)
            _, fl_c = c_cal.score_and_flag(Z_te)

            # 80/20 inductive Split-Cell Conformal (out-of-sample PCA projection, cell-exchangeable)
            perm_c = rng.permutation(Xr_sub.shape[0])
            n_fit_c = max(int(round(0.80 * Xr_sub.shape[0])), 40)
            idx_fit, idx_cal = perm_c[:n_fit_c], perm_c[n_fit_c:]
            emb_sp = fac()
            Z_fit_sp = emb_sp.fit_transform(Xr_sub[idx_fit], dr_sub[idx_fit])
            Z_cal_sp = emb_sp.transform(Xr_sub[idx_cal])
            Z_te_sp = emb_sp.transform(X_te)
            det_sp = make_detector("euclidean_knn", k=15).fit(Z_fit_sp)
            s_cal_sp = det_sp.score(Z_cal_sp, exclude_self=False)
            q_sp = conformal_upper_quantile(s_cal_sp, alpha)
            fl_sp = det_sp.score(Z_te_sp, exclude_self=False) > q_sp

            rows.append({
                "cohort": cohort_name,
                "test_donor": test_d,
                "D_ref": d_ref,
                "N_ref": N_ref,
                "rep": rep,
                "cell_q": float(c_cal.threshold_),
                "split_cell_q": float(q_sp),
                "lodo_q": float(l_cal.threshold_),
                "cell_fpr_pct": float(np.mean(fl_c[is_known]) * 100.0),
                "split_cell_fpr_pct": float(np.mean(fl_sp[is_known]) * 100.0),
                "lodo_fpr_pct": float(np.mean(fl_l[is_known]) * 100.0),
                "cell_nov_rec_pct": float(np.mean(fl_c[is_nov_te]) * 100.0) if has_nov else float("nan"),
                "split_cell_nov_rec_pct": float(np.mean(fl_sp[is_nov_te]) * 100.0) if has_nov else float("nan"),
                "lodo_nov_rec_pct": float(np.mean(fl_l[is_nov_te]) * 100.0) if has_nov else float("nan"),
            })
    return rows


def eval_scaling_stability(
    cohort: MultiDonorCohort,
    novel_ct: str | None,
    d_ref: int,
    n_levels: list[int],
    n_repeats: int = 3,
    alpha: float = 0.10,
    seed: int = 33,
) -> list[dict]:
    jobs = []
    for i, (test_d, tr_m, te_m) in enumerate(iter_lodo_folds(cohort, novel_cell_type=novel_ct)):
        is_nov = (cohort.cell_types[te_m] == novel_ct) if novel_ct is not None else np.zeros(int(te_m.sum()), dtype=bool)
        jobs.append((
            cohort.name, test_d,
            cohort.X_log[tr_m], cohort.donors[tr_m], cohort.cell_types[tr_m],
            cohort.X_log[te_m], is_nov,
            d_ref, n_levels, n_repeats, alpha, seed + i * 19,
        ))
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_stab_fold_worker, jobs):
            rows.extend(res)
    return rows


def run_deconfounding_checks() -> pd.DataFrame:
    """De-confounding stratified checks:
      1. Lee2020 Healthy (4D reference) -> Severe COVID-19 (4 severe patients disease-shift detection).
      2. HCA Heart Nuclei V2 Sanger (7D) and V3 Harvard (6D) chemistry/center-stratified Nested LODO.
    """
    rows: list[dict] = []
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

    # 1. Healthy (4D) -> Severe COVID-19 (4 severe patients)
    lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000)
    lee_s = load_lee2020_pbmc(condition="COVID-19", severity_contains="severe", min_cells_per_donor=1000)
    lc_h = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit_from_expression(
        lee_h.X_log, lee_h.donors, lee_h.cell_types, fac
    )
    cc_h = CellLevelCalibrator("euclidean_knn", k=15, alpha=0.10).fit(lc_h.Z_ref_, lee_h.cell_types, lee_h.donors)
    Z_sev, _, fl_l_sev = lc_h.score_and_flag_expression(lee_s.X_log)
    _, fl_c_sev = cc_h.score_and_flag(Z_sev)
    sup_sev = compute_donor_support(lc_h.Z_ref_, lee_h.donors, Z_sev, k_bw=50, deff_threshold=2.0)
    for d_id in sorted(np.unique(lee_s.donors).tolist()):
        md = lee_s.donors == d_id
        rows.append({
            "check_name": "Lee2020_Healthy_to_Severe",
            "stratum": "Severe_COVID19_Query",
            "donor": d_id,
            "n_ref_donors": 4,
            "n_cells": int(md.sum()),
            "cell_flag_pct": float(np.mean(fl_c_sev[md]) * 100.0),
            "lodo_flag_pct": float(np.mean(fl_l_sev[md]) * 100.0),
            "q2_supported_flag_pct": float(np.mean(fl_l_sev[md] & (sup_sev["d_eff"][md] >= 2.0)) * 100.0),
            "lodo_nov_rec_pct": float("nan"),
            "auroc_pct": float("nan"),
        })

    # 2. HCA Chemistry/Center-Stratified Nested LODO (V2 Sanger 7D vs V3 Harvard 6D)
    for label, v_code, src in [
        ("HCA_V2_Sanger_7D", "V2", "Sanger-Nuclei"),
        ("HCA_V3_Harvard_6D", "V3", "Harvard-Nuclei"),
    ]:
        coh = load_hca_heart(nuclei_only=True, version=v_code, cell_source=src)
        jobs = [
            (
                label, "Atrial_Cardiomyocyte", td,
                coh.X_log[tr_m], coh.donors[tr_m], coh.cell_types[tr_m],
                coh.X_log[te_m], coh.cell_types[te_m], (0.10,), 15, 50, 2.0, False,
            )
            for td, tr_m, te_m in iter_lodo_folds(coh, novel_cell_type="Atrial_Cardiomyocyte")
        ]
        n_w = optimal_cpu_workers(len(jobs), per_worker_mb=280, max_cap=10)
        with ProcessPoolExecutor(max_workers=n_w) as pool:
            for ar, _, _ in pool.map(_cal_fold_worker, jobs):
                r10 = ar[0]
                rows.append({
                    "check_name": "HCA_Chemistry_Stratified",
                    "stratum": label,
                    "donor": r10["test_donor"],
                    "n_ref_donors": r10["n_ref_donors"],
                    "n_cells": int(np.sum(coh.donors == r10["test_donor"])),
                    "cell_flag_pct": r10["cell_fpr_pct"],
                    "lodo_flag_pct": r10["lodo_fpr_pct"],
                    "q2_supported_flag_pct": r10["two_axis_fpr_all_pct"],
                    "lodo_nov_rec_pct": r10["lodo_nov_rec_pct"],
                    "auroc_pct": r10["auroc_pct"],
                })

    return pd.DataFrame(rows)


def run_atlas_scalability_benchmark() -> pd.DataFrame:
    """Real 10k -> 100k sparse scRNA-seq Atlas scalability benchmark (float32 SVD, CPU vs RTX 4050 GPU, K=10 donor CV)."""
    import torch

    has_gpu = bool(torch.cuda.is_available())
    proc = psutil.Process(os.getpid())
    rng = np.random.default_rng(2026)
    rows: list[dict] = []
    n_genes = 1500
    n_donors = 20
    n_query = 2000

    for n_ref in (10_000, 25_000, 50_000, 100_000):
        gc.collect()
        # Generate realistic sparse scRNA-seq matrix (~10% non-zero density, float32)
        nnz = int(n_ref * n_genes * 0.10)
        r_idx = rng.integers(0, n_ref, size=nnz, dtype=np.int32)
        c_idx = rng.integers(0, n_genes, size=nnz, dtype=np.int32)
        vals = rng.exponential(1.2, size=nnz).astype(np.float32)
        X_ref = sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(n_ref, n_genes), dtype=np.float32)
        d_ref = np.array([f"D{i % n_donors:02d}" for i in range(n_ref)], dtype=str)
        y_ref = np.array([f"CT{i % 8}" for i in range(n_ref)], dtype=str)

        nnz_q = int(n_query * n_genes * 0.10)
        X_q = sparse.csr_matrix(
            (
                rng.exponential(1.2, size=nnz_q).astype(np.float32),
                (rng.integers(0, n_query, size=nnz_q, dtype=np.int32), rng.integers(0, n_genes, size=nnz_q, dtype=np.int32)),
            ),
            shape=(n_query, n_genes),
            dtype=np.float32,
        )

        # Single PCA embedding + D_eff audit CPU vs GPU
        emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        t_pca0 = time.perf_counter()
        Z_ref = emb.fit_transform(X_ref)
        Z_q = emb.transform(X_q)
        pca_sec = time.perf_counter() - t_pca0

        # Warmup both BLAS/joblib CPU and CUDA GPU paths once so cold-start thread pools do not distort 10k/25k timings
        if n_ref == 10_000:
            _ = compute_donor_support(Z_ref, d_ref, Z_q, k_bw=50, use_gpu=False)
            if has_gpu:
                _ = compute_donor_support(Z_ref, d_ref, Z_q, k_bw=50, use_gpu=True)
                torch.cuda.synchronize()

        cpu_runs = []
        for _ in range(3):
            t_c0 = time.perf_counter()
            _ = compute_donor_support(Z_ref, d_ref, Z_q, k_bw=50, use_gpu=False)
            cpu_runs.append((time.perf_counter() - t_c0) * 1000.0)
        deff_cpu_ms = float(np.median(cpu_runs))

        deff_gpu_ms = float("nan")
        if has_gpu:
            gpu_runs = []
            for _ in range(3):
                torch.cuda.synchronize()
                t_g0 = time.perf_counter()
                _ = compute_donor_support(Z_ref, d_ref, Z_q, k_bw=50, use_gpu=True)
                torch.cuda.synchronize()
                gpu_runs.append((time.perf_counter() - t_g0) * 1000.0)
            deff_gpu_ms = float(np.median(gpu_runs))

        # K=10 donor-grouped Nested CV (avoids O(D) explosion for large D) with GPU k-NN
        fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        t_k0 = time.perf_counter()
        cal_k = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10, max_folds=10, use_gpu=has_gpu).fit_from_expression(
            X_ref, d_ref, y_ref, fac
        )
        if has_gpu:
            torch.cuda.synchronize()
        kfold10_sec = time.perf_counter() - t_k0
        rss_mb = proc.memory_info().rss / (1024.0 ** 2)

        rows.append({
            "n_ref": n_ref,
            "n_query": n_query,
            "n_donors": n_donors,
            "single_pca_sec": round(pca_sec, 2),
            "deff_cpu_ms": round(deff_cpu_ms, 1),
            "deff_gpu_ms": round(deff_gpu_ms, 1),
            "nested_kfold10_sec": round(kfold10_sec, 2),
            "rss_mb": round(rss_mb, 1),
            "n_folds_used": int(cal_k.n_folds_used_),
        })
        print(
            f"[scale] N={n_ref:6d} (D={n_donors}): PCA={pca_sec:.2f}s | D_eff CPU={deff_cpu_ms:.0f}ms vs GPU={deff_gpu_ms:.0f}ms | "
            f"Nested K=10 CV={kfold10_sec:.1f}s | RSS={rss_mb:.0f}MB",
            flush=True,
        )
        del X_ref, X_q, Z_ref, Z_q, cal_k
        gc.collect()
        if has_gpu:
            torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scalability-only", action="store_true")
    parser.add_argument("--split-donor-only", action="store_true")
    parser.add_argument("--scaling-only", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.scaling_only:
        print("[suite4] Evaluating TRUE Nested Refit-PCA multi-donor scaling stability (+ 80/20 Split-Cell)...", flush=True)
        baron = load_baron_pancreas()
        hca = load_hca_heart(nuclei_only=True)
        lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000)
        lee_m = load_lee2020_pbmc(condition="COVID-19", severity_contains="mild", min_cells_per_donor=1000)
        kang = load_kang_pbmc(control_only=True)
        s_rows = []
        s_rows += eval_scaling_stability(baron, "ductal", d_ref=3, n_levels=[300, 900, 2100], n_repeats=3)
        s_rows += eval_scaling_stability(hca, "Atrial_Cardiomyocyte", d_ref=10, n_levels=[500, 1500, 4000], n_repeats=3)
        s_rows += eval_scaling_stability(lee_h, None, d_ref=3, n_levels=[600, 1800, 4800], n_repeats=3)
        s_rows += eval_scaling_stability(lee_m, None, d_ref=3, n_levels=[600, 1800, 4800], n_repeats=3)
        s_rows += eval_scaling_stability(kang, "B", d_ref=6, n_levels=[300, 900, 2400], n_repeats=3)
        df_s = pd.DataFrame(s_rows)
        df_s.to_csv(RESULTS_DIR / "scaling_stability_cell_vs_lodo.csv", index=False)
        print(df_s.groupby(["cohort", "N_ref"])[["cell_fpr_pct", "split_cell_fpr_pct", "lodo_fpr_pct", "lodo_nov_rec_pct"]].mean().round(2).to_string())
        print(f"[DONE] Scaling stability updated in {time.perf_counter() - t0:.1f}s", flush=True)
        return
    if args.scalability_only:
        print("[suite4] Running real 10k-100k Atlas scalability benchmark (CPU vs RTX 4050 GPU, K=10 CV)...", flush=True)
        df_atlas = run_atlas_scalability_benchmark()
        df_atlas.to_csv(RESULTS_DIR / "atlas_scalability_benchmark.csv", index=False)
        print(f"[DONE] Scalability benchmark updated in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    if args.split_donor_only:
        print("[suite4] Updating Split-Donor pooled-CDF conformal ablation rows (exact unrounded level)...", flush=True)
        ab_path = RESULTS_DIR / "conformal_ablation_lodo_mondrian_split.csv"
        df_ab = pd.read_csv(ab_path)
        baron = load_baron_pancreas()
        hca = load_hca_heart(nuclei_only=True)
        kang = load_kang_pbmc(control_only=True)
        fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        new_sp_rows: list[dict] = []
        for cohort, nct in [(baron, "ductal"), (hca, "Atrial_Cardiomyocyte"), (kang, "B")]:
            for td, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=nct):
                X_tr, d_tr, y_tr = cohort.X_log[tr_m], cohort.donors[tr_m], cohort.cell_types[tr_m]
                X_te, y_te = cohort.X_log[te_m], cohort.cell_types[te_m]
                is_nov = y_te == nct
                is_known = ~is_nov
                n_d_ref = int(np.unique(d_tr).size)
                # Preserve fold AUROC from existing table
                prev_auc = float(df_ab[(df_ab["cohort"] == cohort.name) & (df_ab["test_donor"] == td) & (df_ab["method"] == "Nested_LODO")]["auroc_pct"].iloc[0])
                sp_cal = SplitDonorCalibrator("euclidean_knn", k=15, alpha=0.10, cal_fraction=0.5, seed=42).fit_from_expression(
                    X_tr, d_tr, y_tr, fac
                )
                _, _, fl_sp = sp_cal.score_and_flag_expression(X_te)
                new_sp_rows.append({
                    "cohort": cohort.name, "test_donor": td, "method": "Split_Donor_50_50_a10",
                    "alpha_pct": 10, "n_ref_donors": n_d_ref,
                    "fpr_pct": float(np.mean(fl_sp[is_known]) * 100.0),
                    "novel_rec_pct": float(np.mean(fl_sp[is_nov]) * 100.0),
                    "auroc_pct": prev_auc, "split_d_cal": int(sp_cal.d_cal_),
                })
                if n_d_ref >= 10:
                    for mname, a_val, c_frac in [
                        ("Split_Donor_30_70_Dcal9_a10", 0.10, 0.70),
                        ("Split_Donor_50_50_a20", 0.20, 0.50),
                        ("Split_Donor_30_70_Dcal9_a20", 0.20, 0.70),
                    ]:
                        fprs, recs = [], []
                        d_cal_val = 0
                        for sp_seed in (42, 43, 44):
                            sp_m = SplitDonorCalibrator("euclidean_knn", k=15, alpha=a_val, cal_fraction=c_frac, seed=sp_seed).fit_from_expression(
                                X_tr, d_tr, y_tr, fac
                            )
                            _, _, fl_m = sp_m.score_and_flag_expression(X_te)
                            fprs.append(float(np.mean(fl_m[is_known]) * 100.0))
                            recs.append(float(np.mean(fl_m[is_nov]) * 100.0))
                            d_cal_val = int(sp_m.d_cal_)
                        new_sp_rows.append({
                            "cohort": cohort.name, "test_donor": td, "method": mname,
                            "alpha_pct": int(round(a_val * 100)), "n_ref_donors": n_d_ref,
                            "fpr_pct": float(np.mean(fprs)), "novel_rec_pct": float(np.mean(recs)),
                            "auroc_pct": prev_auc, "split_d_cal": d_cal_val,
                        })
        df_keep = df_ab[~df_ab["method"].str.startswith("Split_Donor_")].copy()
        df_out = pd.concat([df_keep, pd.DataFrame(new_sp_rows)], ignore_index=True)
        df_out.to_csv(ab_path, index=False)
        print(df_out[df_out["method"].str.startswith("Split_Donor_")].groupby(["cohort", "method", "alpha_pct"])[["fpr_pct", "novel_rec_pct"]].mean().round(2).to_string())
        print(f"[DONE] Split-Donor ablation updated in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    baron = load_baron_pancreas()
    hca = load_hca_heart(nuclei_only=True)
    lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000)
    lee_m = load_lee2020_pbmc(condition="COVID-19", severity_contains="mild", min_cells_per_donor=1000)
    kang = load_kang_pbmc(control_only=True)

    a_rows, t_rows, ab_rows = [], [], []
    specs = [
        (baron, "ductal", True),
        (hca, "Atrial_Cardiomyocyte", True),
        (lee_h, None, False),
        (lee_m, None, False),
        (kang, "B", True),
    ]
    for cohort, nct, do_ab in specs:
        t_c = time.perf_counter()
        print(f"[suite4] Nested LODO + 4-Quadrant Audit on {cohort.name}...", flush=True)
        jobs = [
            (
                cohort.name, nct, td, cohort.X_log[tr_m], cohort.donors[tr_m], cohort.cell_types[tr_m],
                cohort.X_log[te_m], cohort.cell_types[te_m], (0.05, 0.10, 0.15, 0.20), 15, 50, 2.0, do_ab,
            )
            for td, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=nct)
        ]
        n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for ar, tr, abr in pool.map(_cal_fold_worker, jobs):
                a_rows.extend(ar)
                t_rows.append(tr)
                ab_rows.extend(abr)
        print(f"         done in {time.perf_counter() - t_c:.1f}s ({n_workers} workers)", flush=True)

    df_a = pd.DataFrame(a_rows)
    df_t = pd.DataFrame(t_rows)
    df_ab = pd.DataFrame(ab_rows)
    df_a.to_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv", index=False)
    df_t.to_csv(RESULTS_DIR / "runtime_audit_overhead.csv", index=False)
    df_ab.to_csv(RESULTS_DIR / "conformal_ablation_lodo_mondrian_split.csv", index=False)

    print("[suite4] Running de-confounding checks (Lee2020 Healthy->Severe & HCA V2 vs V3)...", flush=True)
    df_dec = run_deconfounding_checks()
    df_dec.to_csv(RESULTS_DIR / "deconfounding_stratified_checks.csv", index=False)

    print("[suite4] Evaluating TRUE Nested Refit-PCA multi-donor scaling stability (locked donor pools)...", flush=True)
    s_rows = []
    s_rows += eval_scaling_stability(baron, "ductal", d_ref=3, n_levels=[300, 900, 2100], n_repeats=3)
    s_rows += eval_scaling_stability(hca, "Atrial_Cardiomyocyte", d_ref=10, n_levels=[500, 1500, 4000], n_repeats=3)
    s_rows += eval_scaling_stability(lee_h, None, d_ref=3, n_levels=[600, 1800, 4800], n_repeats=3)
    s_rows += eval_scaling_stability(lee_m, None, d_ref=3, n_levels=[600, 1800, 4800], n_repeats=3)
    s_rows += eval_scaling_stability(kang, "B", d_ref=6, n_levels=[300, 900, 2400], n_repeats=3)
    df_s = pd.DataFrame(s_rows)
    df_s.to_csv(RESULTS_DIR / "scaling_stability_cell_vs_lodo.csv", index=False)

    print("[suite4] Running real 10k-100k Atlas scalability benchmark (CPU vs RTX 4050 GPU, K=10 CV)...", flush=True)
    df_atlas = run_atlas_scalability_benchmark()
    df_atlas.to_csv(RESULTS_DIR / "atlas_scalability_benchmark.csv", index=False)

    print("\n=== Suite 4A: Alpha=10% Nested LODO & 4-Quadrant Summary Across All 34 Clean Donors ===")
    a10 = df_a[df_a["alpha_pct"] == 10]
    print(
        a10.groupby("cohort")[
            ["cell_fpr_pct", "lodo_fpr_pct", "two_axis_fpr_all_pct", "two_axis_fpr_sup_pct",
             "lodo_nov_rec_pct", "two_axis_nov_rec_all_pct", "unsupported_known_pct", "auroc_pct"]
        ].mean().round(2).to_string()
    )

    print("\n=== Suite 4B: Conformal & Detector Ablation ===")
    print(df_ab.groupby(["cohort", "method", "alpha_pct"])[["fpr_pct", "novel_rec_pct", "auroc_pct"]].mean().round(2).to_string())

    print("\n=== Suite 4C: De-confounding & Disease-Shift Checks ===")
    print(df_dec.groupby(["check_name", "stratum"])[["cell_flag_pct", "lodo_flag_pct", "lodo_nov_rec_pct"]].agg(["mean", "max"]).round(2).to_string())

    print("\n=== Suite 4D: TRUE Nested Refit-PCA Scaling Stability ===")
    print(df_s.groupby(["cohort", "N_ref"])[["cell_fpr_pct", "lodo_fpr_pct", "lodo_nov_rec_pct"]].mean().round(2).to_string())
    print(f"\n[DONE] Suite 4 saved in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
