"""Suite 3: Exact Tie-Broken Matched-Coverage Risk-Coverage Orthogonality (at Nested LODO threshold),
k in {15, 30, 50} & sister-lineage sensitivity, and Unintegrated PCA vs Nested Symphony-LODO vs
true Inner-Joint Harmony-Joint LODO (plus exact FPR-matched Recall@FPR10).

Design features:
  - True Inner-Joint Harmony-Joint LODO calibration (re-running joint Harmony on D-1 ref + held-out
    cal donor inside every fold, mirroring test-time joint harmonization 1-to-1 and eliminating the
    frozen-embedding conservatism artifact on Kang PBMC).
  - Exact FPR-matched Recall@FPR10 reported alongside LODO recall across all three embeddings.
  - Stronger mapping-confidence baselines (`DistVoteConf`, SingleR-style `CorrDelta`, and explicit
    `RandomAbstain` reference) added to exact tie-broken matched-coverage Risk-Coverage evaluation.
  - Memory-safe 8-10 physical core parallel scheduling (`optimal_cpu_workers`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.audit import compute_donor_support
from donorsupport.calibration import CellLevelCalibrator, LODODonorCalibrator, evaluate_matched_coverage
from donorsupport.data import (
    MultiDonorCohort,
    iter_lodo_folds,
    load_baron_pancreas,
    load_hca_heart,
    load_kang_pbmc,
)
from donorsupport.detectors import compute_vote_confidence, make_detector
from donorsupport.embeddings import (
    HarmonyJointEmbedder,
    SymphonyLODOEmbedder,
    UnintegratedPCAEmbedder,
    optimal_cpu_workers,
)

RESULTS_DIR = REPO_ROOT / "results"


def _eval_fold_worker(args: tuple) -> tuple[list[dict], list[dict]]:
    cohort_name, novel_ct, emb_mode, k_values, test_d, X_tr, d_tr, y_tr, X_te, d_te, y_te, k_bw, alpha = args
    os.environ["OMP_NUM_THREADS"] = "1"

    is_nov = y_te == novel_ct
    if int(is_nov.sum()) < 5 or int((~is_nov).sum()) < 20:
        return [], []

    curve_rows: list[dict] = []
    summary_rows: list[dict] = []

    if emb_mode in ("Unintegrated_PCA", "Symphony_LODO"):
        if emb_mode == "Unintegrated_PCA":
            fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        else:
            fac = lambda: SymphonyLODOEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

        # Final deployment embedding fitted on all D training donors
        emb_full = fac()
        Z_tr = emb_full.fit_transform(X_tr, d_tr)
        Z_te = emb_full.transform(X_te)

        # Precompute inner Nested LODO fold embeddings ONCE and reuse across all k in k_values!
        uniq_d = sorted(np.unique(d_tr).tolist())
        inner_folds = []
        for d_id in uniq_d:
            m_val = d_tr == d_id
            m_in = ~m_val
            emb_in = fac()
            Z_in_tr = emb_in.fit_transform(X_tr[m_in], d_tr[m_in])
            Z_in_val = emb_in.transform(X_tr[m_val])
            inner_folds.append((m_val, Z_in_tr, Z_in_val, int(m_val.sum())))
    elif emb_mode == "Harmony_Joint":
        emb_h = HarmonyJointEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
        Z_tr, Z_te = emb_h.fit_transform_pair(X_tr, d_tr, X_te, d_te)
        # True Inner-Joint LODO: jointly harmonize D-1 ref donors + held-out cal donor in every inner fold
        # so calibration mirrors test-time joint harmonization 1-to-1 (no frozen-embedding bias!).
        uniq_d = sorted(np.unique(d_tr).tolist())
        inner_folds = []
        for d_id in uniq_d:
            m_val = d_tr == d_id
            m_in = ~m_val
            emb_in = HarmonyJointEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
            Z_in_tr, Z_in_val = emb_in.fit_transform_pair(X_tr[m_in], d_tr[m_in], X_tr[m_val], d_tr[m_val])
            inner_folds.append((m_val, Z_in_tr, Z_in_val, int(m_val.sum())))
    else:
        raise ValueError(emb_mode)

    sup = compute_donor_support(Z_tr, d_tr, Z_te, k_bw=k_bw)

    for k_sc in k_values:
        cell_cal = CellLevelCalibrator("euclidean_knn", k=k_sc, alpha=alpha).fit(Z_tr, y_tr, d_tr)
        sc_te, fl_cell = cell_cal.score_and_flag(Z_te)

        if inner_folds is not None:
            # Compute Nested LODO calibration scores strictly out-of-sample for each held-out ref donor
            s_lodo = np.empty(Z_tr.shape[0], dtype=np.float64)
            w_lodo = np.empty(Z_tr.shape[0], dtype=np.float64)
            n_d_ref = len(inner_folds)
            for m_val, Z_in_tr, Z_in_val, cnt_d in inner_folds:
                det_in = make_detector("euclidean_knn", k=k_sc).fit(Z_in_tr)
                s_lodo[m_val] = det_in.score(Z_in_val, exclude_self=False)
                w_lodo[m_val] = 1.0 / (n_d_ref * cnt_d)
            lodo_cal = LODODonorCalibrator("euclidean_knn", k=k_sc, alpha=alpha)
            lodo_cal.detector_ = cell_cal.detector_
            lodo_cal.n_donors_ = n_d_ref
            lodo_cal._finalize_weights_and_threshold(s_lodo, w_lodo)
        else:
            lodo_cal = LODODonorCalibrator("euclidean_knn", k=k_sc, alpha=alpha).fit(Z_tr, d_tr, y_tr)

        _, fl_lodo = lodo_cal.score_and_flag(Z_te)
        vc = compute_vote_confidence(Z_tr, y_tr, Z_te, k=k_sc)
        auroc = float(roc_auc_score(is_nov.astype(int), sc_te) * 100.0)
        # Exact FPR-matched Recall@FPR10 (threshold-independent operating point at exact 10% known FPR)
        q_fpr10 = float(np.quantile(sc_te[~is_nov], 0.90, method="inverted_cdf"))
        rec_at_fpr10 = float(np.mean(sc_te[is_nov] > q_fpr10) * 100.0)

        summary_rows.append({
            "cohort": cohort_name,
            "novel_ct": novel_ct,
            "embedding": emb_mode,
            "k": k_sc,
            "test_donor": test_d,
            "n_known": int((~is_nov).sum()),
            "n_novel": int(is_nov.sum()),
            "auroc_pct": auroc,
            "recall_at_fpr10_pct": rec_at_fpr10,
            "cell_fpr_pct": float(np.mean(fl_cell[~is_nov]) * 100.0),
            "cell_novel_rec_pct": float(np.mean(fl_cell[is_nov]) * 100.0),
            "lodo_fpr_pct": float(np.mean(fl_lodo[~is_nov]) * 100.0),
            "lodo_novel_rec_pct": float(np.mean(fl_lodo[is_nov]) * 100.0),
            "pct_below_deff2": float(np.mean(sup["d_eff"] < 2.0) * 100.0),
            "mean_d_eff": float(np.mean(sup["d_eff"])),
        })

        # Exact tie-broken matched-coverage Risk-Coverage at the NESTED LODO threshold!
        rc = evaluate_matched_coverage(
            anomaly_scores=sc_te,
            threshold=lodo_cal.threshold_,
            pred_labels=vc["pred_labels"],
            true_labels=y_te,
            novel_mask=is_nov,
            axis_scores={
                "D_eff": sup["d_eff"],
                "N_Kish": sup["n_kish"],
                "VoteConf": vc["vote_conf"],
                "EntropyConf": vc["entropy_conf"],
                "DistVoteConf": vc["dist_vote_conf"],
                "CorrDelta": vc["corr_delta"],
                "RandomAbstain": np.ones(Z_te.shape[0], dtype=np.float64),
            },
            seed=42,
        )
        for st_name, d_rc in rc.items():
            for c, ac, lr, fpr_k, urec, nret in zip(
                d_rc["coverages"],
                d_rc["actual_coverage"],
                d_rc["sel_label_risk"],
                d_rc["fpr_known_to_novel"],
                d_rc["uncond_novel_recall"],
                d_rc["novel_retention"],
            ):
                curve_rows.append({
                    "cohort": cohort_name,
                    "novel_ct": novel_ct,
                    "embedding": emb_mode,
                    "k": k_sc,
                    "test_donor": test_d,
                    "strategy": st_name,
                    "coverage_pct": int(round(c * 100)),
                    "actual_coverage_pct": ac,
                    "sel_label_risk_pct": lr,
                    "fpr_known_to_novel_pct": fpr_k,
                    "uncond_novel_recall_pct": urec,
                    "novel_retention_pct": nret,
                    "aurc_label_risk": d_rc["aurc_label_risk"],
                    "aurc_fpr": d_rc["aurc_fpr"],
                })
    return curve_rows, summary_rows


def _run_regime(
    cohort: MultiDonorCohort,
    novel_ct: str,
    emb_mode: str,
    k_values: tuple[int, ...] = (15,),
    k_bw: int = 50,
    alpha: float = 0.10,
) -> tuple[list[dict], list[dict]]:
    jobs = []
    for test_d, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=novel_ct):
        jobs.append((
            cohort.name, novel_ct, emb_mode, k_values, test_d,
            cohort.X_log[tr_m], cohort.donors[tr_m], cohort.cell_types[tr_m],
            cohort.X_log[te_m], cohort.donors[te_m], cohort.cell_types[te_m],
            k_bw, alpha,
        ))
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    cr_all, sr_all = [], []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for cr, sr in pool.map(_eval_fold_worker, jobs):
            cr_all.extend(cr)
            sr_all.extend(sr)
    return cr_all, sr_all


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baron = load_baron_pancreas()
    kang = load_kang_pbmc(control_only=True)
    hca = load_hca_heart(nuclei_only=True)

    all_curves: list[dict] = []
    all_summaries: list[dict] = []

    tasks = [
        (baron, "ductal", ["Unintegrated_PCA", "Symphony_LODO", "Harmony_Joint"], (15, 30, 50)),
        (kang, "B", ["Unintegrated_PCA", "Symphony_LODO", "Harmony_Joint"], (15, 30, 50)),
        (hca, "Atrial_Cardiomyocyte", ["Unintegrated_PCA", "Symphony_LODO", "Harmony_Joint"], (15, 30, 50)),
        (kang, "NK", ["Unintegrated_PCA"], (15,)),
        (kang, "CD14+Mono", ["Unintegrated_PCA"], (15,)),
        (hca, "Myeloid", ["Unintegrated_PCA"], (15,)),
    ]

    for cohort, nct, modes, ks in tasks:
        for mode in modes:
            k_use = ks if mode == "Unintegrated_PCA" else (15,)
            t_m = time.perf_counter()
            print(f"[suite3] {cohort.name} | novel={nct} | emb={mode} | k={k_use}", flush=True)
            cr, sr = _run_regime(cohort, nct, mode, k_values=k_use)
            all_curves.extend(cr)
            all_summaries.extend(sr)
            print(f"         done in {time.perf_counter() - t_m:.1f}s", flush=True)

    df_c = pd.DataFrame(all_curves)
    df_s = pd.DataFrame(all_summaries)
    df_c.to_csv(RESULTS_DIR / "risk_coverage_orthogonality.csv", index=False)
    df_s.to_csv(RESULTS_DIR / "integration_tradeoff_summary.csv", index=False)

    print("\n=== Suite 3A: Nested LODO Integration Trade-Off (k=15, donor-level means) ===")
    s15 = df_s[df_s["k"] == 15]
    print(
        s15.groupby(["cohort", "novel_ct", "embedding"])[
            ["auroc_pct", "recall_at_fpr10_pct", "cell_fpr_pct", "lodo_fpr_pct", "lodo_novel_rec_pct", "pct_below_deff2"]
        ].mean().round(2)
    )

    print("\n=== Suite 3B: Exact Tie-Broken Matched-Coverage at 50% vs 100% (k=15, Nested LODO) ===")
    c50 = df_c[(df_c["k"] == 15) & (df_c["embedding"] == "Unintegrated_PCA") & (df_c["coverage_pct"].isin([100, 50]))]
    print(
        c50.groupby(["cohort", "novel_ct", "strategy", "coverage_pct"])[
            ["actual_coverage_pct", "uncond_novel_recall_pct", "novel_retention_pct", "sel_label_risk_pct"]
        ].mean().round(2)
    )
    print(f"\n[DONE] Suite 3 saved in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
