"""Suite 7: Final CBC Pre-Submission Verification Checks (P0-1, P0-3, P0-4, P0-5, P1-A/B/C/E).

Executes six targeted, low-bloat verification modules across the existing five human cohorts
plus the 4 Severe COVID-19 query patients:
  1. Four-quadrant deployment audit (P0-3): compares Anomaly-only, DonorSupport (D_eff >= 2.0 & 1.5),
     donor-iLISI (iLISI_30 >= 2.0), VoteConf (inner-LODO matched abstention threshold), InvRadius
     (true local geometric density 1 / median_dist_50, inner-LODO matched), and Random gate (5 seeds)
     on fixed held-out outer-LODO predictions (Q1 coverage/total error/known error/missed-novel leak,
     Q2 known FPR/unconditional novel recall/PPV, Q3+Q4 review burden) + 50%-coverage InvRadius check.
  2. Severe COVID-19 rigorous sensitivity (P0-4):
     (a) Feature-excluded (non-circular) PCA excluding all 14 ISG + 5 inflammation + 5 lineage markers
         BEFORE HVG selection and 30D SVD;
     (b) Within-patient x within-lineage x UMI-tertile-stratified paired flagged vs unflagged check;
     (c) Matched 3-donor Healthy reference sensitivity (4 leave-one-healthy-donor-out folds applied to
         both the held-out healthy donor and all 4 severe patients).
  3. Unadjusted 50/50 Donor-Split empirical quantile (P0-1 / P1-E): Dunn et al. (2023) Pooling CDFs
     at unadjusted level 1 - alpha (both same-50%-fit deployment and full-refit deployment, 3 seeds).
  4. Real-atlas donor imbalance stress test (P1-A): varies a single donor's sampling multiplicity
     (1x, 2x, 5x, 10x relative to balanced pool) on Kang (8D) and HCA heart nuclei (14D), comparing
     D_eff, donor-iLISI, unique local donors, top-1 donor share, donor-balanced k-NN, and gate flips.
  5. Matched-graph fixed-index iLISI vs adaptive-median timing (P1-B): exact median-of-5 timing on
     identical precomputed k=50 and k=90 neighbor graphs (kernel-only AND end-to-end total).
  6. Real HCA heart nuclei Exact LODO (13 folds) vs Donor-Grouped K-Fold CV (K = 5, 7) (P1-C).
  7. Donor manifest (all 38 donors across cohorts) + exact simulation OLS log-log slope 95% CI.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.audit import compute_donor_support
from donorsupport.calibration import (
    LODODonorCalibrator,
    SplitDonorCalibrator,
    evaluate_matched_coverage,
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
from donorsupport.detectors import _fast_topk_euclidean, compute_vote_confidence, make_detector
from donorsupport.embeddings import UnintegratedPCAEmbedder, optimal_cpu_workers

RESULTS_DIR = REPO_ROOT / "results"


def _compute_lisi_from_graph(
    dists: np.ndarray,
    idxs: np.ndarray,
    donors_ref: np.ndarray,
    perplexity: float,
) -> np.ndarray:
    from harmonypy.lisi import compute_simpson

    labels = pd.Categorical(np.asarray(donors_ref, dtype=str))
    simpson = compute_simpson(
        np.ascontiguousarray(dists.T, dtype=np.float64),
        np.ascontiguousarray(idxs.T, dtype=np.int64),
        labels,
        len(labels.categories),
        float(perplexity),
    )
    return np.where(simpson > 0.0, 1.0 / simpson, 1.0)


def _compute_lisi_vectorized_numpy(
    dists: np.ndarray,
    idxs: np.ndarray,
    donors_ref: np.ndarray,
    perplexity: float,
    tol: float = 1e-5,
    max_iter: int = 50,
) -> np.ndarray:
    """Exact vectorized NumPy implementation of Korsunsky et al. (2019) / harmonypy perplexity LISI.

    Uses the identical exponential kernel P_j = exp(-beta * d_j) and 50-step binary search to match
    Shannon entropy H = log(perplexity), plus identical vectorized np.add.at donor aggregation as
    DonorSupport D_eff, isolating pure algorithmic root-finding cost from Python-loop overhead.
    """
    D = np.ascontiguousarray(dists, dtype=np.float64)
    n, k = D.shape
    logU = float(np.log(perplexity))
    beta = np.ones(n, dtype=np.float64)
    betamin = np.full(n, -np.inf, dtype=np.float64)
    betamax = np.full(n, np.inf, dtype=np.float64)

    P = np.exp(-D * beta[:, None])
    P_sum = np.sum(P, axis=1)
    safe = P_sum > 0.0
    H = np.zeros(n, dtype=np.float64)
    H[safe] = np.log(P_sum[safe]) + beta[safe] * np.sum(D[safe] * P[safe], axis=1) / P_sum[safe]
    P[safe] /= P_sum[safe, None]
    P[~safe] = 0.0
    Hdiff = H - logU

    active = np.abs(Hdiff) >= tol
    for _ in range(max_iter):
        if not np.any(active):
            break
        idx_a = np.where(active)[0]
        hd = Hdiff[idx_a]
        pos = hd > 0.0
        b = beta[idx_a]
        bmin = betamin[idx_a]
        bmax = betamax[idx_a]

        bmin_new = np.where(pos, b, bmin)
        bmax_new = np.where(pos, bmax, b)
        b_new = np.where(
            pos,
            np.where(np.isfinite(bmax), 0.5 * (b + bmax), b * 2.0),
            np.where(np.isfinite(bmin), 0.5 * (b + bmin), b * 0.5),
        )
        beta[idx_a] = b_new
        betamin[idx_a] = bmin_new
        betamax[idx_a] = bmax_new

        Da = D[idx_a]
        Pa = np.exp(-Da * b_new[:, None])
        Pa_sum = np.sum(Pa, axis=1)
        sa = Pa_sum > 0.0
        Ha = np.zeros(idx_a.size, dtype=np.float64)
        Ha[sa] = np.log(Pa_sum[sa]) + b_new[sa] * np.sum(Da[sa] * Pa[sa], axis=1) / Pa_sum[sa]
        Pa[sa] /= Pa_sum[sa, None]
        Pa[~sa] = 0.0
        P[idx_a] = Pa
        H[idx_a] = Ha
        Hdiff[idx_a] = Ha - logU
        active[idx_a] = np.abs(Hdiff[idx_a]) >= tol

    uniq_d, d_int = np.unique(np.asarray(donors_ref, dtype=str), return_inverse=True)
    W_d = np.zeros((n, uniq_d.size), dtype=np.float64)
    rows_idx = np.repeat(np.arange(n), k)
    np.add.at(W_d, (rows_idx, d_int[idxs.ravel()]), P.ravel())
    simpson = np.sum(W_d ** 2, axis=1)
    return np.where((H > 0.0) & (simpson > 0.0), 1.0 / simpson, 1.0)


def _compute_deff_from_graph(
    dists: np.ndarray,
    idxs: np.ndarray,
    donors_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bw = np.median(dists, axis=1, keepdims=True)
    bw_safe = np.where(bw > 1e-12, bw, np.maximum(np.max(dists, axis=1, keepdims=True), 1e-12))
    w = np.exp(-0.5 * (dists / bw_safe) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-18)
    uniq_d, d_int = np.unique(np.asarray(donors_ref, dtype=str), return_inverse=True)
    W_d = np.zeros((dists.shape[0], uniq_d.size), dtype=np.float64)
    rows_idx = np.repeat(np.arange(dists.shape[0]), dists.shape[1])
    np.add.at(W_d, (rows_idx, d_int[idxs.ravel()]), w.ravel())
    d_eff = 1.0 / np.maximum(np.sum(W_d ** 2, axis=1), 1e-18)
    top_share = np.max(W_d, axis=1)
    inv_radius = 1.0 / np.maximum(bw.ravel(), 1e-12)
    return d_eff, top_share, inv_radius


# ==============================================================================
# Module 1: Four-Quadrant End-to-End Deployment Audit + InvRadius 50%-Coverage
# ==============================================================================
def _quad_metrics(
    is_supported: np.ndarray,
    is_anom: np.ndarray,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    is_nov: np.ndarray,
) -> dict[str, float]:
    is_known = ~is_nov
    m_all = is_nov.size
    n_known = max(int(is_known.sum()), 1)
    n_nov = max(int(is_nov.sum()), 1)

    q1 = is_supported & (~is_anom)
    q2 = is_supported & is_anom
    q3 = (~is_supported) & (~is_anom)
    q4 = (~is_supported) & is_anom
    rev = q3 | q4

    q1_n = int(q1.sum())
    q1_known = q1 & is_known
    q1_nov = q1 & is_nov
    q1_known_err = int(np.sum(pred_labels[q1_known] != true_labels[q1_known])) if np.any(q1_known) else 0
    q1_total_err = q1_known_err + int(q1_nov.sum())

    q2_n = int(q2.sum())
    q2_tp = int(np.sum(q2 & is_nov))
    q2_fp = int(np.sum(q2 & is_known))

    # Review-queue yield diagnostics (evaluating what Q3+Q4 actually captures using held-out labels)
    base_known_err = is_known & (~is_anom) & (pred_labels != true_labels)
    n_base_kerr = int(base_known_err.sum())
    n_rev_kerr = int(np.sum(base_known_err & rev))
    base_missed_nov = is_nov & (~is_anom)
    n_base_mnov = int(base_missed_nov.sum())
    n_rev_mnov = int(np.sum(base_missed_nov & q3))
    base_det_nov = is_nov & is_anom
    n_base_dnov = int(base_det_nov.sum())
    n_rev_dnov = int(np.sum(base_det_nov & q4))
    n_base_tot_err = n_base_kerr + n_base_mnov
    n_rev_tot_err = n_rev_kerr + n_rev_mnov

    return {
        "q1_cov_pct": float(q1_n / m_all * 100.0),
        "q1_total_err_pct": float(q1_total_err / q1_n * 100.0) if q1_n > 0 else float("nan"),
        "q1_known_err_pct": float(q1_known_err / int(q1_known.sum()) * 100.0) if np.any(q1_known) else float("nan"),
        "q1_nov_leak_pct": float(int(q1_nov.sum()) / q1_n * 100.0) if q1_n > 0 else float("nan"),
        "q2_n": float(q2_n),
        "q2_tp": float(q2_tp),
        "q2_fp": float(q2_fp),
        "q2_known_fpr_pct": float(q2_fp / n_known * 100.0),
        "q2_nov_rec_pct": float(q2_tp / n_nov * 100.0),
        "q2_ppv_pct": float(q2_tp / q2_n * 100.0) if q2_n > 0 else float("nan"),
        "q3_burden_pct": float(int(q3.sum()) / m_all * 100.0),
        "q4_burden_pct": float(int(q4.sum()) / m_all * 100.0),
        "q34_review_pct": float(int(rev.sum()) / m_all * 100.0),
        "q24_total_nov_rec_pct": float(int(np.sum((q2 | q4) & is_nov)) / n_nov * 100.0),
        "rev_capture_known_err_pct": float(n_rev_kerr / n_base_kerr * 100.0) if n_base_kerr > 0 else float("nan"),
        "rev_capture_missed_nov_pct": float(n_rev_mnov / n_base_mnov * 100.0) if n_base_mnov > 0 else float("nan"),
        "rev_capture_q1_tot_err_pct": float(n_rev_tot_err / n_base_tot_err * 100.0) if n_base_tot_err > 0 else float("nan"),
        "rev_capture_det_nov_q4_pct": float(n_rev_dnov / n_base_dnov * 100.0) if n_base_dnov > 0 else float("nan"),
    }


def _exact_rank_support_mask(scores: np.ndarray, n_review: int, rng: np.random.Generator) -> np.ndarray:
    """Route the exact lowest `n_review` unlabeled query cells to review (deterministic tie-break)."""
    m = scores.size
    mask = np.ones(m, dtype=bool)
    if n_review <= 0:
        return mask
    if n_review >= m:
        return np.zeros(m, dtype=bool)
    jitter = rng.uniform(-1e-11, 1e-11, size=m)
    order = np.argsort(scores + jitter, kind="mergesort")
    mask[order[:n_review]] = False
    return mask


def _deploy_fold_worker(args: tuple) -> tuple[list[dict], list[dict]]:
    cohort_name, novel_ct, test_d, X_tr, d_tr, y_tr, X_te, y_te, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    k_score, k_bw, alpha = 15, 50, 0.10
    is_nov = y_te == novel_ct
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

    # Full-reference nested LODO threshold (ZERO outer test label leakage!)
    uniq_d = sorted(np.unique(d_tr).tolist())
    n_d = len(uniq_d)
    n_tr = X_tr.shape[0]
    s_lodo = np.empty(n_tr, dtype=np.float64)
    w_lodo = np.empty(n_tr, dtype=np.float64)

    for d_id in uniq_d:
        m_val = d_tr == d_id
        m_in = ~m_val
        emb_in = fac()
        Z_in_tr = np.asarray(emb_in.fit_transform(X_tr[m_in], d_tr[m_in]), dtype=np.float64)
        Z_in_val = np.asarray(emb_in.transform(X_tr[m_val]), dtype=np.float64)
        d15_in, _ = _fast_topk_euclidean(Z_in_val, Z_in_tr, min(k_score, Z_in_tr.shape[0]), use_gpu=False)
        s_lodo[m_val] = np.mean(d15_in, axis=1)
        w_lodo[m_val] = 1.0 / (n_d * int(m_val.sum()))

    q_lodo = weighted_upper_quantile(s_lodo, w_lodo, 1.0 - alpha)

    # Full-reference embedder & outer test predictions
    emb_full = fac()
    Z_tr = np.asarray(emb_full.fit_transform(X_tr, d_tr), dtype=np.float64)
    Z_te = np.asarray(emb_full.transform(X_te), dtype=np.float64)
    det_full = make_detector("euclidean_knn", k=k_score).fit(Z_tr, y_tr)
    sc_te = det_full.score(Z_te, exclude_self=False)
    is_anom = sc_te > q_lodo
    vote_te = compute_vote_confidence(Z_tr, y_tr, Z_te, k=k_score)
    pred_te = vote_te["pred_labels"]

    d50_te, i50_te = _fast_topk_euclidean(Z_te, Z_tr, min(k_bw, Z_tr.shape[0]), use_gpu=False)
    deff_te, _, invr_te = _compute_deff_from_graph(d50_te, i50_te, d_tr)
    d90_te, i90_te = _fast_topk_euclidean(Z_te, Z_tr, min(90, Z_tr.shape[0]), use_gpu=False)
    lisi30_te = _compute_lisi_from_graph(d90_te, i90_te, d_tr, perplexity=30.0)
    sup_dict = compute_donor_support(Z_tr, d_tr, Z_te, k_bw=k_bw, deff_threshold=2.0)

    # Fixed-threshold operational rules + exact per-donor equal-budget query-rank comparators
    # (ZERO test-label leakage: m_rev = #{x_i in Q : D_eff(x_i) < tau_D} uses unlabeled queries only)
    rng = np.random.default_rng(seed)
    deploy_rows: list[dict] = []

    fixed_strategies: list[tuple[str, np.ndarray]] = [
        ("Anomaly_Only", np.ones(Z_te.shape[0], dtype=bool)),
        ("DonorSupport_Deff2", deff_te >= 2.0),
        ("DonorSupport_Deff1p5", deff_te >= 1.5),
        ("Donor_iLISI30_ge2", lisi30_te >= 2.0),
    ]
    for sname, mask_sup in fixed_strategies:
        m = _quad_metrics(mask_sup, is_anom, pred_te, y_te, is_nov)
        deploy_rows.append({
            "cohort": cohort_name, "novel_ct": novel_ct, "test_donor": test_d,
            "budget_mode": "fixed_threshold", "strategy": sname, **m,
        })

    # Exact per-donor equal-budget query-rank comparators at tau_D = 2.0 and tau_D = 1.5
    for tau_tag, tau_val in [("2", 2.0), ("1p5", 1.5)]:
        m_rev = int(np.sum(deff_te < tau_val))
        b_mode = f"exact_rank_tau{tau_tag}"
        rank_axes = [
            (f"VoteConf_ExactRank{tau_tag}", vote_te["vote_conf"]),
            (f"InvRadius_ExactRank{tau_tag}", invr_te),
            (f"Donor_iLISI30_ExactRank{tau_tag}", lisi30_te),
        ]
        for sname, axis_scores in rank_axes:
            mask_eq = _exact_rank_support_mask(axis_scores, m_rev, rng)
            m = _quad_metrics(mask_eq, is_anom, pred_te, y_te, is_nov)
            deploy_rows.append({
                "cohort": cohort_name, "novel_ct": novel_ct, "test_donor": test_d,
                "budget_mode": b_mode, "strategy": sname, **m,
            })

        # 20-seed exact-budget random review gate (exact m_rev cells per draw)
        rand_ms = []
        for r_i in range(20):
            rng_r = np.random.default_rng(seed + 1000 + int(tau_val * 100) + r_i)
            mask_r = _exact_rank_support_mask(rng_r.uniform(0.0, 1.0, size=Z_te.shape[0]), m_rev, rng_r)
            rand_ms.append(_quad_metrics(mask_r, is_anom, pred_te, y_te, is_nov))
        rand_avg = {}
        for k_m in rand_ms[0]:
            vals_k = [d[k_m] for d in rand_ms if np.isfinite(d[k_m])]
            rand_avg[k_m] = float(np.mean(vals_k)) if vals_k else float("nan")
        deploy_rows.append({
            "cohort": cohort_name, "novel_ct": novel_ct, "test_donor": test_d,
            "budget_mode": b_mode, "strategy": f"Random_ExactRank{tau_tag}", **rand_avg,
        })

    # 50%-coverage InvRadius check alongside N_Kish and D_eff
    rc = evaluate_matched_coverage(
        sc_te, q_lodo, pred_te, y_te, is_nov,
        {
            "D_eff": deff_te,
            "N_Kish": sup_dict["n_kish"],
            "InvRadius": invr_te,
            "VoteConf": vote_te["vote_conf"],
        },
        coverages=(1.0, 0.5),
        seed=seed,
    )
    rc_rows = []
    for ax_name, d_rc in rc.items():
        rc_rows.append({
            "cohort": cohort_name,
            "novel_ct": novel_ct,
            "test_donor": test_d,
            "axis": ax_name,
            "risk_100_pct": d_rc["sel_label_risk"][0],
            "rec_100_pct": d_rc["uncond_novel_recall"][0],
            "risk_50_pct": d_rc["sel_label_risk"][1],
            "rec_50_pct": d_rc["uncond_novel_recall"][1],
        })
    return deploy_rows, rc_rows


def run_four_quadrant_deployment(cohorts: list[tuple[MultiDonorCohort, str]]) -> None:
    import gc

    t0 = time.perf_counter()
    d_rows, r_rows = [], []
    n_total = 0
    for ci, (coh, nct) in enumerate(cohorts):
        jobs = [
            (
                coh.name, nct, td,
                coh.X_log[tr_m], coh.donors[tr_m], coh.cell_types[tr_m],
                coh.X_log[te_m], coh.cell_types[te_m],
                7000 + ci * 100 + fi,
            )
            for fi, (td, tr_m, te_m) in enumerate(iter_lodo_folds(coh, novel_cell_type=nct))
        ]
        n_total += len(jobs)
        n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=240, max_cap=8)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for dr, rr in pool.map(_deploy_fold_worker, jobs):
                d_rows.extend(dr)
                r_rows.extend(rr)
        del jobs
        gc.collect()
    pd.DataFrame(d_rows).to_csv(RESULTS_DIR / "four_quadrant_deployment_audit.csv", index=False)
    pd.DataFrame(r_rows).to_csv(RESULTS_DIR / "invradius_50cov_check.csv", index=False)
    print(f"[Module 1] Four-quadrant deployment + InvRadius audit done ({n_total} folds) in {time.perf_counter() - t0:.1f}s", flush=True)


# ==============================================================================
# Module 2: Severe COVID-19 Non-Circular Feature Exclusion, UMI-Stratified & 3D Ref
# ==============================================================================
def run_covid_rigorous_sensitivity(coh_h: MultiDonorCohort, coh_s: MultiDonorCohort) -> None:
    t0 = time.perf_counter()
    isg_genes = [
        "ISG15", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "MX2",
        "OAS1", "OAS2", "IFITM3", "IRF7", "IFI44L", "IFI27", "SIGLEC1",
    ]
    infl_genes = ["S100A8", "S100A9", "S100A12", "IL1B", "CXCL8"]
    marker_genes = ["CD14", "LYZ", "MS4A1", "CD3D", "NKG7"]
    exclude_set = set(isg_genes + infl_genes + marker_genes)

    gene_to_idx = {g: i for i, g in enumerate(coh_s.genes)}
    keep_gene_idx = np.array([i for i, g in enumerate(coh_s.genes) if g not in exclude_set], dtype=int)
    isg_idx = [gene_to_idx[g] for g in isg_genes if g in gene_to_idx]
    infl_idx = [gene_to_idx[g] for g in infl_genes if g in gene_to_idx]

    def _module_mean(X_log, idxs: list[int]) -> np.ndarray:
        return np.asarray(X_log[:, idxs].mean(axis=1)).ravel()

    def _gate_lineages(X_log) -> np.ndarray:
        gv = lambda g: np.asarray(X_log[:, gene_to_idx[g]].toarray()).ravel()
        is_mye = (gv("CD14") > 0.0) | (gv("LYZ") > 2.0)
        is_b = (~is_mye) & (gv("MS4A1") > 0.0)
        is_t = (~is_mye) & (~is_b) & (gv("CD3D") > 0.0)
        is_nk = (~is_mye) & (~is_b) & (~is_t) & (gv("NKG7") > 1.0)
        return np.where(is_mye, "Myeloid", np.where(is_t, "T_cell", np.where(is_nk, "NK_cell", np.where(is_b, "B_cell", "Other"))))

    def _is_platelet(X_log) -> np.ndarray:
        mask = np.zeros(X_log.shape[0], dtype=bool)
        for pg in ("PPBP", "PF4"):
            if pg in gene_to_idx:
                mask |= np.asarray(X_log[:, gene_to_idx[pg]].toarray()).ravel() > 1.0
        return mask

    s_isg = _module_mean(coh_s.X_log, isg_idx)
    s_infl = _module_mean(coh_s.X_log, infl_idx)
    s_umi = coh_s.meta["n_counts"].to_numpy(dtype=float)
    s_mt = coh_s.meta["mt_frac"].to_numpy(dtype=float) * 100.0
    s_lin = _gate_lineages(coh_s.X_log)
    s_plt = _is_platelet(coh_s.X_log)
    h_umi = coh_h.meta["n_counts"].to_numpy(dtype=float)
    h_plt = _is_platelet(coh_h.X_log)
    h_lin = _gate_lineages(coh_h.X_log)
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

    rows: list[dict] = []
    qc_rows: list[dict] = []
    # (a) Compare default PCA vs feature-excluded (non-circular) PCA on 4D Healthy reference
    for mode, Xh_fit, Xs_eval in [
        ("Default_PCA", coh_h.X_log, coh_s.X_log),
        ("Feature_Excluded_PCA", coh_h.X_log[:, keep_gene_idx], coh_s.X_log[:, keep_gene_idx]),
    ]:
        lodo = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit_from_expression(
            Xh_fit, coh_h.donors, coh_h.cell_types, fac
        )
        Zq_s, _, fl_s = lodo.score_and_flag_expression(Xs_eval)
        sup_s = compute_donor_support(lodo.Z_ref_, coh_h.donors, Zq_s, k_bw=50)
        q2_s = fl_s & (sup_s["d_eff"] >= 2.0)
        q4_s = fl_s & (sup_s["d_eff"] < 2.0)

        if mode == "Default_PCA":
            for grp_name, m_grp in [
                ("Severe_All", np.ones(coh_s.X_log.shape[0], dtype=bool)),
                ("Severe_Q2", q2_s),
                ("Severe_Q4", q4_s),
                ("Severe_Flagged", fl_s),
                ("Severe_Unflagged", ~fl_s),
                ("Severe_Other", s_lin == "Other"),
            ]:
                n_g = max(int(m_grp.sum()), 1)
                qc_rows.append({
                    "analysis": "Composition_Audit",
                    "group": grp_name,
                    "n_cells": int(m_grp.sum()),
                    "pct_myeloid": float(np.mean(s_lin[m_grp] == "Myeloid") * 100.0),
                    "pct_t_cell": float(np.mean(s_lin[m_grp] == "T_cell") * 100.0),
                    "pct_nk_cell": float(np.mean(s_lin[m_grp] == "NK_cell") * 100.0),
                    "pct_b_cell": float(np.mean(s_lin[m_grp] == "B_cell") * 100.0),
                    "pct_other": float(np.mean(s_lin[m_grp] == "Other") * 100.0),
                    "pct_ppbp_pf4_pos": float(np.mean(s_plt[m_grp]) * 100.0),
                    "umi_median": float(np.median(s_umi[m_grp])),
                    "flag_rate_pct": float(np.mean(fl_s[m_grp]) * 100.0),
                })
            qc_rows.append({
                "analysis": "Composition_Audit",
                "group": "Healthy_All",
                "n_cells": int(coh_h.X_log.shape[0]),
                "pct_myeloid": float(np.mean(h_lin == "Myeloid") * 100.0),
                "pct_t_cell": float(np.mean(h_lin == "T_cell") * 100.0),
                "pct_nk_cell": float(np.mean(h_lin == "NK_cell") * 100.0),
                "pct_b_cell": float(np.mean(h_lin == "B_cell") * 100.0),
                "pct_other": float(np.mean(h_lin == "Other") * 100.0),
                "pct_ppbp_pf4_pos": float(np.mean(h_plt) * 100.0),
                "umi_median": float(np.median(h_umi)),
                "flag_rate_pct": float("nan"),
            })

        for pat in sorted(np.unique(coh_s.donors).tolist()):
            mp = coh_s.donors == pat
            pat_flag_pct = float(np.mean(fl_s[mp]) * 100.0)
            for strat in ("All_PBMC", "Myeloid", "T_cell", "NK_cell", "B_cell", "Other"):
                ms = mp if strat == "All_PBMC" else (mp & (s_lin == strat))
                m_f = ms & fl_s
                m_u = ms & (~fl_s)
                if int(m_f.sum()) < 3 or int(m_u.sum()) < 3:
                    continue
                umi_sub = s_umi[ms]
                q33, q67 = np.quantile(umi_sub, [1.0 / 3.0, 2.0 / 3.0])
                bins = np.digitize(s_umi, [q33, q67])
                d_isg_t, d_infl_t, w_t = [], [], []
                for b in (0, 1, 2):
                    bf = m_f & (bins == b)
                    bu = m_u & (bins == b)
                    if int(bf.sum()) >= 2 and int(bu.sum()) >= 2:
                        d_isg_t.append(float(np.mean(s_isg[bf]) - np.mean(s_isg[bu])))
                        d_infl_t.append(float(np.mean(s_infl[bf]) - np.mean(s_infl[bu])))
                        w_t.append(int(bf.sum() + bu.sum()))
                isg_umi_diff = float(np.average(d_isg_t, weights=w_t)) if w_t else float("nan")
                infl_umi_diff = float(np.average(d_infl_t, weights=w_t)) if w_t else float("nan")
                rows.append({
                    "analysis": mode,
                    "ref_fold": "4D_FullHealthy",
                    "patient": pat,
                    "stratum": strat,
                    "flag_pct_all_pbmc": pat_flag_pct,
                    "n_flagged": int(m_f.sum()),
                    "n_unflagged": int(m_u.sum()),
                    "isg_flagged": float(np.mean(s_isg[m_f])),
                    "isg_unflagged": float(np.mean(s_isg[m_u])),
                    "isg_umi_strat_diff": isg_umi_diff,
                    "infl_flagged": float(np.mean(s_infl[m_f])),
                    "infl_unflagged": float(np.mean(s_infl[m_u])),
                    "infl_umi_strat_diff": infl_umi_diff,
                    "umi_med_flagged": float(np.median(s_umi[m_f])),
                    "umi_med_unflagged": float(np.median(s_umi[m_u])),
                    "mt_flagged": float(np.mean(s_mt[m_f])),
                    "mt_unflagged": float(np.mean(s_mt[m_u])),
                })

            # True doubly stratified (Lineage x UMI-tertile) across the 4 nucleated lineages (ZERO Simpson's paradox)
            d_isg_lu, d_infl_lu, w_lu = [], [], []
            m_nuc = mp & np.isin(s_lin, ["Myeloid", "T_cell", "NK_cell", "B_cell"])
            for lin_name in ("Myeloid", "T_cell", "NK_cell", "B_cell"):
                ml = mp & (s_lin == lin_name)
                if int(ml.sum()) < 6:
                    continue
                q33, q67 = np.quantile(s_umi[ml], [1.0 / 3.0, 2.0 / 3.0])
                bins = np.digitize(s_umi, [q33, q67])
                for b in (0, 1, 2):
                    bf = ml & fl_s & (bins == b)
                    bu = ml & (~fl_s) & (bins == b)
                    if int(bf.sum()) >= 2 and int(bu.sum()) >= 2:
                        d_isg_lu.append(float(np.mean(s_isg[bf]) - np.mean(s_isg[bu])))
                        d_infl_lu.append(float(np.mean(s_infl[bf]) - np.mean(s_infl[bu])))
                        w_lu.append(int(bf.sum() + bu.sum()))
            mf_n = m_nuc & fl_s
            mu_n = m_nuc & (~fl_s)
            rows.append({
                "analysis": mode,
                "ref_fold": "4D_FullHealthy",
                "patient": pat,
                "stratum": "Nucleated_LinUMI",
                "flag_pct_all_pbmc": float(np.mean(fl_s[m_nuc]) * 100.0),
                "n_flagged": int(mf_n.sum()),
                "n_unflagged": int(mu_n.sum()),
                "isg_flagged": float(np.mean(s_isg[mf_n])),
                "isg_unflagged": float(np.mean(s_isg[mu_n])),
                "isg_umi_strat_diff": float(np.average(d_isg_lu, weights=w_lu)) if w_lu else float("nan"),
                "infl_flagged": float(np.mean(s_infl[mf_n])),
                "infl_unflagged": float(np.mean(s_infl[mu_n])),
                "infl_umi_strat_diff": float(np.average(d_infl_lu, weights=w_lu)) if w_lu else float("nan"),
                "umi_med_flagged": float(np.median(s_umi[mf_n])),
                "umi_med_unflagged": float(np.median(s_umi[mu_n])),
                "mt_flagged": float(np.mean(s_mt[mf_n])),
                "mt_unflagged": float(np.mean(s_mt[mu_n])),
            })

    # (a2) Platelet- & low-UMI-filtered sensitivity (remove PPBP/PF4 > 1 and n_counts < 1000 from BOTH cohorts)
    h_clean = (~h_plt) & (h_umi >= 1000.0)
    s_clean = (~s_plt) & (s_umi >= 1000.0)
    for mode, mode_3d, Xh_c, Xs_c in [
        ("PlateletFiltered_Default_PCA", "PlateletFiltered_Matched3D_Default_PCA", coh_h.X_log[h_clean], coh_s.X_log[s_clean]),
        ("PlateletFiltered_Excluded_PCA", "PlateletFiltered_Matched3D_Excluded_PCA", coh_h.X_log[h_clean][:, keep_gene_idx], coh_s.X_log[s_clean][:, keep_gene_idx]),
    ]:
        # Outer Healthy LODO + matched 3-donor filtered Healthy reference projecting BOTH held-out Healthy & all 4 Severe
        h_d_c = coh_h.donors[h_clean]
        h_y_c = coh_h.cell_types[h_clean]
        s_d_c = coh_s.donors[s_clean]
        for hd_out in sorted(np.unique(h_d_c).tolist()):
            mr = h_d_c != hd_out
            mv = h_d_c == hd_out
            lc_h = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit_from_expression(Xh_c[mr], h_d_c[mr], h_y_c[mr], fac)
            _, _, fl_h_c = lc_h.score_and_flag_expression(Xh_c[mv])
            _, _, fl_s3_c = lc_h.score_and_flag_expression(Xs_c)
            qc_rows.append({
                "analysis": mode,
                "group": f"Healthy_LODO_{hd_out}",
                "n_cells": int(mv.sum()),
                "pct_myeloid": float("nan"), "pct_t_cell": float("nan"), "pct_nk_cell": float("nan"),
                "pct_b_cell": float("nan"), "pct_other": float("nan"), "pct_ppbp_pf4_pos": 0.0,
                "umi_median": float(np.median(h_umi[h_clean][mv])),
                "flag_rate_pct": float(np.mean(fl_h_c) * 100.0),
            })
            qc_rows.append({
                "analysis": mode_3d,
                "group": f"Healthy_LODO_{hd_out}",
                "n_cells": int(mv.sum()),
                "pct_myeloid": float("nan"), "pct_t_cell": float("nan"), "pct_nk_cell": float("nan"),
                "pct_b_cell": float("nan"), "pct_other": float("nan"), "pct_ppbp_pf4_pos": 0.0,
                "umi_median": float(np.median(h_umi[h_clean][mv])),
                "flag_rate_pct": float(np.mean(fl_h_c) * 100.0),
            })
            for pat in sorted(np.unique(s_d_c).tolist()):
                mp = s_d_c == pat
                qc_rows.append({
                    "analysis": mode_3d,
                    "group": f"Severe_Fold_{hd_out}_{pat}",
                    "n_cells": int(mp.sum()),
                    "pct_myeloid": float(np.mean(s_lin[s_clean][mp] == "Myeloid") * 100.0),
                    "pct_t_cell": float(np.mean(s_lin[s_clean][mp] == "T_cell") * 100.0),
                    "pct_nk_cell": float(np.mean(s_lin[s_clean][mp] == "NK_cell") * 100.0),
                    "pct_b_cell": float(np.mean(s_lin[s_clean][mp] == "B_cell") * 100.0),
                    "pct_other": float(np.mean(s_lin[s_clean][mp] == "Other") * 100.0),
                    "pct_ppbp_pf4_pos": 0.0,
                    "umi_median": float(np.median(s_umi[s_clean][mp])),
                    "flag_rate_pct": float(np.mean(fl_s3_c[mp]) * 100.0),
                })
        # 4D Healthy ref -> Clean Severe patients
        lc_4 = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit_from_expression(Xh_c, h_d_c, h_y_c, fac)
        _, _, fl_s_c = lc_4.score_and_flag_expression(Xs_c)
        for pat in sorted(np.unique(s_d_c).tolist()):
            mp = s_d_c == pat
            qc_rows.append({
                "analysis": mode,
                "group": f"Severe_Clean_{pat}",
                "n_cells": int(mp.sum()),
                "pct_myeloid": float(np.mean(s_lin[s_clean][mp] == "Myeloid") * 100.0),
                "pct_t_cell": float(np.mean(s_lin[s_clean][mp] == "T_cell") * 100.0),
                "pct_nk_cell": float(np.mean(s_lin[s_clean][mp] == "NK_cell") * 100.0),
                "pct_b_cell": float(np.mean(s_lin[s_clean][mp] == "B_cell") * 100.0),
                "pct_other": float(np.mean(s_lin[s_clean][mp] == "Other") * 100.0),
                "pct_ppbp_pf4_pos": 0.0,
                "umi_median": float(np.median(s_umi[s_clean][mp])),
                "flag_rate_pct": float(np.mean(fl_s_c[mp]) * 100.0),
            })

    # (b) Matched 3-donor Healthy reference sensitivity (4 leave-one-healthy-donor-out folds)
    for hd_out in sorted(np.unique(coh_h.donors).tolist()):
        m_ref = coh_h.donors != hd_out
        m_val = coh_h.donors == hd_out
        for mode, Xh_all, Xs_all in [
            ("Matched3D_Default_PCA", coh_h.X_log, coh_s.X_log),
            ("Matched3D_Excluded_PCA", coh_h.X_log[:, keep_gene_idx], coh_s.X_log[:, keep_gene_idx]),
        ]:
            lodo3 = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10).fit_from_expression(
                Xh_all[m_ref], coh_h.donors[m_ref], coh_h.cell_types[m_ref], fac
            )
            _, _, fl_h = lodo3.score_and_flag_expression(Xh_all[m_val])
            _, _, fl_s3 = lodo3.score_and_flag_expression(Xs_all)
            rows.append({
                "analysis": mode,
                "ref_fold": f"3D_drop_{hd_out}",
                "patient": hd_out,
                "stratum": "Healthy_HeldOut",
                "flag_pct_all_pbmc": float(np.mean(fl_h) * 100.0),
                "n_flagged": int(fl_h.sum()),
                "n_unflagged": int((~fl_h).sum()),
                "isg_flagged": float("nan"), "isg_unflagged": float("nan"), "isg_umi_strat_diff": float("nan"),
                "infl_flagged": float("nan"), "infl_unflagged": float("nan"), "infl_umi_strat_diff": float("nan"),
                "umi_med_flagged": float("nan"), "umi_med_unflagged": float("nan"),
                "mt_flagged": float("nan"), "mt_unflagged": float("nan"),
            })
            for pat in sorted(np.unique(coh_s.donors).tolist()):
                mp = coh_s.donors == pat
                rows.append({
                    "analysis": mode,
                    "ref_fold": f"3D_drop_{hd_out}",
                    "patient": pat,
                    "stratum": "Severe_Query",
                    "flag_pct_all_pbmc": float(np.mean(fl_s3[mp]) * 100.0),
                    "n_flagged": int((mp & fl_s3).sum()),
                    "n_unflagged": int((mp & (~fl_s3)).sum()),
                    "isg_flagged": float("nan"), "isg_unflagged": float("nan"), "isg_umi_strat_diff": float("nan"),
                    "infl_flagged": float("nan"), "infl_unflagged": float("nan"), "infl_umi_strat_diff": float("nan"),
                    "umi_med_flagged": float("nan"), "umi_med_unflagged": float("nan"),
                    "mt_flagged": float("nan"), "mt_unflagged": float("nan"),
                })

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "covid_rigorous_sensitivity.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(RESULTS_DIR / "covid_platelet_qc_audit.csv", index=False)
    print(f"[Module 2] COVID rigorous non-circular + LinxUMI + platelet-filtered check done ({len(rows)} + {len(qc_rows)} rows) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Module 3: Unadjusted Donor-Split Empirical Quantile (Dunn 2023 Pooling CDFs)
# ==============================================================================
def _split_emp_fold_worker(args: tuple) -> list[dict]:
    cohort_name, novel_ct, test_d, X_tr, d_tr, y_tr, X_te, y_te = args
    os.environ["OMP_NUM_THREADS"] = "1"
    is_nov = (y_te == novel_ct) if novel_ct is not None else np.zeros(y_te.size, dtype=bool)
    is_known = ~is_nov
    has_nov = bool(np.any(is_nov))
    n_d_ref = int(np.unique(d_tr).size)
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
    rows = []
    for variant, refit_full in [
        ("Split_Donor_Empirical_SameFit", False),
        ("Split_Donor_Empirical_FullRefit", True),
    ]:
        fprs, recs, qs = [], [], []
        d_cal = 0
        for sp_seed in (42, 43, 44):
            cal = SplitDonorCalibrator(
                "euclidean_knn", k=15, alpha=0.10, cal_fraction=0.50, seed=sp_seed, finite_sample_adjust=False
            ).fit_from_expression(X_tr, d_tr, y_tr, fac, refit_full_after_cal=refit_full)
            _, _, fl = cal.score_and_flag_expression(X_te)
            fprs.append(float(np.mean(fl[is_known]) * 100.0))
            recs.append(float(np.mean(fl[is_nov]) * 100.0) if has_nov else float("nan"))
            qs.append(float(cal.threshold_))
            d_cal = int(cal.d_cal_)
        rows.append({
            "cohort": cohort_name,
            "novel_ct": novel_ct or "None",
            "test_donor": test_d,
            "n_ref_donors": n_d_ref,
            "d_cal": d_cal,
            "method": variant,
            "threshold": float(np.mean(qs)),
            "fpr_pct": float(np.mean(fprs)),
            "novel_rec_pct": float(np.mean(recs)) if has_nov else float("nan"),
        })
    return rows


def run_donor_split_empirical(cohorts: list[tuple[MultiDonorCohort, str | None]]) -> None:
    t0 = time.perf_counter()
    jobs = []
    for coh, nct in cohorts:
        for td, tr_m, te_m in iter_lodo_folds(coh, novel_cell_type=nct):
            jobs.append((
                coh.name, nct, td,
                coh.X_log[tr_m], coh.donors[tr_m], coh.cell_types[tr_m],
                coh.X_log[te_m], coh.cell_types[te_m],
            ))
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for rr in pool.map(_split_emp_fold_worker, jobs):
            rows.extend(rr)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "donor_split_empirical_check.csv", index=False)
    print(f"[Module 3] Unadjusted donor-split empirical quantile done ({len(rows)} rows) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Module 4: Real-Atlas Donor Imbalance Stress Test (P1-A)
# ==============================================================================
def run_donor_imbalance_stress(kang: MultiDonorCohort, hca: MultiDonorCohort) -> None:
    t0 = time.perf_counter()
    rows: list[dict] = []
    for coh, base_per_d, mults in [
        (kang, 60, [1, 2, 5, 10]),
        (hca, 50, [1, 2, 5, 10]),
    ]:
        # Pick 4 outer test donors; hold donor identities fixed and vary 1 reference donor's cell count
        folds = list(iter_lodo_folds(coh, novel_cell_type=None))[:4]
        for fi, (td, tr_m, te_m) in enumerate(folds):
            X_tr_all, d_tr_all = coh.X_log[tr_m], coh.donors[tr_m]
            X_te = coh.X_log[te_m]
            # Fit a single fixed outer-fold PCA basis so geometry stays fixed across imbalance ratios
            emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
            Z_tr_all = np.asarray(emb.fit_transform(X_tr_all, d_tr_all), dtype=np.float64)
            Z_te = np.asarray(emb.transform(X_te), dtype=np.float64)

            vc = pd.Series(d_tr_all).value_counts()
            elig_donors = sorted(vc[vc >= base_per_d].index.tolist())
            rich_donors = [d for d in elig_donors if int(vc[d]) >= base_per_d * max(mults)]
            if not rich_donors or len(elig_donors) < 5:
                continue
            target_d = rich_donors[0]
            other_donors = [d for d in elig_donors if d != target_d]

            for seed_i in range(3):
                rng = np.random.default_rng(9000 + fi * 31 + seed_i)
                # Fix base sample of non-target donors across all multipliers
                other_idx = np.concatenate([
                    rng.choice(np.where(d_tr_all == d)[0], size=base_per_d, replace=False)
                    for d in other_donors
                ])
                target_pool = rng.permutation(np.where(d_tr_all == target_d)[0])

                base_deff_pass = None
                base_lisi_pass = None
                base_bal_pass = None

                for mult in mults:
                    sel = np.concatenate([other_idx, target_pool[: base_per_d * mult]])
                    Z_sub = Z_tr_all[sel]
                    d_sub = d_tr_all[sel]

                    # 1. Standard pooled k_bw=50 graph -> D_eff, unique donors, top-1 share
                    d50, i50 = _fast_topk_euclidean(Z_te, Z_sub, 50, use_gpu=False)
                    deff, top_sh, _ = _compute_deff_from_graph(d50, i50, d_sub)
                    d_nbrs = d_sub[i50]
                    uniq_cnt = np.array([np.unique(row).size for row in d_nbrs], dtype=float)

                    # 2. Official harmonypy donor-iLISI (perplexity=30, k=90)
                    d90, i90 = _fast_topk_euclidean(Z_te, Z_sub, min(90, Z_sub.shape[0]), use_gpu=False)
                    lisi30 = _compute_lisi_from_graph(d90, i90, d_sub, perplexity=30.0)

                    # 3. Donor-balanced k-NN reference (subsample every donor to base_per_d before kNN)
                    bal_sel = np.concatenate([
                        np.where(d_sub == d)[0][:base_per_d]
                        for d in sorted(np.unique(d_sub).tolist())
                    ])
                    d50_b, i50_b = _fast_topk_euclidean(Z_te, Z_sub[bal_sel], 50, use_gpu=False)
                    deff_bal, _, _ = _compute_deff_from_graph(d50_b, i50_b, d_sub[bal_sel])

                    p_deff = deff >= 2.0
                    p_lisi = lisi30 >= 2.0
                    p_bal = deff_bal >= 2.0
                    if mult == 1:
                        base_deff_pass = p_deff
                        base_lisi_pass = p_lisi
                        base_bal_pass = p_bal

                    rows.append({
                        "cohort": coh.name,
                        "test_donor": td,
                        "seed": seed_i,
                        "n_ref_donors": len(elig_donors),
                        "imbalance_mult": mult,
                        "target_global_share_pct": float(mult / (len(other_donors) + mult) * 100.0),
                        "mean_deff": float(np.mean(deff)),
                        "mean_lisi30": float(np.mean(lisi30)),
                        "mean_deff_balanced": float(np.mean(deff_bal)),
                        "mean_unique_donors_k50": float(np.mean(uniq_cnt)),
                        "mean_top1_share_pct": float(np.mean(top_sh) * 100.0),
                        "pct_deff_lt2": float(np.mean(~p_deff) * 100.0),
                        "pct_lisi30_lt2": float(np.mean(~p_lisi) * 100.0),
                        "deff_gate_flip_pct": float(np.mean(p_deff != base_deff_pass) * 100.0),
                        "lisi30_gate_flip_pct": float(np.mean(p_lisi != base_lisi_pass) * 100.0),
                        "balanced_gate_flip_pct": float(np.mean(p_bal != base_bal_pass) * 100.0),
                    })

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "donor_imbalance_stress.csv", index=False)
    print(f"[Module 4] Donor imbalance stress test done ({len(rows)} rows) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Module 5: Matched-Graph Fixed-Index Timing Across ALL Outer Folds (m1)
# Compares closed-form adaptive-median D_eff vs. vectorized NumPy perplexity LISI
# (same-language algorithmic contrast) vs. official harmonypy pure-Python LISI.
# ==============================================================================
def run_matched_graph_lisi_timing(cohorts: list[MultiDonorCohort]) -> None:
    t0 = time.perf_counter()
    rows: list[dict] = []
    for coh in cohorts:
        for td, tr_m, te_m in iter_lodo_folds(coh, novel_cell_type=None):
            emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
            Z_tr = np.asarray(emb.fit_transform(coh.X_log[tr_m], coh.donors[tr_m]), dtype=np.float64)
            Z_te = np.asarray(emb.transform(coh.X_log[te_m]), dtype=np.float64)
            d_tr = coh.donors[tr_m]

            for k_graph, perp in [(50, 15.0), (90, 30.0)]:
                # Warmup & verify exact parity between vectorized NumPy LISI and official harmonypy
                dists, idxs = _fast_topk_euclidean(Z_te, Z_tr, k_graph, use_gpu=False)
                _ = _compute_deff_from_graph(dists, idxs, d_tr)
                lisi_vec = _compute_lisi_vectorized_numpy(dists, idxs, d_tr, perplexity=perp)
                lisi_hm = _compute_lisi_from_graph(dists, idxs, d_tr, perplexity=perp)
                max_vec_diff = float(np.max(np.abs(lisi_vec - lisi_hm)))

                t_knn_runs, t_ds_runs, t_vec_runs, t_hm_runs = [], [], [], []
                for _ in range(3):
                    tk0 = time.perf_counter()
                    dists, idxs = _fast_topk_euclidean(Z_te, Z_tr, k_graph, use_gpu=False)
                    t_knn_runs.append((time.perf_counter() - tk0) * 1000.0)

                    td0 = time.perf_counter()
                    deff, _, _ = _compute_deff_from_graph(dists, idxs, d_tr)
                    t_ds_runs.append((time.perf_counter() - td0) * 1000.0)

                    tv0 = time.perf_counter()
                    lisi_vec = _compute_lisi_vectorized_numpy(dists, idxs, d_tr, perplexity=perp)
                    t_vec_runs.append((time.perf_counter() - tv0) * 1000.0)

                    tl0 = time.perf_counter()
                    lisi_hm = _compute_lisi_from_graph(dists, idxs, d_tr, perplexity=perp)
                    t_hm_runs.append((time.perf_counter() - tl0) * 1000.0)

                med_knn = float(np.median(t_knn_runs))
                med_ds = float(np.median(t_ds_runs))
                med_vec = float(np.median(t_vec_runs))
                med_hm = float(np.median(t_hm_runs))
                rows.append({
                    "cohort": coh.name,
                    "test_donor": td,
                    "n_ref": int(Z_tr.shape[0]),
                    "n_query": int(Z_te.shape[0]),
                    "k_graph": k_graph,
                    "perplexity": perp,
                    "knn_ms": round(med_knn, 2),
                    "deff_kernel_ms": round(med_ds, 2),
                    "lisi_vec_kernel_ms": round(med_vec, 2),
                    "lisi_kernel_ms": round(med_hm, 2),
                    "deff_e2e_ms": round(med_knn + med_ds, 2),
                    "lisi_vec_e2e_ms": round(med_knn + med_vec, 2),
                    "lisi_e2e_ms": round(med_knn + med_hm, 2),
                    "vec_kernel_speedup": round(med_vec / max(med_ds, 1e-6), 2),
                    "vec_e2e_speedup": round((med_knn + med_vec) / max(med_knn + med_ds, 1e-6), 2),
                    "kernel_speedup": round(med_hm / max(med_ds, 1e-6), 1),
                    "e2e_speedup": round((med_knn + med_hm) / max(med_knn + med_ds, 1e-6), 2),
                    "vec_vs_hm_max_abs_diff": round(max_vec_diff, 8),
                    "spearman_rho": round(float(spearmanr(deff, lisi_hm).statistic), 4),
                    "agree_lt2_pct": round(float(np.mean((deff < 2.0) == (lisi_hm < 2.0)) * 100.0), 2),
                })

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "lisi_matched_graph_timing.csv", index=False)
    print(f"[Module 5] All-fold matched-graph + vectorized NumPy LISI timing done ({len(rows)} rows) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Module 6: Real HCA Heart Nuclei Exact LODO vs Donor-Grouped K-Fold CV (P1-C)
# ==============================================================================
def _hca_kfold_worker(args: tuple) -> list[dict]:
    test_d, X_tr, d_tr, y_tr, X_te, y_te = args
    os.environ["OMP_NUM_THREADS"] = "1"
    is_nov = y_te == "Atrial_Cardiomyocyte"
    is_known = ~is_nov
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
    rows = []
    for label, max_folds in [("Exact_LODO_13fold", None), ("Grouped_K7", 7), ("Grouped_K5", 5)]:
        t0 = time.perf_counter()
        cal = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10, max_folds=max_folds).fit_from_expression(
            X_tr, d_tr, y_tr, fac
        )
        _, _, fl = cal.score_and_flag_expression(X_te)
        elapsed_s = time.perf_counter() - t0
        rows.append({
            "cohort": "HCA_Heart_Nuclei",
            "test_donor": test_d,
            "cv_scheme": label,
            "n_folds_used": int(cal.n_folds_used_),
            "threshold": float(cal.threshold_),
            "fpr_pct": float(np.mean(fl[is_known]) * 100.0),
            "novel_rec_pct": float(np.mean(fl[is_nov]) * 100.0),
            "wall_sec": round(elapsed_s, 2),
        })
    return rows


def run_hca_kfold_vs_lodo(hca: MultiDonorCohort) -> None:
    t0 = time.perf_counter()
    jobs = [
        (td, hca.X_log[tr_m], hca.donors[tr_m], hca.cell_types[tr_m], hca.X_log[te_m], hca.cell_types[te_m])
        for td, tr_m, te_m in iter_lodo_folds(hca, novel_cell_type="Atrial_Cardiomyocyte")
    ]
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for rr in pool.map(_hca_kfold_worker, jobs):
            rows.extend(rr)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "hca_kfold_vs_lodo.csv", index=False)
    print(f"[Module 6] HCA Exact LODO vs K-fold CV done ({len(rows)} rows) in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# Module 7: Complete 38-Donor Manifest & Simulation Slope 95% CI
# ==============================================================================
def run_manifest_and_sim_ci(
    baron: MultiDonorCohort,
    hca_full: MultiDonorCohort,
    hca_nuc: MultiDonorCohort,
    lee_h: MultiDonorCohort,
    lee_m: MultiDonorCohort,
    lee_s: MultiDonorCohort,
    kang: MultiDonorCohort,
) -> None:
    m_rows = []
    for cname, coh in [
        ("Baron_Pancreas", baron),
        ("HCA_Heart_Full", hca_full),
        ("HCA_Heart_Nuclei", hca_nuc),
        ("Lee2020_Healthy_PBMC", lee_h),
        ("Lee2020_Mild_PBMC", lee_m),
        ("Lee2020_Severe_COVID19", lee_s),
        ("Kang_PBMC_Control", kang),
    ]:
        for d in sorted(np.unique(coh.donors).tolist()):
            md = coh.donors == d
            extra = ""
            if "cell_source" in coh.meta.columns and "version" in coh.meta.columns:
                srcs = sorted(coh.meta.loc[md, "cell_source"].astype(str).unique().tolist())
                vers = sorted(coh.meta.loc[md, "version"].astype(str).unique().tolist())
                extra = f"{'/'.join(srcs)} ({'/'.join(vers)})"
            elif "severity" in coh.meta.columns:
                sevs = sorted(coh.meta.loc[md, "severity"].astype(str).unique().tolist())
                extra = "/".join(sevs)
            m_rows.append({
                "cohort": cname,
                "donor_id": d,
                "n_cells": int(md.sum()),
                "n_genes": int(coh.X_log.shape[1]),
                "metadata_note": extra,
            })
    pd.DataFrame(m_rows).to_csv(RESULTS_DIR / "donor_manifest_all_cohorts.csv", index=False)

    # Compute exact per-seed OLS log-log slopes + 95% t-CI from manifold_shift_simulation.csv
    df_sim = pd.read_csv(RESULTS_DIR / "manifold_shift_simulation.csv")
    sim0 = df_sim[df_sim["shift_ratio"] == 0.0]
    ci_rows = []
    for col, label in [("q90_noiseless", "Noiseless_m3"), ("q90_noisy", "Noisy_sigma0p04")]:
        slopes = []
        for _, grp in sim0.groupby("seed"):
            lx = np.log(grp["N_ref"].to_numpy(dtype=float))
            ly = np.log(grp[col].to_numpy(dtype=float))
            slopes.append(float(np.polyfit(lx, ly, 1)[0]))
        arr = np.asarray(slopes, dtype=float)
        mean_s = float(np.mean(arr))
        sd_s = float(np.std(arr, ddof=1))
        se_s = sd_s / np.sqrt(arr.size)
        half = float(student_t.ppf(0.975, df=arr.size - 1) * se_s)
        ci_rows.append({
            "regime": label,
            "n_seeds": int(arr.size),
            "n_ref_min": int(sim0["N_ref"].min()),
            "n_ref_max": int(sim0["N_ref"].max()),
            "slope_mean": round(mean_s, 4),
            "slope_sd": round(sd_s, 4),
            "ci95_low": round(mean_s - half, 4),
            "ci95_high": round(mean_s + half, 4),
            "theory_slope": round(-1.0 / 3.0, 4),
        })
    pd.DataFrame(ci_rows).to_csv(RESULTS_DIR / "simulation_slope_ci.csv", index=False)
    print(f"[Module 7] Donor manifest ({len(m_rows)} rows) and simulation slope CIs saved.")


# ==============================================================================
# Module 8 (M1): D_eff vs. Anomaly-Score Coupling & Support-Conditional LODO
# ==============================================================================
def _coupling_fold_worker(args: tuple) -> tuple[dict, list[dict]]:
    cohort_name, novel_ct, test_d, X_tr, d_tr, y_tr, X_te, y_te = args
    os.environ["OMP_NUM_THREADS"] = "1"
    k_score, k_bw, alpha = 15, 50, 0.10
    is_nov = (y_te == novel_ct) if novel_ct is not None else np.zeros(y_te.size, dtype=bool)
    is_known = ~is_nov
    has_nov = bool(np.any(is_nov))
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)

    uniq_d = sorted(np.unique(d_tr).tolist())
    n_d = len(uniq_d)
    n_tr = X_tr.shape[0]
    s_lodo = np.empty(n_tr, dtype=np.float64)
    w_lodo = np.empty(n_tr, dtype=np.float64)
    deff_in = np.empty(n_tr, dtype=np.float64)

    for d_id in uniq_d:
        m_val = d_tr == d_id
        m_in = ~m_val
        emb_in = fac()
        Z_in_tr = np.asarray(emb_in.fit_transform(X_tr[m_in], d_tr[m_in]), dtype=np.float64)
        Z_in_val = np.asarray(emb_in.transform(X_tr[m_val]), dtype=np.float64)
        d50_in, i50_in = _fast_topk_euclidean(Z_in_val, Z_in_tr, min(k_bw, Z_in_tr.shape[0]), use_gpu=False)
        s_lodo[m_val] = np.mean(d50_in[:, :k_score], axis=1)
        w_lodo[m_val] = 1.0 / (n_d * int(m_val.sum()))
        de_in, _, _ = _compute_deff_from_graph(d50_in, i50_in, d_tr[m_in])
        deff_in[m_val] = de_in

    q_marg = weighted_upper_quantile(s_lodo, w_lodo, 1.0 - alpha)

    emb_full = fac()
    Z_tr = np.asarray(emb_full.fit_transform(X_tr, d_tr), dtype=np.float64)
    Z_te = np.asarray(emb_full.transform(X_te), dtype=np.float64)
    d50_te, i50_te = _fast_topk_euclidean(Z_te, Z_tr, min(k_bw, Z_tr.shape[0]), use_gpu=False)
    sc_te = np.mean(d50_te[:, :k_score], axis=1)
    deff_te, _, _ = _compute_deff_from_graph(d50_te, i50_te, d_tr)

    rho_known = float(spearmanr(deff_te[is_known], sc_te[is_known]).statistic)
    lodo_fpr = float(np.mean(sc_te[is_known] > q_marg) * 100.0)
    sup2_k = is_known & (deff_te >= 2.0)
    sup2_fpr = float(np.mean(sc_te[sup2_k] > q_marg) * 100.0) if np.any(sup2_k) else float("nan")

    coup_row = {
        "cohort": cohort_name,
        "novel_ct": novel_ct or "None",
        "test_donor": test_d,
        "n_ref_donors": n_d,
        "spearman_deff_score_known": rho_known,
        "mean_deff_known": float(np.mean(deff_te[is_known])),
        "mean_deff_novel": float(np.mean(deff_te[is_nov])) if has_nov else float("nan"),
        "lodo_fpr_pct": lodo_fpr,
        "sup2_fpr_pct": sup2_fpr,
        "sup2_gt_lodo": int(np.isfinite(sup2_fpr) and (sup2_fpr > lodo_fpr + 1e-12)),
    }

    cond_rows: list[dict] = []
    for tau_d in (1.5, 2.0):
        m_sup_in = deff_in >= tau_d
        # Donors with at least 1 inner-validation cell passing tau_d
        pass_donors = [d for d in uniq_d if int(np.sum((d_tr == d) & m_sup_in)) >= 1]
        sup_te_k = is_known & (deff_te >= tau_d)
        sup_te_n = is_nov & (deff_te >= tau_d)
        marg_sup_fpr = float(np.mean(sc_te[sup_te_k] > q_marg) * 100.0) if np.any(sup_te_k) else float("nan")
        marg_q2_rec = float(np.sum((sc_te > q_marg) & sup_te_n) / max(int(is_nov.sum()), 1) * 100.0) if has_nov else float("nan")
        if len(pass_donors) >= 2:
            s_c = s_lodo[m_sup_in]
            d_c = d_tr[m_sup_in]
            w_c = np.empty(s_c.size, dtype=np.float64)
            for d_id in pass_donors:
                md = d_c == d_id
                w_c[md] = 1.0 / (len(pass_donors) * int(md.sum()))
            q_cond = weighted_upper_quantile(s_c, w_c, 1.0 - alpha)
            cond_sup_fpr = float(np.mean(sc_te[sup_te_k] > q_cond) * 100.0) if np.any(sup_te_k) else float("nan")
            cond_q2_rec = float(np.sum((sc_te > q_cond) & sup_te_n) / max(int(is_nov.sum()), 1) * 100.0) if has_nov else float("nan")
            feasible = 1
        else:
            q_cond = float("nan")
            cond_sup_fpr = float("nan")
            cond_q2_rec = float("nan")
            feasible = 0
        cond_rows.append({
            "cohort": cohort_name,
            "novel_ct": novel_ct or "None",
            "test_donor": test_d,
            "tau_d": tau_d,
            "n_ref_donors": n_d,
            "n_inner_pass_donors": len(pass_donors),
            "n_inner_elig_cells": int(m_sup_in.sum()),
            "n_inner_total_cells": int(m_sup_in.size),
            "n_outer_elig_known": int(sup_te_k.sum()),
            "n_outer_total_known": int(is_known.sum()),
            "n_outer_elig_nov": int(sup_te_n.sum()),
            "feasible": feasible,
            "q_marginal": float(q_marg),
            "q_conditional": float(q_cond),
            "marg_sup_fpr_pct": marg_sup_fpr,
            "cond_sup_fpr_pct": cond_sup_fpr,
            "marg_q2_rec_pct": marg_q2_rec,
            "cond_q2_rec_pct": cond_q2_rec,
        })
    return coup_row, cond_rows


def run_deff_distance_coupling_and_cond_lodo(cohorts: list[tuple[MultiDonorCohort, str | None]]) -> None:
    import gc

    t0 = time.perf_counter()
    coup_rows, cond_rows = [], []
    for coh, nct in cohorts:
        jobs = [
            (
                coh.name, nct, td,
                coh.X_log[tr_m], coh.donors[tr_m], coh.cell_types[tr_m],
                coh.X_log[te_m], coh.cell_types[te_m],
            )
            for td, tr_m, te_m in iter_lodo_folds(coh, novel_cell_type=nct)
        ]
        n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=240, max_cap=8)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for cr, cdr in pool.map(_coupling_fold_worker, jobs):
                coup_rows.append(cr)
                cond_rows.extend(cdr)
        del jobs
        gc.collect()
    pd.DataFrame(coup_rows).to_csv(RESULTS_DIR / "deff_distance_coupling.csv", index=False)
    pd.DataFrame(cond_rows).to_csv(RESULTS_DIR / "support_conditional_lodo.csv", index=False)
    print(f"[Module 8] D_eff-distance coupling & support-conditional LODO done ({len(coup_rows)} folds) in {time.perf_counter() - t0:.1f}s", flush=True)


# ==============================================================================
# Module 9 (m3): HCA Finite-Sample Adjusted LODO (u = 14/13 * 0.9 = 0.9692)
# ==============================================================================
def _hca_fs_worker(args: tuple) -> dict:
    test_d, X_tr, d_tr, y_tr, X_te, y_te = args
    os.environ["OMP_NUM_THREADS"] = "1"
    is_nov = y_te == "Atrial_Cardiomyocyte"
    is_known = ~is_nov
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
    cal = LODODonorCalibrator("euclidean_knn", k=15, alpha=0.10, finite_sample_adjust=False).fit_from_expression(
        X_tr, d_tr, y_tr, fac
    )
    Zq, sc, fl_unadj = cal.score_and_flag_expression(X_te)
    d_ref = cal.n_donors_
    u_adj = float((d_ref + 1.0) / d_ref * 0.90)
    q_adj = weighted_upper_quantile(cal.s_cal_, cal.weights_, u_adj)
    fl_adj = sc > q_adj
    return {
        "cohort": "HCA_Heart_Nuclei",
        "test_donor": test_d,
        "n_ref_donors": d_ref,
        "u_adjusted": round(u_adj, 5),
        "q_unadj": float(cal.threshold_),
        "q_adj": float(q_adj),
        "unadj_fpr_pct": float(np.mean(fl_unadj[is_known]) * 100.0),
        "adj_fpr_pct": float(np.mean(fl_adj[is_known]) * 100.0),
        "unadj_rec_pct": float(np.mean(fl_unadj[is_nov]) * 100.0),
        "adj_rec_pct": float(np.mean(fl_adj[is_nov]) * 100.0),
    }


def run_hca_finite_sample_lodo(hca: MultiDonorCohort) -> None:
    t0 = time.perf_counter()
    jobs = [
        (td, hca.X_log[tr_m], hca.donors[tr_m], hca.cell_types[tr_m], hca.X_log[te_m], hca.cell_types[te_m])
        for td, tr_m, te_m in iter_lodo_folds(hca, novel_cell_type="Atrial_Cardiomyocyte")
    ]
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        rows = list(pool.map(_hca_fs_worker, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "hca_finite_sample_lodo.csv", index=False)
    print(f"[Module 9] HCA finite-sample adjusted LODO done (FPR {df['adj_fpr_pct'].mean():.2f}%, Rec {df['adj_rec_pct'].mean():.2f}%) in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset: deploy,covid,split_emp,imbalance,timing,kfold,manifest,coupling,hca_fs (or all)",
    )
    args = parser.parse_args()
    sel = set(x.strip() for x in args.only.split(",")) if args.only != "all" else {
        "deploy", "covid", "split_emp", "imbalance", "timing", "kfold", "manifest", "coupling", "hca_fs"
    }

    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Loading cleanly stratified cohorts for Suite 7 (modules={sorted(sel)}) ===", flush=True)
    baron = load_baron_pancreas() if sel & {"deploy", "split_emp", "timing", "manifest", "coupling"} else None
    hca_nuc = load_hca_heart(nuclei_only=True) if sel & {"deploy", "split_emp", "imbalance", "kfold", "manifest", "coupling", "hca_fs"} else None
    hca_full = load_hca_heart(nuclei_only=False) if sel & {"timing", "manifest"} else None
    lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000) if sel & {"covid", "split_emp", "timing", "manifest", "coupling"} else None
    lee_m = load_lee2020_pbmc(condition="COVID-19", severity_contains="mild", min_cells_per_donor=1000) if sel & {"split_emp", "manifest", "coupling"} else None
    lee_s = load_lee2020_pbmc(condition="COVID-19", severity_contains="severe", min_cells_per_donor=1000) if sel & {"covid", "manifest"} else None
    kang = load_kang_pbmc(control_only=True) if sel & {"deploy", "split_emp", "imbalance", "timing", "manifest", "coupling"} else None

    if "deploy" in sel:
        run_four_quadrant_deployment([
            (baron, "ductal"),
            (hca_nuc, "Atrial_Cardiomyocyte"),
            (hca_nuc, "Myeloid"),
            (kang, "B"),
        ])
    if "covid" in sel:
        run_covid_rigorous_sensitivity(lee_h, lee_s)
    if "split_emp" in sel:
        run_donor_split_empirical([
            (baron, "ductal"),
            (hca_nuc, "Atrial_Cardiomyocyte"),
            (lee_h, None),
            (lee_m, None),
            (kang, "B"),
        ])
    if "imbalance" in sel:
        run_donor_imbalance_stress(kang, hca_nuc)
    if "timing" in sel:
        run_matched_graph_lisi_timing([baron, hca_full, lee_h, kang])
    if "kfold" in sel:
        run_hca_kfold_vs_lodo(hca_nuc)
    if "manifest" in sel:
        run_manifest_and_sim_ci(baron, hca_full, hca_nuc, lee_h, lee_m, lee_s, kang)
    if "coupling" in sel:
        run_deff_distance_coupling_and_cond_lodo([
            (baron, "ductal"),
            (hca_nuc, "Atrial_Cardiomyocyte"),
            (hca_nuc, "Myeloid"),
            (lee_h, None),
            (lee_m, None),
            (kang, "B"),
        ])
    if "hca_fs" in sel:
        run_hca_finite_sample_lodo(hca_nuc)
    print(f"\n[DONE] Suite 7 finished in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
