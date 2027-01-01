"""Suite 1: Strict without-replacement Single-Donor Scaling Paradox, Arm A/B causal dissection,
3-detector invariance (with exact closed-form LOO Mahalanobis), and tissue-matched PBMC contrast
across 5 cleanly stratified human cohorts (Baron 4D pancreas, HCA 14D heart nuclei, Lee2020 4D
healthy separate-lane PBMC, Lee2020 4D mild separate-lane PBMC, and Kang 8D single-lane multiplexed
PBMC control — 34 cleanly stratified human donors total).

Design features:
  - Severity-stratified Lee2020 Healthy (4D) & Mild (4D) PBMC cohorts (zero disease-severity confounding).
  - Exact finite-sample conformal order statistic (`method="inverted_cdf"`, zero off-by-one).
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
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.calibration import CellLevelCalibrator, conformal_upper_quantile
from donorsupport.data import (
    MultiDonorCohort,
    iter_lodo_folds,
    load_baron_pancreas,
    load_hca_heart,
    load_kang_pbmc,
    load_lee2020_pbmc,
    sample_without_replacement_by_donor,
)
from donorsupport.detectors import make_detector
from donorsupport.embeddings import UnintegratedPCAEmbedder, optimal_cpu_workers

RESULTS_DIR = REPO_ROOT / "results"


def _precompute_lodo_embeddings(
    cohort: MultiDonorCohort,
    novel_ct: str | None,
    n_hvg: int = 1500,
    n_pcs: int = 30,
) -> list[dict]:
    """Fit donor-isolated outer-fold 30D PCA strictly on reference donors."""
    folds = []
    for test_d, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=novel_ct):
        emb = UnintegratedPCAEmbedder(n_hvg=n_hvg, n_pcs=n_pcs, standardize=True, seed=42)
        Z_tr = emb.fit_transform(cohort.X_log[tr_m])
        Z_te = emb.transform(cohort.X_log[te_m])
        y_te = cohort.cell_types[te_m]
        is_nov = (y_te == novel_ct) if novel_ct is not None else np.zeros(y_te.size, dtype=bool)
        folds.append({
            "test_donor": test_d,
            "Z_tr": Z_tr,
            "d_tr": cohort.donors[tr_m],
            "y_tr": cohort.cell_types[tr_m],
            "Z_te": Z_te,
            "y_te": y_te,
            "is_nov_te": is_nov,
        })
    return folds


def _scaling_fold_worker(args: tuple) -> list[dict]:
    cohort_name, fold, d_levels, n_levels, detectors, n_repeats, max_combos, alpha, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    d_tr = fold["d_tr"]
    Z_tr = fold["Z_tr"]
    y_tr = fold["y_tr"]
    Z_te = fold["Z_te"]
    is_nov = fold["is_nov_te"]
    has_both = bool(np.any(is_nov) and np.any(~is_nov))
    uniq_tr = sorted(np.unique(d_tr).tolist())
    max_d = max(d_levels)
    max_n = max(n_levels)

    for D_ref in d_levels:
        # Lock eligible donors at max_n so Low-N, Mid-N, and High-N average over the EXACT same donors!
        per_d_max = int(np.ceil(max_n / D_ref))
        elig = [d for d in uniq_tr if int(np.sum(d_tr == d)) >= per_d_max]
        if len(elig) < D_ref:
            continue
        if D_ref == 1:
            combos = [[d] for d in elig]
        elif D_ref == len(elig):
            combos = [elig]
        else:
            combos = [sorted(rng.choice(elig, size=D_ref, replace=False).tolist()) for _ in range(min(max_combos, len(elig)))]

        for N_ref in n_levels:
            for c_idx, comb in enumerate(combos):
                for rep in range(n_repeats):
                    sel = sample_without_replacement_by_donor(d_tr, comb, N_ref, rng)
                    Zr = Z_tr[sel]
                    yr = y_tr[sel]
                    for det_name in detectors:
                        if det_name != "euclidean_knn" and D_ref not in (1, max_d):
                            continue
                        cal = CellLevelCalibrator(det_name, k=15, alpha=alpha).fit(Zr, yr)
                        s_te, fl_te = cal.score_and_flag(Z_te)
                        fpr = float(np.mean(fl_te[~is_nov]) * 100.0)
                        auroc = float(roc_auc_score(is_nov.astype(int), s_te) * 100.0) if has_both else float("nan")
                        nov_rec = float(np.mean(fl_te[is_nov]) * 100.0) if np.any(is_nov) else float("nan")
                        rows.append({
                            "cohort": cohort_name,
                            "test_donor": fold["test_donor"],
                            "detector": det_name,
                            "D_ref": D_ref,
                            "N_ref": N_ref,
                            "combo_id": c_idx,
                            "rep": rep,
                            "q90": float(cal.threshold_),
                            "fpr_known_to_novel_pct": fpr,
                            "novel_recall_pct": nov_rec,
                            "auroc_pct": auroc,
                        })
    return rows


def run_scaling_and_detectors(
    cohort_name: str,
    folds: list[dict],
    d_levels: list[int],
    n_levels: list[int],
    detectors: tuple[str, ...] = ("euclidean_knn", "cosine_knn", "diag_mahalanobis"),
    n_repeats: int = 5,
    max_combos: int = 8,
    alpha: float = 0.10,
    seed: int = 42,
) -> list[dict]:
    t_s = time.perf_counter()
    jobs = [
        (cohort_name, fold, d_levels, n_levels, detectors, n_repeats, max_combos, alpha, seed + i * 17)
        for i, fold in enumerate(folds)
    ]
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=220, max_cap=10)
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_scaling_fold_worker, jobs):
            rows.extend(res)
    print(f"[suite1] {cohort_name} scaling ({len(rows)} rows) done in {time.perf_counter() - t_s:.1f}s", flush=True)
    return rows


def _dissect_fold_worker(args: tuple) -> list[dict]:
    cohort_name, fold, arm_a_specs, arm_b_specs, n_repeats, alpha, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    d_tr = fold["d_tr"]
    Z_tr = fold["Z_tr"]
    Z_te_known = fold["Z_te"][~fold["is_nov_te"]]

    # Lock eligible donor pool at the global max(n_ref + n_cal) across both arms!
    max_req = max(nr + nc for nr, nc in arm_a_specs + arm_b_specs)
    elig = [d for d in sorted(np.unique(d_tr).tolist()) if int(np.sum(d_tr == d)) >= max_req]

    for arm_name, specs in [("ArmA_Geometry", arm_a_specs), ("ArmB_Calibration", arm_b_specs)]:
        for n_ref, n_cal in specs:
            for sd in elig:
                pool = np.where(d_tr == sd)[0]
                for rep in range(n_repeats):
                    perm = rng.permutation(pool)
                    Z_ref = Z_tr[perm[:n_ref]]
                    Z_cal = Z_tr[perm[n_ref : n_ref + n_cal]]
                    det = make_detector("euclidean_knn", k=15).fit(Z_ref)
                    s_cal = det.score(Z_cal, exclude_self=False)
                    s_te = det.score(Z_te_known, exclude_self=False)
                    # Exact finite-sample conformal order statistic ceil((1-alpha)*(n_cal+1)) (inverted_cdf)
                    q_thr = conformal_upper_quantile(s_cal, alpha)
                    if not np.isfinite(q_thr):
                        q_thr = float(np.max(s_cal))
                    fpr = float(np.mean(s_te > q_thr) * 100.0)
                    rows.append({
                        "cohort": cohort_name,
                        "test_donor": fold["test_donor"],
                        "ref_donor": sd,
                        "arm": arm_name,
                        "n_ref": n_ref,
                        "n_cal": n_cal,
                        "rep": rep,
                        "q90": q_thr,
                        "fpr_known_to_novel_pct": fpr,
                    })
    return rows


def run_two_arm_dissection(
    cohort_name: str,
    folds: list[dict],
    arm_a_specs: list[tuple[int, int]],
    arm_b_specs: list[tuple[int, int]],
    n_repeats: int = 5,
    alpha: float = 0.10,
    seed: int = 101,
) -> list[dict]:
    t_s = time.perf_counter()
    jobs = [
        (cohort_name, fold, arm_a_specs, arm_b_specs, n_repeats, alpha, seed + i * 23)
        for i, fold in enumerate(folds)
    ]
    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=220, max_cap=10)
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_dissect_fold_worker, jobs):
            rows.extend(res)
    print(f"[suite1] {cohort_name} dissection ({len(rows)} rows) done in {time.perf_counter() - t_s:.1f}s", flush=True)
    return rows


def build_baron_beta_2d_contour_cache(baron: MultiDonorCohort, out_path: Path) -> None:
    """Compute real Baron human beta-cell 2D PCA contour grids for Fig. 1a-c (D=1 small/large vs D=3)."""
    is_beta = baron.cell_types == "beta"
    X_beta = baron.X_log[is_beta]
    d_beta = baron.donors[is_beta]
    test_d = "human4"
    tr_m = d_beta != test_d
    te_m = d_beta == test_d
    emb = UnintegratedPCAEmbedder(n_hvg=1000, n_pcs=2, standardize=True, seed=42)
    Z_tr = emb.fit_transform(X_beta[tr_m])
    Z_te = emb.transform(X_beta[te_m])
    d_tr = d_beta[tr_m]

    rng = np.random.default_rng(42)
    counts = {d: int(np.sum(d_tr == d)) for d in sorted(np.unique(d_tr).tolist())}
    d1_id = max(counts, key=counts.get)
    n_small = 100
    n_large = min(counts[d1_id], 3 * min(counts.values()), 600)
    n_large = (n_large // 3) * 3

    idx_d1_all = rng.permutation(np.where(d_tr == d1_id)[0])
    Z_d1_small = Z_tr[idx_d1_all[:n_small]]
    Z_d1_large = Z_tr[idx_d1_all[:n_large]]
    idx_d3 = sample_without_replacement_by_donor(d_tr, sorted(counts.keys()), n_large, rng)
    Z_d3_large = Z_tr[idx_d3]

    Z_all = np.vstack([Z_d1_large, Z_d3_large, Z_te])
    pad_x = 0.14 * float(np.ptp(Z_all[:, 0]))
    pad_y = 0.14 * float(np.ptp(Z_all[:, 1]))
    gx = np.linspace(float(Z_all[:, 0].min()) - pad_x, float(Z_all[:, 0].max()) + pad_x, 140)
    gy = np.linspace(float(Z_all[:, 1].min()) - pad_y, float(Z_all[:, 1].max()) + pad_y, 140)
    XX, YY = np.meshgrid(gx, gy)
    grid = np.column_stack([XX.ravel(), YY.ravel()])

    def _contour_field(Z_ref: np.ndarray, k: int = 15):
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(Z_ref)), metric="euclidean").fit(Z_ref)
        s_ref = nn.kneighbors(Z_ref)[0][:, 1:].mean(axis=1)
        q90 = conformal_upper_quantile(s_ref, 0.10)
        if not np.isfinite(q90):
            q90 = float(np.max(s_ref))
        s_grid = nn.kneighbors(grid, n_neighbors=k)[0].mean(axis=1).reshape(XX.shape)
        s_te = nn.kneighbors(Z_te, n_neighbors=k)[0].mean(axis=1)
        fpr = float(np.mean(s_te > q90) * 100.0)
        return q90, s_grid, s_te > q90, fpr

    q_s, f_s, fl_s, fpr_s = _contour_field(Z_d1_small)
    q_l, f_l, fl_l, fpr_l = _contour_field(Z_d1_large)
    q_3, f_3, fl_3, fpr_3 = _contour_field(Z_d3_large)

    np.savez_compressed(
        out_path,
        gx=gx, gy=gy,
        Z_d1_small=Z_d1_small, Z_d1_large=Z_d1_large, Z_d3_large=Z_d3_large, Z_te=Z_te,
        q90_d1_small=q_s, field_d1_small=f_s, flags_d1_small=fl_s, fpr_d1_small=fpr_s,
        q90_d1_large=q_l, field_d1_large=f_l, flags_d1_large=fl_l, fpr_d1_large=fpr_l,
        q90_d3_large=q_3, field_d3_large=f_3, flags_d3_large=fl_3, fpr_d3_large=fpr_3,
        n_small=n_small, n_large=n_large, test_donor=test_d, d1_donor=d1_id,
    )
    print(
        f"[contour] Baron beta 2D PCA ({d1_id} vs D=3, test={test_d}, N={n_small}->{n_large}): "
        f"D=1 FPR {fpr_s:.1f}% -> {fpr_l:.1f}% (q90 {q_s:.2f}->{q_l:.2f}) | D=3 FPR {fpr_3:.1f}% (q90 {q_3:.2f})",
        flush=True,
    )


def _single_donor_refit_fold_worker(args: tuple) -> list[dict]:
    """Strict end-to-end single-donor refit-PCA endpoints (ZERO other-donor PCA basis borrowing).

    For each held-out test donor and each eligible reference donor `sd`:
      1. `SplitCell_RefitPCA`: sample disjoint `N_ref` and `N_cal` cells exclusively from `sd`,
         fit HVG selection, standardization, and 30D PCA ONLY on those `N_ref` cells, project
         both `N_cal` calibration cells and held-out `test_donor` known cells out-of-sample,
         and evaluate the exact finite-sample conformal quantile on `s_cal`.
      2. `CellLOO_RefitPCA`: sample `N_ref` cells exclusively from `sd`, refit HVG + scaling +
         30D PCA ONLY on those `N_ref` cells, calibrate leave-one-cell-out on `Z_ref`, and
         evaluate out-of-sample test FPR on `test_donor` known cells.
    """
    (
        cohort_name, test_d, X_tr, d_tr, X_te_known,
        split_specs, loo_specs, n_repeats, alpha, seed,
    ) = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    uniq_tr = sorted(np.unique(d_tr).tolist())

    # (1) Split-Cell out-of-sample conformal calibration on strictly single-donor refit PCA
    max_split_req = max(nr + nc for nr, nc in split_specs)
    elig_split = [d for d in uniq_tr if int(np.sum(d_tr == d)) >= max_split_req]
    for tier_lbl, (n_ref, n_cal) in zip(["Low", "High"], split_specs):
        for sd in elig_split:
            pool = np.where(d_tr == sd)[0]
            for rep in range(n_repeats):
                perm = rng.permutation(pool)
                idx_ref = perm[:n_ref]
                idx_cal = perm[n_ref : n_ref + n_cal]
                emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
                Z_ref = emb.fit_transform(X_tr[idx_ref])
                Z_cal = emb.transform(X_tr[idx_cal])
                Z_te = emb.transform(X_te_known)
                det = make_detector("euclidean_knn", k=15).fit(Z_ref)
                s_cal = det.score(Z_cal, exclude_self=False)
                s_te = det.score(Z_te, exclude_self=False)
                q_thr = conformal_upper_quantile(s_cal, alpha)
                if not np.isfinite(q_thr):
                    q_thr = float(np.max(s_cal))
                fpr = float(np.mean(s_te > q_thr) * 100.0)
                rows.append({
                    "cohort": cohort_name,
                    "protocol": "SplitCell_RefitPCA",
                    "test_donor": test_d,
                    "ref_donor": sd,
                    "tier": tier_lbl,
                    "N_ref": int(n_ref),
                    "N_cal": int(n_cal),
                    "rep": int(rep),
                    "q90": float(q_thr),
                    "fpr_known_to_novel_pct": fpr,
                })

    # (2) Cell-LOO calibration on strictly single-donor refit PCA (exact Fig. 1d endpoint budgets)
    max_loo_req = max(loo_specs)
    elig_loo = [d for d in uniq_tr if int(np.sum(d_tr == d)) >= max_loo_req]
    for tier_lbl, n_ref in zip(["Low", "High"], loo_specs):
        for sd in elig_loo:
            pool = np.where(d_tr == sd)[0]
            for rep in range(n_repeats):
                idx_ref = rng.choice(pool, size=n_ref, replace=False)
                emb = UnintegratedPCAEmbedder(n_hvg=1500, n_pcs=30, standardize=True, seed=42)
                Z_ref = emb.fit_transform(X_tr[idx_ref])
                Z_te = emb.transform(X_te_known)
                cal = CellLevelCalibrator("euclidean_knn", k=15, alpha=alpha).fit(Z_ref)
                _, fl_te = cal.score_and_flag(Z_te)
                fpr = float(np.mean(fl_te) * 100.0)
                rows.append({
                    "cohort": cohort_name,
                    "protocol": "CellLOO_RefitPCA",
                    "test_donor": test_d,
                    "ref_donor": sd,
                    "tier": tier_lbl,
                    "N_ref": int(n_ref),
                    "N_cal": 0,
                    "rep": int(rep),
                    "q90": float(cal.threshold_),
                    "fpr_known_to_novel_pct": fpr,
                })
    return rows


def run_single_donor_refit_endpoints(
    cohort_specs: list[tuple[MultiDonorCohort, str | None, list[tuple[int, int]], list[int]]],
    n_repeats: int = 5,
    alpha: float = 0.10,
    seed: int = 303,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    jobs = []
    idx_job = 0
    for coh, nct, split_specs, loo_specs in cohort_specs:
        cname = "HCA_Heart" if coh.name == "HCA_Heart_Nuclei" else coh.name
        for test_d, tr_m, te_m in iter_lodo_folds(coh, novel_cell_type=nct):
            y_te = coh.cell_types[te_m]
            is_known = np.ones(y_te.size, dtype=bool) if nct is None else (y_te != nct)
            jobs.append((
                cname, test_d,
                coh.X_log[tr_m], coh.donors[tr_m],
                coh.X_log[te_m][is_known],
                split_specs, loo_specs, n_repeats, alpha, seed + idx_job * 31,
            ))
            idx_job += 1

    n_workers = optimal_cpu_workers(len(jobs), per_worker_mb=320, max_cap=10)
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_single_donor_refit_fold_worker, jobs):
            rows.extend(res)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "single_donor_refit_pca_endpoints.csv", index=False)
    print(f"[suite1] Strict single-donor refit-PCA endpoints ({len(df)} rows) done in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset: fixed_scaling,single_donor_refit (or all)",
    )
    args = parser.parse_args()
    sel = set(x.strip() for x in args.only.split(",")) if args.only != "all" else {"fixed_scaling", "single_donor_refit"}

    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baron = load_baron_pancreas()
    hca = load_hca_heart(nuclei_only=True)
    lee_h = load_lee2020_pbmc(condition="Healthy", min_cells_per_donor=1000)
    lee_m = load_lee2020_pbmc(condition="COVID-19", severity_contains="mild", min_cells_per_donor=1000)
    kang = load_kang_pbmc(control_only=True)

    if "fixed_scaling" in sel:
        build_baron_beta_2d_contour_cache(baron, RESULTS_DIR / "viz_baron_beta_contours.npz")

        print("[suite1] Precomputing leakage-free p=30 LODO PCA embeddings across 34 cleanly stratified donors (5 cohorts)...", flush=True)
        folds_baron = _precompute_lodo_embeddings(baron, novel_ct="ductal")
        folds_hca = _precompute_lodo_embeddings(hca, novel_ct="Atrial_Cardiomyocyte")
        folds_lee_h = _precompute_lodo_embeddings(lee_h, novel_ct=None)
        folds_lee_m = _precompute_lodo_embeddings(lee_m, novel_ct=None)
        folds_kang = _precompute_lodo_embeddings(kang, novel_ct="B")

        scale_rows: list[dict] = []
        scale_rows += run_scaling_and_detectors("Baron_Pancreas", folds_baron, d_levels=[1, 3], n_levels=[200, 500, 1000], n_repeats=5)
        scale_rows += run_scaling_and_detectors("HCA_Heart", folds_hca, d_levels=[1, 3, 6, 12], n_levels=[150, 300, 450], n_repeats=5)
        scale_rows += run_scaling_and_detectors(
            "Lee2020_Healthy_PBMC", folds_lee_h, d_levels=[1, 3], n_levels=[200, 500, 1000],
            detectors=("euclidean_knn", "cosine_knn"), n_repeats=5,
        )
        scale_rows += run_scaling_and_detectors(
            "Lee2020_Mild_PBMC", folds_lee_m, d_levels=[1, 3], n_levels=[200, 500, 1000],
            detectors=("euclidean_knn", "cosine_knn"), n_repeats=5,
        )
        scale_rows += run_scaling_and_detectors("Kang_PBMC", folds_kang, d_levels=[1, 3, 6], n_levels=[150, 300, 450], n_repeats=5)
        df_scale = pd.DataFrame(scale_rows)
        df_scale.to_csv(RESULTS_DIR / "paradox_scaling_and_detectors.csv", index=False)

        dissect_rows: list[dict] = []
        dissect_rows += run_two_arm_dissection(
            "Baron_Pancreas", folds_baron,
            arm_a_specs=[(100, 300), (300, 300), (600, 300)],
            arm_b_specs=[(500, 50), (500, 200), (500, 400)],
        )
        dissect_rows += run_two_arm_dissection(
            "HCA_Heart", folds_hca,
            arm_a_specs=[(100, 150), (200, 150), (320, 150)],
            arm_b_specs=[(250, 50), (250, 125), (250, 200)],
        )
        dissect_rows += run_two_arm_dissection(
            "Lee2020_Healthy_PBMC", folds_lee_h,
            arm_a_specs=[(100, 300), (300, 300), (600, 300)],
            arm_b_specs=[(500, 50), (500, 200), (500, 400)],
        )
        dissect_rows += run_two_arm_dissection(
            "Lee2020_Mild_PBMC", folds_lee_m,
            arm_a_specs=[(100, 300), (300, 300), (600, 300)],
            arm_b_specs=[(500, 50), (500, 200), (500, 400)],
        )
        dissect_rows += run_two_arm_dissection(
            "Kang_PBMC", folds_kang,
            arm_a_specs=[(100, 150), (200, 150), (350, 150)],
            arm_b_specs=[(250, 50), (250, 125), (250, 200)],
        )
        df_dis = pd.DataFrame(dissect_rows)
        df_dis.to_csv(RESULTS_DIR / "two_arm_dissection.csv", index=False)

        print("\n=== Suite 1 Summary: Euclidean kNN Strict Without-Replacement Scaling (Locked Elig) ===")
        euc = df_scale[df_scale["detector"] == "euclidean_knn"]
        per_d = euc.groupby(["cohort", "D_ref", "N_ref", "test_donor"])[["fpr_known_to_novel_pct", "q90", "auroc_pct"]].mean().reset_index()
        print(per_d.groupby(["cohort", "D_ref", "N_ref"])[["fpr_known_to_novel_pct", "q90"]].mean().round(2))

        print("\n=== Suite 1 Summary: Two-Arm Density vs. Calibration Dissection (D=1, Locked Elig) ===")
        dis_d = df_dis.groupby(["cohort", "arm", "n_ref", "n_cal", "test_donor"])[["fpr_known_to_novel_pct", "q90"]].mean().reset_index()
        print(dis_d.groupby(["cohort", "arm", "n_ref", "n_cal"])[["fpr_known_to_novel_pct", "q90"]].mean().round(2))

    if "single_donor_refit" in sel:
        df_refit = run_single_donor_refit_endpoints([
            (baron, "ductal", [(200, 200), (800, 200)], [200, 1000]),
            (hca, "Atrial_Cardiomyocyte", [(150, 150), (320, 150)], [150, 450]),
            (lee_h, None, [(200, 300), (1000, 300)], [200, 1000]),
            (lee_m, None, [(200, 300), (1000, 300)], [200, 1000]),
            (kang, "B", [(150, 150), (350, 150)], [150, 450]),
        ])
        per_d_r = (
            df_refit.groupby(["protocol", "cohort", "tier", "test_donor"], as_index=False)[["fpr_known_to_novel_pct", "q90"]]
            .mean()
        )
        print("\n=== Strict Single-Donor End-to-End Refit-PCA Endpoints ===")
        print(per_d_r.groupby(["protocol", "cohort", "tier"])[["fpr_known_to_novel_pct", "q90"]].mean().round(2))

    print(f"\n[DONE] Suite 1 saved in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
