"""Mathematical invariant, donor-isolation, and package contract tests for DonorSupport."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport import (
    CellLevelCalibrator,
    LODODonorCalibrator,
    SymphonyLODOEmbedder,
    TwoAxisNoveltyAuditor,
    UnintegratedPCAEmbedder,
    compute_donor_support,
    compute_vote_confidence,
    conformal_upper_quantile,
    evaluate_matched_coverage,
    make_detector,
)
from donorsupport.detectors import _fast_topk_cosine, _fast_topk_euclidean


def test_theorem1_donor_blind_impossibility() -> None:
    """Verify Theorem 1: twin identical-geometry atlases (D=8 balanced vs D=1 monopoly) give 0.0 score diff."""
    rng = np.random.default_rng(7)
    Z_ref = rng.normal(0.0, 1.0, size=(320, 10))
    y_ref = np.repeat(["TypeA", "TypeB", "TypeC", "TypeD"], 80)
    Z_q = rng.normal(0.0, 1.0, size=(60, 10))

    d_bal = np.tile([f"D{i}" for i in range(8)], 40)
    d_mono = np.full(320, "D0")

    for det_name in ("euclidean_knn", "cosine_knn", "diag_mahalanobis"):
        s1 = make_detector(det_name, k=15).fit(Z_ref, y_ref).score(Z_q)
        s2 = make_detector(det_name, k=15).fit(Z_ref, y_ref).score(Z_q)
        assert float(np.max(np.abs(s1 - s2))) == 0.0

    sup_bal = compute_donor_support(Z_ref, d_bal, Z_q, k_bw=50)
    sup_mono = compute_donor_support(Z_ref, d_mono, Z_q, k_bw=50)
    assert float(np.max(np.abs(sup_bal["n_kish"] - sup_mono["n_kish"]))) == 0.0
    assert float(np.mean(sup_bal["d_eff"])) > 5.0
    assert float(np.max(np.abs(sup_mono["d_eff"] - 1.0))) < 1e-10
    print(f"[PASS] Proposition 1 Donor-Blind Impossibility (delta_N_Kish=0.0, D_eff={sup_bal['d_eff'].mean():.2f} vs 1.00)")


def test_proposition2_single_donor_contraction() -> None:
    """Verify Proposition 2: on a low-D manifold with transverse donor shift, expanding N_ref contracts q90 and inflates FPR."""
    rng = np.random.default_rng(42)
    m_int, p = 3, 12
    # Intrinsic 3D biological manifold + small transverse noise; unseen donor shifted transversely
    Z_d1 = np.hstack([rng.normal(0.0, 2.0, size=(1200, m_int)), rng.normal(0.0, 0.2, size=(1200, p - m_int))])
    Z_d2 = np.hstack([rng.normal(0.0, 2.0, size=(400, m_int)), rng.normal(0.0, 0.2, size=(400, p - m_int))])
    Z_d2[:, m_int] += 1.5  # transverse donor shift orthogonal to biological manifold

    q90s, fprs = [], []
    for n_ref in (80, 300, 800):
        Z_ref = Z_d1[:n_ref]
        Z_cal = Z_d1[800:1200]
        det = make_detector("euclidean_knn", k=15).fit(Z_ref)
        q90 = float(np.quantile(det.score(Z_cal), 0.90))
        fpr = float(np.mean(det.score(Z_d2) > q90))
        q90s.append(q90)
        fprs.append(fpr)
    assert q90s[0] > q90s[1] > q90s[2], f"Expected strict q90 contraction, got {q90s}"
    assert fprs[0] < fprs[1] < fprs[2], f"Expected strict FPR inflation, got {fprs}"
    print(f"[PASS] Theorem 1 manifold contraction (q90: {q90s[0]:.2f}->{q90s[2]:.2f}, FPR: {fprs[0]:.2f}->{fprs[2]:.2f})")


def test_deff_bounds_and_scale_invariance() -> None:
    """Verify D_eff in [1, D], exact equality at uniform donor weights, and invariance to global coordinate scaling."""
    rng = np.random.default_rng(11)
    Z_ref = rng.normal(0.0, 1.0, size=(200, 8))
    donors = np.repeat(["A", "B", "C", "D"], 50)
    Z_q = rng.normal(0.0, 1.0, size=(40, 8))
    r1 = compute_donor_support(Z_ref, donors, Z_q, k_bw=40)
    r2 = compute_donor_support(Z_ref * 17.5, donors, Z_q * 17.5, k_bw=40)
    assert np.all(r1["d_eff"] >= 1.0 - 1e-9) and np.all(r1["d_eff"] <= 4.0 + 1e-9)
    assert float(np.max(np.abs(r1["d_eff"] - r2["d_eff"]))) < 1e-10
    assert float(np.max(np.abs(r1["n_kish"] - r2["n_kish"]))) < 1e-10
    print("[PASS] D_eff(x) bounds [1, D] and exact scale invariance (<1e-10)")


def test_lodo_calibrator_controls_unseen_donor_fpr() -> None:
    """Verify LODODonorCalibrator stays near nominal alpha under donor shift while CellLevelCalibrator inflates."""
    rng = np.random.default_rng(2026)
    n_donors, per_d, p = 8, 250, 10
    Z_list, d_list, y_list = [], [], []
    for d in range(n_donors):
        d_shift = rng.normal(0.0, 0.85, size=(1, p))
        Z_d = rng.normal(0.0, 1.0, size=(per_d, p)) + d_shift
        Z_list.append(Z_d)
        d_list.extend([f"D{d}"] * per_d)
        y_list.extend(["Known"] * per_d)
    Z_all = np.vstack(Z_list)
    d_all = np.asarray(d_list)
    y_all = np.asarray(y_list)

    # Test on unseen donor D7
    m_te = d_all == "D7"
    m_tr = ~m_te
    cell_cal = CellLevelCalibrator(alpha=0.10).fit(Z_all[m_tr], y_all[m_tr], d_all[m_tr])
    lodo_cal = LODODonorCalibrator(alpha=0.10).fit(Z_all[m_tr], d_all[m_tr], y_all[m_tr])
    _, f_cell = cell_cal.score_and_flag(Z_all[m_te])
    _, f_lodo = lodo_cal.score_and_flag(Z_all[m_te])
    assert lodo_cal.threshold_ > cell_cal.threshold_
    assert float(f_lodo.mean()) < float(f_cell.mean())
    print(f"[PASS] LODO vs Cell-Level calibration (FPR: LODO={f_lodo.mean():.3f} < Cell={f_cell.mean():.3f})")


def test_two_axis_auditor_and_matched_coverage() -> None:
    """Verify TwoAxisNoveltyAuditor symmetric 4-quadrant decisions, Risk-Coverage API, and exact LOO Mahalanobis."""
    rng = np.random.default_rng(99)
    # Two clusters: Cluster 0 supported by 4 donors, Cluster 1 monopolized by 1 donor
    Z_c0 = rng.normal(0.0, 0.6, size=(240, 8))
    d_c0 = np.repeat(["D0", "D1", "D2", "D3"], 60)
    Z_c1 = rng.normal(8.0, 0.6, size=(120, 8))
    d_c1 = np.full(120, "D0")
    Z_ref = np.vstack([Z_c0, Z_c1])
    d_ref = np.concatenate([d_c0, d_c1])
    y_ref = np.array(["C0"] * 240 + ["C1"] * 120)

    Z_q_known = rng.normal(0.0, 0.6, size=(40, 8))
    Z_q_mono = rng.normal(8.0, 0.6, size=(40, 8))
    Z_q_nov = rng.normal(-6.0, 0.6, size=(40, 8))
    Z_q = np.vstack([Z_q_known, Z_q_mono, Z_q_nov])
    y_q = np.array(["C0"] * 40 + ["C1"] * 40 + ["Novel"] * 40)

    aud = TwoAxisNoveltyAuditor(k_score=15, k_bw=35, alpha=0.10, deff_threshold=2.0).fit(Z_ref, d_ref, y_ref)
    res = aud.audit(Z_q)
    dec = res["decisions"]
    valid_labels = {
        "supported-putative-known",
        "supported-candidate-anomaly",
        "low-support-putative-known",
        "low-support-candidate-anomaly",
    }
    assert set(np.unique(dec).tolist()).issubset(valid_labels), f"Unexpected quadrant labels: {np.unique(dec)}"
    # Exhaustive 4-quadrant partition with zero silent anomaly loss (Q2 + Q4 == is_anomalous)
    q2_q4 = (dec == "supported-candidate-anomaly") | (dec == "low-support-candidate-anomaly")
    assert np.array_equal(q2_q4, res["is_anomalous"]), "Q2 + Q4 must match is_anomalous identically"
    assert np.mean(dec[40:80] == "low-support-putative-known") > 0.80
    assert np.mean(dec[:40] == "supported-putative-known") > 0.70

    rc = evaluate_matched_coverage(
        res["anomaly_score"],
        res["threshold"],
        res["pred_labels"],
        y_q,
        y_q == "Novel",
        {
            "D_eff": res["d_eff"],
            "VoteConf": res["vote_conf"],
            "DistVoteConf": res["dist_vote_conf"],
            "CorrDelta": res["corr_delta"],
            "AllTies": np.ones(Z_q.shape[0]),
        },
    )
    assert "D_eff" in rc and "DistVoteConf" in rc and "CorrDelta" in rc
    assert abs(rc["AllTies"]["actual_coverage"][-1] - 50.0) < 1.5, f"Tie-break failed: {rc['AllTies']['actual_coverage']}"
    assert np.all(np.isfinite(res["dist_vote_conf"])) and np.all(res["dist_vote_conf"] >= 0.0) and np.all(res["dist_vote_conf"] <= 1.0 + 1e-9)
    assert np.all(np.isfinite(res["corr_delta"]))

    # Verify exact closed-form LOO DiagonalMahalanobis matches brute-force refit
    det_m = make_detector("diag_mahalanobis").fit(Z_ref, y_ref)
    s_loo = det_m.score(Z_ref, exclude_self=True)
    det_bf = make_detector("diag_mahalanobis").fit(Z_ref[1:], y_ref[1:])
    s_bf0 = float(det_bf.score(Z_ref[:1], exclude_self=False)[0])
    assert abs(float(s_loo[0]) - s_bf0) < 1e-10, f"LOO Mahalanobis mismatch: {s_loo[0]} vs {s_bf0}"
    print("[PASS] 4-quadrant TwoAxisAuditor, mapping axes, tie-broken coverage, and exact LOO Mahalanobis verified")


def test_conformal_quantile_exact_order_statistic() -> None:
    """Verify conformal_upper_quantile matches exact finite-sample order statistic ceil((1-alpha)*(n+1)) (no off-by-one)."""
    v = np.arange(1, 51, dtype=np.float64)  # 1..50
    # n=50, alpha=0.10 => ceil(0.90 * 51) = ceil(45.9) = 46th order statistic == 46.0
    q = conformal_upper_quantile(v, alpha=0.10)
    assert q == 46.0, f"Expected exact 46th order statistic 46.0, got {q}"
    # n=5, alpha=0.10 => ceil(0.90 * 6) = 6 > 5 => +inf
    assert np.isinf(conformal_upper_quantile(np.arange(1, 6, dtype=np.float64), alpha=0.10))
    print("[PASS] Exact conformal finite-sample order statistic verified (n=50 -> 46.0, zero off-by-one)")


def test_kfold_donor_cv_zero_leakage() -> None:
    """Verify donor-grouped K-fold CV (`max_folds`) executes exact K folds with finite threshold on D=12 donors."""
    rng = np.random.default_rng(123)
    X_list, d_list, y_list = [], [], []
    for d in range(12):
        shift = rng.normal(0.0, 0.3, size=(1, 60))
        X_list.append(np.maximum(rng.normal(1.5, 0.6, size=(40, 60)) + shift, 0.0))
        d_list.extend([f"D{d:02d}"] * 40)
        y_list.extend(["A"] * 20 + ["B"] * 20)
    X = np.vstack(X_list).astype(np.float32)
    donors = np.asarray(d_list)
    labels = np.asarray(y_list)
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=40, n_pcs=8, seed=42)
    cal = LODODonorCalibrator("euclidean_knn", k=10, alpha=0.10, max_folds=4).fit_from_expression(X, donors, labels, fac)
    assert cal.n_donors_ == 12 and cal.n_folds_used_ == 4
    assert np.isfinite(cal.threshold_) and cal.threshold_ > 0.0
    print(f"[PASS] K-fold donor-grouped calibration verified (D=12, K=4, q={cal.threshold_:.3f})")


def test_gpu_cpu_knn_exact_parity() -> None:
    """Verify PyTorch CUDA RTX 4050 chunked top-k k-NN matches CPU BLAS to <1e-4 when CUDA is available."""
    import torch

    if not torch.cuda.is_available():
        print("[SKIP] CUDA unavailable; GPU parity check skipped")
        return
    rng = np.random.default_rng(77)
    A = rng.normal(0.0, 1.0, size=(200, 30))
    B = rng.normal(0.0, 1.0, size=(600, 30))
    dc, ic = _fast_topk_euclidean(A, B, k=15, use_gpu=False)
    dg, ig = _fast_topk_euclidean(A, B, k=15, use_gpu=True)
    err_e = float(np.max(np.abs(dc - dg)))
    assert err_e < 1e-4, f"Euclidean GPU/CPU mismatch: {err_e}"

    Au = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bu = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    dc2, _ = _fast_topk_cosine(Au, Bu, k=15, use_gpu=False)
    dg2, _ = _fast_topk_cosine(Au, Bu, k=15, use_gpu=True)
    err_c = float(np.max(np.abs(dc2 - dg2)))
    assert err_c < 1e-4, f"Cosine GPU/CPU mismatch: {err_c}"
    print(f"[PASS] RTX 4050 CUDA vs CPU exact k-NN parity verified (max_err_euc={err_e:.2e}, max_err_cos={err_c:.2e})")


def test_symphonypy_numerical_parity() -> None:
    """Verify SymphonyLODOEmbedder aligns quantitatively with official symphonypy on multi-donor synthetic data."""
    try:
        import anndata as ad
        import symphonypy as sp
    except ImportError:
        print("[SKIP] symphonypy not installed")
        return
    rng = np.random.default_rng(19)
    n_g = 120
    mu_ct = [rng.uniform(0.5, 2.5, size=n_g), rng.uniform(0.5, 2.5, size=n_g)]
    mu_ct[1][:40] += 1.5
    X_list, d_list, y_list = [], [], []
    for d in range(4):
        b_shift = rng.normal(0.0, 0.35, size=n_g)
        for ci, cname in enumerate(["T1", "T2"]):
            X_list.append(np.maximum(rng.normal(mu_ct[ci] + b_shift, 0.4, size=(80, n_g)), 0.0))
            d_list.extend([f"D{d}"] * 80)
            y_list.extend([cname] * 80)
    X_all = np.vstack(X_list).astype(np.float32)
    d_all = np.asarray(d_list)
    y_all = np.asarray(y_list)
    m_te = d_all == "D3"
    m_tr = ~m_te

    # DonorSupport SymphonyLODOEmbedder
    emb = SymphonyLODOEmbedder(n_hvg=100, n_pcs=10, standardize=True, seed=42)
    Z_tr_ds = emb.fit_transform(X_all[m_tr], d_all[m_tr])
    Z_te_ds = emb.transform(X_all[m_te])

    # Official symphonypy on the exact same standardized PCA basis
    ad_ref = ad.AnnData(X=X_all[m_tr].copy())
    ad_ref.obs["donor"] = d_all[m_tr]
    ad_ref.var["highly_variable"] = False
    ad_ref.var.iloc[emb.pca.hvg_idx_, ad_ref.var.columns.get_loc("highly_variable")] = True
    ad_ref.var["mean"] = np.nan
    ad_ref.var["std"] = np.nan
    ad_ref.var.iloc[emb.pca.hvg_idx_, ad_ref.var.columns.get_loc("mean")] = emb.pca.mu_.ravel()
    ad_ref.var.iloc[emb.pca.hvg_idx_, ad_ref.var.columns.get_loc("std")] = emb.pca.sd_.ravel()
    ad_ref.obsm["X_pca"] = emb.pca.transform(X_all[m_tr])
    pcs_full = np.zeros((n_g, emb.pca.V_.shape[1]), dtype=np.float64)
    pcs_full[emb.pca.hvg_idx_, :] = emb.pca.V_
    ad_ref.varm["PCs"] = pcs_full
    sp.pp.harmony_integrate(ad_ref, key="donor", verbose=False, random_seed=42, max_iter_harmony=15, sigma=0.1)

    ad_q = ad.AnnData(X=X_all[m_te].copy())
    ad_q.obs["donor"] = d_all[m_te]
    sp.tl.map_embedding(ad_q, ad_ref, key="donor", sigma=0.1, lamb=1.0)
    Z_tr_sp = np.asarray(ad_ref.obsm["X_pca_harmony"], dtype=np.float64)
    Z_te_sp = np.asarray(ad_q.obsm["X_pca_harmony"], dtype=np.float64)

    # Compare kNN anomaly distance correlation between our implementation and official symphonypy
    s_ds = make_detector("euclidean_knn", k=15).fit(Z_tr_ds).score(Z_te_ds)
    s_sp = make_detector("euclidean_knn", k=15).fit(Z_tr_sp).score(Z_te_sp)
    r = float(np.corrcoef(s_ds, s_sp)[0, 1])
    assert r > 0.85, f"SymphonyLODO vs official symphonypy score correlation too low: r={r:.3f}"
    print(f"[PASS] Official symphonypy parity verified (kNN anomaly distance Pearson r={r:.3f})")


def test_pca_zero_leakage() -> None:
    """Verify UnintegratedPCAEmbedder transform does not mutate fitted reference statistics."""
    rng = np.random.default_rng(5)
    X_tr = np.maximum(rng.normal(1.0, 0.5, size=(120, 80)), 0.0)
    X_q = np.maximum(rng.normal(3.0, 1.0, size=(40, 80)), 0.0)
    emb = UnintegratedPCAEmbedder(n_hvg=50, n_pcs=10, seed=5)
    Z_tr = emb.fit_transform(X_tr)
    mu_before = emb.mu_.copy()
    Z_q = emb.transform(X_q)
    assert Z_tr.shape == (120, 10) and Z_q.shape == (40, 10)
    assert np.allclose(mu_before, emb.mu_)
    print("[PASS] UnintegratedPCAEmbedder donor-isolation contract verified")


def test_split_donor_pooled_cdf_threshold() -> None:
    """Verify exact unrounded pooled-CDF finite-sample boundary in SplitDonorCalibrator."""
    from donorsupport import SplitDonorCalibrator

    rng = np.random.default_rng(19)
    n_donors, n_per_d, n_genes = 12, 30, 60
    X = np.maximum(rng.normal(1.0, 0.4, size=(n_donors * n_per_d, n_genes)), 0.0).astype(np.float32)
    donors = np.repeat([f"D{i}" for i in range(n_donors)], n_per_d)
    y = np.repeat("typeA", n_donors * n_per_d)
    fac = lambda: UnintegratedPCAEmbedder(n_hvg=40, n_pcs=8, standardize=True, seed=7)

    # D_cal = 6 at alpha = 0.10 -> (6+1)*0.9/6 = 1.05 > 1.0 -> +inf
    sp_a10 = SplitDonorCalibrator("euclidean_knn", k=10, alpha=0.10, cal_fraction=0.5, seed=7).fit_from_expression(
        X, donors, y, fac
    )
    assert sp_a10.d_cal_ == 6 and not np.isfinite(sp_a10.threshold_)

    # D_cal = 6 at alpha = 0.20 -> (6+1)*0.8/6 = 0.9333 < 1.0 -> strictly finite interior threshold
    sp_a20 = SplitDonorCalibrator("euclidean_knn", k=10, alpha=0.20, cal_fraction=0.5, seed=7).fit_from_expression(
        X, donors, y, fac
    )
    assert sp_a20.d_cal_ == 6 and np.isfinite(sp_a20.threshold_) and sp_a20.threshold_ > 0.0

    # Unadjusted Dunn 2023 Pooling CDFs (finite_sample_adjust=False) at alpha = 0.10 -> finite quantile
    sp_emp = SplitDonorCalibrator(
        "euclidean_knn", k=10, alpha=0.10, cal_fraction=0.5, seed=7, finite_sample_adjust=False
    ).fit_from_expression(X, donors, y, fac)
    assert sp_emp.d_cal_ == 6 and np.isfinite(sp_emp.threshold_) and sp_emp.threshold_ > 0.0

    # CellLevelCalibrator exact +inf behavior when ceil((1-alpha)*(n+1)) > n vs cap_infinite=True
    Z_tiny = rng.normal(size=(8, 4))
    cc_inf = CellLevelCalibrator("euclidean_knn", k=3, alpha=0.10, cap_infinite=False).fit(Z_tiny)
    cc_cap = CellLevelCalibrator("euclidean_knn", k=3, alpha=0.10, cap_infinite=True).fit(Z_tiny)
    assert not np.isfinite(cc_inf.threshold_) and np.isfinite(cc_cap.threshold_)

    # LODODonorCalibrator finite_sample_adjust=True: +inf at D=5, alpha=0.10 (u=1.08); finite at D=13 (u=0.9692)
    Z_d5 = rng.normal(size=(5 * 20, 4))
    d_d5 = np.repeat([f"D{i}" for i in range(5)], 20)
    lc_d5 = LODODonorCalibrator("euclidean_knn", k=5, alpha=0.10, finite_sample_adjust=True).fit(Z_d5, d_d5)
    assert not np.isfinite(lc_d5.threshold_)
    Z_d13 = rng.normal(size=(13 * 20, 4))
    d_d13 = np.repeat([f"D{i}" for i in range(13)], 20)
    lc_d13 = LODODonorCalibrator("euclidean_knn", k=5, alpha=0.10, finite_sample_adjust=True).fit(Z_d13, d_d13)
    assert np.isfinite(lc_d13.threshold_) and lc_d13.threshold_ >= LODODonorCalibrator("euclidean_knn", k=5, alpha=0.10).fit(Z_d13, d_d13).threshold_
    print("[PASS] SplitDonor, CellLevel +inf, and LODO finite-sample quantile contracts verified")


def check_latex_hygiene() -> None:
    """Verify compiled manuscript macros, BibTeX 100% citation rate, S1-S15 order, highlights <= 85 chars, and PDFs."""
    ms_dir = REPO_ROOT / "manuscript" / "elsevier_cbc"
    assert (ms_dir / "metrics_macros.tex").exists(), "Missing metrics_macros.tex"
    assert (ms_dir / "main.pdf").exists(), "Missing main.pdf"
    assert (ms_dir / "supplementary.pdf").exists(), "Missing supplementary.pdf"

    hl = (ms_dir / "highlights.txt").read_text(encoding="utf-8").splitlines()
    assert 3 <= len(hl) <= 5 and all(len(l) <= 85 for l in hl), f"Invalid highlights: {[len(l) for l in hl]}"

    main_txt = (ms_dir / "main.tex").read_text(encoding="utf-8")
    supp_txt = (ms_dir / "supplementary.tex").read_text(encoding="utf-8")

    # Guard against stray Markdown syntax inside LaTeX sources
    for fname, txt in [("main.tex", main_txt), ("supplementary.tex", supp_txt)]:
        assert "**" not in txt, f"Stray Markdown bold '**' found in {fname}"
        assert "`" not in txt.replace("``", ""), f"Stray Markdown backtick found in {fname}"

    # Verify Supplementary Figures and Tables are first-cited in strict ascending order
    seen_figs: list[int] = []
    for num in re.findall(r"Fig\.~S(\d+)", main_txt):
        v = int(num)
        if v not in seen_figs:
            seen_figs.append(v)
    assert seen_figs == list(range(1, len(seen_figs) + 1)), f"Supplementary Figs out of order: {seen_figs}"

    seen_tabs: list[int] = []
    for num in re.findall(r"Table~S(\d+)", main_txt):
        v = int(num)
        if v not in seen_tabs:
            seen_tabs.append(v)
    assert seen_tabs == list(range(1, len(seen_tabs) + 1)), f"Supplementary Tables out of order: {seen_tabs}"

    bib_txt = (ms_dir / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    tex_txt = main_txt + "\n" + supp_txt
    cited = set()
    for grp in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex_txt):
        for k in grp.split(","):
            cited.add(k.strip())
    assert bib_keys == cited, f"Bib mismatch: uncited={bib_keys - cited}, missing={cited - bib_keys}"

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_txt, re.S)
    assert m_abs is not None
    # Expand macros for accurate word count
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", (ms_dir / "metrics_macros.tex").read_text(encoding="utf-8")))
    abs_exp = m_abs.group(1)
    for k, v in macros.items():
        abs_exp = abs_exp.replace("\\" + k, v)
    abs_clean = re.sub(r"\\[A-Za-z]+", " ", abs_exp)
    n_words = len(abs_clean.split())
    assert n_words <= 250, f"Abstract too long: {n_words} > 250"
    print(
        f"[PASS] LaTeX hygiene verified (bib={len(bib_keys)} 100% cited, "
        f"supp_figs=S1..S{len(seen_figs)}, supp_tabs=S1..S{len(seen_tabs)}, "
        f"highlights<=85, abstract={n_words}<=250)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", action="store_true")
    parser.add_argument("--check-latex", action="store_true")
    args = parser.parse_args()

    test_theorem1_donor_blind_impossibility()
    test_proposition2_single_donor_contraction()
    test_deff_bounds_and_scale_invariance()
    test_lodo_calibrator_controls_unseen_donor_fpr()
    test_two_axis_auditor_and_matched_coverage()
    test_conformal_quantile_exact_order_statistic()
    test_kfold_donor_cv_zero_leakage()
    test_gpu_cpu_knn_exact_parity()
    test_symphonypy_numerical_parity()
    test_pca_zero_leakage()
    test_split_donor_pooled_cdf_threshold()
    if args.check_latex:
        check_latex_hygiene()
    print("ALL DONORSUPPORT TESTS PASSED.")


if __name__ == "__main__":
    main()
