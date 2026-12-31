"""Component E: Cell-Level vs. Nested LODO Donor-Stratified Calibration, Split-Donor / Mondrian
ablations, Symmetric Four-Quadrant Two-Axis Decision Rule, and exact tie-broken Matched-Coverage
Risk-Coverage evaluation.

Key architectural contracts:
  - Whenever the embedding (e.g. UnintegratedPCA or Symphony-LODO) is fitted on reference donors,
    `LODODonorCalibrator.fit_from_expression(...)` refits the embedder strictly on the training
    donors inside each calibration fold and projects the held-out donor(s) out-of-sample. This
    removes in-sample PCA/encoder variance inflation along high-dimensional noise components that
    otherwise biases frozen-embedding LODO thresholds upward.
  - Supports `max_folds` (donor-grouped K-fold CV) so large atlases (D=50..500 donors) avoid O(D)
    SVD refit scaling while keeping zero cross-donor leakage and exact equal-donor weighting.
  - `TwoAxisNoveltyAuditor` emits a symmetric 4-quadrant decision taxonomy:
      Q1 `supported-putative-known`     (D_eff >= tau_D, score <= q_LODO)
      Q2 `supported-candidate-anomaly`  (D_eff >= tau_D, score >  q_LODO)
      Q3 `low-support-putative-known`   (D_eff <  tau_D, score <= q_LODO; abstain on label transfer)
      Q4 `low-support-candidate-anomaly`(D_eff <  tau_D, score >  q_LODO; low-support anomaly, review)
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import sparse

from donorsupport.audit import compute_donor_support
from donorsupport.detectors import compute_vote_confidence, make_detector


def conformal_upper_quantile(values: np.ndarray, alpha: float) -> float:
    """Exact finite-sample conformal order statistic ceil((1 - alpha) * (n + 1)) / n (inverted_cdf)."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    if n == 0:
        return float(np.inf)
    rank = int(np.ceil((1.0 - float(alpha)) * (n + 1.0)))
    if rank > n:
        return float(np.inf)
    lvl = float(rank) / float(n)
    return float(np.quantile(v, min(max(lvl, 0.0), 1.0), method="inverted_cdf"))


def weighted_upper_quantile(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    """Exact weighted upper quantile inf{v : sum_{i: x_i <= v} w_i >= level}."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-18)
    order = np.argsort(v)
    v_s = v[order]
    cdf = np.cumsum(w[order])
    idx = int(np.searchsorted(cdf, min(max(level, 0.0), 1.0) - 1e-12, side="left"))
    idx = min(max(idx, 0), v_s.size - 1)
    return float(v_s[idx])


def _donor_fold_groups(uniq_d: list[str], max_folds: int | None) -> list[list[str]]:
    """Return exact LODO singleton folds or balanced donor-grouped K-fold partitions (zero donor leakage)."""
    if max_folds is None or len(uniq_d) <= int(max_folds):
        return [[d] for d in uniq_d]
    k = max(2, int(max_folds))
    groups: list[list[str]] = [[] for _ in range(k)]
    for i, d in enumerate(uniq_d):
        groups[i % k].append(d)
    return [g for g in groups if g]


class CellLevelCalibrator:
    """Naive cell-level LOO conformal calibrator (treats all reference cells as exchangeable)."""

    def __init__(
        self,
        detector_name: str = "euclidean_knn",
        k: int = 15,
        alpha: float = 0.10,
        use_gpu: bool = False,
        cap_infinite: bool = False,
    ):
        self.detector_name = detector_name
        self.k = int(k)
        self.alpha = float(alpha)
        self.use_gpu = bool(use_gpu)
        self.cap_infinite = bool(cap_infinite)
        self.detector_ = None
        self.s_cal_: np.ndarray | None = None
        self.threshold_: float = np.inf

    def fit(self, Z_ref: np.ndarray, y_ref: np.ndarray | None = None, donors_ref: np.ndarray | None = None) -> "CellLevelCalibrator":
        _ = donors_ref
        Zr = np.asarray(Z_ref, dtype=np.float64)
        self.detector_ = make_detector(self.detector_name, k=self.k, use_gpu=self.use_gpu).fit(Zr, y_ref)
        self.s_cal_ = self.detector_.score(Zr, exclude_self=True)
        q = conformal_upper_quantile(self.s_cal_, self.alpha)
        self.threshold_ = float(np.max(self.s_cal_)) if (self.cap_infinite and not np.isfinite(q)) else q
        return self

    def threshold_for_alpha(self, alpha: float) -> float:
        assert self.s_cal_ is not None
        q = conformal_upper_quantile(self.s_cal_, float(alpha))
        return float(np.max(self.s_cal_)) if (self.cap_infinite and not np.isfinite(q)) else q

    def score_and_flag(self, Z_query: np.ndarray, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        assert self.detector_ is not None
        thr = self.threshold_ if alpha is None else self.threshold_for_alpha(alpha)
        scores = self.detector_.score(np.asarray(Z_query, dtype=np.float64), exclude_self=False)
        return scores, scores > thr


class LODODonorCalibrator:
    """Empirical equal-donor-weighted Leave-One-Donor-Out (or K-fold donor-grouped) cross-conformal calibrator.

    Scores each reference donor strictly out-of-sample against the remaining training donors with equal
    donor weight w_i = 1 / (D * n_{d_i}) and sets the threshold to the weighted (1 - alpha) upper
    quantile. Use `fit_from_expression(...)` whenever the embedding is fitted on reference donors
    so each calibration donor is projected strictly out-of-sample (eliminating in-sample PCA/encoder
    variance inflation asymmetry). Set `max_folds=K` (e.g., 10) for large-D atlases (D >> 20).
    """

    def __init__(
        self,
        detector_name: str = "euclidean_knn",
        k: int = 15,
        alpha: float = 0.10,
        donor_equal_weight: bool = True,
        max_folds: int | None = None,
        finite_sample_adjust: bool = False,
        use_gpu: bool = False,
    ):
        self.detector_name = detector_name
        self.k = int(k)
        self.alpha = float(alpha)
        self.donor_equal_weight = bool(donor_equal_weight)
        self.max_folds = None if max_folds is None else int(max_folds)
        self.finite_sample_adjust = bool(finite_sample_adjust)
        self.use_gpu = bool(use_gpu)
        self.embedder_ = None
        self.Z_ref_: np.ndarray | None = None
        self.detector_ = None
        self.s_cal_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.threshold_: float = np.inf
        self.n_donors_: int = 0
        self.n_folds_used_: int = 0

    def _effective_quantile_level(self, alpha: float) -> float:
        if self.finite_sample_adjust and self.n_donors_ >= 2:
            return float((self.n_donors_ + 1.0) / self.n_donors_ * (1.0 - float(alpha)))
        return float(1.0 - float(alpha))

    def _finalize_weights_and_threshold(self, s_lodo: np.ndarray, w_lodo: np.ndarray) -> None:
        self.s_cal_ = s_lodo
        self.weights_ = w_lodo / np.sum(w_lodo)
        lvl = self._effective_quantile_level(self.alpha)
        self.threshold_ = float(np.inf) if lvl > 1.0 else weighted_upper_quantile(self.s_cal_, self.weights_, lvl)

    def fit(self, Z_ref: np.ndarray, donors_ref: np.ndarray, y_ref: np.ndarray | None = None) -> "LODODonorCalibrator":
        """Fit on pre-computed frozen embeddings (e.g., externally pretrained encoder)."""
        Zr = np.asarray(Z_ref, dtype=np.float64)
        self.Z_ref_ = Zr
        d_arr = np.asarray(donors_ref, dtype=str)
        y_arr = None if y_ref is None else np.asarray(y_ref, dtype=str)
        uniq_d = sorted(np.unique(d_arr).tolist())
        self.n_donors_ = len(uniq_d)
        self.detector_ = make_detector(self.detector_name, k=self.k, use_gpu=self.use_gpu).fit(Zr, y_arr)

        if self.n_donors_ < 2:
            self.n_folds_used_ = 1
            self.s_cal_ = self.detector_.score(Zr, exclude_self=True)
            self.weights_ = np.full(Zr.shape[0], 1.0 / Zr.shape[0], dtype=np.float64)
            q = conformal_upper_quantile(self.s_cal_, self.alpha)
            self.threshold_ = float(np.max(self.s_cal_)) if not np.isfinite(q) else q
            return self

        groups = _donor_fold_groups(uniq_d, self.max_folds)
        self.n_folds_used_ = len(groups)
        s_lodo = np.empty(Zr.shape[0], dtype=np.float64)
        w_lodo = np.empty(Zr.shape[0], dtype=np.float64)
        for grp in groups:
            m_val = np.isin(d_arr, grp)
            m_tr = ~m_val
            det_fold = make_detector(self.detector_name, k=self.k, use_gpu=self.use_gpu).fit(
                Zr[m_tr], None if y_arr is None else y_arr[m_tr]
            )
            s_lodo[m_val] = det_fold.score(Zr[m_val], exclude_self=False)
            for d_id in grp:
                md = d_arr == d_id
                n_d = int(md.sum())
                w_lodo[md] = (1.0 / (self.n_donors_ * n_d)) if self.donor_equal_weight else (1.0 / Zr.shape[0])

        self._finalize_weights_and_threshold(s_lodo, w_lodo)
        return self

    def fit_from_expression(
        self,
        X_ref: sparse.spmatrix | np.ndarray,
        donors_ref: np.ndarray,
        y_ref: np.ndarray | None,
        embedder_factory: Callable[[], object],
    ) -> "LODODonorCalibrator":
        """Donor-isolated Nested LODO (or donor-grouped K-fold): refits embedder strictly on training donors."""
        d_arr = np.asarray(donors_ref, dtype=str)
        y_arr = None if y_ref is None else np.asarray(y_ref, dtype=str)
        uniq_d = sorted(np.unique(d_arr).tolist())
        self.n_donors_ = len(uniq_d)

        # Final deployment embedder and detector fitted on all D reference donors
        self.embedder_ = embedder_factory()
        Z_full = self.embedder_.fit_transform(X_ref, d_arr)
        self.Z_ref_ = np.asarray(Z_full, dtype=np.float64)
        self.detector_ = make_detector(self.detector_name, k=self.k, use_gpu=self.use_gpu).fit(self.Z_ref_, y_arr)

        if self.n_donors_ < 2:
            self.n_folds_used_ = 1
            self.s_cal_ = self.detector_.score(self.Z_ref_, exclude_self=True)
            self.weights_ = np.full(self.Z_ref_.shape[0], 1.0 / self.Z_ref_.shape[0], dtype=np.float64)
            q = conformal_upper_quantile(self.s_cal_, self.alpha)
            self.threshold_ = float(np.max(self.s_cal_)) if not np.isfinite(q) else q
            return self

        groups = _donor_fold_groups(uniq_d, self.max_folds)
        self.n_folds_used_ = len(groups)
        s_lodo = np.empty(self.Z_ref_.shape[0], dtype=np.float64)
        w_lodo = np.empty(self.Z_ref_.shape[0], dtype=np.float64)
        for grp in groups:
            m_val = np.isin(d_arr, grp)
            m_tr = ~m_val
            emb_fold = embedder_factory()
            Z_tr_fold = emb_fold.fit_transform(X_ref[m_tr], d_arr[m_tr])
            if len(grp) > 1 and hasattr(emb_fold, "_transform_single_batch"):
                Z_val_fold = emb_fold.transform(X_ref[m_val], donors_query=d_arr[m_val])
            else:
                Z_val_fold = emb_fold.transform(X_ref[m_val])
            det_fold = make_detector(self.detector_name, k=self.k, use_gpu=self.use_gpu).fit(
                Z_tr_fold, None if y_arr is None else y_arr[m_tr]
            )
            s_lodo[m_val] = det_fold.score(Z_val_fold, exclude_self=False)
            for d_id in grp:
                md = d_arr == d_id
                n_d = int(md.sum())
                w_lodo[md] = (1.0 / (self.n_donors_ * n_d)) if self.donor_equal_weight else (1.0 / self.Z_ref_.shape[0])

        self._finalize_weights_and_threshold(s_lodo, w_lodo)
        return self

    def threshold_for_alpha(self, alpha: float) -> float:
        assert self.s_cal_ is not None and self.weights_ is not None
        if self.n_donors_ < 2:
            return conformal_upper_quantile(self.s_cal_, float(alpha))
        lvl = self._effective_quantile_level(float(alpha))
        return float(np.inf) if lvl > 1.0 else weighted_upper_quantile(self.s_cal_, self.weights_, lvl)

    def score_and_flag(self, Z_query: np.ndarray, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        assert self.detector_ is not None
        thr = self.threshold_ if alpha is None else self.threshold_for_alpha(alpha)
        scores = self.detector_.score(np.asarray(Z_query, dtype=np.float64), exclude_self=False)
        return scores, scores > thr

    def score_and_flag_expression(
        self,
        X_query: sparse.spmatrix | np.ndarray,
        donors_query: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.embedder_ is not None
        if donors_query is not None and hasattr(self.embedder_, "_transform_single_batch"):
            Zq = self.embedder_.transform(X_query, donors_query=donors_query)
        else:
            Zq = self.embedder_.transform(X_query)
        scores, flags = self.score_and_flag(Zq)
        return Zq, scores, flags


class SplitDonorCalibrator:
    """Hierarchical split-donor baseline (Dunn et al., JASA 2023; Lee, Barber & Willett, ACM/IMS JDS 2026).

    Splits the D reference donors into D_fit training donors and D_cal calibration donors, fits the
    embedder and detector strictly on D_fit, evaluates scores on D_cal, and computes either:
      - `finite_sample_adjust=True` (hierarchical split conformal): exact unrounded pooled-CDF
        finite-sample quantile level (D_cal + 1)(1 - alpha) / D_cal (returns +inf if D_cal < 1/alpha - 1;
        hits max calibration score at D_cal = 1/alpha - 1; strictly interior for D_cal > 1/alpha - 1).
      - `finite_sample_adjust=False` (Dunn et al. 2023 empirical Pooling CDFs): unadjusted equal-donor
        empirical quantile at level 1 - alpha (asymptotic validity, no finite-sample inflation).
    """

    def __init__(
        self,
        detector_name: str = "euclidean_knn",
        k: int = 15,
        alpha: float = 0.10,
        cal_fraction: float = 0.5,
        seed: int = 42,
        finite_sample_adjust: bool = True,
    ):
        self.detector_name = detector_name
        self.k = int(k)
        self.alpha = float(alpha)
        self.cal_fraction = float(cal_fraction)
        self.seed = int(seed)
        self.finite_sample_adjust = bool(finite_sample_adjust)
        self.embedder_ = None
        self.detector_ = None
        self.threshold_: float = np.inf
        self.d_cal_: int = 0

    def fit_from_expression(
        self,
        X_ref: sparse.spmatrix | np.ndarray,
        donors_ref: np.ndarray,
        y_ref: np.ndarray | None,
        embedder_factory: Callable[[], object],
        refit_full_after_cal: bool = False,
    ) -> "SplitDonorCalibrator":
        d_arr = np.asarray(donors_ref, dtype=str)
        y_arr = None if y_ref is None else np.asarray(y_ref, dtype=str)
        uniq_d = sorted(np.unique(d_arr).tolist())
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(uniq_d).tolist()
        n_cal_d = max(1, min(len(uniq_d) - 1, int(round(len(uniq_d) * self.cal_fraction))))
        cal_donors = set(perm[:n_cal_d])
        m_cal = np.array([d in cal_donors for d in d_arr], dtype=bool)
        m_fit = ~m_cal
        self.d_cal_ = n_cal_d

        self.embedder_ = embedder_factory()
        Z_fit = self.embedder_.fit_transform(X_ref[m_fit], d_arr[m_fit])
        Z_cal = self.embedder_.transform(X_ref[m_cal])
        self.detector_ = make_detector(self.detector_name, k=self.k).fit(
            Z_fit, None if y_arr is None else y_arr[m_fit]
        )
        s_cal = self.detector_.score(Z_cal, exclude_self=False)
        d_cal_arr = d_arr[m_cal]
        w_cal = np.empty(s_cal.size, dtype=np.float64)
        for d_id in cal_donors:
            md = d_cal_arr == d_id
            w_cal[md] = 1.0 / (n_cal_d * max(int(md.sum()), 1))

        if self.finite_sample_adjust:
            lvl = float((n_cal_d + 1.0) * (1.0 - self.alpha) / n_cal_d)
        else:
            lvl = float(1.0 - self.alpha)
        self.threshold_ = np.inf if lvl > 1.0 else weighted_upper_quantile(s_cal, w_cal, lvl)

        if refit_full_after_cal:
            self.embedder_ = embedder_factory()
            Z_full = self.embedder_.fit_transform(X_ref, d_arr)
            self.detector_ = make_detector(self.detector_name, k=self.k).fit(Z_full, y_arr)
        return self

    def score_and_flag_expression(self, X_query: sparse.spmatrix | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.embedder_ is not None and self.detector_ is not None
        Zq = self.embedder_.transform(X_query)
        scores = self.detector_.score(Zq, exclude_self=False)
        return Zq, scores, scores > self.threshold_


class MondrianLODODonorCalibrator(LODODonorCalibrator):
    """Cell-type-conditional (Mondrian) Nested LODO calibrator.

    Computes class-specific LODO quantiles q_{alpha, y} for each reference cell type with sufficient
    cross-donor calibration support (>= 2 donors, >= 20 cells), falling back to the global LODO
    threshold for rare lineages; assigns each query cell the threshold of its predicted kNN cell type.
    """

    def __init__(
        self,
        detector_name: str = "euclidean_knn",
        k: int = 15,
        alpha: float = 0.10,
        min_class_donors: int = 2,
        min_class_cells: int = 20,
    ):
        super().__init__(detector_name=detector_name, k=k, alpha=alpha, donor_equal_weight=True)
        self.min_class_donors = int(min_class_donors)
        self.min_class_cells = int(min_class_cells)
        self.class_thresholds_: dict[str, float] = {}
        self.y_ref_: np.ndarray | None = None

    def fit_from_expression(
        self,
        X_ref: sparse.spmatrix | np.ndarray,
        donors_ref: np.ndarray,
        y_ref: np.ndarray | None,
        embedder_factory: Callable[[], object],
    ) -> "MondrianLODODonorCalibrator":
        super().fit_from_expression(X_ref, donors_ref, y_ref, embedder_factory)
        assert self.s_cal_ is not None and y_ref is not None
        y_arr = np.asarray(y_ref, dtype=str)
        d_arr = np.asarray(donors_ref, dtype=str)
        self.y_ref_ = y_arr
        self.class_thresholds_ = {}
        for cls in sorted(np.unique(y_arr).tolist()):
            mc = y_arr == cls
            ds = np.unique(d_arr[mc])
            if ds.size < self.min_class_donors or int(mc.sum()) < self.min_class_cells:
                continue
            sc = self.s_cal_[mc]
            dc = d_arr[mc]
            wc = np.empty(sc.size, dtype=np.float64)
            for d_id in ds:
                md = dc == d_id
                wc[md] = 1.0 / (ds.size * int(md.sum()))
            self.class_thresholds_[cls] = weighted_upper_quantile(sc, wc, 1.0 - self.alpha)
        return self

    def score_and_flag(self, Z_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.detector_ is not None and self.Z_ref_ is not None and self.y_ref_ is not None
        Zq = np.asarray(Z_query, dtype=np.float64)
        scores = self.detector_.score(Zq, exclude_self=False)
        vc = compute_vote_confidence(self.Z_ref_, self.y_ref_, Zq, k=self.k)
        pred = vc["pred_labels"]
        thrs = np.array([self.class_thresholds_.get(str(c), self.threshold_) for c in pred], dtype=np.float64)
        return scores, scores > thrs


class TwoAxisNoveltyAuditor:
    """Unified symmetric 4-quadrant open-set auditor pairing Nested LODO calibration with local D_eff(x).

    Quadrants:
      - `supported-putative-known`      (D_eff >= tau_D, score <= q_LODO): high-diversity putative known transfer.
      - `supported-candidate-anomaly`   (D_eff >= tau_D, score >  q_LODO): high-diversity candidate anomaly.
      - `low-support-putative-known`    (D_eff <  tau_D, score <= q_LODO): low reference donor support; abstain.
      - `low-support-candidate-anomaly` (D_eff <  tau_D, score >  q_LODO): low-support candidate anomaly; review.
    """

    def __init__(
        self,
        detector_name: str = "euclidean_knn",
        k_score: int = 15,
        k_bw: int = 50,
        alpha: float = 0.10,
        deff_threshold: float = 2.0,
        max_folds: int | None = None,
        use_gpu: bool = False,
    ):
        self.detector_name = detector_name
        self.k_score = int(k_score)
        self.k_bw = int(k_bw)
        self.alpha = float(alpha)
        self.deff_threshold = float(deff_threshold)
        self.max_folds = max_folds
        self.use_gpu = bool(use_gpu)
        self.calibrator_ = LODODonorCalibrator(
            detector_name=detector_name,
            k=k_score,
            alpha=alpha,
            max_folds=max_folds,
            use_gpu=use_gpu,
        )
        self.Z_ref_: np.ndarray | None = None
        self.donors_ref_: np.ndarray | None = None
        self.y_ref_: np.ndarray | None = None

    def fit(self, Z_ref: np.ndarray, donors_ref: np.ndarray, y_ref: np.ndarray) -> "TwoAxisNoveltyAuditor":
        """Fit on pre-computed frozen embeddings."""
        self.Z_ref_ = np.asarray(Z_ref, dtype=np.float64)
        self.donors_ref_ = np.asarray(donors_ref, dtype=str)
        self.y_ref_ = np.asarray(y_ref, dtype=str)
        self.calibrator_.fit(self.Z_ref_, self.donors_ref_, self.y_ref_)
        return self

    def fit_from_expression(
        self,
        X_ref: sparse.spmatrix | np.ndarray,
        donors_ref: np.ndarray,
        y_ref: np.ndarray,
        embedder_factory: Callable[[], object],
    ) -> "TwoAxisNoveltyAuditor":
        """Fit with true Nested LODO (or K-fold donor-grouped) embedder refitting on expression."""
        self.donors_ref_ = np.asarray(donors_ref, dtype=str)
        self.y_ref_ = np.asarray(y_ref, dtype=str)
        self.calibrator_.fit_from_expression(X_ref, self.donors_ref_, self.y_ref_, embedder_factory)
        self.Z_ref_ = self.calibrator_.Z_ref_
        return self

    def audit(self, Z_query: np.ndarray) -> dict[str, np.ndarray | float]:
        assert self.Z_ref_ is not None and self.donors_ref_ is not None and self.y_ref_ is not None
        Zq = np.asarray(Z_query, dtype=np.float64)
        scores, is_anom = self.calibrator_.score_and_flag(Zq)
        sup = compute_donor_support(
            self.Z_ref_,
            self.donors_ref_,
            Zq,
            k_bw=self.k_bw,
            deff_threshold=self.deff_threshold,
            use_gpu=self.use_gpu,
        )
        vote = compute_vote_confidence(self.Z_ref_, self.y_ref_, Zq, k=self.k_score, use_gpu=self.use_gpu)
        supported = sup["d_eff"] >= self.deff_threshold
        decisions = np.where(
            supported,
            np.where(is_anom, "supported-candidate-anomaly", "supported-putative-known"),
            np.where(is_anom, "low-support-candidate-anomaly", "low-support-putative-known"),
        )
        return {
            "decisions": decisions,
            "anomaly_score": scores,
            "threshold": self.calibrator_.threshold_,
            "is_anomalous": is_anom,
            "is_supported": supported,
            "d_eff": sup["d_eff"],
            "n_kish": sup["n_kish"],
            "top_donor_share": sup["top_donor_share"],
            "pred_labels": vote["pred_labels"],
            "vote_conf": vote["vote_conf"],
            "entropy_conf": vote["entropy_conf"],
            "dist_vote_conf": vote["dist_vote_conf"],
            "corr_delta": vote["corr_delta"],
        }

    def audit_expression(
        self,
        X_query: sparse.spmatrix | np.ndarray,
        donors_query: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float]:
        assert self.calibrator_.embedder_ is not None
        if donors_query is not None and hasattr(self.calibrator_.embedder_, "_transform_single_batch"):
            Zq = self.calibrator_.embedder_.transform(X_query, donors_query=donors_query)
        else:
            Zq = self.calibrator_.embedder_.transform(X_query)
        return self.audit(Zq)


def evaluate_matched_coverage(
    anomaly_scores: np.ndarray,
    threshold: float,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    novel_mask: np.ndarray,
    axis_scores: dict[str, np.ndarray],
    coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
    seed: int = 42,
) -> dict[str, dict]:
    """Exact tie-broken matched-coverage Risk-Coverage evaluation.

    Uses deterministic seeded tie-breaking so EVERY strategy retains the exact target count
    round(c * M) of query cells (preventing VoteConf==1.0 tie stacking), and evaluates:
      - `sel_label_risk`: misclassification rate (%) among retained known cells.
      - `fpr_known_to_novel`: false-positive novelty rate (%) among retained known cells.
      - `uncond_novel_recall`: unconditional end-to-end novel recall (%) = detected & retained / total novel.
      - `novel_retention`: threshold-free fraction (%) of true novel cells retained at coverage c.
      - `actual_coverage`: verified retained fraction (%) of all query cells.
    """
    is_nov = np.asarray(novel_mask, dtype=bool)
    is_id = ~is_nov
    m_tot = is_nov.size
    n_nov_tot = max(int(is_nov.sum()), 1)
    lbl_err_all = (np.asarray(pred_labels, dtype=str) != np.asarray(true_labels, dtype=str)).astype(float)
    flagged_all = (np.asarray(anomaly_scores, dtype=np.float64) > float(threshold)).astype(float)

    rng = np.random.default_rng(seed)
    tie_noise = rng.uniform(0.0, 1.0, size=m_tot)

    out: dict[str, dict] = {}
    cov_arr = np.asarray(coverages, dtype=np.float64)
    for name, s_all in axis_scores.items():
        s_vec = np.asarray(s_all, dtype=np.float64)
        # Lexicographic descending sort with deterministic seeded tie-breaking
        order_desc = np.lexsort((-tie_noise, -s_vec))

        lr_list, fpr_list, urec_list, nret_list, acov_list = [], [], [], [], []
        for c in coverages:
            n_keep = m_tot if c >= 1.0 else max(1, min(m_tot, int(round(c * m_tot))))
            keep = np.zeros(m_tot, dtype=bool)
            keep[order_desc[:n_keep]] = True
            keep_id = keep & is_id
            keep_nov = keep & is_nov

            lr_list.append(float(np.mean(lbl_err_all[keep_id]) * 100.0) if np.any(keep_id) else 0.0)
            fpr_list.append(float(np.mean(flagged_all[keep_id]) * 100.0) if np.any(keep_id) else 0.0)
            urec_list.append(float(np.sum(flagged_all[keep_nov]) / n_nov_tot * 100.0))
            nret_list.append(float(np.sum(keep_nov) / n_nov_tot * 100.0))
            acov_list.append(float(np.mean(keep) * 100.0))

        ord_i = np.argsort(cov_arr)
        c_asc = cov_arr[ord_i]
        span = max(float(c_asc[-1] - c_asc[0]), 1e-12)
        aurc_lr = float(np.trapezoid(np.asarray(lr_list)[ord_i], c_asc) / span)
        aurc_fpr = float(np.trapezoid(np.asarray(fpr_list)[ord_i], c_asc) / span)
        out[name] = {
            "coverages": list(coverages),
            "actual_coverage": acov_list,
            "sel_label_risk": lr_list,
            "fpr_known_to_novel": fpr_list,
            "uncond_novel_recall": urec_list,
            "novel_retention": nret_list,
            "aurc_label_risk": aurc_lr,
            "aurc_fpr": aurc_fpr,
        }
    return out
