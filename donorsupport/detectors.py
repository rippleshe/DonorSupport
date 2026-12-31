"""Component C: Cross-detector anomaly scorers (CPU BLAS & optional PyTorch CUDA GPU acceleration)
and query-side mapping confidence axes (`VoteConf`, `EntropyConf`, `DistVoteConf`, `CorrDelta`).

Provides one consistent interface across three distinct detector families:
  - `EuclideanKNNDetector`: mean distance to k nearest reference cells in Euclidean space.
  - `CosineKNNDetector`: mean cosine distance (1 - cos) to k nearest L2-normalized reference cells.
  - `DiagonalMahalanobisDetector`: minimum per-class diagonal Mahalanobis distance with exact
    closed-form leave-one-out scoring when `exclude_self=True` (`min_class_cells=10`, `var_floor=1e-3`).

And four query-side mapping confidence axes for orthogonal Risk-Coverage comparison:
  - `vote_conf`: top-1 unweighted k-NN label share.
  - `entropy_conf`: normalized negative Shannon entropy of k-NN votes.
  - `dist_vote_conf`: adaptive-median Gaussian kernel distance-weighted k-NN top-1 vote probability.
  - `corr_delta`: SingleR-style top-1 minus top-2 reference class centroid Pearson correlation margin.
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _sklearn_n_jobs() -> int:
    """Respect single-thread worker sandboxes (OMP_NUM_THREADS=1) to prevent nested joblib oversubscription."""
    return 1 if os.environ.get("OMP_NUM_THREADS") == "1" else -1


def _torch_gpu_topk(A: np.ndarray, B: np.ndarray, k: int, metric: str = "euclidean") -> tuple[np.ndarray, np.ndarray] | None:
    """Chunked exact top-k k-NN on CUDA GPU (bounded VRAM <= 256 MB/chunk); returns None if CUDA unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        m, n = A.shape[0], B.shape[0]
        k_eff = min(int(k), n)
        device = torch.device("cuda")
        # Keep pairwise distance buffer <= 256 MB in float32
        max_elems = 64_000_000
        chunk = max(1, min(m, max_elems // max(n, 1)))
        B_t = torch.as_tensor(np.ascontiguousarray(B, dtype=np.float32), device=device)
        if metric == "cosine":
            B_t = B_t / torch.clamp(torch.linalg.norm(B_t, dim=1, keepdim=True), min=1e-12)
        out_d = np.empty((m, k_eff), dtype=np.float64)
        out_i = np.empty((m, k_eff), dtype=np.int64)
        with torch.no_grad():
            for s in range(0, m, chunk):
                e = min(m, s + chunk)
                A_t = torch.as_tensor(np.ascontiguousarray(A[s:e], dtype=np.float32), device=device)
                if metric == "euclidean":
                    d_mat = torch.cdist(A_t, B_t, p=2.0, compute_mode="use_mm_for_euclid_dist")
                else:
                    A_t = A_t / torch.clamp(torch.linalg.norm(A_t, dim=1, keepdim=True), min=1e-12)
                    d_mat = torch.clamp(1.0 - (A_t @ B_t.T), min=0.0)
                vals, idxs = torch.topk(d_mat, k=k_eff, dim=1, largest=False, sorted=True)
                out_d[s:e] = vals.cpu().numpy().astype(np.float64)
                out_i[s:e] = idxs.cpu().numpy().astype(np.int64)
                del A_t, d_mat, vals, idxs
        del B_t
        return out_d, out_i
    except Exception:
        return None


def _fast_topk_euclidean(
    A: np.ndarray,
    B: np.ndarray,
    k: int,
    use_gpu: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact BLAS-vectorized or chunked CUDA GPU k-nearest Euclidean distances and indices."""
    m, n = A.shape[0], B.shape[0]
    k_eff = min(int(k), n)
    if use_gpu:
        gpu_res = _torch_gpu_topk(A, B, k_eff, metric="euclidean")
        if gpu_res is not None:
            return gpu_res
    if m * n <= 4_000_000:
        a2 = np.sum(A * A, axis=1, keepdims=True)
        b2 = np.sum(B * B, axis=1, keepdims=True).T
        d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
        if k_eff < n:
            idx = np.argpartition(d2, k_eff - 1, axis=1)[:, :k_eff]
            rows = np.arange(m)[:, None]
            d2_k = d2[rows, idx]
            order = np.argsort(d2_k, axis=1)
            idx = idx[rows, order]
            d2_k = d2_k[rows, order]
        else:
            order = np.argsort(d2, axis=1)
            idx = order
            d2_k = np.take_along_axis(d2, order, axis=1)
        return np.sqrt(d2_k), idx
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean", n_jobs=_sklearn_n_jobs()).fit(B)
    return nn.kneighbors(A, n_neighbors=k_eff)


def _fast_topk_cosine(
    A_u: np.ndarray,
    B_u: np.ndarray,
    k: int,
    use_gpu: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact BLAS-vectorized or chunked CUDA GPU k-nearest cosine distances (1 - cos)."""
    m, n = A_u.shape[0], B_u.shape[0]
    k_eff = min(int(k), n)
    if use_gpu:
        gpu_res = _torch_gpu_topk(A_u, B_u, k_eff, metric="cosine")
        if gpu_res is not None:
            return gpu_res
    if m * n <= 25_000_000:
        d = np.maximum(1.0 - (A_u @ B_u.T), 0.0)
        if k_eff < n:
            idx = np.argpartition(d, k_eff - 1, axis=1)[:, :k_eff]
            rows = np.arange(m)[:, None]
            d_k = d[rows, idx]
            order = np.argsort(d_k, axis=1)
            idx = idx[rows, order]
            d_k = d_k[rows, order]
        else:
            order = np.argsort(d, axis=1)
            idx = order
            d_k = np.take_along_axis(d, order, axis=1)
        return d_k, idx
    nn = NearestNeighbors(n_neighbors=k_eff, metric="cosine", n_jobs=_sklearn_n_jobs()).fit(B_u)
    d, idx = nn.kneighbors(A_u, n_neighbors=k_eff)
    return np.maximum(d, 0.0), idx


class EuclideanKNNDetector:
    """Mean Euclidean distance to k nearest reference neighbors."""

    name = "Euclidean_kNN"

    def __init__(self, k: int = 15, use_gpu: bool = False):
        self.k = int(k)
        self.use_gpu = bool(use_gpu)
        self.Z_ref_: np.ndarray | None = None

    def fit(self, Z_ref: np.ndarray, y_ref: np.ndarray | None = None) -> "EuclideanKNNDetector":
        _ = y_ref
        self.Z_ref_ = np.ascontiguousarray(Z_ref, dtype=np.float64)
        return self

    def score(self, Z_query: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        assert self.Z_ref_ is not None
        Zq = np.ascontiguousarray(Z_query, dtype=np.float64)
        k_req = min(self.k + (1 if exclude_self else 0), self.Z_ref_.shape[0])
        d, _ = _fast_topk_euclidean(Zq, self.Z_ref_, k_req, use_gpu=self.use_gpu)
        return d[:, 1:].mean(axis=1) if exclude_self else d[:, : min(self.k, d.shape[1])].mean(axis=1)

    def kneighbors(self, Z_query: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        assert self.Z_ref_ is not None
        k_req = min(self.k if k is None else int(k), self.Z_ref_.shape[0])
        return _fast_topk_euclidean(
            np.ascontiguousarray(Z_query, dtype=np.float64), self.Z_ref_, k_req, use_gpu=self.use_gpu
        )


class CosineKNNDetector:
    """Mean cosine distance (1 - cos) to k nearest reference neighbors on the unit sphere."""

    name = "Cosine_kNN"

    def __init__(self, k: int = 15, use_gpu: bool = False):
        self.k = int(k)
        self.use_gpu = bool(use_gpu)
        self.U_ref_: np.ndarray | None = None

    @staticmethod
    def _norm(Z: np.ndarray) -> np.ndarray:
        arr = np.asarray(Z, dtype=np.float64)
        return np.ascontiguousarray(arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12))

    def fit(self, Z_ref: np.ndarray, y_ref: np.ndarray | None = None) -> "CosineKNNDetector":
        _ = y_ref
        self.U_ref_ = self._norm(Z_ref)
        return self

    def score(self, Z_query: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        assert self.U_ref_ is not None
        Uq = self._norm(Z_query)
        k_req = min(self.k + (1 if exclude_self else 0), self.U_ref_.shape[0])
        d, _ = _fast_topk_cosine(Uq, self.U_ref_, k_req, use_gpu=self.use_gpu)
        return d[:, 1:].mean(axis=1) if exclude_self else d[:, : min(self.k, d.shape[1])].mean(axis=1)


class DiagonalMahalanobisDetector:
    """Minimum class-centroid diagonal Mahalanobis distance with exact closed-form LOO scoring."""

    name = "Diag_Mahalanobis"

    def __init__(self, min_class_cells: int = 10, var_floor: float = 1e-3):
        self.min_class_cells = int(min_class_cells)
        self.var_floor = float(var_floor)
        self.classes_: np.ndarray | None = None
        self.counts_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.inv_vars_: np.ndarray | None = None
        self.y_ref_: np.ndarray | None = None

    def fit(self, Z_ref: np.ndarray, y_ref: np.ndarray | None = None) -> "DiagonalMahalanobisDetector":
        Zr = np.asarray(Z_ref, dtype=np.float64)
        if y_ref is None:
            self.y_ref_ = np.full(Zr.shape[0], "__all__", dtype=str)
            self.classes_ = np.array(["__all__"], dtype=str)
            self.counts_ = np.array([Zr.shape[0]], dtype=np.float64)
            self.means_ = Zr.mean(axis=0, keepdims=True)
            v = Zr.var(axis=0, ddof=1 if Zr.shape[0] > 1 else 0, keepdims=True)
            self.vars_ = v
            self.inv_vars_ = 1.0 / np.maximum(v, self.var_floor)
            return self

        y_arr = np.asarray(y_ref, dtype=str)
        self.y_ref_ = y_arr
        classes, counts, means, raw_vars = [], [], [], []
        for cls in sorted(np.unique(y_arr).tolist()):
            sub = Zr[y_arr == cls]
            if sub.shape[0] < self.min_class_cells:
                continue
            classes.append(cls)
            counts.append(float(sub.shape[0]))
            means.append(sub.mean(axis=0))
            raw_vars.append(sub.var(axis=0, ddof=1))
        if not means:
            classes.append("__all__")
            counts.append(float(Zr.shape[0]))
            means.append(Zr.mean(axis=0))
            raw_vars.append(Zr.var(axis=0, ddof=1 if Zr.shape[0] > 1 else 0))
        self.classes_ = np.asarray(classes, dtype=str)
        self.counts_ = np.asarray(counts, dtype=np.float64)
        self.means_ = np.vstack(means)
        self.vars_ = np.vstack(raw_vars)
        self.inv_vars_ = 1.0 / np.maximum(self.vars_, self.var_floor)
        return self

    def score(self, Z_query: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        assert self.means_ is not None and self.inv_vars_ is not None and self.vars_ is not None
        assert self.classes_ is not None and self.counts_ is not None
        Zq = np.asarray(Z_query, dtype=np.float64)
        diff2 = (Zq[:, None, :] - self.means_[None, :, :]) ** 2
        d2 = np.sum(diff2 * self.inv_vars_[None, :, :], axis=2)  # (M, C)

        if exclude_self and self.y_ref_ is not None and Zq.shape[0] == self.y_ref_.shape[0]:
            # Fully vectorized exact closed-form LOO mean and unbiased variance per class
            for c_idx, cls in enumerate(self.classes_.tolist()):
                n_c = self.counts_[c_idx]
                if n_c <= 3.0:
                    continue
                m_c = self.y_ref_ == cls
                if not np.any(m_c):
                    continue
                diff_c = Zq[m_c] - self.means_[c_idx]  # (n_c, p)
                diff_loo = (n_c / (n_c - 1.0)) * diff_c
                ss_loo = (n_c - 1.0) * self.vars_[c_idx] - (n_c / (n_c - 1.0)) * (diff_c ** 2)
                var_loo = np.maximum(ss_loo / (n_c - 2.0), self.var_floor)
                d2[m_c, c_idx] = np.sum((diff_loo ** 2) / var_loo, axis=1)

        return np.sqrt(np.maximum(np.min(d2, axis=1), 0.0))


def make_detector(name: str, k: int = 15, use_gpu: bool = False):
    """Factory helper returning a standardized anomaly detector."""
    key = name.lower()
    if key in ("euclidean", "euclidean_knn", "knn"):
        return EuclideanKNNDetector(k=k, use_gpu=use_gpu)
    if key in ("cosine", "cosine_knn", "spherical"):
        return CosineKNNDetector(k=k, use_gpu=use_gpu)
    if key in ("mahalanobis", "diag_mahalanobis"):
        return DiagonalMahalanobisDetector()
    raise ValueError(f"Unknown detector {name!r}.")


def compute_vote_confidence(
    Z_ref: np.ndarray,
    y_ref: np.ndarray,
    Z_query: np.ndarray,
    k: int = 15,
    knn_indices: np.ndarray | None = None,
    knn_dists: np.ndarray | None = None,
    use_gpu: bool = False,
) -> dict[str, np.ndarray]:
    """Compute kNN predicted label plus four query-side mapping confidence axes:
      - `vote_conf`: top-1 unweighted k-NN vote share.
      - `entropy_conf`: normalized negative Shannon entropy of unweighted votes.
      - `dist_vote_conf`: adaptive-median Gaussian kernel distance-weighted top-1 soft vote probability.
      - `corr_delta`: SingleR-style top-1 minus top-2 reference class-centroid Pearson correlation margin.
    """
    Zr = np.ascontiguousarray(Z_ref, dtype=np.float64)
    Zq = np.ascontiguousarray(Z_query, dtype=np.float64)
    y_arr = np.asarray(y_ref, dtype=str)
    uniq_y, y_int = np.unique(y_arr, return_inverse=True)
    n_cls = uniq_y.size

    if knn_indices is None or knn_dists is None:
        k_eff = min(int(k), Zr.shape[0])
        knn_dists, knn_indices = _fast_topk_euclidean(Zq, Zr, k_eff, use_gpu=use_gpu)
    else:
        k_eff = knn_indices.shape[1]

    m = knn_indices.shape[0]
    rows = np.repeat(np.arange(m), k_eff)
    nbr_cls = y_int[knn_indices.ravel()]

    # 1. Unweighted vote confidence & entropy
    counts = np.zeros((m, n_cls), dtype=np.float64)
    np.add.at(counts, (rows, nbr_cls), 1.0)
    probs = counts / float(k_eff)
    top_idx = np.argmax(probs, axis=1)
    vote_conf = probs[np.arange(m), top_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(probs > 0.0, probs * np.log(np.maximum(probs, 1e-12)), 0.0), axis=1)
    max_ent = np.log(max(n_cls, 2))
    neg_entropy_conf = 1.0 - ent / max(max_ent, 1e-12)

    # 2. Adaptive-median Gaussian kernel distance-weighted k-NN confidence (Azimuth/distance-soft vote)
    bw = np.median(knn_dists, axis=1, keepdims=True)
    bw = np.where(bw > 1e-12, bw, np.maximum(np.max(knn_dists, axis=1, keepdims=True), 1e-12))
    w = np.exp(-0.5 * (knn_dists / bw) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-18)
    w_probs = np.zeros((m, n_cls), dtype=np.float64)
    np.add.at(w_probs, (rows, nbr_cls), w.ravel())
    dist_vote_conf = np.max(w_probs, axis=1)

    # 3. SingleR-style class-centroid Pearson correlation margin (top1 - top2)
    centroids = np.zeros((n_cls, Zr.shape[1]), dtype=np.float64)
    for c_i in range(n_cls):
        centroids[c_i] = Zr[y_int == c_i].mean(axis=0)
    c_cent = centroids - centroids.mean(axis=1, keepdims=True)
    c_unit = c_cent / np.maximum(np.linalg.norm(c_cent, axis=1, keepdims=True), 1e-12)
    q_cent = Zq - Zq.mean(axis=1, keepdims=True)
    q_unit = q_cent / np.maximum(np.linalg.norm(q_cent, axis=1, keepdims=True), 1e-12)
    corr_mat = q_unit @ c_unit.T  # (M, n_cls)
    if n_cls >= 2:
        part = np.partition(corr_mat, n_cls - 2, axis=1)
        corr_delta = part[:, -1] - part[:, -2]
    else:
        corr_delta = corr_mat[:, 0]

    return {
        "pred_labels": uniq_y[top_idx],
        "vote_conf": vote_conf,
        "entropy_conf": neg_entropy_conf,
        "dist_vote_conf": dist_vote_conf,
        "corr_delta": corr_delta,
    }


compute_mapping_confidence_axes = compute_vote_confidence
