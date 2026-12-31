"""Component B: Unified donor-isolated representation backends (PCA, Symphony-LODO, Harmony-Joint).

Standardizes ALL benchmarks onto ONE consistent representation contract:
  - Top `n_hvg=1500` high-variance genes selected strictly on training cells (zero query leakage).
  - `n_pcs=30` principal components (standardized z-scored genes fitted on training cells only;
    intermediate gene matrices use float32 to halve RAM and accelerate truncated SVD while emitting
    float64 low-dimensional embeddings for downstream distance precision).
  - Pluggable batch-integration backends:
      1. `UnintegratedPCAEmbedder`: isolates inter-donor shift cleanly without integration hyperparameters.
      2. `SymphonyLODOEmbedder`: reference-frozen, query-batch ridge projection (transductive within the
         query donor batch). Harmonizes training donors via Harmony, freezes reference soft-cluster
         centroids, and projects query donor batches via closed-form Symphony ridge regression without
         modifying reference coordinates. Reduces identically to PCA when D_train == 1.
      3. `HarmonyJointEmbedder`: pooled Harmony on reference + query donors together to quantify the
         classic over-integration vs. novel-recall trade-off.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def optimal_cpu_workers(n_jobs: int, per_worker_mb: int = 320, max_cap: int = 10) -> int:
    """Choose RAM-safe physical CPU worker count maximizing throughput without pagefile thrashing."""
    try:
        import psutil

        phys = psutil.cpu_count(logical=False) or (os.cpu_count() or 4)
        avail_mb = psutil.virtual_memory().available / (1024.0 ** 2)
        # Keep >= 900 MB headroom for OS & main process
        mem_cap = max(1, int((avail_mb - 900.0) // max(per_worker_mb, 128)))
        return max(1, min(int(n_jobs), int(phys), int(max_cap), mem_cap))
    except Exception:
        return max(1, min(int(n_jobs), int(max_cap), os.cpu_count() or 4))


def _sparse_col_mean_var(X: sparse.spmatrix | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if sparse.issparse(X):
        X_csr = X.tocsr()
        mu = np.asarray(X_csr.mean(axis=0)).ravel().astype(np.float64)
        X_sq = X_csr.copy()
        X_sq.data = X_sq.data.astype(np.float64) ** 2
        var = np.asarray(X_sq.mean(axis=0)).ravel().astype(np.float64) - mu ** 2
        return mu, np.maximum(var, 0.0)
    arr = np.asarray(X, dtype=np.float64)
    return arr.mean(axis=0), arr.var(axis=0)


def _slice_dense(X: sparse.spmatrix | np.ndarray, col_idx: np.ndarray, dtype=np.float32) -> np.ndarray:
    if sparse.issparse(X):
        return X.tocsc()[:, col_idx].toarray().astype(dtype, copy=False)
    return np.asarray(X[:, col_idx], dtype=dtype)


class UnintegratedPCAEmbedder:
    """Donor-isolated HVG selection + gene standardization + float32 truncated SVD fitted strictly on training donors."""

    def __init__(self, n_hvg: int = 1500, n_pcs: int = 30, standardize: bool = True, seed: int = 42):
        self.n_hvg = int(n_hvg)
        self.n_pcs = int(n_pcs)
        self.standardize = bool(standardize)
        self.seed = int(seed)
        self.hvg_idx_: np.ndarray | None = None
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.V_: np.ndarray | None = None

    def fit_transform(self, X_train: sparse.spmatrix | np.ndarray, donors_train: np.ndarray | None = None) -> np.ndarray:
        _ = donors_train
        _, var = _sparse_col_mean_var(X_train)
        k_hvg = min(self.n_hvg, X_train.shape[1])
        self.hvg_idx_ = np.argsort(var)[::-1][:k_hvg]
        Xr = _slice_dense(X_train, self.hvg_idx_, dtype=np.float32)
        self.mu_ = Xr.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        if self.standardize:
            sd = Xr.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            self.sd_ = np.where(sd > 1e-8, sd, np.float32(1.0))
            Xc = np.clip((Xr - self.mu_) / self.sd_, np.float32(-10.0), np.float32(10.0))
        else:
            self.sd_ = np.ones_like(self.mu_)
            Xc = Xr - self.mu_
        n_comp = min(self.n_pcs, Xc.shape[0] - 1, Xc.shape[1] - 1)
        _, _, Vt = randomized_svd(Xc, n_components=n_comp, n_iter=4, random_state=self.seed)
        self.V_ = Vt.T.astype(np.float32, copy=False)
        return (Xc @ self.V_).astype(np.float64)

    def transform(self, X_query: sparse.spmatrix | np.ndarray) -> np.ndarray:
        assert self.hvg_idx_ is not None and self.mu_ is not None and self.sd_ is not None and self.V_ is not None
        Xq = _slice_dense(X_query, self.hvg_idx_, dtype=np.float32)
        if self.standardize:
            Xc = np.clip((Xq - self.mu_) / self.sd_, np.float32(-10.0), np.float32(10.0))
        else:
            Xc = Xq - self.mu_
        return (Xc @ self.V_).astype(np.float64)


class SymphonyLODOEmbedder:
    """Reference-frozen, query-batch Symphony ridge-projected embedder (Kang et al., Nat. Commun. 2021).

    On training donors:
      - If D_train == 1, batch integration is mathematically undefined and reduces identically to UnintegratedPCA.
      - If D_train >= 2, runs Harmony on training donors ONLY, freezes the resulting soft-cluster
        centroids (Y_cos) and sufficient statistics, and projects each held-out query donor batch via
        closed-form Symphony ridge regression (transductive within the query donor batch; reference
        coordinates remain strictly frozen and query labels are never accessed).
    """

    def __init__(
        self,
        n_hvg: int = 1500,
        n_pcs: int = 30,
        standardize: bool = True,
        sigma: float = 0.1,
        ridge_lambda: float = 1.0,
        seed: int = 42,
    ):
        self.pca = UnintegratedPCAEmbedder(n_hvg=n_hvg, n_pcs=n_pcs, standardize=standardize, seed=seed)
        self.sigma = float(sigma)
        self.ridge_lambda = float(ridge_lambda)
        self.seed = int(seed)
        self.harmonized_: bool = False
        self.Y_cos_: np.ndarray | None = None
        self.Nr_: np.ndarray | None = None
        self.C_ref_: np.ndarray | None = None

    @staticmethod
    def _row_l2_norm(Z: np.ndarray) -> np.ndarray:
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    def fit_transform(self, X_train: sparse.spmatrix | np.ndarray, donors_train: np.ndarray) -> np.ndarray:
        import harmonypy as hm

        Z_pca = self.pca.fit_transform(X_train)
        d_str = np.asarray(donors_train, dtype=str)
        if np.unique(d_str).size < 2:
            self.harmonized_ = False
            return Z_pca

        meta = pd.DataFrame({"donor": d_str})
        n_clust = min(max(10, int(np.sqrt(Z_pca.shape[0]) / 2.0)), 60, Z_pca.shape[0] // 10)
        ho = hm.run_harmony(
            Z_pca,
            meta,
            "donor",
            nclust=n_clust,
            sigma=self.sigma,
            max_iter_harmony=15,
            random_state=self.seed,
            verbose=False,
        )
        Z_corr = np.asarray(ho.Z_corr, dtype=np.float64)
        if Z_corr.shape[0] != Z_pca.shape[0] and Z_corr.shape[1] == Z_pca.shape[0]:
            Z_corr = Z_corr.T
        R_ref = np.asarray(ho.R, dtype=np.float64)
        if R_ref.shape[1] != Z_pca.shape[0] and R_ref.shape[0] == Z_pca.shape[0]:
            R_ref = R_ref.T  # shape (K_clust, N_ref)
        Y_cos = np.asarray(ho.Y, dtype=np.float64)
        if Y_cos.shape[0] != Z_pca.shape[1] and Y_cos.shape[1] == Z_pca.shape[1]:
            Y_cos = Y_cos.T  # shape (d, K_clust)
        self.Y_cos_ = Y_cos / np.maximum(np.linalg.norm(Y_cos, axis=0, keepdims=True), 1e-12)
        # Sufficient statistics per Harmony soft cluster for Symphony closed-form query mapping
        self.Nr_ = R_ref.sum(axis=1)  # (K,)
        self.C_ref_ = R_ref @ Z_corr  # (K, d)
        self.harmonized_ = True
        return Z_corr

    def _transform_single_batch(self, X_query: sparse.spmatrix | np.ndarray) -> np.ndarray:
        Zq = self.pca.transform(X_query)
        if not self.harmonized_:
            return Zq
        assert self.Y_cos_ is not None and self.Nr_ is not None and self.C_ref_ is not None
        Zq_cos = self._row_l2_norm(Zq)
        dist = 2.0 * (1.0 - self.Y_cos_.T @ Zq_cos.T)  # (K, N_q)
        logits = -dist / max(self.sigma, 1e-6)
        logits -= np.max(logits, axis=0, keepdims=True)
        R_q = np.exp(logits)
        R_q /= np.maximum(R_q.sum(axis=0, keepdims=True), 1e-12)
        Z_out = Zq.copy()
        K_c = R_q.shape[0]
        for k in range(K_c):
            rq = R_q[k]
            nq_k = float(rq.sum())
            if nq_k < 1e-6:
                continue
            nr_k = float(self.Nr_[k])
            sum_zq = rq @ Zq
            a11 = nr_k + nq_k + 1e-6
            a12 = nq_k
            a22 = nq_k + self.ridge_lambda
            det = max(a11 * a22 - a12 * a12, 1e-12)
            rhs1 = self.C_ref_[k] + sum_zq
            rhs2 = sum_zq
            delta_k = (-a12 * rhs1 + a11 * rhs2) / det
            Z_out -= np.outer(rq, delta_k)
        return Z_out

    def transform(self, X_query: sparse.spmatrix | np.ndarray, donors_query: np.ndarray | None = None) -> np.ndarray:
        if donors_query is None:
            return self._transform_single_batch(X_query)
        dq = np.asarray(donors_query, dtype=str)
        uniq = np.unique(dq)
        if uniq.size <= 1:
            return self._transform_single_batch(X_query)
        out = np.empty((X_query.shape[0], self.pca.V_.shape[1]), dtype=np.float64)
        for d_id in uniq:
            m = dq == d_id
            out[m] = self._transform_single_batch(X_query[m])
        return out


class HarmonyJointEmbedder:
    """Pooled Harmony on reference + query donors together (quantifies over-integration vs. novel recall)."""

    def __init__(self, n_hvg: int = 1500, n_pcs: int = 30, standardize: bool = True, sigma: float = 0.1, seed: int = 42):
        self.pca = UnintegratedPCAEmbedder(n_hvg=n_hvg, n_pcs=n_pcs, standardize=standardize, seed=seed)
        self.sigma = float(sigma)
        self.seed = int(seed)

    def fit_transform_pair(
        self,
        X_train: sparse.spmatrix | np.ndarray,
        donors_train: np.ndarray,
        X_query: sparse.spmatrix | np.ndarray,
        donors_query: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        import harmonypy as hm

        Z_tr = self.pca.fit_transform(X_train)
        Z_q = self.pca.transform(X_query)
        Z_all = np.vstack([Z_tr, Z_q])
        d_all = np.concatenate([np.asarray(donors_train, dtype=str), np.asarray(donors_query, dtype=str)])
        if np.unique(d_all).size < 2:
            return Z_tr, Z_q
        meta = pd.DataFrame({"donor": d_all})
        n_clust = min(max(10, int(np.sqrt(Z_all.shape[0]) / 2.0)), 60, Z_all.shape[0] // 10)
        ho = hm.run_harmony(
            Z_all,
            meta,
            "donor",
            nclust=n_clust,
            sigma=self.sigma,
            max_iter_harmony=15,
            random_state=self.seed,
            verbose=False,
        )
        Z_corr = np.asarray(ho.Z_corr, dtype=np.float64)
        if Z_corr.shape[0] != Z_all.shape[0] and Z_corr.shape[1] == Z_all.shape[0]:
            Z_corr = Z_corr.T
        n_tr = Z_tr.shape[0]
        return Z_corr[:n_tr], Z_corr[n_tr:]
