"""Component D: Vectorized O(k)-per-cell local donor-support and concentration auditor.

Computes for every query cell x:
  - Normalized Gaussian local kernel weights w_i(x) over the k_bw nearest reference neighbors
    (closed-form adaptive bandwidth sigma(x) = median neighbor distance, scale-invariant above
    the 1e-12 numerical zero-distance floor; avoids iterative per-cell perplexity binary search
    used by atlas-internal LISI / iLISI [Korsunsky et al., Nature Methods 2019] and directly
    supports reference-to-query projection).
  - Donor-blind Kish effective cell count: N_Kish(x) = (sum_i w_i(x)^2)^{-1} in [1, k_bw].
  - Local effective donor support (Hill-2 / inverse Simpson index):
    D_eff(x) = (sum_d W_d(x)^2)^{-1} in [1, D], where W_d(x) = sum_{i: d_i = d} w_i(x).
  - Top-1 donor dominance share: max_d W_d(x) in [1/D, 1].

Two-tier interpretive convention:
  - D_eff(x) < 2.0: insufficient multi-donor support (strictly fewer than two equally weighted donors;
    note that an almost balanced 2-donor niche p=(0.51, 0.49) gives D_eff = 1.9992 < 2.0).
  - D_eff(x) < 1.5 (or top-1 donor share >= 80%): severe single-donor concentration / monopoly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from donorsupport.detectors import _fast_topk_cosine, _fast_topk_euclidean


def compute_donor_support(
    Z_ref: np.ndarray,
    donors_ref: np.ndarray,
    Z_query: np.ndarray,
    k_bw: int = 50,
    exclude_self: bool = False,
    metric: str = "euclidean",
    deff_threshold: float = 2.0,
    use_gpu: bool = False,
) -> dict[str, np.ndarray]:
    """Compute vectorized local effective donor support D_eff(x) and donor-blind N_Kish(x).

    Uses adaptive local median bandwidth sigma(x) with fallback to max(dists) and numerical floor 1e-12
    when median(dists) <= 1e-12, preserving scale invariance under positive coordinate rescaling whenever
    both original and rescaled median distances remain above the 1e-12 numerical floor.
    """
    Zr = np.ascontiguousarray(Z_ref, dtype=np.float64)
    Zq = np.ascontiguousarray(Z_query, dtype=np.float64)
    d_arr = np.asarray(donors_ref, dtype=str)
    uniq_d, d_int = np.unique(d_arr, return_inverse=True)
    n_donors = uniq_d.size

    n_ref = Zr.shape[0]
    k_eff = min(int(k_bw), n_ref - (1 if exclude_self else 0))
    k_req = k_eff + (1 if exclude_self else 0)
    if metric == "euclidean":
        dists, idxs = _fast_topk_euclidean(Zq, Zr, k_req, use_gpu=use_gpu)
    elif metric == "cosine":
        Zr_u = Zr / np.maximum(np.linalg.norm(Zr, axis=1, keepdims=True), 1e-12)
        Zq_u = Zq / np.maximum(np.linalg.norm(Zq, axis=1, keepdims=True), 1e-12)
        dists, idxs = _fast_topk_cosine(Zq_u, Zr_u, k_req, use_gpu=use_gpu)
    else:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k_req, metric=metric, n_jobs=-1).fit(Zr)
        dists, idxs = nn.kneighbors(Zq, n_neighbors=k_req)
    if exclude_self:
        dists = dists[:, 1:]
        idxs = idxs[:, 1:]

    # Adaptive local median bandwidth (scale-invariant whenever median distance > 1e-12 floor)
    bw = np.median(dists, axis=1, keepdims=True)
    bw = np.where(bw > 1e-12, bw, np.maximum(np.max(dists, axis=1, keepdims=True), 1e-12))
    w = np.exp(-0.5 * (dists / bw) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-18)

    n_kish = 1.0 / np.maximum(np.sum(w ** 2, axis=1), 1e-18)

    # Fully vectorized donor weight aggregation W_d(x) of shape (M, D)
    m = Zq.shape[0]
    W_d = np.zeros((m, n_donors), dtype=np.float64)
    rows = np.repeat(np.arange(m), k_eff)
    np.add.at(W_d, (rows, d_int[idxs.ravel()]), w.ravel())

    d_eff = 1.0 / np.maximum(np.sum(W_d ** 2, axis=1), 1e-18)
    top_donor_share = np.max(W_d, axis=1)
    top_donor_id = uniq_d[np.argmax(W_d, axis=1)]
    is_monopoly = d_eff < float(deff_threshold)

    return {
        "d_eff": d_eff,
        "n_kish": n_kish,
        "top_donor_share": top_donor_share,
        "top_donor_id": top_donor_id,
        "donor_weights": W_d,
        "unique_donors": uniq_d,
        "is_monopoly": is_monopoly,
    }


def summarize_monopolies(
    cell_types: np.ndarray,
    d_eff: np.ndarray,
    top_donor_share: np.ndarray,
    n_kish: np.ndarray,
    deff_threshold: float = 2.0,
    severe_threshold: float = 1.5,
) -> pd.DataFrame:
    """Aggregate local donor-support audit statistics per cell type (two-tier support/concentration)."""
    ct_arr = np.asarray(cell_types, dtype=str)
    rows = []
    for ct in sorted(np.unique(ct_arr).tolist()):
        m = ct_arr == ct
        rows.append({
            "cell_type": ct,
            "n_cells": int(m.sum()),
            "mean_d_eff": float(np.mean(d_eff[m])),
            "median_d_eff": float(np.median(d_eff[m])),
            "pct_below_deff2": float(np.mean(d_eff[m] < deff_threshold) * 100.0),
            "pct_below_deff1p5": float(np.mean(d_eff[m] < severe_threshold) * 100.0),
            "pct_top_donor_ge80": float(np.mean(top_donor_share[m] >= 0.80) * 100.0),
            "mean_top_donor_share": float(np.mean(top_donor_share[m]) * 100.0),
            "mean_n_kish": float(np.mean(n_kish[m])),
        })
    return pd.DataFrame(rows).sort_values("pct_below_deff2", ascending=False).reset_index(drop=True)
