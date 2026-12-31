"""Native Scanpy / AnnData 2-line interface for DonorSupport auditing.

Uses true Nested LODO embedder refitting whenever expression matrices are supplied (embedding_key=None),
and frozen-embedding LODO when an externally pretrained embedding (`embedding_key`) is supplied.
"""

from __future__ import annotations

import numpy as np

from donorsupport.calibration import TwoAxisNoveltyAuditor
from donorsupport.embeddings import SymphonyLODOEmbedder, UnintegratedPCAEmbedder


def audit_reference_support(
    adata_ref,
    adata_query,
    donor_key: str = "donor",
    label_key: str = "cell_type",
    query_donor_key: str | None = None,
    embedding_key: str | None = None,
    detector_name: str = "euclidean_knn",
    use_symphony: bool = False,
    n_hvg: int = 1500,
    n_pcs: int = 30,
    k_score: int = 15,
    k_bw: int = 50,
    alpha: float = 0.10,
    deff_threshold: float = 2.0,
    max_folds: int | None = None,
    use_gpu: bool = False,
    seed: int = 42,
) -> dict:
    """Audit query cells against a multi-donor reference AnnData object and write 4-quadrant results to `adata_query.obs`."""
    if donor_key not in adata_ref.obs.columns:
        raise KeyError(f"donor_key {donor_key!r} missing from adata_ref.obs.")
    if label_key not in adata_ref.obs.columns:
        raise KeyError(f"label_key {label_key!r} missing from adata_ref.obs.")

    donors_ref = adata_ref.obs[donor_key].astype(str).to_numpy()
    labels_ref = adata_ref.obs[label_key].astype(str).to_numpy()

    auditor = TwoAxisNoveltyAuditor(
        detector_name=detector_name,
        k_score=k_score,
        k_bw=k_bw,
        alpha=alpha,
        deff_threshold=deff_threshold,
        max_folds=max_folds,
        use_gpu=use_gpu,
    )

    if embedding_key is not None:
        if embedding_key not in adata_ref.obsm or embedding_key not in adata_query.obsm:
            raise KeyError(f"embedding_key {embedding_key!r} must exist in both adata_ref.obsm and adata_query.obsm.")
        Z_ref = np.asarray(adata_ref.obsm[embedding_key], dtype=np.float64)
        Z_q = np.asarray(adata_query.obsm[embedding_key], dtype=np.float64)
        auditor.fit(Z_ref, donors_ref, labels_ref)
        res = auditor.audit(Z_q)
    else:
        shared_genes = adata_ref.var_names.intersection(adata_query.var_names)
        if len(shared_genes) < 50:
            raise ValueError(f"Only {len(shared_genes)} shared genes between reference and query.")
        X_ref = adata_ref[:, shared_genes].X
        X_q = adata_query[:, shared_genes].X
        k_hvg = min(int(n_hvg), len(shared_genes))
        if use_symphony:
            factory = lambda: SymphonyLODOEmbedder(n_hvg=k_hvg, n_pcs=n_pcs, seed=seed)
        else:
            factory = lambda: UnintegratedPCAEmbedder(n_hvg=k_hvg, n_pcs=n_pcs, seed=seed)
        donors_q = (
            adata_query.obs[query_donor_key].astype(str).to_numpy()
            if (query_donor_key is not None and query_donor_key in adata_query.obs.columns)
            else None
        )
        auditor.fit_from_expression(X_ref, donors_ref, labels_ref, embedder_factory=factory)
        res = auditor.audit_expression(X_q, donors_query=donors_q)

    adata_query.obs["donorsupport_decision"] = res["decisions"]
    adata_query.obs["donorsupport_d_eff"] = res["d_eff"]
    adata_query.obs["donorsupport_n_kish"] = res["n_kish"]
    adata_query.obs["donorsupport_anomaly_score"] = res["anomaly_score"]
    adata_query.obs["donorsupport_pred_label"] = res["pred_labels"]
    adata_query.obs["donorsupport_vote_conf"] = res["vote_conf"]
    adata_query.uns["donorsupport"] = {
        "alpha": alpha,
        "deff_threshold": deff_threshold,
        "lodo_threshold": float(res["threshold"]),
        "n_ref_donors": int(np.unique(donors_ref).size),
        "n_folds_used": int(auditor.calibrator_.n_folds_used_),
        "detector_name": str(detector_name),
        "use_symphony": bool(use_symphony),
        "nested_lodo": bool(embedding_key is None),
        "decision_schema": "four_quadrant",
    }
    return res
