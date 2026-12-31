"""Self-contained synthetic AnnData smoke test for DonorSupport."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.anndata_io import audit_reference_support


def run_synthetic_demo() -> None:
    rng = np.random.default_rng(42)
    n_genes = 200
    # Build 4-donor reference with 3 cell types (Type2 monopolized by D0!)
    X_list, d_list, y_list = [], [], []
    ct_centers = {
        "Type0": rng.uniform(0.0, 1.5, size=(1, n_genes)),
        "Type1": rng.uniform(0.0, 1.5, size=(1, n_genes)),
        "Type2_Monopoly": rng.uniform(0.0, 1.5, size=(1, n_genes)),
    }
    donor_shifts = {f"D{i}": rng.normal(0.0, 0.15, size=(1, n_genes)) for i in range(5)}

    for d_i in range(4):
        dn = f"D{d_i}"
        for ct in ("Type0", "Type1"):
            X_list.append(np.maximum(ct_centers[ct] + donor_shifts[dn] + rng.normal(0.0, 0.35, size=(60, n_genes)), 0.0))
            d_list.extend([dn] * 60)
            y_list.extend([ct] * 60)
    # Type2_Monopoly populated ONLY by D0
    X_list.append(np.maximum(ct_centers["Type2_Monopoly"] + donor_shifts["D0"] + rng.normal(0.0, 0.35, size=(80, n_genes)), 0.0))
    d_list.extend(["D0"] * 80)
    y_list.extend(["Type2_Monopoly"] * 80)

    genes = [f"Gene_{i:03d}" for i in range(n_genes)]
    adata_ref = ad.AnnData(
        X=np.vstack(X_list).astype(np.float32),
        obs=pd.DataFrame({"donor": d_list, "cell_type": y_list}),
        var=pd.DataFrame(index=genes),
    )

    # Unseen donor D4 query: Type0 (known), Type2_Monopoly (unsupported), Novel (true novel)
    novel_center = rng.uniform(0.0, 1.8, size=(1, n_genes)) + 1.2
    X_q = np.vstack([
        np.maximum(ct_centers["Type0"] + donor_shifts["D4"] + rng.normal(0.0, 0.35, size=(40, n_genes)), 0.0),
        np.maximum(ct_centers["Type2_Monopoly"] + donor_shifts["D4"] + rng.normal(0.0, 0.35, size=(40, n_genes)), 0.0),
        np.maximum(novel_center + donor_shifts["D4"] + rng.normal(0.0, 0.35, size=(40, n_genes)), 0.0),
    ]).astype(np.float32)
    adata_q = ad.AnnData(
        X=X_q,
        obs=pd.DataFrame({"true_type": ["Type0"] * 40 + ["Type2_Monopoly"] * 40 + ["Novel"] * 40}),
        var=pd.DataFrame(index=genes),
    )

    res = audit_reference_support(adata_ref, adata_q, donor_key="donor", label_key="cell_type", n_hvg=150, n_pcs=15, k_bw=35)
    print("Synthetic AnnData two-axis audit summary:")
    print(pd.crosstab(adata_q.obs["true_type"], adata_q.obs["donorsupport_decision"]))
    assert adata_q.obs.loc[adata_q.obs["true_type"] == "Type2_Monopoly", "donorsupport_decision"].str.startswith("low-support-").mean() > 0.85
    assert (adata_q.obs.loc[adata_q.obs["true_type"] == "Type0", "donorsupport_decision"] == "supported-putative-known").mean() > 0.70
    assert adata_q.uns["donorsupport"]["decision_schema"] == "four_quadrant"
    print(f"[PASS] AnnData 4-quadrant quickstart verified (LODO threshold={res['threshold']:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.parse_args()
    run_synthetic_demo()
