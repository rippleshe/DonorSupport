"""Export lightweight tracked dataset provenance, SHA-256 checksums, barcode/lane manifests,
and Baron acinar held-out LODO composition breakdown to `results/provenance/`.

Resolves independent reconstruction & provenance verification across all four raw dataset sources:
  1. Baron Human Pancreas (GSE84133; 4 raw count CSV.GZ files)
  2. HCA Human Heart 20k (scvi-tools `heart_cell_atlas_subsampled` 20,000-cell raw UMI archive)
  3. Lee2020 COVID-19 PBMC (GSE149689; all 20 donors SW103-SW122 with exact exclusion criteria)
  4. Kang Human PBMC (GSE96583; 8,007 unstimulated control barcodes, lane suffix `-1`, Demuxlet status)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.data import (
    _resolve_baron_dir,
    _resolve_hca_heart_path,
    _resolve_kang_paths,
    _resolve_lee2020_path,
    load_baron_pancreas,
)

RESULTS_DIR = REPO_ROOT / "results"
PROV_DIR = RESULTS_DIR / "provenance"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_provenance() -> None:
    PROV_DIR.mkdir(parents=True, exist_ok=True)
    files_meta: list[dict] = []

    # 1. Baron Pancreas raw CSV.GZ checksums
    baron_dir = _resolve_baron_dir()
    for i in range(1, 5):
        p = baron_dir / f"baron_human{i}.csv.gz"
        df = pd.read_csv(p, usecols=[0, 1, 2])
        files_meta.append({
            "dataset": "Baron_Pancreas",
            "filename": p.name,
            "bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
            "n_rows": int(len(df)),
            "matrix_scale": "raw_integer_UMI_counts",
            "upstream_source": f"GEO: GSE84133 (GSM{2230756 + i}_human{i}_umifm_counts.csv.gz)",
        })

    # 2. HCA Heart 20k archive + exact 20,000 barcode manifest
    p_hca = _resolve_hca_heart_path()
    ad_hca = ad.read_h5ad(p_hca)
    obs_hca = ad_hca.obs.copy()
    is_valid_hca = ~obs_hca["cell_type"].astype(str).isin(["NotAssigned", "doublets"])
    is_nuc_hca = is_valid_hca & (obs_hca["source"].astype(str) == "Nuclei")
    hca_bc = pd.DataFrame({
        "barcode": ad_hca.obs_names.astype(str),
        "donor": obs_hca["donor"].astype(str).to_numpy(),
        "cell_type": obs_hca["cell_type"].astype(str).to_numpy(),
        "source": obs_hca["source"].astype(str).to_numpy(),
        "cell_source": obs_hca["cell_source"].astype(str).to_numpy() if "cell_source" in obs_hca.columns else "",
        "version": obs_hca["version"].astype(str).to_numpy() if "version" in obs_hca.columns else "",
        "donor_type": obs_hca["donor_type"].astype(str).to_numpy() if "donor_type" in obs_hca.columns else "",
        "included_full": is_valid_hca.astype(int).to_numpy(),
        "included_nuclei": is_nuc_hca.astype(int).to_numpy(),
    })
    hca_bc.to_csv(PROV_DIR / "hca_heart_20k_barcodes.csv.gz", index=False, compression="gzip")
    files_meta.append({
        "dataset": "HCA_Heart_20k",
        "filename": p_hca.name,
        "bytes": p_hca.stat().st_size,
        "sha256": _sha256_file(p_hca),
        "shape": [int(ad_hca.n_obs), int(ad_hca.n_vars)],
        "n_included_full": int(is_valid_hca.sum()),
        "n_included_nuclei": int(is_nuc_hca.sum()),
        "matrix_scale": "raw_integer_UMI_counts (CSR float32)",
        "upstream_source": (
            "scvi-tools `scvi.data.heart_cell_atlas_subsampled()` 20,000-cell stratified archive "
            "derived from Litvinukova et al., Nature 2020 (Human Cell Atlas Heart Portal; 486,134 cells)"
        ),
        "barcode_manifest": "results/provenance/hca_heart_20k_barcodes.csv.gz",
    })

    # 3. Lee2020 PBMC all-20 donor manifest (included + excluded with exact reasons)
    p_lee = _resolve_lee2020_path()
    ad_lee = ad.read_h5ad(p_lee)
    obs_lee = ad_lee.obs.copy()
    lee_rows = []
    for donor in sorted(obs_lee["donor"].astype(str).unique().tolist()):
        sub = obs_lee[obs_lee["donor"].astype(str) == donor]
        cond = str(sub["condition"].iloc[0])
        sev = str(sub["severity"].iloc[0]) if "severity" in sub.columns else ""
        n_c = int(len(sub))
        if cond == "Healthy" and n_c >= 1000:
            role, status, reason = "Lee2020_Healthy_PBMC", "included", "Healthy control >= 1,000 cells"
        elif cond == "COVID-19" and "mild" in sev.lower() and n_c >= 1000:
            role, status, reason = "Lee2020_Mild_PBMC", "included", "Mild COVID-19 >= 1,000 cells"
        elif cond == "COVID-19" and "severe" in sev.lower() and n_c >= 1000:
            role, status, reason = "Lee2020_Severe_PBMC", "included", "Severe COVID-19 disease query >= 1,000 cells"
        elif cond == "COVID-19" and "severe" in sev.lower() and n_c < 1000:
            role, status, reason = "Excluded", "excluded", f"Below min_cells_per_donor=1000 threshold (n={n_c})"
        elif cond == "COVID-19":
            role, status, reason = "Excluded", "excluded", f"Non-target clinical stratum ({sev}; n=1 donor)"
        else:
            role, status, reason = "Excluded", "excluded", f"Non-COVID/non-Healthy condition ({cond})"
        lee_rows.append({
            "donor": donor,
            "condition": cond,
            "severity": sev,
            "n_cells": n_c,
            "status": status,
            "cohort_role": role,
            "reason": reason,
        })
    df_lee_m = pd.DataFrame(lee_rows)
    df_lee_m.to_csv(PROV_DIR / "lee2020_all20_donors_manifest.csv", index=False)
    files_meta.append({
        "dataset": "Lee2020_PBMC",
        "filename": p_lee.name,
        "bytes": p_lee.stat().st_size,
        "sha256": _sha256_file(p_lee),
        "shape": [int(ad_lee.n_obs), int(ad_lee.n_vars)],
        "n_donors_total": int(len(df_lee_m)),
        "n_donors_included": int((df_lee_m["status"] == "included").sum()),
        "n_donors_excluded": int((df_lee_m["status"] == "excluded").sum()),
        "matrix_scale": "pre-normalized natural log1p(CP10K) across 4,501 Seurat HVGs pre-selected on full 20-donor study",
        "obs_qc_columns": [c for c in ("n_counts", "n_genes", "mt_frac") if c in obs_lee.columns],
        "upstream_source": "GEO: GSE149689 (Lee et al., Science Immunology 2020; 20-sample integrated Seurat HVG export)",
        "donor_manifest": "results/provenance/lee2020_all20_donors_manifest.csv",
    })

    # 4. Kang PBMC control barcode, lane suffix, and Demuxlet multiplets manifest
    p_kang_h5, p_kang_meta = _resolve_kang_paths()
    ad_kang = ad.read_h5ad(p_kang_h5)
    obs_k = ad_kang.obs.copy()
    meta_k = pd.read_csv(p_kang_meta, sep="\t", index_col=0)
    raw_bc = obs_k.index.str.replace("-stimulated$", "", regex=True).str.replace("-control$", "", regex=True)
    obs_k["raw_barcode"] = raw_bc
    obs_k["donor"] = meta_k.loc[raw_bc, "ind"].astype(str).to_numpy()
    obs_k["stim"] = meta_k.loc[raw_bc, "stim"].astype(str).to_numpy() if "stim" in meta_k.columns else ""
    obs_k["multiplets"] = meta_k.loc[raw_bc, "multiplets"].astype(str).to_numpy() if "multiplets" in meta_k.columns else ""
    obs_k["barcode_suffix"] = [bc.split("-")[-1] if "-" in bc else "" for bc in raw_bc]
    ctrl_k = obs_k[obs_k["condition"].astype(str) == "control"].copy()
    kang_bc = pd.DataFrame({
        "barcode": ctrl_k["raw_barcode"].to_numpy(),
        "donor": ctrl_k["donor"].to_numpy(),
        "cell_type": ctrl_k["cell_type"].astype(str).to_numpy(),
        "condition": ctrl_k["condition"].astype(str).to_numpy(),
        "stim": ctrl_k["stim"].to_numpy(),
        "barcode_suffix": ctrl_k["barcode_suffix"].to_numpy(),
        "demuxlet_multiplets": ctrl_k["multiplets"].to_numpy(),
    })
    kang_bc.to_csv(PROV_DIR / "kang_ctrl_barcodes_and_lanes.csv.gz", index=False, compression="gzip")
    mult_counts = kang_bc["demuxlet_multiplets"].value_counts().to_dict()
    suffix_counts = kang_bc["barcode_suffix"].value_counts().to_dict()
    per_donor_lanes = (
        kang_bc.groupby("donor")
        .agg(
            n_cells=("barcode", "size"),
            n_singlet=("demuxlet_multiplets", lambda s: int((s == "singlet").sum())),
            n_doublet=("demuxlet_multiplets", lambda s: int((s == "doublet").sum())),
            n_amb=("demuxlet_multiplets", lambda s: int(s.isin(["amb", "ambs"]).sum())),
            unique_suffixes=("barcode_suffix", lambda s: ",".join(sorted(s.unique().tolist()))),
        )
        .reset_index()
    )
    per_donor_lanes.to_csv(PROV_DIR / "kang_ctrl_donor_lane_summary.csv", index=False)

    files_meta.append({
        "dataset": "Kang_PBMC",
        "filename": p_kang_h5.name,
        "bytes": p_kang_h5.stat().st_size,
        "sha256": _sha256_file(p_kang_h5),
        "meta_filename": p_kang_meta.name,
        "meta_bytes": p_kang_meta.stat().st_size,
        "meta_sha256": _sha256_file(p_kang_meta),
        "shape_all_conditions": [int(ad_kang.n_obs), int(ad_kang.n_vars)],
        "n_control_cells": int(len(kang_bc)),
        "control_barcode_suffix_counts": {str(k): int(v) for k, v in suffix_counts.items()},
        "control_demuxlet_multiplets_counts": {str(k): int(v) for k, v in mult_counts.items()},
        "matrix_scale": "pre-normalized natural log1p expression across 6,998 genes (control subset only)",
        "upstream_source": (
            "GEO: GSE96583 (Kang et al., Nature Biotechnology 2018; batch-2 unstimulated control 10x channel "
            "GSM2560248, stim=='ctrl', aligned with GSM2560248_barcodes / Demuxlet ind metadata)"
        ),
        "barcode_manifest": "results/provenance/kang_ctrl_barcodes_and_lanes.csv.gz",
        "donor_lane_summary": "results/provenance/kang_ctrl_donor_lane_summary.csv",
    })

    (PROV_DIR / "dataset_checksums_and_provenance.json").write_text(
        json.dumps({"datasets": files_meta}, indent=2), encoding="utf-8"
    )

    # 5. Baron acinar held-out LODO reference composition breakdown (Minor 1)
    baron = load_baron_pancreas()
    df_u = pd.read_csv(RESULTS_DIR / "viz_baron_monopoly_umap.csv")
    is_ac = baron.cell_types == "acinar"
    d_ac = baron.donors[is_ac]
    u_ac = df_u[df_u["cell_type"] == "acinar"]
    ac_rows = []
    for test_d in sorted(np.unique(baron.donors).tolist()):
        q_sub = u_ac[u_ac["donor"] == test_d]
        ref_d = d_ac[d_ac != test_d]
        vc_ref = pd.Series(ref_d).value_counts()
        top_ref_d = str(vc_ref.index[0])
        top_ref_n = int(vc_ref.iloc[0])
        ref_tot = int(ref_d.size)
        ac_rows.append({
            "held_out_donor": test_d,
            "query_acinar_n": int(len(q_sub)),
            "query_mean_deff": float(q_sub["d_eff_pca"].mean()),
            "query_pct_below_2": float((q_sub["d_eff_pca"] < 2.0).mean() * 100.0),
            "ref_acinar_total": ref_tot,
            "ref_top_donor": top_ref_d,
            "ref_top_n": top_ref_n,
            "ref_top_share_pct": float(top_ref_n / ref_tot * 100.0),
            "ref_composition": "; ".join(f"{k}={int(v)}" for k, v in vc_ref.items()),
        })
    pd.DataFrame(ac_rows).to_csv(RESULTS_DIR / "baron_acinar_lodo_breakdown.csv", index=False)
    print(f"[OK] Exported provenance manifests to {PROV_DIR}")
    print(f"     Kang control Demuxlet counts: {mult_counts} | suffixes: {suffix_counts}")
    print(f"     Lee2020 donors: {int((df_lee_m['status']=='included').sum())} included / {int((df_lee_m['status']=='excluded').sum())} excluded")
    print(f"[OK] Exported Baron acinar LODO breakdown to {RESULTS_DIR / 'baron_acinar_lodo_breakdown.csv'}")


if __name__ == "__main__":
    export_provenance()
