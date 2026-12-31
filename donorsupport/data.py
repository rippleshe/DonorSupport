"""Component A: Unified multi-cohort data loaders and strict donor-isolated LODO splitting.

Supports five cleanly stratified human multi-donor cohorts spanning 34 human donors
(26 separately profiled across four cohorts + 8 single-lane multiplexed controls),
plus a 4-patient severe COVID-19 disease-shift validation set:
  1. Baron Human Pancreas (GSE84133): 4 donors, 8,569 cells, raw integer UMI counts.
  2. HCA Human Heart (Litvinukova et al., Nature 2020): 14 donors, 13,733 Nuclei across
     Sanger (10x v2/v3) & Harvard (10x v3), plus full 3-protocol atlas (18,641 cells).
  3. Lee2020 Healthy PBMC (GSE149689): 4 separately sequenced healthy donors, 18,327 cells.
  4. Lee2020 Mild COVID-19 PBMC (GSE149689): 4 matched-severity mild donors, 17,527 cells
     (plus 4 Severe COVID-19 patients, 9,682 cells, for disease-shift biological validation).
  5. Kang Human PBMC (GSE96583, unstimulated): 8 single-lane multiplexed SLE donors, 8,007 cells.

Raw benchmark files are resolved from `$DONORSUPPORT_DATA_DIR` (if set) or `<repo>/data/raw/`.
See `DATA.md` for public accession links and expected file layout.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parent.parent


def _data_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("DONORSUPPORT_DATA_DIR")
    if env_dir:
        p = Path(env_dir).expanduser()
        dirs.append(p)
        dirs.append(p / "raw")
    dirs.append(REPO_ROOT / "data" / "raw")
    dirs.append(REPO_ROOT / "data")
    return dirs


@dataclass
class MultiDonorCohort:
    """Standardized container for a multi-donor single-cell cohort on log1p(CP10K) scale."""

    name: str
    X_log: sparse.csr_matrix
    genes: np.ndarray
    donors: np.ndarray
    cell_types: np.ndarray
    meta: pd.DataFrame


def normalize_cp10k_log1p(X_counts: sparse.spmatrix | np.ndarray) -> sparse.csr_matrix:
    """Library-size normalize raw UMI counts to CP10K and apply log1p strictly row-wise."""
    X_csr = sparse.csr_matrix(X_counts, dtype=np.float64)
    libs = np.asarray(X_csr.sum(axis=1)).ravel()
    inv_libs = np.where(libs > 0.0, 1e4 / np.maximum(libs, 1e-12), 0.0)
    X_norm = sparse.diags(inv_libs) @ X_csr
    X_norm = X_norm.tocsr().astype(np.float32)
    X_norm.data = np.log1p(X_norm.data).astype(np.float32)
    return X_norm


def _resolve_baron_dir() -> Path:
    for base in _data_search_dirs():
        for sub in (base / "baron", base / "lodo", base):
            if (sub / "baron_human1.csv.gz").exists():
                return sub
    raise FileNotFoundError(
        "Baron human1..4 csv.gz files not found. Place them in `data/raw/baron/` or set "
        "`DONORSUPPORT_DATA_DIR` (see DATA.md for GSE84133 download instructions)."
    )


def _resolve_kang_paths() -> tuple[Path, Path]:
    for base in _data_search_dirs():
        p_h5 = base / "kang_pbmc.h5ad"
        for p_meta in (base / "kang_meta.tsv.gz", base / "lodo" / "kang_meta.tsv.gz"):
            if p_h5.exists() and p_meta.exists():
                return p_h5, p_meta
    raise FileNotFoundError(
        "Kang PBMC `kang_pbmc.h5ad` and `kang_meta.tsv.gz` not found. Place them in `data/raw/` "
        "or set `DONORSUPPORT_DATA_DIR` (see DATA.md for GSE96583 download instructions)."
    )


def _resolve_hca_heart_path() -> Path:
    for base in _data_search_dirs():
        for fname in ("hca_heart_20k.h5ad", "hca_subsampled_20k.h5ad"):
            p = base / fname
            if p.exists():
                return p
    raise FileNotFoundError(
        "HCA Human Heart `hca_heart_20k.h5ad` not found. Place it in `data/raw/` or set "
        "`DONORSUPPORT_DATA_DIR` (see DATA.md for HCA Heart Portal instructions)."
    )


def _resolve_lee2020_path() -> Path:
    for base in _data_search_dirs():
        p = base / "lee2020_covid_pbmc.h5ad"
        if p.exists():
            return p
    raise FileNotFoundError(
        "Lee2020 PBMC `lee2020_covid_pbmc.h5ad` not found. Place it in `data/raw/` or set "
        "`DONORSUPPORT_DATA_DIR` (see DATA.md for GSE149689 download instructions)."
    )


def load_lee2020_pbmc(
    condition: str = "Healthy",
    severity_contains: str | None = None,
    min_cells_per_donor: int = 1000,
) -> MultiDonorCohort:
    """Load Lee et al. (Science Immunology 2020; GSE149689) separately sequenced PBMC donors.

    Cleanly stratifies by `condition` and optional `severity_contains` (e.g., `"mild"` or `"severe"`)
    to prevent mixing healthy, mild, and severe hyper-inflammatory clinical states inside one FPR cohort.
    Note: the archived h5ad stores 4,501 pre-filtered log-normalized genes across all 20 donors.
    """
    import anndata as ad

    p_h5 = _resolve_lee2020_path()
    adata = ad.read_h5ad(p_h5)
    obs = adata.obs.copy()
    keep_c = obs["condition"].astype(str) == str(condition)
    if severity_contains is not None and "severity" in obs.columns:
        keep_c = keep_c & obs["severity"].astype(str).str.contains(str(severity_contains), case=False, na=False)
    obs_c = obs.loc[keep_c]
    vc = obs_c["donor"].astype(str).value_counts()
    keep_donors = set(vc[vc >= int(min_cells_per_donor)].index.tolist())
    keep = (keep_c & obs["donor"].astype(str).isin(keep_donors)).to_numpy()
    X_sub = sparse.csr_matrix(adata.X[keep], dtype=np.float32)
    obs_f = obs.iloc[keep].reset_index(drop=True)
    cts = np.full(obs_f.shape[0], "PBMC", dtype=str)
    if condition == "Healthy":
        cname = "Lee2020_Healthy_PBMC"
    elif severity_contains is not None:
        cname = f"Lee2020_{severity_contains.capitalize()}_PBMC"
    else:
        cname = f"Lee2020_{condition.replace('-', '')}_PBMC"
    return MultiDonorCohort(
        name=cname,
        X_log=X_sub,
        genes=np.asarray(adata.var_names, dtype=str),
        donors=obs_f["donor"].astype(str).to_numpy(),
        cell_types=cts,
        meta=obs_f,
    )


def load_baron_pancreas() -> MultiDonorCohort:
    """Load Baron human1..4 pancreatic islets (4 donors, 8,569 cells, raw UMI -> log1p CP10K)."""
    bdir = _resolve_baron_dir()
    mats: list[sparse.csr_matrix] = []
    donors: list[str] = []
    cts: list[str] = []
    genes: np.ndarray | None = None
    for i in range(1, 5):
        df = pd.read_csv(bdir / f"baron_human{i}.csv.gz")
        g_cols = df.columns[3:]
        if genes is None:
            genes = np.asarray(g_cols, dtype=str)
        X_cnt = df[g_cols].to_numpy(dtype=np.float32)
        mats.append(normalize_cp10k_log1p(X_cnt))
        donors.extend([f"human{i}"] * len(df))
        cts.extend(df.iloc[:, 2].astype(str).tolist())
    X_log = sparse.vstack(mats, format="csr")
    obs = pd.DataFrame({"donor": donors, "cell_type": cts})
    assert genes is not None
    return MultiDonorCohort(
        name="Baron_Pancreas",
        X_log=X_log,
        genes=genes,
        donors=np.asarray(donors, dtype=str),
        cell_types=np.asarray(cts, dtype=str),
        meta=obs,
    )


def load_kang_pbmc(control_only: bool = True) -> MultiDonorCohort:
    """Load Kang PBMC (GSE96583; 8 SLE donors) aligned with per-cell donor IDs."""
    import anndata as ad

    p_h5, p_meta = _resolve_kang_paths()
    adata = ad.read_h5ad(p_h5)
    obs = adata.obs.copy()
    meta = pd.read_csv(p_meta, sep="\t", index_col=0)
    barcodes = obs.index.str.replace("-stimulated$", "", regex=True).str.replace("-control$", "", regex=True)
    obs["donor"] = meta.loc[barcodes, "ind"].astype(str).values
    if control_only and "condition" in obs.columns:
        keep = obs["condition"].astype(str).values == "control"
        X_sub = adata.X[keep]
        obs = obs.iloc[keep].reset_index(drop=True)
    else:
        X_sub = adata.X
        obs = obs.reset_index(drop=True)
    X_csr = sparse.csr_matrix(X_sub, dtype=np.float32)
    return MultiDonorCohort(
        name="Kang_PBMC",
        X_log=X_csr,
        genes=np.asarray(adata.var_names, dtype=str),
        donors=obs["donor"].astype(str).to_numpy(),
        cell_types=obs["cell_type"].astype(str).to_numpy(),
        meta=obs,
    )


def load_hca_heart(
    nuclei_only: bool = True,
    version: str | None = None,
    cell_source: str | None = None,
) -> MultiDonorCohort:
    """Load HCA Human Heart (Litvinukova et al., Nature 2020; 14 donors, raw UMI -> log1p CP10K).

    Excludes unannotated (`NotAssigned`) and `doublets` cells. Setting `nuclei_only=True`
    isolates single-isolation snRNA-seq across all 14 donors (n=13,733; spanning Sanger-Nuclei
    10x v2/v3 and Harvard-Nuclei 10x v3). Optional `version` ("V2"/"V3") and `cell_source`
    ("Sanger-Nuclei"/"Harvard-Nuclei") isolate chemistry- and center-matched subsets.
    """
    import anndata as ad

    p_h5 = _resolve_hca_heart_path()
    adata = ad.read_h5ad(p_h5)
    obs = adata.obs.copy()
    keep = ~obs["cell_type"].astype(str).isin(["NotAssigned", "doublets"])
    if nuclei_only:
        keep = keep & (obs["source"].astype(str) == "Nuclei")
    if version is not None and "version" in obs.columns:
        keep = keep & (obs["version"].astype(str) == str(version))
    if cell_source is not None and "cell_source" in obs.columns:
        keep = keep & (obs["cell_source"].astype(str) == str(cell_source))
    keep_arr = keep.to_numpy()
    X_raw = adata.X[keep_arr]
    obs = obs.iloc[keep_arr].reset_index(drop=True)
    X_log = normalize_cp10k_log1p(X_raw)
    name = "HCA_Heart_Nuclei" if nuclei_only else "HCA_Heart_Full"
    if version is not None:
        name += f"_{version}"
    if cell_source is not None:
        name += f"_{cell_source.split('-')[0]}"
    return MultiDonorCohort(
        name=name,
        X_log=X_log,
        genes=np.asarray(adata.var_names, dtype=str),
        donors=obs["donor"].astype(str).to_numpy(),
        cell_types=obs["cell_type"].astype(str).to_numpy(),
        meta=obs,
    )


def iter_lodo_folds(
    cohort: MultiDonorCohort,
    novel_cell_type: str | None = None,
    min_test_cells: int = 20,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield leakage-free (test_donor, train_mask, test_mask) folds.

    Training cells exclude BOTH the held-out test donor and (if specified) the held-out novel cell type.
    Test cells contain ALL cells of the held-out donor (known + novel).
    """
    uniq_donors = sorted(np.unique(cohort.donors).tolist())
    for test_d in uniq_donors:
        test_mask = cohort.donors == test_d
        if int(test_mask.sum()) < min_test_cells:
            continue
        train_mask = ~test_mask
        if novel_cell_type is not None:
            train_mask = train_mask & (cohort.cell_types != novel_cell_type)
        yield test_d, train_mask, test_mask


def sample_without_replacement_by_donor(
    donors: np.ndarray,
    selected_donors: list[str],
    n_total: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Strictly without-replacement balanced cell sampling across `selected_donors` (zero duplicates)."""
    d_cnt = len(selected_donors)
    base = n_total // d_cnt
    rem = n_total - base * d_cnt
    chosen: list[np.ndarray] = []
    for i, d_id in enumerate(selected_donors):
        n_d = base + (1 if i < rem else 0)
        pool = np.where(donors == d_id)[0]
        if pool.size < n_d:
            raise ValueError(
                f"Donor {d_id!r} has only {pool.size} eligible cells, cannot sample {n_d} without replacement."
            )
        chosen.append(rng.choice(pool, size=n_d, replace=False))
    return np.concatenate(chosen)
