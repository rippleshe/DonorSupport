# Public Benchmark Datasets & Reproducibility Manifest (`DATA.md`)

All experiments in *DonorSupport* (`v0.1.0`) use de-identified, publicly available human single-cell RNA sequencing datasets. No raw `.h5ad` or `.csv.gz` matrices are stored in this repository.

> **Reproducing Figures, Macros & Unit Tests Without Downloading Raw Data:** Precomputed benchmark CSVs (`results/*.csv`) and visualization caches are tracked in this repository. Immediately after cloning, you can verify every unit test, regenerate all LaTeX macros (`metrics_macros.tex`), rebuild every manuscript figure (`Fig. 1–4`, `Fig. S1–S2`, `GraphicalAbstract`), and compile both PDFs without downloading raw expression files:
> ```bash
> python reproduce.py --mode tests
> python reproduce.py --mode macros
> python reproduce.py --mode figures
> ```

---

## 1. Public Data Sources, Accessions, and Provenance

| Cohort | Tissue & Profiling | Donors / Cells | Primary Accession / Portal | Matrix Scale & QC Metadata Provenance |
| --- | --- | --- | --- | --- |
| **Baron Pancreas** | Human pancreatic islets, separate inDrop libraries | 4 donors (`human1`–`human4`), 8,569 cells | GEO: [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133) (Baron et al., *Cell Systems* 2016) | Raw integer UMI counts (`GSM2230757`–`GSM2230760`); `normalize_cp10k_log1p` applied strictly row-wise |
| **HCA Adult Heart** | Adult human heart across 3 isolation protocols (Nuclei, CD45+, Cells) and 2 centers (Sanger 10x v2/v3, Harvard 10x v3) | 14 donors (`D1–D7, D11, H2–H7`); 18,641 full / 13,733 Nuclei (`NotAssigned` & `doublets` removed) | [Human Cell Atlas Heart Portal](https://www.heartcellatlas.org/) (Litvinukova et al., *Nature* 2020; 20,000-cell stratified benchmark subset) | Raw integer UMI counts; `normalize_cp10k_log1p` applied strictly row-wise |
| **Lee2020 PBMC** | Separately sequenced Healthy (4D), Mild COVID-19 (4D), and Severe COVID-19 (4D) PBMC (unannotated) | Healthy: `SW107, SW115, SW116, SW121` (18,327); Mild: `SW104, SW113, SW114, SW120` (17,527); Severe: `SW103, SW117, SW118, SW119` (9,682) | GEO: [GSE149689](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149689) (Lee et al., *Science Immunology* 2020) | Pre-filtered 4,501-gene $\log(1+\mathrm{CP10K})$ archive with cell-level QC fields `n_counts`, `n_genes`, `mt_frac` |
| **Kang PBMC** | Single-lane demultiplexed SLE PBMC, **unstimulated control** cells only (`condition == "control"`) | 8 donors (`101, 107, 1015, 1016, 1039, 1244, 1256, 1488`), 8,007 cells | GEO: [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) (Kang et al., *Nature Biotechnology* 2018) | Pre-filtered 6,998-gene $\log(1+\mathrm{CP10K})$ matrix + barcode-to-donor `ind` metadata (`kang_meta.tsv.gz`) |

Complete per-donor cell counts and protocol annotations for all 38 donors are recorded in `results/donor_manifest_all_cohorts.csv` and Supplementary Table S2.

---

## 2. Expected Local Directory Layout

To re-run raw benchmark suites (`python reproduce.py --mode benchmarks`, `python benchmarks/suite_final_polish_checks.py`, or `python benchmarks/suite_scvi_check.py`), place the four datasets under `data/raw/` inside the repository root **or** set the environment variable `DONORSUPPORT_DATA_DIR`:

```text
data/raw/                       # or $DONORSUPPORT_DATA_DIR
├── baron/
│   ├── baron_human1.csv.gz     # GSE84133 GSM2230757 (columns: barcode, library, assigned_cluster, genes...)
│   ├── baron_human2.csv.gz     # GSE84133 GSM2230758
│   ├── baron_human3.csv.gz     # GSE84133 GSM2230759
│   └── baron_human4.csv.gz     # GSE84133 GSM2230760
├── hca_heart_20k.h5ad          # obs columns: donor, cell_type, source, version, cell_source
├── lee2020_covid_pbmc.h5ad     # obs columns: donor, condition, severity, n_counts, n_genes, mt_frac
├── kang_pbmc.h5ad              # obs columns: condition ("control"), cell_type
└── kang_meta.tsv.gz            # GSE96583 barcode metadata containing donor column `ind`
```

### Example with `DONORSUPPORT_DATA_DIR`

```bash
# Linux / macOS
export DONORSUPPORT_DATA_DIR=/path/to/your/raw_sc_data
python reproduce.py --mode benchmarks
python benchmarks/suite_final_polish_checks.py

# Windows PowerShell
$env:DONORSUPPORT_DATA_DIR = "D:\datasets\donorsupport_raw"
python reproduce.py --mode benchmarks
python benchmarks/suite_final_polish_checks.py
```

---

## 3. Reference Software Environment & Protocol Notes

- **Reference environment (`v0.1.0`)**: Python 3.12, `numpy >= 1.24`, `scipy >= 1.10`, `scikit-learn >= 1.3`, `anndata >= 0.10`, `pandas >= 2.0`, `harmonypy 0.0.10`, `symphonypy 0.2.5`, `umap-learn >= 0.5`, `matplotlib 3.11`, `torch 2.5.1` (optional CUDA GPU), `scvi-tools 1.5.2` (optional nonlinear check).
- **Strict nesting order**: In every open-set benchmark, held-out test donor splitting and held-out novel lineage removal from the outer training reference occur **before** HVG selection (top 1,500 by variance), gene standardization, 30D randomized SVD, and inner-fold LODO calibration (`donorsupport/data.py`, `donorsupport/embeddings.py`, `donorsupport/calibration.py`).
- **Fixed-basis vs. nested-refit scope**: Single-donor scaling and two-arm dissection (`suite_paradox_dissection.py`) fix the outer-fold reference PCA basis to isolate geometric manifold contraction cleanly; all calibration, deployment, integration, and multi-donor scaling stability benchmarks (`suite_orthogonality_integration.py`, `suite_lodo_calibration.py`, `suite_targeted_verification.py`, `suite_final_polish_checks.py`) refit the entire HVG/scaling/SVD pipeline inside every inner fold.
- **Synthetic 100k scalability note**: `results/atlas_scalability_benchmark.csv` measures warmed-up wall-clock time and peak RSS on synthetic ~10%-density sparse matrices pre-restricted to 1,500 genes ($D = 20$ donors, $2{,}000$ queries, $K = 10$ nested CV), rather than raw full-gene atlas ingestion.
