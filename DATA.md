# Public Benchmark Datasets (`DATA.md`)

All experiments in *DonorSupport* use de-identified, publicly available human single-cell RNA sequencing datasets. No raw data files are stored in this repository.

> **Reproducing Figures & Tables Without Downloading Raw Data:** Precomputed benchmark CSVs and visualization caches are tracked in `results/`. You can run unit tests, regenerate all LaTeX macros (`metrics_macros.tex`), rebuild every manuscript figure (`Fig. 1–4`, `Fig. S1–S2`, `GraphicalAbstract`), and compile both PDFs immediately after cloning—without downloading raw `.h5ad` or `.csv.gz` matrices:
> ```bash
> python reproduce.py --mode tests
> python reproduce.py --mode macros
> python reproduce.py --mode figures
> ```

---

## 1. Public Data Sources and Accessions

| Cohort | Tissue & Profiling | Donors / Cells | Primary Accession / Portal | Matrix Scale in Distributed Archive |
| --- | --- | --- | --- | --- |
| **Baron Pancreas** | Human pancreatic islets, separate inDrop libraries | 4 donors (`human1`–`human4`), 8,569 cells | GEO: [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133) (Baron et al., *Cell Systems* 2016) | Raw integer UMI counts (`normalize_cp10k_log1p` applied row-wise) |
| **HCA Adult Heart** | Adult human heart across 3 isolation protocols (Nuclei, CD45+, Cells) and 2 centers (Sanger 10x v2/v3, Harvard 10x v3) | 14 donors; 18,641 full / 13,733 Nuclei (`NotAssigned` & `doublets` removed) | [Human Cell Atlas Heart Portal](https://www.heartcellatlas.org/) (Litvinukova et al., *Nature* 2020; 20,000-cell stratified benchmark subset) | Raw integer UMI counts (`normalize_cp10k_log1p` applied row-wise) |
| **Lee2020 PBMC** | Separately sequenced Healthy (4D), Mild COVID-19 (4D), and Severe COVID-19 (4D) PBMC | 4 Healthy (18,327), 4 Mild (17,527), 4 Severe (9,682) | GEO: [GSE149689](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149689) (Lee et al., *Science Immunology* 2020) | Pre-filtered 4,501-gene $\log(1+\mathrm{CP10K})$ matrix |
| **Kang PBMC** | Single-lane demultiplexed SLE PBMC, **unstimulated control** cells only | 8 donors, 8,007 control cells | GEO: [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) (Kang et al., *Nature Biotechnology* 2018) | Pre-filtered 6,998-gene $\log(1+\mathrm{CP10K})$ matrix + barcode-to-donor metadata (`ind`) |

---

## 2. Expected Local Directory Layout

To re-run raw benchmark suites (`python reproduce.py --mode benchmarks` or `python benchmarks/suite_scvi_check.py`), place the four datasets under `data/raw/` inside the repository root **or** point the environment variable `DONORSUPPORT_DATA_DIR` to an existing directory containing the same structure:

```text
data/raw/                       # or $DONORSUPPORT_DATA_DIR
├── baron/
│   ├── baron_human1.csv.gz     # GSE84133 GSM2230757 (columns: barcode, library, assigned_cluster, genes...)
│   ├── baron_human2.csv.gz     # GSE84133 GSM2230758
│   ├── baron_human3.csv.gz     # GSE84133 GSM2230759
│   └── baron_human4.csv.gz     # GSE84133 GSM2230760
├── hca_heart_20k.h5ad          # obs columns: donor, cell_type, source, version, cell_source
├── lee2020_covid_pbmc.h5ad     # obs columns: donor, condition, severity
├── kang_pbmc.h5ad              # obs columns: condition ("control"), cell_type
└── kang_meta.tsv.gz            # GSE96583 barcode metadata containing donor column `ind`
```

### Example with `DONORSUPPORT_DATA_DIR`

```bash
# Linux / macOS
export DONORSUPPORT_DATA_DIR=/path/to/your/raw_sc_data
python reproduce.py --mode benchmarks

# Windows PowerShell
$env:DONORSUPPORT_DATA_DIR = "D:\datasets\donorsupport_raw"
python reproduce.py --mode benchmarks
```

All HVG selection (top 1,500 genes by variance), gene standardization, and 30D truncated SVD are fitted strictly on training donors within each distributed matrix (`donorsupport/embeddings.py`).
