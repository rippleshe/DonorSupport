# DonorSupport

**Local effective donor support and donor-stratified calibration for single-cell reference mapping.**

`DonorSupport` (`v0.1.1`) quantifies local donor replication at query time and calibrates open-set novelty thresholds across biological donors. Under transverse inter-donor shift, expanding reference cell counts at a fixed donor count contracts within-donor $k$-nearest-neighbor thresholds and inflates cross-donor false-positive novelty rates (FPR), while multi-donor atlases still contain locally under-replicated compartments ($D_{\mathrm{eff}}(x) < 2$ and $D_{\mathrm{eff}}(x) < 1.5$) behind high classifier accuracy.

---

## Method Overview

1. **Manifold Contraction Under Fixed Donor Count (Theorem 1 & Corollary 1)**: Expanding cells from a fixed donor pool contracts within-donor Euclidean $k$-NN thresholds at an asymptotic upper-bound rate $(k/N_{\mathrm{ref}})^{1/m}$ while unseen-donor distances remain bounded away from zero, inflating cross-donor FPR across separately profiled human cohorts (26/26 donors under fixed-basis PCA and 21/26 under end-to-end single-donor refit PCA with out-of-sample split calibration), distance metrics, and nonlinear scVI latents.
2. **Local Effective Donor Support ($D_{\mathrm{eff}}(x)$)**: Adapts order-2 Hill diversity and Harmony LISI (Korsunsky et al., 2019) via a closed-form adaptive median bandwidth that is scale-invariant above the numerical zero-distance floor. On matched neighbor graphs, $D_{\mathrm{eff}}(x)$ closely tracks donor-iLISI (four-cohort pooled Spearman $\rho = 0.95$) with a 4.3--9.5$\times$ kernel speedup at $k = 50$ over vectorized perplexity search. It quantifies realized local donor weights, separates insufficient multi-donor support ($D_{\mathrm{eff}} < 2.0$) from extreme single-donor concentration ($D_{\mathrm{eff}} < 1.5$), and complements query label confidence (`VoteConf`, `DistVoteConf`, `EntropyConf`, `CorrDelta`) and local geometric density (`InvRadius`).
3. **Donor-Stratified Calibration & Four-Quadrant Triage**: Establishes a finite-sample fixed-embedding leave-one-donor-out (LODO) upper bound ($\mathbb{E}[\mathrm{FPR}_{\mathrm{test}}] \le \alpha + (1-\alpha)/(D+1)$) and pairs donor-isolated nested equal-donor LODO calibration (supporting donor-grouped $K$-fold CV via `max_folds` and optional CUDA GPU $k$-NN) with $D_{\mathrm{eff}}(x) \ge \tau_D$ to assign four triage quadrants matching Equation (9) in the manuscript: Q1 `supported-putative-known`, Q2 `supported-candidate-anomaly`, Q3 `low-support-putative-known`, and Q4 `low-support-candidate-anomaly`.

---

## Repository Layout

| Directory / File | Description |
| --- | --- |
| `donorsupport/` | Core Python package (`data.py`, `embeddings.py`, `detectors.py`, `audit.py`, `calibration.py`, `anndata_io.py`) |
| `benchmarks/` | Benchmark evaluation scripts and macro/table generator (`reporting.py`) |
| `figures/` | Matplotlib figure scripts (`Fig1`–`Fig4`, `FigS1`–`FigS3`, `GraphicalAbstract.py`, `build_all_figures.py`) |
| `results/` | Precomputed CSV outputs, `provenance/` checksum/barcode manifests, 38-donor manifest, and `SUMMARY_TABLES.md` |
| `manuscript/elsevier_cbc/` | LaTeX manuscript (`main.tex`), Supplementary Material (`supplementary.tex`), `metrics_macros.tex`, `references.bib`, `compile.ps1`, and submission packager |
| `tests/` | Unit tests (`test_donorsupport.py`) and synthetic `AnnData` quickstart (`quickstart_anndata.py`) |
| `DATA.md` | Public GEO / HCA accessions, cohort provenance, and `DONORSUPPORT_DATA_DIR` setup |

---

## Quickstart (`AnnData`)

```python
import donorsupport as ds

# Donor-isolated nested LODO calibration and local donor-support scoring
# (pass embedding_key="X_pca" to operate on a precomputed representation)
ds.audit_reference_support(
    adata_ref,
    adata_query,
    donor_key="donor",
    label_key="cell_type",
    alpha=0.10,
    deff_threshold=2.0,
    max_folds=None,   # e.g., max_folds=10 for large D=50..500 atlases
    use_gpu=False,    # set True for chunked PyTorch CUDA exact k-NN
)
# Writes adata_query.obs["donorsupport_d_eff"], ["donorsupport_n_kish"],
# ["donorsupport_anomaly_score"], ["donorsupport_vote_conf"],
# ["donorsupport_pred_label"], and ["donorsupport_decision"]
```

---

## Installation and Reproduction

```bash
# Install package in editable mode (use `.[bench]` for plotting and benchmarking dependencies)
pip install -e .

# Run unit tests and synthetic AnnData quickstart
python tests/test_donorsupport.py --unit
python tests/quickstart_anndata.py --synthetic

# Regenerate LaTeX macros and figures from tracked results/
python reproduce.py --mode macros
python reproduce.py --mode figures

# Re-run all raw-data benchmarks (optional: set DONORSUPPORT_DATA_DIR=/path/to/raw_sc_data)
python reproduce.py --mode benchmarks

# Compile manuscript and Supplementary Material PDFs
pwsh -File manuscript/elsevier_cbc/compile.ps1

# Run full unit and manuscript checks
python tests/test_donorsupport.py --unit --check-latex
```

---

## Citation

If you use `DonorSupport` in your work, please cite the accompanying manuscript (see also `CITATION.cff`):

```bibtex
@article{she2026donorsupport,
  author  = {She, Shuo},
  title   = {More cells are not more evidence: Local effective donor support and donor-stratified calibration for single-cell reference mapping},
  journal = {Computational Biology and Chemistry},
  year    = {2026},
  note    = {Submitted; software v0.1.1 available at https://github.com/rippleshe/DonorSupport}
}
```

## License

MIT License (see `LICENSE`).
