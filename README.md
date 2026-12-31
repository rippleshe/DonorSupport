# DonorSupport

**Local effective donor support and donor-stratified calibration for single-cell reference mapping.**

`DonorSupport` diagnoses and resolves a statistical failure in single-cell reference mapping: **adding more cells from one biological donor contracts within-donor $k$-NN thresholds asymptotically toward zero and inflates cross-donor false-positive novelty rates (FPR)**, while global multi-donor atlases still harbor widespread low local donor support ($D_{\mathrm{eff}}(x) < 2$) and severe single-donor concentration ($D_{\mathrm{eff}}(x) < 1.5$).

---

## Core Ideas

1. **Single-Donor Scaling Paradox (Theorem 1 — Manifold Contraction)**: Under transverse shift between separately profiled biological donors, expanding cell count from $D = 1$ donor shrinks within-donor Euclidean $k$-NN calibration thresholds ($q_{90}$) at rate $(k/N_{\mathrm{ref}})^{1/m}$ while cross-donor distances remain bounded away from zero, inflating FPR across all 26/26 separately profiled human donors, Euclidean/cosine/Mahalanobis detectors, nonlinear scVI latents, and controlled low-dimensional manifold simulations.
2. **Local Effective Donor Support ($D_{\mathrm{eff}}(x)$)**: Builds on Hill-2 diversity and Harmony LISI (`korsunsky2019fast`) via a closed-form, scale-invariant adaptive median bandwidth (~98$\times$ faster kernel aggregation than iterative perplexity search in official `harmonypy.lisi.compute_simpson` with four-cohort pooled Spearman $\rho = 0.95$). Separates insufficient multi-donor support ($D_{\mathrm{eff}} < 2.0$) from severe single-donor concentration ($D_{\mathrm{eff}} < 1.5$) and audits an axis orthogonal to four query-confidence metrics (`VoteConf`, `DistVoteConf`, `EntropyConf`, and SingleR-style `CorrDelta`).
3. **Constructive Four-Quadrant Resolution**: Donor-isolated nested equal-donor-weighted Leave-One-Donor-Out (LODO) calibration (with optional donor-grouped $K$-fold CV via `max_folds` and single-precision SVD / optional CUDA GPU exact $k$-NN scaling to 100k-cell sparse benchmarks in 30.4 s) paired with $D_{\mathrm{eff}}(x) \ge \tau_D$ emits symmetric four-quadrant decisions (`supported-known`, `donor-supported-novel`, `unsupported-known`, `unsupported-anomalous`) so anomalous cells near low-support niches (Q4) are routed to review rather than silently discarded.

---

## Repository Layout

| Directory / File | Description |
| --- | --- |
| `donorsupport/` | Core library: `data.py`, `embeddings.py`, `detectors.py`, `audit.py`, `calibration.py`, `anndata_io.py` |
| `benchmarks/` | Reproducible benchmark scripts (`suite_paradox_dissection.py`, `suite_monopoly_audit.py`, `suite_orthogonality_integration.py`, `suite_lodo_calibration.py`, `suite_scvi_check.py`, `suite_targeted_verification.py`, `build_viz_caches.py`) and single-source truth generator `reporting.py` |
| `figures/` | Publication-grade pure-black Arial Matplotlib scripts (`Fig1`–`Fig4`, `FigS1_targeted_verification.py`, `FigS2_detectors_sensitivity.py`, `GraphicalAbstract.py`, `build_all_figures.py`) |
| `results/` | Precomputed CSV benchmark outputs and verified `SUMMARY_TABLES.md` (enables figure/macro reproduction without raw data downloads) |
| `manuscript/elsevier_cbc/` | Elsevier *Computational Biology and Chemistry* LaTeX manuscript (`main.tex`), Supplementary Material (`supplementary.tex`), `metrics_macros.tex`, verified `references.bib`, `compile.ps1`, and `pack_em_submission.py` |
| `tests/` | Mathematical invariant & donor-isolation tests (`test_donorsupport.py`) and `AnnData` quickstart (`quickstart_anndata.py`) |
| `DATA.md` | Public GEO / HCA accession links, expected `data/raw/` layout, and `DONORSUPPORT_DATA_DIR` configuration |

---

## Quickstart (`AnnData` 2-Line Integration)

```python
import donorsupport as ds

# Audit query cells with donor-isolated Nested LODO from log-normalized expression
# (pass embedding_key="X_pca" to audit inside a frozen precomputed representation)
ds.audit_reference_support(
    adata_ref,
    adata_query,
    donor_key="donor",
    label_key="cell_type",
    alpha=0.10,
    deff_threshold=2.0,
    max_folds=None,   # set e.g. max_folds=10 for large D=50..500 atlases
    use_gpu=False,    # set True for chunked PyTorch CUDA exact k-NN
)
# Writes adata_query.obs["donorsupport_d_eff"], ["donorsupport_n_kish"],
# ["donorsupport_anomaly_score"], ["donorsupport_vote_conf"],
# ["donorsupport_pred_label"], and 4-quadrant ["donorsupport_decision"]
```

---

## Installation and Reproduction

```bash
# Install core package in editable mode (add `.[bench]` for plotting/benchmarking)
pip install -e .

# Run mathematical invariant, donor-isolation, and AnnData contract tests
python tests/test_donorsupport.py --unit
python tests/quickstart_anndata.py --synthetic

# Regenerate all LaTeX macros and publication figures directly from tracked results/
python reproduce.py --mode macros
python reproduce.py --mode figures

# Re-run all raw-data benchmark suites (after preparing raw cohorts per DATA.md)
# Optional: set DONORSUPPORT_DATA_DIR=/path/to/raw_sc_data
python reproduce.py --mode benchmarks

# Optional nonlinear scVI / scArches check on Baron raw UMI counts
python benchmarks/suite_scvi_check.py

# Compile Elsevier CBC manuscript and Supplementary Material
pwsh -File manuscript/elsevier_cbc/compile.ps1

# Verify LaTeX hygiene, 100% BibTeX citation coverage, S1-S15 order, and abstract length
python tests/test_donorsupport.py --unit --check-latex
```

---

## Citation

If you use `DonorSupport` in your research, please cite the accompanying manuscript (see also `CITATION.cff`):

```bibtex
@article{she2026donorsupport,
  author  = {She, Shuo},
  title   = {More cells are not more evidence: Local effective donor support and donor-stratified calibration for single-cell reference mapping},
  journal = {Computational Biology and Chemistry},
  year    = {2026},
  note    = {Submitted; software available at https://github.com/rippleshe/DonorSupport}
}
```

## License

MIT License (see `LICENSE`).
