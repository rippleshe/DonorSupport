"""Single-Source-of-Truth reporting script for DonorSupport.

Reads every CSV/NPZ produced by Suites 1-6 and emits:
  1. manuscript/elsevier_cbc/metrics_macros.tex  (100% CSV-driven LaTeX macros)
  2. results/SUMMARY_TABLES.md                   (human-readable verification tables + Wilcoxon P-values)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript" / "elsevier_cbc"


def _fmt(val: float, digits: int = 1) -> str:
    if pd.isna(val):
        return "NA"
    return f"{float(val):.{digits}f}"


def _fmt_signed(val: float, digits: int = 1) -> str:
    if pd.isna(val):
        return "NA"
    return f"{float(val):+.{digits}f}"


def _fmt_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return f"{mant:.1f} \\times 10^{{{exp}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [f"{v:.2f}" if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("NA" if pd.isna(v) else str(v)) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _donor_mean(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    per_d = df.groupby(group_cols + ["test_donor"], as_index=False)[value_cols].mean()
    return per_d.groupby(group_cols, as_index=False)[value_cols].mean()


def main() -> None:
    npz_beta = np.load(RESULTS_DIR / "viz_baron_beta_contours.npz")
    df_scale = pd.read_csv(RESULTS_DIR / "paradox_scaling_and_detectors.csv")
    df_dis = pd.read_csv(RESULTS_DIR / "two_arm_dissection.csv")
    df_mono = pd.read_csv(RESULTS_DIR / "monopoly_summary_all_cohorts.csv")
    df_sel = pd.read_csv(RESULTS_DIR / "monopoly_selective_transfer.csv")
    df_bnd = pd.read_csv(RESULTS_DIR / "donor_count_deff_boundary.csv")
    df_rc = pd.read_csv(RESULTS_DIR / "risk_coverage_orthogonality.csv")
    df_int = pd.read_csv(RESULTS_DIR / "integration_tradeoff_summary.csv")
    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    df_ab = pd.read_csv(RESULTS_DIR / "conformal_ablation_lodo_mondrian_split.csv")
    df_stab = pd.read_csv(RESULTS_DIR / "scaling_stability_cell_vs_lodo.csv")
    df_rt = pd.read_csv(RESULTS_DIR / "runtime_audit_overhead.csv")
    df_plane = pd.read_csv(RESULTS_DIR / "viz_two_axis_decision_plane.csv")
    df_dec = pd.read_csv(RESULTS_DIR / "deconfounding_stratified_checks.csv")
    df_atlas = pd.read_csv(RESULTS_DIR / "atlas_scalability_benchmark.csv")
    df_scvi = pd.read_csv(RESULTS_DIR / "scvi_baron_validation.csv")
    df_scvi_sc = pd.read_csv(RESULTS_DIR / "scvi_baron_scaling.csv")
    df_sym = pd.read_csv(RESULTS_DIR / "symphonypy_parity.csv")
    df_lisi = pd.read_csv(RESULTS_DIR / "lisi_concordance_summary.csv")
    df_sim = pd.read_csv(RESULTS_DIR / "manifold_shift_simulation.csv")
    df_dec_lodo = pd.read_csv(RESULTS_DIR / "lodo_gain_decomposition.csv")
    df_tau = pd.read_csv(RESULTS_DIR / "tau_d_sensitivity.csv")
    df_pdisp = pd.read_csv(RESULTS_DIR / "per_donor_fpr_summary.csv")
    df_cov = pd.read_csv(RESULTS_DIR / "covid_biological_validation.csv")

    macros: dict[str, str] = {}

    # ---- Cohort sizes (34 cleanly stratified donors across 5 cohorts + 4 severe COVID clinical query donors) ----
    sel_idx = df_sel.set_index("cohort")
    sev_df = df_dec[df_dec["check_name"] == "Lee2020_Healthy_to_Severe"]

    macros["NBaronCells"] = f"{int(sel_idx.loc['Baron_Pancreas', 'n_cells']):,}"
    macros["NBaronDonors"] = str(int(sel_idx.loc["Baron_Pancreas", "n_donors"]))
    macros["NHcaFullCells"] = f"{int(sel_idx.loc['HCA_Heart_Full', 'n_cells']):,}"
    macros["NHcaNucCells"] = f"{int(sel_idx.loc['HCA_Heart_Nuclei', 'n_cells']):,}"
    macros["NHcaDonors"] = str(int(sel_idx.loc["HCA_Heart_Nuclei", "n_donors"]))
    macros["NLeeHCells"] = f"{int(sel_idx.loc['Lee2020_Healthy_PBMC', 'n_cells']):,}"
    macros["NLeeHDonors"] = str(int(sel_idx.loc["Lee2020_Healthy_PBMC", "n_donors"]))
    macros["NLeeMCells"] = f"{int(sel_idx.loc['Lee2020_Mild_PBMC', 'n_cells']):,}"
    macros["NLeeMDonors"] = str(int(sel_idx.loc["Lee2020_Mild_PBMC", "n_donors"]))
    macros["NLeeSCells"] = f"{int(sev_df['n_cells'].sum()):,}"
    macros["NLeeSDonors"] = str(int(sev_df["donor"].nunique()))
    macros["NKangCells"] = f"{int(sel_idx.loc['Kang_PBMC', 'n_cells']):,}"
    macros["NKangDonors"] = str(int(sel_idx.loc["Kang_PBMC", "n_donors"]))

    n_sep = (
        int(sel_idx.loc["Baron_Pancreas", "n_donors"])
        + int(sel_idx.loc["HCA_Heart_Nuclei", "n_donors"])
        + int(sel_idx.loc["Lee2020_Healthy_PBMC", "n_donors"])
        + int(sel_idx.loc["Lee2020_Mild_PBMC", "n_donors"])
    )
    macros["NSepDonors"] = str(n_sep)
    macros["NTotalDonors"] = str(n_sep + int(sel_idx.loc["Kang_PBMC", "n_donors"]))

    # ---- Suite 1A: Baron beta 2D contour ----
    macros["BetaFprSmall"] = _fmt(float(npz_beta["fpr_d1_small"]))
    macros["BetaFprLarge"] = _fmt(float(npz_beta["fpr_d1_large"]))
    macros["BetaFprDThree"] = _fmt(float(npz_beta["fpr_d3_large"]))
    macros["BetaQSmall"] = _fmt(float(npz_beta["q90_d1_small"]), 2)
    macros["BetaQLarge"] = _fmt(float(npz_beta["q90_d1_large"]), 2)
    macros["BetaQDThree"] = _fmt(float(npz_beta["q90_d3_large"]), 2)

    # ---- Suite 1B: Strict without-replacement scaling & 3 detectors ----
    sc_m = _donor_mean(df_scale, ["cohort", "detector", "D_ref", "N_ref"], ["fpr_known_to_novel_pct", "auroc_pct", "q90"])

    def _sc(cohort: str, det: str, d_ref: int, n_ref: int, col: str = "fpr_known_to_novel_pct") -> float:
        sub = sc_m[(sc_m["cohort"] == cohort) & (sc_m["detector"] == det) & (sc_m["D_ref"] == d_ref) & (sc_m["N_ref"] == n_ref)]
        return float(sub[col].iloc[0])

    # Baron
    macros["BaronEucDOneLow"] = _fmt(_sc("Baron_Pancreas", "euclidean_knn", 1, 200))
    macros["BaronEucDOneMid"] = _fmt(_sc("Baron_Pancreas", "euclidean_knn", 1, 500))
    macros["BaronEucDOneHigh"] = _fmt(_sc("Baron_Pancreas", "euclidean_knn", 1, 1000))
    macros["BaronEucDThreeLow"] = _fmt(_sc("Baron_Pancreas", "euclidean_knn", 3, 200))
    macros["BaronEucDThreeHigh"] = _fmt(_sc("Baron_Pancreas", "euclidean_knn", 3, 1000))
    macros["BaronEucDOneAuroc"] = _fmt(_sc("Baron_Pancreas", "euclidean_knn", 1, 1000, "auroc_pct"))
    macros["BaronEucDThreeAuroc"] = _fmt(_sc("Baron_Pancreas", "euclidean_knn", 3, 1000, "auroc_pct"))
    macros["BaronCosDOneLow"] = _fmt(_sc("Baron_Pancreas", "cosine_knn", 1, 200))
    macros["BaronCosDOneHigh"] = _fmt(_sc("Baron_Pancreas", "cosine_knn", 1, 1000))
    macros["BaronCosDThreeLow"] = _fmt(_sc("Baron_Pancreas", "cosine_knn", 3, 200))
    macros["BaronCosDThreeHigh"] = _fmt(_sc("Baron_Pancreas", "cosine_knn", 3, 1000))
    macros["BaronCosDOneAuroc"] = _fmt(_sc("Baron_Pancreas", "cosine_knn", 1, 1000, "auroc_pct"))
    macros["BaronCosDThreeAuroc"] = _fmt(_sc("Baron_Pancreas", "cosine_knn", 3, 1000, "auroc_pct"))
    macros["BaronMahDOneLow"] = _fmt(_sc("Baron_Pancreas", "diag_mahalanobis", 1, 200))
    macros["BaronMahDOneHigh"] = _fmt(_sc("Baron_Pancreas", "diag_mahalanobis", 1, 1000))
    macros["BaronMahDThreeLow"] = _fmt(_sc("Baron_Pancreas", "diag_mahalanobis", 3, 200))
    macros["BaronMahDThreeHigh"] = _fmt(_sc("Baron_Pancreas", "diag_mahalanobis", 3, 1000))
    macros["BaronMahDOneAuroc"] = _fmt(_sc("Baron_Pancreas", "diag_mahalanobis", 1, 1000, "auroc_pct"))
    macros["BaronMahDThreeAuroc"] = _fmt(_sc("Baron_Pancreas", "diag_mahalanobis", 3, 1000, "auroc_pct"))

    # HCA Heart
    macros["HcaEucDOneLow"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 1, 150))
    macros["HcaEucDOneMid"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 1, 300))
    macros["HcaEucDOneHigh"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 1, 450))
    macros["HcaEucDThreeHigh"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 3, 450))
    macros["HcaEucDSixHigh"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 6, 450))
    macros["HcaEucDTwelveLow"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 12, 150))
    macros["HcaEucDTwelveHigh"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 12, 450))
    macros["HcaEucDOneAuroc"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 1, 450, "auroc_pct"))
    macros["HcaEucDTwelveAuroc"] = _fmt(_sc("HCA_Heart", "euclidean_knn", 12, 450, "auroc_pct"))
    macros["HcaCosDOneLow"] = _fmt(_sc("HCA_Heart", "cosine_knn", 1, 150))
    macros["HcaCosDOneHigh"] = _fmt(_sc("HCA_Heart", "cosine_knn", 1, 450))
    macros["HcaCosDTwelveLow"] = _fmt(_sc("HCA_Heart", "cosine_knn", 12, 150))
    macros["HcaCosDTwelveHigh"] = _fmt(_sc("HCA_Heart", "cosine_knn", 12, 450))
    macros["HcaCosDOneAuroc"] = _fmt(_sc("HCA_Heart", "cosine_knn", 1, 450, "auroc_pct"))
    macros["HcaCosDTwelveAuroc"] = _fmt(_sc("HCA_Heart", "cosine_knn", 12, 450, "auroc_pct"))
    macros["HcaMahDOneLow"] = _fmt(_sc("HCA_Heart", "diag_mahalanobis", 1, 150))
    macros["HcaMahDOneHigh"] = _fmt(_sc("HCA_Heart", "diag_mahalanobis", 1, 450))
    macros["HcaMahDTwelveLow"] = _fmt(_sc("HCA_Heart", "diag_mahalanobis", 12, 150))
    macros["HcaMahDTwelveHigh"] = _fmt(_sc("HCA_Heart", "diag_mahalanobis", 12, 450))
    macros["HcaMahDOneAuroc"] = _fmt(_sc("HCA_Heart", "diag_mahalanobis", 1, 450, "auroc_pct"))
    macros["HcaMahDTwelveAuroc"] = _fmt(_sc("HCA_Heart", "diag_mahalanobis", 12, 450, "auroc_pct"))

    # Lee2020 Healthy & Mild PBMC (clean severity-stratified separate-lane cohorts)
    for pref, cname in [("LeeH", "Lee2020_Healthy_PBMC"), ("LeeM", "Lee2020_Mild_PBMC")]:
        macros[f"{pref}EucDOneLow"] = _fmt(_sc(cname, "euclidean_knn", 1, 200))
        macros[f"{pref}EucDOneMid"] = _fmt(_sc(cname, "euclidean_knn", 1, 500))
        macros[f"{pref}EucDOneHigh"] = _fmt(_sc(cname, "euclidean_knn", 1, 1000))
        macros[f"{pref}EucDThreeLow"] = _fmt(_sc(cname, "euclidean_knn", 3, 200))
        macros[f"{pref}EucDThreeHigh"] = _fmt(_sc(cname, "euclidean_knn", 3, 1000))
        macros[f"{pref}CosDOneLow"] = _fmt(_sc(cname, "cosine_knn", 1, 200))
        macros[f"{pref}CosDOneHigh"] = _fmt(_sc(cname, "cosine_knn", 1, 1000))
        macros[f"{pref}CosDThreeLow"] = _fmt(_sc(cname, "cosine_knn", 3, 200))
        macros[f"{pref}CosDThreeHigh"] = _fmt(_sc(cname, "cosine_knn", 3, 1000))

    # Kang PBMC
    macros["KangEucDOneLow"] = _fmt(_sc("Kang_PBMC", "euclidean_knn", 1, 150))
    macros["KangEucDOneHigh"] = _fmt(_sc("Kang_PBMC", "euclidean_knn", 1, 450))
    macros["KangEucDSixLow"] = _fmt(_sc("Kang_PBMC", "euclidean_knn", 6, 150))
    macros["KangEucDSixHigh"] = _fmt(_sc("Kang_PBMC", "euclidean_knn", 6, 450))
    macros["KangEucDOneAuroc"] = _fmt(_sc("Kang_PBMC", "euclidean_knn", 1, 450, "auroc_pct"))
    macros["KangEucDSixAuroc"] = _fmt(_sc("Kang_PBMC", "euclidean_knn", 6, 450, "auroc_pct"))
    macros["KangCosDOneLow"] = _fmt(_sc("Kang_PBMC", "cosine_knn", 1, 150))
    macros["KangCosDOneHigh"] = _fmt(_sc("Kang_PBMC", "cosine_knn", 1, 450))
    macros["KangCosDSixLow"] = _fmt(_sc("Kang_PBMC", "cosine_knn", 6, 150))
    macros["KangCosDSixHigh"] = _fmt(_sc("Kang_PBMC", "cosine_knn", 6, 450))
    macros["KangCosDOneAuroc"] = _fmt(_sc("Kang_PBMC", "cosine_knn", 1, 450, "auroc_pct"))
    macros["KangCosDSixAuroc"] = _fmt(_sc("Kang_PBMC", "cosine_knn", 6, 450, "auroc_pct"))
    macros["KangMahDOneLow"] = _fmt(_sc("Kang_PBMC", "diag_mahalanobis", 1, 150))
    macros["KangMahDOneHigh"] = _fmt(_sc("Kang_PBMC", "diag_mahalanobis", 1, 450))
    macros["KangMahDSixLow"] = _fmt(_sc("Kang_PBMC", "diag_mahalanobis", 6, 150))
    macros["KangMahDSixHigh"] = _fmt(_sc("Kang_PBMC", "diag_mahalanobis", 6, 450))
    macros["KangMahDOneAuroc"] = _fmt(_sc("Kang_PBMC", "diag_mahalanobis", 1, 450, "auroc_pct"))
    macros["KangMahDSixAuroc"] = _fmt(_sc("Kang_PBMC", "diag_mahalanobis", 6, 450, "auroc_pct"))

    # ---- Paired Wilcoxon P-values (Suite 1) ----
    euc_d1 = df_scale[(df_scale["detector"] == "euclidean_knn") & (df_scale["D_ref"] == 1)]
    sep_lo, sep_hi = [], []
    n_sep_worsen = 0
    for prefix, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        sub = euc_d1[euc_d1["cohort"] == cname].groupby(["test_donor", "N_ref"])["fpr_known_to_novel_pct"].mean().unstack()
        lo, hi = sub.columns.min(), sub.columns.max()
        _, pval = wilcoxon(sub[hi], sub[lo])
        macros[f"PScale{prefix}"] = _fmt_p(float(pval))
        macros[f"NWorsen{prefix}"] = str(int((sub[hi] > sub[lo]).sum()))
        if cname != "Kang_PBMC":
            sep_lo.extend(sub[lo].tolist())
            sep_hi.extend(sub[hi].tolist())
            n_sep_worsen += int((sub[hi] > sub[lo]).sum())
    _, p_sep_scale = wilcoxon(sep_hi, sep_lo)
    macros["PScaleAllSep"] = _fmt_p(float(p_sep_scale))
    macros["NSepWorsen"] = str(n_sep_worsen)

    # ---- Suite 1C: Two-arm causal dissection ----
    dis_m = _donor_mean(df_dis, ["cohort", "arm", "n_ref", "n_cal"], ["fpr_known_to_novel_pct", "q90"])

    def _dis_stats(cohort: str, arm: str, vary_col: str) -> tuple[float, float, float, float, float]:
        sub = dis_m[(dis_m["cohort"] == cohort) & (dis_m["arm"] == arm)].sort_values(vary_col)
        lo, hi = sub.iloc[0], sub.iloc[-1]
        return (
            float(hi["fpr_known_to_novel_pct"] - lo["fpr_known_to_novel_pct"]),
            float(lo["q90"]),
            float(hi["q90"]),
            float(lo["fpr_known_to_novel_pct"]),
            float(hi["fpr_known_to_novel_pct"]),
        )

    for prefix, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        da, qalo, qahi, flo_a, fhi_a = _dis_stats(cname, "ArmA_Geometry", "n_ref")
        db, qblo, qbhi, flo_b, fhi_b = _dis_stats(cname, "ArmB_Calibration", "n_cal")
        macros[f"{prefix}ArmADeltaFpr"] = _fmt_signed(da)
        macros[f"{prefix}ArmBDeltaFpr"] = _fmt_signed(db)
        macros[f"{prefix}ArmAQLow"] = _fmt(qalo, 2)
        macros[f"{prefix}ArmAQHigh"] = _fmt(qahi, 2)
        macros[f"{prefix}ArmAFprLow"] = _fmt(flo_a)
        macros[f"{prefix}ArmAFprHigh"] = _fmt(fhi_a)
        macros[f"{prefix}ArmBQLow"] = _fmt(qblo, 2)
        macros[f"{prefix}ArmBQHigh"] = _fmt(qbhi, 2)
        macros[f"{prefix}ArmBFprLow"] = _fmt(flo_b)
        macros[f"{prefix}ArmBFprHigh"] = _fmt(fhi_b)

        sa = df_dis[(df_dis["cohort"] == cname) & (df_dis["arm"] == "ArmA_Geometry")].groupby(["test_donor", "n_ref"])["fpr_known_to_novel_pct"].mean().unstack()
        sb = df_dis[(df_dis["cohort"] == cname) & (df_dis["arm"] == "ArmB_Calibration")].groupby(["test_donor", "n_cal"])["fpr_known_to_novel_pct"].mean().unstack()
        d_a = sa[sa.columns.max()] - sa[sa.columns.min()]
        d_b = sb[sb.columns.max()] - sb[sb.columns.min()]
        common = d_a.index.intersection(d_b.index)
        _, p_ab = wilcoxon(d_a.loc[common], d_b.loc[common])
        macros[f"PArmAB{prefix}"] = _fmt_p(float(p_ab))

    # ---- Suite 2: Real-atlas monopoly audit & donor-count boundary ----
    for pref, cname in [
        ("Baron", "Baron_Pancreas"),
        ("HcaFull", "HCA_Heart_Full"),
        ("HcaNuc", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        macros[f"{pref}MonoPca"] = _fmt(float(sel_idx.loc[cname, "pct_unsupported_pca"]))
        macros[f"{pref}MonoSym"] = _fmt(float(sel_idx.loc[cname, "pct_unsupported_symphony"]))
        macros[f"{pref}MonoSymTwo"] = _fmt(float(sel_idx.loc[cname, "pct_unsupported_symphony"]), 2)
        macros[f"{pref}AllAcc"] = _fmt(float(sel_idx.loc[cname, "all_acc_pct"]))
        macros[f"{pref}UnsupAcc"] = _fmt(float(sel_idx.loc[cname, "unsup_acc_pct"]))

    def _mono_row(cohort: str, ct: str) -> pd.Series:
        return df_mono[(df_mono["cohort"] == cohort) & (df_mono["cell_type"] == ct)].iloc[0]

    r_ac = _mono_row("Baron_Pancreas", "acinar")
    r_be = _mono_row("Baron_Pancreas", "endothelial")
    r_hl = _mono_row("HCA_Heart_Full", "Lymphoid")
    r_he = _mono_row("HCA_Heart_Full", "Endothelial")
    r_hv = _mono_row("HCA_Heart_Full", "Ventricular_Cardiomyocyte")
    r_ha = _mono_row("HCA_Heart_Full", "Atrial_Cardiomyocyte")
    r_hvn = _mono_row("HCA_Heart_Nuclei", "Ventricular_Cardiomyocyte")

    macros["BaronAcinarMonoPca"] = _fmt(float(r_ac["pct_below_deff2"]))
    macros["BaronAcinarMonoSym"] = _fmt(float(r_ac["symphony_pct_below_deff2"]))
    macros["BaronAcinarMeanDeff"] = _fmt(float(r_ac["mean_d_eff"]), 2)
    macros["BaronEndoMonoPca"] = _fmt(float(r_be["pct_below_deff2"]))
    macros["BaronEndoMonoSym"] = _fmt(float(r_be["symphony_pct_below_deff2"]))
    macros["HcaLymphMonoPca"] = _fmt(float(r_hl["pct_below_deff2"]))
    macros["HcaLymphMonoSym"] = _fmt(float(r_hl["symphony_pct_below_deff2"]))
    macros["HcaEndoMonoPca"] = _fmt(float(r_he["pct_below_deff2"]))
    macros["HcaEndoMonoSym"] = _fmt(float(r_he["symphony_pct_below_deff2"]))
    macros["HcaVcmFullMonoPca"] = _fmt(float(r_hv["pct_below_deff2"]))
    macros["HcaVcmFullMonoSym"] = _fmt(float(r_hv["symphony_pct_below_deff2"]))
    macros["HcaAcmFullMonoPca"] = _fmt(float(r_ha["pct_below_deff2"]))
    macros["HcaAcmFullMonoSym"] = _fmt(float(r_ha["symphony_pct_below_deff2"]))
    macros["HcaVcmNucMonoPca"] = _fmt(float(r_hvn["pct_below_deff2"]))

    bnd_m = _donor_mean(df_bnd, ["cohort", "D_ref"], ["mean_d_eff", "pct_pass_deff2", "pct_pass_deff1p5"])

    def _bnd(cohort: str, d_ref: int, col: str) -> float:
        return float(bnd_m[(bnd_m["cohort"] == cohort) & (bnd_m["D_ref"] == d_ref)][col].iloc[0])

    for d_num, d_word in [(2, "Two"), (3, "Three"), (4, "Four"), (6, "Six"), (10, "Ten")]:
        macros[f"BndHcaD{d_word}Mean"] = _fmt(_bnd("HCA_Heart_Nuclei", d_num, "mean_d_eff"), 2)
        macros[f"BndHcaD{d_word}Pass"] = _fmt(_bnd("HCA_Heart_Nuclei", d_num, "pct_pass_deff2"))
        macros[f"BndHcaD{d_word}PassHalf"] = _fmt(_bnd("HCA_Heart_Nuclei", d_num, "pct_pass_deff1p5"))
        if d_num != 10:
            macros[f"BndKangD{d_word}Mean"] = _fmt(_bnd("Kang_PBMC", d_num, "mean_d_eff"), 2)
            macros[f"BndKangD{d_word}Pass"] = _fmt(_bnd("Kang_PBMC", d_num, "pct_pass_deff2"))
            macros[f"BndKangD{d_word}PassHalf"] = _fmt(_bnd("Kang_PBMC", d_num, "pct_pass_deff1p5"))

    # ---- Suite 3: Risk-Coverage Orthogonality (+ DistVoteConf, CorrDelta, RandomAbstain) & Integration ----
    rc15 = df_rc[(df_rc["k"] == 15) & (df_rc["embedding"] == "Unintegrated_PCA")]
    rc_m = _donor_mean(
        rc15,
        ["cohort", "novel_ct", "strategy", "coverage_pct"],
        ["uncond_novel_recall_pct", "novel_retention_pct", "sel_label_risk_pct", "fpr_known_to_novel_pct"],
    )

    def _rc_val(cohort: str, nct: str, strat: str, cov: int, col: str) -> float:
        sub = rc_m[(rc_m["cohort"] == cohort) & (rc_m["novel_ct"] == nct) & (rc_m["strategy"] == strat) & (rc_m["coverage_pct"] == cov)]
        return float(sub[col].iloc[0])

    for prefix, cname, nct in [
        ("Baron", "Baron_Pancreas", "ductal"),
        ("Hca", "HCA_Heart_Nuclei", "Atrial_Cardiomyocyte"),
        ("HcaMye", "HCA_Heart_Nuclei", "Myeloid"),
        ("Kang", "Kang_PBMC", "B"),
    ]:
        for s_tag, s_name in [
            ("Deff", "D_eff"),
            ("Vote", "VoteConf"),
            ("Dist", "DistVoteConf"),
            ("Ent", "EntropyConf"),
            ("Corr", "CorrDelta"),
            ("Kish", "N_Kish"),
            ("Rand", "RandomAbstain"),
        ]:
            macros[f"{prefix}Rec{s_tag}Fifty"] = _fmt(_rc_val(cname, nct, s_name, 50, "uncond_novel_recall_pct"))
            macros[f"{prefix}Ret{s_tag}Fifty"] = _fmt(_rc_val(cname, nct, s_name, 50, "novel_retention_pct"))
            macros[f"{prefix}Risk{s_tag}Fifty"] = _fmt(_rc_val(cname, nct, s_name, 50, "sel_label_risk_pct"))
        macros[f"{prefix}RecFull"] = _fmt(_rc_val(cname, nct, "D_eff", 100, "uncond_novel_recall_pct"))
        macros[f"{prefix}RiskFull"] = _fmt(_rc_val(cname, nct, "D_eff", 100, "sel_label_risk_pct"))

    int_all = _donor_mean(
        df_int,
        ["cohort", "novel_ct", "embedding", "k"],
        ["auroc_pct", "recall_at_fpr10_pct", "cell_fpr_pct", "lodo_fpr_pct", "cell_novel_rec_pct", "lodo_novel_rec_pct", "pct_below_deff2"],
    )

    def _int_val(cohort: str, nct: str, emb: str, col: str, k_val: int = 15) -> float:
        sub = int_all[(int_all["cohort"] == cohort) & (int_all["novel_ct"] == nct) & (int_all["embedding"] == emb) & (int_all["k"] == k_val)]
        return float(sub[col].iloc[0])

    for prefix, cname, nct in [("Baron", "Baron_Pancreas", "ductal"), ("Hca", "HCA_Heart_Nuclei", "Atrial_Cardiomyocyte"), ("Kang", "Kang_PBMC", "B")]:
        for ekey, ename in [("Pca", "Unintegrated_PCA"), ("Sym", "Symphony_LODO"), ("Har", "Harmony_Joint")]:
            macros[f"{prefix}{ekey}Auroc"] = _fmt(_int_val(cname, nct, ename, "auroc_pct"))
            macros[f"{prefix}{ekey}RecTen"] = _fmt(_int_val(cname, nct, ename, "recall_at_fpr10_pct"))
            macros[f"{prefix}{ekey}CellFpr"] = _fmt(_int_val(cname, nct, ename, "cell_fpr_pct"))
            macros[f"{prefix}{ekey}LodoFpr"] = _fmt(_int_val(cname, nct, ename, "lodo_fpr_pct"))
            macros[f"{prefix}{ekey}LodoRec"] = _fmt(_int_val(cname, nct, ename, "lodo_novel_rec_pct"))
            macros[f"{prefix}{ekey}LowDeff"] = _fmt(_int_val(cname, nct, ename, "pct_below_deff2"))
            sub_d = df_int[(df_int["cohort"] == cname) & (df_int["novel_ct"] == nct) & (df_int["embedding"] == ename) & (df_int["k"] == 15)]
            macros[f"{prefix}{ekey}LodoFprSd"] = _fmt(float(sub_d["lodo_fpr_pct"].std(ddof=1)))
            macros[f"{prefix}{ekey}LodoFprMax"] = _fmt(float(sub_d["lodo_fpr_pct"].max()))
        for k_num, k_word in [(30, "Thirty"), (50, "Fifty")]:
            macros[f"{prefix}K{k_word}Auroc"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "auroc_pct", k_num))
            macros[f"{prefix}K{k_word}CellFpr"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "cell_fpr_pct", k_num))
            macros[f"{prefix}K{k_word}LodoFpr"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "lodo_fpr_pct", k_num))
            macros[f"{prefix}K{k_word}LodoRec"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "lodo_novel_rec_pct", k_num))

    for prefix, cname, nct in [
        ("HcaMye", "HCA_Heart_Nuclei", "Myeloid"),
        ("KangNk", "Kang_PBMC", "NK"),
        ("KangCd", "Kang_PBMC", "CD14+Mono"),
    ]:
        macros[f"{prefix}Auroc"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "auroc_pct"))
        macros[f"{prefix}CellFpr"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "cell_fpr_pct"))
        macros[f"{prefix}LodoFpr"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "lodo_fpr_pct"))
        macros[f"{prefix}LodoRec"] = _fmt(_int_val(cname, nct, "Unintegrated_PCA", "lodo_novel_rec_pct"))

    # ---- Suite 4: Nested LODO + Symmetric 4-Quadrant Audit Across All 34 Clean Donors ----
    cal10 = df_cal[df_cal["alpha_pct"] == 10]
    cal_m = cal10.groupby("cohort", as_index=False)[
        [
            "cell_fpr_pct", "lodo_fpr_pct", "two_axis_fpr_all_pct", "two_axis_fpr_sup_pct",
            "cell_nov_rec_pct", "lodo_nov_rec_pct", "two_axis_nov_rec_all_pct", "two_axis_nov_rec_sup_pct",
            "q3_unsupported_known_pct", "q4_unsupported_anom_known_pct", "q4_unsupported_anom_nov_pct",
            "auroc_pct", "unsupported_known_pct",
        ]
    ].mean().set_index("cohort")

    for prefix, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        macros[f"{prefix}CellFpr"] = _fmt(float(cal_m.loc[cname, "cell_fpr_pct"]))
        macros[f"{prefix}LodoFpr"] = _fmt(float(cal_m.loc[cname, "lodo_fpr_pct"]))
        macros[f"{prefix}TwoAxisFpr"] = _fmt(float(cal_m.loc[cname, "two_axis_fpr_all_pct"]))
        macros[f"{prefix}TwoAxisSupFpr"] = _fmt(float(cal_m.loc[cname, "two_axis_fpr_sup_pct"]))
        macros[f"{prefix}UnsupKnown"] = _fmt(float(cal_m.loc[cname, "unsupported_known_pct"]))
        macros[f"{prefix}QThreeKnown"] = _fmt(float(cal_m.loc[cname, "q3_unsupported_known_pct"]))
        macros[f"{prefix}QFourKnown"] = _fmt(float(cal_m.loc[cname, "q4_unsupported_anom_known_pct"]))
        if cname not in ("Lee2020_Healthy_PBMC", "Lee2020_Mild_PBMC"):
            macros[f"{prefix}CellNovRec"] = _fmt(float(cal_m.loc[cname, "cell_nov_rec_pct"]))
            macros[f"{prefix}LodoNovRec"] = _fmt(float(cal_m.loc[cname, "lodo_nov_rec_pct"]))
            macros[f"{prefix}TwoAxisNovRec"] = _fmt(float(cal_m.loc[cname, "two_axis_nov_rec_all_pct"]))
            macros[f"{prefix}TwoAxisNovSupRec"] = _fmt(float(cal_m.loc[cname, "two_axis_nov_rec_sup_pct"]))
            macros[f"{prefix}QFourNov"] = _fmt(float(cal_m.loc[cname, "q4_unsupported_anom_nov_pct"]))
            macros[f"{prefix}Auroc"] = _fmt(float(cal_m.loc[cname, "auroc_pct"]))
        sub = cal10[cal10["cohort"] == cname]
        _, p_c = wilcoxon(sub["cell_fpr_pct"], sub["lodo_fpr_pct"])
        macros[f"PCal{prefix}"] = _fmt_p(float(p_c))

    macros["HcaMaxCellFpr"] = _fmt(float(cal10[cal10["cohort"] == "HCA_Heart_Nuclei"]["cell_fpr_pct"].max()))
    macros["HcaMaxLodoFpr"] = _fmt(float(cal10[cal10["cohort"] == "HCA_Heart_Nuclei"]["lodo_fpr_pct"].max()))
    hca_d6 = cal10[(cal10["cohort"] == "HCA_Heart_Nuclei") & (cal10["test_donor"] == "D6")]
    macros["HcaDSixLodoFpr"] = _fmt(float(hca_d6["lodo_fpr_pct"].iloc[0]))
    sep10 = cal10[cal10["cohort"].isin(["Baron_Pancreas", "HCA_Heart_Nuclei", "Lee2020_Healthy_PBMC", "Lee2020_Mild_PBMC"])]
    macros["SepCellFprMean"] = _fmt(float(sep10["cell_fpr_pct"].mean()))
    macros["SepLodoFprMean"] = _fmt(float(sep10["lodo_fpr_pct"].mean()))
    _, p_sep_cal = wilcoxon(sep10["cell_fpr_pct"], sep10["lodo_fpr_pct"])
    macros["PCalAllSep"] = _fmt_p(float(p_sep_cal))

    # Alpha sweep macros (5, 10, 15, 20%)
    cal_a = df_cal.groupby(["cohort", "alpha_pct"], as_index=False)[["cell_fpr_pct", "lodo_fpr_pct"]].mean()
    for prefix, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        for a_num, a_word in [(5, "Five"), (10, "Ten"), (15, "Fifteen"), (20, "Twenty")]:
            row = cal_a[(cal_a["cohort"] == cname) & (cal_a["alpha_pct"] == a_num)].iloc[0]
            macros[f"{prefix}Alpha{a_word}Cell"] = _fmt(float(row["cell_fpr_pct"]))
            macros[f"{prefix}Alpha{a_word}Lodo"] = _fmt(float(row["lodo_fpr_pct"]))

    # Conformal & detector ablation (Mondrian, Mahalanobis Nested LODO, Split-Donor non-degenerate rows)
    ab_m = df_ab.groupby(["cohort", "method", "alpha_pct"], as_index=False)[["fpr_pct", "novel_rec_pct", "auroc_pct"]].agg(["mean", "median"])
    ab_m.columns = ["cohort", "method", "alpha_pct", "fpr_mean", "fpr_med", "rec_mean", "rec_med", "auc_mean", "auc_med"]
    for prefix, cname in [("Baron", "Baron_Pancreas"), ("Hca", "HCA_Heart_Nuclei"), ("Kang", "Kang_PBMC")]:
        rm = ab_m[(ab_m["cohort"] == cname) & (ab_m["method"] == "Mondrian_Nested_LODO")].iloc[0]
        rmah = ab_m[(ab_m["cohort"] == cname) & (ab_m["method"] == "Mahalanobis_Nested_LODO")].iloc[0]
        rs = ab_m[(ab_m["cohort"] == cname) & (ab_m["method"] == "Split_Donor_50_50_a10")].iloc[0]
        macros[f"{prefix}MondFpr"] = _fmt(float(rm["fpr_mean"]))
        macros[f"{prefix}MondRec"] = _fmt(float(rm["rec_mean"]))
        macros[f"{prefix}MondRecMed"] = _fmt(float(rm["rec_med"]))
        macros[f"{prefix}MahLodoFpr"] = _fmt(float(rmah["fpr_mean"]))
        macros[f"{prefix}MahLodoRec"] = _fmt(float(rmah["rec_mean"]))
        macros[f"{prefix}MahLodoAuroc"] = _fmt(float(rmah["auc_mean"]))
        macros[f"{prefix}SplitFpr"] = _fmt(float(rs["fpr_mean"]))
        macros[f"{prefix}SplitRec"] = _fmt(float(rs["rec_mean"]))

    for tag, mname in [
        ("HcaSplitNineTen", "Split_Donor_30_70_Dcal9_a10"),
        ("HcaSplitSixTwenty", "Split_Donor_50_50_a20"),
        ("HcaSplitNineTwenty", "Split_Donor_30_70_Dcal9_a20"),
    ]:
        sub_sp = ab_m[(ab_m["cohort"] == "HCA_Heart_Nuclei") & (ab_m["method"] == mname)]
        if len(sub_sp) > 0:
            macros[f"{tag}Fpr"] = _fmt(float(sub_sp.iloc[0]["fpr_mean"]))
            macros[f"{tag}Rec"] = _fmt(float(sub_sp.iloc[0]["rec_mean"]))

    # Held-out Baron human4 symmetric 4-quadrant plane (Fig. 4a)
    h4 = df_plane[(df_plane["cohort"] == "Baron_Pancreas") & (df_plane["test_donor"] == "human4")]
    h4_k = h4[h4["is_novel"] == 0]
    h4_n = h4[h4["is_novel"] == 1]
    q_c_h4 = float(h4["q_cell"].iloc[0])
    q_l_h4 = float(h4["q_lodo"].iloc[0])
    macros["HumanFourQCell"] = _fmt(q_c_h4, 1)
    macros["HumanFourQLodo"] = _fmt(q_l_h4, 1)
    macros["HumanFourCellFpr"] = _fmt(float(np.mean(h4_k["anomaly_score"] > q_c_h4) * 100.0))
    macros["HumanFourLodoFpr"] = _fmt(float(np.mean(h4_k["anomaly_score"] > q_l_h4) * 100.0))
    macros["HumanFourTwoAxisFpr"] = _fmt(float(np.mean(h4_k["decision"] == "supported-candidate-anomaly") * 100.0))
    macros["HumanFourLodoRec"] = _fmt(float(np.mean(h4_n["anomaly_score"] > q_l_h4) * 100.0))
    macros["HumanFourTwoAxisRec"] = _fmt(float(np.mean(h4_n["decision"] == "supported-candidate-anomaly") * 100.0))
    macros["HumanFourQFourRec"] = _fmt(float(np.mean(h4_n["decision"] == "low-support-candidate-anomaly") * 100.0))

    # De-confounding & disease-shift checks
    macros["LeeSevCellMean"] = _fmt(float(sev_df["cell_flag_pct"].mean()))
    macros["LeeSevLodoMean"] = _fmt(float(sev_df["lodo_flag_pct"].mean()))
    macros["LeeSevLodoMed"] = _fmt(float(sev_df["lodo_flag_pct"].median()))
    macros["LeeSevLodoMin"] = _fmt(float(sev_df["lodo_flag_pct"].min()))
    macros["LeeSevLodoMax"] = _fmt(float(sev_df["lodo_flag_pct"].max()))
    macros["LeeSevQTwoMean"] = _fmt(float(sev_df["q2_supported_flag_pct"].mean()))

    v2_df = df_dec[df_dec["stratum"] == "HCA_V2_Sanger_7D"]
    v3_df = df_dec[df_dec["stratum"] == "HCA_V3_Harvard_6D"]
    macros["HcaVTwoCellFpr"] = _fmt(float(v2_df["cell_flag_pct"].mean()))
    macros["HcaVTwoLodoFpr"] = _fmt(float(v2_df["lodo_flag_pct"].mean()))
    macros["HcaVTwoMaxFpr"] = _fmt(float(v2_df["lodo_flag_pct"].max()))
    macros["HcaVTwoRec"] = _fmt(float(v2_df["lodo_nov_rec_pct"].mean()))
    macros["HcaVThreeCellFpr"] = _fmt(float(v3_df["cell_flag_pct"].mean()))
    macros["HcaVThreeLodoFpr"] = _fmt(float(v3_df["lodo_flag_pct"].mean()))
    macros["HcaVThreeMaxFpr"] = _fmt(float(v3_df["lodo_flag_pct"].max()))
    macros["HcaVThreeRec"] = _fmt(float(v3_df["lodo_nov_rec_pct"].mean()))

    # TRUE Nested Refit-PCA multi-donor scaling stability (Low, Mid, High + 80/20 Split-Cell + novel recall)
    stab_cols = ["cell_fpr_pct", "lodo_fpr_pct", "cell_q", "lodo_q", "lodo_nov_rec_pct"]
    if "split_cell_fpr_pct" in df_stab.columns:
        stab_cols += ["split_cell_fpr_pct", "split_cell_q", "split_cell_nov_rec_pct"]
    stab_m = _donor_mean(df_stab, ["cohort", "D_ref", "N_ref"], stab_cols)
    for prefix, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        sub = stab_m[stab_m["cohort"] == cname].sort_values("N_ref")
        for idx, tag in [(0, "Low"), (1, "Mid"), (2, "High")]:
            macros[f"{prefix}StabCell{tag}"] = _fmt(float(sub.iloc[idx]["cell_fpr_pct"]))
            macros[f"{prefix}StabLodo{tag}"] = _fmt(float(sub.iloc[idx]["lodo_fpr_pct"]))
            macros[f"{prefix}StabCellQ{tag}"] = _fmt(float(sub.iloc[idx]["cell_q"]), 2)
            macros[f"{prefix}StabLodoQ{tag}"] = _fmt(float(sub.iloc[idx]["lodo_q"]), 2)
            if "split_cell_fpr_pct" in sub.columns:
                macros[f"{prefix}StabSplit{tag}"] = _fmt(float(sub.iloc[idx]["split_cell_fpr_pct"]))
                macros[f"{prefix}StabSplitQ{tag}"] = _fmt(float(sub.iloc[idx]["split_cell_q"]), 2)
            if not pd.isna(sub.iloc[idx]["lodo_nov_rec_pct"]):
                macros[f"{prefix}StabLodoRec{tag}"] = _fmt(float(sub.iloc[idx]["lodo_nov_rec_pct"]))

    # Runtime overhead (median AND min-max ms/s)
    rt_med = df_rt.groupby("cohort")[["n_ref", "n_query", "deff_audit_ms", "cell_cal_ms", "lodo_two_axis_ms"]].median()
    rt_min = df_rt.groupby("cohort")[["deff_audit_ms", "lodo_two_axis_ms"]].min()
    rt_max = df_rt.groupby("cohort")[["deff_audit_ms", "lodo_two_axis_ms"]].max()
    for prefix, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        macros[f"{prefix}MedNRef"] = f"{int(round(float(rt_med.loc[cname, 'n_ref']))):,}"
        macros[f"{prefix}MedNQuery"] = f"{int(round(float(rt_med.loc[cname, 'n_query']))):,}"
        macros[f"{prefix}DeffMs"] = _fmt(float(rt_med.loc[cname, "deff_audit_ms"]), 0)
        macros[f"{prefix}DeffMinMs"] = _fmt(float(rt_min.loc[cname, "deff_audit_ms"]), 0)
        macros[f"{prefix}DeffMaxMs"] = _fmt(float(rt_max.loc[cname, "deff_audit_ms"]), 0)
        macros[f"{prefix}CellCalMs"] = _fmt(float(rt_med.loc[cname, "cell_cal_ms"]), 0)
        macros[f"{prefix}LodoSec"] = _fmt(float(rt_med.loc[cname, "lodo_two_axis_ms"]) / 1000.0, 1)
    macros["GlobalDeffMinMs"] = _fmt(float(df_rt["deff_audit_ms"].min()), 0)
    macros["GlobalDeffMaxMs"] = _fmt(float(df_rt["deff_audit_ms"].max()), 0)

    # Atlas scalability 10k-100k
    at_idx = df_atlas.set_index("n_ref")
    for n_val, n_tag in [(10000, "TenK"), (25000, "TwentyFiveK"), (50000, "FiftyK"), (100000, "HundredK")]:
        r = at_idx.loc[n_val]
        macros[f"Atlas{n_tag}PcaSec"] = _fmt(float(r["single_pca_sec"]), 2)
        macros[f"Atlas{n_tag}DeffCpuMs"] = _fmt(float(r["deff_cpu_ms"]), 0)
        macros[f"Atlas{n_tag}DeffGpuMs"] = _fmt(float(r["deff_gpu_ms"]), 0)
        macros[f"Atlas{n_tag}KFoldSec"] = _fmt(float(r["nested_kfold10_sec"]), 1)
        macros[f"Atlas{n_tag}RssMb"] = f"{int(round(float(r['rss_mb']))):,}"

    # Suite 5: scVI (Frozen vs Nested, matched epochs + Cosine/Z-std) + scArches + official symphonypy parity
    scvi_g = df_scvi.groupby("protocol").mean(numeric_only=True)
    for pref, pname in [("Scvi", "scVI_Unintegrated"), ("ScArches", "scArches_DonorAware")]:
        r = scvi_g.loc[pname]
        macros[f"{pref}BaronAuroc"] = _fmt(float(r["auroc_pct"]))
        macros[f"{pref}BaronCellFpr"] = _fmt(float(r["cell_fpr_pct"]))
        macros[f"{pref}BaronFrzLodoFpr"] = _fmt(float(r["frozen_lodo_fpr_pct"]))
        macros[f"{pref}BaronFrzLodoRec"] = _fmt(float(r["frozen_lodo_nov_rec_pct"]))
        macros[f"{pref}BaronNesLodoFpr"] = _fmt(float(r["nested_lodo_fpr_pct"]))
        macros[f"{pref}BaronNesLodoRec"] = _fmt(float(r["nested_lodo_nov_rec_pct"]))
        macros[f"{pref}BaronCellRec"] = _fmt(float(r["cell_nov_rec_pct"]))
        macros[f"{pref}BaronMono"] = _fmt(float(r["pct_below_deff2"]))
        macros[f"{pref}BaronAcinarMono"] = _fmt(float(r["acinar_pct_below_deff2"]))
        if "nested_lodo_cos_fpr_pct" in r.index:
            macros[f"{pref}BaronCosAuroc"] = _fmt(float(r["auroc_cos_pct"]))
            macros[f"{pref}BaronZstdAuroc"] = _fmt(float(r["auroc_zstd_pct"]))
            macros[f"{pref}BaronCosLodoFpr"] = _fmt(float(r["nested_lodo_cos_fpr_pct"]))
            macros[f"{pref}BaronCosLodoRec"] = _fmt(float(r["nested_lodo_cos_nov_rec_pct"]))
            macros[f"{pref}BaronZstdLodoFpr"] = _fmt(float(r["nested_lodo_zstd_fpr_pct"]))
            macros[f"{pref}BaronZstdLodoRec"] = _fmt(float(r["nested_lodo_zstd_nov_rec_pct"]))

    scvi_s = df_scvi_sc.groupby(["D_ref", "N_ref", "test_donor"])["fpr_pct"].mean().groupby(["D_ref", "N_ref"]).mean()
    macros["ScviDOneLow"] = _fmt(float(scvi_s.loc[(1, 200)]))
    macros["ScviDOneMid"] = _fmt(float(scvi_s.loc[(1, 500)]))
    macros["ScviDOneHigh"] = _fmt(float(scvi_s.loc[(1, 1000)]))
    macros["ScviDThreeLow"] = _fmt(float(scvi_s.loc[(3, 200)]))
    macros["ScviDThreeHigh"] = _fmt(float(scvi_s.loc[(3, 1000)]))

    sym_g = df_sym.groupby("cohort").mean(numeric_only=True)
    for pref, cname in [("Baron", "Baron_Pancreas"), ("Kang", "Kang_PBMC")]:
        r = sym_g.loc[cname]
        macros[f"SymPar{pref}AurocDs"] = _fmt(float(r["auroc_donorsupport_pct"]))
        macros[f"SymPar{pref}AurocSp"] = _fmt(float(r["auroc_symphonypy_pct"]))
        macros[f"SymPar{pref}FprDs"] = _fmt(float(r["cell_fpr_donorsupport_pct"]))
        macros[f"SymPar{pref}FprSp"] = _fmt(float(r["cell_fpr_symphonypy_pct"]))
        macros[f"SymPar{pref}DeffDs"] = _fmt(float(r["mean_deff_donorsupport"]), 2)
        macros[f"SymPar{pref}DeffSp"] = _fmt(float(r["mean_deff_symphonypy"]), 2)
        macros[f"SymPar{pref}R"] = _fmt(float(r["knn_score_pearson_r"]), 3)

    # ---- Suite 6 Check 1: Official harmonypy donor-iLISI parity & two-tier severe concentration ----
    # Pool percentages strictly by cell count (n_query) so Table S10 matches Fig. 2 / Suite 2 full-atlas rates identically
    df_lisi_scat = pd.read_csv(RESULTS_DIR / "viz_lisi_vs_deff_scatter.csv")
    lisi_rows_tbl = []
    for pref, cname in [
        ("Baron", "Baron_Pancreas"),
        ("HcaFull", "HCA_Heart_Full"),
        ("HcaNuc", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        sub_l = df_lisi[df_lisi["cohort"] == cname]
        wq = sub_l["n_query"].to_numpy(dtype=float)
        deff_lt2 = float(np.average(sub_l["pct_deff_lt2"], weights=wq))
        deff_lt15 = float(np.average(sub_l["pct_deff_lt1p5"], weights=wq))
        top80 = float(np.average(sub_l["pct_top_ge80"], weights=wq))
        lisi_lt2 = float(np.average(sub_l["pct_lisi30_lt2"], weights=wq))
        agree30 = float(np.average(sub_l["binary_agree_p30_pct"], weights=wq))
        rho30 = float(sub_l["spearman_rho_p30"].mean())
        rho15 = float(sub_l["spearman_rho_p15"].mean())
        ds_ms = float(sub_l["deff_kernel_ms"].mean())
        li_ms = float(sub_l["lisi30_kernel_ms"].mean())

        macros[f"Lisi{pref}RhoPTh"] = _fmt(rho30, 2)
        macros[f"Lisi{pref}RhoPFif"] = _fmt(rho15, 2)
        macros[f"Lisi{pref}AgreePTh"] = _fmt(agree30)
        macros[f"Lisi{pref}DeffLtTwo"] = _fmt(deff_lt2)
        macros[f"Lisi{pref}LisiLtTwo"] = _fmt(lisi_lt2)
        macros[f"Lisi{pref}SevConc"] = _fmt(deff_lt15)
        macros[f"Lisi{pref}TopEighty"] = _fmt(top80)
        macros[f"Lisi{pref}DsKernMs"] = _fmt(ds_ms, 1)
        macros[f"Lisi{pref}LiKernMs"] = _fmt(li_ms, 0)
        lisi_rows_tbl.append({
            "cohort": cname,
            "pct_deff_lt2": deff_lt2,
            "pct_deff_lt1p5": deff_lt15,
            "pct_top_ge80": top80,
            "pct_lisi30_lt2": lisi_lt2,
            "spearman_rho_p30": rho30,
            "binary_agree_p30_pct": agree30,
            "deff_kernel_ms": ds_ms,
            "lisi30_kernel_ms": li_ms,
        })
    lisi_g = pd.DataFrame(lisi_rows_tbl).set_index("cohort")
    macros["LisiKernelSpeedup"] = _fmt(float((df_lisi["lisi30_kernel_ms"] / df_lisi["deff_kernel_ms"]).median()), 0)
    macros["LisiTotalSpeedup"] = _fmt(float((df_lisi["lisi30_total_ms"] / df_lisi["deff_total_ms"]).median()), 1)
    macros["PooledLisiRho"] = _fmt(float(spearmanr(df_lisi_scat["lisi30"], df_lisi_scat["d_eff"]).statistic), 2)
    macros["PooledLisiAgree"] = _fmt(float(np.mean((df_lisi_scat["lisi30"] < 2.0) == (df_lisi_scat["d_eff"] < 2.0)) * 100.0))

    # ---- Suite 6 Check 2: Controlled low-D manifold-shift simulation (Theorem 1) ----
    sim_piv = df_sim.pivot_table(index="shift_ratio", columns="N_ref", values="fpr_pct", aggfunc="mean")
    macros["SimZeroFprLow"] = _fmt(float(sim_piv.loc[0.0, 100]))
    macros["SimZeroFprHigh"] = _fmt(float(sim_piv.loc[0.0, 5000]))
    macros["SimZeroFprMin"] = _fmt(float(sim_piv.loc[0.0].min()))
    macros["SimZeroFprMax"] = _fmt(float(sim_piv.loc[0.0].max()))
    macros["SimTwoFprLow"] = _fmt(float(sim_piv.loc[2.0, 100]))
    macros["SimTwoFprHigh"] = _fmt(float(sim_piv.loc[2.0, 5000]))
    macros["SimFourFprLow"] = _fmt(float(sim_piv.loc[4.0, 100]))
    macros["SimFourFprHigh"] = _fmt(float(sim_piv.loc[4.0, 5000]))
    macros["SimEightFprLow"] = _fmt(float(sim_piv.loc[8.0, 100]))
    macros["SimEightFprFiveH"] = _fmt(float(sim_piv.loc[8.0, 500]))
    macros["SimEightFprHigh"] = _fmt(float(sim_piv.loc[8.0, 5000]))
    macros["SimTwelveFprLow"] = _fmt(float(sim_piv.loc[12.0, 100]))
    macros["SimTwelveFprTwoFifty"] = _fmt(float(sim_piv.loc[12.0, 250]))
    q_sim = df_sim.groupby("N_ref")["q90_noiseless"].mean()
    sim_slope = float(np.polyfit(np.log(q_sim.index.to_numpy(dtype=float)), np.log(q_sim.to_numpy(dtype=float)), 1)[0])
    macros["SimSlopeEmp"] = _fmt(sim_slope, 2)
    macros["SimQNoisyLow"] = _fmt(float(df_sim[df_sim["N_ref"] == 100]["q90_noisy"].mean()), 2)
    macros["SimQNoisyHigh"] = _fmt(float(df_sim[df_sim["N_ref"] == 5000]["q90_noisy"].mean()), 2)

    # ---- Suite 6 Check 3: Five-way LODO gain decomposition + tau_D sensitivity ----
    dec_g = df_dec_lodo.groupby(["cohort", "method"], as_index=False)[["fpr_pct", "novel_rec_pct"]].mean()
    for pref, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        for mtag, mname in [
            ("SplitCell", "Split_Cell_Conformal"),
            ("FrzLodo", "Frozen_PCA_LODO"),
            ("CellWtLodo", "CellWeighted_Nested_LODO"),
        ]:
            rd = dec_g[(dec_g["cohort"] == cname) & (dec_g["method"] == mname)].iloc[0]
            macros[f"{pref}{mtag}Fpr"] = _fmt(float(rd["fpr_pct"]))
            if not pd.isna(rd["novel_rec_pct"]):
                macros[f"{pref}{mtag}Rec"] = _fmt(float(rd["novel_rec_pct"]))

    tau_g = df_tau.groupby(["cohort", "tau_d"], as_index=False)[
        ["unsupported_known_pct", "sup_fpr_pct", "q2_rec_all_pct", "q2_q4_rec_pct"]
    ].mean()
    for pref, cname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
    ]:
        for tval, ttag in [(1.5, "OneFive"), (1.8, "OneEight"), (2.0, "TwoZero"), (2.5, "TwoFive")]:
            rt = tau_g[(tau_g["cohort"] == cname) & (np.isclose(tau_g["tau_d"], tval))].iloc[0]
            macros[f"Tau{pref}{ttag}Unsup"] = _fmt(float(rt["unsupported_known_pct"]))
            macros[f"Tau{pref}{ttag}SupFpr"] = _fmt(float(rt["sup_fpr_pct"]))
            if not pd.isna(rt["q2_rec_all_pct"]):
                macros[f"Tau{pref}{ttag}QTwoRec"] = _fmt(float(rt["q2_rec_all_pct"]))

    # ---- Suite 6 Check 4: Per-donor 34-donor FPR dispersion summary ----
    pd_idx = df_pdisp.set_index(["stratum", "metric"])
    for stag, sname in [
        ("Baron", "Baron_Pancreas"),
        ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"),
        ("LeeM", "Lee2020_Mild_PBMC"),
        ("Kang", "Kang_PBMC"),
        ("Sep", "Pooled_26_Separate"),
        ("All", "Pooled_34_All"),
    ]:
        for mtag, mname in [("Cell", "Cell_LOO"), ("Lodo", "Nested_LODO"), ("Sup", "Sup_FPR")]:
            rp = pd_idx.loc[(sname, mname)]
            macros[f"Disp{stag}{mtag}Med"] = _fmt(float(rp["median_pct"]))
            macros[f"Disp{stag}{mtag}QTwentyFive"] = _fmt(float(rp["q25_pct"]))
            macros[f"Disp{stag}{mtag}QSeventyFive"] = _fmt(float(rp["q75_pct"]))
            macros[f"Disp{stag}{mtag}Max"] = _fmt(float(rp["max_pct"]))
            macros[f"Disp{stag}{mtag}NGtTen"] = str(int(rp["n_gt10"]))
            macros[f"Disp{stag}{mtag}NGtFifteen"] = str(int(rp["n_gt15"]))
            macros[f"Disp{stag}{mtag}PctGtTen"] = _fmt(float(rp["pct_gt10"]))

    # ---- Suite 6 Check 5: Patient-aggregated Severe COVID-19 bio & QC verification ----
    cov_g = df_cov.groupby(["cohort", "stratum", "group"]).mean(numeric_only=True)

    def _cv(coh: str, strat: str, grp: str, col: str) -> float:
        return float(cov_g.loc[(coh, strat, grp), col])

    macros["CovHlthIsg"] = _fmt(_cv("Lee2020_Healthy_Ref", "All_PBMC", "Healthy_Reference", "isg_mean"), 2)
    macros["CovHlthInfl"] = _fmt(_cv("Lee2020_Healthy_Ref", "All_PBMC", "Healthy_Reference", "infl_mean"), 2)
    macros["CovHlthUmi"] = f"{int(round(_cv('Lee2020_Healthy_Ref', 'All_PBMC', 'Healthy_Reference', 'n_counts_med'))):,}"
    macros["CovHlthMt"] = _fmt(_cv("Lee2020_Healthy_Ref", "All_PBMC", "Healthy_Reference", "mt_frac_pct_mean"), 1)
    for ltag, lname in [("Mye", "Myeloid"), ("T", "T_cell"), ("Nk", "NK_cell"), ("B", "B_cell")]:
        macros[f"CovHlth{ltag}Isg"] = _fmt(_cv("Lee2020_Healthy_Ref", lname, "Healthy_Reference", "isg_mean"), 2)
        macros[f"CovHlth{ltag}Infl"] = _fmt(_cv("Lee2020_Healthy_Ref", lname, "Healthy_Reference", "infl_mean"), 2)
        macros[f"CovHlth{ltag}Umi"] = f"{int(round(_cv('Lee2020_Healthy_Ref', lname, 'Healthy_Reference', 'n_counts_med'))):,}"
        macros[f"CovHlth{ltag}Mt"] = _fmt(_cv("Lee2020_Healthy_Ref", lname, "Healthy_Reference", "mt_frac_pct_mean"), 1)

    cov_n = df_cov.groupby(["cohort", "stratum", "group"])["n_cells"].agg(["min", "max"])

    def _cn_rng(coh: str, strat: str, grp: str) -> str:
        r = cov_n.loc[(coh, strat, grp)]
        return f"{int(r['min']):,}--{int(r['max']):,}"

    macros["CovHlthNRng"] = _cn_rng("Lee2020_Healthy_Ref", "All_PBMC", "Healthy_Reference")
    for ltag, lname in [("Mye", "Myeloid"), ("T", "T_cell"), ("Nk", "NK_cell"), ("B", "B_cell")]:
        macros[f"CovHlth{ltag}NRng"] = _cn_rng("Lee2020_Healthy_Ref", lname, "Healthy_Reference")

    for gtag, gname in [
        ("Flag", "Flagged_Q2_Q4"),
        ("Unflag", "Unflagged_Q1_Q3"),
        ("QTwo", "Q2_Supported_Novel"),
        ("QOne", "Q1_Supported_Known"),
        ("QFour", "Q4_Unsupported_Anom"),
        ("QThree", "Q3_Unsupported_Known"),
    ]:
        macros[f"CovAll{gtag}NRng"] = _cn_rng("Lee2020_Severe_COVID19", "All_PBMC", gname)
        macros[f"CovAll{gtag}Isg"] = _fmt(_cv("Lee2020_Severe_COVID19", "All_PBMC", gname, "isg_mean"), 2)
        macros[f"CovAll{gtag}Infl"] = _fmt(_cv("Lee2020_Severe_COVID19", "All_PBMC", gname, "infl_mean"), 2)
        macros[f"CovAll{gtag}Umi"] = f"{int(round(_cv('Lee2020_Severe_COVID19', 'All_PBMC', gname, 'n_counts_med'))):,}"
        macros[f"CovAll{gtag}Mt"] = _fmt(_cv("Lee2020_Severe_COVID19", "All_PBMC", gname, "mt_frac_pct_mean"), 1)

    for ltag, lname in [("Mye", "Myeloid"), ("T", "T_cell"), ("Nk", "NK_cell"), ("B", "B_cell")]:
        for gtag, gname in [("Flag", "Flagged_Q2_Q4"), ("Unflag", "Unflagged_Q1_Q3")]:
            macros[f"Cov{ltag}{gtag}NRng"] = _cn_rng("Lee2020_Severe_COVID19", lname, gname)
            macros[f"Cov{ltag}{gtag}Isg"] = _fmt(_cv("Lee2020_Severe_COVID19", lname, gname, "isg_mean"), 2)
            macros[f"Cov{ltag}{gtag}Infl"] = _fmt(_cv("Lee2020_Severe_COVID19", lname, gname, "infl_mean"), 2)
            macros[f"Cov{ltag}{gtag}Umi"] = f"{int(round(_cv('Lee2020_Severe_COVID19', lname, gname, 'n_counts_med'))):,}"
            macros[f"Cov{ltag}{gtag}Mt"] = _fmt(_cv("Lee2020_Severe_COVID19", lname, gname, "mt_frac_pct_mean"), 1)

    # ---- Suite 7: Final CBC Pre-Submission Controls ----
    df_dep = pd.read_csv(RESULTS_DIR / "four_quadrant_deployment_audit.csv")
    dep_num_cols = [
        "q1_cov_pct", "q1_total_err_pct", "q1_known_err_pct",
        "q2_known_fpr_pct", "q2_nov_rec_pct", "q2_ppv_pct", "q34_review_pct",
        "rev_capture_known_err_pct", "rev_capture_missed_nov_pct",
        "rev_capture_q1_tot_err_pct", "rev_capture_det_nov_q4_pct",
    ]
    dep_g = df_dep.groupby(["cohort", "novel_ct", "strategy"], as_index=False)[dep_num_cols].mean()
    for ctag, cname, nct in [
        ("Baron", "Baron_Pancreas", "ductal"),
        ("HcaAtrial", "HCA_Heart_Nuclei", "Atrial_Cardiomyocyte"),
        ("HcaMye", "HCA_Heart_Nuclei", "Myeloid"),
        ("Kang", "Kang_PBMC", "B"),
    ]:
        for stag, sname in [
            ("Anom", "Anomaly_Only"),
            ("DeffTwo", "DonorSupport_Deff2"),
            ("DeffOneFive", "DonorSupport_Deff1p5"),
            ("Lisi", "Donor_iLISI30_ge2"),
            ("LisiEq", "Donor_iLISI30_ExactRank2"),
            ("Vote", "VoteConf_ExactRank2"),
            ("InvR", "InvRadius_ExactRank2"),
            ("Rand", "Random_ExactRank2"),
            ("LisiEqOneFive", "Donor_iLISI30_ExactRank1p5"),
            ("VoteOneFive", "VoteConf_ExactRank1p5"),
            ("InvROneFive", "InvRadius_ExactRank1p5"),
            ("RandOneFive", "Random_ExactRank1p5"),
        ]:
            sub_raw = df_dep[(df_dep["cohort"] == cname) & (df_dep["novel_ct"] == nct) & (df_dep["strategy"] == sname)]
            sub = dep_g[(dep_g["cohort"] == cname) & (dep_g["novel_ct"] == nct) & (dep_g["strategy"] == sname)]
            if len(sub) > 0:
                r = sub.iloc[0]
                macros[f"Dep{ctag}{stag}QOneCov"] = _fmt(float(r["q1_cov_pct"]))
                macros[f"Dep{ctag}{stag}QOneTotErr"] = _fmt(float(r["q1_total_err_pct"])) if np.isfinite(r["q1_total_err_pct"]) else "---"
                macros[f"Dep{ctag}{stag}QOneKnErr"] = _fmt(float(r["q1_known_err_pct"])) if np.isfinite(r["q1_known_err_pct"]) else "---"
                macros[f"Dep{ctag}{stag}QTwoFpr"] = _fmt(float(r["q2_known_fpr_pct"]))
                macros[f"Dep{ctag}{stag}QTwoRec"] = _fmt(float(r["q2_nov_rec_pct"]))
                macros[f"Dep{ctag}{stag}QTwoPpv"] = _fmt(float(r["q2_ppv_pct"])) if np.isfinite(r["q2_ppv_pct"]) else "---"
                macros[f"Dep{ctag}{stag}Rev"] = _fmt(float(r["q34_review_pct"]))
                macros[f"Dep{ctag}{stag}RevKnErr"] = _fmt(float(r["rev_capture_known_err_pct"])) if np.isfinite(r["rev_capture_known_err_pct"]) else "---"
                macros[f"Dep{ctag}{stag}RevMissNov"] = _fmt(float(r["rev_capture_missed_nov_pct"])) if np.isfinite(r["rev_capture_missed_nov_pct"]) else "---"
                macros[f"Dep{ctag}{stag}RevDetNov"] = _fmt(float(r["rev_capture_det_nov_q4_pct"])) if np.isfinite(r["rev_capture_det_nov_q4_pct"]) else "---"
                n_val = int((sub_raw["q2_n"] > 0).sum())
                n_tot = int(len(sub_raw))
                macros[f"Dep{ctag}{stag}QTwoValid"] = f"{n_val}/{n_tot}"
                q2_den = float(sub_raw["q2_n"].sum())
                macros[f"Dep{ctag}{stag}QTwoMicroPpv"] = _fmt(100.0 * float(sub_raw["q2_tp"].sum()) / q2_den) if q2_den > 0 else "---"

    # Baron per-donor Q1-Q4 deployment breakdown (M1 transparency vs human4)
    dep_b = df_dep[(df_dep["cohort"] == "Baron_Pancreas") & (df_dep["strategy"] == "DonorSupport_Deff2")].set_index("test_donor")
    for dtag, dname in [("HOne", "human1"), ("HTwo", "human2"), ("HThree", "human3"), ("HFour", "human4")]:
        rb = dep_b.loc[dname]
        macros[f"DepBaron{dtag}QOneCov"] = _fmt(float(rb["q1_cov_pct"]))
        macros[f"DepBaron{dtag}QOneTotErr"] = _fmt(float(rb["q1_total_err_pct"]))
        macros[f"DepBaron{dtag}QTwoFpr"] = _fmt(float(rb["q2_known_fpr_pct"]))
        macros[f"DepBaron{dtag}QTwoRec"] = _fmt(float(rb["q2_nov_rec_pct"]))
        macros[f"DepBaron{dtag}QTwoPpv"] = _fmt(float(rb["q2_ppv_pct"]))
        macros[f"DepBaron{dtag}Rev"] = _fmt(float(rb["q34_review_pct"]))

    df_ir = pd.read_csv(RESULTS_DIR / "invradius_50cov_check.csv")
    ir_g = df_ir.groupby(["cohort", "novel_ct", "axis"], as_index=False)[["risk_50_pct", "rec_50_pct"]].mean()
    for ctag, cname, nct in [
        ("Baron", "Baron_Pancreas", "ductal"),
        ("Hca", "HCA_Heart_Nuclei", "Atrial_Cardiomyocyte"),
        ("HcaMye", "HCA_Heart_Nuclei", "Myeloid"),
        ("Kang", "Kang_PBMC", "B"),
    ]:
        r_ir = ir_g[(ir_g["cohort"] == cname) & (ir_g["novel_ct"] == nct) & (ir_g["axis"] == "InvRadius")].iloc[0]
        macros[f"{ctag}RiskInvRFifty"] = _fmt(float(r_ir["risk_50_pct"]))
        macros[f"{ctag}RecInvRFifty"] = _fmt(float(r_ir["rec_50_pct"]))

    # M1: D_eff-distance coupling & support-conditional LODO (+ per-donor exceedance & sample sizes)
    df_coup = pd.read_csv(RESULTS_DIR / "deff_distance_coupling.csv", keep_default_na=False)
    for col_n in ["spearman_deff_score_known", "mean_deff_known", "mean_deff_novel", "lodo_fpr_pct", "sup2_fpr_pct", "sup2_gt_lodo"]:
        df_coup[col_n] = pd.to_numeric(df_coup[col_n], errors="coerce")
    for ctag, cname, nct in [
        ("Baron", "Baron_Pancreas", "ductal"),
        ("HcaAtrial", "HCA_Heart_Nuclei", "Atrial_Cardiomyocyte"),
        ("HcaMye", "HCA_Heart_Nuclei", "Myeloid"),
        ("LeeH", "Lee2020_Healthy_PBMC", "None"),
        ("LeeM", "Lee2020_Mild_PBMC", "None"),
        ("Kang", "Kang_PBMC", "B"),
    ]:
        sub_c = df_coup[(df_coup["cohort"] == cname) & (df_coup["novel_ct"] == nct)]
        macros[f"Coup{ctag}Rho"] = _fmt_signed(float(sub_c["spearman_deff_score_known"].mean()), 2)
        macros[f"Coup{ctag}DeffKn"] = _fmt(float(sub_c["mean_deff_known"].mean()), 2)
        if sub_c["mean_deff_novel"].notna().any():
            macros[f"Coup{ctag}DeffNv"] = _fmt(float(sub_c["mean_deff_novel"].mean()), 2)
        macros[f"Coup{ctag}SupGt"] = str(int(sub_c["sup2_gt_lodo"].sum()))
        macros[f"Coup{ctag}ND"] = str(int(len(sub_c)))
    coup_prim = df_coup[df_coup["novel_ct"] != "Myeloid"]
    macros["CoupAllSupGt"] = str(int(coup_prim["sup2_gt_lodo"].sum()))

    df_cond = pd.read_csv(RESULTS_DIR / "support_conditional_lodo.csv", keep_default_na=False)
    for col_n in [
        "feasible", "n_inner_pass_donors", "n_inner_elig_cells", "n_outer_elig_known",
        "q_marginal", "q_conditional", "marg_sup_fpr_pct", "cond_sup_fpr_pct", "marg_q2_rec_pct", "cond_q2_rec_pct",
    ]:
        if col_n in df_cond.columns:
            df_cond[col_n] = pd.to_numeric(df_cond[col_n], errors="coerce")
    for ctag, cname, nct in [
        ("Baron", "Baron_Pancreas", "ductal"),
        ("HcaAtrial", "HCA_Heart_Nuclei", "Atrial_Cardiomyocyte"),
        ("HcaMye", "HCA_Heart_Nuclei", "Myeloid"),
        ("LeeH", "Lee2020_Healthy_PBMC", "None"),
        ("LeeM", "Lee2020_Mild_PBMC", "None"),
        ("Kang", "Kang_PBMC", "B"),
    ]:
        for tval, ttag in [(1.5, "OneFive"), (2.0, "TwoZero")]:
            sub_cd = df_cond[(df_cond["cohort"] == cname) & (df_cond["novel_ct"] == nct) & (np.isclose(df_cond["tau_d"], tval))]
            macros[f"Cond{ctag}{ttag}MargFpr"] = _fmt(float(sub_cd["marg_sup_fpr_pct"].mean()))
            if sub_cd["cond_sup_fpr_pct"].notna().any():
                vals_c = sub_cd["cond_sup_fpr_pct"].dropna()
                macros[f"Cond{ctag}{ttag}CondFpr"] = _fmt(float(vals_c.mean()))
                macros[f"Cond{ctag}{ttag}QCond"] = _fmt(float(sub_cd["q_conditional"].mean()), 2)
                macros[f"Cond{ctag}{ttag}NGtTen"] = f"{int((vals_c > 10.0).sum())}/{len(vals_c)}"
                macros[f"Cond{ctag}{ttag}Max"] = _fmt(float(vals_c.max()))
            if "n_inner_pass_donors" in sub_cd.columns:
                pmin, pmax = int(sub_cd["n_inner_pass_donors"].min()), int(sub_cd["n_inner_pass_donors"].max())
                macros[f"Cond{ctag}{ttag}InnerPass"] = f"{pmin}" if pmin == pmax else f"{pmin}--{pmax}"
            if "n_inner_elig_cells" in sub_cd.columns:
                macros[f"Cond{ctag}{ttag}InnerEligMed"] = f"{int(round(float(sub_cd['n_inner_elig_cells'].median()))):,}"
            if "n_outer_elig_known" in sub_cd.columns:
                macros[f"Cond{ctag}{ttag}OuterEligMed"] = f"{int(round(float(sub_cd['n_outer_elig_known'].median()))):,}"
            if sub_cd["marg_q2_rec_pct"].notna().any():
                macros[f"Cond{ctag}{ttag}MargRec"] = _fmt(float(sub_cd["marg_q2_rec_pct"].mean()))
            if sub_cd["cond_q2_rec_pct"].notna().any():
                macros[f"Cond{ctag}{ttag}CondRec"] = _fmt(float(sub_cd["cond_q2_rec_pct"].mean()))

    # Major 3: Per-stratum MAE from nominal 10% across Cell LOO vs Nested LODO
    for stag, cohorts_m in [
        ("Baron", ["Baron_Pancreas"]),
        ("Hca", ["HCA_Heart_Nuclei"]),
        ("LeeH", ["Lee2020_Healthy_PBMC"]),
        ("LeeM", ["Lee2020_Mild_PBMC"]),
        ("Kang", ["Kang_PBMC"]),
        ("Sep", ["Baron_Pancreas", "HCA_Heart_Nuclei", "Lee2020_Healthy_PBMC", "Lee2020_Mild_PBMC"]),
        ("All", ["Baron_Pancreas", "HCA_Heart_Nuclei", "Lee2020_Healthy_PBMC", "Lee2020_Mild_PBMC", "Kang_PBMC"]),
    ]:
        sub_m = cal10[cal10["cohort"].isin(cohorts_m)]
        macros[f"Disp{stag}CellMae"] = _fmt(float(np.mean(np.abs(sub_m["cell_fpr_pct"] - 10.0))))
        macros[f"Disp{stag}LodoMae"] = _fmt(float(np.mean(np.abs(sub_m["lodo_fpr_pct"] - 10.0))))

    # Major 2: Strict single-donor end-to-end refit-PCA endpoints
    df_sref = pd.read_csv(RESULTS_DIR / "single_donor_refit_pca_endpoints.csv")
    for ptag, pname in [("RefitSplit", "SplitCell_RefitPCA"), ("RefitLoo", "CellLOO_RefitPCA")]:
        sub_p = df_sref[df_sref["protocol"] == pname]
        piv_f = sub_p.groupby(["cohort", "test_donor", "tier"])["fpr_known_to_novel_pct"].mean().unstack("tier")
        piv_q = sub_p.groupby(["cohort", "test_donor", "tier"])["q90"].mean().unstack("tier")
        for ctag, cname in [
            ("Baron", "Baron_Pancreas"),
            ("Hca", "HCA_Heart"),
            ("LeeH", "Lee2020_Healthy_PBMC"),
            ("LeeM", "Lee2020_Mild_PBMC"),
            ("Kang", "Kang_PBMC"),
        ]:
            gf = piv_f.loc[cname]
            gq = piv_q.loc[cname]
            macros[f"{ptag}{ctag}Low"] = _fmt(float(gf["Low"].mean()))
            macros[f"{ptag}{ctag}High"] = _fmt(float(gf["High"].mean()))
            macros[f"{ptag}{ctag}Delta"] = _fmt_signed(float((gf["High"] - gf["Low"]).mean()))
            macros[f"{ptag}{ctag}QLow"] = _fmt(float(gq["Low"].mean()), 2)
            macros[f"{ptag}{ctag}QHigh"] = _fmt(float(gq["High"].mean()), 2)
            macros[f"{ptag}{ctag}Worsen"] = f"{int((gf['High'] > gf['Low']).sum())}/{len(gf)}"
        sep_f = piv_f.loc[piv_f.index.get_level_values(0).isin(["Baron_Pancreas", "HCA_Heart", "Lee2020_Healthy_PBMC", "Lee2020_Mild_PBMC"])]
        macros[f"{ptag}SepLow"] = _fmt(float(sep_f["Low"].mean()))
        macros[f"{ptag}SepHigh"] = _fmt(float(sep_f["High"].mean()))
        macros[f"{ptag}SepDelta"] = _fmt_signed(float((sep_f["High"] - sep_f["Low"]).mean()))
        macros[f"{ptag}SepWorsen"] = f"{int((sep_f['High'] > sep_f['Low']).sum())}/{len(sep_f)}"

    # Minor 1: Baron acinar held-out LODO reference breakdown
    df_bac = pd.read_csv(RESULTS_DIR / "baron_acinar_lodo_breakdown.csv").set_index("held_out_donor")
    macros["BaronAcinarHThreeRefN"] = str(int(df_bac.loc["human3", "ref_acinar_total"]))
    macros["BaronAcinarHThreeRefTopN"] = str(int(df_bac.loc["human3", "ref_top_n"]))
    macros["BaronAcinarHThreeRefTopPct"] = _fmt(float(df_bac.loc["human3", "ref_top_share_pct"]))
    macros["BaronAcinarHThreeDeff"] = _fmt(float(df_bac.loc["human3", "query_mean_deff"]), 2)
    macros["BaronAcinarHThreeLtTwo"] = _fmt(float(df_bac.loc["human3", "query_pct_below_2"]))
    macros["BaronAcinarHOneRefTopPct"] = _fmt(float(df_bac.loc["human1", "ref_top_share_pct"]))
    macros["BaronAcinarHOneDeff"] = _fmt(float(df_bac.loc["human1", "query_mean_deff"]), 2)
    macros["BaronAcinarHOneLtTwo"] = _fmt(float(df_bac.loc["human1", "query_pct_below_2"]))

    df_covs = pd.read_csv(RESULTS_DIR / "covid_rigorous_sensitivity.csv")
    covs_4d = df_covs[df_covs["ref_fold"] == "4D_FullHealthy"]
    covs_g = covs_4d.groupby(["analysis", "stratum"]).mean(numeric_only=True)
    macros["CovExclFlagMean"] = _fmt(float(covs_g.loc[("Feature_Excluded_PCA", "All_PBMC"), "flag_pct_all_pbmc"]))
    for atag, aname in [("Def", "Default_PCA"), ("Excl", "Feature_Excluded_PCA")]:
        for stag, sname in [
            ("All", "All_PBMC"), ("NucLin", "Nucleated_LinUMI"),
            ("Mye", "Myeloid"), ("T", "T_cell"), ("Nk", "NK_cell"), ("B", "B_cell"), ("Oth", "Other"),
        ]:
            if (aname, sname) not in covs_g.index:
                continue
            r = covs_g.loc[(aname, sname)]
            sub_s = covs_4d[(covs_4d["analysis"] == aname) & (covs_4d["stratum"] == sname)]
            macros[f"Cov{atag}{stag}FlagIsg"] = _fmt(float(r["isg_flagged"]), 2)
            macros[f"Cov{atag}{stag}UnflagIsg"] = _fmt(float(r["isg_unflagged"]), 2)
            macros[f"Cov{atag}{stag}IsgUmiDiff"] = _fmt_signed(float(r["isg_umi_strat_diff"]), 2)
            macros[f"Cov{atag}{stag}IsgUmiUp"] = f"{int((sub_s['isg_umi_strat_diff'] > 0).sum())}/{len(sub_s)}"
            macros[f"Cov{atag}{stag}FlagInfl"] = _fmt(float(r["infl_flagged"]), 2)
            macros[f"Cov{atag}{stag}UnflagInfl"] = _fmt(float(r["infl_unflagged"]), 2)
            macros[f"Cov{atag}{stag}InflUmiDiff"] = _fmt_signed(float(r["infl_umi_strat_diff"]), 2)
            macros[f"Cov{atag}{stag}InflUmiUp"] = f"{int((sub_s['infl_umi_strat_diff'] > 0).sum())}/{len(sub_s)}"
    covs_3d = df_covs[df_covs["ref_fold"] != "4D_FullHealthy"]
    for atag, aname in [("Def", "Matched3D_Default_PCA"), ("Excl", "Matched3D_Excluded_PCA")]:
        sh = covs_3d[(covs_3d["analysis"] == aname) & (covs_3d["stratum"] == "Healthy_HeldOut")]["flag_pct_all_pbmc"]
        ss = covs_3d[(covs_3d["analysis"] == aname) & (covs_3d["stratum"] == "Severe_Query")]["flag_pct_all_pbmc"]
        macros[f"CovThreeD{atag}HlthMean"] = _fmt(float(sh.mean()))
        macros[f"CovThreeD{atag}SevMean"] = _fmt(float(ss.mean()))
        macros[f"CovThreeD{atag}SevMin"] = _fmt(float(ss.min()))
        macros[f"CovThreeD{atag}SevMax"] = _fmt(float(ss.max()))

    # M2: Platelet & low-UMI composition + filtered sensitivity
    df_plt = pd.read_csv(RESULTS_DIR / "covid_platelet_qc_audit.csv")
    comp_idx = df_plt[df_plt["analysis"] == "Composition_Audit"].set_index("group")
    macros["CovQTwoOtherPct"] = _fmt(float(comp_idx.loc["Severe_Q2", "pct_other"]))
    macros["CovQTwoMyePct"] = _fmt(float(comp_idx.loc["Severe_Q2", "pct_myeloid"]))
    macros["CovQTwoMyeOthPct"] = _fmt(float(comp_idx.loc["Severe_Q2", "pct_myeloid"] + comp_idx.loc["Severe_Q2", "pct_other"]))
    macros["CovQTwoTPct"] = _fmt(float(comp_idx.loc["Severe_Q2", "pct_t_cell"]))
    macros["CovQFourMyePct"] = _fmt(float(comp_idx.loc["Severe_Q4", "pct_myeloid"]))
    macros["CovSevOtherPltPct"] = _fmt(float(comp_idx.loc["Severe_Other", "pct_ppbp_pf4_pos"]))
    macros["CovSevOtherUmi"] = f"{int(round(float(comp_idx.loc['Severe_Other', 'umi_median']))):,}"
    macros["CovSevAllPltPct"] = _fmt(float(comp_idx.loc["Severe_All", "pct_ppbp_pf4_pos"]))
    macros["CovHlthAllPltPct"] = _fmt(float(comp_idx.loc["Healthy_All", "pct_ppbp_pf4_pos"]))
    for atag, aname, aname3 in [
        ("Def", "PlateletFiltered_Default_PCA", "PlateletFiltered_Matched3D_Default_PCA"),
        ("Excl", "PlateletFiltered_Excluded_PCA", "PlateletFiltered_Matched3D_Excluded_PCA"),
    ]:
        sub_p = df_plt[df_plt["analysis"] == aname]
        ph = sub_p[sub_p["group"].str.startswith("Healthy_LODO_")]["flag_rate_pct"]
        ps_df = sub_p[sub_p["group"].str.startswith("Severe_Clean_")].set_index("group")
        ps = ps_df["flag_rate_pct"]
        ps_no9 = ps_df.loc[[g for g in ps_df.index if not g.endswith("SW119")], "flag_rate_pct"]
        macros[f"CovPltFilt{atag}HlthMean"] = _fmt(float(ph.mean()))
        macros[f"CovPltFilt{atag}HlthMed"] = _fmt(float(ph.median()))
        macros[f"CovPltFilt{atag}HlthMin"] = _fmt(float(ph.min()))
        macros[f"CovPltFilt{atag}HlthMax"] = _fmt(float(ph.max()))
        macros[f"CovPltFilt{atag}SevMean"] = _fmt(float(ps.mean()))
        macros[f"CovPltFilt{atag}SevMed"] = _fmt(float(ps.median()))
        macros[f"CovPltFilt{atag}SevNoNineMean"] = _fmt(float(ps_no9.mean()))
        macros[f"CovPltFilt{atag}SevMin"] = _fmt(float(ps.min()))
        macros[f"CovPltFilt{atag}SevMax"] = _fmt(float(ps.max()))
        for ptag, pid in [("OneOhThree", "SW103"), ("OneOneSeven", "SW117"), ("OneOneEight", "SW118"), ("OneOneNine", "SW119")]:
            macros[f"CovPltFilt{atag}{ptag}"] = _fmt(float(ps_df.loc[f"Severe_Clean_{pid}", "flag_rate_pct"]))

        sub_p3 = df_plt[df_plt["analysis"] == aname3]
        if len(sub_p3) > 0:
            ph3 = sub_p3[sub_p3["group"].str.startswith("Healthy_LODO_")].copy()
            ph3["hd"] = ph3["group"].str.replace("Healthy_LODO_", "", regex=False)
            h_map = ph3.set_index("hd")["flag_rate_pct"].to_dict()
            ps3 = sub_p3[sub_p3["group"].str.startswith("Severe_Fold_")].copy()
            parts = ps3["group"].str.split("_")
            ps3["hd"] = parts.str[2]
            ps3["pat"] = parts.str[3]
            pat_means = ps3.groupby("pat")["flag_rate_pct"].mean()
            macros[f"CovPltFiltThreeD{atag}HlthMean"] = _fmt(float(ph3["flag_rate_pct"].mean()))
            macros[f"CovPltFiltThreeD{atag}SevMean"] = _fmt(float(pat_means.mean()))
            macros[f"CovPltFiltThreeD{atag}SevMed"] = _fmt(float(pat_means.median()))
            macros[f"CovPltFiltThreeD{atag}SevNoNineMean"] = _fmt(float(pat_means.drop("SW119").mean()))
            n_gt = int(sum(float(r["flag_rate_pct"]) > float(h_map[r["hd"]]) for _, r in ps3.iterrows()))
            macros[f"CovPltFiltThreeD{atag}FoldPairsGt"] = f"{n_gt}/{len(ps3)}"

    df_spe = pd.read_csv(RESULTS_DIR / "donor_split_empirical_check.csv")
    spe_g = df_spe.groupby(["cohort", "method"], as_index=False)[["fpr_pct", "novel_rec_pct"]].mean()
    for pfx, cname in [
        ("Baron", "Baron_Pancreas"), ("Hca", "HCA_Heart_Nuclei"),
        ("LeeH", "Lee2020_Healthy_PBMC"), ("LeeM", "Lee2020_Mild_PBMC"), ("Kang", "Kang_PBMC"),
    ]:
        for vtag, vname in [("Same", "Split_Donor_Empirical_SameFit"), ("Refit", "Split_Donor_Empirical_FullRefit")]:
            r = spe_g[(spe_g["cohort"] == cname) & (spe_g["method"] == vname)].iloc[0]
            macros[f"{pfx}SplitEmp{vtag}Fpr"] = _fmt(float(r["fpr_pct"]))
            if np.isfinite(r["novel_rec_pct"]):
                macros[f"{pfx}SplitEmp{vtag}Rec"] = _fmt(float(r["novel_rec_pct"]))

    df_imb = pd.read_csv(RESULTS_DIR / "donor_imbalance_stress.csv")
    imb_g = df_imb.groupby(["cohort", "imbalance_mult"], as_index=False).mean(numeric_only=True)
    for ctag, cname in [("Hca", "HCA_Heart_Nuclei"), ("Kang", "Kang_PBMC")]:
        for mval, mtag in [(1, "One"), (2, "Two"), (5, "Five"), (10, "Ten")]:
            r = imb_g[(imb_g["cohort"] == cname) & (imb_g["imbalance_mult"] == mval)].iloc[0]
            macros[f"Imb{ctag}{mtag}Share"] = _fmt(float(r["target_global_share_pct"]))
            macros[f"Imb{ctag}{mtag}Deff"] = _fmt(float(r["mean_deff"]), 2)
            macros[f"Imb{ctag}{mtag}Lisi"] = _fmt(float(r["mean_lisi30"]), 2)
            macros[f"Imb{ctag}{mtag}Bal"] = _fmt(float(r["mean_deff_balanced"]), 2)
            macros[f"Imb{ctag}{mtag}Uniq"] = _fmt(float(r["mean_unique_donors_k50"]), 2)
            macros[f"Imb{ctag}{mtag}Top"] = _fmt(float(r["mean_top1_share_pct"]))
            macros[f"Imb{ctag}{mtag}FlipDeff"] = _fmt(float(r["deff_gate_flip_pct"]))
            macros[f"Imb{ctag}{mtag}FlipLisi"] = _fmt(float(r["lisi30_gate_flip_pct"]))

    # m1: All-fold matched-graph timing (vectorized NumPy binary-search LISI vs official harmonypy)
    df_mgt = pd.read_csv(RESULTS_DIR / "lisi_matched_graph_timing.csv")
    mgt_g = df_mgt.groupby(["cohort", "k_graph"], as_index=False).mean(numeric_only=True)
    for ctag, cname in [
        ("Baron", "Baron_Pancreas"), ("HcaFull", "HCA_Heart_Full"),
        ("LeeH", "Lee2020_Healthy_PBMC"), ("Kang", "Kang_PBMC"),
    ]:
        for kv, ktag in [(50, "Fifty"), (90, "Ninety")]:
            r = mgt_g[(mgt_g["cohort"] == cname) & (mgt_g["k_graph"] == kv)].iloc[0]
            macros[f"Mgt{ctag}{ktag}KnnMs"] = _fmt(float(r["knn_ms"]))
            macros[f"Mgt{ctag}{ktag}DsKernMs"] = _fmt(float(r["deff_kernel_ms"]))
            macros[f"Mgt{ctag}{ktag}VecKernMs"] = _fmt(float(r["lisi_vec_kernel_ms"]))
            macros[f"Mgt{ctag}{ktag}LiKernMs"] = _fmt(float(r["lisi_kernel_ms"]))
            macros[f"Mgt{ctag}{ktag}DsEtoEMs"] = _fmt(float(r["deff_e2e_ms"]))
            macros[f"Mgt{ctag}{ktag}VecEtoEMs"] = _fmt(float(r["lisi_vec_e2e_ms"]))
            macros[f"Mgt{ctag}{ktag}LiEtoEMs"] = _fmt(float(r["lisi_e2e_ms"]))
            macros[f"Mgt{ctag}{ktag}VecKernSpd"] = _fmt(float(r["vec_kernel_speedup"]), 1)
            macros[f"Mgt{ctag}{ktag}VecEtoESpd"] = _fmt(float(r["vec_e2e_speedup"]), 1)
            macros[f"Mgt{ctag}{ktag}KernSpd"] = _fmt(float(r["kernel_speedup"]), 0)
            macros[f"Mgt{ctag}{ktag}EtoESpd"] = _fmt(float(r["e2e_speedup"]))
            macros[f"Mgt{ctag}{ktag}Rho"] = _fmt(float(r["spearman_rho"]), 2)
            macros[f"Mgt{ctag}{ktag}Agree"] = _fmt(float(r["agree_lt2_pct"]))
    m50 = mgt_g[mgt_g["k_graph"] == 50]
    m90 = mgt_g[mgt_g["k_graph"] == 90]
    macros["MgtFiftyVecKernMin"] = _fmt(float(m50["vec_kernel_speedup"].min()), 1)
    macros["MgtFiftyVecKernMax"] = _fmt(float(m50["vec_kernel_speedup"].max()), 1)
    macros["MgtFiftyVecEtoEMin"] = _fmt(float(m50["vec_e2e_speedup"].min()), 1)
    macros["MgtFiftyVecEtoEMax"] = _fmt(float(m50["vec_e2e_speedup"].max()), 1)
    macros["MgtNinetyVecKernMin"] = _fmt(float(m90["vec_kernel_speedup"].min()), 1)
    macros["MgtNinetyVecKernMax"] = _fmt(float(m90["vec_kernel_speedup"].max()), 1)
    macros["MgtNinetyVecEtoEMin"] = _fmt(float(m90["vec_e2e_speedup"].min()), 1)
    macros["MgtNinetyVecEtoEMax"] = _fmt(float(m90["vec_e2e_speedup"].max()), 1)
    macros["MgtFiftyKernMin"] = _fmt(float(m50["kernel_speedup"].min()), 0)
    macros["MgtFiftyKernMax"] = _fmt(float(m50["kernel_speedup"].max()), 0)
    macros["MgtFiftyEtoEMin"] = _fmt(float(m50["e2e_speedup"].min()))
    macros["MgtFiftyEtoEMax"] = _fmt(float(m50["e2e_speedup"].max()))
    macros["MgtNinetyKernMin"] = _fmt(float(m90["kernel_speedup"].min()), 0)
    macros["MgtNinetyKernMax"] = _fmt(float(m90["kernel_speedup"].max()), 0)
    macros["MgtNinetyEtoEMin"] = _fmt(float(m90["e2e_speedup"].min()))
    macros["MgtNinetyEtoEMax"] = _fmt(float(m90["e2e_speedup"].max()))

    # m3: HCA finite-sample adjusted LODO
    df_hfs = pd.read_csv(RESULTS_DIR / "hca_finite_sample_lodo.csv")
    macros["HcaFsAdjU"] = _fmt(float(df_hfs["u_adjusted"].iloc[0]), 4)
    macros["HcaFsAdjThr"] = _fmt(float(df_hfs["q_adj"].mean()), 2)
    macros["HcaFsAdjFpr"] = _fmt(float(df_hfs["adj_fpr_pct"].mean()))
    macros["HcaFsAdjMaxFpr"] = _fmt(float(df_hfs["adj_fpr_pct"].max()))
    macros["HcaFsAdjRec"] = _fmt(float(df_hfs["adj_rec_pct"].mean()))

    df_hkf = pd.read_csv(RESULTS_DIR / "hca_kfold_vs_lodo.csv")
    hkf_g = df_hkf.groupby("cv_scheme").mean(numeric_only=True)
    for ktag, kname in [("Exact", "Exact_LODO_13fold"), ("KSeven", "Grouped_K7"), ("KFive", "Grouped_K5")]:
        r = hkf_g.loc[kname]
        macros[f"HcaKf{ktag}Thr"] = _fmt(float(r["threshold"]), 2)
        macros[f"HcaKf{ktag}Fpr"] = _fmt(float(r["fpr_pct"]))
        macros[f"HcaKf{ktag}Rec"] = _fmt(float(r["novel_rec_pct"]))
        macros[f"HcaKf{ktag}Sec"] = _fmt(float(r["wall_sec"]))

    df_sci = pd.read_csv(RESULTS_DIR / "simulation_slope_ci.csv").set_index("regime")
    macros["SimSlopeClean"] = _fmt(float(df_sci.loc["Noiseless_m3", "slope_mean"]), 3)
    macros["SimSlopeCleanLo"] = _fmt(float(df_sci.loc["Noiseless_m3", "ci95_low"]), 3)
    macros["SimSlopeCleanHi"] = _fmt(float(df_sci.loc["Noiseless_m3", "ci95_high"]), 3)
    macros["SimSlopeNoisy"] = _fmt(float(df_sci.loc["Noisy_sigma0p04", "slope_mean"]), 3)
    macros["SimSlopeNoisyLo"] = _fmt(float(df_sci.loc["Noisy_sigma0p04", "ci95_low"]), 3)
    macros["SimSlopeNoisyHi"] = _fmt(float(df_sci.loc["Noisy_sigma0p04", "ci95_high"]), 3)

    # ---- Write metrics_macros.tex ----
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated by benchmarks/reporting.py from DonorSupport/results/*.csv",
        "% Do NOT hand-edit numeric claims; regenerate from CSV truth.",
        "",
    ]
    for k in sorted(macros.keys()):
        lines.append(f"\\newcommand{{\\{k}}}{{{macros[k]}}}")
    out_tex = MANUSCRIPT_DIR / "metrics_macros.tex"
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- Write SUMMARY_TABLES.md ----
    md = [
        "# DonorSupport Verified Benchmark Summary Tables (34 Cleanly Stratified Human Donors, 5 Cohorts + 4 Severe COVID Clinical Queries)",
        "",
        "All statistics are aggregated at the held-out donor level under the unified donor-isolated `p = 30` standardized 1,500-HVG PCA standard (`float32` SVD, exact `inverted_cdf` conformal order statistics, true Nested Refit-PCA / Refit-Symphony / Inner-Joint Harmony LODO, symmetric 4-quadrant decision rule, and exact tie-broken matched-coverage evaluation).",
        "",
        "## 1. Strict Without-Replacement Scaling & 3-Detector Invariance (Suite 1)",
        "",
        _df_to_md(sc_m),
        "",
        "## 2. Two-Arm Causal Dissection at D = 1 (Suite 1)",
        "",
        _df_to_md(dis_m),
        "",
        "## 3. Real-Atlas Monopoly Summary & Selective Transfer (Suite 2)",
        "",
        _df_to_md(df_sel),
        "",
        "## 4. Donor-Count Margin Boundary (Suite 2)",
        "",
        _df_to_md(bnd_m),
        "",
        "## 5. Nested & Inner-Joint Integration Trade-Off + Recall@FPR10 (Suite 3, k = 15)",
        "",
        _df_to_md(int_all[int_all["k"] == 15]),
        "",
        "## 6. Nested LODO & Symmetric 4-Quadrant Audit at alpha = 10% (Suite 4)",
        "",
        _df_to_md(cal_m.reset_index()),
        "",
        "## 7. Conformal & Detector Ablation (Suite 4)",
        "",
        _df_to_md(ab_m),
        "",
        "## 8. De-confounding & Disease-Shift Checks (Suite 4)",
        "",
        _df_to_md(df_dec),
        "",
        "## 9. TRUE Nested Refit-PCA Multi-Donor Scaling Stability (Suite 4)",
        "",
        _df_to_md(stab_m),
        "",
        "## 10. Real 10k-100k Atlas Scalability Benchmark (Suite 4)",
        "",
        _df_to_md(df_atlas),
        "",
        "## 11. Nonlinear scVI / scArches Validation & Official symphonypy Parity (Suite 5)",
        "",
        _df_to_md(scvi_g.reset_index()),
        "",
        _df_to_md(sym_g.reset_index()),
        "",
        "## 12. Median Single-Fold Runtime Overhead (ms, Suite 4)",
        "",
        _df_to_md(rt_med.reset_index()),
        "",
        "## 13. Official harmonypy donor-iLISI Parity & Two-Tier Severe Concentration (Suite 6)",
        "",
        _df_to_md(lisi_g.reset_index()[["cohort", "pct_deff_lt2", "pct_deff_lt1p5", "pct_top_ge80", "pct_lisi30_lt2", "spearman_rho_p30", "binary_agree_p30_pct", "deff_kernel_ms", "lisi30_kernel_ms"]]),
        "",
        "## 14. Controlled Manifold-Shift Simulation (Theorem 1, Suite 6)",
        "",
        _df_to_md(sim_piv.reset_index()),
        "",
        "## 15. Five-Way LODO Gain Decomposition (Suite 6)",
        "",
        _df_to_md(dec_g),
        "",
        "## 16. Threshold tau_D Sensitivity (Suite 6)",
        "",
        _df_to_md(tau_g),
        "",
        "## 17. Per-Donor 34-Donor FPR Dispersion Summary (Suite 6)",
        "",
        _df_to_md(df_pdisp),
        "",
        "## 18. Severe COVID-19 Patient-Aggregated Biological & QC Verification (Suite 6)",
        "",
        _df_to_md(cov_g.reset_index()),
        "",
    ]
    out_md = RESULTS_DIR / "SUMMARY_TABLES.md"
    out_md.write_text("\n".join(md), encoding="utf-8")

    print(f"[OK] Wrote {len(macros)} macros to {out_tex}")
    print(f"[OK] Wrote summary tables to {out_md}")


if __name__ == "__main__":
    main()
