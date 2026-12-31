"""Build lightweight real-data visualization caches for Fig. 2 (donor-share composition)
and Fig. 4 (held-out real-cell two-axis decision plane).
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from donorsupport.calibration import CellLevelCalibrator, TwoAxisNoveltyAuditor
from donorsupport.data import iter_lodo_folds, load_baron_pancreas, load_hca_heart
from donorsupport.embeddings import SymphonyLODOEmbedder, UnintegratedPCAEmbedder

RESULTS_DIR = REPO_ROOT / "results"


def build_donor_composition_cache() -> pd.DataFrame:
    rows = []
    for cname, cohort in [
        ("Baron_Pancreas", load_baron_pancreas()),
        ("HCA_Heart_Full", load_hca_heart(nuclei_only=False)),
    ]:
        df = pd.DataFrame({"cell_type": cohort.cell_types, "donor": cohort.donors})
        ct_tot = df.groupby("cell_type").size().to_dict()
        grp = df.groupby(["cell_type", "donor"]).size().reset_index(name="n_cells")
        grp["total_ct_cells"] = grp["cell_type"].map(ct_tot)
        grp["share_pct"] = grp["n_cells"] / grp["total_ct_cells"] * 100.0
        grp.insert(0, "cohort", cname)
        rows.append(grp)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(RESULTS_DIR / "viz_lineage_donor_composition.csv", index=False)
    return out


def build_two_axis_plane_cache() -> pd.DataFrame:
    baron = load_baron_pancreas()
    hca = load_hca_heart(nuclei_only=True)

    all_rows = []
    # Only Baron Unintegrated_PCA (for Fig. 4a) + HCA Nuclei Unintegrated_PCA (fast, ~15s!)
    specs = [
        ("Baron_Pancreas", baron, "ductal", "Unintegrated_PCA"),
    ]
    for cname, cohort, nct, mode in specs:
        print(f"=== {cname} | {mode} ===")
        for td, tr_m, te_m in iter_lodo_folds(cohort, novel_cell_type=nct):
            y_te = cohort.cell_types[te_m]
            is_nov = y_te == nct
            if int(is_nov.sum()) < 25:
                continue
            if mode == "Unintegrated_PCA":
                fac = lambda: UnintegratedPCAEmbedder(1500, 30, True, 42)
            else:
                fac = lambda: SymphonyLODOEmbedder(1500, 30, True, 42)

            aud = TwoAxisNoveltyAuditor("euclidean_knn", 15, 50, 0.10, 2.0).fit_from_expression(
                cohort.X_log[tr_m], cohort.donors[tr_m], cohort.cell_types[tr_m], fac
            )
            Z_tr = aud.Z_ref_
            cc = CellLevelCalibrator("euclidean_knn", 15, 0.10).fit(Z_tr, cohort.cell_types[tr_m], cohort.donors[tr_m])
            res = aud.audit_expression(cohort.X_log[te_m])
            s = res["anomaly_score"]
            de = res["d_eff"]
            dec = res["decisions"]
            q_c = float(cc.threshold_)
            q_l = float(res["threshold"])
            fnr_c = float(np.mean(s[~is_nov] > q_c) * 100.0)
            fnr_l = float(np.mean(s[~is_nov] > q_l) * 100.0)
            fnr_2 = float(np.mean(dec[~is_nov] == "supported-candidate-anomaly") * 100.0)
            rec_l = float(np.mean(s[is_nov] > q_l) * 100.0)
            rec_2 = float(np.mean(dec[is_nov] == "supported-candidate-anomaly") * 100.0)
            rec_q4 = float(np.mean(dec[is_nov] == "low-support-candidate-anomaly") * 100.0)
            uns_k = float(np.mean(de[~is_nov] < 2.0) * 100.0)
            print(
                f"  {td:7s}: known={(~is_nov).sum():4d} nov={is_nov.sum():3d} | "
                f"qC={q_c:5.2f} qL={q_l:5.2f} | cellFPR={fnr_c:4.1f}% lodoFPR={fnr_l:4.1f}% q2FPR={fnr_2:4.1f}% | "
                f"recLODO={rec_l:4.1f}% (Q2={rec_2:4.1f}% + Q4={rec_q4:4.1f}%) | unsupKnown={uns_k:4.1f}%"
            )
            df_f = pd.DataFrame({
                "cohort": cname,
                "embedding": mode,
                "test_donor": td,
                "cell_type": y_te,
                "is_novel": is_nov.astype(int),
                "d_eff": de.astype(np.float32),
                "anomaly_score": s.astype(np.float32),
                "vote_conf": res["vote_conf"].astype(np.float32),
                "q_cell": np.float32(q_c),
                "q_lodo": np.float32(q_l),
                "decision": dec,
            })
            all_rows.append(df_f)

    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(RESULTS_DIR / "viz_two_axis_decision_plane.csv", index=False)
    return out


def main() -> None:
    t0 = time.perf_counter()
    build_donor_composition_cache()
    build_two_axis_plane_cache()
    print(f"[DONE] Visual caches written in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
