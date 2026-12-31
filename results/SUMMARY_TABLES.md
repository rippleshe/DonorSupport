# DonorSupport Verified Benchmark Summary Tables (34 Cleanly Stratified Human Donors, 5 Cohorts + 4 Severe COVID Clinical Queries)

All statistics are aggregated at the held-out donor level under the unified donor-isolated `p = 30` standardized 1,500-HVG PCA standard (`float32` SVD, exact `inverted_cdf` conformal order statistics, true Nested Refit-PCA / Refit-Symphony / Inner-Joint Harmony LODO, symmetric 4-quadrant decision rule, and exact tie-broken matched-coverage evaluation).

## 1. Strict Without-Replacement Scaling & 3-Detector Invariance (Suite 1)

| cohort | detector | D_ref | N_ref | fpr_known_to_novel_pct | auroc_pct | q90 |
| --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | cosine_knn | 1 | 200 | 54.11 | 61.59 | 0.42 |
| Baron_Pancreas | cosine_knn | 1 | 500 | 59.17 | 62.31 | 0.33 |
| Baron_Pancreas | cosine_knn | 1 | 1000 | 61.85 | 63.55 | 0.28 |
| Baron_Pancreas | cosine_knn | 3 | 200 | 18.71 | 66.26 | 0.51 |
| Baron_Pancreas | cosine_knn | 3 | 500 | 20.23 | 72.13 | 0.40 |
| Baron_Pancreas | cosine_knn | 3 | 1000 | 22.91 | 73.13 | 0.34 |
| Baron_Pancreas | diag_mahalanobis | 1 | 200 | 26.07 | 85.47 | 8.76 |
| Baron_Pancreas | diag_mahalanobis | 1 | 500 | 32.87 | 89.00 | 7.58 |
| Baron_Pancreas | diag_mahalanobis | 1 | 1000 | 36.22 | 89.68 | 7.26 |
| Baron_Pancreas | diag_mahalanobis | 3 | 200 | 13.23 | 86.30 | 8.78 |
| Baron_Pancreas | diag_mahalanobis | 3 | 500 | 11.27 | 94.58 | 7.30 |
| Baron_Pancreas | diag_mahalanobis | 3 | 1000 | 9.20 | 96.13 | 7.08 |
| Baron_Pancreas | euclidean_knn | 1 | 200 | 30.18 | 85.17 | 17.18 |
| Baron_Pancreas | euclidean_knn | 1 | 500 | 38.90 | 86.32 | 14.68 |
| Baron_Pancreas | euclidean_knn | 1 | 1000 | 44.93 | 86.93 | 13.33 |
| Baron_Pancreas | euclidean_knn | 3 | 200 | 15.34 | 86.11 | 19.93 |
| Baron_Pancreas | euclidean_knn | 3 | 500 | 14.29 | 93.53 | 16.17 |
| Baron_Pancreas | euclidean_knn | 3 | 1000 | 14.16 | 94.31 | 14.83 |
| HCA_Heart | cosine_knn | 1 | 150 | 34.81 | 62.22 | 0.36 |
| HCA_Heart | cosine_knn | 1 | 300 | 43.61 | 67.45 | 0.27 |
| HCA_Heart | cosine_knn | 1 | 450 | 47.13 | 69.73 | 0.24 |
| HCA_Heart | cosine_knn | 12 | 150 | 8.68 | 65.01 | 0.44 |
| HCA_Heart | cosine_knn | 12 | 300 | 9.00 | 70.39 | 0.35 |
| HCA_Heart | cosine_knn | 12 | 450 | 9.23 | 72.78 | 0.31 |
| HCA_Heart | diag_mahalanobis | 1 | 150 | 32.27 | 70.38 | 8.73 |
| HCA_Heart | diag_mahalanobis | 1 | 300 | 40.96 | 74.93 | 7.61 |
| HCA_Heart | diag_mahalanobis | 1 | 450 | 43.22 | 76.28 | 7.36 |
| HCA_Heart | diag_mahalanobis | 12 | 150 | 7.37 | 65.73 | 8.20 |
| HCA_Heart | diag_mahalanobis | 12 | 300 | 6.56 | 69.71 | 7.63 |
| HCA_Heart | diag_mahalanobis | 12 | 450 | 6.25 | 71.38 | 7.37 |
| HCA_Heart | euclidean_knn | 1 | 150 | 27.92 | 52.88 | 14.94 |
| HCA_Heart | euclidean_knn | 1 | 300 | 36.99 | 58.04 | 12.77 |
| HCA_Heart | euclidean_knn | 1 | 450 | 41.17 | 60.60 | 11.88 |
| HCA_Heart | euclidean_knn | 3 | 150 | 11.13 | 54.73 | 16.17 |
| HCA_Heart | euclidean_knn | 3 | 300 | 12.94 | 60.38 | 14.10 |
| HCA_Heart | euclidean_knn | 3 | 450 | 14.42 | 63.10 | 13.07 |
| HCA_Heart | euclidean_knn | 6 | 150 | 9.28 | 55.31 | 16.49 |
| HCA_Heart | euclidean_knn | 6 | 300 | 9.90 | 61.07 | 14.48 |
| HCA_Heart | euclidean_knn | 6 | 450 | 10.49 | 63.80 | 13.47 |
| HCA_Heart | euclidean_knn | 12 | 150 | 7.63 | 56.28 | 16.80 |
| HCA_Heart | euclidean_knn | 12 | 300 | 7.78 | 61.88 | 14.88 |
| HCA_Heart | euclidean_knn | 12 | 450 | 8.14 | 64.60 | 13.86 |
| Kang_PBMC | cosine_knn | 1 | 150 | 9.55 | 87.51 | 0.49 |
| Kang_PBMC | cosine_knn | 1 | 300 | 8.70 | 90.42 | 0.40 |
| Kang_PBMC | cosine_knn | 1 | 450 | 8.30 | 91.15 | 0.37 |
| Kang_PBMC | cosine_knn | 6 | 150 | 7.11 | 88.95 | 0.50 |
| Kang_PBMC | cosine_knn | 6 | 300 | 6.45 | 91.44 | 0.42 |
| Kang_PBMC | cosine_knn | 6 | 450 | 6.23 | 92.16 | 0.38 |
| Kang_PBMC | diag_mahalanobis | 1 | 150 | 6.34 | 78.81 | 7.71 |
| Kang_PBMC | diag_mahalanobis | 1 | 300 | 5.48 | 80.56 | 7.05 |
| Kang_PBMC | diag_mahalanobis | 1 | 450 | 5.42 | 80.51 | 6.93 |
| Kang_PBMC | diag_mahalanobis | 6 | 150 | 4.30 | 81.57 | 7.63 |
| Kang_PBMC | diag_mahalanobis | 6 | 300 | 4.18 | 83.66 | 7.05 |
| Kang_PBMC | diag_mahalanobis | 6 | 450 | 4.09 | 84.23 | 6.96 |
| Kang_PBMC | euclidean_knn | 1 | 150 | 7.18 | 75.50 | 14.70 |
| Kang_PBMC | euclidean_knn | 1 | 300 | 6.92 | 78.34 | 13.40 |
| Kang_PBMC | euclidean_knn | 1 | 450 | 6.66 | 79.64 | 12.77 |
| Kang_PBMC | euclidean_knn | 3 | 150 | 6.14 | 76.17 | 14.91 |
| Kang_PBMC | euclidean_knn | 3 | 300 | 5.83 | 78.85 | 13.62 |
| Kang_PBMC | euclidean_knn | 3 | 450 | 5.47 | 80.24 | 13.06 |
| Kang_PBMC | euclidean_knn | 6 | 150 | 6.15 | 76.22 | 14.87 |
| Kang_PBMC | euclidean_knn | 6 | 300 | 5.72 | 79.01 | 13.64 |
| Kang_PBMC | euclidean_knn | 6 | 450 | 5.38 | 80.38 | 13.07 |
| Lee2020_Healthy_PBMC | cosine_knn | 1 | 200 | 23.48 | NA | 0.32 |
| Lee2020_Healthy_PBMC | cosine_knn | 1 | 500 | 24.90 | NA | 0.24 |
| Lee2020_Healthy_PBMC | cosine_knn | 1 | 1000 | 26.70 | NA | 0.20 |
| Lee2020_Healthy_PBMC | cosine_knn | 3 | 200 | 10.04 | NA | 0.39 |
| Lee2020_Healthy_PBMC | cosine_knn | 3 | 500 | 10.44 | NA | 0.29 |
| Lee2020_Healthy_PBMC | cosine_knn | 3 | 1000 | 11.41 | NA | 0.24 |
| Lee2020_Healthy_PBMC | euclidean_knn | 1 | 200 | 22.85 | NA | 13.74 |
| Lee2020_Healthy_PBMC | euclidean_knn | 1 | 500 | 25.93 | NA | 11.47 |
| Lee2020_Healthy_PBMC | euclidean_knn | 1 | 1000 | 27.32 | NA | 10.44 |
| Lee2020_Healthy_PBMC | euclidean_knn | 3 | 200 | 11.23 | NA | 14.79 |
| Lee2020_Healthy_PBMC | euclidean_knn | 3 | 500 | 12.37 | NA | 12.66 |
| Lee2020_Healthy_PBMC | euclidean_knn | 3 | 1000 | 13.46 | NA | 11.36 |
| Lee2020_Mild_PBMC | cosine_knn | 1 | 200 | 17.86 | NA | 0.37 |
| Lee2020_Mild_PBMC | cosine_knn | 1 | 500 | 23.75 | NA | 0.24 |
| Lee2020_Mild_PBMC | cosine_knn | 1 | 1000 | 26.08 | NA | 0.19 |
| Lee2020_Mild_PBMC | cosine_knn | 3 | 200 | 9.36 | NA | 0.40 |
| Lee2020_Mild_PBMC | cosine_knn | 3 | 500 | 11.09 | NA | 0.27 |
| Lee2020_Mild_PBMC | cosine_knn | 3 | 1000 | 11.85 | NA | 0.22 |
| Lee2020_Mild_PBMC | euclidean_knn | 1 | 200 | 15.82 | NA | 15.85 |
| Lee2020_Mild_PBMC | euclidean_knn | 1 | 500 | 17.59 | NA | 13.12 |
| Lee2020_Mild_PBMC | euclidean_knn | 1 | 1000 | 18.49 | NA | 11.63 |
| Lee2020_Mild_PBMC | euclidean_knn | 3 | 200 | 10.79 | NA | 16.59 |
| Lee2020_Mild_PBMC | euclidean_knn | 3 | 500 | 11.03 | NA | 13.85 |
| Lee2020_Mild_PBMC | euclidean_knn | 3 | 1000 | 11.13 | NA | 12.24 |

## 2. Two-Arm Causal Dissection at D = 1 (Suite 1)

| cohort | arm | n_ref | n_cal | fpr_known_to_novel_pct | q90 |
| --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | ArmA_Geometry | 100 | 300 | 22.67 | 20.53 |
| Baron_Pancreas | ArmA_Geometry | 300 | 300 | 36.02 | 15.75 |
| Baron_Pancreas | ArmA_Geometry | 600 | 300 | 40.74 | 14.30 |
| Baron_Pancreas | ArmB_Calibration | 500 | 50 | 39.17 | 14.80 |
| Baron_Pancreas | ArmB_Calibration | 500 | 200 | 40.26 | 14.64 |
| Baron_Pancreas | ArmB_Calibration | 500 | 400 | 39.44 | 14.63 |
| HCA_Heart | ArmA_Geometry | 100 | 150 | 24.56 | 16.34 |
| HCA_Heart | ArmA_Geometry | 200 | 150 | 31.92 | 13.94 |
| HCA_Heart | ArmA_Geometry | 320 | 150 | 37.59 | 12.67 |
| HCA_Heart | ArmB_Calibration | 250 | 50 | 33.24 | 13.48 |
| HCA_Heart | ArmB_Calibration | 250 | 125 | 33.34 | 13.41 |
| HCA_Heart | ArmB_Calibration | 250 | 200 | 34.73 | 13.29 |
| Kang_PBMC | ArmA_Geometry | 100 | 150 | 7.52 | 15.37 |
| Kang_PBMC | ArmA_Geometry | 200 | 150 | 6.85 | 14.22 |
| Kang_PBMC | ArmA_Geometry | 350 | 150 | 6.81 | 13.25 |
| Kang_PBMC | ArmB_Calibration | 250 | 50 | 6.95 | 14.17 |
| Kang_PBMC | ArmB_Calibration | 250 | 125 | 6.55 | 13.98 |
| Kang_PBMC | ArmB_Calibration | 250 | 200 | 6.89 | 13.75 |
| Lee2020_Healthy_PBMC | ArmA_Geometry | 100 | 300 | 18.56 | 17.10 |
| Lee2020_Healthy_PBMC | ArmA_Geometry | 300 | 300 | 24.94 | 12.48 |
| Lee2020_Healthy_PBMC | ArmA_Geometry | 600 | 300 | 25.34 | 11.31 |
| Lee2020_Healthy_PBMC | ArmB_Calibration | 500 | 50 | 21.70 | 12.62 |
| Lee2020_Healthy_PBMC | ArmB_Calibration | 500 | 200 | 26.07 | 11.51 |
| Lee2020_Healthy_PBMC | ArmB_Calibration | 500 | 400 | 26.56 | 11.57 |
| Lee2020_Mild_PBMC | ArmA_Geometry | 100 | 300 | 14.66 | 18.46 |
| Lee2020_Mild_PBMC | ArmA_Geometry | 300 | 300 | 17.18 | 14.40 |
| Lee2020_Mild_PBMC | ArmA_Geometry | 600 | 300 | 16.90 | 12.92 |
| Lee2020_Mild_PBMC | ArmB_Calibration | 500 | 50 | 17.67 | 13.85 |
| Lee2020_Mild_PBMC | ArmB_Calibration | 500 | 200 | 16.86 | 13.60 |
| Lee2020_Mild_PBMC | ArmB_Calibration | 500 | 400 | 16.38 | 13.33 |

## 3. Real-Atlas Monopoly Summary & Selective Transfer (Suite 2)

| cohort | n_cells | n_donors | pct_unsupported_pca | pct_unsupported_symphony | all_acc_pct | sup_acc_pct | unsup_acc_pct | all_macro_f1_pct | sup_macro_f1_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | 8569 | 4 | 65.22 | 26.86 | 95.89 | 95.20 | 96.26 | 90.29 | 84.81 |
| HCA_Heart_Full | 18641 | 14 | 17.76 | 10.41 | 96.77 | 96.56 | 97.73 | 92.40 | 92.17 |
| HCA_Heart_Nuclei | 13733 | 14 | 9.76 | 0.03 | 97.76 | 97.59 | 99.33 | 94.20 | 94.22 |
| Lee2020_Healthy_PBMC | 18327 | 4 | 66.97 | 20.59 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Lee2020_Mild_PBMC | 17527 | 4 | 56.64 | 21.78 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Kang_PBMC | 8007 | 8 | 1.01 | 0.00 | 84.68 | 84.70 | 82.72 | 80.06 | 80.07 |

## 4. Donor-Count Margin Boundary (Suite 2)

| cohort | D_ref | mean_d_eff | pct_pass_deff2 | pct_pass_deff1p5 |
| --- | --- | --- | --- | --- |
| HCA_Heart_Nuclei | 1 | 1.00 | 0.00 | 0.00 |
| HCA_Heart_Nuclei | 2 | 1.58 | 0.00 | 60.00 |
| HCA_Heart_Nuclei | 3 | 2.18 | 61.71 | 87.38 |
| HCA_Heart_Nuclei | 4 | 2.72 | 84.03 | 97.71 |
| HCA_Heart_Nuclei | 6 | 3.81 | 99.13 | 99.99 |
| HCA_Heart_Nuclei | 10 | 5.82 | 100.00 | 100.00 |
| Kang_PBMC | 1 | 1.00 | 0.00 | 0.00 |
| Kang_PBMC | 2 | 1.87 | 0.00 | 95.23 |
| Kang_PBMC | 3 | 2.69 | 97.05 | 99.96 |
| Kang_PBMC | 4 | 3.49 | 99.86 | 100.00 |
| Kang_PBMC | 6 | 5.01 | 100.00 | 100.00 |

## 5. Nested & Inner-Joint Integration Trade-Off + Recall@FPR10 (Suite 3, k = 15)

| cohort | novel_ct | embedding | k | auroc_pct | recall_at_fpr10_pct | cell_fpr_pct | lodo_fpr_pct | cell_novel_rec_pct | lodo_novel_rec_pct | pct_below_deff2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | ductal | Harmony_Joint | 15 | 63.83 | 25.52 | 7.15 | 6.13 | 19.57 | 18.08 | 34.08 |
| Baron_Pancreas | ductal | Symphony_LODO | 15 | 81.66 | 58.22 | 8.81 | 6.02 | 54.09 | 44.28 | 32.55 |
| Baron_Pancreas | ductal | Unintegrated_PCA | 15 | 93.41 | 86.97 | 21.66 | 5.15 | 90.38 | 74.40 | 64.18 |
| HCA_Heart_Nuclei | Atrial_Cardiomyocyte | Harmony_Joint | 15 | 71.38 | 33.59 | 6.35 | 10.02 | 23.22 | 31.72 | 0.03 |
| HCA_Heart_Nuclei | Atrial_Cardiomyocyte | Symphony_LODO | 15 | 72.27 | 35.85 | 6.83 | 10.25 | 24.72 | 33.46 | 0.02 |
| HCA_Heart_Nuclei | Atrial_Cardiomyocyte | Unintegrated_PCA | 15 | 79.19 | 39.66 | 10.52 | 9.88 | 31.37 | 29.04 | 10.44 |
| HCA_Heart_Nuclei | Myeloid | Unintegrated_PCA | 15 | 83.36 | 40.19 | 10.55 | 9.98 | 33.08 | 30.53 | 10.69 |
| Kang_PBMC | B | Harmony_Joint | 15 | 82.92 | 41.82 | 4.38 | 9.27 | 13.39 | 35.66 | 0.00 |
| Kang_PBMC | B | Symphony_LODO | 15 | 83.20 | 44.50 | 4.54 | 9.20 | 13.89 | 38.70 | 0.00 |
| Kang_PBMC | B | Unintegrated_PCA | 15 | 85.83 | 48.54 | 4.37 | 9.06 | 24.15 | 44.77 | 0.95 |
| Kang_PBMC | CD14+Mono | Unintegrated_PCA | 15 | 42.82 | 3.30 | 4.57 | 8.60 | 0.90 | 2.59 | 1.46 |
| Kang_PBMC | NK | Unintegrated_PCA | 15 | 85.81 | 45.79 | 4.95 | 9.14 | 17.28 | 40.92 | 1.25 |

## 6. Nested LODO & Symmetric 4-Quadrant Audit at alpha = 10% (Suite 4)

| cohort | cell_fpr_pct | lodo_fpr_pct | two_axis_fpr_all_pct | two_axis_fpr_sup_pct | cell_nov_rec_pct | lodo_nov_rec_pct | two_axis_nov_rec_all_pct | two_axis_nov_rec_sup_pct | q3_unsupported_known_pct | q4_unsupported_anom_known_pct | q4_unsupported_anom_nov_pct | auroc_pct | unsupported_known_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | 21.66 | 5.15 | 2.85 | 8.43 | 90.38 | 74.40 | 41.49 | 95.41 | 63.21 | 2.30 | 32.91 | 93.41 | 65.51 |
| HCA_Heart_Nuclei | 10.52 | 9.88 | 9.81 | 10.65 | 31.37 | 29.04 | 28.31 | 30.27 | 10.74 | 0.06 | 0.73 | 79.19 | 10.81 |
| Kang_PBMC | 4.37 | 9.06 | 9.02 | 9.14 | 24.15 | 44.77 | 44.77 | 44.77 | 1.00 | 0.04 | 0.00 | 85.83 | 1.04 |
| Lee2020_Healthy_PBMC | 14.84 | 8.86 | 5.70 | 15.39 | NA | NA | NA | NA | 63.32 | 3.17 | NA | NA | 66.48 |
| Lee2020_Mild_PBMC | 12.72 | 8.15 | 6.66 | 14.49 | NA | NA | NA | NA | 55.25 | 1.49 | NA | NA | 56.74 |

## 7. Conformal & Detector Ablation (Suite 4)

| cohort | method | alpha_pct | fpr_mean | fpr_med | rec_mean | rec_med | auc_mean | auc_med |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | Cell_LOO | 10 | 21.66 | 20.65 | 90.38 | 92.77 | 93.41 | 94.24 |
| Baron_Pancreas | Mahalanobis_Nested_LODO | 10 | 9.41 | 8.45 | 72.57 | 91.46 | 95.40 | 95.46 |
| Baron_Pancreas | Mondrian_Nested_LODO | 10 | 7.30 | 6.78 | 57.74 | 54.13 | 93.41 | 94.24 |
| Baron_Pancreas | Nested_LODO | 10 | 5.15 | 5.13 | 74.40 | 72.45 | 93.41 | 94.24 |
| Baron_Pancreas | Split_Donor_50_50_a10 | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 93.41 | 94.24 |
| HCA_Heart_Nuclei | Cell_LOO | 10 | 10.52 | 8.48 | 31.37 | 30.42 | 79.19 | 81.97 |
| HCA_Heart_Nuclei | Mahalanobis_Nested_LODO | 10 | 10.33 | 8.74 | 28.94 | 29.67 | 75.34 | 79.70 |
| HCA_Heart_Nuclei | Mondrian_Nested_LODO | 10 | 9.61 | 8.62 | 51.56 | 56.38 | 79.19 | 81.97 |
| HCA_Heart_Nuclei | Nested_LODO | 10 | 9.88 | 7.68 | 29.04 | 28.48 | 79.19 | 81.97 |
| HCA_Heart_Nuclei | Split_Donor_30_70_Dcal9_a10 | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 79.19 | 81.97 |
| HCA_Heart_Nuclei | Split_Donor_30_70_Dcal9_a20 | 20 | 11.61 | 11.39 | 15.88 | 13.50 | 79.19 | 81.97 |
| HCA_Heart_Nuclei | Split_Donor_50_50_a10 | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 79.19 | 81.97 |
| HCA_Heart_Nuclei | Split_Donor_50_50_a20 | 20 | 7.33 | 5.75 | 14.30 | 9.66 | 79.19 | 81.97 |
| Kang_PBMC | Cell_LOO | 10 | 4.37 | 4.68 | 24.15 | 24.02 | 85.83 | 86.31 |
| Kang_PBMC | Mahalanobis_Nested_LODO | 10 | 11.03 | 10.72 | 51.17 | 53.74 | 84.46 | 85.45 |
| Kang_PBMC | Mondrian_Nested_LODO | 10 | 9.59 | 9.29 | 34.11 | 34.44 | 85.83 | 86.31 |
| Kang_PBMC | Nested_LODO | 10 | 9.06 | 10.08 | 44.77 | 43.52 | 85.83 | 86.31 |
| Kang_PBMC | Split_Donor_50_50_a10 | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 85.83 | 86.31 |

## 8. De-confounding & Disease-Shift Checks (Suite 4)

| check_name | stratum | donor | n_ref_donors | n_cells | cell_flag_pct | lodo_flag_pct | q2_supported_flag_pct | lodo_nov_rec_pct | auroc_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lee2020_Healthy_to_Severe | Severe_COVID19_Query | SW103 | 4 | 4699 | 56.03 | 42.84 | 31.35 | NA | NA |
| Lee2020_Healthy_to_Severe | Severe_COVID19_Query | SW117 | 4 | 1550 | 76.00 | 70.45 | 54.32 | NA | NA |
| Lee2020_Healthy_to_Severe | Severe_COVID19_Query | SW118 | 4 | 2063 | 58.36 | 48.57 | 34.80 | NA | NA |
| Lee2020_Healthy_to_Severe | Severe_COVID19_Query | SW119 | 4 | 1370 | 91.24 | 79.93 | 55.62 | NA | NA |
| HCA_Chemistry_Stratified | HCA_V2_Sanger_7D | D1 | 6 | 578 | 2.46 | 2.46 | 2.29 | 10.00 | 74.26 |
| HCA_Chemistry_Stratified | HCA_V2_Sanger_7D | D2 | 6 | 1714 | 2.66 | 3.41 | 3.35 | 0.00 | 58.64 |
| HCA_Chemistry_Stratified | HCA_V2_Sanger_7D | D3 | 6 | 831 | 15.91 | 17.76 | 17.05 | 22.83 | 66.72 |
| HCA_Chemistry_Stratified | HCA_V2_Sanger_7D | D4 | 6 | 1090 | 3.21 | 3.21 | 3.11 | 2.17 | 63.40 |
| HCA_Chemistry_Stratified | HCA_V2_Sanger_7D | D5 | 6 | 927 | 1.59 | 1.59 | 1.34 | 9.17 | 90.05 |
| HCA_Chemistry_Stratified | HCA_V2_Sanger_7D | D6 | 6 | 572 | 23.63 | 27.64 | 27.22 | 31.63 | 63.31 |
| HCA_Chemistry_Stratified | HCA_V2_Sanger_7D | D7 | 6 | 725 | 6.54 | 6.54 | 5.87 | 13.18 | 81.02 |
| HCA_Chemistry_Stratified | HCA_V3_Harvard_6D | H2 | 5 | 837 | 6.05 | 9.81 | 9.81 | 63.64 | 84.76 |
| HCA_Chemistry_Stratified | HCA_V3_Harvard_6D | H3 | 5 | 1180 | 5.73 | 11.10 | 11.01 | 49.21 | 80.25 |
| HCA_Chemistry_Stratified | HCA_V3_Harvard_6D | H4 | 5 | 1046 | 3.53 | 5.68 | 5.68 | 44.00 | 84.82 |
| HCA_Chemistry_Stratified | HCA_V3_Harvard_6D | H5 | 5 | 1514 | 2.76 | 5.04 | 5.04 | 11.11 | 73.84 |
| HCA_Chemistry_Stratified | HCA_V3_Harvard_6D | H6 | 5 | 1027 | 9.34 | 15.71 | 15.50 | 43.40 | 74.60 |
| HCA_Chemistry_Stratified | HCA_V3_Harvard_6D | H7 | 5 | 1192 | 4.34 | 7.81 | 7.81 | 22.58 | 69.27 |

## 9. TRUE Nested Refit-PCA Multi-Donor Scaling Stability (Suite 4)

| cohort | D_ref | N_ref | cell_fpr_pct | lodo_fpr_pct | cell_q | lodo_q | lodo_nov_rec_pct | split_cell_fpr_pct | split_cell_q | split_cell_nov_rec_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | 3 | 300 | 0.09 | 4.78 | 26.87 | 21.40 | 19.26 | 13.53 | 19.20 | 65.35 |
| Baron_Pancreas | 3 | 900 | 3.06 | 4.46 | 18.26 | 17.48 | 60.19 | 14.68 | 15.40 | 86.73 |
| Baron_Pancreas | 3 | 2100 | 9.75 | 4.76 | 14.63 | 15.81 | 73.76 | 21.23 | 13.46 | 89.58 |
| HCA_Heart_Nuclei | 10 | 500 | 0.03 | 6.31 | 20.21 | 15.68 | 0.09 | 10.36 | 16.23 | 0.09 |
| HCA_Heart_Nuclei | 10 | 1500 | 1.68 | 8.73 | 13.95 | 12.11 | 2.79 | 10.47 | 12.38 | 2.09 |
| HCA_Heart_Nuclei | 10 | 4000 | 6.08 | 9.55 | 10.98 | 10.47 | 15.85 | 13.11 | 10.30 | 19.98 |
| Kang_PBMC | 6 | 300 | 0.04 | 7.99 | 28.61 | 13.40 | 12.76 | 7.45 | 13.74 | 14.27 |
| Kang_PBMC | 6 | 900 | 0.73 | 7.68 | 18.19 | 11.76 | 21.24 | 7.22 | 12.19 | 18.88 |
| Kang_PBMC | 6 | 2400 | 2.25 | 7.06 | 13.38 | 10.38 | 24.88 | 8.43 | 10.34 | 34.18 |
| Lee2020_Healthy_PBMC | 3 | 600 | 2.46 | 8.42 | 17.26 | 13.36 | NA | 10.94 | 12.67 | NA |
| Lee2020_Healthy_PBMC | 3 | 1800 | 7.49 | 9.07 | 12.52 | 12.01 | NA | 13.03 | 10.82 | NA |
| Lee2020_Healthy_PBMC | 3 | 4800 | 11.15 | 8.80 | 10.19 | 10.95 | NA | 15.34 | 9.64 | NA |
| Lee2020_Mild_PBMC | 3 | 600 | 5.58 | 7.86 | 16.36 | 13.51 | NA | 9.50 | 13.24 | NA |
| Lee2020_Mild_PBMC | 3 | 1800 | 7.56 | 8.76 | 12.25 | 11.61 | NA | 9.98 | 11.49 | NA |
| Lee2020_Mild_PBMC | 3 | 4800 | 9.65 | 8.78 | 10.57 | 10.84 | NA | 12.23 | 10.17 | NA |

## 10. Real 10k-100k Atlas Scalability Benchmark (Suite 4)

| n_ref | n_query | n_donors | single_pca_sec | deff_cpu_ms | deff_gpu_ms | nested_kfold10_sec | rss_mb | n_folds_used |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10000.00 | 2000.00 | 20.00 | 0.38 | 41.30 | 13.90 | 2.74 | 965.70 | 10.00 |
| 25000.00 | 2000.00 | 20.00 | 0.65 | 65.40 | 21.70 | 7.21 | 1024.90 | 10.00 |
| 50000.00 | 2000.00 | 20.00 | 1.21 | 102.10 | 43.60 | 14.43 | 1114.90 | 10.00 |
| 100000.00 | 2000.00 | 20.00 | 2.49 | 207.00 | 76.80 | 30.41 | 1292.90 | 10.00 |

## 11. Nonlinear scVI / scArches Validation & Official symphonypy Parity (Suite 5)

| protocol | auroc_pct | auroc_cos_pct | auroc_zstd_pct | cell_fpr_pct | frozen_lodo_fpr_pct | nested_lodo_fpr_pct | nested_lodo_cos_fpr_pct | nested_lodo_zstd_fpr_pct | cell_nov_rec_pct | frozen_lodo_nov_rec_pct | nested_lodo_nov_rec_pct | nested_lodo_cos_nov_rec_pct | nested_lodo_zstd_nov_rec_pct | pct_below_deff2 | acinar_pct_below_deff2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scArches_DonorAware | 94.31 | 91.55 | 93.98 | 17.53 | 1.44 | 17.65 | 23.79 | 17.02 | 91.32 | 30.48 | 91.59 | 89.69 | 91.06 | 53.11 | 99.97 |
| scVI_Unintegrated | 93.36 | 89.63 | 93.66 | 22.21 | 0.08 | 11.39 | 19.82 | 12.60 | 94.09 | 2.60 | 81.67 | 89.74 | 86.01 | 65.52 | 99.97 |

| cohort | auroc_donorsupport_pct | auroc_symphonypy_pct | cell_fpr_donorsupport_pct | cell_fpr_symphonypy_pct | mean_deff_donorsupport | mean_deff_symphonypy | knn_score_pearson_r |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | 81.66 | 80.40 | 8.81 | 8.92 | 2.18 | 2.16 | 0.98 |
| Kang_PBMC | 83.19 | 83.30 | 4.53 | 4.45 | 4.98 | 4.99 | 1.00 |

## 12. Median Single-Fold Runtime Overhead (ms, Suite 4)

| cohort | n_ref | n_query | deff_audit_ms | cell_cal_ms | lodo_two_axis_ms |
| --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | 5872.00 | 1830.50 | 305.98 | 485.34 | 3772.57 |
| HCA_Heart_Nuclei | 11824.00 | 977.00 | 525.72 | 1109.35 | 48323.42 |
| Kang_PBMC | 6262.50 | 1029.50 | 231.09 | 793.20 | 7277.74 |
| Lee2020_Healthy_PBMC | 13695.50 | 4631.50 | 292.28 | 572.60 | 4504.07 |
| Lee2020_Mild_PBMC | 13061.00 | 4466.00 | 224.83 | 533.39 | 4160.88 |

## 13. Official harmonypy donor-iLISI Parity & Two-Tier Severe Concentration (Suite 6)

| cohort | pct_deff_lt2 | pct_deff_lt1p5 | pct_top_ge80 | pct_lisi30_lt2 | spearman_rho_p30 | binary_agree_p30_pct | deff_kernel_ms | lisi30_kernel_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | 65.22 | 41.01 | 41.14 | 73.84 | 0.89 | 83.92 | 4.38 | 507.03 |
| HCA_Heart_Full | 17.76 | 8.87 | 9.30 | 25.01 | 0.85 | 89.67 | 5.43 | 592.00 |
| HCA_Heart_Nuclei | 9.76 | 3.50 | 3.84 | 18.32 | 0.85 | 90.36 | 4.19 | 401.26 |
| Lee2020_Healthy_PBMC | 66.97 | 31.21 | 30.91 | 74.56 | 0.89 | 85.78 | 13.43 | 1100.53 |
| Lee2020_Mild_PBMC | 56.64 | 31.74 | 31.70 | 66.89 | 0.91 | 83.63 | 12.96 | 1113.15 |
| Kang_PBMC | 1.01 | 0.12 | 0.17 | 3.71 | 0.66 | 96.78 | 3.06 | 352.92 |

## 14. Controlled Manifold-Shift Simulation (Theorem 1, Suite 6)

| shift_ratio | 100 | 250 | 500 | 1000 | 2500 | 5000 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 9.41 | 10.07 | 9.59 | 10.00 | 9.77 | 10.00 |
| 2.00 | 9.96 | 11.14 | 11.55 | 13.83 | 20.04 | 33.98 |
| 4.00 | 11.59 | 15.56 | 20.02 | 35.91 | 90.19 | 99.98 |
| 8.00 | 21.09 | 49.51 | 96.05 | 100.00 | 100.00 | 100.00 |
| 12.00 | 52.92 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

## 15. Five-Way LODO Gain Decomposition (Suite 6)

| cohort | method | fpr_pct | novel_rec_pct |
| --- | --- | --- | --- |
| Baron_Pancreas | CellWeighted_Nested_LODO | 4.11 | 68.04 |
| Baron_Pancreas | Cell_LOO | 21.66 | 90.38 |
| Baron_Pancreas | EqualDonor_Nested_LODO | 5.15 | 74.40 |
| Baron_Pancreas | Frozen_PCA_LODO | 0.53 | 15.10 |
| Baron_Pancreas | Split_Cell_Conformal | 28.80 | 91.84 |
| HCA_Heart_Nuclei | CellWeighted_Nested_LODO | 11.38 | 34.08 |
| HCA_Heart_Nuclei | Cell_LOO | 10.52 | 31.37 |
| HCA_Heart_Nuclei | EqualDonor_Nested_LODO | 9.88 | 29.04 |
| HCA_Heart_Nuclei | Frozen_PCA_LODO | 4.30 | 9.17 |
| HCA_Heart_Nuclei | Split_Cell_Conformal | 14.00 | 40.60 |
| Kang_PBMC | CellWeighted_Nested_LODO | 8.66 | 42.70 |
| Kang_PBMC | Cell_LOO | 4.37 | 24.15 |
| Kang_PBMC | EqualDonor_Nested_LODO | 9.06 | 44.77 |
| Kang_PBMC | Frozen_PCA_LODO | 4.01 | 21.93 |
| Kang_PBMC | Split_Cell_Conformal | 9.65 | 43.48 |
| Lee2020_Healthy_PBMC | CellWeighted_Nested_LODO | 8.78 | NA |
| Lee2020_Healthy_PBMC | Cell_LOO | 14.84 | NA |
| Lee2020_Healthy_PBMC | EqualDonor_Nested_LODO | 8.86 | NA |
| Lee2020_Healthy_PBMC | Frozen_PCA_LODO | 3.09 | NA |
| Lee2020_Healthy_PBMC | Split_Cell_Conformal | 17.08 | NA |
| Lee2020_Mild_PBMC | CellWeighted_Nested_LODO | 8.42 | NA |
| Lee2020_Mild_PBMC | Cell_LOO | 12.72 | NA |
| Lee2020_Mild_PBMC | EqualDonor_Nested_LODO | 8.15 | NA |
| Lee2020_Mild_PBMC | Frozen_PCA_LODO | 3.69 | NA |
| Lee2020_Mild_PBMC | Split_Cell_Conformal | 14.02 | NA |

## 16. Threshold tau_D Sensitivity (Suite 6)

| cohort | tau_d | unsupported_known_pct | sup_fpr_pct | q2_rec_all_pct | q2_q4_rec_pct |
| --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | 1.50 | 38.82 | 6.79 | 65.84 | 74.40 |
| Baron_Pancreas | 1.80 | 52.94 | 7.46 | 53.13 | 74.40 |
| Baron_Pancreas | 2.00 | 65.51 | 8.43 | 41.49 | 74.40 |
| Baron_Pancreas | 2.50 | 88.55 | 9.79 | 9.56 | 74.40 |
| HCA_Heart_Nuclei | 1.50 | 3.75 | 10.12 | 28.69 | 29.04 |
| HCA_Heart_Nuclei | 1.80 | 7.62 | 10.39 | 28.55 | 29.04 |
| HCA_Heart_Nuclei | 2.00 | 10.81 | 10.65 | 28.31 | 29.04 |
| HCA_Heart_Nuclei | 2.50 | 19.76 | 11.58 | 25.99 | 29.04 |
| Kang_PBMC | 1.50 | 0.10 | 9.08 | 44.77 | 44.77 |
| Kang_PBMC | 1.80 | 0.52 | 9.11 | 44.77 | 44.77 |
| Kang_PBMC | 2.00 | 1.04 | 9.14 | 44.77 | 44.77 |
| Kang_PBMC | 2.50 | 3.75 | 9.30 | 44.77 | 44.77 |
| Lee2020_Healthy_PBMC | 1.50 | 30.97 | 10.87 | NA | NA |
| Lee2020_Healthy_PBMC | 1.80 | 48.47 | 11.98 | NA | NA |
| Lee2020_Healthy_PBMC | 2.00 | 66.48 | 15.39 | NA | NA |
| Lee2020_Healthy_PBMC | 2.50 | 86.27 | 20.63 | NA | NA |
| Lee2020_Mild_PBMC | 1.50 | 31.84 | 10.83 | NA | NA |
| Lee2020_Mild_PBMC | 1.80 | 45.22 | 12.43 | NA | NA |
| Lee2020_Mild_PBMC | 2.00 | 56.74 | 14.49 | NA | NA |
| Lee2020_Mild_PBMC | 2.50 | 80.58 | 19.80 | NA | NA |

## 17. Per-Donor 34-Donor FPR Dispersion Summary (Suite 6)

| stratum | metric | n_donors | mean_pct | median_pct | q25_pct | q75_pct | iqr_pct | min_pct | max_pct | n_gt10 | pct_gt10 | n_gt15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baron_Pancreas | Cell_LOO | 4 | 21.66 | 20.65 | 19.23 | 23.08 | 3.85 | 15.84 | 29.51 | 4 | 100.00 | 4 |
| Baron_Pancreas | Nested_LODO | 4 | 5.15 | 5.13 | 2.85 | 7.43 | 4.59 | 1.71 | 8.64 | 0 | 0.00 | 0 |
| Baron_Pancreas | Sup_FPR | 4 | 8.43 | 9.67 | 5.42 | 12.68 | 7.25 | 1.34 | 13.02 | 2 | 50.00 | 0 |
| HCA_Heart_Nuclei | Cell_LOO | 14 | 10.52 | 8.48 | 3.97 | 14.68 | 10.72 | 1.67 | 30.82 | 7 | 50.00 | 4 |
| HCA_Heart_Nuclei | Nested_LODO | 14 | 9.88 | 7.68 | 3.51 | 12.75 | 9.24 | 1.22 | 32.65 | 6 | 42.86 | 2 |
| HCA_Heart_Nuclei | Sup_FPR | 14 | 10.65 | 9.15 | 3.95 | 13.60 | 9.66 | 1.47 | 33.90 | 6 | 42.86 | 3 |
| Lee2020_Healthy_PBMC | Cell_LOO | 4 | 14.84 | 11.74 | 8.19 | 18.39 | 10.20 | 7.07 | 28.81 | 2 | 50.00 | 1 |
| Lee2020_Healthy_PBMC | Nested_LODO | 4 | 8.86 | 5.24 | 3.23 | 10.88 | 7.65 | 2.44 | 22.53 | 1 | 25.00 | 1 |
| Lee2020_Healthy_PBMC | Sup_FPR | 4 | 15.39 | 8.29 | 7.78 | 15.91 | 8.13 | 7.22 | 37.75 | 1 | 25.00 | 1 |
| Lee2020_Mild_PBMC | Cell_LOO | 4 | 12.72 | 11.48 | 8.56 | 15.65 | 7.08 | 6.45 | 21.48 | 2 | 50.00 | 1 |
| Lee2020_Mild_PBMC | Nested_LODO | 4 | 8.15 | 6.85 | 4.45 | 10.55 | 6.10 | 4.27 | 14.63 | 1 | 25.00 | 0 |
| Lee2020_Mild_PBMC | Sup_FPR | 4 | 14.49 | 14.10 | 10.02 | 18.57 | 8.56 | 9.03 | 20.71 | 3 | 75.00 | 2 |
| Kang_PBMC | Cell_LOO | 8 | 4.37 | 4.68 | 3.12 | 5.32 | 2.20 | 2.58 | 6.01 | 0 | 0.00 | 0 |
| Kang_PBMC | Nested_LODO | 8 | 9.06 | 10.08 | 6.73 | 11.29 | 4.57 | 4.65 | 12.08 | 4 | 50.00 | 0 |
| Kang_PBMC | Sup_FPR | 8 | 9.14 | 10.11 | 6.76 | 11.35 | 4.59 | 4.65 | 12.31 | 4 | 50.00 | 0 |
| Pooled_26_Separate | Cell_LOO | 26 | 13.24 | 12.26 | 6.89 | 19.23 | 12.34 | 1.67 | 30.82 | 15 | 57.69 | 10 |
| Pooled_26_Separate | Nested_LODO | 26 | 8.73 | 6.60 | 3.29 | 11.43 | 8.14 | 1.22 | 32.65 | 8 | 30.77 | 3 |
| Pooled_26_Separate | Sup_FPR | 26 | 11.63 | 9.30 | 6.49 | 13.85 | 7.36 | 1.34 | 37.75 | 12 | 46.15 | 6 |
| Pooled_34_All | Cell_LOO | 34 | 11.15 | 7.81 | 5.01 | 15.39 | 10.37 | 1.67 | 30.82 | 15 | 44.12 | 10 |
| Pooled_34_All | Nested_LODO | 34 | 8.81 | 7.01 | 4.33 | 11.29 | 6.96 | 1.22 | 32.65 | 12 | 35.29 | 3 |
| Pooled_34_All | Sup_FPR | 34 | 11.04 | 9.30 | 6.49 | 12.50 | 6.01 | 1.34 | 37.75 | 16 | 47.06 | 6 |

## 18. Severe COVID-19 Patient-Aggregated Biological & QC Verification (Suite 6)

| cohort | stratum | group | n_cells | isg_mean | infl_mean | n_counts_med | n_genes_med | mt_frac_pct_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lee2020_Healthy_Ref | All_PBMC | Healthy_Reference | 4581.75 | 0.21 | 0.61 | 5709.62 | 1831.12 | 8.16 |
| Lee2020_Healthy_Ref | B_cell | Healthy_Reference | 534.75 | 0.10 | 0.06 | 6043.88 | 1740.50 | 8.59 |
| Lee2020_Healthy_Ref | Myeloid | Healthy_Reference | 1461.75 | 0.39 | 1.77 | 9151.62 | 2621.62 | 7.38 |
| Lee2020_Healthy_Ref | NK_cell | Healthy_Reference | 952.00 | 0.15 | 0.06 | 4583.00 | 1722.00 | 8.58 |
| Lee2020_Healthy_Ref | T_cell | Healthy_Reference | 1360.25 | 0.11 | 0.05 | 5923.62 | 1774.75 | 8.26 |
| Lee2020_Severe_COVID19 | All_PBMC | Flagged_Q2_Q4 | 1300.50 | 0.49 | 1.75 | 2619.00 | 997.38 | 6.97 |
| Lee2020_Severe_COVID19 | All_PBMC | Q1_Supported_Known | 821.00 | 0.24 | 0.64 | 5278.75 | 1555.25 | 6.44 |
| Lee2020_Severe_COVID19 | All_PBMC | Q2_Supported_Novel | 948.75 | 0.47 | 1.62 | 2204.00 | 864.00 | 6.86 |
| Lee2020_Severe_COVID19 | All_PBMC | Q3_Unsupported_Known | 299.00 | 0.30 | 0.82 | 5929.50 | 1867.00 | 6.42 |
| Lee2020_Severe_COVID19 | All_PBMC | Q4_Unsupported_Anom | 351.75 | 0.52 | 2.14 | 5058.75 | 1617.00 | 7.28 |
| Lee2020_Severe_COVID19 | All_PBMC | Unflagged_Q1_Q3 | 1120.00 | 0.26 | 0.69 | 5526.88 | 1727.38 | 6.39 |
| Lee2020_Severe_COVID19 | B_cell | Flagged_Q2_Q4 | 52.75 | 0.31 | 0.38 | 4405.88 | 1464.25 | 8.63 |
| Lee2020_Severe_COVID19 | B_cell | Unflagged_Q1_Q3 | 245.00 | 0.19 | 0.23 | 6285.12 | 1763.75 | 7.17 |
| Lee2020_Severe_COVID19 | Myeloid | Flagged_Q2_Q4 | 649.75 | 0.60 | 2.95 | 7219.50 | 2127.25 | 7.27 |
| Lee2020_Severe_COVID19 | Myeloid | Unflagged_Q1_Q3 | 272.50 | 0.48 | 2.73 | 6567.88 | 1921.75 | 7.38 |
| Lee2020_Severe_COVID19 | NK_cell | Flagged_Q2_Q4 | 40.75 | 0.37 | 0.42 | 3320.75 | 1445.75 | 8.68 |
| Lee2020_Severe_COVID19 | NK_cell | Unflagged_Q1_Q3 | 113.25 | 0.31 | 0.28 | 4581.88 | 1750.12 | 6.81 |
| Lee2020_Severe_COVID19 | T_cell | Flagged_Q2_Q4 | 44.75 | 0.39 | 0.30 | 6021.25 | 1947.62 | 7.02 |
| Lee2020_Severe_COVID19 | T_cell | Unflagged_Q1_Q3 | 313.75 | 0.26 | 0.26 | 6100.00 | 1863.38 | 5.68 |
