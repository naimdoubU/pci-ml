# Hasil Pipeline

Dokumen ini merangkum hasil eksperimen perbandingan 2 skenario fitur ASTM D6433
pada dataset `pci-ml-26.xlsx` dengan split identik (seed 39, 939 segmen latih / 27 ruas,
238 segmen uji / 7 ruas) dan protokol Repeated Stratified Group Cross-Validation yang
identik (5 fold x 10 repeat, seed 42, `tune_iter=20`).

Lokasi artefak
- Split (superset kanonik) `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/`
- Skenario 1 (baseline, 55 fitur) `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/`
- Skenario 2 (engineered, 59 fitur) `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/`

## Distribusi data latih/uji

![Distribusi jenis kerusakan train vs test](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/01_distribusi_jenis_kerusakan.png)

## Perbandingan Skenario 1 vs Skenario 2

Aturan pemilihan mengikuti pipeline. Rata-rata MAE CV per repeat terendah dipakai sebagai dasar, dengan 1-SE
rule (`best_mean + SE(best)`), tie-break `rmse_mean`, lalu jumlah repeat menang, lalu
`MODEL_ORDER` (rf, xgb, ann). Data uji tidak dipakai untuk memilih model.

### Skenario 1: Baseline (55 fitur raw density ASTM D6433 Pasal 9.1-9.2)

| Peringkat | Model | CV MAE mean ± SD | CV RMSE mean | CV R² mean | Menang | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | ANN | 5.2979 ± 0.3334 | 8.3213 | 0.8799 | 6/10 | 5.1524 | 6.4588 | 0.9315 |
| 2 | XGBoost | 5.4855 ± 0.2126 | 8.7301 | 0.8677 | 4/10 | 5.3157 | 8.0857 | 0.8926 |
| 3 | RF | 6.8496 ± 0.1126 | 10.6452 | 0.8039 | 0/10 | 5.3733 | 9.2640 | 0.8590 |

Pemenang (1-SE) adalah **ANN** (`SE=0.105446`, `band=5.403343`, tie-break tidak dipakai).
XGBoost berada di luar batas 1-SE (5.4855 > 5.4033).

#### Visualisasi Skenario 1 (Baseline)

**Random Forest**

| MAE per repeat | Prediksi OOF (repeat median) |
|---|---|
| ![MAE per repeat RF (baseline)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/rf/03a_mae_per_repeat_rf.png) | ![Prediksi OOF RF (baseline)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/rf/03b_prediksi_oof_rf.png) |

**XGBoost**

| MAE per repeat | Prediksi OOF (repeat median) |
|---|---|
| ![MAE per repeat XGBoost (baseline)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/xgb/04a_mae_per_repeat_xgb.png) | ![Prediksi OOF XGBoost (baseline)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/xgb/04b_prediksi_oof_xgb.png) |

**ANN**

| MAE per repeat | Prediksi OOF (repeat median) |
|---|---|
| ![MAE per repeat ANN (baseline)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/ann/05a_mae_per_repeat_ann.png) | ![Prediksi OOF ANN (baseline)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/ann/05b_prediksi_oof_ann.png) |

#### SHAP model pemenang Skenario 1 (ANN)

![SHAP kontribusi jenis kerusakan ANN (baseline)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/shap/06_shap_distress_type_importance_ann.png)

### Skenario 2: Rekayasa Fitur Berbasis ASTM (59 fitur)

Fitur yang digunakan adalah 55 raw + `TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, `TOTAL_H` (Pasal 9.5.5.1).
Tanpa fitur DV/TDV/CDV.

| Peringkat | Model | CV MAE mean ± SD | CV RMSE mean | CV R² mean | Menang | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | XGBoost | 4.3572 ± 0.1797 | 7.3249 | 0.9071 | 10/10 | 2.8555 | 4.9084 | 0.9604 |
| 2 | ANN | 5.0839 ± 0.4109 | 8.6329 | 0.8708 | 0/10 | 3.1050 | 4.9972 | 0.9590 |
| 3 | RF | 5.9415 ± 0.1242 | 9.1197 | 0.8561 | 0/10 | 3.9522 | 6.2124 | 0.9366 |

Pemenang (1-SE) adalah **XGBoost** (`SE=0.056826`, `band=4.414019`, tie-break tidak dipakai).
ANN berada di luar batas 1-SE (5.0839 > 4.4140).

#### Visualisasi Skenario 2 (Engineered)

**Random Forest**

| MAE per repeat | Prediksi OOF (repeat median) |
|---|---|
| ![MAE per repeat RF (engineered)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/rf/03a_mae_per_repeat_rf.png) | ![Prediksi OOF RF (engineered)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/rf/03b_prediksi_oof_rf.png) |

**XGBoost**

| MAE per repeat | Prediksi OOF (repeat median) |
|---|---|
| ![MAE per repeat XGBoost (engineered)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/xgb/04a_mae_per_repeat_xgb.png) | ![Prediksi OOF XGBoost (engineered)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/xgb/04b_prediksi_oof_xgb.png) |

**ANN**

| MAE per repeat | Prediksi OOF (repeat median) |
|---|---|
| ![MAE per repeat ANN (engineered)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/ann/05a_mae_per_repeat_ann.png) | ![Prediksi OOF ANN (engineered)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/ann/05b_prediksi_oof_ann.png) |

#### SHAP model pemenang Skenario 2 (XGBoost)

![SHAP kontribusi jenis kerusakan XGBoost (engineered)](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/shap/06_shap_distress_type_importance_xgb.png)

## Kesimpulan perbandingan

- Skenario 2 (rekayasa fitur ASTM) mengungguli Skenario 1 pada semua model berdasarkan CV MAE mean.
  - RF: 6.8496 -> 5.9415 (membaik 0.9081 poin PCI)
  - XGBoost: 5.4855 -> 4.3572 (membaik 1.1283 poin PCI)
  - ANN: 5.2979 -> 5.0839 (membaik 0.2140 poin PCI)
- Pemenang berubah dari ANN (baseline) menjadi XGBoost (engineered).
- Model terbaik keseluruhan (skenario terpilih) adalah **XGBoost engineered (59 fitur)**,
  CV MAE 4.3572 ± 0.1797, Test MAE 2.8555, RMSE 4.9084, R² 0.9604.
- Fold CV identik antar skenario (hash `folds.csv` sama). Split identik (seed 39).

## Diagnostik segmen uji dengan error absolut > 5 (model terbaik XGBoost engineered)

Jumlah segmen dengan error absolut > 5 adalah **48 dari 238** segmen uji. Residual dihitung sebagai aktual dikurangi prediksi. Error absolut adalah nilai mutlak residual.

| ROAD_NAME | SEGMENT_ID | PCI aktual | Prediksi | Residual | Error absolut | Fitur utama (top densitas) | Tipe kerusakan aktif | N aktif | Train dengan set tipe sama |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Puri Gading | S006 | 0.00 | 33.22 | -33.22 | 33.22 | DEPRESSION_H 0.055, LT_CRACK_M 0.04, RAVELING_M 0.031, GATOR_M 0.028, PATCHING_M 0.019 | BLOCK_CRACK,DEPRESSION,GATOR_CRACK,LT_CRACK,PATCHING,POTHOLES,RAVELING,SWELL | 10 | 0 |
| Puri Gading | S012 | 9.91 | 26.77 | -16.86 | 16.86 | RAVELING_H 0.297, PATCHING_H 0.263, PATCHING_M 0.050, RAVELING_M 0.021 | LT_CRACK,PATCHING,POTHOLES,RAVELING | 6 | 0 |
| Argodadi | S025 | 58.10 | 72.36 | -14.26 | 14.26 | LT_CRACK_M 0.017, BUMPS_SAGS_H 0.012, GATOR_CRACK_M 0.008 | BUMPS_SAGS,GATOR_CRACK,LT_CRACK | 3 | 0 |
| Argodadi | S039 | 89.70 | 77.53 | 12.17 | 12.17 | POLISH_AGG 0.083, LT_CRACK_M 0.025, LANE_SHOULDER_M 0.017 | LANE_SHOULDER,LT_CRACK,POLISH_AGG | 3 | 0 |
| Kapten Haryadi | S018 | 29.13 | 41.22 | -12.09 | 12.09 | GATOR_L 0.216, PATCHING_L 0.196, GATOR_M 0.015, POTHOLES_H 0.003 | GATOR_CRACK,PATCHING,POTHOLES | 5 | 50 |
| Gerung Lembar | S004 | 7.45 | 19.40 | -11.95 | 11.95 | POTHOLES_H 0.058, LT_CRACK_L 0.010, POTHOLES_M 0.0004 | LT_CRACK,POTHOLES | 3 | 0 |
| Puri Gading | S009 | 22.24 | 33.67 | -11.43 | 11.43 | PATCHING_H 0.278, BLOCK_CRACK_M 0.032, BLOCK_CRACK_H 0.007 | BLOCK_CRACK,DEPRESSION,LT_CRACK,PATCHING,POTHOLES | 7 | 0 |
| Gerung Lembar | S024 | 9.07 | 20.38 | -11.31 | 11.31 | POTHOLES_H 0.050, LT_CRACK_L 0.005, GATOR_L 0.001 | GATOR_CRACK,LT_CRACK,POTHOLES | 4 | 7 |
| Argodadi | S037 | 86.89 | 76.16 | 10.73 | 10.73 | LANE_SHOULDER_M 0.083, LT_CRACK_M 0.048 | LANE_SHOULDER,LT_CRACK | 2 | 0 |
| Goa Selarong | S005 | 87.97 | 77.53 | 10.44 | 10.44 | EDGE_CRACK_M 0.068 | EDGE_CRACK | 1 | 2 |
| Argodadi | S017 | 69.74 | 80.08 | -10.34 | 10.34 | LT_CRACK_M 0.030, BLOCK_CRACK_M 0.008, BUMPS_SAGS_H 0.005 | BLOCK_CRACK,BUMPS_SAGS,LT_CRACK,PATCHING | 4 | 0 |
| Argodadi | S035 | 84.74 | 74.42 | 10.32 | 10.32 | EDGE_CRACK_M 0.083, LANE_SHOULDER_L 0.083 | EDGE_CRACK,LANE_SHOULDER | 2 | 0 |
| Puri Gading | S008 | 47.37 | 37.48 | 9.89 | 9.89 | JOINT_REFL_M 0.020, BLOCK_CRACK_H 0.020, LT_CRACK_M 0.014 | BLOCK_CRACK,JOINT_REFL,LT_CRACK,PATCHING,POTHOLES,RAVELING | 8 | 0 |
| Puri Gading | S007 | 36.38 | 26.63 | 9.75 | 9.75 | GATOR_M 0.060, PATCHING_H 0.056, BLOCK_CRACK_M 0.022 | BLOCK_CRACK,GATOR_CRACK,LT_CRACK,PATCHING,POTHOLES | 9 | 0 |
| Puri Gading | S011 | 15.07 | 24.66 | -9.59 | 9.59 | PATCHING_M 0.351, PATCHING_H 0.093, RAVELING_M 0.066 | GATOR_CRACK,LT_CRACK,PATCHING,POTHOLES,RAVELING | 6 | 0 |
| Puri Gading | S016 | 52.98 | 43.92 | 9.06 | 9.06 | PATCHING_L 0.131, LT_CRACK_M 0.026, GATOR_L 0.013 | BLOCK_CRACK,GATOR_CRACK,LT_CRACK,PATCHING,POTHOLES | 9 | 0 |
| Kapten Haryadi | S016 | 41.82 | 50.66 | -8.84 | 8.84 | GATOR_L 0.188, PATCHING_L 0.172, PATCHING_M 0.020 | GATOR_CRACK,PATCHING | 4 | 50 |
| Gerung Lembar | S020 | 42.36 | 50.85 | -8.49 | 8.49 | LT_CRACK_M 0.013, POTHOLES_H 0.012, EDGE_CRACK_M 0.0005 | EDGE_CRACK,LT_CRACK,POTHOLES | 3 | 0 |
| Puri Gading | S005 | 56.50 | 48.18 | 8.32 | 8.32 | GATOR_L 0.096, LT_CRACK_L 0.031, PATCHING_M 0.016 | BLOCK_CRACK,GATOR_CRACK,JOINT_REFL,LT_CRACK,PATCHING,POTHOLES,RAVELING,SWELL | 10 | 0 |
| Puri Gading | S015 | 36.60 | 44.62 | -8.02 | 8.02 | PATCHING_H 0.131, RAVELING_M 0.085, BLOCK_CRACK_M 0.020 | BLOCK_CRACK,PATCHING,RAVELING | 4 | 0 |
| Gerung Lembar | S009 | 42.94 | 35.20 | 7.74 | 7.74 | GATOR_H 0.023, POTHOLES_H 0.005, EDGE_CRACK_H 0.001 | EDGE_CRACK,GATOR_CRACK,POTHOLES | 3 | 5 |
| Goa Selarong | S008 | 100.00 | 92.35 | 7.65 | 7.65 | BLOCK_CRACK_M 0.005 | BLOCK_CRACK | 1 | 1 |
| Kapten Haryadi | S014 | 44.65 | 52.05 | -7.40 | 7.40 | PATCHING_L 0.197, GATOR_L 0.141, GATOR_M 0.017 | GATOR_CRACK,PATCHING,POTHOLES | 5 | 50 |
| Argodadi | S031 | 81.50 | 74.17 | 7.33 | 7.33 | POLISH_AGG 0.083, LANE_SHOULDER_M 0.017, PATCHING_M 0.017 | LANE_SHOULDER,PATCHING,POLISH_AGG,POTHOLES | 4 | 0 |
| Batusangkar - Lintau | S004 | 74.34 | 81.67 | -7.33 | 7.33 | GATOR_H 0.006, PATCHING_M 0.005, POTHOLES_M 0.001 | GATOR_CRACK,PATCHING,POTHOLES | 3 | 50 |
| Argodadi | S030 | 84.74 | 77.46 | 7.28 | 7.28 | POLISH_AGG 0.167, EDGE_CRACK_M 0.083 | EDGE_CRACK,POLISH_AGG | 2 | 0 |
| Batusangkar - Lintau | S008 | 90.03 | 82.95 | 7.08 | 7.08 | LANE_SHOULDER_M 0.029, DEPRESSION_M 0.001, POTHOLES_M 0.0002 | DEPRESSION,LANE_SHOULDER,POTHOLES | 4 | 1 |
| Kapten Haryadi | S019 | 52.02 | 58.91 | -6.89 | 6.89 | GATOR_L 0.227, PATCHING_L 0.180, LT_CRACK_L 0.015 | GATOR_CRACK,LT_CRACK,PATCHING,POTHOLES | 4 | 3 |
| Gerung Lembar | S055 | 78.40 | 84.99 | -6.59 | 6.59 | SWELL_L 0.009, POTHOLES_H 0.001 | POTHOLES,SWELL | 2 | 1 |
| Argodadi | S020 | 85.23 | 78.86 | 6.37 | 6.37 | LT_CRACK_M 0.075 | LT_CRACK | 1 | 11 |
| Argodadi | S033 | 72.03 | 65.67 | 6.36 | 6.36 | POLISH_AGG 0.167, EDGE_CRACK_M 0.042, SHOVING_H 0.017 | EDGE_CRACK,POLISH_AGG,SHOVING | 3 | 0 |
| Kapten Haryadi | S020 | 36.85 | 43.20 | -6.35 | 6.35 | PATCHING_L 0.061, PATCHING_M 0.051, GATOR_L 0.049, GATOR_H 0.016 | GATOR_CRACK,PATCHING,POTHOLES | 7 | 50 |
| Goa Selarong | S007 | 99.51 | 93.23 | 6.28 | 6.28 | POLISH_AGG 0.020, PATCHING_L 0.002 | PATCHING,POLISH_AGG | 2 | 1 |
| Kapten Haryadi | S015 | 38.89 | 44.97 | -6.08 | 6.08 | GATOR_L 0.227, PATCHING_L 0.107, GATOR_M 0.044 | GATOR_CRACK,LT_CRACK,PATCHING | 5 | 8 |
| Gerung Lembar | S003 | 98.21 | 92.32 | 5.89 | 5.89 | RAVELING_L 0.016, LT_CRACK_L 0.011 | LT_CRACK,RAVELING | 2 | 0 |
| Argodadi | S019 | 84.24 | 78.37 | 5.87 | 5.87 | LT_CRACK_M 0.083 | LT_CRACK | 1 | 11 |
| Goa Selarong | S004 | 98.44 | 92.68 | 5.76 | 5.76 | RAVELING_L 0.020 | RAVELING | 1 | 5 |
| Argodadi | S013 | 52.75 | 47.01 | 5.74 | 5.74 | LT_CRACK_M 0.067, GATOR_H 0.025, GATOR_M 0.002 | GATOR_CRACK,LT_CRACK | 3 | 4 |
| Argodadi | S034 | 83.33 | 77.63 | 5.70 | 5.70 | LT_CRACK_M 0.092 | LT_CRACK | 1 | 11 |
| Kapau | S012 | 95.39 | 89.77 | 5.62 | 5.62 | LT_CRACK_M 0.004, PATCHING_M 0.003 | LT_CRACK,PATCHING | 2 | 2 |
| Kapten Haryadi | S031 | 49.60 | 55.19 | -5.59 | 5.59 | GATOR_L 0.255, PATCHING_L 0.097, LT_CRACK_L 0.021, POLISH_AGG 0.006 | GATOR_CRACK,LT_CRACK,PATCHING,POLISH_AGG,POTHOLES | 6 | 1 |
| Argodadi | S021 | 68.05 | 62.49 | 5.56 | 5.56 | LT_CRACK_H 0.083, POTHOLES_M 0.002 | LT_CRACK,POTHOLES | 2 | 0 |
| Kapau | S016 | 92.41 | 87.03 | 5.38 | 5.38 | LT_CRACK_M 0.003, PATCHING_L 0.002, POTHOLES_M 0.001 | LT_CRACK,PATCHING,POTHOLES | 3 | 1 |
| Argodadi | S040 | 76.74 | 71.40 | 5.34 | 5.34 | POLISH_AGG 0.083, EDGE_CRACK_H 0.025, LT_CRACK_M 0.008 | EDGE_CRACK,LT_CRACK,POLISH_AGG,SHOVING | 4 | 0 |
| Kapau | S014 | 67.91 | 73.24 | -5.33 | 5.33 | GATOR_H 0.009, RUTTING_M 0.003, PATCHING_M 0.002 | GATOR_CRACK,PATCHING,RUTTING | 3 | 3 |
| Kapten Haryadi | S022 | 47.72 | 52.87 | -5.15 | 5.15 | PATCHING_L 0.140, GATOR_L 0.137, GATOR_M 0.015 | GATOR_CRACK,PATCHING | 4 | 50 |
| Puri Gading | S003 | 73.47 | 68.36 | 5.11 | 5.11 | RAVELING_M 0.034, LT_CRACK_L 0.012, GATOR_M 0.009 | EDGE_CRACK,GATOR_CRACK,LT_CRACK,POTHOLES,RAVELING,SWELL | 7 | 0 |
| Gerung Lembar | S005 | 52.93 | 47.84 | 5.09 | 5.09 | RAVELING_L 0.051, POTHOLES_H 0.006, GATOR_H 0.005 | GATOR_CRACK,LT_CRACK,POTHOLES,RAVELING | 4 | 0 |

**Interpretasi pola error.** Error terbesar banyak muncul pada segmen dengan kombinasi tipe kerusakan campuran. Pada banyak segmen tersebut, pola gabungan tipe kerusakan tidak memiliki padanan yang persis sama di data latih, sehingga model sulit memperkirakan nilai PCI dengan tepat. Contohnya Puri Gading S006 memiliki 10 tipe kerusakan aktif dengan PCI aktual 0.00 tetapi diprediksi 33.22. Sebaliknya, beberapa segmen pada ruas Kapten Haryadi memiliki pola tipe yang sering muncul di data latih (50 baris), tetapi nilai densitas dan komposisi tingkat keparahannya berbeda dari pola latih yang umum. Pada kondisi ini model cenderung menghasilkan prediksi mendekati pola rata-rata yang dipelajari, sehingga error moderat tetap muncul.

## Diagnostik PATCHING dibanding GATOR_CRACK/POTHOLES dan SHAP

Sumber data berasal dari `split/train.csv`, `split/test.csv`, dan `.../engineered/shap/shap_distress_type_ranking.csv` (pemenang XGBoost).

| Tipe kerusakan (tingkat keparahan) | Hadir di train | Hadir di test | Rata-rata densitas train (hanya segmen hadir) | Densitas maksimum train | Rata-rata densitas test (hanya segmen hadir) | Densitas maksimum test |
|---|---:|---:|---:|---:|---:|---:|
| PATCHING_L | 278 (29.61%) | 50 (21.01%) | 0.081265 | 0.500000 | 0.093548 | 0.346333 |
| PATCHING_M | 235 (25.03%) | 53 (22.27%) | 0.062785 | 0.500000 | 0.023496 | 0.350555 |
| PATCHING_H | 57 (6.07%) | 11 (4.62%) | 0.025198 | 0.166617 | 0.252794 | 1.000000 |
| GATOR_CRACK_L | 293 (31.20%) | 55 (23.11%) | 0.033391 | 0.278800 | 0.107648 | 0.284300 |
| GATOR_CRACK_M | 291 (30.99%) | 68 (28.57%) | 0.051400 | 0.990000 | 0.022894 | 0.369035 |
| GATOR_CRACK_H | 93 (9.90%) | 17 (7.14%) | 0.054980 | 0.339590 | 0.041067 | 0.298333 |
| POTHOLES_L | 196 (20.87%) | 31 (13.03%) | 0.005336 | 0.052704 | 0.001238 | 0.009016 |
| POTHOLES_M | 146 (15.55%) | 47 (19.75%) | 0.006851 | 0.114286 | 0.001719 | 0.008460 |
| POTHOLES_H | 107 (11.40%) | 24 (10.08%) | 0.041655 | 0.433943 | 0.009224 | 0.058200 |

Hasil SHAP pada model XGBoost engineered menunjukkan GATOR_CRACK sebagai peringkat 1 (mean |SHAP| 4.1827, kontribusi 49.65%), POTHOLES peringkat 2 (2.3759, 28.20%), dan PATCHING peringkat 5 (0.2936, 3.48%).

**Interpretasi.** PATCHING memang sering muncul pada data, dengan frekuensi yang sebanding dengan GATOR_CRACK. Namun kontribusi SHAP PATCHING jauh lebih kecil. Artinya, keberadaan PATCHING tidak memberi perubahan prediksi PCI sebesar GATOR_CRACK atau POTHOLES. Secara teknik sipil, hal ini masuk akal karena PATCHING adalah perbaikan lokal, sedangkan GATOR_CRACK dan POTHOLES lebih mencerminkan kerusakan struktural yang menurunkan kondisi perkerasan. Nilai SHAP di sini menunjukkan hubungan pola data pada model, bukan hubungan sebab akibat langsung.
