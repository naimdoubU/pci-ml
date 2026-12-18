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

## Contoh prediksi pada data uji

Tabel berikut menampilkan contoh hasil prediksi pada 14 segmen data uji (7 ruas) untuk ketiga model. Error XGBoost dihitung sebagai prediksi dikurangi PCI aktual.

| Kode Ruas | Nama Ruas | Segmen | PCI Aktual | XGBoost | ANN | RF | Error XGBoost |
|---|---|---:|---:|---:|---:|---:|---:|
| R002 | Kapten Haryadi | S028 | 50.44 | 53.38 | 46.02 | 56.82 | +2.94 |
| R002 | Kapten Haryadi | S030 | 61.98 | 58.70 | 57.80 | 62.38 | -3.28 |
| R003 | Puri Gading | S010 | 30.30 | 29.51 | 32.54 | 33.02 | -0.79 |
| R003 | Puri Gading | S008 | 47.37 | 42.11 | 46.52 | 43.65 | -5.26 |
| R019 | Argodadi | S021 | 68.05 | 63.91 | 64.98 | 55.96 | -4.14 |
| R019 | Argodadi | S018 | 96.99 | 93.05 | 97.58 | 90.14 | -3.94 |
| R020 | Goa Selarong | S013 | 18.37 | 17.93 | 20.48 | 25.88 | -0.44 |
| R020 | Goa Selarong | S032 | 100.00 | 100.00 | 99.06 | 100.00 | 0.00 |
| R026 | Gerung Lembar | S004 | 7.45 | 13.45 | 6.34 | 15.77 | +6.00 |
| R026 | Gerung Lembar | S017 | 52.88 | 50.95 | 58.58 | 58.53 | -1.93 |
| R030 | Kapau | S008 | 79.93 | 81.80 | 85.91 | 80.99 | +1.87 |
| R030 | Kapau | S002 | 100.00 | 100.00 | 99.06 | 100.00 | 0.00 |
| R032 | Batusangkar - Lintau | S017 | 67.00 | 64.33 | 69.46 | 64.95 | -2.67 |
| R032 | Batusangkar - Lintau | S014 | 83.26 | 80.81 | 88.62 | 81.14 | -2.45 |

**Interpretasi pola error.** Pada sampel ini, error absolut XGBoost terbesar muncul pada dua segmen. Segmen R026 S004 (Gerung Lembar, PCI aktual 7.45) diprediksi 13.45 sehingga error +6.00. Segmen R003 S008 (Puri Gading, PCI aktual 47.37) diprediksi 42.11 sehingga error -5.26. Kedua segmen memiliki kombinasi jenis kerusakan dan nilai densitas yang tidak umum pada data latih, sehingga model cenderung memberi prediksi yang mendekati pola yang paling sering dipelajari. Pada segmen dengan kondisi sangat baik dan hampir tanpa kerusakan, seperti R020 S032 dan R030 S002 (PCI aktual 100.00), model XGBoost menghasilkan prediksi yang sangat mendekati nilai aktual.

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
