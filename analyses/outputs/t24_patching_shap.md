# T-24 — Patching: Statistik, Konteks ASTM, dan Kontribusi SHAP

## Tujuan
Menjelaskan mengapa *Patching* sering muncul (peringkat ke-2 pada distribusi/Gambar 4.1) tetapi kontribusi SHAP-nya tidak besar, dengan bukti statistik data dan konteks prinsip deduct value ASTM D6433.

## Sumber data (read-only)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv` (939 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv` (238 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_distress_type_ranking.csv` (agregasi mean|SHAP| per jenis kerusakan, model XGBoost)

## A. Statistik kehadiran & densitas (PATCHING vs GATOR_CRACK vs POTHOLES)

### Perbandingan ringkas (ANY severity)
| split | distress_type | n_rows | n_present | presence_rate_pct | mean_density_when_present | max_density |
| --- | --- | --- | --- | --- | --- | --- |
| train | PATCHING | 939 | 470 | 50.0532 | 0.0825162 | 0.5 |
| train | GATOR_CRACK | 939 | 539 | 57.4015 | 0.0553878 | 0.99 |
| train | POTHOLES | 939 | 384 | 40.8946 | 0.0169356 | 0.433943 |
| test | PATCHING | 238 | 85 | 35.7143 | 0.102394 | 1 |
| test | GATOR_CRACK | 238 | 98 | 41.1765 | 0.0834239 | 0.369035 |
| test | POTHOLES | 238 | 78 | 32.7731 | 0.00436622 | 0.0586167 |

### Rincian per severity (L/M/H)
| split | distress_type | column | n_present | presence_rate_pct | mean_density_all | mean_density_when_present | max_density |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | PATCHING | PATCHING_L | 278 | 29.606 | 0.0240594 | 0.0812654 | 0.5 |
| train | PATCHING | PATCHING_M | 235 | 25.0266 | 0.015713 | 0.0627853 | 0.5 |
| train | PATCHING | PATCHING_H | 57 | 6.07029 | 0.00152957 | 0.0251977 | 0.166617 |
| train | PATCHING | PATCHING_(ANY) | 470 | 50.0532 | 0.041302 | 0.0825162 | 0.5 |
| train | GATOR_CRACK | GATOR_CRACK_L | 293 | 31.2034 | 0.0104192 | 0.0333913 | 0.2788 |
| train | GATOR_CRACK | GATOR_CRACK_M | 291 | 30.9904 | 0.015929 | 0.0513996 | 0.99 |
| train | GATOR_CRACK | GATOR_CRACK_H | 93 | 9.90415 | 0.00544525 | 0.0549795 | 0.33959 |
| train | GATOR_CRACK | GATOR_CRACK_(ANY) | 539 | 57.4015 | 0.0317934 | 0.0553878 | 0.99 |
| train | POTHOLES | POTHOLES_L | 196 | 20.8733 | 0.00111386 | 0.00533632 | 0.0527037 |
| train | POTHOLES | POTHOLES_M | 146 | 15.5485 | 0.00106522 | 0.00685099 | 0.114286 |
| train | POTHOLES | POTHOLES_H | 107 | 11.3951 | 0.00474666 | 0.0416553 | 0.433943 |
| train | POTHOLES | POTHOLES_(ANY) | 384 | 40.8946 | 0.00692575 | 0.0169356 | 0.433943 |
| test | PATCHING | PATCHING_L | 50 | 21.0084 | 0.0196529 | 0.093548 | 0.346333 |
| test | PATCHING | PATCHING_M | 53 | 22.2689 | 0.0052324 | 0.0234964 | 0.350555 |
| test | PATCHING | PATCHING_H | 11 | 4.62185 | 0.0116838 | 0.252794 | 1 |
| test | PATCHING | PATCHING_(ANY) | 85 | 35.7143 | 0.0365691 | 0.102394 | 1 |
| test | GATOR_CRACK | GATOR_CRACK_L | 55 | 23.1092 | 0.0248766 | 0.107648 | 0.2843 |
| test | GATOR_CRACK | GATOR_CRACK_M | 68 | 28.5714 | 0.00654102 | 0.0228936 | 0.369035 |
| test | GATOR_CRACK | GATOR_CRACK_H | 17 | 7.14286 | 0.00293338 | 0.0410674 | 0.298333 |
| test | GATOR_CRACK | GATOR_CRACK_(ANY) | 98 | 41.1765 | 0.034351 | 0.0834239 | 0.369035 |
| test | POTHOLES | POTHOLES_L | 31 | 13.0252 | 0.000161243 | 0.00123793 | 0.009016 |
| test | POTHOLES | POTHOLES_M | 47 | 19.7479 | 0.000339509 | 0.00171921 | 0.00846 |
| test | POTHOLES | POTHOLES_H | 24 | 10.084 | 0.000930193 | 0.00922442 | 0.0582 |
| test | POTHOLES | POTHOLES_(ANY) | 78 | 32.7731 | 0.00143095 | 0.00436622 | 0.0586167 |

### Sebaran severity (berapa segmen punya L/M/H)
| split | distress_type | n_any_present | n_L_present | pct_L_of_rows | pct_L_among_any_present | n_M_present | pct_M_of_rows | pct_M_among_any_present | n_H_present | pct_H_of_rows | pct_H_among_any_present |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | PATCHING | 470 | 278 | 29.606 | 59.1489 | 235 | 25.0266 | 50 | 57 | 6.07029 | 12.1277 |
| train | GATOR_CRACK | 539 | 293 | 31.2034 | 54.3599 | 291 | 30.9904 | 53.9889 | 93 | 9.90415 | 17.2542 |
| train | POTHOLES | 384 | 196 | 20.8733 | 51.0417 | 146 | 15.5485 | 38.0208 | 107 | 11.3951 | 27.8646 |
| test | PATCHING | 85 | 50 | 21.0084 | 58.8235 | 53 | 22.2689 | 62.3529 | 11 | 4.62185 | 12.9412 |
| test | GATOR_CRACK | 98 | 55 | 23.1092 | 56.1224 | 68 | 28.5714 | 69.3878 | 17 | 7.14286 | 17.3469 |
| test | POTHOLES | 78 | 31 | 13.0252 | 39.7436 | 47 | 19.7479 | 60.2564 | 24 | 10.084 | 30.7692 |

## B. Kontribusi SHAP (model XGBoost)
| rank | distress_type | n_present | presence_rate | mean_abs_shap | share_of_total_contribution | direction |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | GATOR_CRACK | 98 | 0.411765 | 4.34997 | 0.508355 | negatif |
| 2 | POTHOLES | 78 | 0.327731 | 2.54609 | 0.297547 | negatif |
| 5 | PATCHING | 85 | 0.357143 | 0.278286 | 0.0325216 | negatif |

Poin kunci (data):
- **PATCHING**: rank SHAP = 5, n_present (test, definisi SHAP file) = 85 (35.71%), mean|SHAP| = 0.278286, share kontribusi = 3.25%, arah = negatif.
- **GATOR_CRACK**: rank 1, n_present = 98 (41.18%), mean|SHAP| = 4.34997, share = 50.84%, arah = negatif.
- **POTHOLES**: rank 2, n_present = 78 (32.77%), mean|SHAP| = 2.54609, share = 29.75%, arah = negatif.
- Kehadiran di data latih (ANY): PATCHING = 470 segmen (50.05%), GATOR_CRACK = 539 (57.40%), POTHOLES = 384 (40.89%).

## C. Interpretasi (siap kutip)

### Mengapa PATCHING sering muncul (distribusi) tetapi kontribusi SHAP kecil?
1. **Frekuensi kemunculan ≠ besaran pengaruh prediksi.** SHAP yang dilaporkan adalah rata-rata |SHAP| (besaran kontribusi terhadap output model pada sampel uji), bukan frekuensi kemunculan. PATCHING memang sering hadir (mis. 50.05% data latih; 35.71% data uji per ranking SHAP), tetapi mean|SHAP|-nya (0.2783) jauh lebih kecil daripada GATOR_CRACK (4.35) atau POTHOLES (2.546).
2. **Magnitudo densitas PATCHING relatif kecil saat hadir.** Dari tabel statistik, mean densitas PATCHING saat hadir (train/test, ANY) lebih rendah dibanding GATOR_CRACK/POTHOLES, sehingga variasinya memberi sinyal prediksi yang lebih lemah.
3. **PATCHING adalah perbaikan lokal (tambalan), bukan distress struktural progresif.** Secara konseptual ASTM D6433, patching/patch & utility cut patch adalah *perbaikan* terhadap kerusakan sebelumnya; keberadaannya memang menandai riwayat kerusakan, tetapi deduct value/penalti kondisinya tidak setara dengan distress struktural aktif seperti *alligator cracking* atau *potholes* (yang mencerminkan kerusakan struktur/perkerasan aktif dan biasanya memiliki dampak PCI lebih besar pada level severity yang sama/tinggi). Oleh karena itu wajar jika model XGBoost memberi bobot kontribusi SHAP lebih kecil ke PATCHING dibanding GATOR_CRACK/POTHOLES.
4. **Arah efek konsisten tapi kecil.** Arah PATCHING di SHAP adalah negatif (menaikkan nilai fitur cenderung menurunkan PCI), sama arahnya dengan distress kerusakan lain yang relevan, namun dengan magnitudo kontribusi kecil.

### Batas klaim (penting)
- Penjelasan ini **deskriptif/konseptual**: SHAP menunjukkan asosiasi kontribusi fitur pada model, **bukan** bukti hubungan kausal mekanistik di lapangan.
- Kaitan ke ASTM D6433 disebut sebagai konteks prinsip deduct value (patching = perbaikan lokal vs distress struktural), bukan perhitungan ulang deduct value ASTM.

## Bagian skripsi yang diubah
- **Bab 4 Subbab 4.4** (Analisis Pengaruh Jenis Kerusakan dengan SHAP) dan/atau **4.5 Pembahasan**: tambahkan paragraf yang menjelaskan mengapa *Patching* sering muncul pada distribusi (Gambar 4.1) tetapi kontribusi SHAP-nya kecil (Gambar 4.5 / ranking SHAP), dengan merujuk tabel statistik ini.
- (Opsional) **Lampiran C**: tabel statistik PATCHING vs GATOR_CRACK/POTHOLES (`analyses/outputs/t24_patching_shap_stats.csv`, `t24_patching_shap_severity.csv`).
