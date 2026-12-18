# T-23 — Diagnostik Error Segmen (Fokus Tabel 4.5)

## Tujuan
Memvalidasi 14 segmen sampel Tabel 4.5 skripsi terhadap artefak prediksi XGBoost, menandai segmen dengan `|error XGBoost| > 5`, dan menjelaskan penyebab error besar berbasis pola fitur/kerusakan dibanding data latih.

## Sumber data (read-only)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv` (939 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv` (238 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/test_predictions.csv` (sumber utama)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/test_predictions.csv` (pembanding)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/test_predictions.csv` (pembanding)

Catatan definisi: kolom `residual` di file prediksi = `actual - predicted`. Tabel 4.5 menampilkan error bertanda sebagai `predicted - actual`; keduanya konsisten (tanda berlawanan). Laporan ini memakai **error = predicted - actual** agar selaras dengan Tabel 4.5.

## Validasi 14 segmen Tabel 4.5 (vs artefak)
| Kode | Nama Ruas | Segmen | PCI Aktual | XGBoost | ANN | RF | Error XGB (pred-aktual) | |Error|>5 |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| R002 | Kapten Haryadi | S028 | 50.44 | 53.38 | 46.02 | 56.82 | +2.94 |  |
| R002 | Kapten Haryadi | S030 | 61.98 | 58.70 | 57.80 | 62.38 | -3.28 |  |
| R003 | Puri Gading | S010 | 30.30 | 29.51 | 32.54 | 33.02 | -0.79 |  |
| R003 | Puri Gading | S008 | 47.37 | 42.11 | 46.52 | 43.65 | -5.26 | YA |
| R019 | Argodadi | S021 | 68.05 | 63.91 | 64.98 | 55.96 | -4.14 |  |
| R019 | Argodadi | S018 | 96.99 | 93.05 | 97.58 | 90.14 | -3.94 |  |
| R020 | Goa Selarong | S013 | 18.37 | 17.93 | 20.48 | 25.88 | -0.44 |  |
| R020 | Goa Selarong | S032 | 100.00 | 100.00 | 99.06 | 100.00 | +0.00 |  |
| R026 | Gerung Lembar | S004 | 7.45 | 13.45 | 6.34 | 15.77 | +6.00 | YA |
| R026 | Gerung Lembar | S017 | 52.88 | 50.95 | 58.58 | 58.53 | -1.93 |  |
| R030 | Kapau | S008 | 79.93 | 81.80 | 85.91 | 80.99 | +1.87 |  |
| R030 | Kapau | S002 | 100.00 | 100.00 | 99.06 | 100.00 | +0.00 |  |
| R032 | Batusangkar - Lintau | S017 | 67.00 | 64.33 | 69.46 | 64.95 | -2.67 |  |
| R032 | Batusangkar - Lintau | S014 | 83.26 | 80.81 | 88.62 | 81.14 | -2.45 |  |

**Hasil validasi:** seluruh 14 segmen ditemukan di `test_predictions.csv` dan nilainya cocok dengan Tabel 4.5 (pembulatan 2 desimal). Segmen dengan `|error XGB| > 5`: **2 segmen**.

| ROAD_ID | ROAD_NAME | SEGMENT_ID | actual | pred_xgb | error_xgb |
| --- | --- | --- | --- | --- | --- |
| R003 | Puri Gading | S008 | 47.37 | 42.114 | -5.25604 |
| R026 | Gerung Lembar | S004 | 7.45 | 13.4478 | 5.99779 |

## Profil & diagnosis segmen prioritas (|error| > 5)
### R003 Puri Gading — S008 (prioritas: |error XGB| = 5.26 > 5)
- Aktual / Prediksi XGB / Error (pred-aktual): **47.37 / 42.11 / -5.26** (residual aktual-pred = +5.26)
- Pembanding: RF = 43.65 (error -3.72), ANN = 46.52 (error -0.85)
- Agregat segmen: `TOTAL_DENSITY=0.0707242`, `TOTAL_L=0.000575`, `TOTAL_M=0.04245`, `TOTAL_H=0.0276992`
- Komposisi kerusakan aktif (8 kolom, urut densitas desc): JOINT_REFL_M=0.02; BLOCK_CRACK_H=0.0197917; LT_CRACK_M=0.0139167; PATCHING_M=0.00853333; POTHOLES_H=0.0060075; RAVELING_H=0.0019; BLOCK_CRACK_L=0.0003; POTHOLES_L=0.000275
- Konteks data latih (PCI ±5, yaitu [42.37, 52.37]): **n=121** segmen, mean PCI band=47.37
- Arah kesalahan: **under-predict** (model memprediksi lebih rendah dari aktual).

**Indikasi kelangkaan/pola fitur aktif (dibanding distribusi train non-zero, 12 teratas):**
| feature | value | train_nonzero_rate | train_nonzero_count | train_nonzero_q50 | train_nonzero_q75 | train_nonzero_q90 | train_max | percentile_among_train_nonzero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BLOCK_CRACK_H | 0.0197917 | 0.0085197 | 8 | 0.0322333 | 0.102833 | 0.127278 | 0.150481 | 0.25 |
| JOINT_REFL_M | 0.02 | 0.0117146 | 11 | 0.00666667 | 0.010575 | 0.024 | 0.05625 | 0.818182 |
| RAVELING_H | 0.0019 | 0.0351438 | 33 | 0.071 | 0.0922 | 0.140125 | 0.2688 | 0 |
| BLOCK_CRACK_L | 0.0003 | 0.0425985 | 40 | 0.0244286 | 0.110638 | 0.261151 | 0.362 | 0.025 |
| LT_CRACK_M | 0.0139167 | 0.113951 | 107 | 0.025 | 0.0907778 | 0.125 | 0.27 | 0.373832 |
| POTHOLES_H | 0.0060075 | 0.113951 | 107 | 0.005 | 0.0230571 | 0.13508 | 0.433943 | 0.588785 |
| POTHOLES_L | 0.000275 | 0.208733 | 196 | 0.00220891 | 0.0064881 | 0.015 | 0.0527037 | 0.193878 |
| PATCHING_M | 0.00853333 | 0.250266 | 235 | 0.02965 | 0.0856971 | 0.18809 | 0.5 | 0.195745 |

**5 segmen latih terdekat berdasarkan PCI:**
| ROAD_ID | ROAD_NAME | SEGMENT_ID | PCI | TOTAL_DENSITY | TOTAL_L | TOTAL_M | TOTAL_H |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R033 | Surakarta - Kartasura Ki | S019 | 47.34 | 0.289475 | 0.061975 | 0.08375 | 0 |
| R029 | Padang Lua - Maninjau | S002 | 47.24 | 0.0557667 | 0.00496667 | 0.0188667 | 0.0319333 |
| R022 | Triwidadi | S059 | 47.22 | 0.774 | 0.464 | 0.06 | 0 |
| R004 | Sedayu - Pajangan | S003 | 47.57 | 0.1824 | 0 | 0 | 0.1824 |
| R007 | Kapten Sumarsono | S038 | 47.14 | 0.160357 | 0.0621429 | 0.0982143 | 0 |

**5 segmen latih terdekat berdasarkan jarak fitur (Euclidean, 55 fitur mentah):**
| ROAD_ID | ROAD_NAME | SEGMENT_ID | PCI | TOTAL_DENSITY | TOTAL_L | TOTAL_M | TOTAL_H | _feat_dist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R001 | Guru Bangkol | S005 | 96.19 | 0.0179333 | 0.00466667 | 0.0132667 | 0 | 0.03044 |
| R025 | Ringroad Barat | S010 | 96.73 | 0.0176889 | 0.00902222 | 0.00866667 | 0 | 0.0318333 |
| R025 | Ringroad Barat | S021 | 91 | 0.0103889 | 0.00207778 | 0.00831111 | 0 | 0.0320876 |
| R015 | Veteran Ps. 10 | S004 | 79.88 | 0.00976089 | 0 | 0.00669 | 0.00307089 | 0.0321995 |
| R018 | Gombong - Puring (21+000 - 25+000) | S015 | 87.94 | 0.00861667 | 0.00166667 | 0.00695 | 0 | 0.0322198 |

**Catatan diagnosis (berbasis data):** BLOCK_CRACK_H=0.019792 (muncul pada 0.85% train non-zero; persentil 25.0% di antara non-zero; max train=0.15048); JOINT_REFL_M=0.02 (muncul pada 1.17% train non-zero; persentil 81.8% di antara non-zero; > q75 train (0.010575); max train=0.05625); RAVELING_H=0.0019 (muncul pada 3.51% train non-zero; persentil 0.0% di antara non-zero; max train=0.2688); BLOCK_CRACK_L=0.0003 (muncul pada 4.26% train non-zero; persentil 2.5% di antara non-zero; max train=0.362); LT_CRACK_M=0.013917 (muncul pada 11.40% train non-zero; persentil 37.4% di antara non-zero; max train=0.27); POTHOLES_H=0.0060075 (muncul pada 11.40% train non-zero; persentil 58.9% di antara non-zero; max train=0.43394); POTHOLES_L=0.000275 (muncul pada 20.87% train non-zero; persentil 19.4% di antara non-zero; max train=0.052704); PATCHING_M=0.0085333 (muncul pada 25.03% train non-zero; persentil 19.6% di antara non-zero; max train=0.5)
### R026 Gerung Lembar — S004 (prioritas: |error XGB| = 6.00 > 5)
- Aktual / Prediksi XGB / Error (pred-aktual): **7.45 / 13.45 / +6.00** (residual aktual-pred = -6.00)
- Pembanding: RF = 15.77 (error +8.32), ANN = 6.34 (error -1.11)
- Agregat segmen: `TOTAL_DENSITY=0.0682167`, `TOTAL_L=0.0096`, `TOTAL_M=0.000416667`, `TOTAL_H=0.0582`
- Komposisi kerusakan aktif (3 kolom, urut densitas desc): POTHOLES_H=0.0582; LT_CRACK_L=0.0096; POTHOLES_M=0.000416667
- Konteks data latih (PCI ±5, yaitu [2.45, 12.45]): **n=8** segmen, mean PCI band=8.59
- Arah kesalahan: **over-predict** (model memprediksi lebih tinggi dari aktual).

**Indikasi kelangkaan/pola fitur aktif (dibanding distribusi train non-zero, 12 teratas):**
| feature | value | train_nonzero_rate | train_nonzero_count | train_nonzero_q50 | train_nonzero_q75 | train_nonzero_q90 | train_max | percentile_among_train_nonzero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| POTHOLES_H | 0.0582 | 0.113951 | 107 | 0.005 | 0.0230571 | 0.13508 | 0.433943 | 0.831776 |
| POTHOLES_M | 0.000416667 | 0.155485 | 146 | 0.00333333 | 0.00635778 | 0.0133333 | 0.114286 | 0.157534 |
| LT_CRACK_L | 0.0096 | 0.157614 | 148 | 0.02055 | 0.05145 | 0.125 | 0.25 | 0.324324 |

**5 segmen latih terdekat berdasarkan PCI:**
| ROAD_ID | ROAD_NAME | SEGMENT_ID | PCI | TOTAL_DENSITY | TOTAL_L | TOTAL_M | TOTAL_H |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R006 | Silago | S010 | 7.42 | 0.0586857 | 0 | 0 | 0.0586857 |
| R007 | Kapten Sumarsono | S002 | 7.95 | 0.295179 | 0.000285714 | 0.274286 | 0.0206071 |
| R029 | Padang Lua - Maninjau | S020 | 6.81 | 0.329467 | 0 | 0.0978667 | 0.2316 |
| R005 | Simpang Pondok - Pidung | S006 | 9.24 | 0.09 | 0 | 0 | 0.09 |
| R006 | Silago | S014 | 10.64 | 0.0890857 | 0 | 0.0418571 | 0.0472286 |

**5 segmen latih terdekat berdasarkan jarak fitur (Euclidean, 55 fitur mentah):**
| ROAD_ID | ROAD_NAME | SEGMENT_ID | PCI | TOTAL_DENSITY | TOTAL_L | TOTAL_M | TOTAL_H | _feat_dist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R006 | Silago | S010 | 7.42 | 0.0586857 | 0 | 0 | 0.0586857 | 0.00962131 |
| R011 | Cemara | S030 | 14.27 | 0.0442188 | 0 | 0 | 0.0442188 | 0.0169649 |
| R005 | Simpang Pondok - Pidung | S012 | 12.28 | 0.04932 | 0 | 0.00512 | 0.0442 | 0.0177355 |
| R005 | Simpang Pondok - Pidung | S011 | 16.46 | 0.05168 | 0 | 0 | 0.05168 | 0.027154 |
| R005 | Simpang Pondok - Pidung | S038 | 22.18 | 0.032 | 0 | 0 | 0.032 | 0.0279065 |

**Catatan diagnosis (berbasis data):** POTHOLES_H=0.0582 (muncul pada 11.40% train non-zero; persentil 83.2% di antara non-zero; > q75 train (0.023057); max train=0.43394); POTHOLES_M=0.00041667 (muncul pada 15.55% train non-zero; persentil 15.8% di antara non-zero; max train=0.11429); LT_CRACK_L=0.0096 (muncul pada 15.76% train non-zero; persentil 32.4% di antara non-zero; max train=0.25)


## Ringkasan penyebab (siap kutip ke Bab 4)
1. **R003 Puri Gading S008** (under-predict, error -5.26): PCI aktual 47.37, prediksi XGB 42.11 (RF 43.65, ANN 46.52). Kerusakan aktif (8 kolom) didominasi `JOINT_REFL_M`; TOTAL_DENSITY=0.070724 (L=0.000575, M=0.04245, H=0.027699). Fitur ekstrem/langka vs train: tidak ada fitur di atas q90 train (tetapi kombinasi tipe/tingkat keparahan tetap bisa jarang secara bersama-sama). Model under-predict karena pola densitas/severity ini berada di area bukti latih yang kurang terwakili dalam kombinasi yang sama (lihat tabel rarity & nearest-neighbor). Perbandingan model: RF error -3.72, ANN error -0.85.
2. **R026 Gerung Lembar S004** (over-predict, error +6.00): PCI aktual 7.45, prediksi XGB 13.45 (RF 15.77, ANN 6.34). Kerusakan aktif (3 kolom) didominasi `POTHOLES_H`; TOTAL_DENSITY=0.068217 (L=0.0096, M=0.00041667, H=0.0582). Fitur ekstrem/langka vs train: tidak ada fitur di atas q90 train (tetapi kombinasi tipe/tingkat keparahan tetap bisa jarang secara bersama-sama). Model over-predict karena pola densitas/severity ini berada di area bukti latih yang kurang terwakili dalam kombinasi yang sama (lihat tabel rarity & nearest-neighbor). Perbandingan model: RF error +8.32, ANN error -1.11.

## Catatan interpretasi
- Analisis ini bersifat deskriptif/diagnostik berbasis data (bukan pembuktian kausal). "Jarang/tidak lazim" dinilai dari frekuensi non-zero dan posisi kuantil nilai fitur pada data latih, serta kedekatan PCI/pola fitur.
- Semua angka berasal dari artefak pipeline yang sudah ada (read-only).

## Bagian skripsi yang diubah
- **Bab 4 Subbab 4.3.2** (Pengujian pada Data Uji dan Analisis Error per Kondisi Jalan): tambahkan paragraf penjelasan segmen error besar (R026 S004, R003 S008) di sekitar Tabel 4.5, merujuk pada profil kerusakan dan konteks kelangkaan pola di data latih.
- (Opsional) **Lampiran B**: ringkasan profil fitur segmen prioritas (`analyses/outputs/t23_priority_profiles.csv`).
