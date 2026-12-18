# Handoff Revisi `pci-ml` — Masukan Dosen Pembimbing 2 (1 Skenario)

> **Konteks:** Dokumen serah-terima untuk pekerjaan analisis/dukungan data di `C:\Users\Naim\pci-ml` (branch `main`) terkait masukan **Dosen Pembimbing 2** pada skripsi `C:\Users\Naim\skripsi-ml26`.
> **Acuan revisi skripsi:** `C:\Users\Naim\skripsi-ml26\draf-kerja\daftar-revisi.md` (T-18–T-25 aktif; keputusan saat ini: **tetap 1 skenario engineered**).
> **Prinsip:** analisis T-22/T-23/T-24 bersifat *read-only* terhadap artefak pipeline/dataset; jangan menimpa artefak pipeline yang sudah ada.

---

## 1. Konteks & Keputusan (mengikuti struktur `pci-ml` `main` saat ini)

- **Skenario fitur yang dipakai (1 skenario, engineered):** 59 fitur = 55 fitur densitas mentah + 4 fitur agregat.
  - **55 fitur mentah (`RAW_FEATURES`, `src/pci_ml/data.py`):** densitas 18 jenis kerusakan × tingkat keparahan `L/M/H` + `POLISH_AGG` (tanpa severity), sesuai ASTM D6433 Pasal 9.1–9.2.
  - **4 fitur agregat (`ENGINEERED_FEATURES`):** `TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, `TOTAL_H` (agregasi densitas, Pasal 9.5.5.1; **tanpa DV/TDV/CDV**).
- **Definisi agregat aktual di kode (`engineer_features`):**
  - `TOTAL_DENSITY = sum(semua fitur densitas RAW_FEATURES)`.
  - `TOTAL_L/M/H = sum(kolom RAW_FEATURES yang berakhiran _L/_M/_H)`.
  - Implikasi penting: `POLISH_AGG` **termasuk** dalam `TOTAL_DENSITY`, tetapi **tidak termasuk** dalam `TOTAL_L`, `TOTAL_M`, maupun `TOTAL_H` karena `POLISH_AGG` tidak memiliki sufiks severity.
- **Artefak kanonik (1 set):**
  - Split: `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/` (`train.csv`, `test.csv`, `meta.json`, `01_distribusi_jenis_kerusakan.png`).
  - CV/pelatihan/evaluasi/SHAP: `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/` (`config.json`, `folds.csv`, `summary.json`, `rf/`, `xgb/`, `ann/`, `shap/`).
- **Model pemenang (acuan analisis):** XGBoost (sesuai `summary.json` / `docs/results.md` / naskah Bab 4–5).

---

## 2. Peta Item Dospem 2 → Aksi `pci-ml`

| Item | Kebutuhan | Aksi di `pci-ml` | Sifat |
|---|---|---|---|
| **T-21** | Jelaskan proses rekayasa fitur pada Bab 3 (diagram alir mencantumkan "Pra-pemrosesan dan Rekayasa Fitur"). | Siapkan ringkasan fakta teknis dari kode: alur bersih data → density → 4 fitur agregat → 59 fitur; jelaskan rumus `TOTAL_DENSITY/TOTAL_L/M/H` dan batasannya (tanpa DV/TDV/CDV). | Dukungan fakta (tanpa ubah pipeline) |
| **T-22** | Cek apakah *Polished Aggregate* termasuk perhitungan 4 fitur agregat; jika iya, jelaskan bagaimana (tanpa severity). | Audit data aktual: hitung segmen dengan `POLISH_AGG > 0` (latih/uji), tunjukkan kontribusinya ke `TOTAL_DENSITY` dan ketidakhadirannya di `TOTAL_L/M/H`. | Analisis sampingan terisolasi |
| **T-23** | Identifikasi penyebab error pada segmen tertentu yang memiliki error besar (mis. error > 5). | Fokus pada **14 segmen sampel Tabel 4.5** skripsi (7 ruas uji). Ambil aktual/prediksi/residual XGBoost dari `test_predictions.csv`, tandai `|error| > 5` (utama: R026 S004, R003 S008), lalu jelaskan penyebab berbasis pola fitur/kerusakan dibanding distribusi data latih. | Analisis sampingan terisolasi |
| **T-24** | Identifikasi pengaruh *Patching* terhadap *deduct value* ASTM D6433; jelaskan kenapa *Patching* peringkat ke-2 di distribusi (Gambar 4.1) tetapi kontribusi SHAP tidak besar. | Hitung statistik `PATCHING_L/M/H` (kehadiran, mean/max densitas saat hadir, sebaran severity) di latih/uji; bandingkan dengan GATOR_CRACK & POTHOLES; tarik kontribusi SHAP PATCHING dari `shap_distress_type_ranking.csv` dan jelaskan secara teknis (frekuensi ≠ besaran pengaruh prediksi; konteks ASTM: patching = perbaikan lokal vs distress struktural). | Analisis sampingan terisolasi |
| **T-18/T-19/T-20/T-25** | Format Daftar Isi, Tabel 3.1 jumlah ruas, diagram alir, penomoran Daftar Pustaka. | Tidak dikerjakan di `pci-ml` (revisi naskah `Skripsi-ML.docx`). | Di luar `pci-ml` |

---

## 3. Fokus T-23 (spesifik ke Tabel 4.5 skripsi)

Analisis T-23 **wajib** memakai 14 segmen yang sudah tercantum di Tabel 4.5 (Bab 4 skripsi):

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

**Prioritas penjelasan error besar (`|error| > 5`):**
- **R026 Gerung Lembar S004** (PCI aktual 7,45; prediksi XGB 13,45; error +6,00).
- **R003 Puri Gading S008** (PCI aktual 47,37; prediksi XGB 42,11; error -5,26).

**Yang perlu dijelaskan per segmen prioritas (berbasis bukti data):**
- Nilai aktual/prediksi/residual (XGB, dan pembanding RF/ANN bila membantu).
- Komposisi kerusakan aktif (jenis + severity + densitas) pada segmen tersebut.
- Apakah pola/tingkat keparahan tersebut jarang atau tidak lazim di data latih (terutama ruas lain dengan PCI serupa).
- Kenapa model cenderung meleset ke arah tertentu (over/under-predict) secara masuk akal.

---

## 4. Rencana Kerja Analisis Sampingan (terisolasi)

> Lokasi usulan: `C:\Users\Naim\pci-ml\analyses\` (terpisah dari `src/pci_ml/`).

### Struktur yang disarankan
```text
analyses/
  README.md                       # tujuan: analisis sampingan skripsi (read-only thd output pipeline)
  t22_polished_aggregate.py       # audit POLISH_AGG pada 4 fitur agregat
  t23_error_segments.py           # diagnostik error 14 segmen Tabel 4.5 (fokus |error| > 5)
  t24_patching_shap.py            # statistik PATCHING + kaitan SHAP/ASTM
  outputs/                        # hasil analisis (CSV/MD) siap kutip ke skripsi
```

### Aturan kerja
- **Read-only** terhadap `outputs/` pipeline dan `datasets/`; jangan menulis ulang artefak model/CV/SHAP.
- Input eksplisit ke artefak kanonik:
  - `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv`
  - `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv`
  - `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/test_predictions.csv`
  - `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/summary.json` (bila perlu)
  - `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_distress_type_ranking.csv`
- Tulis hasil ke `analyses/outputs/` (mis. `t22_polished_aggregate.md`, `t23_error_segments.md`, `t24_patching_shap.md` + CSV pendukung).
- Jangan jalankan `git commit/push` tanpa permintaan eksplisit.

### Deliverable per item

#### T-21 (fakta teknis untuk Bab 3)
- **Output:** ringkasan MD singkat (bisa bagian dalam `analyses/outputs/t21_feature_engineering_notes.md` atau langsung di handoff/lampiran catatan).
- **Isi minimum:** definisi 55 fitur + 4 agregat, rumus `TOTAL_DENSITY/TOTAL_L/M/H`, perlakuan `POLISH_AGG`, konfirmasi tanpa DV/TDV/CDV.
- **Bagian skripsi yang diubah:** `Bab 3` (langkah Pra-pemrosesan & Rekayasa Fitur / `3.3`), penjelasan `Tabel 3.2` (komposisi 59 fitur), dan teks/diagram alir `Gambar 3.1` bila perlu penegasan alur fitur.

#### T-22 (audit Polished Aggregate)
- **Output:** `analyses/outputs/t22_polished_aggregate.csv` + `analyses/outputs/t22_polished_aggregate.md`.
- **Isi minimum:** jumlah & persentase segmen `POLISH_AGG > 0` (train/test), contoh baris, bukti `POLISH_AGG` masuk `TOTAL_DENSITY` dan tidak masuk `TOTAL_L/M/H`.
- **Bagian skripsi yang diubah:** `Bab 3` (penjelasan rekayasa fitur / perlakuan `POLISH_AGG` tanpa severity) dan, jika diputuskan, lampiran metode/rekap fitur (`Lampiran B/C` sesuai kebutuhan penulisan).

#### T-23 (error segmen besar, fokus Tabel 4.5)
- **Output:** `analyses/outputs/t23_error_segments.csv` + `analyses/outputs/t23_error_segments.md`.
- **Isi minimum:** 14 baris Tabel 4.5 tervalidasi terhadap `test_predictions.csv`; subset `|error| > 5`; profil kerusakan segmen prioritas (R026 S004, R003 S008); pembanding pola serupa di data latih; narasi penyebab yang bisa dikutip.
- **Bagian skripsi yang diubah:** `Bab 4` Subbab `4.3.2` (Pengujian pada Data Uji dan Analisis Error per Kondisi Jalan) — paragraf penjelasan segmen error besar (khususnya R026 S004 & R003 S008) dan/atau catatan interpretasi di sekitar `Tabel 4.5`; bila perlu, ringkasan pendukung masuk `Lampiran B`.

#### T-24 (Patching vs ASTM deduct value & SHAP)
- **Output:** `analyses/outputs/t24_patching_shap.csv` + `analyses/outputs/t24_patching_shap.md`.
- **Isi minimum:** statistik kehadiran & densitas `PATCHING_L/M/H` vs `GATOR_CRACK_*` dan `POTHOLES_*` (train/test), nilai SHAP/peringkat PATCHING dari `shap_distress_type_ranking.csv`, penjelasan mekanisme (frekuensi kemunculan tinggi tidak otomatis berarti kontribusi SHAP besar; patching sebagai perbaikan lokal vs distress struktural; kaitkan dengan prinsip deduct value ASTM D6433 secara konseptual, tanpa mengklaim sebab-akibat kausal dari SHAP).
- **Bagian skripsi yang diubah:** `Bab 4` Subbab `4.4` (Analisis Pengaruh Jenis Kerusakan dengan SHAP) dan/atau `4.5` pembahasan — menambah penjelasan mengapa *Patching* sering muncul (Gambar 4.1) tetapi kontribusi SHAP-nya kecil (Gambar 4.5); bila diperlukan, tabel pendukung masuk `Lampiran C`.

---

## 5. Definisi Selesai (untuk handoff ini)

- [ ] T-21: ringkasan fakta rekayasa fitur siap dikutip ke Bab 3.
- [ ] T-22: ada bukti data untuk perlakuan `POLISH_AGG` pada 4 fitur agregat.
- [ ] T-23: 14 segmen Tabel 4.5 tervalidasi dan segmen `|error| > 5` memiliki penjelasan berbasis data.
- [ ] T-24: ada tabel pembanding PATCHING vs GATOR_CRACK/POTHOLES + penjelasan SHAP/ASTM yang siap masuk Bab 4.
- [ ] Setiap ringkasan MD analisis mencantumkan **"Bagian skripsi yang diubah"**.

---

## 6. Catatan Eksekusi

- Kerjakan dari root `C:\Users\Naim\pci-ml`.
- Gunakan environment proyek (`uv run ...`) saat menjalankan skrip.
- Jangan ubah `Skripsi-ML.docx` dari repo ini; sinkronisasi ke naskah dilakukan di sesi `C:\Users\Naim\skripsi-ml26`.
- Status git `pci-ml` saat handoff ini dibuat: ada penghapusan `catatan/*` di working tree (pra-eksisting). File handoff ini dibuat baru sesuai permintaan; jangan commit/push tanpa instruksi eksplisit.
