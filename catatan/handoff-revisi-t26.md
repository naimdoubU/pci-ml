# Session Handoff — Revisi `T-26` (Pipeline `pci-ml` & Masukan Pembimbing 2)

> **Konteks:** Dokumen serah-terima (*handoff*) dari sesi pengerjaan skripsi (`C:\Users\Naim\skripsi-ml26`) ke sesi implementasi kode ML (`C:\Users\Naim\pci-ml`) berdasarkan masukan **Dosen Pembimbing 2 (17 Desember 2026)**.
> **Acuan daftar revisi:** [daftar-revisi.md](file:///C:/Users/Naim/skripsi-ml26/draf-kerja/daftar-revisi.md) (`T-18`–`T-26`, dengan **`T-26`** berprioritas tertinggi).

---

## 1. Status Awal Repositori

- **`C:\Users\Naim\pci-ml`:** Branch `master` (bersih, sinkron `origin/master`). Belum ada perubahan kode.
- **`C:\Users\Naim\skripsi-ml26`:** Branch `revisi-pasca-konsultasi` (belum di-*commit*: `AGENTS.md`, `draf-kerja/daftar-revisi.md`, `.agents/`). Belum ada perubahan pada `Skripsi-ML.docx` untuk `T-18`–`T-26`.
- **Urutan Kerja:** Selesaikan **`T-26`** di `pci-ml` terlebih dahulu → lanjutkan sesi skripsi untuk sinkronisasi artefak Bab 4–5 serta pengerjaan **`T-18`–`T-25`**.

---

## 2. Kontrak Eksperimen `T-26`: 2 Skenario Fitur Berbasis ASTM D6433

Permintaan pembimbing: tambahkan perbandingan skenario terhadap *machine learning* (cukup **2 skenario**), dengan fokus pada **rekayasa fitur** dan syarat **tetap mempertahankan seluruh 55 fitur kerusakan dasar (`jenis × severity`)**, serta memetakan hubungan proses/rumus **ASTM D6433-24** ke proses ML secara bersih (**tanpa *data leakage* DV/CDV**).

Kedua skenario wajib memakai **pembagian data (`n100_t0.2_s0.01_p0`, `seed=39`: 939 latih / 27 ruas, 238 uji / 7 ruas)** dan **lipatan CV (`f5_r10_s42_ti20`: 5 fold × 10 repeat, `seed=42`)** yang **identik** untuk RF, XGBoost, dan ANN:

| Skenario | Fitur | Komposisi | Kaitan ke ASTM D6433-24 |
|---|---|---|---|
| **Skenario 1 (*Baseline*)** | **55 fitur** | `RAW_FEATURES` densitas saja (18 jenis × `L/M/H` + `POLISH_AGG`), **tanpa** fitur rekayasa | Tahap 1 perhitungan PCI (Pasal 9.1–9.2): densitas per jenis & *severity*. |
| **Skenario 2 (*Rekayasa Fitur Berbasis ASTM*)** | **60 fitur** | 55 fitur dasar + `TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, `TOTAL_H`, dan **`N_ACTIVE_DISTRESS`** | Tahap agregasi (Pasal 9.5.5.1 TDV → total densitas & per *severity*; Pasal 9.5.5.2 variabel $q$ pada kurva CDV → `N_ACTIVE_DISTRESS`). |

### Detail Definisi Fitur Skenario 2
1. `TOTAL_DENSITY` — jumlah densitas ke-55 `RAW_FEATURES` (**termasuk** `POLISH_AGG`).
2. `TOTAL_L`, `TOTAL_M`, `TOTAL_H` — jumlah densitas kolom berakhiran `_L`, `_M`, `_H` (**tanpa** `POLISH_AGG`, karena tidak memiliki tingkat keparahan). Sehingga `TOTAL_DENSITY = TOTAL_L + TOTAL_M + TOTAL_H + POLISH_AGG`. *(Penting juga sebagai catatan untuk `T-22` di naskah.)*
3. `N_ACTIVE_DISTRESS` — jumlah kolom densitas dari ke-55 `RAW_FEATURES` yang bernilai `> 0` pada setiap segmen:
   $$\text{N\_ACTIVE\_DISTRESS} = \sum_{i=1}^{55} \mathbb{I}(d_i > 0)$$
   *(Di Pandas: `(df[raw_features] > 0).sum(axis=1).astype("float32")`, termasuk `POLISH_AGG > 0`).*
4. **Yang sengaja TIDAK dimasukkan:**
   - `total_log_density`: rancu karena kurva semi-log DV ASTM berlaku terpisah per jenis & tingkat keparahan (bukan log atas total campuran); sifat non-linear per jenis kerusakan dipelajari langsung oleh model dari 55 fitur dasar.
   - Nilai *Deduct Value* (DV), TDV, atau CDV hasil kurva/rumus ASTM: dilarang karena `PCI = 100 - max(CDV)` bersifat deterministik dan menyebabkan *data leakage*.

---

## 3. Rincian Perubahan Kode yang Disarankan (`pci-ml`)

File utama yang perlu ditinjau & diperbarui:
- [src/pci_ml/data.py](file:///C:/Users/Naim/pci-ml/src/pci_ml/data.py)
  - Perbarui `ENGINEERED_FEATURES` / mode fitur agar mendukung **Skenario 1** (`baseline`, 55 fitur, 0 fitur rekayasa) dan **Skenario 2** (`engineered` / 60 fitur: 4 agregat + `N_ACTIVE_DISTRESS`).
  - Pastikan urutan kolom di `train.csv` / `test.csv` tetap konsisten dan kriteria `DataSplit._try_seed` (pencarian seed split) tetap menghasilkan `seed = 39` pada kedua skenario agar data latih/uji sama persis. *(Catatan: pada `DataSplit`, kolom rekayasa `> 0` hanya terjadi jika ada `RAW_FEATURES > 0`, sehingga syarat `only_in_test` tetap kompatibel selama fitur aktif konsisten, namun verifikasi eksplisit `seed == 39` dan `n_train == 939, n_test == 238` tetap wajib dilakukan.)*
- [src/pci_ml/paths.py](file:///C:/Users/Naim/pci-ml/src/pci_ml/paths.py) & [src/pci_ml/repeated_cv.py](file:///C:/Users/Naim/pci-ml/src/pci_ml/repeated_cv.py)
  - Pisahkan direktori keluaran antar skenario (misalnya lewat tag di `PipelineConfig`, CLI argumen baru seperti `--feature-set` atau tag konfigurasi) agar artefak Skenario 1 dan Skenario 2 **tidak saling menimpa**.
  - Catat nama skenario fitur pada `config.json` / `meta.json` dan verifikasi `folds.csv` antara Skenario 1 dan Skenario 2 benar-benar identik.
- [src/pci_ml/shap.py](file:///C:/Users/Naim/pci-ml/src/pci_ml/shap.py)
  - Pastikan `N_ACTIVE_DISTRESS` masuk dalam `ENGINEERED_FEATURES` sehingga `_distress_groups()` tetap mengelompokkan **hanya 19 jenis kerusakan** (tidak menganggap `N_ACTIVE_DISTRESS` sebagai jenis kerusakan ke-20).
  - Pastikan `engineered_table()` dan alur pelaporan SHAP aman berjalan saat Skenario 1 memiliki **0 fitur rekayasa** (tidak gagal saat sorting/formatting tabel kosong).
- [docs/pipeline.md](file:///C:/Users/Naim/pci-ml/docs/pipeline.md) & [docs/results.md](file:///C:/Users/Naim/pci-ml/docs/results.md)
  - Sinkronkan dokumentasi setelah eksperimen kedua skenario selesai.

---

## 4. Keluaran Tambahan yang Dibutuhkan untuk Revisi Naskah (`T-21`–`T-24`)

Saat sesi `pci-ml` menjalankan dan mengevaluasi hasil eksperimen, siapkan pula ringkasan data berikut agar sinkronisasi kembali ke [Skripsi-ML.docx](file:///C:/Users/Naim/skripsi-ml26/Skripsi-ML.docx) langsung siap:

1. **Perbandingan Skenario 1 vs Skenario 2 (untuk `T-26` & `T-21`):**
   - Tabel metrik lengkap RF, XGBoost, dan ANN (`CV MAE mean ± SD`, `CV RMSE mean`, `CV R² mean`, `Menang`, `Test MAE`, `Test RMSE`, `Test R²`) untuk kedua skenario, serta kesimpulan apakah Skenario 2 mengungguli Skenario 1 berdasarkan 1-SE / CV.
2. **Klarifikasi `POLISH_AGG` (untuk `T-22`):**
   - Konfirmasi perilaku kode pada data aktual: berapa segmen yang memiliki `POLISH_AGG > 0`, apakah `POLISH_AGG` masuk ke `TOTAL_DENSITY` dan `N_ACTIVE_DISTRESS`, dan tidak masuk `TOTAL_L/M/H`.
3. **Diagnostik Segmen Error Besar (untuk `T-23`):**
   - Daftar segmen data uji pada model terbaik (skenario terpilih) yang memiliki `|residual| > 5` (atau nilai error besar lainnya), lengkap dengan `ROAD_NAME`, `SEGMENT_ID`, `PCI` aktual, `PCI` prediksi, error, dan kombinasi kerusakan utama / fitur pembentuknya (serta apakah kombinasi kerusakan serupa jarang di data latih).
4. **Analisis `PATCHING` vs *Deduct Value* & SHAP (untuk `T-24`):**
   - Statistik `PATCHING_L/M/H` di data latih dan uji (jumlah kehadiran, distribusi tingkat keparahan L/M/H, rata-rata/maksimum densitas per segmen) dibanding kerusakan ber-SHAP tinggi seperti `GATOR_CRACK` dan `POTHOLES`, serta kontribusi SHAP-nya.

---

## 5. *Prompt* Handoff Siap Salin untuk Sesi Baru (`C:\Users\Naim\pci-ml`)

```text
Baca `catatan/handoff-revisi-t26.md` lalu kerjakan revisi T-26 (masukan Dosen Pembimbing 2) pada pipeline `pci-ml`:

1. Implementasikan perbandingan 2 skenario fitur berbasis ASTM D6433 untuk model RF, XGBoost, dan ANN dengan pembagian data & lipatan CV yang identik (`n100_t0.2_s0.01_p0`, `seed=39`, `f5_r10_s42_ti20`):
   - Skenario 1 (Baseline — 55 fitur): hanya `RAW_FEATURES` densitas (ASTM D6433 Pasal 9.1–9.2), tanpa fitur rekayasa.
   - Skenario 2 (Rekayasa Fitur Berbasis ASTM — 60 fitur): 55 fitur dasar + 4 fitur agregat (`TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, `TOTAL_H`) + `N_ACTIVE_DISTRESS` (`(density > 0).sum(axis=1)` atas 55 fitur dasar sebagai proksi variabel q kurva CDV Pasal 9.5.5.2). Jangan tambahkan `total_log_density` maupun fitur berbasis DV/CDV (bebas data leakage).
2. Pisahkan output path kedua skenario di `paths.py` / `repeated_cv.py` agar tidak saling menimpa, pastikan `N_ACTIVE_DISTRESS` masuk `ENGINEERED_FEATURES` di `data.py`/`shap.py` (agar plot SHAP tetap 19 jenis kerusakan), dan tangani tabel fitur rekayasa kosong saat Skenario 1.
3. Ajukan rencana perubahan singkat sebelum mengedit kode, jangan jalankan git commit/push tanpa diminta, lalu setelah disetujui jalankan pipeline (`uv run pci-ml`) untuk kedua skenario.
4. Sajikan hasil perbandingan metrik Skenario 1 vs 2 serta ringkasan diagnostik untuk `T-22` (`POLISH_AGG`), `T-23` (segmen uji `|error| > 5`), dan `T-24` (statistik `PATCHING` vs SHAP).
```

---

## 6. Perintah Pindah & Lanjut Sesi

- **Mulai sesi implementasi di `pci-ml`:**
  ```powershell
  cd C:\Users\Naim\pci-ml; agy
  ```
- **Kembali ke sesi skripsi ini setelah `T-26` selesai (sinkronisasi artefak & `T-18`–`T-25`):**
  ```powershell
  cd C:\Users\Naim\skripsi-ml26; agy --add-dir C:\Users\Naim\pci-ml --resume d942f2fe-5f09-44ff-bfe7-700f1afe63d3
  ```
- **Catatan Git:** Jangan lakukan `git add`, `commit`, atau `push` tanpa permintaan eksplisit pengguna.
