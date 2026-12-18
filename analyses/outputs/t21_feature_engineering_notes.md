# T-21 — Ringkasan Fakta Rekayasa Fitur (untuk Bab 3)

## Sumber fakta (kode)
- `src/pci_ml/data.py` (fungsi `normalize_distress_columns`, `clean_data`, `to_density`, `engineer_features`, `prepare_data`)
- Artefak split: `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/meta.json`

## Alur pra-pemrosesan & rekayasa fitur (sesuai implementasi)
1. **Muat data** (`load_data`): baca Excel sumber (`pci-ml-26.xlsx`).
2. **Normalisasi nama kolom kerusakan** (`normalize_distress_columns`): petakan nama kolom ke nama kanonik `RAW_FEATURES` (termasuk dukungan alias kode ASTM 01–19 + suffix L/M/H; kode 12 = `POLISH_AGG` tanpa severity). Tolak jika ada konflik kolom ganda.
3. **Pembersihan data** (`clean_data`):
   - Buang duplikat.
   - Buang baris dengan `PCI` atau `SEGMENT_AREA` kosong.
   - Buang baris dengan `SEGMENT_AREA <= 0`.
   - `PCI` di-*clip* ke rentang [0, 100].
   - Nilai fitur kerusakan yang kosong diisi 0.
4. **Konversi ke densitas** (`to_density`): setiap fitur kerusakan dibagi `SEGMENT_AREA` (luas segmen), lalu di-*clip* ke [0, 1]. Kolom `SEGMENT_AREA` tidak ikut sebagai fitur model (dihapus setelah konversi).
5. **Rekayasa fitur agregat** (`engineer_features`): hitung 4 fitur agregat dari fitur densitas mentah (float32), lalu susun kolom: fitur mentah + 4 agregat + `PCI`.
6. **Split data** (di modul yang sama, `DataSplit`): *GroupShuffleSplit* berbasis `ROAD_ID` (tidak bocor ruas), kriteria seed: proporsi test ~20% (toleransi 1%), tidak ada fitur yang hanya muncul di test, dan data uji memuat PCI minimum (0). Seed terpilih disimpan ke `split/meta.json` (seed=39; 939 latih / 238 uji).

## Definisi fitur

### 55 fitur mentah (`RAW_FEATURES`) — densitas per jenis/tingkat keparahan
- 18 jenis kerusakan ASTM D6433 (Pasal 9.1–9.2) × 3 tingkat keparahan (L/M/H) = 54 kolom, **plus** `POLISH_AGG` (1 kolom, tanpa severity) = **55 fitur**.
- Daftar: `GATOR_CRACK_{L,M,H}`, `BLEEDING_{L,M,H}`, `BLOCK_CRACK_{L,M,H}`, `BUMPS_SAGS_{L,M,H}`, `CORRUGATION_{L,M,H}`, `DEPRESSION_{L,M,H}`, `EDGE_CRACK_{L,M,H}`, `JOINT_REFL_{L,M,H}`, `LANE_SHOULDER_{L,M,H}`, `LT_CRACK_{L,M,H}`, `PATCHING_{L,M,H}`, `POLISH_AGG`, `POTHOLES_{L,M,H}`, `RAILROAD_{L,M,H}`, `RUTTING_{L,M,H}`, `SHOVING_{L,M,H}`, `SLIPPAGE_CRACK_{L,M,H}`, `SWELL_{L,M,H}`, `RAVELING_{L,M,H}`.

### 4 fitur agregat (`ENGINEERED_FEATURES`) — tanpa DV/TDV/CDV
- `TOTAL_DENSITY = sum(semua fitur densitas di RAW_FEATURES)` (55 kolom, termasuk `POLISH_AGG`).
- `TOTAL_L = sum(kolom RAW_FEATURES yang berakhiran "_L")`.
- `TOTAL_M = sum(kolom RAW_FEATURES yang berakhiran "_M")`.
- `TOTAL_H = sum(kolom RAW_FEATURES yang berakhiran "_H")`.
- Ini adalah agregasi densitas (sesuai konteks Pasal 9.5.5.1/konsep agregasi di ASTM), **bukan** *deduct value* (DV), *total deduct value* (TDV), maupun *corrected deduct value* (CDV). Tidak ada perhitungan kurva/rumus DV ASTM di pipeline.

### Perlakuan khusus `POLISH_AGG`
- `POLISH_AGG` masuk anggota `RAW_FEATURES` dan **ikut dijumlahkan ke `TOTAL_DENSITY`**.
- `POLISH_AGG` **tidak masuk** `TOTAL_L/TOTAL_M/TOTAL_H` karena tidak memiliki sufiks severity (`_L/_M/_H`).

## Total fitur model
- **59 fitur** = 55 fitur densitas mentah + 4 fitur agregat (`TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, `TOTAL_H`).
- Konfirmasi artefak: `split/meta.json` mencatat 59 nama fitur yang sama.

## Batasan/ketidakberlakuan (penting untuk naskah)
- Tidak ada fitur DV/TDV/CDV ASTM.
- Fitur adalah densitas kerusakan (dan agregat densitas), bukan keluaran perhitungan deduct value.
- `SEGMENT_AREA` dipakai hanya untuk normalisasi densitas, bukan fitur input model.

## Bagian skripsi yang diubah
- **Bab 3 Subbab 3.3** (Pra-pemrosesan dan Rekayasa Fitur): jelaskan alur bersih data → density → 4 fitur agregat → 59 fitur, rumus `TOTAL_DENSITY/TOTAL_L/M/H`, dan batasan tanpa DV/TDV/CDV.
- **Tabel 3.2** (komposisi fitur): tegaskan 55 mentah + 4 agregat = 59; jelaskan perlakuan `POLISH_AGG`.
- **Gambar 3.1** (diagram alir): pastikan langkah "Pra-pemrosesan dan Rekayasa Fitur" konsisten dengan alur faktual di atas.
