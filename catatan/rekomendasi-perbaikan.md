# Rekomendasi Perbaikan — `pci-ml-26`

**Tanggal:** 3 Desember 2026  
**Terkait:** `catatan/audit-cv-vs-test.md`  
**Tujuan:** memperbaiki validitas pengukuran, menutup kelemahan plateau ANN, dan membuat pemilihan model dapat dipertanggungjawabkan pada dataset kecil (34 jalan).

---

## 1. Prinsip yang dipakai

1. **Perbaiki pengukuran sebelum mengejar model.** Selama model dipilih dari satu angka CV tanpa ketidakpastian, peningkatan MAE 0,1 tidak bisa dipercaya.
2. **Test bukan tempat tuning.** Split test aktif sudah terpakai untuk evaluasi; semua keputusan baru harus divalidasi dengan repeated group splits atau nested CV, bukan dengan menambah iterasi pada test yang sama.
3. **Satu jalan adalah unit independen.** Semua resampling, early stopping, dan pelaporan harus menghormati `ROAD_ID`.
4. **Laporkan distribusi, bukan hanya rata-rata.** MAE agregat menyembunyikan plateau PCI=100 dan perbedaan komposisi jalan.
5. **Perubahan split = tag baru.** Jangan menimpa `n100_t0.2_s0.01_p0`; buat tag baru agar hasil lama tetap bisa dibandingkan.

---

## 2. Matriks prioritas

| ID | Prioritas | Tindakan | Dampak yang diharapkan | Effort |
|---|---|---|---|---|
| P0-1 | Wajib | Laporkan CV dengan SE/CI; perlakukan ANN–XGB sebagai tie | Menghindari klaim model terbaik dari noise | Rendah |
| P0-2 | Wajib | Simpan metrik test, per jalan, per bin ke artefak | Hasil bisa diaudit dan dibandingkan | Rendah |
| P0-3 | Wajib | Tetapkan dataset kanonis + checksum | Mencegah campur `pci-ml-26` dan `pci-ml-rv` | Rendah |
| P0-4 | Wajib | Ganti protokol evaluasi ke repeated group splits | Estimasi generalisasi lebih stabil | Sedang |
| P1-1 | Tinggi | Tangani plateau PCI=100 pada ANN | Mengurangi error terbesar ANN | Sedang |
| P1-2 | Tinggi | Group-aware early stopping ANN | Prosedur valid; efek MAE kecil | Rendah |
| P1-3 | Tinggi | Ensemble/calibration dengan nested CV | Potensi penurunan MAE 0,3–0,8 | Sedang |
| P1-4 | Tinggi | Metrik per jalan/bin/kelas + bootstrap | Laporan tidak menyesatkan | Rendah |
| P2-1 | Sedang | Jalankan ulang notebook end-to-end | Output = kode = artefak | Sedang |
| P2-2 | Sedang | SHAP pada model final | Interpretasi sesuai model yang dipakai | Rendah |
| P2-3 | Rendah | Satukan `format_version` dan metadata | Artefak lebih mudah dikonsumsi | Rendah |

---

## 3. P0 — Validitas pengukuran

### P0-1. Pemilihan model berbasis ketidakpastian

**Masalah.** ANN dipilih karena MAE CV 4,314 vs XGB 4,482. Selisih 0,168 jauh di bawah SE fold (0,45–0,67), dan paired t-test p = 0,594. Pipeline sudah punya band 1-SE, tetapi tetap memilih pemenang berdasarkan RMSE di dalam band — perbedaan RMSE 6,874 vs 7,379 juga tidak diuji.

**Tindakan.**

- Laporkan **mean ± SD/SE per fold** dan **95% CI** untuk setiap model.
- Jika beberapa model berada dalam 1-SE, nyatakan **tie** dan pilih berdasarkan kriteria robust yang ditetapkan sebelum melihat test, misalnya:
  1. mean MAE pada repeated group splits,
  2. median MAE across splits,
  3. kestabilan peringkat,
  4. penanganan plateau/no-distress,
  5. kompleksitas dan biaya operasional.
- Jangan memakai test untuk memutuskan tie.

**Kriteria selesai.**

- Tidak ada klaim "model X lebih baik" jika selisih mean MAE < 1 SE dan CI mencakup 0.
- Laporan menyebut ANN dan XGB sebagai tie di CV, bukan "ANN unggul".

### P0-2. Persistensi metrik test

**Masalah.** `*_eval.json` hanya berisi metrik CV. MAE test, RMSE, R², metrik per jalan, dan metrik per bin hanya muncul di notebook.

**Tindakan.** Tambahkan payload test ke `*_eval.json` (atau file `*_test_eval.json`) dengan skema:

```json
{
  "format_version": 3,
  "model": "XGBoost",
  "split_tag": "n100_t0.2_s0.01_p0",
  "test": {
    "n": 238,
    "mae": 2.9259,
    "rmse": 4.8320,
    "r2": 0.9617,
    "bias": -0.0831
  },
  "per_road": {
    "R002": {"n": 40, "mae": 2.81},
    "R003": {"n": 18, "mae": 6.62}
  },
  "per_bin": {
    "100": {"n": 64, "mae": 0.245}
  },
  "postprocess": {
    "no_distress_override": false
  },
  "artifacts": {
    "predictions": "outputs/.../pci-ml-26_xgb_test_predictions.csv"
  }
}
```

**Kriteria selesai.**

- Setiap model punya metrik test yang bisa dibaca tanpa notebook.
- Angka di laporan dan artefak identik.
- Ada timestamp, versi model, dan path prediksi.

### P0-3. Dataset kanonis

**Masalah.** `pci-ml-rv.xlsx` memiliki PCI berbeda pada 1.020/1.177 baris (mean diff 3,879) dan 48 `SEGMENT_AREA` berbeda.

**Tindakan.**

- Tetapkan `pci-ml-26.xlsx` sebagai satu-satunya dataset untuk benchmark ini.
- Simpan `sha256` file di `meta.json`.
- Tambahkan catatan eksplisit bahwa `pci-ml-rv.xlsx` adalah varian target lain dan tidak boleh dicampur.
- Verifikasi ulang bahwa `DATASET` di notebook menunjuk ke file kanonis.

**Kriteria selesai.**

- `meta.json` memuat `source_sha256`.
- Tidak ada artefak baru yang memakai `pci-ml-rv.xlsx` tanpa tag terpisah.

### P0-4. Protokol evaluasi baru

**Masalah.** Satu holdout 7 jalan terlalu kecil dan komposisinya kebetulan berat ke jalan baik. Ini membuat perbandingan model rapuh.

**Tindakan.** Gunakan dua lapis evaluasi:

1. **Outer repeated group splits** — 10–20 pengulangan split 80/20 per jalan, stratifikasi berdasarkan kategori mean PCI jalan (misalnya bin 0–40, 40–60, 60–80, 80–100), seed dicatat.
2. **Inner GroupKFold 5** — tuning dan early stopping hanya di dalam data train pada setiap outer split.
3. **Final holdout** — hanya dipakai sekali di akhir, setelah model dan protokol dibekukan.

Hindari `GroupKFold` tunggal sebagai satu-satunya estimasi. Laporkan:

```text
MAE repeated splits = mean ± sd (95% CI)
Peringkat menang = X/N split
```

**Kriteria selesai.**

- Semua perbandingan model memakai minimal 10 repeated group splits.
- Test aktif tidak dipakai lagi untuk memilih model atau calibration.
- Split baru mendapat tag baru, misalnya `n100_t0.2_s0.01_p0_rep10`.

---

## 4. P1 — Perbaikan kualitas model

### P1-1. Tangani plateau PCI = 100

**Masalah.** ANN tidak pernah memprediksi mendekati 100: max test 95,47; MAE pada PCI=100 sebesar 4,74; bias −5,68 di OOF. Ini menyumbang ~65% selisih XGB−ANN.

**Opsi, dari yang paling aman:**

#### Opsi A — Indikator `NO_DISTRESS` + post-processing (disarankan sebagai langkah pertama)

Tambahkan fitur biner:

```python
RAW = [c for c in features if not c.startswith("TOTAL_")]
no_distress = (df[RAW].sum(axis=1) == 0)
```

Lalu, setelah prediksi:

```python
pred = np.where(no_distress, 100.0, pred)
pred = np.clip(pred, 0.0, 100.0)
```

Bukti dari audit: override ini menurunkan ANN test MAE 4,800 → 3,674 dan OOF 4,314 → 3,831; XGB hampir tidak berubah (2,926 → 2,907); RF tidak berubah.

**Penting:** validasi aturan ini per fold. Jika dipakai sebagai post-processing, pastikan aturan diturunkan dari domain ("PCI 100 = tidak ada distress"), bukan dari label test. Laporkan hasil dengan dan tanpa aturan.

#### Opsi B — Two-part model

Model klasifikasi biner:

```text
y_100 = 1 jika PCI == 100
```

Jika classifier memprediksi `y_100 = 1` dengan probabilitas tinggi, output 100; jika tidak, pakai regressor untuk PCI < 100. Ini lebih mahal tetapi secara eksplisit memodelkan massa titik di 100.

#### Opsi C — Target transform / loss

- Prediksi `damage = 100 − PCI`, lalu `PCI = 100 − damage`. Skala di ujung atas menjadi 0, sehingga ANN tidak perlu mengekstrapolasi ke nilai maksimum.
- Atau tambahkan penalti asimetris untuk underprediction saat PCI aktual = 100.
- Atau gunakan output activation yang dibatasi, misalnya `100 * sigmoid(...)`, dengan kalibrasi.

**Kriteria selesai.**

- MAE pada baris PCI=100 ≤ 1,0 (target; sekarang ANN 5,68).
- Prediksi maksimum pada baris no-distress ≥ 99.
- MAE keseluruhan tidak memburuk pada repeated splits.
- Perbaikan bertahan di lebih dari satu split, bukan hanya split aktif.

### P1-2. Group-aware early stopping ANN

**Masalah.** Validasi internal ANN memakai 10% baris acak. Baris dari jalan yang sama bisa bocor ke validasi internal.

**Tindakan.**

```python
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
tr_idx, va_idx = next(gss.split(X, y, groups=groups))
```

Atau, lebih stabil, inner `GroupKFold` 3–5 fold dan pilih epoch berdasarkan rata-rata validation loss.

**Dampak yang diukur:** CV MAE 4,314 → 4,411 (memburuk ~0,10). Ini bukan perbaikan akurasi, melainkan perbaikan validitas. Jangan mengharapkan gain besar.

**Kriteria selesai.**

- Tidak ada `ROAD_ID` yang muncul di train dan validation internal pada fold yang sama.
- Seed dan jumlah epoch terbaik dicatat di metadata model.

### P1-3. Ensemble dan calibration dengan nested validation

**Bukti awal.**

| Strategi | OOF MAE | Test MAE |
|---|---:|---:|
| RF | 5,707 | 3,841 |
| XGB | 4,482 | 2,926 |
| ANN | 4,314 | 4,800 |
| Equal ensemble | 4,062 | 2,876 |
| XGB + ANN | 3,617 | 2,923 |
| NNLS OOF | 3,500 | 2,900 |
| Ensemble + isotonic | 3,563 | 2,262 |
| Ensemble + no-distress override | 3,902 | 2,507 |

**Tindakan.**

- Bobot ensemble (NNLS/grid) harus di-fit **di dalam outer training fold**, bukan pada seluruh OOF yang juga dipakai memilih model.
- Isotonic calibration juga harus di-fit di dalam outer fold. Jangan fit pada OOF penuh lalu evaluasi pada test yang sama tanpa menyadari optimismenya.
- Bandingkan tiga kandidat: XGB tunggal, XGB+ANN, ensemble tiga model. Pilih dengan repeated splits.
- Jika calibration dipakai, simpan objek calibrator sebagai artefak (misalnya `joblib`) dan terapkan pada inference.

**Kriteria selesai.**

- Ensemble/calibration dievaluasi dengan nested CV.
- Ada perbandingan tanpa dan dengan calibration pada repeated splits.
- Tidak ada calibrator yang di-fit pada test.

### P1-4. Metrik yang lebih informatif

Tambahkan ke laporan:

| Metrik | Alasan |
|---|---|
| MAE/RMSE/R² per jalan | Menunjukkan model mana yang buruk di jalan tertentu |
| MAE per bin PCI (0–20, …, 100) | Menemukan plateau dan tail |
| MAE per kategori kondisi (Failed…Good) | Relevan untuk pelaporan teknis |
| Bias signed | Mendeteksi under/overprediction sistematis |
| MAE pada baris no-distress | Mengukur plateau secara langsung |
| Proporsi prediksi di luar [0,100] | Validasi post-processing |
| Calibration slope/intercept | Mengukur reliabilitas |
| Cluster bootstrap per jalan | CI yang menghormati korelasi dalam jalan |

**Kriteria selesai.**

- Laporan tidak hanya memuat satu angka MAE.
- Setiap klaim "lebih baik" disertai CI atau uji berpasangan.

---

## 5. P2 — Reproducibility dan konsistensi

### P2-1. Jalankan ulang notebook end-to-end

**Masalah.** Metadata notebook 2026-11-19, artefak 2026-12-03, dan konten berubah di commit `1622de8`. Output tersimpan belum tentu mencerminkan kode terbaru.

**Tindakan.**

- Jalankan ulang dari kernel bersih di virtual environment proyek.
- Hapus output lama sebelum eksekusi agar tidak ada sel yang tertinggal.
- Simpan versi paket dan timestamp di `meta.json`.
- Pastikan urutan sel tidak bergantung pada state tersembunyi.

**Kriteria selesai.**

- Notebook berjalan dari atas ke bawah tanpa error.
- Output metrik sama dengan artefak JSON/CSV.
- Tidak ada output lama yang tertinggal.

### P2-2. SHAP pada model final

- Jika model final XGB, jalankan Tree SHAP pada XGB.
- Jika ensemble, jelaskan SHAP dijalankan pada komponen mana dan bagaimana kontribusinya digabung.
- Jangan memakai SHAP ANN untuk mengklaim perilaku model XGB.
- Laporkan baseline "tanpa distress" dan bandingkan dengan prediksi 100.

### P2-3. Satukan skema evaluasi

- `save_eval_inputs` menulis `format_version` 1, lalu `save_cv_outputs` meng-upgrade ke 2.
- Tetapkan satu versi (misalnya 3) yang mencakup CV, test, per-road, per-bin, dan metadata post-processing.
- Tambahkan validator yang menolak file dengan versi tidak dikenal.

---

## 6. Rencana implementasi bertahap

| Fase | Estimasi | Pekerjaan | Deliverable |
|---|---|---|---|
| 0 | 1 hari | P0-2, P0-3, P0-1 | Skema metrik, checksum, laporan CV ber-CI |
| 1 | 2–3 hari | P1-1 opsi A, P1-2 | ANN dengan no-distress + group early stopping |
| 2 | 2–3 hari | P0-4, P1-4 | Repeated group splits + metrik per jalan/bin |
| 3 | 2–3 hari | P1-3 | Ensemble/calibration dengan nested CV |
| 4 | 1–2 hari | P2-1, P2-2 | Notebook dan SHAP final |

Urutan ini sengaja menunda ensemble sampai pengukuran dan plateau beres. Ensemble di atas model yang belum stabil hanya menutupi masalah.

---

## 7. Kriteria penerimaan keseluruhan

- [ ] Dataset kanonis + `sha256` tercatat.
- [ ] Semua model punya metrik CV **dan** test yang tersimpan.
- [ ] Pemilihan model memakai repeated group splits dan CI, bukan satu split.
- [ ] ANN tidak lagi underprediksi ekstrem di PCI=100 (MAE ≤ 1,0; max pred ≥ 99 pada no-distress).
- [ ] Tidak ada `ROAD_ID` yang bocor antar train/validation internal.
- [ ] Ensemble/calibration divalidasi nested.
- [ ] Laporan memuat MAE per jalan, per bin, dan cluster bootstrap.
- [ ] Notebook berjalan bersih dan SHAP memakai model final.
- [ ] Split lama tetap utuh; eksperimen baru memakai tag baru.

---

## 8. Template pelaporan hasil

```text
Dataset        : pci-ml-26.xlsx (sha256: ...)
Split          : repeated group 10x80/20, stratified by road-mean PCI
Inner CV       : GroupKFold 5
Model          : ...
Post-processing: no-distress override / calibration (ya/tidak)

CV MAE         : x.xx ± x.xx (95% CI x.xx–x.xx)
Test MAE       : x.xx (cluster bootstrap 95% CI x.xx–x.xx)
Test RMSE/R²   : x.xx / x.xx
MAE @ PCI=100  : x.xx
Max pred       : x.xx
Per-road MAE   : R002 x.xx | R003 x.xx | ...
Per-bin MAE    : 0–20 x.xx | ... | 100 x.xx
Keputusan      : ...
Alasan         : ...
```

---

## 9. Risiko dan mitigasi

| Risiko | Mitigasi |
|---|---|
| Aturan no-distress dianggap "menghafal label" | Turunkan dari definisi PCI, validasi per fold, laporkan dengan/tanpa aturan |
| Isotonic calibration overfit OOF | Fit di dalam outer fold; bandingkan dengan calibrator sederhana (linear/Platt) |
| Split baru tidak sebanding dengan hasil lama | Simpan tag lama; jalankan baseline lama pada split baru |
| 34 jalan terlalu kecil untuk CI sempit | Laporkan CI lebar secara jujur; jangan mengklaim perbedaan kecil |
| ANN tidak stabil antar seed | Latih beberapa seed, laporkan mean ± sd; gunakan group-aware validation |
| Ensemble menutupi plateau | Perbaiki plateau dulu, baru ensemble; bandingkan komponen tunggal |
| Notebook dan artefak kembali tidak sinkron | Jadikan eksekusi notebook + validasi metrik sebagai langkah wajib di akhir |

---

## 10. Peta perubahan file

| File | Perubahan yang disarankan |
|---|---|
| `src/pci_ml/data.py` | Opsi split stratifikasi per kategori jalan; `NO_DISTRESS`; `sha256` di meta; dokumentasi gap |
| `src/pci_ml/ann.py` | Group-aware early stopping; opsi target transform / plateau loss; simpan epoch & seed |
| `src/pci_ml/model.py` | Repeated group CV; bootstrap per jalan; metrik per bin/kelas; aturan tie yang eksplisit |
| `src/pci_ml/evaluation.py` | Persist metrik test/per-road/per-bin; satu `format_version`; hook post-processing |
| `src/pci_ml/plots.py` | Plot MAE per bin dan per jalan; plot plateau |
| `src/pci_ml/shap.py` | Pastikan berjalan pada model final; dukung XGB/ensemble |
| `pci-ml-26.ipynb` | Pemilihan model robust; jalankan ulang; tampilkan CI; SHAP final |
| `catatan/*.md` | Perbarui dokumen ini dan audit setelah implementasi |

---

## 11. Keputusan yang disarankan sekarang

1. **Gunakan XGBoost sebagai single model default sementara.** Alasannya: paling stabil di repeated splits (11/20), menang di 6/7 jalan test, tetap terbaik setelah reweighting (3,590), dan menangani plateau 100 secara alami.
2. **Jangan mengklaim ANN lebih baik dari XGB.** CV menunjukkan tie (p = 0,594); test menunjukkan ANN kalah karena plateau.
3. **Perbaiki ANN sebelum memakai ensemble.** Ensemble XGB+ANN memang menjanjikan, tetapi komponen ANN yang underprediksi 100 akan membawa bias ke ensemble.
4. **Validasi semua klaim baru dengan repeated group splits.** Test 7 jalan saat ini hanya boleh menjadi studi kasus, bukan bukti generalisasi.
5. **Pertahankan split lama sebagai baseline.** Buat tag baru untuk protokol baru; jangan menimpa artefak yang sudah dilaporkan.

---

## 12. Ringkasan satu paragraf

Akar masalahnya bukan kebocoran data, melainkan kombinasi **test yang kebetulan didominasi jalan baik** dan **ANN yang sistematis gagal di PCI=100**. Perbaikan yang paling murah dan berdampak adalah indikator/post-processing no-distress untuk ANN (test MAE 4,800 → 3,674), diikuti group-aware early stopping dan protokol repeated group splits. Perbaikan yang paling penting untuk kredibilitas adalah berhenti memilih model dari satu angka CV: laporkan SE/CI, perlakukan ANN–XGB sebagai tie, dan simpan metrik test ke artefak. Setelah itu, ensemble/calibration dapat diuji dengan nested CV, dan XGB tetap menjadi pilihan tunggal paling robust sampai ANN terbukti stabil di plafon 100.