# Pipeline End-to-End: Repeated Stratified Group CV (80/20)

Dokumen ini menjelaskan cara menjalankan pipeline prediksi PCI dari **nol artefak** sampai evaluasi akhir dan interpretasi SHAP, memakai protokol **5-fold × 10-repeat stratified group cross-validation** dengan pengelompokan per `ROAD_ID`.

Dokumen pendamping:

- `catatan/audit-cv-vs-test.md` — temuan mengapa ranking CV dan test bisa berbeda.
- `catatan/rekomendasi-perbaikan.md` — keputusan desain dan kriteria penerimaan.
- `catatan/pipeline-notebook.md` — penjelasan naratif notebook (perhatikan banner protokol di bagian atas).

---

## 1. Batas lingkup dan prinsip

1. **Split tetap 80/20.** Tidak ada split 75/25. Parameter split tetap:
   ```python
   {"n_seed": 100, "test_size": 0.2, "share_tol": 0.01, "pci_min": 0}
   ```
   Tag split: `n100_t0.2_s0.01_p0`.
2. **Test holdout tidak boleh berubah.** Test berisi 238 baris / 7 jalan dan **hanya dipakai untuk evaluasi akhir**, bukan untuk tuning atau pemilihan model.
3. **Pemilihan model hanya dari CV.** Dasar: mean MAE per repeat. Model dalam 1-SE band dianggap seri; tie-break mean RMSE, lalu jumlah kemenangan repeat.
4. **Grouping per jalan.** Satu `ROAD_ID` tidak pernah muncul di train dan validasi pada fold yang sama. Splitter tidak memakai `StratifiedGroupKFold` scikit-learn karena pada dataset ini `random_state` tidak menghasilkan partisi berbeda (sort stabil pada nilai grup yang unik).
5. **Resumable.** Setiap fold disimpan sebagai checkpoint. Pipeline berhenti hanya di antara fold, menulis `state.json`, lalu bisa dilanjutkan dengan `--resume`.

---

## 2. Hasil run 4 Desember 2026

Run penuh dengan perintah target:

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage all --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --time-budget-hours 2 --resume
```

Status: **complete**, 150/150 fold, 10/10 repeat per model, elapsed **428 detik** (7 menit 8 detik) dengan 1 thread.

| Model | CV MAE (mean ± SD) | CV RMSE | CV R² | Menang repeat | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **4.466 ± 0.148** | **7.482** | **0.903** | 5/10 | **2.785** | **4.764** | **0.963** |
| ANN | 4.679 ± 0.370 | 7.427 | 0.904 | 5/10 | 4.800 | 6.052 | 0.940 |
| Random Forest | 5.839 ± 0.127 | 9.005 | 0.860 | 0/10 | 3.853 | 6.100 | 0.939 |

Keputusan: **XGBoost** menang tanpa tie-break. 1-SE band = 4.513; XGBoost (4.466) berada di bawah band, ANN (4.679) di luar band. Test tidak dipakai untuk memilih.

Catatan penting: run ini **tidak berhenti karena budget**. Dengan hyperparameter yang dipakai ulang, satu fold hanya butuh sekitar 1–8 detik, sehingga 150 fold selesai jauh sebelum 2 jam. Budget tetap diperiksa di antara fold dan akan menghentikan pipeline dengan rapi jika suatu saat runtime membesar.

---

## 3. Struktur artefak

```
pci-ml/
├── datasets/
│   ├── pci-ml-26.xlsx
│   └── pci-ml-26/n100_t0.2_s0.01_p0/
│       ├── train.csv          # 939 baris / 27 jalan
│       ├── test.csv           # 238 baris / 7 jalan (holdout)
│       └── meta.json          # seed 39, daftar 59 fitur
├── models/pci-ml-26_n100_t0.2_s0.01_p0/
│   ├── pci-ml-26_rf.joblib                # final model
│   ├── pci-ml-26_xgb.ubj
│   ├── pci-ml-26_ann.pt
│   ├── pci-ml-26_*_eval.json              # hyperparameter + tuning OOF (input mode reuse)
│   ├── pci-ml-26_*_cv_predictions.csv     # OOF single-CV lama (legacy)
│   ├── repeated_cv/
│   │   ├── config.json
│   │   ├── state.json
│   │   ├── summary.json
│   │   ├── folds.csv
│   │   ├── rf/
│   │   │   ├── summary.json
│   │   │   ├── repeats.csv
│   │   │   ├── folds.csv
│   │   │   ├── oof_repeat_01.csv ... oof_repeat_10.csv
│   │   │   └── folds/repeat_01_fold_01.json ... (50 JSON + 50 CSV)
│   │   ├── xgb/  (struktur sama)
│   │   └── ann/  (struktur sama)
│   ├── repeated_cv_smoke/                 # hasil smoke test, bukan hasil final
│   └── legacy_single_cv/                  # backup artefak protokol lama
├── outputs/pci-ml-26_n100_t0.2_s0.01_p0/
│   ├── figures/
│   │   ├── 01_distribusi_jenis_kerusakan.png
│   │   ├── 03_performa_repeated_cv_rf.png
│   │   ├── 04_performa_repeated_cv_xgb.png
│   │   ├── 05_performa_repeated_cv_ann.png
│   │   ├── 06_shap_distress_type_importance_xgb.png
│   │   └── legacy_single_cv/              # backup figur lama
│   ├── predictions/
│   │   ├── pci-ml-26_rf_test_predictions.csv
│   │   ├── pci-ml-26_xgb_test_predictions.csv
│   │   └── pci-ml-26_ann_test_predictions.csv
│   └── shap/                              # tabel & metadata SHAP
├── logs/
└── pci-ml-26.ipynb
```

---

## 4. Prasyarat

- Windows + PowerShell (perintah di dokumen ini memakai PowerShell).
- Python 3.12 dan virtual environment proyek:

  ```powershell
  uv sync
  # atau, jika .venv sudah ada:
  .venv\Scripts\python.exe --version
  ```

- File data mentah: `datasets/pci-ml-26.xlsx`.
- Jalankan semua perintah dari root proyek `pci-ml`.

---

## 5. Alur dari nol artefak

### Langkah 0 — Tentukan titik awal

Untuk benar-benar mulai dari nol:

```powershell
# Hapus artefak turunan; data mentah TIDAK dihapus.
Remove-Item -Recurse -Force models, outputs, logs -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force datasets/pci-ml-26/n100_t0.2_s0.01_p0 -ErrorAction SilentlyContinue
```

> Jangan hapus `datasets/pci-ml-26.xlsx`.
>
> Jika hanya ingin mengulang CV tanpa menyentuh split/test, cukup hapus `models/.../repeated_cv` dan biarkan `datasets/...` apa adanya.

### Langkah 1 — Buat split 80/20 (stage split)

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage split
```

Perilaku:

- Jika `train.csv`, `test.csv`, dan `meta.json` sudah ada, split **dipakai ulang** dan tidak ditulis ulang.
- Jika belum ada, split dibuat dari data mentah dengan kriteria 80/20, tanpa fitur yang hanya muncul di test, dan test memuat minimal satu jalan PCI = 0.
- Hasil yang diharapkan: seed 39, 939 train / 238 test, 59 fitur.

Verifikasi:

```powershell
.venv\Scripts\python.exe -c "import json; m=json.load(open('datasets/pci-ml-26/n100_t0.2_s0.01_p0/meta.json')); print(m['seed'], m['n_train'], m['n_test'], len(m['features']))"
# 39 939 238 59
```

### Langkah 2 — Siapkan hyperparameter

Ada dua jalur.

**Jalur A — mode `reuse` (dipakai pada run ini).** Gunakan `best_params` dari `*_eval.json`. Jalur ini cepat dan menjaga hyperparameter yang sudah dituning.

```powershell
# Cek bahwa eval JSON tersedia
Get-ChildItem models/pci-ml-26_n100_t0.2_s0.01_p0/*_eval.json
```

**Jalur B — mode `tune-stratified` (benar-benar tanpa `*_eval.json`).** Pipeline memakai ruang pencarian bawaan, menuning sekali memakai fold repeat 1, lalu menyimpan `tuned_params.json` per model. Jalankan ketiga model dalam satu perintah agar `config_hash` konsisten.

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage cv --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --mode tune-stratified --tune-iter 20 --fresh
```

Catatan:

- Tuning ANN bisa memakan belasan menit pada CPU 1 thread. Tuning tidak di-checkpoint per kandidat; jika proses mati saat tuning, tuning model tersebut diulang.
- Setelah tuning selesai, jalankan stage final secara terpisah (Langkah 5), atau ulangi `--stage all --mode tune-stratified --resume` (hasil tuning dibaca dari `tuned_params.json`). Jangan beralih ke `--mode reuse` selama `*_eval.json` belum ada.
- Jangan memecah `--models` menjadi beberapa invocation `--stage cv` dengan `--resume`, karena daftar model termasuk dalam `config_hash`. Jika ingin menambah model, gunakan `--fresh` (CV diulang) atau selesaikan semua model dalam satu invocation.

### Langkah 3 — Smoke test (wajib sebelum run panjang)

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --smoke --models rf --repeats 1 --folds 5 --threads 1 --fresh
```

Smoke test:

- menulis ke `models/.../repeated_cv_smoke/`,
- menulis figur `outputs/.../figures/smoke_03_performa_repeated_cv_rf.png`,
- tidak menulis model final dan tidak mengevaluasi test.

Jika smoke test lolos, lanjut ke run penuh.

### Langkah 4 — Repeated CV penuh

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage all --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --time-budget-hours 2 --resume
```

Yang terjadi:

1. Split dimuat ulang.
2. 5 fold × 10 repeat dibuat secara deterministik dari seed 42.
3. Untuk setiap model, setiap repeat, setiap fold: fit pada train fold, prediksi fold validasi, simpan checkpoint.
4. Setelah semua fold suatu model selesai, OOF per repeat dirakit, metrik dihitung, dan figur dibuat.
5. Setelah ketiga model selesai, ranking 1-SE dihitung.
6. Stage final: latih ulang tiap model pada seluruh train, prediksi test, simpan model dan prediksi test.
7. `state.json` dan `summary.json` diperbarui.

> `--stage all` menjalankan CV lalu final. Jika hanya ingin CV: `--stage cv`. Jika CV sudah selesai dan hanya ingin final: `--stage final`.

### Langkah 5 — Final fit dan evaluasi test (bila belum)

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage final --models rf,xgb,ann --threads 1 --resume
```

Stage ini:

- membackup artefak single-CV lama ke `legacy_single_cv/` (sekali),
- melatih model final pada seluruh train,
- menyimpan model ke path standar,
- memprediksi test dan menyimpan `*_test_predictions.csv`,
- menambahkan blok `test` ke `summary.json` tiap model dan top-level `summary.json`.

Model yang sudah punya `test` + model final + prediksi test akan dilewati, sehingga aman dijalankan berulang.

### Langkah 6 — Jalankan notebook

Buka `pci-ml-26.ipynb`, lalu **Run All** dari atas ke bawah. Notebook sekarang **membaca artefak**, bukan menuning ulang:

- `RUN_CV_IN_NOTEBOOK = False` secara default.
- Cell 4: konfigurasi `CV_FOLDS=5`, `CV_REPEATS=10`, `CV_SEED=42`.
- Cell 9: memakai split yang sudah ada; tidak menimpa test holdout.
- Cell 11: memuat split dan `summary.json` repeated CV.
- Cell 13/15/17: satu baris status, satu baris metrik CV, tabel hyperparameter, satu figur, dan path artefak per model.
- Cell 19: ranking repeated CV + tabel perbandingan (termasuk test sebagai laporan).
- Cell 21: SHAP pada model terbaik.

Jika ingin menjalankan pipeline dari notebook, ubah `RUN_CV_IN_NOTEBOOK = True` di cell 4. Pipeline tetap menulis ke folder yang sama dan tetap resumable.

### Langkah 7 — Verifikasi

```powershell
.venv\Scripts\python.exe -c @"
import json
from pathlib import Path
base = Path('models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv')
top = json.load(open(base/'summary.json', encoding='utf-8'))
state = json.load(open(base/'state.json', encoding='utf-8'))
print('status', top['status'], 'winner', top['winner'])
print('folds', state['completed_folds'], '/', state['total_folds'])
for m in ('rf', 'xgb', 'ann'):
    d = base/m
    print(m, 'fold_json', len(list((d/'folds').glob('*.json'))),
          'oof', len(list(d.glob('oof_repeat_*.csv'))))
"@
```

Harapan:

- `status complete`, `winner xgb`
- `completed_folds 150 / 150`
- tiap model: 50 fold JSON, 50 fold CSV, 10 OOF
- 3 file test prediction di `outputs/.../predictions/`
- 3 figur `0{3,4,5}_performa_repeated_cv_*.png`
- tidak ada jalan yang muncul di dua fold pada repeat yang sama (dijamin `_validate_repeats`)

---

## 6. Opsi CLI

| Opsi | Default | Keterangan |
|---|---|---|
| `--dataset` | `pci-ml-26.xlsx` | Nama file di `datasets/` |
| `--n-seed`, `--test-size`, `--share-tol`, `--pci-min` | 100, 0.2, 0.01, 0 | Parameter split; jangan ubah untuk protokol 80/20 |
| `--models` | `rf,xgb,ann` | Daftar model |
| `--folds` | 5 | Jumlah fold per repeat |
| `--repeats` | 10 | Jumlah repeat |
| `--seed` | 42 | Seed splitter dan model fold |
| `--threads` | 1 | Thread RF/XGB/Torch |
| `--stage` | `all` | `split`, `cv`, `final`, `all` |
| `--mode` | `reuse` | `reuse` atau `tune-stratified` |
| `--tune-iter` | 20 | Jumlah kandidat saat `tune-stratified` |
| `--resume` / `--no-resume` | `--resume` | `--resume` melewati fold/model yang selesai; `--no-resume` memaksa hitung ulang |
| `--fresh` | mati | Hapus folder repeated CV sebelum stage CV |
| `--smoke` | mati | 1 model, 1 repeat, folder `repeated_cv_smoke` |
| `--time-budget-hours` | tanpa batas | Stop rapi di antara fold |
| `--log-level` | `INFO` | Level logging |

---

## 7. Skema artefak penting

### `config.json`

Berisi `config_hash`, split params, daftar model, folds/repeats/seed, bin PCI, hash hyperparameter, jumlah train/test. Jika argumen berubah, hash berubah dan pipeline menolak melanjutkan sampai argumen dikembalikan atau `--fresh` dipakai.

### `state.json`

Contoh status selesai:

```json
{
  "status": "complete",
  "mode": "final",
  "completed_folds": 150,
  "total_folds": 150,
  "completed_by_model": {"rf": 50, "xgb": 50, "ann": 50},
  "stop_reason": null,
  "last_fold": "ann/repeat_10/fold_05",
  "next_fold": null,
  "elapsed_seconds": 428.0
}
```

Jika budget habis: `status="paused"`, `stop_reason="time_budget"`, `next_fold` menunjuk fold berikutnya.

### `summary.json` per model

Berisi `aggregate` (mean MAE, SD, SE, CI95, mean RMSE, mean R², wins), `repeats` (metrik tiap repeat), `per_bin`, `per_road`, `params`, `search_space`, `test`, dan `artifacts`.

### Checkpoint fold

- `folds/repeat_XX_fold_YY.json`: metrik fold, daftar jalan valid, jumlah baris, `config_hash`, durasi fit.
- `folds/repeat_XX_fold_YY.csv`: prediksi per baris (`row_index`, `road_id`, `actual`, `predicted`, `residual`, `repeat`, `fold`).

Fold dianggap selesai hanya jika JSON ada dan `config_hash` cocok. CSV tanpa JSON akan diulang.

---

## 8. Protokol splitter

- Setiap repeat mempartisi **seluruh jalan** ke 5 fold; setiap jalan menjadi validasi tepat satu kali per repeat.
- Inisialisasi: jalan diacak, lalu dimasukkan ke fold dengan jumlah baris terkecil.
- Local search: swap dua jalan atau pindahkan satu jalan, dengan loss:

  ```
  L = Σ_k Σ_b ((C[k,b] - T[b]) / T[b])²
      + 10 · Σ_k ((N[k] - T_n) / T_n)²
  ```

  `C[k,b]` = jumlah baris bin PCI b di fold k; `T[b]` = target per fold; `N[k]` = jumlah baris fold k; `T_n` = total baris / 5. Bobot ukuran fold `λ=10`.
- Repeat dipaksa berbeda dengan membandingkan himpunan jalan validasi; maksimal 5 percobaan per repeat.
- Pada dataset ini, ukuran fold 176–205 baris (mean 187.8, SD 7.5), 4–8 jalan per fold.
- Jumlah PCI=100 per fold berkisar 4–47. Satu fold selalu memuat `R005` (85 baris, 47 di antaranya PCI=100), sehingga target 16.4 per fold tidak mungkin dicapai persis. Ini keterbatasan komposisi data, bukan bug splitter.

---

## 9. Pemulihan (recovery matrix)

| Gejala | Penyebab | Tindakan |
|---|---|---|
| `state.json` `paused`, `stop_reason=time_budget` | Budget habis di antara fold | Jalankan perintah yang sama dengan `--resume`; tambah `--time-budget-hours` bila perlu |
| Proses mati di tengah fold | Listrik/CPU/terminal | Ulangi perintah; fold yang belum punya JSON diulang, fold selesai dilewati |
| `Config repeated CV berubah` | Args/model/repeats berbeda | Kembalikan args semula, atau `--fresh` untuk mengulang CV (split/test tidak tersentuh) |
| `Input evaluasi tidak ditemukan` | Tidak ada `*_eval.json` dan mode `reuse` | Pakai `--mode tune-stratified`, atau sediakan eval JSON |
| `Summary ... belum ada` saat `--stage final` | CV belum selesai | `--stage cv --resume` lalu `--stage final` |
| `summary.json` korup | Tulisan terputus | Hapus summary model yang korup, lalu `--stage cv --resume` untuk merakit ulang dari fold |
| Figur hilang | File dihapus | Hapus summary model terkait, lalu `--stage cv --resume` (merakit ulang + plot) |
| Notebook gagal memuat summary | Pipeline belum dijalankan | Jalankan `--stage all` atau `--stage cv` |
| Ingin mengulang test untuk satu model | Ingin evaluasi ulang | Hapus model final + `*_test_predictions.csv` + blok `test` di summary model, lalu `--stage final --models <model>` |
| Ingin mengulang semua dari nol | Reset total | Hapus `models`, `outputs`, `logs`, dan folder split; ulangi Langkah 1–7 |

---

## 10. Runtime dan budget

- Pada run ini, `--threads 1` sudah cukup: 150 fold + 3 final fit = 428 detik.
- Perkiraan kasar per fold: RF ~1.5 s, XGB ~0.9 s, ANN ~5–15 s (group-aware early stopping).
- Budget diperiksa **sebelum** memulai fold. Fold yang sedang berjalan tidak dipotong.
- Jika budget habis saat stage final, stage final juga berhenti di antara model dan menulis `next_stage_model`.

---

## 11. Perintah ringkas

```powershell
# 1) split
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage split

# 2) smoke
.venv\Scripts\python.exe -m pci_ml.repeated_cv --smoke --models rf --fresh

# 3) CV + final (mode cepat, eval JSON tersedia)
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage all --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --time-budget-hours 2 --resume

# 4) hanya final
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage final --models rf,xgb,ann --threads 1 --resume

# 5) dari nol tanpa eval JSON
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage cv --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --mode tune-stratified --tune-iter 20 --fresh
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage final --models rf,xgb,ann --threads 1 --resume
```

---

## 12. File kode utama

| File | Peran |
|---|---|
| `src/pci_ml/cv.py` | Splitter repeated stratified group, agregasi metrik, per-bin/per-road, ranking 1-SE |
| `src/pci_ml/repeated_cv.py` | CLI, checkpoint, resume, budget, final fit, logging |
| `src/pci_ml/ann.py` | `train_ann` menerima `groups` untuk early stopping level jalan |
| `src/pci_ml/evaluation.py` | Path dan IO artefak repeated CV, atomic JSON |
| `src/pci_ml/plots.py` | `plot_repeated_cv` (MAE per repeat + OOF repeat median) |
| `src/pci_ml/ui.py` | Baris metrik, tabel perbandingan, ringkasan seleksi |
| `pci-ml-26.ipynb` | Pembacaan artefak, tabel, figur, ranking, SHAP |