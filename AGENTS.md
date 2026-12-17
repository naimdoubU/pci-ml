# AGENTS.md

Panduan kerja untuk agen AI yang bekerja di repositori `pci-ml`.

## 1. Gambaran Umum Proyek

Repositori ini berisi pipeline *machine learning* tabular untuk memprediksi nilai *Pavement Condition Index* (PCI, skala `0–100`, standar ASTM D6433) per segmen jalan menggunakan skema *Repeated Stratified Group Cross-Validation* berbasis ruas jalan (`ROAD_ID`) serta interpretasi SHAP.

- **Model yang dievaluasi:** Random Forest (`rf`), XGBoost (`xgb`), dan *Artificial Neural Network* berbasis PyTorch CPU (`ann`).
- **Lingkungan:** Python `3.12` (`.python-version`: `3.12.16`), dikelola dengan `uv` (`uv_build`), serta sumber paket `pytorch-cpu` di `pyproject.toml`.
- **Bahasa repositori:** Bahasa Indonesia untuk dokumentasi, komentar kode, tampilan notebook, dan pesan CLI.

## 2. Perintah Penting

Jalankan perintah dari root repositori (`C:\Users\Naim\pci-ml`):

```powershell
# Pasang / sinkronkan dependensi
uv sync

# Jalankan pipeline lengkap dengan konfigurasi default
uv run pci-ml

# Lihat seluruh opsi CLI
uv run pci-ml --help

# Paksa regenerasi seluruh artefak untuk konfigurasi terkait
uv run pci-ml --force

# Jalankan dengan dataset lain di folder datasets/
uv run pci-ml --dataset <nama-file.xlsx>

# Alternatif pemanggilan modul langsung
uv run python -m pci_ml.repeated_cv

# Audit dependensi (konfigurasi di [tool.deptry] pada pyproject.toml)
uv run deptry .
```

- **Catatan testing:** Belum ada suite *unit test* (`pytest` tidak terpasang). Untuk memverifikasi perubahan kode, gunakan `uv run deptry .`, pengecekan import/skrip verifikasi terarah, atau jalankan `uv run pci-ml` dengan parameter/tag terpisah agar artefak produksi di `outputs/` tidak tertimpa secara tidak sengaja.

## 3. Struktur Proyek & Modul Utama

```text
pci-ml/
├── src/pci_ml/
│   ├── data.py           # Muat Excel, normalisasi kode ASTM (1L–19H, 12), cleaning, density, fitur agregat, DataSplit
│   ├── cv.py             # Splitter local-search per ROAD_ID (tanpa StratifiedGroupKFold), metrik, 1-SE ranking
│   ├── repeated_cv.py    # Orkestrator CLI & notebook, PipelineConfig, DEFAULT_SEARCH_SPACES, stage_artifacts, lock
│   ├── paths.py          # Sumber tunggal seluruh path datasets/ dan outputs/
│   ├── random_forest.py  # Konstruksi, tuning, simpan/muat (.joblib), dan prediksi RF
│   ├── xgboost.py        # Konstruksi, tuning, simpan/muat (.ubj), dan prediksi XGBoost
│   ├── ann.py            # ANNRegressor (PyTorch CPU), standardisasi fitur/target dalam model, early stopping, .pt
│   ├── shap.py           # TreeExplainer (RF/XGB) & DeepExplainer (ANN), agregasi 19 jenis kerusakan & fitur agregat
│   ├── plots.py          # Plot distribusi train/test, MAE per repeat, dan scatter OOF
│   └── ui.py             # Helper tabel HTML & ringkasan tampilan untuk notebook
├── datasets/             # Data sumber (.xlsx): pci-ml-26.xlsx (input pipeline), MASTER-PCI-ML26.xlsx, dataset-demo/
├── outputs/              # Artefak per <dataset_stem>/<split_tag>/<cv_tag>/{split,rf,xgb,ann,shap}
├── docs/                 # Dokumentasi teknis: dataset.md, pipeline.md, results.md
├── catatan/              # Catatan kerja dan handoff revisi (mis. handoff-revisi-t26.md)
├── pci-ml.ipynb          # Notebook eksekusi pipeline bertahap (memanggil fungsi dari pci_ml)
├── predict.ipynb         # Notebook inferensi mandiri (Colab-ready, tanpa import pci_ml)
└── pyproject.toml        # Metadata proyek, entry point CLI, dependensi, dan konfigurasi deptry/uv
```

## 4. Alur Pipeline & Konfigurasi

Urutan tahap pada `STAGE_ORDER` di `src/pci_ml/repeated_cv.py`:

1. `split` — `ensure_split`: membersihkan data, mengubah kuantitas ke density (`quantity / SEGMENT_AREA`, clip `[0, 1]`), membentuk fitur agregat (`TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, `TOTAL_H`), lalu mencari seed pertama `GroupShuffleSplit` (`ROAD_ID`) yang lolos 3 syarat: proporsi uji `test_size ± share_tol`, tidak ada fitur yang hanya aktif di data uji, dan data uji memiliki `PCI <= pci_min`.
2. `rf`, `xgb`, `ann` — `run_model_stage`: membentuk/memuat fold `make_repeated_stratified_group_folds`, melakukan tuning (`ParameterSampler`, default `tune_iter=20`) pada fold repeat 1, menjalankan Repeated CV (`folds=5`, `repeats=10`, `seed=42`), lalu *final fit* pada seluruh data latih dan evaluasi pada data uji.
3. `compare` — `compare_stage`: memilih pemenang dari metrik CV (rata-rata MAE per repeat terendah dengan aturan *1-SE*; *tie-break* memakai `rmse_mean`, jumlah repeat menang `-wins`, lalu `MODEL_ORDER`).
4. `shap` — `shap_stage`: menjalankan SHAP pada data uji untuk model pemenang `compare` memakai baseline semua fitur bernilai `0` dan output model mentah (sebelum clipping `[0, 100]`).

Default `PipelineConfig`:
- `split_tag`: `n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}` → default `n100_t0.2_s0.01_p0`
- `cv_tag`: `f{folds}_r{repeats}_s{seed}_ti{tune_iter}` → default `f5_r10_s42_ti20`
- Argumen CLI yang didukung: `--dataset`, `--n-seed`, `--test-size`, `--share-tol`, `--pci-min`, `--folds`, `--repeats`, `--seed`, `--threads`, `--tune-iter`, `--force`.

## 5. Invarian & Aturan Kerja Penting

- **Anti *Data Leakage* & Isolasi Grup:**
  - Pembagian train/test, lipatan CV (`cv.py`), dan validasi *early stopping* ANN (`ann.py` saat `groups` diberikan) wajib berbasis ruas jalan (`ROAD_ID`).
  - Data uji (`test.csv`) tidak boleh dipakai untuk tuning, pemilihan hyperparameter, maupun penentuan model terbaik di `compare_stage`.
  - Jangan pernah menambahkan fitur berbasis *Deduct Value* (DV), TDV, atau CDV hasil kurva/rumus ASTM karena `PCI = 100 - max(CDV)` bersifat deterministik.
- **Single Source of Truth Path & Artefak:**
  - Semua lokasi berkas keluaran wajib lewat fungsi di `src/pci_ml/paths.py`.
  - Daftar kelengkapan artefak per stage hanya didefinisikan di `stage_artifacts()` (`repeated_cv.py`) dan `shap_artifact_paths()` (`shap.py`).
  - Pemeriksaan artefak hanya mengecek keberadaan file (bukan hash isi dataset). Jika isi dataset berubah dengan nama file sama, jalankan dengan `--force`.
  - `stage_run` dan `run_pipeline` memakai lock `.pipeline.lock` (`O_CREAT|O_EXCL`) dan menginvalidasi artefak hilir yang basi; jangan modifikasi `outputs/` manual saat pipeline berjalan.
- **Sinkronisasi Fitur, SHAP, dan `predict.ipynb`:**
  - Semua fitur hasil rekayasa wajib terdaftar di `ENGINEERED_FEATURES` (`src/pci_ml/data.py`) agar `_distress_groups()` di `src/pci_ml/shap.py` tetap mengelompokkan tepat 19 jenis kerusakan.
  - `pci-ml.ipynb` memanggil fungsi `ensure_stage` / `stage_run` dari `pci_ml.repeated_cv` — jangan duplikasi logika stage di notebook tersebut.
  - `predict.ipynb` **sengaja berdiri sendiri** (tidak mengimpor `pci_ml`) dan menyalin konstanta (`RAW_FEATURES`, `ENGINEERED_FEATURES`, `ASTM_DISTRESS_CODES`, `MODEL_SUFFIX`), prapemrosesan, serta kelas `ANNRegressor`. Jika prapemrosesan, skema fitur, arsitektur ANN, atau lokasi model di GitHub berubah, periksa dan sinkronkan `predict.ipynb` juga bila diminta/relevan.
- **Reproduksibilitas:**
  - Pertahankan seed deterministik dan `torch.set_num_threads(1)` pada tahap tuning, CV, dan final fit agar hasil CLI dan `pci-ml.ipynb` identik.
  - `predict_*` di seluruh modul model selalu membatasi keluaran akhir pada rentang fisik PCI `[0.0, 100.0]`.
- **Kebersihan Git & Ruang Kerja:**
  - Jangan jalankan `git commit`, `git push`, atau menghapus file di `catatan/` maupun `outputs/` tanpa perintah eksplisit pengguna.
  - Jika mengerjakan tugas revisi yang merujuk ke catatan serah-terima (mis. `catatan/handoff-revisi-t26.md`), baca berkas tersebut sebelum merancang perubahan.
