# Rencana Refaktor Pipeline `pci-ml`

Dokumen ini merangkum rencana refaktor arsitektur *entry point*, struktur direktori output, sistem tag konfigurasi, dan mekanisme eksekusi/caching artefak untuk CLI dan notebook (`pci-ml-26.ipynb`).

---

## 1. Ringkasan Tujuan Refaktor

1. **Kesetaraan Entry Point (CLI & Notebook):** CLI (`uv run pci-ml`) dan notebook (`pci-ml-26.ipynb`) berfungsi sebagai *entry point* setara yang memanggil logika pipeline yang sama di `src/pci_ml/`.
2. **Konfigurasi CLI:** Menjalankan CLI tanpa argumen menggunakan `PipelineConfig` default; konfigurasi kustom tetap menggunakan argumen CLI yang sudah tersedia. Setiap run selalu mencakup seluruh model (`rf`, `xgb`, `ann`).
3. **Output Tunggal & Identik:** Menghapus pemisahan `notebook_output/`. CLI dan notebook membaca serta menulis ke direktori output yang sama persis.
4. **Konsolidasi Folder Output:** Dataset mentah tetap di `datasets/`, folder `models/` di root dihilangkan, dan seluruh artefak hasil (split data, model, repeated CV, prediksi, figur, SHAP) dikonsolidasikan ke dalam `outputs/`.
5. **Tag Konfigurasi Unik & Eliminasi Manifest/Fingerprint:** Menghapus `manifest.json` dan sistem *fingerprint* SHA-256. Keunikan konfigurasi direpresentasikan langsung oleh struktur path:
   `outputs/<dataset_stem>/<tag-config-split-data>/<tag-config-repeated-cv>/`
6. **Perilaku CLI (Overwrite):** Menjalankan CLI selalu mengeksekusi pipeline untuk konfigurasi yang diberikan dan menimpa (*overwrite*) artefak pada direktori tag yang sama persis.
7. **Perilaku Notebook (Check & Load / Run):** Menjalankan notebook memeriksa keberadaan artefak berdasarkan `CONFIG` di notebook. Jika artefak lengkap tersedia, notebook hanya memuat (*load*) hasil tanpa melatih ulang; jika belum tersedia, notebook menjalankan pipeline dengan `CONFIG` tersebut.
8. **Tanggung Jawab Konsistensi:** Konsistensi antara konfigurasi CLI, `CONFIG` di notebook, dan perubahan isi dataset mentah menjadi tanggung jawab user (tanpa validasi hash/fingerprint otomatis).

---

## 2. Perubahan Struktur Direktori Output

### Struktur Saat Ini
- `datasets/<stem>/<tag>/` → `train.csv`, `test.csv`, `meta.json` (bercampur dengan `.xlsx` mentah)
- `models/<stem>_<tag>/` → model final + `repeated_cv/`
- `outputs/<stem>_<tag>/` → `figures/`, `predictions/`, `shap/`, `manifest.json`
- `notebook_output/` → duplikasi seluruh struktur di atas khusus untuk notebook

### Struktur Target (Contoh Config Default)
Menggunakan pengelompokan **berbasis model/stage** dan menghilangkan prefix nama dataset pada nama file hasil:

```text
datasets/
  pci-ml-26.xlsx                        # Hanya dataset mentah (.xlsx)
  MASTER-PCI-ML26.xlsx

outputs/
  pci-ml-26/                            # <dataset_stem>
    n100_t0.2_s0.01_p0/                 # <tag-config-split-data>
      split/
        train.csv
        test.csv
        meta.json
        01_distribusi_jenis_kerusakan.png
      f5_r10_s42_ti20/                  # <tag-config-repeated-cv>
        config.json                     # Metadata config ringan (bukan manifest/hash)
        folds.csv                       # Definisi fold repeated CV (dipakai bersama RF/XGB/ANN)
        summary.json                    # Hasil compare & ranking model

        rf/
          rf.joblib
          test_predictions.csv
          tuned_params.json
          repeats.csv
          summary.json
          03a_mae_per_repeat_rf.png
          03b_prediksi_oof_rf.png
          oof/
            repeat_01.csv
            ...
            repeat_10.csv

        xgb/
          xgb.ubj
          test_predictions.csv
          tuned_params.json
          repeats.csv
          summary.json
          04a_mae_per_repeat_xgb.png
          04b_prediksi_oof_xgb.png
          oof/
            repeat_01.csv
            ...
            repeat_10.csv

        ann/
          ann.pt
          test_predictions.csv
          tuned_params.json
          repeats.csv
          summary.json
          05a_mae_per_repeat_ann.png
          05b_prediksi_oof_ann.png
          oof/
            repeat_01.csv
            ...
            repeat_10.csv

        shap/                           # Contoh jika pemenang compare adalah xgb
          shap_values.csv
          shap_distress_type_ranking.csv
          shap_engineered_ranking.csv
          shap_meta.json
          06_shap_distress_type_importance_xgb.png
```

**Catatan desain struktur:**
- `split/` diletakkan di bawah `<tag-config-split-data>/` agar beberapa eksperimen dengan parameter CV berbeda (`folds`, `repeats`, `seed`, `tune_iter`) tetapi parameter split sama dapat berbagi hasil split 80/20 yang sama.
- Prefix `<dataset_stem>_` pada nama file dihilangkan karena seluruh artefak sudah berada di bawah `outputs/<dataset_stem>/`.
- Penomoran figur (`01_...`, `03a_...` s.d. `06_...`) tetap dipertahankan agar sesuai urutan visualisasi laporan/notebook.

---

## 3. Desain Sistem Tag Konfigurasi

Tag dibuat sesingkat mungkin tanpa menghilangkan informasi konfigurasi agar path tetap ringkas (menghindari batas `MAX_PATH` di Windows) dan unik tanpa `manifest.json`:

1. **Tag Split Data (`split_tag`):**
   - Parameter penentu: `n_seed`, `test_size`, `share_tol`, `pci_min`.
   - Format: `n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}`
   - Contoh default: `n100_t0.2_s0.01_p0`

2. **Tag Repeated CV (`cv_tag`):**
   - Parameter penentu: `folds`, `repeats`, `seed`, `tune_iter`.
   - Nama model tidak dimasukkan ke tag karena setiap run selalu mencakup semua model (`rf`, `xgb`, `ann`).
   - `threads` tidak dimasukkan ke tag karena hanya memengaruhi paralelisme eksekusi, bukan hasil model/metrik.
   - Format: `f{folds}_r{repeats}_s{seed}_ti{tune_iter}`
   - Contoh default: `f5_r10_s42_ti20`

3. **Properti pada `PipelineConfig`:**
   - `split_tag` → menghasilkan tag level split (`n100_t0.2_s0.01_p0`).
   - `cv_tag` → menghasilkan tag level repeated CV (`f5_r10_s42_ti20`).
   - `tag` (untuk display/log) → `{split_tag}/{cv_tag}`.

---

## 4. Rencana Perubahan per File

### A. `src/pci_ml/roots.py`
- Hapus dukungan `PCI_ML_RUN_ROOT` (pemisahan root notebook vs CLI).
- Tetapkan satu root tunggal:
  - `SOURCE_ROOT = Path(__file__).resolve().parents[2]`
  - `ROOT_DIR = SOURCE_ROOT`
  - `SOURCE_DATA_DIR = SOURCE_ROOT / "datasets"` (khusus membaca `.xlsx`)
  - `OUTPUTS_DIR = SOURCE_ROOT / "outputs"` (seluruh artefak pipeline)
- Hapus `RUN_ROOT`, `RUN_DATA_DIR`, `RUN_MODELS_DIR`, dan `RUN_OUTPUTS_DIR`.

### B. `src/pci_ml/paths.py`
- Perbarui semua helper path agar berbasis `config` (atau `(dataset, split_params, cv_params)`) dan mengarah ke `OUTPUTS_DIR / dataset_stem(dataset) / split_tag / ...`:
  - `split_dir(config)` → `OUTPUTS_DIR / stem / config.split_tag / "split"`
  - `distribution_figure_path(config)` → `split_dir(config) / "01_distribusi_jenis_kerusakan.png"`
  - `cv_root_dir(config)` → `OUTPUTS_DIR / stem / config.split_tag / config.cv_tag`
  - `config_metadata_path(config)` → `cv_root_dir(config) / "config.json"`
  - `repeated_cv_folds_path(config)` → `cv_root_dir(config) / "folds.csv"`
  - `repeated_cv_summary_path(config)` → `cv_root_dir(config) / "summary.json"`
  - `model_dir(model, config)` → `cv_root_dir(config) / model`
  - `model_path(model, config)` → `model_dir(model, config) / f"{model}{MODEL_SUFFIX[model]}"`
  - `test_predictions_path(model, config)` → `model_dir(model, config) / "test_predictions.csv"`
  - `repeated_cv_model_summary_path(model, config)` → `model_dir(model, config) / "summary.json"`
  - `repeated_cv_repeats_path(model, config)` → `model_dir(model, config) / "repeats.csv"`
  - `repeated_cv_oof_path(model, repeat, config)` → `model_dir(model, config) / "oof" / f"repeat_{repeat:02d}.csv"`
  - `figure_path(name, model, config)` → `model_dir(model, config) / name`
  - `shap_output_dir(config)` → `cv_root_dir(config) / "shap"`
  - `pipeline_lock_path(config)` → `cv_root_dir(config) / ".pipeline.lock"`
- Hapus `manifest_path()`.

### C. `src/pci_ml/data.py`
- Ubah `DataSplit.save()` agar default `out_root` tidak lagi menulis ke `datasets/`, melainkan menerima path tujuan dari `paths.split_dir(...)` (di bawah `outputs/`).
- `load_data()` tetap membaca dataset mentah dari `SOURCE_DATA_DIR` (`datasets/`).

### D. `src/pci_ml/random_forest.py`, `src/pci_ml/xgboost.py`, `src/pci_ml/ann.py`, `src/pci_ml/shap.py`
- Sesuaikan pemanggilan helper dari `pci_ml.paths` (`model_path`, `figure_path`, `shap_output_dir`, `ROOT_DIR`) agar menggunakan signature baru.
- Pada `shap.py`, perbarui `shap_artifact_paths` agar menulis ke `cv_root_dir(config) / "shap"`:
  - `shap_values.csv`
  - `shap_distress_type_ranking.csv`
  - `shap_engineered_ranking.csv`
  - `shap_meta.json`
  - `06_shap_distress_type_importance_<model_key>.png`

### E. `src/pci_ml/repeated_cv.py`
1. **Perbarui `PipelineConfig` & CLI (`parse_args()`):**
   - Tambahkan properti `cv_tag` dan helper `cv_params`.
   - Karena setiap run selalu mencakup semua model, hapus atau abaikan opsi subset model (tetap gunakan `MODEL_ORDER = ("rf", "xgb", "ann")` di `PipelineConfig` maupun `parse_args()`).
2. **Hapus Sistem Manifest & Fingerprint:**
   - Hapus `PIPELINE_VERSION`, `sha256_file()`, `config_fingerprint()`, `read_manifest()`, `write_manifest()`, `update_manifest()`, dan `cleanup_stale()`.
   - Sederhanakan `ArtifactStatus` (tidak lagi menyimpan `fingerprint` dan `manifest`).
3. **Sederhanakan Pengecekan Artefak (`check_artifacts` / `is_stage_complete`):**
   - Cek keberadaan lock file `.pipeline.lock`.
   - Untuk setiap stage di `STAGE_ORDER` (`split`, `rf`, `xgb`, `ann`, `compare`, `shap`), cek apakah seluruh file output yang didefinisikan oleh `stage_artifacts(config)[stage]` sudah ada di disk (`path.exists()`).
   - Untuk stage `shap`, tentukan `winner` dari `cv_root_dir(config) / "summary.json"` (jika sudah ada) sebelum mengecek kelengkapan file SHAP.
   - Tidak ada validasi hash isi file maupun `dataset_sha256`.
4. **Pisahkan Mode Eksekusi CLI vs Notebook:**
   - **CLI (`main()`):**
     - `parse_args()` tanpa argumen memakai `PipelineConfig()` default; dengan argumen memakai config kustom.
     - Selalu menjalankan seluruh stage (`split`, `rf`, `xgb`, `ann`, `compare`, `shap`), menulis `config.json`, dan **menimpa (overwrite)** artefak pada direktori `split_dir(config)` dan `cv_root_dir(config)`.
     - Tetap gunakan `acquire_lock(config)` / `release_lock(config)`.
   - **Notebook (`ensure_stage(stage, config)`):**
     - Cek apakah stage `stage` sudah lengkap di disk (`is_stage_complete(stage, config)`).
     - Jika **lengkap**: panggil `_load_stage(stage, config)` dan kembalikan hasil dengan struktur dictionary/tuple yang identik dengan hasil eksekusi.
     - Jika **belum lengkap**: jalankan `_execute_stage(stage, config)` (serta tulis `config.json` bila belum ada) lalu kembalikan hasilnya.

### F. `pci-ml-26.ipynb`
1. **Cell 2 (Konfigurasi):**
   - Hapus `os.environ["PCI_ML_RUN_ROOT"] = str(Path.cwd() / "notebook_output")`.
   - Ganti import `ensure_split`, `run_model_stage`, `compare_stage`, `shap_stage` dengan `ensure_stage` (dan `check_artifacts` bila ingin menampilkan status artefak di awal).
   - Pertahankan definisi `DATASET` dan `CONFIG = PipelineConfig(...)` (tanpa opsi subset model).
2. **Cell 7 (Split):**
   - Ganti `ensure_split(...)` dengan `split_out = ensure_stage("split", CONFIG)`.
3. **Cell 11, 13, 15 (RF, XGB, ANN):**
   - Ganti `run_model_stage(...)` dengan `ensure_stage("rf", CONFIG)`, `ensure_stage("xgb", CONFIG)`, dan `ensure_stage("ann", CONFIG)`.
4. **Cell 17 (Compare):**
   - Ganti `compare_stage(...)` dengan `ranked, se, band, tie_break = ensure_stage("compare", CONFIG)`.
   - Sesuaikan tampilan path folder prediksi/output per model jika sebelumnya menampilkan `test_predictions_dir`.
5. **Cell 19 (SHAP):**
   - Ganti `shap_stage(...)` dengan `shap_out = ensure_stage("shap", CONFIG)`.

---

## 5. Penanganan Kasus Tepi (Edge Cases)

1. **Perubahan Pemenang Model saat Overwrite di CLI:**
   - Saat CLI menimpa run sebelumnya pada tag yang sama dan pemenang `compare` berubah, `shap_stage()` menghapus file `06_shap_distress_type_importance_<old_winner>.png` di folder `shap/` agar tidak ada file pemenang lama yang tertinggal.
2. **Konsistensi Data & Config (User Responsibility):**
   - Jika user mengubah isi `pci-ml-26.xlsx` tanpa mengganti nama file atau tag, notebook akan tetap me-load artefak lama yang ada di folder tag tersebut (kecuali user menghapus folder output terkait atau menjalankan ulang lewat CLI untuk overwrite).
3. **Pembersihan Artefak Lama (Pasca-Refaktor):**
   - Setelah implementasi selesai, folder lama `notebook_output/`, `models/`, subfolder split di `datasets/pci-ml-26/`, serta `outputs/pci-ml-26_n100_t0.2_s0.01_p0/` dapat dihapus manual agar workspace bersih.

---

## 6. Urutan Implementasi yang Disarankan

1. Update `src/pci_ml/roots.py` dan `src/pci_ml/paths.py` dengan struktur path dan sistem tag baru (`split_tag` + `cv_tag`).
2. Update `src/pci_ml/data.py`, `random_forest.py`, `xgboost.py`, `ann.py`, dan `shap.py` mengikuti signature path baru dan penamaan file tanpa prefix dataset.
3. Refaktor `src/pci_ml/repeated_cv.py`: hapus manifest/fingerprint, perbarui `PipelineConfig` + `cv_tag`, buat CLI selalu overwrite, dan pastikan `ensure_stage` + `_load_stage` konsisten untuk notebook.
4. Update `pci-ml-26.ipynb` untuk menghapus `PCI_ML_RUN_ROOT` dan beralih ke `ensure_stage`.
5. Verifikasi end-to-end:
   - Jalankan `uv run pci-ml` (default config) → verifikasi struktur `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/` terbentuk dan overwrite berjalan saat dijalankan ulang.
   - Jalankan `uv run pci-ml --folds 3 --repeats 2` → verifikasi folder `f3_r2_s42_ti20/` baru terbentuk di bawah `n100_t0.2_s0.01_p0/` yang sama.
   - Jalankan `pci-ml-26.ipynb` dengan `CONFIG` yang sama → verifikasi notebook hanya melakukan *load* (tidak training ulang).
   - Jalankan `pci-ml-26.ipynb` dengan `CONFIG` baru yang belum ada artefaknya → verifikasi notebook menjalankan pipeline dan menyimpan ke folder tag yang sesuai.
