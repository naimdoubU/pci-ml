# Audit Checklist Perbaikan & Simplifikasi `pci-ml`

Seluruh item di bawah dirancang agar aman terhadap hasil numerik dan artefak output yang dihasilkan pipeline.

## 1. Dead Code

- [x] **#1** — Hapus import `ROOT_DIR` dan `param_table` yang tidak terpakai di `src/pci_ml/random_forest.py`, `src/pci_ml/xgboost.py`, dan `src/pci_ml/ann.py`.
- [x] **#2** — Hapus import `score_prediction` yang tidak terpakai di `src/pci_ml/plots.py`.
- [x] **#3** — Rapikan import `IPython.display` di `src/pci_ml/ui.py` (kini dipakai oleh `show_model_stage` pada `#20`, bukan import mati).
- [x] **#4** — Hapus kolom tidak terpakai (`mean_pci_reduction_present`, `mean_pci_reduction_all`, `share_of_total_reduction`) pada `distress_type_table()` di `src/pci_ml/shap.py`.
- [x] **#5** — Hapus parameter `n_splits` yang tidak terpakai pada `_validate_repeats()` dan variabel loop `repeat` pada `compute_wins()` di `src/pci_ml/cv.py`.
- [x] **#6** — Hapus perhitungan dan nilai balik `total_loss / len(x)` yang selalu dibuang pada `_train_epoch()` di `src/pci_ml/ann.py`.
- [x] **#7** — Hapus `torch.set_num_threads(max(1, config.threads))` di `main()` pada `src/pci_ml/repeated_cv.py` karena selalu ditimpa `torch.set_num_threads(1)` di `run_model_stage()`.
- [x] **#8** — Ganti variabel hasil unpacking yang tidak terpakai (`meta`, `train_df`, `fit_seconds`) menjadi `_` di `src/pci_ml/repeated_cv.py`.

## 2. Redundansi & Simplifikasi Kode

- [x] **#9** — Pakai `source_dataset_path()` dari `paths.py` pada `load_data()` di `src/pci_ml/data.py`, lalu hapus `import os`, alias `source_data_dir`, dan `.copy()` ganda di `clean_data()`.
- [x] **#10** — Satukan loop tuning identik pada `best_rf_candidate()` (`src/pci_ml/random_forest.py`) dan `best_xgb_candidate()` (`src/pci_ml/xgboost.py`) ke satu fungsi bantu bersama tanpa mengubah `cross_val_predict(..., n_jobs=-1)`.
- [x] **#11** — Pakai ulang `_road_statistics()` di `folds_to_dataframe()` serta hapus pelacakan `best`/`best_loss` yang redundan di `_local_search()` pada `src/pci_ml/cv.py`.
- [x] **#12** — Hindari pemanggilan ganda `compute_wins()` pada `compare_stage()` di `src/pci_ml/repeated_cv.py` dengan memanfaatkan hasil dari `rank_models_repeated()`.
- [x] **#13** — Sederhanakan `load_shap_results()` di `src/pci_ml/repeated_cv.py` agar hanya membaca `meta.json` untuk daftar fitur tanpa memuat `train.csv` dan `test.csv`.
- [x] **#14** — Hindari pembuatan fold dan penulisan `folds.csv` berulang 3 kali dalam satu run penuh di `src/pci_ml/repeated_cv.py` dengan meneruskan atau men-cache hasil fold antar-model.
- [x] **#15** — Sederhanakan percabangan `if/else` per model di `tune_model()`, `fit_predict()`, dan `run_model_stage()` (`src/pci_ml/repeated_cv.py`) menjadi tabel dispatch, serta hapus `np.asarray` dan `.pop("n_jobs", None)` yang berulang.
- [x] **#16** — Sederhanakan `_shap_values()` di `src/pci_ml/shap.py` agar hanya memanggil `explainer.shap_values(features, check_additivity=False)` satu kali setelah konversi tensor khusus `DeepExplainer`.
- [x] **#17** — Ekstrak blok simpan/tampilkan/tutup grafik yang berulang 3 kali di `src/pci_ml/plots.py` ke satu helper `_finish_figure()` (tetap `dpi=300, facecolor="white"`) dan seragamkan indentasi ke 4 spasi.
- [x] **#18** — Pakai ulang helper `write_json`, `now_str`, dan `rel` secara konsisten di `src/pci_ml/data.py` dan `src/pci_ml/shap.py` untuk menghilangkan duplikasi penulisan JSON dan timestamp.

## 3. Notebook (`pci-ml.ipynb`)

- [x] **#19** — Hapus 4 array tidak terpakai (`train_features`, `test_features`, `train_pci`, `test_pci`) di Cell 9 `pci-ml.ipynb` dan cetak dimensi langsung dari `train_df`, `test_df`, dan `features`.
- [x] **#20** — Tambahkan satu helper tampilan ringkasan model di `src/pci_ml/ui.py` untuk menggantikan duplikasi kode pada Cell 11 (RF), Cell 13 (XGB), dan Cell 15 (ANN) di `pci-ml.ipynb`.
- [x] **#21** — Tampilkan gambar `06_shap_distress_type_importance_<model>.png` di Cell 19 `pci-ml.ipynb` agar konsisten dengan sel tahap lainnya.
- [x] **#22** — Perbarui tabel "Referensi Modul dan Kegunaannya" di Cell 20 `pci-ml.ipynb` dengan menghapus `gc` dan meluruskan deskripsi `pci_ml.data`, `pci_ml.random_forest`, serta `pci_ml.xgboost`.

## 4. Dokumentasi & Konfigurasi

- [x] **#23** — Perbaiki tautan rusak `[docs/pipeline.md](docs/pipeline.md)` menjadi `[docs/pipeline.md](pipeline.md)` di `docs/dataset.md`.
- [x] **#24** — Selaraskan `docs/pipeline.md` terkait klaim daftar hyperparameter di `docs/results.md`, klarifikasi bahwa `--threads` tidak mengatur tahap tuning (`n_jobs=-1`), dan ubah backslash path di baris 99 menjadi forward slash.
- [x] **#25** — Perbaiki pembulatan selisih CV MAE (`0.684` menjadi `0.685`) dan seragamkan pemisah desimal di `docs/results.md`.
- [x] **#26** — Perbaiki kata `argument` menjadi `argumen` serta perjelas perilaku `ensure_stage` per stage di `README.md`.
- [x] **#27** — Bersihkan entri pola usang (`notebook_output/`, `manifest.json.tmp`, `sampingan/`, `logs/`, `smoke_*`) dan aturan `!README.md` yang tidak berefek di `.gitignore`.

---

> **Catatan:** Item berikut sengaja **tidak** dimasukkan agar skema artefak dan hasil numerik tetap identik 100%:
> - Duplikasi kunci `wins` pada `summary.json` per model (`summary["wins"]` dan `summary["aggregate"]["wins"]`).
> - Optimasi inkremental `_loss()` di `src/pci_ml/cv.py` (berisiko mengubah pembulatan floating-point pada syarat `candidate < current - 1e-12`).
> - Penyeragaman nilai `dpi` dan `bbox_inches` antara `plots.py` (`dpi=300, facecolor="white"`) dan `shap.py` (`dpi=150, bbox_inches="tight"`).
---

## Hasil Verifikasi (Branch `audit-cleanup`)

- `uv run python -m compileall src/pci_ml`: **lolos** (seluruh 11 modul terkompilasi).
- `uv run deptry .`: **lolos** (`Success! No dependency issues found.`).
- `uv run pci-ml --force`: **selesai** dalam `984.5s` (`rf`: CV MAE `5.941 ± 0.124`, Test MAE `3.952`; `xgb`: CV MAE `4.399 ± 0.179`, Test MAE `2.905`; `ann`: CV MAE `5.084 ± 0.411`, Test MAE `3.105`).
- Perbandingan terhadap `HEAD` (sebelum refactor):
  - **42/42 file CSV**: **0 perbedaan** (identik secara isi, dinormalisasi CRLF/LF).
  - **10/10 file JSON**: **0 perbedaan** (identik pada seluruh metrik, parameter, seed, peringkat, dan SHAP; mengabaikan timestamp & `final_fit_seconds`).
  - **8/8 file PNG**: seluruhnya terbentuk dan non-kosong.
- `uv run pci-ml` (mode check artifacts): **lolos** (mendeteksi artefak lengkap dan berhenti tanpa training ulang).
- `ensure_stage` untuk seluruh stage (`split`, `rf`, `xgb`, `ann`, `compare`, `shap`): **lolos**.

---

## Pembaruan Opsi B (Alur Step-by-Step Notebook untuk Lampiran)

- `src/pci_ml/repeated_cv.py`: menambahkan context manager `stage_run(stage, config)` serta memecah `run_model_stage()` menjadi 4 fungsi publik (`prepare_repeated_folds`, `tune_model`, `run_repeated_cv`, `fit_final_and_test`) yang dipanggil berurutan oleh CLI maupun notebook.
- `pci-ml.ipynb`: memperbarui sel `split`, `rf`, `xgb`, `ann`, `compare`, dan `shap` agar menampilkan alur step-by-step secara eksplisit, serta menambahkan `contextlib` ke daftar modul standar di Cell 20.
- Verifikasi Opsi B: `compileall`, `deptry`, `uv run pci-ml` (mode complete), eksekusi seluruh code cell `pci-ml.ipynb` di mode load, serta uji paritas smoke test (`folds=2, repeats=2, tune_iter=2`) antara `run_model_stage` (CLI) dan 4 fungsi terpisah (Notebook) untuk `rf`, `xgb`, dan `ann` seluruhnya **identik** (`Parity OK`).

---

## Pembaruan Akhir (Rerun End-to-End, Tanpa Type Hint, & `predict.ipynb`)

- **Penghapusan type hint/annotation**: seluruh type hint, annotation, dan `@dataclass` dihapus (`Total type hints / annotations: 0` via AST scan).
- **`predict.ipynb`**: notebook inferensi mandiri (tanpa import `pci_ml`) dengan dukungan Google Colab (dropdown selector `#@param` untuk `MODEL_TYPE` dan `DATASET_SOURCE`, auto-download model dari GitHub, upload dataset, dan auto-download hasil); paritas lokal `max_diff = 0.00e+00` untuk `xgb`, `rf`, dan `ann`.
- **Rerun end-to-end terbaru (`uv run pci-ml --force`)**: selesai dalam `981.7s` dengan **0 perbedaan** pada `42/42` CSV dan `10/10` JSON terhadap `HEAD` (mengabaikan timestamp & `final_fit_seconds`).
