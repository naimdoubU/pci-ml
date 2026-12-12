# Progres Refaktor

Acuan: [refactor-plan.md](refactor-plan.md)

| Phase | Cakupan | Status |
|---|---|---|
| 1 | `roots.py` + `paths.py` (root tunggal, struktur path & tag baru) | Selesai |
| 2 | `data.py`, `random_forest.py`, `xgboost.py`, `ann.py`, `shap.py` | Selesai |
| 3 | `repeated_cv.py` (hapus manifest, `cv_tag`, CLI overwrite, `ensure_stage`) | Selesai |
| 4 | `pci-ml-26.ipynb` | Selesai |
| 5 | Verifikasi end-to-end & pembersihan artefak lama | Selesai |

## Phase 1 — roots & paths

**Diubah**
- `src/pci_ml/roots.py`: dihapus `PCI_ML_RUN_ROOT`, `RUN_*`. Kini hanya `SOURCE_ROOT`, `ROOT_DIR`, `SOURCE_DATA_DIR`, `OUTPUTS_DIR`.
- `src/pci_ml/paths.py`: ditulis ulang. Semua helper menerima `config` (butuh atribut `dataset`, `split_tag`, `cv_tag`).
  - Baru: `make_split_tag`, `make_cv_tag`, `split_dir`, `split_root_dir`, `cv_root_dir`, `config_metadata_path`, `tuned_params_path`, `model_figure_path`, `shap_figure_path`.
  - Dihapus: `manifest_path`, `run_output_dir`, `output_dir`, `figure_path`, `models_dir`, `OUTPUTS_DIR` alias lama, dependensi ke `pci_ml.data`.
  - Layout file sesuai rencana (`<model>/<model>.ext`, `oof/repeat_XX.csv`, dst).

**Catatan**
- Sengaja `paths.py` tidak lagi mengimpor `DataSplit`/`PipelineConfig` (hindari circular import); pembuatan tag ada di `make_split_tag`/`make_cv_tag`, akan dipakai `PipelineConfig` di Phase 3.
- Kode lain (`data.py`, model modules, `shap.py`, `repeated_cv.py`, notebook) **masih memakai signature lama**, sehingga pipeline sementara tidak bisa dijalankan sampai Phase 2–3 selesai. Ini disengaja.

**Belum diverifikasi lewat run** (menunggu phase berikutnya).

## Phase 2 — modul data, model, SHAP

Semua signature `(filename, params)` diganti menjadi `config` (PipelineConfig; butuh `dataset`, `split_params`, `split_tag`, `cv_tag`, `n_seed`, `test_size`, `share_tol`, `pci_min`).

**Diubah**
- `data.py`: `DataSplit(df, features, config)`; `make_tag`, `_out_dir`, `out_root`, `data_dir` dihapus; `save()` menulis ke `paths.split_dir(config)`; `load_data` tetap baca dari `datasets/`.
- `random_forest.py`, `xgboost.py`, `ann.py`: `rf_path/xgb_path/ann_path`, `save_*(model, config[, features])`, `load_*(config)`.
- `shap.py`: `shap_artifact_paths(config, model_key)` dengan nama file tanpa prefix (`shap_values.csv`, `shap_distress_type_ranking.csv`, `shap_engineered_ranking.csv`, `shap_meta.json`, `06_shap_distress_type_importance_<model>.png`); `explain_model(model, config, ...)`; `save_shap_outputs(..., config, engineered)`; meta kini mencatat `split_tag` dan `cv_tag` dari config.

**Verifikasi**: `py_compile` semua modul lolos, tidak ada impor yang tersisa dari simbol lama. Belum bisa dijalankan: `repeated_cv.py` masih memakai signature lama (Phase 3).

## Phase 3 - repeated_cv.py

**Dihapus**: PIPELINE_VERSION, sha256_file, config_fingerprint, manifest (ead/write/update_manifest), cleanup_stale, split_params_from_args, DEFAULT_SPLIT_PARAMS, opsi --models, field models pada config (kini property tetap MODEL_ORDER).

**Diubah / ditambah**
- `PipelineConfig`: properti `split_tag`, `cv_tag`, `tag` (`<split_tag>/<cv_tag>`), `split_params`.
- Semua stage menerima `config`: `ensure_split`, `run_model_stage(model, config)`, `compare_stage`, `shap_stage`, `load_*`.
- `ArtifactStatus` hanya `status` + `pending`. `check_artifacts` / `is_stage_complete` murni cek keberadaan file (tanpa hash).
- `write_config_metadata` menulis `config.json` di `<cv_tag>/`.
- **CLI** (`run_pipeline`): hapus folder `<cv_tag>` config tsb, lalu jalankan semua stage (overwrite). Split ditimpa di `split/`. Tanpa argumen = config default.
- **Notebook** (`ensure_stage(stage, config)`): stage lengkap -> load; belum -> jalankan. Saat sebuah stage dijalankan, artefak hilirnya dibuang (split -> seluruh `<cv_tag>`; model -> compare + shap) agar tidak basis.
- Lock `.pipeline.lock` di `<cv_tag>/`; error menyebut path lock bila run sebelumnya terhenti.

**Verifikasi**: import modul, `stage_artifacts` (jumlah artefak: split 4, tiap model 18, compare 1, shap 5), `check_artifacts` = `absent`, `parse_args([])` = default. Pipeline belum dijalankan penuh (Phase 5); notebook masih memakai API lama sampai Phase 4.

## Phase 4 - pci-ml-26.ipynb

**Diubah**
- Cell 2 (Konfigurasi): hapus PCI_ML_RUN_ROOT (
otebook_output/), ganti impor ke ensure_stage, hapus models=("rf", "xgb", "ann"), tampilkan path cv_root_dir(CONFIG).
- Cell 7, 9, 11, 13, 15, 17, 19: beralih ke ensure_stage("split"|"rf"|"xgb"|"ann"|"compare"|"shap", CONFIG) dan distribution_figure_path(CONFIG).

## Phase 5 - Verifikasi

- **CLI end-to-end (--folds 2 --repeats 2 --tune-iter 2):** lolos (exit code 0). Artefak terbentuk di outputs/pci-ml-26/n100_t0.2_s0.01_p0/f2_r2_s42_ti2/ (config.json, olds.csv, summary.json, f/, xgb/, nn/, shap/) serta outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/.
- **Notebook ensure_stage (mode load):** check_artifacts() mengembalikan status='complete' dan seluruh 6 stage (split, f, xgb, nn, compare, shap) berhasil di-load langsung dari disk tanpa training ulang.
- **Pembersihan artefak lama:** Folder lama (
otebook_output/, models/, datasets/pci-ml-26/, outputs/pci-ml-26_n100_t0.2_s0.01_p0/) belum dihapus otomatis agar aman; dapat dihapus manual bila tidak diperlukan lagi.
