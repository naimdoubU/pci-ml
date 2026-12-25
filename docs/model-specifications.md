# Spesifikasi Model

Dokumen ini menjelaskan spesifikasi tiga model yang dipakai pipeline:
Random Forest (RF), XGBoost, dan Artificial Neural Network (ANN). Ruang
pencarian, kandidat yang dievaluasi, dan konfigurasi terpilih diuraikan
terpisah pada bagian 1, 2, dan 3. Uraian alur lengkap ada pada
[Alur Kerja Pipeline](pipeline.md), skema data pada
[Dokumentasi Dataset](dataset.md), dan hasil eksperimen pada
[Ringkasan Hasil Pipeline](results.md).

## Konfigurasi Bawaan dan Masukan Data

Konfigurasi bawaan tercatat pada
[config.json](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/config.json)
dengan `split_tag` `n100_t0.2_s0.01_p0` dan `cv_tag`
`f5_r10_s42_ti20`. Nilainya: `n_seed=100`, `test_size=0.2`,
`share_tol=0.01`, `pci_min=0`, `folds=5`, `repeats=10`, `seed=42`,
`tune_iter=20`, dan `threads=1`. Ketiga model (`rf`, `xgb`, `ann`)
selalu disertakan.

Masukan tiap model berupa 59 fitur numerik: 55 kolom densitas kerusakan
dalam rentang 0 sampai 1 dan empat fitur agregat hasil rekayasa, yaitu
`TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, dan `TOTAL_H`. Targetnya adalah
nilai PCI berskala 0 sampai 100. Pembagian latih/uji dan pembentukan
fold dilakukan utuh per ruas jalan (`ROAD_ID`). Skema kolom dan
perhitungan PCI dijelaskan pada [dataset.md](dataset.md). Pembentukan
fitur diuraikan pada bagian 1 di [pipeline.md](pipeline.md).

## Spesifikasi Umum Model

### Random Forest (RF)

Model ini memakai `RandomForestRegressor` dari scikit-learn
([random_forest.py](../src/pci_ml/random_forest.py)). Pada repeated CV
dan final fit, estimator menerima `random_state=seed` dan
`n_jobs=threads` (nilai bawaan `threads=1`). Prediksinya dipotong ke
rentang fisik PCI 0 sampai 100 dengan `np.clip(..., 0.0, 100.0)`.
Saat tuning, `best_sklearn_candidate` di [cv.py](../src/pci_ml/cv.py)
menjalankan `cross_val_predict(..., n_jobs=-1)` dan membuat estimator
tanpa meneruskan `n_jobs`. Nilai `threads=1` dengan demikian tidak
berlaku untuk paralelisme pada tahap tuning.

### XGBoost

Model ini memakai `XGBRegressor` dari paket xgboost
([xgboost.py](../src/pci_ml/xgboost.py)). Pada repeated CV dan final
fit, estimator menerima `random_state=seed`, `n_jobs=threads`, dan
`verbosity=0`, lalu prediksinya dipotong ke rentang 0 sampai 100.
Tuning mengikuti `best_sklearn_candidate` sebagaimana RF, termasuk
`cross_val_predict(..., n_jobs=-1)`.

### Artificial Neural Network (ANN)

`ANNRegressor` berbasis PyTorch dilatih dan dijalankan di CPU
(`torch.device("cpu")`); kodenya ada pada
[ann.py](../src/pci_ml/ann.py). Fitur distandardisasi memakai
rata-rata dan variansi data latih dengan batas bawah variansi
`MIN_VARIANCE=1e-2`. Target PCI dinormalisasi memakai rata-rata dan
standar deviasi data latih, lalu dikembalikan ke skala 0 sampai 100
saat prediksi. Optimizer Adam memakai MSE loss dan gradient clipping
norm 1,0. Aktivasi tersedia `relu` atau `tanh`; dropout bersifat
opsional. Early stopping memakai split validasi internal dari data
latih (per `ROAD_ID` bila grup diberikan) dengan batas
`ANN_EPOCHS=200` dan `ANN_PATIENCE=15` yang ditetapkan di
[repeated_cv.py](../src/pci_ml/repeated_cv.py). Prediksi akhir
dipotong ke rentang 0 sampai 100. Fungsi tahap yang dipakai bersama
oleh CLI dan notebook mematok jumlah thread PyTorch ke satu
(`torch.set_num_threads(1)`).

## 1. Ruang Pencarian Lengkap

Ruang pencarian berikut memuat seluruh nilai yang diizinkan untuk tiap
hyperparameter menurut `DEFAULT_SEARCH_SPACES` di
[repeated_cv.py](../src/pci_ml/repeated_cv.py). Daftar ini menjadi
acuan pengambilan 20 kandidat pada bagian 2; konfigurasi yang terpilih
tercantum pada bagian 3. Nilai `n_estimators: [300]` pada RF dan
XGBoost serta `ANN_EPOCHS=200` dan `ANN_PATIENCE=15` pada ANN
ditetapkan tetap.

- **RF** (`rf`):
  - `n_estimators`: `[300]`
  - `max_depth`: `[None, 20, 30]` (`None` berarti tanpa batas kedalaman)
  - `min_samples_split`: `[2, 4, 6]`
  - `min_samples_leaf`: `[1, 2]`
  - `max_features`: `[0.1, 0.15, 0.2, 0.25, 0.3, 0.4]`
  - `max_samples`: `[0.5, 0.6, 0.7, 0.8, 0.9]`
- **XGBoost** (`xgb`):
  - `n_estimators`: `[300]`
  - `max_depth`: `[3, 4, 5, 6, 8]`
  - `learning_rate`: `[0.01, 0.03, 0.05, 0.1]`
  - `subsample`: `[0.6, 0.8, 1.0]`
  - `colsample_bytree`: `[0.4, 0.7, 1.0]`
  - `min_child_weight`: `[1, 3, 5]`
  - `gamma`: `[0, 0.1, 0.3]`
  - `reg_lambda`: `[1, 3, 5]`
- **ANN** (`ann`):
  - `hidden_layers`: `[(64,), (128,), (64, 32), (128, 64), (128, 64, 32)]`
  - `activation`: `["relu", "tanh"]`
  - `dropout`: `[0.0, 0.1, 0.2, 0.3]`
  - `learning_rate`: `[0.0005, 0.001, 0.003]`
  - `weight_decay`: `[0.0, 0.0001, 0.001]`
  - `batch_size`: `[32, 64]`

## 2. Kandidat yang Dievaluasi

Setiap model memperoleh tepat 20 kandidat yang diambil secara acak dari
ruang pencarian pada bagian 1 memakai `ParameterSampler` dengan
`n_iter=config.tune_iter=20` dan `random_state=config.seed=42` di
dalam `tune_model` pada
[repeated_cv.py](../src/pci_ml/repeated_cv.py). Evaluasi hanya memakai
kelima fold dari pengulangan pertama (`repeats[0]["folds"]`, dicatat
sebagai `"tuning_folds": "repeat_1"`). Konfigurasi terpilih dikunci
sebelum evaluasi kesepuluh repeat dijalankan.

Skor kandidat dihitung sebagai rata-rata aritmetika MAE atas kelima
fold (`mean_fold_mae` pada [cv.py](../src/pci_ml/cv.py) untuk RF dan
XGBoost; `best_ann_candidate` pada [ann.py](../src/pci_ml/ann.py)
untuk ANN), dengan prediksi out-of-fold dipotong ke rentang 0 sampai
100. Kandidat dengan rata-rata MAE terkecil menjadi konfigurasi
terpilih. Artefak tidak mengarsipkan ke-20 kandidat satu per satu;
berkas `tuned_params.json` memuat `n_iter`, `tuning_folds`, parameter
terbaik, dan `best_mae`. Nilai `best_mae` adalah skor tuning dari
kelima fold pada pengulangan pertama. Metrik akhir Repeated CV sepuluh
repeat tercantum pada [results.md](results.md) dan
`{model}/summary.json`.

## 3. Konfigurasi Terpilih

Konfigurasi terpilih dari 20 kandidat untuk run bawaan tercatat pada
masing-masing berkas `tuned_params.json` berikut.

### RF

Berkas:
[`rf/tuned_params.json`](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/tuned_params.json).
`best_mae`: `5.926499110275901`; `n_iter`: `20`;
`tuning_folds`: `"repeat_1"`.

- `n_estimators`: `300`
- `max_depth`: `20`
- `min_samples_split`: `2`
- `min_samples_leaf`: `1`
- `max_features`: `0.4`
- `max_samples`: `0.7`

### XGBoost

Berkas:
[`xgb/tuned_params.json`](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/tuned_params.json).
`best_mae`: `4.4613600687947645`; `n_iter`: `20`;
`tuning_folds`: `"repeat_1"`.

- `n_estimators`: `300`
- `max_depth`: `5`
- `learning_rate`: `0.1`
- `subsample`: `0.6`
- `colsample_bytree`: `0.7`
- `min_child_weight`: `3`
- `gamma`: `0.3`
- `reg_lambda`: `3`

### ANN

Berkas:
[`ann/tuned_params.json`](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/tuned_params.json).
`best_mae`: `4.444380445429493`; `n_iter`: `20`;
`tuning_folds`: `"repeat_1"`.

- `hidden_layers`: `[128, 64]`
- `activation`: `"relu"`
- `dropout`: `0.0`
- `learning_rate`: `0.003`
- `weight_decay`: `0.0`
- `batch_size`: `64`

## Rujukan Sumber

Path berikut relatif terhadap `docs/`:

- [../src/pci_ml/repeated_cv.py](../src/pci_ml/repeated_cv.py):
  `DEFAULT_SEARCH_SPACES`, `ANN_EPOCHS`, `ANN_PATIENCE`,
  `PipelineConfig`, `tune_model`, `run_repeated_cv`, dan
  `fit_final_and_test`.
- [../src/pci_ml/cv.py](../src/pci_ml/cv.py): `mean_fold_mae`,
  `best_sklearn_candidate`, dan pembatasan prediksi ke `[0, 100]`.
- [../src/pci_ml/random_forest.py](../src/pci_ml/random_forest.py):
  konstruksi, tuning, dan prediksi RF.
- [../src/pci_ml/xgboost.py](../src/pci_ml/xgboost.py): konstruksi,
  tuning, dan prediksi XGBoost.
- [../src/pci_ml/ann.py](../src/pci_ml/ann.py): `ANNRegressor`,
  `best_ann_candidate`, `train_ann`, dan `predict_ann`.
- [config.json](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/config.json):
  konfigurasi run bawaan.
- [`rf/tuned_params.json`](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/tuned_params.json),
  [`xgb/tuned_params.json`](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/tuned_params.json),
  dan
  [`ann/tuned_params.json`](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/tuned_params.json):
  konfigurasi terpilih dan skor tuning tiap model.
- [pipeline.md](pipeline.md), [dataset.md](dataset.md), dan
  [results.md](results.md): alur kerja, skema data, dan hasil
  eksperimen.
